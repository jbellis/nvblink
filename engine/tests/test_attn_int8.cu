// GPU oracle test for the SM86+ INT4/INT8 quantized-KV path (kernels_attn_int8.cu).
// Compares the universal INT8 tensor-core attention kernel, the quantized KV write kernel, chunk/tree
// commits and the ring tail copy against CPU references built from the scalar codec in kv_int8_layout.hpp:
//   A: FP64 attention on the dequantized stored K/V/Q (isolates the probability rounding)
//   B: exact CPU emulation of the kernel arithmetic (32-key tiles, per-tile ordered dithering)
//   C: FP64 attention on the original unquantized floats (cosine vs full-precision attention)
#include "cuda_utils.cuh"
#include "kernels_attn_int8.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

using namespace nvb;

static constexpr float kScaleLog2e = 0.08838834764831845f * 1.4426950408889634f;
static int g_fail = 0;
static float g_qamp = 3.87f;       // query amplitude (3.87 = engine qk_scale_factor: peaky softmax)
static float g_vsigma = 0.3f;      // log-normal spread of per-row V amplitude
static float g_vout = 0.0f;        // probability of a x5 outlier element in V
#define EXPECT(c, ...)                                                          \
    do {                                                                        \
        if (!(c)) {                                                             \
            ++g_fail;                                                           \
            std::printf("  FAIL %s:%d: %s -- ", __FILE__, __LINE__, #c);        \
            std::printf(__VA_ARGS__);                                           \
            std::printf("\n");                                                  \
        }                                                                       \
    } while (0)

// ---- synthetic data ------------------------------------------------------------------------------
struct Enc {
    float ko[128], vo[128];
    uint8_t rk[80], rv[80];
    int8_t gk8[128], gv8[128];
    float gsk, gsv;
    int8_t lk8[128], lv8[128];
    float lsk, lsv;
};
static std::unordered_map<uint64_t, Enc> g_store;
static std::unordered_map<uint64_t, std::vector<float>> g_qstore;

static uint64_t mix(uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
    return x;
}
static const Enc& enc(int slot, int pos, int head) {
    const uint64_t key = (uint64_t(slot) << 40) ^ (uint64_t(pos) << 8) ^ uint64_t(head);
    auto it = g_store.find(key);
    if (it != g_store.end()) return it->second;
    Enc& e = g_store[key];
    std::mt19937_64 rng(mix(key + 0x1234567));
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.f, 1.f);
    float ss = 0;
    for (int d = 0; d < 128; ++d) {
        float x = nd(rng);
        if (ud(rng) < 0.02f) x *= 6.0f;
        e.ko[d] = x;
        ss += x * x;
    }
    const float inv = 1.0f / std::sqrt(ss / 128.0f + 1e-5f);
    for (int d = 0; d < 128; ++d) e.ko[d] *= inv;
    const float vs = std::exp(g_vsigma * nd(rng));
    for (int d = 0; d < 128; ++d) {
        float x = nd(rng) * vs;
        if (ud(rng) < g_vout) x *= 5.0f;
        e.vo[d] = x;
    }
    kv_g4_encode(e.ko, false, e.rk);
    kv_g4_encode(e.vo, true, e.rv);
    e.gsk = kv_g4_widen(e.rk, e.gk8);
    e.gsv = kv_g4_widen(e.rv, e.gv8);
    e.lsk = kv_i8_encode(e.ko, false, e.lk8);
    e.lsv = kv_i8_encode(e.vo, true, e.lv8);
    return e;
}
struct QE { float qo[128]; int8_t q8[128]; float sq; float amp; };
static const QE& qenc(int row, int head, int salt) {
    static std::unordered_map<uint64_t, QE> qs;
    const uint64_t key = (uint64_t(salt) << 48) ^ (uint64_t(row) << 16) ^ uint64_t(head);
    if (qs.size() > 0 && qs.begin()->second.amp != g_qamp) qs.clear();
    auto it = qs.find(key);
    if (it != qs.end()) return it->second;
    QE& q = qs[key];
    std::mt19937_64 rng(mix(key + 99));
    std::normal_distribution<float> nd(0.f, 1.f);
    for (int d = 0; d < 128; ++d) q.qo[d] = g_qamp * nd(rng);
    q.sq = kv_q_encode(q.qo, q.q8);
    q.amp = g_qamp;
    return q;
}

struct KeyE { int tile, ord; const Enc* e; };

struct RefOut { std::vector<double> A, B, C; };
static RefOut reference(const QE& q, std::vector<KeyE> keys, bool glob) {
    RefOut r{std::vector<double>(128, 0.0), std::vector<double>(128, 0.0), std::vector<double>(128, 0.0)};
    if (keys.empty()) return r;
    std::stable_sort(keys.begin(), keys.end(), [](const KeyE& a, const KeyE& b) { return a.tile < b.tile; });
    auto k8 = [&](const KeyE& k) { return glob ? k.e->gk8 : k.e->lk8; };
    auto v8 = [&](const KeyE& k) { return glob ? k.e->gv8 : k.e->lv8; };
    auto sk = [&](const KeyE& k) { return glob ? k.e->gsk : k.e->lsk; };
    auto sv = [&](const KeyE& k) { return glob ? k.e->gsv : k.e->lsv; };
    const double isq = 1.0 / std::sqrt(128.0);
    // A and C: FP64
    for (int mode = 0; mode < 2; ++mode) {
        std::vector<double> s(keys.size());
        double mx = -1e300;
        for (size_t i = 0; i < keys.size(); ++i) {
            double dot = 0;
            for (int d = 0; d < 128; ++d)
                dot += mode == 0 ? double(q.sq * q.q8[d]) * double(sk(keys[i]) * k8(keys[i])[d]) : double(q.qo[d]) * double(keys[i].e->ko[d]);
            s[i] = dot * isq;
            mx = std::max(mx, s[i]);
        }
        double l = 0;
        std::vector<double> o(128, 0.0);
        for (size_t i = 0; i < keys.size(); ++i) {
            const double p = std::exp(s[i] - mx);
            l += p;
            for (int d = 0; d < 128; ++d) o[d] += p * (mode == 0 ? double(sv(keys[i]) * v8(keys[i])[d]) : double(keys[i].e->vo[d]));
        }
        for (int d = 0; d < 128; ++d) (mode == 0 ? r.A : r.C)[d] = o[d] / l;
    }
    // B: kernel emulation in float
    float m = -INFINITY, l = 0.f;
    std::vector<float> o(128, 0.f);
    size_t i = 0;
    while (i < keys.size()) {
        size_t j = i;
        while (j < keys.size() && keys[j].tile == keys[i].tile) ++j;
        std::vector<float> sc(j - i);
        float rm = -INFINITY, svm = 0.f;
        const float rq = q.sq * kScaleLog2e;
        for (size_t a = i; a < j; ++a) {
            int dot = 0;
            for (int d = 0; d < 128; ++d) dot += int(q.q8[d]) * int(k8(keys[a])[d]);
            sc[a - i] = float(dot) * rq * sk(keys[a]);
            rm = std::max(rm, sc[a - i]);
            svm = std::max(svm, sv(keys[a]));
        }
        const float inv_a = svm > 0.f ? 254.0f / svm : 0.f;
        std::vector<int> acc(128, 0);
        float lt = 0.f;
        for (size_t a = i; a < j; ++a) {
            const float pr = std::exp2(sc[a - i] - rm);
            lt += pr;
            const float dith = float((11 * keys[a].ord) & 15) * 0.0625f + 0.03125f;
            const float pq = std::min(std::max(std::floor(pr * sv(keys[a]) * inv_a + dith), 0.f), 255.f);
            for (int d = 0; d < 128; ++d) acc[d] += int(pq) * int(v8(keys[a])[d]);
        }
        const float m_new = std::max(m, rm);
        const float alpha = std::exp2(m - m_new), beta = std::exp2(rm - m_new);
        l = l * alpha + lt * beta;
        const float scl = svm * (1.0f / 254.0f) * beta;
        for (int d = 0; d < 128; ++d) o[d] = o[d] * alpha + float(acc[d]) * scl;
        m = m_new;
        i = j;
    }
    for (int d = 0; d < 128; ++d) r.B[d] = o[d] / l;
    return r;
}

static double cosine(const std::vector<double>& a, const std::vector<double>& b) {
    double ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < a.size(); ++i) { ab += a[i] * b[i]; aa += a[i] * a[i]; bb += b[i] * b[i]; }
    return ab / (std::sqrt(aa * bb) + 1e-300);
}
static double relerr(const std::vector<double>& a, const std::vector<double>& ref) {
    double e = 0, n = 0;
    for (size_t i = 0; i < a.size(); ++i) { e += (a[i] - ref[i]) * (a[i] - ref[i]); n += ref[i] * ref[i]; }
    return std::sqrt(e / (n + 1e-300));
}

// ---- device context ---------------------------------------------------------------------------------
struct Dev {
    int H = 2;
    int num_blocks = 0, slots = 0, mbps = 0;
    uint8_t* pool = nullptr; uint8_t* ring = nullptr; int32_t* bt = nullptr;
    uint8_t* q = nullptr; bf16* out = nullptr; float* scratch = nullptr;
    uint8_t* ck = nullptr; uint8_t* cv = nullptr; int chunk_cap = 512, q_cap = 512;
    uint8_t* tk = nullptr; uint8_t* tv = nullptr; int max_tree_T = 64;
    int32_t *d_slots = nullptr, *d_pos = nullptr, *d_tp = nullptr, *d_tb = nullptr, *d_tl = nullptr;
    uint16_t* d_tm = nullptr;
    AttnGroup* d_groups = nullptr;
    std::vector<int32_t> h_bt;
    void alloc(int H_, int slots_, int blocks_, int mbps_) {
        H = H_; slots = slots_; num_blocks = blocks_; mbps = mbps_;
        CUDA_CHECK(cudaMalloc(&pool, size_t(num_blocks) * global_block_bytes_int8(H)));
        CUDA_CHECK(cudaMalloc(&ring, size_t(slots) * local_slot_bytes_int8(H)));
        CUDA_CHECK(cudaMalloc(&bt, size_t(slots) * mbps * 4));
        CUDA_CHECK(cudaMalloc(&q, kv_i8_plane_bytes(q_cap, 16 * H)));
        CUDA_CHECK(cudaMalloc(&out, size_t(q_cap) * 16 * H * 128 * 2));
        CUDA_CHECK(cudaMalloc(&scratch, size_t(q_cap) * 16 * H * 8 * 132 * 4));
        CUDA_CHECK(cudaMalloc(&ck, kv_i8_plane_bytes(chunk_cap, H)));
        CUDA_CHECK(cudaMalloc(&cv, kv_i8_plane_bytes(chunk_cap, H)));
        CUDA_CHECK(cudaMalloc(&tk, tree_plane_bytes_int8(max_tree_T, H)));
        CUDA_CHECK(cudaMalloc(&tv, tree_plane_bytes_int8(max_tree_T, H)));
        CUDA_CHECK(cudaMalloc(&d_slots, 4096 * 4)); CUDA_CHECK(cudaMalloc(&d_pos, 4096 * 4));
        CUDA_CHECK(cudaMalloc(&d_tp, 4096 * 4)); CUDA_CHECK(cudaMalloc(&d_tb, 4096 * 4));
        CUDA_CHECK(cudaMalloc(&d_tl, 4096 * 4)); CUDA_CHECK(cudaMalloc(&d_tm, 4096 * 2));
        CUDA_CHECK(cudaMalloc(&d_groups, 4096 * sizeof(AttnGroup)));
    }
    void release() {
        for (void* p : {(void*)pool, (void*)ring, (void*)bt, (void*)q, (void*)out, (void*)scratch, (void*)ck, (void*)cv,
                        (void*)tk, (void*)tv, (void*)d_slots, (void*)d_pos, (void*)d_tp, (void*)d_tb, (void*)d_tl,
                        (void*)d_tm, (void*)d_groups})
            cudaFree(p);
    }
};

static constexpr int GL = 3, GL_ABS = 15, LL = 13, LL_ABS = 17;  // compact index, absolute layer index

struct Scenario {
    std::string name;
    int H = 2;
    bool sliding = false;
    int bq = 1, splits = 1;
    std::vector<int> slot_len;           // positions [0, len) cached in pool / ring per slot
    std::vector<int> row_slot, row_pos;
    std::vector<SlidingChunkSeg> segs;   // packed prefill segments (chunk mode); empty = none
    bool single_chunk = false; int chunk_start = 0;
    bool use_staged = false; int staged_sm = 0;   // launch_staged_int8 with this sm_count (0: stage every eligible segment)
    bool tree = false;
    std::vector<int> t_prefix, t_base, t_len, t_group;  // per row
    std::vector<uint16_t> t_mask;
    bool use_groups = false;
    std::vector<AttnGroup> groups;
};

struct Stats { double min_cb = 2, min_ca = 2, min_cc = 2, max_rel_b = 0, max_rel_a = 0; long rows = 0; bool bad = false; };

static std::vector<KeyE> expected_keys(const Scenario& s, int row, int head) {
    std::vector<KeyE> keys;
    const int slot = s.row_slot[row], p = s.row_pos[row];
    const int kmin = s.sliding ? std::max(0, p - kSlidingWindow + 1) : 0;
    const int kmax = s.tree ? s.t_prefix[row] - 1 : p;
    for (int k = kmin; k <= kmax; ++k) keys.push_back({k >> 5, k & 31, &enc(slot, k, head)});
    if (s.tree) {
        for (int j = 0; j < s.t_len[row]; ++j)
            if ((s.t_mask[row] >> j) & 1) keys.push_back({1 << 20, j, &enc(1000 + s.t_group[row], s.t_base[row] + j, head)});
    }
    return keys;
}

static void upload_state(const Scenario& s, Dev& dv, std::mt19937& rng) {
    const int H = s.H;
    const size_t bb = global_block_bytes_int8(H);
    std::vector<uint8_t> pool_h(size_t(dv.num_blocks) * bb, 0);
    std::vector<uint8_t> ring_h(size_t(dv.slots) * local_slot_bytes_int8(H), 0);
    // non-adjacent physical blocks: stride permutation
    dv.h_bt.assign(size_t(dv.slots) * dv.mbps, 0);
    std::vector<int> perm(dv.num_blocks);
    for (int i = 0; i < dv.num_blocks; ++i) perm[i] = i;
    std::shuffle(perm.begin(), perm.end(), rng);
    int next = 0;
    for (int sl = 0; sl < int(s.slot_len.size()); ++sl) {
        const int len = s.slot_len[sl];
        for (int b = 0; b < (len + 31) / 32 + 1 && b < dv.mbps; ++b) dv.h_bt[size_t(sl) * dv.mbps + b] = perm[next++ % dv.num_blocks];
        if (!s.sliding) {
            for (int pos = 0; pos < len; ++pos)
                for (int h = 0; h < H; ++h) {
                    const Enc& e = enc(sl, pos, h);
                    const int blk = dv.h_bt[size_t(sl) * dv.mbps + (pos >> 5)];
                    std::memcpy(&pool_h[size_t(blk) * bb + global_record_off_int8(0, GL, 0, pos & 31, h, H)], e.rk, 80);
                    std::memcpy(&pool_h[size_t(blk) * bb + global_record_off_int8(0, GL, 1, pos & 31, h, H)], e.rv, 80);
                }
        } else {
            // ring holds positions below the segment/chunk start (chunk rows are not committed until after attention)
            int limit_start = len;
            for (const auto& sg : s.segs)
                if (s.row_slot[sg.row0] == sl) limit_start = std::min(limit_start, sg.start_pos);
            if (s.single_chunk) limit_start = std::min(limit_start, s.chunk_start);
            for (int pos = std::max(0, limit_start - kKvLocalRingStride); pos < limit_start; ++pos)
                for (int h = 0; h < H; ++h) {
                    const Enc& e = enc(sl, pos, h);
                    const size_t ri = plane_row_index(ring_row_of_pos(pos), h, H);
                    for (int kv = 0; kv < 2; ++kv) {
                        uint8_t* pl = &ring_h[size_t(sl) * local_slot_bytes_int8(H) + ring_plane_off_int8(0, LL, kv, H)];
                        std::memcpy(pl + kv_i8_data_off(ri), kv ? e.lv8 : e.lk8, 128);
                        const float sc = kv ? e.lsv : e.lsk;
                        std::memcpy(pl + kv_i8_scale_off(kKvLocalRingStride, H, ri), &sc, 4);
                    }
                }
        }
    }
    CUDA_CHECK(cudaMemcpy(dv.pool, pool_h.data(), pool_h.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dv.ring, ring_h.data(), ring_h.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dv.bt, dv.h_bt.data(), dv.h_bt.size() * 4, cudaMemcpyHostToDevice));
    // chunk planes
    const int T = int(s.row_slot.size());
    if (!s.segs.empty() || s.single_chunk) {
        std::vector<uint8_t> ck_h(kv_i8_plane_bytes(dv.chunk_cap, H), 0), cv_h(ck_h.size(), 0);
        for (int t = 0; t < T; ++t) {
            bool in_chunk = s.single_chunk;
            for (const auto& sg : s.segs) if (t >= sg.row0 && t < sg.row0 + sg.len) in_chunk = true;
            if (!in_chunk) continue;
            for (int h = 0; h < H; ++h) {
                const Enc& e = enc(s.row_slot[t], s.row_pos[t], h);
                const size_t i = plane_row_index(t, h, H);
                std::memcpy(&ck_h[kv_i8_data_off(i)], e.lk8, 128);
                std::memcpy(&cv_h[kv_i8_data_off(i)], e.lv8, 128);
                std::memcpy(&ck_h[kv_i8_scale_off(dv.chunk_cap, H, i)], &e.lsk, 4);
                std::memcpy(&cv_h[kv_i8_scale_off(dv.chunk_cap, H, i)], &e.lsv, 4);
            }
        }
        CUDA_CHECK(cudaMemcpy(dv.ck, ck_h.data(), ck_h.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dv.cv, cv_h.data(), cv_h.size(), cudaMemcpyHostToDevice));
    }
    if (s.tree) {
        std::vector<uint8_t> tk_h(tree_plane_bytes_int8(dv.max_tree_T, H), 0), tv_h(tk_h.size(), 0);
        const int tl = s.sliding ? LL_ABS : GL_ABS;
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < H; ++h) {
                const Enc& e = enc(1000 + s.t_group[t], t, h);  // row t of the tree buffer
                const size_t i = plane_row_index(t, h, H);
                uint8_t* bk = &tk_h[size_t(tl) * tree_layer_bytes_int8(dv.max_tree_T, H)];
                uint8_t* bv = &tv_h[size_t(tl) * tree_layer_bytes_int8(dv.max_tree_T, H)];
                if (!s.sliding) {
                    std::memcpy(bk + 80 * i, e.rk, 80);
                    std::memcpy(bv + 80 * i, e.rv, 80);
                } else {
                    std::memcpy(bk + kv_i8_data_off(i), e.lk8, 128);
                    std::memcpy(bv + kv_i8_data_off(i), e.lv8, 128);
                    std::memcpy(bk + kv_i8_scale_off(dv.max_tree_T, H, i), &e.lsk, 4);
                    std::memcpy(bv + kv_i8_scale_off(dv.max_tree_T, H, i), &e.lsv, 4);
                }
            }
        CUDA_CHECK(cudaMemcpy(dv.tk, tk_h.data(), tk_h.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dv.tv, tv_h.data(), tv_h.size(), cudaMemcpyHostToDevice));
    }
    // q
    std::vector<uint8_t> q_h(kv_i8_plane_bytes(dv.q_cap, 16 * H), 0);
    for (int t = 0; t < T; ++t)
        for (int hq = 0; hq < 16 * H; ++hq) {
            const QE& qe = qenc(t, hq, int(s.name.size()));
            const size_t i = size_t(t) * (16 * H) + hq;
            std::memcpy(&q_h[kv_i8_data_off(i)], qe.q8, 128);
            std::memcpy(&q_h[kv_i8_scale_off(dv.q_cap, 16 * H, i)], &qe.sq, 4);
        }
    CUDA_CHECK(cudaMemcpy(dv.q, q_h.data(), q_h.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dv.d_slots, s.row_slot.data(), T * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dv.d_pos, s.row_pos.data(), T * 4, cudaMemcpyHostToDevice));
    if (s.tree) {
        CUDA_CHECK(cudaMemcpy(dv.d_tp, s.t_prefix.data(), T * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dv.d_tb, s.t_base.data(), T * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dv.d_tl, s.t_len.data(), T * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dv.d_tm, s.t_mask.data(), T * 2, cudaMemcpyHostToDevice));
    }
    if (s.use_groups) CUDA_CHECK(cudaMemcpy(dv.d_groups, s.groups.data(), s.groups.size() * sizeof(AttnGroup), cudaMemcpyHostToDevice));
}

static AttentionCache make_cache(Dev& dv) {
    AttentionCache c{};
    c.global_pool = reinterpret_cast<__half*>(dv.pool);
    c.local_ring = reinterpret_cast<__half*>(dv.ring);
    c.block_table = dv.bt;
    c.max_blocks_per_slot = dv.mbps;
    c.local_kv_heads = dv.H;
    c.kv_mode = KV_INT4_INT8;
    c.q_rows_cap = dv.q_cap;
    c.chunk_rows_cap = dv.chunk_cap;
    return c;
}

static bool run_scenario(const Scenario& s, Dev& dv, Stats& st, std::mt19937& rng, bool verbose = true) {
    upload_state(s, dv, rng);
    const int T = int(s.row_slot.size());
    const int qh = 16 * s.H;
    AttentionCache cache = make_cache(dv);
    SlidingChunkBuffer chunk{};
    if (s.single_chunk) {
        chunk.k = reinterpret_cast<__half*>(dv.ck); chunk.v = reinterpret_cast<__half*>(dv.cv); chunk.start_pos = s.chunk_start;
    } else if (!s.segs.empty()) {
        chunk.k = reinterpret_cast<__half*>(dv.ck); chunk.v = reinterpret_cast<__half*>(dv.cv);
        chunk.num_segs = int(s.segs.size());
        for (size_t i = 0; i < s.segs.size(); ++i) chunk.segs[i] = s.segs[i];
    }
    TreeVerifySpec tree{};
    if (s.tree) {
        tree.enabled = true; tree.tree_k = dv.tk; tree.tree_v = dv.tv; tree.max_tree_T = dv.max_tree_T;
        tree.tree_layer = s.sliding ? LL_ABS : GL_ABS;
        tree.prefix_len = dv.d_tp; tree.group_base = dv.d_tb; tree.group_len = dv.d_tl; tree.tree_mask = dv.d_tm;
    }
    CUDA_CHECK(cudaMemset(dv.out, 0xff, size_t(T) * qh * 128 * 2));  // NaN pattern: rows never written would show
    const int layer = s.sliding ? LL : GL;
    if ((s.single_chunk || s.segs.size() == 8 || s.use_staged) && s.splits == 1) {
        EXPECT(launch_staged_int8(dv.q, dv.out, dv.d_slots, dv.d_pos, T, qh, layer, s.sliding,
                                   cache, chunk, dv.scratch, size_t(dv.q_cap)*16*dv.H*8*132*4, s.staged_sm, nullptr), "stage");
    } else {
        auto launch = [&](cudaStream_t stream) {
            launch_attention_gqa16(reinterpret_cast<const __half*>(dv.q), dv.out, dv.d_slots, dv.d_pos, T, qh,
                                   layer, s.sliding, cache, s.sliding ? chunk : SlidingChunkBuffer{}, s.splits,
                                   dv.scratch, stream, s.bq, tree, s.use_groups ? dv.d_groups : nullptr,
                                   s.use_groups ? int(s.groups.size()) : 0);
        };
        if (s.bq == 16 && s.splits == 2) {
            cudaStream_t stream;
            cudaGraph_t graph;
            cudaGraphExec_t exec;
            CUDA_CHECK(cudaStreamCreate(&stream));
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            launch(stream);
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
            CUDA_CHECK(cudaGraphLaunch(exec, stream));
            CUDA_CHECK(cudaGraphLaunch(exec, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaGraphExecDestroy(exec));
            CUDA_CHECK(cudaGraphDestroy(graph));
            CUDA_CHECK(cudaStreamDestroy(stream));
        } else launch(nullptr);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());
    std::vector<bf16> out_h(size_t(T) * qh * 128);
    CUDA_CHECK(cudaMemcpy(out_h.data(), dv.out, out_h.size() * 2, cudaMemcpyDeviceToHost));
    Stats ls;
    long nonfinite = 0;
    for (int t = 0; t < T; ++t)
        for (int hq = 0; hq < qh; ++hq) {
            std::vector<double> g(128);
            for (int d = 0; d < 128; ++d) {
                const float v = __bfloat162float(out_h[(size_t(t) * qh + hq) * 128 + d]);
                if (!std::isfinite(v)) ++nonfinite;
                g[d] = v;
            }
            const int kh = hq / 16;
            const QE& qe = qenc(t, hq, int(s.name.size()));
            const RefOut r = reference(qe, expected_keys(s, t, kh), !s.sliding);
            const double cb = cosine(g, r.B), ca = cosine(g, r.A), cc = cosine(g, r.C);
            ls.min_cb = std::min(ls.min_cb, cb); ls.min_ca = std::min(ls.min_ca, ca); ls.min_cc = std::min(ls.min_cc, cc);
            ls.max_rel_b = std::max(ls.max_rel_b, relerr(g, r.B)); ls.max_rel_a = std::max(ls.max_rel_a, relerr(g, r.A));
            ++ls.rows;
            if (std::getenv("NVB_DEBUG_ROWS") && relerr(g, r.A) > 0.05) std::printf("    row=%d head=%d keys=%zu relA=%.4f relB=%.4f cosC=%.4f\n", t, hq, expected_keys(s, t, kh).size(), relerr(g, r.A), relerr(g, r.B), cc);
        }
    // B: kernel arithmetic vs exact emulation; A: whole pipeline vs FP64 on the stored (dequantized) values;
    // C: vs FP64 on the original floats. C is gated only for INT8 window layers with a moderate softmax: the
    // INT4 global layers are trained-for formats and quantize isotropic synthetic Gaussians coarsely (reported only).
    const bool gate_c = s.sliding && g_qamp <= 1.0f;
    const bool ok = nonfinite == 0 && ls.min_cb >= 0.9999 && ls.min_ca >= 0.995 && (!gate_c || ls.min_cc >= 0.995) && ls.max_rel_b <= 0.01 && ls.max_rel_a <= 0.12;
    if (verbose)
        std::printf("  %-44s %s rows=%ld cos(B)=%.6f cos(A)=%.6f cos(C,fp)=%.6f relB=%.4f relA=%.4f nonfinite=%ld\n",
                    s.name.c_str(), ok ? "ok  " : "FAIL", ls.rows, ls.min_cb, ls.min_ca, ls.min_cc, ls.max_rel_b, ls.max_rel_a, nonfinite);
    if (!ok) { ++g_fail; st.bad = true; }
    st.min_cb = std::min(st.min_cb, ls.min_cb); st.min_ca = std::min(st.min_ca, ls.min_ca); st.min_cc = std::min(st.min_cc, ls.min_cc);
    st.max_rel_b = std::max(st.max_rel_b, ls.max_rel_b); st.max_rel_a = std::max(st.max_rel_a, ls.max_rel_a); st.rows += ls.rows;
    return ok;
}

// decode: one row per slot at position len-1 (so the slot holds `len` cached positions)
static Scenario decode_scn(const std::string& name, int H, bool sliding, const std::vector<int>& lens, int splits) {
    Scenario s; s.name = name; s.H = H; s.sliding = sliding; s.splits = splits; s.bq = 1; s.slot_len = lens;
    for (size_t i = 0; i < lens.size(); ++i) { s.row_slot.push_back(int(i)); s.row_pos.push_back(lens[i] - 1); }
    return s;
}

int main() {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    const int sm_count = prop.multiProcessorCount;
    std::printf("test_attn_int8 on %s (SM %d.%d, %d SMs)\n", prop.name, prop.major, prop.minor, sm_count);
    if (!kv_int8_device_ok(prop.major, prop.minor)) {
        std::printf("test_attn_int8: SKIP (INT4/INT8 KV kernels target sm_86/sm_87/sm_89 only; current device is SM %d.%d)\n",
                    prop.major, prop.minor);
        return 0;
    }
    if (!int8_kv_kernel_image_available()) {
        std::printf("test_attn_int8: SKIP (no compatible CUDA kernel image for SM %d.%d in this build; rebuild with CMAKE_CUDA_ARCHITECTURES including %d%d or 80)\n",
                    prop.major, prop.minor, prop.major, prop.minor);
        return 0;
    }
    if (const char* e = std::getenv("NVB_QAMP")) g_qamp = std::atof(e);
    if (const char* e = std::getenv("NVB_VSIGMA")) g_vsigma = std::atof(e);
    if (const char* e = std::getenv("NVB_VOUT")) g_vout = std::atof(e);
    std::mt19937 rng(7);
    Stats total;
    Dev dv;
    dv.alloc(2, 14, 14 * 80, 1030);

    const std::vector<int> lens_a = {1, 31, 32, 33, 63, 64, 65, 100, 2047, 2048, 2080, 2081};
    std::printf("[decode global, BQ=1]\n");
    for (int sp : {1, 2, 8}) run_scenario(decode_scn("global decode splits=" + std::to_string(sp), 2, false, lens_a, sp), dv, total, rng);
    std::printf("[decode sliding, BQ=1]\n");
    const std::vector<int> lens_b = {1, 31, 32, 33, 63, 64, 65, 2047, 2048, 2049, 2079, 2080, 2081, 4200};
    for (int sp : {1, 2, 8}) run_scenario(decode_scn("sliding decode splits=" + std::to_string(sp), 2, true, lens_b, sp), dv, total, rng);

    // H = 1 (TP2 shard)
    {
        Dev d1; d1.alloc(1, 14, 14 * 80, 140);
        std::printf("[H=1]\n");
        run_scenario(decode_scn("H=1 global decode splits=2", 1, false, lens_a, 2), d1, total, rng);
        run_scenario(decode_scn("H=1 sliding decode splits=2", 1, true, lens_b, 2), d1, total, rng);
        d1.release();
    }

    // grouped decode rows (BQ = 4, 8): consecutive positions of one slot (verify widths)
    for (int bq : {4, 8, 16}) {
        for (bool sl : {false, true}) {
            if (sl && bq == 16) continue;
            Scenario s; s.name = std::string(sl ? "sliding" : "global") + " grouped BQ=" + std::to_string(bq); s.H = 2; s.sliding = sl; s.bq = bq; s.splits = 2;
            s.slot_len = {2100, 77, 31, 2300};
            for (int sl_i = 0; sl_i < 4; ++sl_i)
                for (int j = 0; j < bq; ++j) { s.row_slot.push_back(sl_i); s.row_pos.push_back(s.slot_len[sl_i] - bq + j); }
            run_scenario(s, dv, total, rng);
        }
    }

    // packed prefill with chunk segments (global reads pool, sliding reads ring + chunk)
    for (bool sl : {false, true}) {
        Scenario s; s.name = std::string(sl ? "sliding" : "global") + " packed 8 segments + decode rows"; s.H = 2; s.sliding = sl; s.bq = 8; s.splits = 1;
        struct SegSpec { int slot, start, len; };
        const SegSpec specs[8] = {{0, 0, 7}, {1, 5, 40}, {2, 33, 70}, {3, 2100, 64}, {4, 0, 33}, {5, 2047, 9}, {6, 400, 130}, {7, 31, 2}};
        s.slot_len.assign(10, 0);
        int row = 0;
        for (int i = 0; i < 8; ++i) {
            s.segs.push_back({row, specs[i].len, specs[i].start, 0});
            for (int j = 0; j < specs[i].len; ++j) { s.row_slot.push_back(specs[i].slot); s.row_pos.push_back(specs[i].start + j); }
            s.slot_len[specs[i].slot] = specs[i].start + specs[i].len;
            row += specs[i].len;
            if (i == 3) {  // a decode row between segments (not in any segment): reads ring/pool only
                s.row_slot.push_back(8); s.row_pos.push_back(300); s.slot_len[8] = 301; ++row;
            }
        }
        // groups: same rule as model.cu (consecutive rows, same slot/seg, up to 8)
        auto seg_of = [&](int t) { for (size_t i = 0; i < s.segs.size(); ++i) if (t >= s.segs[i].row0 && t < s.segs[i].row0 + s.segs[i].len) return int(i); return -1; };
        const int T = int(s.row_slot.size());
        for (int t = 0; t < T;) {
            int e = t + 1;
            while (e < T && e < t + 8 && s.row_slot[e] == s.row_slot[t] && s.row_pos[e] == s.row_pos[t] + e - t && seg_of(e) == seg_of(t)) ++e;
            s.groups.push_back({t, e - t});
            t = e;
        }
        s.use_groups = true;
        for (int sp : {1, 2}) { s.splits = sp; s.name = std::string(sl ? "sliding" : "global") + " packed segs splits=" + std::to_string(sp); run_scenario(s, dv, total, rng); }
        if (sl) {  // single contiguous chunk (use_sliding_chunk): one slot, start 2100, 90 rows
            Scenario c; c.name = "sliding single chunk"; c.H = 2; c.sliding = true; c.bq = 8; c.splits = 2; c.single_chunk = true; c.chunk_start = 2100;
            c.slot_len = {2190};
            for (int j = 0; j < 90; ++j) { c.row_slot.push_back(0); c.row_pos.push_back(2100 + j); }
            run_scenario(c, dv, total, rng);
        }
    }

    for (int end : {32767, 32768, 32769, 32799}) {
        Scenario c;
        c.name = "global staged " + std::to_string(end);
        c.H = 2; c.bq = 8; c.single_chunk = true; c.chunk_start = end - 16;
        c.slot_len = {end};
        for (int j = c.chunk_start; j < end; ++j) { c.row_slot.push_back(0); c.row_pos.push_back(j); }
        run_scenario(c, dv, total, rng);
    }
    {
        Scenario c;
        c.name = "sliding staged";
        c.H = 2; c.bq = 8; c.single_chunk = true; c.sliding = true; c.chunk_start = 2101;
        c.slot_len = {2229};
        for (int j = 2101; j < 2229; ++j) { c.row_slot.push_back(0); c.row_pos.push_back(j); }
        run_scenario(c, dv, total, rng);
    }
    // packed prefill mixing staged long segments with short/deep split-KV direct segments and decode rows.
    // sm_count = 0 stages every eligible segment; the real SM count and 128 shift which segments are split.
    {
        Dev dm; dm.q_cap = dm.chunk_cap = 1536; dm.alloc(2, 14, 14 * 100, 1030);
        for (bool sl : {false, true})
            for (int sm : {sm_count, 128}) {
                Scenario s; s.name = std::string(sl ? "sliding" : "global") + " staged+split packed sm=" + std::to_string(sm);
                s.H = 2; s.sliding = sl; s.bq = 8; s.splits = 1; s.use_staged = true; s.staged_sm = sm;
                struct SegSpec { int slot, start, len; };   // -1 slot: a decode row at `start`
                const SegSpec specs[] = {{0, 100, 600}, {-9, 200, 1}, {1, 3000, 20}, {2, 2500, 100}, {-10, 77, 1},
                                         {3, 20, 190}, {4, 400, 130}, {5, 1200, 300}, {6, 5, 9}};
                s.slot_len.assign(11, 0);
                int row = 0;
                for (const auto& sp : specs) {
                    if (sp.slot < 0) {
                        s.row_slot.push_back(-sp.slot); s.row_pos.push_back(sp.start); s.slot_len[-sp.slot] = sp.start + 1; ++row;
                        continue;
                    }
                    s.segs.push_back({row, sp.len, sp.start, 0});
                    for (int j = 0; j < sp.len; ++j) { s.row_slot.push_back(sp.slot); s.row_pos.push_back(sp.start + j); }
                    s.slot_len[sp.slot] = sp.start + sp.len;
                    row += sp.len;
                }
                run_scenario(s, dm, total, rng);
            }
        dm.release();
    }
    // tree verify: two slots x groups (siblings), accepted-branch commit afterwards
    for (bool sl : {false, true}) {
        for (int bq : {1, 4, 8, 16}) {
            if (sl && bq == 16) continue;
            for (int sp : {1, 2, 8}) {
                Scenario s; s.name = std::string(sl ? "sliding" : "global") + " tree BQ=" + std::to_string(bq) + " splits=" + std::to_string(sp);
                s.H = 2; s.sliding = sl; s.bq = bq; s.splits = sp; s.tree = true;
                const int prefixes[2] = {sl ? 2100 : 97, 33};
                s.slot_len = {prefixes[0], prefixes[1]};
                int row = 0;
                for (int g = 0; g < 2; ++g) {
                    const int len = 16;  // 16-node tree: depth = node index / 4 pattern, mask = ancestors
                    for (int j = 0; j < len; ++j) {
                        const int depth = j < 1 ? 0 : (j < 5 ? 1 : (j < 11 ? 2 : 3));
                        uint16_t mask = uint16_t(1u << j);
                        // ancestors: node 0 is the root; nodes 1..4 children of root; 5..10 children of 1..4; 11..15 of 5..
                        if (j >= 1) mask |= 1u;
                        if (j >= 5 && j < 11) mask |= uint16_t(1u << (1 + (j - 5) % 4));
                        if (j >= 11) { const int a = 5 + (j - 11) % 6; mask |= uint16_t(1u << a); mask |= uint16_t(1u << (1 + (a - 5) % 4)); }
                        s.row_slot.push_back(g);
                        s.row_pos.push_back(prefixes[g] + depth);
                        s.t_prefix.push_back(prefixes[g]); s.t_base.push_back(row - j); s.t_len.push_back(len); s.t_mask.push_back(mask); s.t_group.push_back(g);
                        ++row;
                    }
                }
                run_scenario(s, dv, total, rng);
            }
        }
    }
    // zero-prefix tree (suffix assigned once) and short group
    {
        Scenario s; s.name = "global tree prefix=0 group_len=5"; s.H = 2; s.sliding = false; s.bq = 1; s.splits = 4; s.tree = true; s.slot_len = {0};
        for (int j = 0; j < 5; ++j) {
            s.row_slot.push_back(0); s.row_pos.push_back(j == 0 ? 0 : 1); s.t_prefix.push_back(0); s.t_base.push_back(0); s.t_len.push_back(5);
            s.t_mask.push_back(j == 0 ? 1 : uint16_t(1 | (1 << j))); s.t_group.push_back(0);
        }
        run_scenario(s, dv, total, rng);
    }
    dv.release();

    // ---- write kernel, commits, tail copy ---------------------------------------------------------------
    {
        std::printf("[write kernel / commits / tail copy]\n");
        Dev w; w.alloc(2, 4, 40, 70);
        const int H = 2, qh_n = 32, T = 5;
        // random bf16 qkvg rows (q | k | v | g)
        const int qd = qh_n * 128, kd = H * 128;
        std::vector<bf16> in_h(size_t(T) * (2 * qd + 2 * kd));
        std::mt19937 r2(5);
        std::normal_distribution<float> nd(0, 1);
        for (auto& x : in_h) x = __float2bfloat16(nd(r2) * 2.0f);
        bf16* d_in; CUDA_CHECK(cudaMalloc(&d_in, in_h.size() * 2));
        CUDA_CHECK(cudaMemcpy(d_in, in_h.data(), in_h.size() * 2, cudaMemcpyHostToDevice));
        std::vector<int32_t> slots = {0, 1, 1, 2, 3}, poss = {0, 5, 2090, 33, 31};
        std::vector<int32_t> bt_h(4 * 70);
        for (int i = 0; i < 4 * 70; ++i) bt_h[i] = (i * 7) % 40;
        CUDA_CHECK(cudaMemcpy(w.bt, bt_h.data(), bt_h.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(w.pool, 0, size_t(w.num_blocks) * global_block_bytes_int8(H)));
        CUDA_CHECK(cudaMemset(w.ring, 0, size_t(w.slots) * local_slot_bytes_int8(H)));
        CUDA_CHECK(cudaMemcpy(w.d_slots, slots.data(), T * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(w.d_pos, poss.data(), T * 4, cudaMemcpyHostToDevice));
        AttentionCache cache = make_cache(w);
        const float theta = 10000.0f, eps = 1e-5f, qs = 3.87f;
        // CPU reference of norm + rope in double
        std::vector<bf16> in_kv_h(size_t(T) * 2 * kd);  // KV-only projection layout (sparse last layer): [k | v]
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < 2 * kd; ++i) in_kv_h[size_t(t) * 2 * kd + i] = in_h[size_t(t) * (2 * qd + 2 * kd) + qd + i];
        bf16* d_in_kv; CUDA_CHECK(cudaMalloc(&d_in_kv, in_kv_h.size() * 2));
        CUDA_CHECK(cudaMemcpy(d_in_kv, in_kv_h.data(), in_kv_h.size() * 2, cudaMemcpyHostToDevice));
        bool ref_with_q = true;
        auto ref_row = [&](int t, bool is_q, int head, bool is_v, double* x) {
            const int qd_r = ref_with_q ? qd : 0;
            const bf16* row = ref_with_q ? &in_h[size_t(t) * (2 * qd + 2 * kd)] : &in_kv_h[size_t(t) * 2 * kd];
            const bf16* src = is_v ? row + qd_r + kd + head * 128 : (is_q ? row + head * 128 : row + qd_r + head * 128);
            double ss = 0;
            for (int d = 0; d < 128; ++d) { x[d] = __bfloat162float(src[d]); ss += x[d] * x[d]; }
            if (is_v) return;
            const double inv = 1.0 / std::sqrt(ss / 128.0 + eps) * (is_q ? qs : 1.0);
            for (int d = 0; d < 128; ++d) x[d] *= inv;
            double y[128];
            for (int d = 0; d < 128; ++d) {
                const int dm = d & 63;
                const double invf = std::pow(double(theta), -2.0 * dm / 128.0);
                const double ang = double(poss[t]) * invf;
                const double other = d < 64 ? -x[d + 64] : x[d - 64];
                y[d] = x[d] * std::cos(ang) + other * std::sin(ang);
            }
            // partner for d<64 is d+64 with sign -, and for d>=64 partner d-64 with +  (matches lane^16 pairing)
            for (int d = 0; d < 128; ++d) x[d] = y[d];
        };
        for (int mode = 0; mode < 4; ++mode) {
            const bool sliding = mode & 1, with_q = !(mode & 2);
            CUDA_CHECK(cudaMemset(w.pool, 0, size_t(w.num_blocks) * global_block_bytes_int8(H)));
            CUDA_CHECK(cudaMemset(w.ring, 0, size_t(w.slots) * local_slot_bytes_int8(H)));
            const int layer = sliding ? LL : GL;
            ref_with_q = with_q;
            launch_qk_norm_rope_kv_store(with_q ? d_in : d_in_kv, with_q ? reinterpret_cast<__half*>(w.q) : nullptr, w.d_slots, w.d_pos, T, with_q ? qh_n : 0, H, layer, sliding, theta, eps, qs, cache,
                                         SlidingChunkBuffer{}, nullptr, TreeVerifySpec{});
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaGetLastError());
            std::vector<uint8_t> pool_h(size_t(w.num_blocks) * global_block_bytes_int8(H)), ring_h(size_t(w.slots) * local_slot_bytes_int8(H));
            CUDA_CHECK(cudaMemcpy(pool_h.data(), w.pool, pool_h.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ring_h.data(), w.ring, ring_h.size(), cudaMemcpyDeviceToHost));
            double worst_k = 0, worst_v = 0;
            int bad = 0;
            for (int t = 0; t < T; ++t)
                for (int h = 0; h < H; ++h)
                    for (int kv = 0; kv < 2; ++kv) {
                        double ref[128], got[128];
                        ref_row(t, false, h, kv == 1, ref);
                        float sc;
                        int8_t c8[128];
                        if (!sliding) {
                            const int blk = bt_h[size_t(slots[t]) * 70 + (poss[t] >> 5)];
                            const uint8_t* rec = &pool_h[size_t(blk) * global_block_bytes_int8(H) + global_record_off_int8(0, layer, kv, poss[t] & 31, h, H)];
                            sc = kv_g4_widen(rec, c8);
                        } else {
                            const uint8_t* pl = &ring_h[size_t(slots[t]) * local_slot_bytes_int8(H) + ring_plane_off_int8(0, layer, kv, H)];
                            const size_t ri = plane_row_index(ring_row_of_pos(poss[t]), h, H);
                            std::memcpy(c8, pl + kv_i8_data_off(ri), 128);
                            std::memcpy(&sc, pl + kv_i8_scale_off(kKvLocalRingStride, H, ri), 4);
                        }
                        double e = 0, n = 0;
                        for (int d = 0; d < 128; ++d) { got[d] = double(sc) * c8[d]; e = std::max(e, std::fabs(got[d] - ref[d])); n = std::max(n, std::fabs(ref[d])); }
                        (kv ? worst_v : worst_k) = std::max(kv ? worst_v : worst_k, e / (n + 1e-9));
                        if (e / (n + 1e-9) > (sliding ? 0.02 : 0.30)) ++bad;
                    }
            std::printf("  write %s q_heads=%d : max|err|/max|x|  K=%.4f V=%.4f  bad_rows=%d\n", sliding ? "sliding" : "global ", with_q ? qh_n : 0, worst_k, worst_v, bad);
            EXPECT(bad == 0, "write kernel reconstruction");
            if (with_q) {
                std::vector<uint8_t> q_h(kv_i8_plane_bytes(w.q_cap, qh_n));
                CUDA_CHECK(cudaMemcpy(q_h.data(), w.q, q_h.size(), cudaMemcpyDeviceToHost));
                double wq = 0;
                for (int t = 0; t < T; ++t)
                    for (int hq = 0; hq < qh_n; ++hq) {
                        double ref[128];
                        ref_row(t, true, hq, false, ref);
                        const size_t i = size_t(t) * qh_n + hq;
                        float sc; std::memcpy(&sc, &q_h[kv_i8_scale_off(w.q_cap, qh_n, i)], 4);
                        double e = 0, n = 0;
                        for (int d = 0; d < 128; ++d) { e = std::max(e, std::fabs(double(sc) * int8_t(q_h[kv_i8_data_off(i) + d]) - ref[d])); n = std::max(n, std::fabs(ref[d])); }
                        wq = std::max(wq, e / (n + 1e-9));
                    }
                std::printf("         Q quant max|err|/max|x| = %.4f\n", wq);
                EXPECT(wq < 0.02, "Q quant");
            }
        }
        CUDA_CHECK(cudaFree(d_in));
        CUDA_CHECK(cudaFree(d_in_kv));

        // commit sliding chunk -> ring (segment at row0=3, start 2075, T=2100 > 2080)
        {
            const int crow0 = 3, start = 2075, Tn = 2100;
            std::vector<uint8_t> ck_h(kv_i8_plane_bytes(w.chunk_cap, H), 0), cv_h(ck_h.size(), 0);
            Dev c2; c2.chunk_cap = 2200; c2.alloc(2, 2, 4, 70);
            ck_h.assign(kv_i8_plane_bytes(c2.chunk_cap, H), 0); cv_h = ck_h;
            std::mt19937 r3(11);
            for (auto& b : ck_h) b = uint8_t(r3());
            for (auto& b : cv_h) b = uint8_t(r3());
            CUDA_CHECK(cudaMemcpy(c2.ck, ck_h.data(), ck_h.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(c2.cv, cv_h.data(), cv_h.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(c2.ring, 0, size_t(2) * local_slot_bytes_int8(H)));
            launch_commit_sliding_chunk_int8(c2.ck + 0, c2.cv + 0, c2.chunk_cap, crow0, c2.ring, 1, 7, H, start, Tn - crow0 > 0 ? Tn - crow0 : Tn, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize()); CUDA_CHECK(cudaGetLastError());
            std::vector<uint8_t> ring_h(size_t(2) * local_slot_bytes_int8(H));
            CUDA_CHECK(cudaMemcpy(ring_h.data(), c2.ring, ring_h.size(), cudaMemcpyDeviceToHost));
            const int count = Tn - crow0;  // rows crow0 .. crow0+count-1 hold positions start .. start+count-1
            const int keep = std::min(count, kKvLocalRingStride);
            long bad = 0;
            for (int kv = 0; kv < 2; ++kv)
                for (int i = count - keep; i < count; ++i)
                    for (int h = 0; h < H; ++h) {
                        const uint8_t* pl = &ring_h[local_slot_bytes_int8(H) + ring_plane_off_int8(0, 7, kv, H)];
                        const uint8_t* ch = kv ? cv_h.data() : ck_h.data();
                        const size_t ri = plane_row_index(ring_row_of_pos(start + i), h, H), si = plane_row_index(crow0 + i, h, H);
                        bad += std::memcmp(pl + kv_i8_data_off(ri), ch + kv_i8_data_off(si), 128) != 0;
                        bad += std::memcmp(pl + kv_i8_scale_off(kKvLocalRingStride, H, ri), ch + kv_i8_scale_off(c2.chunk_cap, H, si), 4) != 0;
                    }
            // untouched slot 0 and other layers stay zero
            for (size_t i = 0; i < local_slot_bytes_int8(H); i += 4099) bad += ring_h[i] != 0;
            std::printf("  commit_sliding_chunk (T=%d>2080, wrap): mismatches=%ld\n", count, bad);
            EXPECT(bad == 0, "commit chunk");
            c2.release();
        }

        // tail gather/scatter vs host emulation
        {
            Dev t2; t2.alloc(2, 3, 4, 70);
            std::vector<uint8_t> ring_h(size_t(3) * local_slot_bytes_int8(H));
            std::mt19937 r4(3);
            for (auto& b : ring_h) b = uint8_t(r4());
            for (int len : {1, 33, 2047, 2048, 2049, 2080, 2081, 5000}) {
                CUDA_CHECK(cudaMemcpy(t2.ring, ring_h.data(), ring_h.size(), cudaMemcpyHostToDevice));
                const size_t tb = local_tail_bytes_int8(len, H);
                uint8_t* d_stage; CUDA_CHECK(cudaMalloc(&d_stage, tb + 16)); CUDA_CHECK(cudaMemset(d_stage, 0, tb + 16));
                launch_copy_ring_tail_int8(t2.ring, d_stage, 1, len, H, false, nullptr);
                CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<uint8_t> stage_gpu(tb), stage_cpu(tb);
                CUDA_CHECK(cudaMemcpy(stage_gpu.data(), d_stage, tb, cudaMemcpyDeviceToHost));
                std::vector<uint8_t> ring_copy = ring_h;
                copy_local_tail_int8_host(ring_copy.data(), stage_cpu.data(), 1, len, H, false);
                const bool g_ok = stage_gpu == stage_cpu;
                // scatter into slot 2 (cleared) and compare to CPU emulation
                std::vector<uint8_t> clear(ring_h.size(), 0);
                CUDA_CHECK(cudaMemcpy(t2.ring, clear.data(), clear.size(), cudaMemcpyHostToDevice));
                launch_copy_ring_tail_int8(t2.ring, d_stage, 2, len, H, true, nullptr);
                CUDA_CHECK(cudaDeviceSynchronize()); CUDA_CHECK(cudaGetLastError());
                std::vector<uint8_t> after(ring_h.size()), cpu_after(ring_h.size(), 0);
                CUDA_CHECK(cudaMemcpy(after.data(), t2.ring, after.size(), cudaMemcpyDeviceToHost));
                copy_local_tail_int8_host(cpu_after.data(), stage_cpu.data(), 2, len, H, true);
                const bool s_ok = after == cpu_after;
                std::printf("  ring tail len=%-5d gather %s scatter %s (%zu bytes)\n", len, g_ok ? "ok" : "FAIL", s_ok ? "ok" : "FAIL", tb);
                EXPECT(g_ok && s_ok, "tail copy len=%d", len);
                cudaFree(d_stage);
            }
            t2.release();
        }
        w.release();
    }

    // ---- tree commit: accepted branch bytes land in pool / ring unchanged -------------------------------------
    {
        Dev c; c.alloc(2, 3, 30, 70);
        const int H = 2;
        std::vector<int32_t> bt_h(3 * 70);
        for (int i = 0; i < 3 * 70; ++i) bt_h[i] = (i * 11 + 3) % 30;
        CUDA_CHECK(cudaMemcpy(c.bt, bt_h.data(), bt_h.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(c.pool, 0, size_t(30) * global_block_bytes_int8(H)));
        CUDA_CHECK(cudaMemset(c.ring, 0, size_t(3) * local_slot_bytes_int8(H)));
        std::vector<uint8_t> tk_h(tree_plane_bytes_int8(c.max_tree_T, H)), tv_h(tk_h.size());
        std::mt19937 r5(9);
        for (auto& b : tk_h) b = uint8_t(r5());
        for (auto& b : tv_h) b = uint8_t(r5());
        CUDA_CHECK(cudaMemcpy(c.tk, tk_h.data(), tk_h.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(c.tv, tv_h.data(), tv_h.size(), cudaMemcpyHostToDevice));
        std::vector<TreeCommitItem> items = {{5, 1, 100}, {9, 1, 101}, {17, 2, 2085}, {3, 0, 31}, {40, 2, 32}};
        TreeCommitItem* d_items; CUDA_CHECK(cudaMalloc(&d_items, items.size() * sizeof(TreeCommitItem)));
        CUDA_CHECK(cudaMemcpy(d_items, items.data(), items.size() * sizeof(TreeCommitItem), cudaMemcpyHostToDevice));
        AttentionCache cache = make_cache(c);
        launch_commit_tree_kv(c.tk, c.tv, c.max_tree_T, d_items, int(items.size()), cache, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize()); CUDA_CHECK(cudaGetLastError());
        std::vector<uint8_t> pool_h(size_t(30) * global_block_bytes_int8(H)), ring_h(size_t(3) * local_slot_bytes_int8(H));
        CUDA_CHECK(cudaMemcpy(pool_h.data(), c.pool, pool_h.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ring_h.data(), c.ring, ring_h.size(), cudaMemcpyDeviceToHost));
        long bad = 0, checked = 0;
        for (const auto& it : items)
            for (int layer = 0; layer < kNumLayers; ++layer)
                for (int kv = 0; kv < 2; ++kv)
                    for (int h = 0; h < H; ++h) {
                        const uint8_t* base = (kv ? tv_h.data() : tk_h.data()) + size_t(layer) * tree_layer_bytes_int8(c.max_tree_T, H);
                        const size_t si = plane_row_index(it.src_row, h, H);
                        if ((layer + 1) % 4 == 0) {
                            const int blk = bt_h[size_t(it.slot) * 70 + (it.pos >> 5)];
                            const uint8_t* dst = &pool_h[size_t(blk) * global_block_bytes_int8(H) + global_record_off_int8(0, layer / 4, kv, it.pos & 31, h, H)];
                            bad += std::memcmp(dst, base + 80 * si, 80) != 0;
                        } else {
                            const int ll = layer - layer / 4;
                            const uint8_t* pl = &ring_h[size_t(it.slot) * local_slot_bytes_int8(H) + ring_plane_off_int8(0, ll, kv, H)];
                            const size_t ri = plane_row_index(ring_row_of_pos(it.pos), h, H);
                            bad += std::memcmp(pl + kv_i8_data_off(ri), base + kv_i8_data_off(si), 128) != 0;
                            bad += std::memcmp(pl + kv_i8_scale_off(kKvLocalRingStride, H, ri), base + kv_i8_scale_off(c.max_tree_T, H, si), 4) != 0;
                        }
                        ++checked;
                    }
        std::printf("[tree commit] %ld planes checked, mismatches=%ld\n", checked, bad);
        EXPECT(bad == 0, "tree commit bytes");
        cudaFree(d_items);
        c.release();
    }

    std::printf("\nOVERALL rows=%ld  min cos(B emulation)=%.6f  min cos(A dequant FP64)=%.6f  min cos(C fp reference)=%.6f  max relB=%.4f max relA=%.4f\n",
                total.rows, total.min_cb, total.min_ca, total.min_cc, total.max_rel_b, total.max_rel_a);
    std::printf("%s (failures=%d)\n", g_fail ? "test_attn_int8: FAILED" : "test_attn_int8: OK", g_fail);
    return g_fail ? 1 : 0;
}
