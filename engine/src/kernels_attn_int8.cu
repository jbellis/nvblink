// SM86+ INT4(g32)/INT8 quantized-KV attention path. See kernels_attn_int8.cuh for provenance and
// kv_int8_layout.hpp for the byte contract.
#include "kernels_attn_int8.cuh"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace nvb {
namespace {

constexpr float kScaleLog2e = 0.08838834764831845f * 1.4426950408889634f;  // log2(e) / sqrt(128)

__device__ __forceinline__ int swiz8(int row, int col) { return col ^ ((row & 7) << 4); }

__device__ __forceinline__ float warp_max32(float v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, d));
    return v;
}
__device__ __forceinline__ float warp_sum32(float v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
    return v;
}

__device__ __forceinline__ int find_seg(const SlidingChunkBuffer& chunk, int row) {
    if (!chunk.k) return -1;
    if (!chunk.num_segs) return 0;
    for (int s = 0; s < chunk.num_segs; ++s)
        if (row >= chunk.segs[s].row0 && row < chunk.segs[s].row0 + chunk.segs[s].len) return s;
    return -1;
}

// ---- write kernel ---------------------------------------------------------------------------

// Window row: one warp, lane owns dims 4*lane..4*lane+3. Writes 128 INT8 codes and the float scale.
__device__ __forceinline__ void store_local_row(uint8_t* data, float* scale, const float (&x)[4], bool is_v, int lane) {
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(x[j]));
    amax = warp_max32(amax);
    const float s = kv_i8_scale(amax, is_v);
    const float inv = __frcp_rn(s);
    uint32_t packed = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) packed |= (uint32_t(kv_i8_code(x[j], inv)) & 0xffu) << (8 * j);
    *reinterpret_cast<uint32_t*>(data + lane * 4) = packed;
    if (lane == 0) *scale = s;
}

// Global row: lanes 8g..8g+7 own group g. Writes the 80 B record.
__device__ __forceinline__ void store_global_row(uint8_t* rec, const float (&x)[4], bool is_v, int lane) {
    const int g = lane >> 3, q = lane & 7;
    float lo = fminf(fminf(x[0], x[1]), fminf(x[2], x[3]));
    float hi = fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3]));
#pragma unroll
    for (int d = 1; d <= 4; d <<= 1) {
        lo = fminf(lo, __shfl_xor_sync(0xffffffffu, lo, d));
        hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, d));
    }
    float d_g, o_g;
    kv_g4_group_params(lo, hi, &d_g, &o_g);
    uint32_t nib = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) nib |= uint32_t(kv_g4_code(x[j], d_g, o_g)) << (8 * j);
    float big = kv_g4_big(d_g, o_g);
    big = fmaxf(big, __shfl_xor_sync(0xffffffffu, big, 8));
    big = fmaxf(big, __shfl_xor_sync(0xffffffffu, big, 16));
    const float S = kv_up5(fmaxf(big * kKvInv127, is_v ? kKvVFloor : 0.0f));
    const uint32_t other = __shfl_down_sync(0xffffffffu, nib, 4);
    if (q < 4) *reinterpret_cast<uint32_t*>(rec + 16 * g + 4 * q) = nib | (other << 4);
    if (q == 0) *reinterpret_cast<uint32_t*>(rec + kKvGlobalCodeBytes + 4 * g) = kv_g4_word(d_g, o_g, S, g);
}

__global__ void qk_norm_rope_kv_store_int8_kernel(
    const bf16* __restrict__ in, uint8_t* __restrict__ q_out, const int32_t* __restrict__ slots,
    const int32_t* __restrict__ positions, int qh, int kh, int layer, bool sliding, float theta, float eps,
    float q_scale, AttentionCache cache, SlidingChunkBuffer chunk, TreeVerifySpec tree) {
#if NVB_INT8_KV_STUB
    // sm_90+ (or < sm_80) image: never selected on sm_90+ and never loadable on sm_8x; keep free of dead code/spills.
    __trap();
    return;
#endif
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int lane = threadIdx.x;
    const int qd = qh * kHeadDim;
    const int kd = kh * kHeadDim;
    const bf16* row = in + size_t(t) * (2 * qd + 2 * kd);

    const bool is_q = (h < qh);
    const int head = is_q ? h : (h - qh);
    const bf16* src = row + (is_q ? head * kHeadDim : (qd + head * kHeadDim));

    const uint2 src_vec = *reinterpret_cast<const uint2*>(src + lane * 4);
    const bf16* src4 = reinterpret_cast<const bf16*>(&src_vec);
    float x[4];
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        x[j] = __bfloat162float(src4[j]);
        sum += x[j] * x[j];
    }
    const float inv = rsqrtf(warp_sum32(sum) * (1.0f / float(kHeadDim)) + eps) * (is_q ? q_scale : 1.0f);
#pragma unroll
    for (int j = 0; j < 4; ++j) x[j] *= inv;

    if (theta != 0.0f) {
        const float pos_f = static_cast<float>(positions[t]);
        const int partner_lane = lane ^ 16;
        const bool is_first_half = (lane < 16);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d_mod = (lane & 15) * 4 + j;
            const float other = __shfl_sync(0xffffffffu, x[j], partner_lane);
            const float inv_freq = powf(theta, -2.0f * float(d_mod) * (1.0f / float(kHeadDim)));
            float sn, cs;
            __sincosf(pos_f * inv_freq, &sn, &cs);
            x[j] = x[j] * cs + (is_first_half ? -other : other) * sn;
        }
    }

    if (is_q) {
        const size_t i = size_t(t) * qh + head;
        float amax = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(x[j]));
        amax = warp_max32(amax);
        const float s = kv_q_scale(amax);
        const float rinv = __frcp_rn(s);
        uint32_t packed = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) packed |= (uint32_t(kv_i8_code(x[j], rinv)) & 0xffu) << (8 * j);
        *reinterpret_cast<uint32_t*>(q_out + kv_i8_data_off(i) + lane * 4) = packed;
        if (lane == 0) *reinterpret_cast<float*>(q_out + kv_i8_scale_off(size_t(cache.q_rows_cap), size_t(qh), i)) = s;
        return;
    }

    float vx[4];
    {
        const uint2 v_vec = *reinterpret_cast<const uint2*>(row + qd + kd + head * kHeadDim + lane * 4);
        const bf16* v4 = reinterpret_cast<const bf16*>(&v_vec);
#pragma unroll
        for (int j = 0; j < 4; ++j) vx[j] = __bfloat162float(v4[j]);
    }
    const int pos = positions[t];
    const int slot = slots[t];
    const size_t i = size_t(t) * kh + head;  // tree / chunk row index
    if (tree.enabled) {
        const int tl = tree.tree_layer >= 0 ? tree.tree_layer : layer;
        uint8_t* lk = reinterpret_cast<uint8_t*>(tree.tree_k) + size_t(tl) * tree_layer_bytes_int8(tree.max_tree_T, kh);
        uint8_t* lv = reinterpret_cast<uint8_t*>(tree.tree_v) + size_t(tl) * tree_layer_bytes_int8(tree.max_tree_T, kh);
        if (!sliding) {
            store_global_row(lk + kKvGlobalRecordBytes * i, x, false, lane);
            store_global_row(lv + kKvGlobalRecordBytes * i, vx, true, lane);
        } else {
            const size_t sb = kv_i8_scale_base(size_t(tree.max_tree_T), size_t(kh));
            store_local_row(lk + kv_i8_data_off(i), reinterpret_cast<float*>(lk + sb + 4 * i), x, false, lane);
            store_local_row(lv + kv_i8_data_off(i), reinterpret_cast<float*>(lv + sb + 4 * i), vx, true, lane);
        }
        return;
    }
    if (sliding) {
        if (find_seg(chunk, t) >= 0) {
            uint8_t* ck = reinterpret_cast<uint8_t*>(chunk.k);
            uint8_t* cv = reinterpret_cast<uint8_t*>(chunk.v);
            const size_t sb = kv_i8_scale_base(size_t(cache.chunk_rows_cap), size_t(kh));
            store_local_row(ck + kv_i8_data_off(i), reinterpret_cast<float*>(ck + sb + 4 * i), x, false, lane);
            store_local_row(cv + kv_i8_data_off(i), reinterpret_cast<float*>(cv + sb + 4 * i), vx, true, lane);
        } else {
            uint8_t* ring = reinterpret_cast<uint8_t*>(cache.local_ring);
            const size_t ri = plane_row_index(ring_row_of_pos(pos), head, kh);
            const size_t sb = kv_i8_scale_base(kKvLocalRingStride, size_t(kh));
            uint8_t* pk = ring + ring_plane_off_int8(size_t(slot), layer, 0, kh);
            uint8_t* pv = ring + ring_plane_off_int8(size_t(slot), layer, 1, kh);
            store_local_row(pk + kv_i8_data_off(ri), reinterpret_cast<float*>(pk + sb + 4 * ri), x, false, lane);
            store_local_row(pv + kv_i8_data_off(ri), reinterpret_cast<float*>(pv + sb + 4 * ri), vx, true, lane);
        }
        return;
    }
    const int block = cache.block_table[size_t(slot) * cache.max_blocks_per_slot + (pos >> 5)];
    uint8_t* pool = reinterpret_cast<uint8_t*>(cache.global_pool);
    store_global_row(pool + global_record_off_int8(size_t(block), layer, 0, pos & 31, head, kh), x, false, lane);
    store_global_row(pool + global_record_off_int8(size_t(block), layer, 1, pos & 31, head, kh), vx, true, lane);
}

// ---- commits ---------------------------------------------------------------------------------

// One block per chunk row; thread (h, lane) copies a head: lanes 0..7 K data, 8..15 V data, 16 K scale, 17 V scale.
__global__ void commit_sliding_chunk_int8_kernel(
    const uint8_t* __restrict__ chunk_k, const uint8_t* __restrict__ chunk_v, int chunk_rows, int row0,
    uint8_t* __restrict__ ring, int slot, int local_layer, int kv_heads, int start_pos, int t_begin, int count) {
#if NVB_INT8_KV_STUB
    // sm_90+ (or < sm_80) image: never selected on sm_90+ and never loadable on sm_8x; keep free of dead code/spills.
    __trap();
    return;
#endif
    const int idx = blockIdx.x;
    if (idx >= count) return;
    const int t = t_begin + idx;
    const int rr = ring_row_of_pos(start_pos + t);
    const int head = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (head >= kv_heads) return;
    const size_t si = plane_row_index(row0 + t, head, kv_heads);
    const size_t di = plane_row_index(rr, head, kv_heads);
    const size_t ssb = kv_i8_scale_base(size_t(chunk_rows), size_t(kv_heads));
    const size_t dsb = kv_i8_scale_base(kKvLocalRingStride, size_t(kv_heads));
    uint8_t* pk = ring + ring_plane_off_int8(size_t(slot), local_layer, 0, kv_heads);
    uint8_t* pv = ring + ring_plane_off_int8(size_t(slot), local_layer, 1, kv_heads);
    if (lane < 8) {
        *reinterpret_cast<uint4*>(pk + kv_i8_data_off(di) + 16 * lane) =
            *reinterpret_cast<const uint4*>(chunk_k + kv_i8_data_off(si) + 16 * lane);
    } else if (lane < 16) {
        *reinterpret_cast<uint4*>(pv + kv_i8_data_off(di) + 16 * (lane - 8)) =
            *reinterpret_cast<const uint4*>(chunk_v + kv_i8_data_off(si) + 16 * (lane - 8));
    } else if (lane == 16) {
        *reinterpret_cast<float*>(pk + dsb + 4 * di) = *reinterpret_cast<const float*>(chunk_k + ssb + 4 * si);
    } else if (lane == 17) {
        *reinterpret_cast<float*>(pv + dsb + 4 * di) = *reinterpret_cast<const float*>(chunk_v + ssb + 4 * si);
    }
}

// One block per (item, absolute layer): copies accepted packed bytes without re-quantizing.
__global__ void commit_tree_kv_int8_kernel(
    const uint8_t* __restrict__ tree_k, const uint8_t* __restrict__ tree_v, int max_tree_T,
    const TreeCommitItem* __restrict__ items, AttentionCache cache) {
#if NVB_INT8_KV_STUB
    // sm_90+ (or < sm_80) image: never selected on sm_90+ and never loadable on sm_8x; keep free of dead code/spills.
    __trap();
    return;
#endif
    const int item_idx = blockIdx.x / kNumLayers;
    const int layer = blockIdx.x % kNumLayers;
    const TreeCommitItem item = items[item_idx];
    const int lane = threadIdx.x;
    const int H = cache.local_kv_heads;
    const bool global = (layer + 1) % 4 == 0;
    const size_t lbase = size_t(layer) * tree_layer_bytes_int8(max_tree_T, H);
    uint8_t* pool = reinterpret_cast<uint8_t*>(cache.global_pool);
    uint8_t* ring = reinterpret_cast<uint8_t*>(cache.local_ring);
    for (int kh = 0; kh < H; ++kh)
        for (int kv = 0; kv < 2; ++kv) {
            const uint8_t* src = (kv ? tree_v : tree_k) + lbase;
            const size_t si = plane_row_index(item.src_row, kh, H);
            if (global) {
                const int gl = layer / 4;
                const int blk = cache.block_table[size_t(item.slot) * cache.max_blocks_per_slot + (item.pos >> 5)];
                uint8_t* dst = pool + global_record_off_int8(size_t(blk), gl, kv, item.pos & 31, kh, H);
                if (lane < 5) *reinterpret_cast<uint4*>(dst + 16 * lane) = *reinterpret_cast<const uint4*>(src + kKvGlobalRecordBytes * si + 16 * lane);
            } else {
                const int ll = layer - layer / 4;
                uint8_t* pl = ring + ring_plane_off_int8(size_t(item.slot), ll, kv, H);
                const size_t di = plane_row_index(ring_row_of_pos(item.pos), kh, H);
                const size_t ssb = kv_i8_scale_base(size_t(max_tree_T), size_t(H));
                const size_t dsb = kv_i8_scale_base(kKvLocalRingStride, size_t(H));
                if (lane < 8) *reinterpret_cast<uint4*>(pl + kv_i8_data_off(di) + 16 * lane) = *reinterpret_cast<const uint4*>(src + kv_i8_data_off(si) + 16 * lane);
                else if (lane == 8) *reinterpret_cast<float*>(pl + dsb + 4 * di) = *reinterpret_cast<const float*>(src + ssb + 4 * si);
            }
        }
}

// Ring tail gather/scatter. grid (78 planes, row-chunks); one warp per (row): lane copies a 4-byte word
// of the 128 B data; lane 0 copies the scale. The stage planes are only 4-byte aligned.
__global__ void copy_ring_tail_int8_kernel(uint8_t* __restrict__ ring, uint8_t* __restrict__ stage, int slot, int n,
                                           int start, int heads, bool restore) {
#if NVB_INT8_KV_STUB
    // sm_90+ (or < sm_80) image: never selected on sm_90+ and never loadable on sm_8x; keep free of dead code/spills.
    __trap();
    return;
#endif
    const int plane = blockIdx.x, layer = plane >> 1, kv = plane & 1;
    uint8_t* rp = ring + size_t(slot) * local_slot_bytes_int8(heads) + ring_plane_off_int8(0, layer, kv, heads);
    uint8_t* sp = stage + tail_plane_off_int8(layer, kv, n, heads);
    const size_t rsb = kv_i8_scale_base(kKvLocalRingStride, size_t(heads));
    const size_t ssb = kv_i8_scale_base(size_t(n), size_t(heads));
    const int lane = threadIdx.x & 31;
    for (int i = blockIdx.y * (blockDim.x >> 5) + (threadIdx.x >> 5); i < n; i += gridDim.y * (blockDim.x >> 5)) {
        const int rr = ring_row_of_pos(start + i);
        for (int h = 0; h < heads; ++h) {
            const size_t ri = plane_row_index(rr, h, heads), si = plane_row_index(i, h, heads);
            uint32_t* rd = reinterpret_cast<uint32_t*>(rp + kv_i8_data_off(ri));
            uint32_t* sd = reinterpret_cast<uint32_t*>(sp + kv_i8_data_off(si));
            if (restore) rd[lane] = sd[lane]; else sd[lane] = rd[lane];
            if (lane == 0) {
                float* rs = reinterpret_cast<float*>(rp + rsb + 4 * ri);
                float* ss = reinterpret_cast<float*>(sp + ssb + 4 * si);
                if (restore) *rs = *ss; else *ss = *rs;
            }
        }
    }
}

// ---- attention -------------------------------------------------------------------------------

__device__ __forceinline__ void i8_ld4(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, const void* p) {
    const unsigned x = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(x));
}

template <int BQ>
__device__ __forceinline__ void i8_barrier() {
    if constexpr (BQ == 1) __syncwarp(); else __syncthreads();
}

// Eight nibble codes (four low or four high codes, one per byte) -> four INT8 values (one per byte).
// (m*a + c + 32768) >> 8 per halfword never carries across halves; subtracting 128 gives the signed result.
__device__ __forceinline__ uint32_t widen4(uint32_t x, uint32_t word) {
    const uint32_t m = word & 0x1fffu;
    const uint32_t cb = ((word >> 16) + 0x8000u) & 0xffffu;
    const uint32_t bias = cb * 0x10001u;
    const uint32_t p0 = (x & 0x000f000fu) * m + bias;
    const uint32_t p1 = ((x >> 8) & 0x000f000fu) * m + bias;
    return __byte_perm(p0, p1, 0x7351) ^ 0x80808080u;
}
__device__ __forceinline__ float rec_row_scale(uint4 w) {
    return kv_u2f(((w.x >> 13 & 7u) | (w.y >> 13 & 7u) << 3 | (w.z >> 13 & 7u) << 6 | (w.w >> 13 & 7u) << 9) << 19);
}
__device__ __forceinline__ void transpose4x4(uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t& r0, uint32_t& r1,
                                             uint32_t& r2, uint32_t& r3) {
    const uint32_t t0 = __byte_perm(a, b, 0x5140), t1 = __byte_perm(a, b, 0x7362);
    const uint32_t t2 = __byte_perm(c, d, 0x5140), t3 = __byte_perm(c, d, 0x7362);
    r0 = __byte_perm(t0, t2, 0x5410);
    r1 = __byte_perm(t0, t2, 0x7632);
    r2 = __byte_perm(t1, t3, 0x5410);
    r3 = __byte_perm(t1, t3, 0x7632);
}

struct RowRef { const uint8_t* data; const float* scale; };

// Key tile of 32 rows in swizzled row-major INT8 smem plus per-key scales. rec_of(j) -> 80 B record or null.
template <int NT, typename F>
__device__ __forceinline__ void load_k_global(uint8_t (*sk)[128], float* sks, F rec_of) {
    for (int i = threadIdx.x; i < 512; i += NT) {
        const int j = i >> 4, g = (i >> 2) & 3, jq = i & 3;
        const uint8_t* rec = rec_of(j);
        uint32_t lo = 0, hi = 0;
        if (rec) {
            const uint32_t nib = *reinterpret_cast<const uint32_t*>(rec + 16 * g + 4 * jq);
            const uint32_t word = *reinterpret_cast<const uint32_t*>(rec + kKvGlobalCodeBytes + 4 * g);
            lo = widen4(nib & 0x0f0f0f0fu, word);
            hi = widen4((nib >> 4) & 0x0f0f0f0fu, word);
        }
        *reinterpret_cast<uint32_t*>(&sk[j][swiz8(j, 32 * g + 4 * jq)]) = lo;
        *reinterpret_cast<uint32_t*>(&sk[j][swiz8(j, 32 * g + 16 + 4 * jq)]) = hi;
    }
    if (threadIdx.x < 32) {
        const uint8_t* rec = rec_of(threadIdx.x);
        sks[threadIdx.x] = rec ? rec_row_scale(*reinterpret_cast<const uint4*>(rec + kKvGlobalCodeBytes)) : 0.0f;
    }
}
template <int NT, typename F>
__device__ __forceinline__ void load_k_local(uint8_t (*sk)[128], float* sks, F row_of) {
    for (int i = threadIdx.x; i < 256; i += NT) {
        const int j = i >> 3, c = i & 7;
        const RowRef r = row_of(j);
        uint4 v = make_uint4(0, 0, 0, 0);
        if (r.data) v = *reinterpret_cast<const uint4*>(r.data + 16 * c);
        *reinterpret_cast<uint4*>(&sk[j][swiz8(j, 16 * c)]) = v;
    }
    if (threadIdx.x < 32) {
        const RowRef r = row_of(threadIdx.x);
        sks[threadIdx.x] = r.data ? *r.scale : 0.0f;
    }
}

// V tile transposed: svt[dim][slot] with slot = (h>>1)*16 + tg*4 + (h&1)*2 + j for key h*8 + tg*2 + j, so the
// PV B fragment of an n8 tile is two 32-bit words. Words are swizzled by ((dim>>2)&1)*16 bytes.
__device__ __forceinline__ void store_vt_word(uint8_t (*svt)[32], int dim, int hp, int tg, uint32_t w) {
    *reinterpret_cast<uint32_t*>(&svt[dim][((hp ^ ((dim >> 2) & 1)) << 4) + tg * 4]) = w;
}
__device__ __forceinline__ int vkey(int kq, int e) { return (kq >> 2) * 16 + (kq & 3) * 2 + (e >> 1) * 8 + (e & 1); }

template <int NT, typename F>
__device__ __forceinline__ void load_v_global(uint8_t (*svt)[32], float* svs, F rec_of) {
    for (int i = threadIdx.x; i < 128; i += NT) {
        const int kq = i >> 4, gj = i & 15, g = gj >> 2, jq = gj & 3, hp = kq >> 2, tg = kq & 3;
        uint32_t wl[4], wh[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int j = vkey(kq, e);
            const uint8_t* rec = rec_of(j);
            wl[e] = 0; wh[e] = 0;
            float sc = 0.0f;
            if (rec) {
                const uint32_t nib = *reinterpret_cast<const uint32_t*>(rec + 16 * g + 4 * jq);
                const uint32_t word = *reinterpret_cast<const uint32_t*>(rec + kKvGlobalCodeBytes + 4 * g);
                wl[e] = widen4(nib & 0x0f0f0f0fu, word);
                wh[e] = widen4((nib >> 4) & 0x0f0f0f0fu, word);
                if (gj == 0) sc = rec_row_scale(*reinterpret_cast<const uint4*>(rec + kKvGlobalCodeBytes));
            }
            if (gj == 0) svs[j] = sc;
        }
        uint32_t r0, r1, r2, r3;
        transpose4x4(wl[0], wl[1], wl[2], wl[3], r0, r1, r2, r3);
        store_vt_word(svt, 32 * g + 4 * jq + 0, hp, tg, r0);
        store_vt_word(svt, 32 * g + 4 * jq + 1, hp, tg, r1);
        store_vt_word(svt, 32 * g + 4 * jq + 2, hp, tg, r2);
        store_vt_word(svt, 32 * g + 4 * jq + 3, hp, tg, r3);
        transpose4x4(wh[0], wh[1], wh[2], wh[3], r0, r1, r2, r3);
        store_vt_word(svt, 32 * g + 16 + 4 * jq + 0, hp, tg, r0);
        store_vt_word(svt, 32 * g + 16 + 4 * jq + 1, hp, tg, r1);
        store_vt_word(svt, 32 * g + 16 + 4 * jq + 2, hp, tg, r2);
        store_vt_word(svt, 32 * g + 16 + 4 * jq + 3, hp, tg, r3);
    }
}
template <int NT, typename F>
__device__ __forceinline__ void load_v_local(uint8_t (*svt)[32], float* svs, F row_of) {
    for (int i = threadIdx.x; i < 128; i += NT) {
        const int kq = i >> 4, gj = i & 15, g = gj >> 2, jq = gj & 3, hp = kq >> 2, tg = kq & 3;
        uint32_t wl[4], wh[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int j = vkey(kq, e);
            const RowRef r = row_of(j);
            wl[e] = 0; wh[e] = 0;
            if (r.data) {
                wl[e] = *reinterpret_cast<const uint32_t*>(r.data + 4 * (8 * g + jq));
                wh[e] = *reinterpret_cast<const uint32_t*>(r.data + 4 * (8 * g + jq + 4));
            }
            if (gj == 0) svs[j] = r.data ? *r.scale : 0.0f;
        }
        uint32_t r0, r1, r2, r3;
        transpose4x4(wl[0], wl[1], wl[2], wl[3], r0, r1, r2, r3);
        store_vt_word(svt, 32 * g + 4 * jq + 0, hp, tg, r0);
        store_vt_word(svt, 32 * g + 4 * jq + 1, hp, tg, r1);
        store_vt_word(svt, 32 * g + 4 * jq + 2, hp, tg, r2);
        store_vt_word(svt, 32 * g + 4 * jq + 3, hp, tg, r3);
        transpose4x4(wh[0], wh[1], wh[2], wh[3], r0, r1, r2, r3);
        store_vt_word(svt, 32 * g + 16 + 4 * jq + 0, hp, tg, r0);
        store_vt_word(svt, 32 * g + 16 + 4 * jq + 1, hp, tg, r1);
        store_vt_word(svt, 32 * g + 16 + 4 * jq + 2, hp, tg, r2);
        store_vt_word(svt, 32 * g + 16 + 4 * jq + 3, hp, tg, r3);
    }
}

#include "attn_int8_prefill.cuh"
#include "attn_int8_verify.cuh"

template <int BQ, bool SLIDING, bool TREE>
void launch_typed(const uint8_t* q, bf16* out, const int32_t* slots, const int32_t* positions, int T, int q_heads,
                  int layer, AttentionCache cache, SlidingChunkBuffer chunk, int splits, float* scratch,
                  TreeVerifySpec tree, cudaStream_t stream, const AttnGroup* groups, int num_groups) {
    const dim3 grid(groups ? num_groups : (T + BQ - 1) / BQ, q_heads / 16, splits);
    attn_int8_tensor<BQ, SLIDING, TREE><<<grid, (BQ > 8 ? 8 : BQ) * 32, 0, stream>>>(
        q, out, slots, positions, T, q_heads, layer, cache, chunk, splits, scratch, tree, groups);
}

template <bool TREE>
void launch_dispatch(const uint8_t* q, bf16* out, const int32_t* slots, const int32_t* positions, int T, int q_heads,
                     int layer, bool sliding, AttentionCache cache, SlidingChunkBuffer chunk, int splits,
                     float* scratch, cudaStream_t stream, int bq, TreeVerifySpec tree, const AttnGroup* groups,
                     int num_groups) {
#define NVB_I8_LAUNCH(BQV)                                                                                          \
    if (sliding) launch_typed<BQV, true, TREE>(q, out, slots, positions, T, q_heads, layer, cache, chunk, splits,   \
                                               scratch, tree, stream, groups, num_groups);                         \
    else launch_typed<BQV, false, TREE>(q, out, slots, positions, T, q_heads, layer, cache, chunk, splits,          \
                                        scratch, tree, stream, groups, num_groups);
    if (bq == 16 && sliding) throw std::invalid_argument("INT8 KV: BQ=16 is not supported for sliding layers");
    if (bq == 16) {
        launch_typed<16,false,TREE>(q,out,slots,positions,T,q_heads,layer,cache,chunk,splits,scratch,tree,stream,groups,num_groups);
    }
    else if (bq == 8) { NVB_I8_LAUNCH(8) }
    else if (bq == 4) { NVB_I8_LAUNCH(4) }
    else { NVB_I8_LAUNCH(1) }
#undef NVB_I8_LAUNCH
}

}  // namespace

// A segment is staged only when its 4-row query CTAs fill at least this fraction of the SMs. Measured on Ada
// and A4000 (TP2 shard, 48 SMs): below ~140 rows split-KV direct attention is faster, above it staging wins.
#ifndef NVB_STAGE_FILL_Q
#define NVB_STAGE_FILL_Q 3   // quarter-CTAs per SM
#endif

bool int8_kv_kernel_image_available() {
    cudaFuncAttributes attr{};
    const cudaError_t err = cudaFuncGetAttributes(&attr, qk_norm_rope_kv_store_int8_kernel);
    if (err == cudaSuccess) return true;
    if (err == cudaErrorNoKernelImageForDevice || err == cudaErrorInvalidDeviceFunction) {
        cudaGetLastError();
        return false;
    }
    throw std::runtime_error(std::string("int8_kv_kernel_image_available: ") + cudaGetErrorString(err));
}

size_t staged_int8_stage_bytes(int kv_heads) {
    return sizeof(Int8Tile) * size_t(kv_heads) * (kStageKeys / 32);
}

bool launch_staged_int8(const uint8_t* q, bf16* out, const int32_t* slots, const int32_t* positions,
                        int T, int qh, int layer, bool sliding, AttentionCache cache, SlidingChunkBuffer chunk,
                        float* scratch, size_t scratch_bytes, int sm_count, cudaStream_t stream) {
    if (!chunk.k) return false;
    const int H = cache.local_kv_heads;
    if (qh != 16 * H) return false;
    const int count = chunk.num_segs ? chunk.num_segs : 1;
    auto segment = [&](int i) {
        return chunk.num_segs ? chunk.segs[i] : SlidingChunkSeg{0,T,chunk.start_pos,0};
    };
    auto eligible = [](SlidingChunkSeg seg) {
        const int end = seg.start_pos + seg.len;
        return (seg.len >= 128 && end >= 512) || (seg.len >= 16 && end >= 16384);
    };
    // Staging pays off only when its 4-row query CTAs fill the GPU. A short segment would leave most SMs
    // idle while a few CTAs walk the whole history, so it runs split-KV direct attention instead.
    auto stageable = [&](SlidingChunkSeg seg) {
        return eligible(seg) && ((seg.len + 3) / 4) * H * 4 >= NVB_STAGE_FILL_Q * sm_count;
    };
    // Reuse both areas serially across packed segments. A single TP2 head
    // uses 8.25 MiB for staged tiles and 16.5 MiB for 2048 rows of FP32 state.
    const size_t stage_bytes = staged_int8_stage_bytes(H);
    const size_t row_bytes = size_t(qh) * 132 * sizeof(float);
    bool any = false;
    int order[kMaxChunkSegs];
    for (int i = 0; i < count; ++i) {
        const auto seg = segment(i);
        int j = i;
        while (j && segment(order[j-1]).row0 > seg.row0) {
            order[j] = order[j-1];
            --j;
        }
        order[j] = i;
        if (stageable(seg)) {
            any = true;
            if (stage_bytes + size_t(seg.len)*row_bytes > scratch_bytes) return false;
        }
    }
    if (!any) return false;
    auto* tiles = reinterpret_cast<Int8Tile*>(scratch);
    float* state = scratch + stage_bytes / sizeof(float);
    auto direct = [&]<int BQ>(int begin, int last, int splits) {
        if (begin == last) return;
        const StageRange range{nullptr, begin, last, 0, 0, false, true};
        const dim3 grid((last-begin+BQ-1)/BQ, H, splits);
        float* work = splits > 1 ? scratch : state;
        if (sliding)
            attn_int8_tensor<BQ,true,false><<<grid,BQ*32,0,stream>>>(
                q,out,slots,positions,T,qh,layer,cache,chunk,splits,work,{},nullptr,range);
        else
            attn_int8_tensor<BQ,false,false><<<grid,BQ*32,0,stream>>>(
                q,out,slots,positions,T,qh,layer,cache,chunk,splits,work,{},nullptr,range);
        if (splits > 1) launch_attn_merge(scratch, out + size_t(begin) * qh * kHeadDim, last - begin, qh, splits, stream);
    };
    int next = 0;
    for (int i = 0; i < count; ++i) {
        const auto seg = segment(order[i]);
        // Gaps are decode rows. Adjacent rows can belong to unrelated slots.
        direct.template operator()<1>(next, seg.row0, 1);
        next = seg.row0 + seg.len;
        const int end = seg.start_pos + seg.len;
        if (!stageable(seg)) {
            const int keys = sliding ? std::min(end, kSlidingWindow + seg.len) : end;
            const int base = ((seg.len + 3) / 4) * H;
            const int target = sm_count * (!sliding && keys >= 4096 ? 4 : 2);
            int splits = 1;
            if (sm_count > 0 && base < target && keys >= 128) {
                const int by_scratch = int(std::min<size_t>(64, scratch_bytes / (size_t(seg.len) * row_bytes)));
                splits = std::max(1, std::min({(target + base - 1) / base, keys / 64, by_scratch, 64}));
            }
            direct.template operator()<4>(seg.row0, next, splits);
            continue;
        }
        const int first = sliding ? (std::max(0, seg.start_pos-kSlidingWindow+1)&~31) : 0;
        for (int base = first; base < end; base += kStageKeys) {
            int limit = std::min(end,base+kStageKeys);
            StageRange range{tiles, seg.row0, seg.row0+seg.len, base, limit, base!=first, limit==end};
            auto run = [&]<bool Sliding>() {
                stage_int8_tiles<Sliding><<<dim3((limit-base+31)/32,H),256,0,stream>>>(
                    tiles,cache,chunk,slots,seg.row0,seg.start_pos,layer,base,limit);
                attn_int8_tensor<4,Sliding,false,true><<<dim3((seg.len+3)/4,H),128,0,stream>>>(
                    q,out,slots,positions,T,qh,layer,cache,chunk,1,state,{},nullptr,range);
            };
            if (sliding) run.template operator()<true>();
            else run.template operator()<false>();
        }
    }
    direct.template operator()<1>(next, T, 1);
    return true;
}

void launch_qk_norm_rope_kv_store_int8(
    const bf16* qkvg, uint8_t* q, const int32_t* slots, const int32_t* positions, int T, int q_heads, int kv_heads,
    int layer, bool sliding, float theta, float eps, float q_scale, AttentionCache cache, SlidingChunkBuffer chunk,
    cudaStream_t stream, TreeVerifySpec tree) {
    if (T <= 0) return;
    if (q_heads > 0 && (!q || cache.q_rows_cap < T)) throw std::invalid_argument("INT8 KV: Q buffer capacity");
    if (q_heads > 0 && q_heads != 16 * cache.local_kv_heads) throw std::invalid_argument("INT8 KV: requires 16 Q heads per KV head");
    if (sliding && !tree.enabled && chunk.k && cache.chunk_rows_cap < T) throw std::invalid_argument("INT8 KV: chunk buffer capacity");
    qk_norm_rope_kv_store_int8_kernel<<<dim3(T, q_heads + kv_heads), 32, 0, stream>>>(
        qkvg, q, slots, positions, q_heads, kv_heads, layer, sliding, theta, eps, q_scale, cache, chunk, tree);
}

void launch_commit_sliding_chunk_int8(const uint8_t* chunk_k, const uint8_t* chunk_v, int chunk_rows, int row0,
                                      uint8_t* local_ring, int slot, int local_layer, int kv_heads, int start_pos,
                                      int T, cudaStream_t stream) {
    if (T <= 0) return;
    const int count = T > kLocalRingStride ? kLocalRingStride : T;
    commit_sliding_chunk_int8_kernel<<<count, 32 * kv_heads, 0, stream>>>(
        chunk_k, chunk_v, chunk_rows, row0, local_ring, slot, local_layer, kv_heads, start_pos, T - count, count);
}

void launch_commit_tree_kv_int8(const void* tree_k, const void* tree_v, int max_tree_T, const TreeCommitItem* d_items,
                                int num_items, AttentionCache cache, cudaStream_t stream) {
    if (num_items <= 0) return;
    commit_tree_kv_int8_kernel<<<num_items * kNumLayers, 32, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(tree_k), reinterpret_cast<const uint8_t*>(tree_v), max_tree_T, d_items, cache);
}

void launch_copy_ring_tail_int8(uint8_t* local_ring, uint8_t* stage, int slot, int len, int kv_heads, bool restore,
                                cudaStream_t stream) {
    const int n = int(local_tail_rows_int8(len));
    if (n <= 0) return;
    const int row_blocks = n < 64 ? n : 64;
    copy_ring_tail_int8_kernel<<<dim3(kNumLocalLayers * 2, row_blocks), 128, 0, stream>>>(
        local_ring, stage, slot, n, len - n, kv_heads, restore);
}

void launch_attention_int8_kernel(
    const uint8_t* q, bf16* out, const int32_t* slots, const int32_t* positions, int T, int q_heads, int layer,
    bool sliding, AttentionCache cache, SlidingChunkBuffer chunk, int splits, float* scratch, cudaStream_t stream,
    int group_bq, TreeVerifySpec tree, const AttnGroup* groups, int num_groups) {
    if (q_heads != 16 * cache.local_kv_heads) throw std::invalid_argument("INT8 KV: requires 16 Q heads per KV head");
    if (tree.enabled)
        launch_dispatch<true>(q, out, slots, positions, T, q_heads, layer, sliding, cache, chunk, splits, scratch,
                              stream, group_bq, tree, groups, num_groups);
    else
        launch_dispatch<false>(q, out, slots, positions, T, q_heads, layer, sliding, cache, chunk, splits, scratch,
                               stream, group_bq, tree, groups, num_groups);
}

}  // namespace nvb
