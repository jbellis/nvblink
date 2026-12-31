#include "kernels_int4.cuh"
#include "weights.hpp"

#include "kernels_nvfp4.cuh"
#include "safetensors.hpp"

#include <sys/mman.h>
#include <unistd.h>

#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <system_error>
#include <thread>

namespace nvb {

namespace {

// ---------------------------------------------------------------------------------------------
// Double-buffered pinned-memory uploader. Host threads copy (possibly strided) slices out of the
// mmap'd checkpoint into one pinned buffer while the DMA engine drains the other one.
// ---------------------------------------------------------------------------------------------
class Uploader {
public:
    static constexpr size_t kBufBytes = 64ull << 20;

    explicit Uploader(int nthreads = 8) : nthreads_(std::max(1, nthreads)) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
        for (int i = 0; i < 2; ++i) {
            CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&host_[i]), kBufBytes, cudaHostAllocPortable));
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_[i], cudaEventDisableTiming));
        }
    }

    ~Uploader() {
        if (stream_) cudaStreamSynchronize(stream_);
        for (int i = 0; i < 2; ++i) {
            if (host_[i]) cudaFreeHost(host_[i]);
            if (ev_[i]) cudaEventDestroy(ev_[i]);
        }
        if (stream_) cudaStreamDestroy(stream_);
    }

    Uploader(const Uploader&) = delete;
    Uploader& operator=(const Uploader&) = delete;

    void sync() { CUDA_CHECK(cudaStreamSynchronize(stream_)); }

    // Contiguous copy of n bytes.
    void flat(uint8_t* dst_dev, const uint8_t* src, size_t n) {
        advise_willneed(src, n);
        for (size_t off = 0; off < n; off += kBufBytes) {
            const size_t len = std::min(kBufBytes, n - off);
            uint8_t* buf = acquire();
            parallel_for(len, 1u << 20, [&](size_t lo, size_t hi) { std::memcpy(buf + lo, src + off + lo, hi - lo); });
            submit(dst_dev + off, len);
        }
    }

    // nrows rows of row_bytes each, read with src_stride, written densely at dst_dev.
    void rows(uint8_t* dst_dev, const uint8_t* src, size_t nrows, size_t row_bytes, size_t src_stride) {
        if (row_bytes == src_stride) {
            flat(dst_dev, src, nrows * row_bytes);
            return;
        }
        if (row_bytes > kBufBytes) throw std::runtime_error("Uploader: row larger than staging buffer");
        const size_t rows_per = kBufBytes / row_bytes;
        for (size_t r0 = 0; r0 < nrows; r0 += rows_per) {
            const size_t nr = std::min(rows_per, nrows - r0);
            uint8_t* buf = acquire();
            parallel_for(nr, 64, [&](size_t lo, size_t hi) {
                for (size_t r = lo; r < hi; ++r) {
                    std::memcpy(buf + r * row_bytes, src + (r0 + r) * src_stride, row_bytes);
                }
            });
            submit(dst_dev + r0 * row_bytes, nr * row_bytes);
        }
    }

    // Upload a small host blob (already in its final layout).
    void bytes(uint8_t* dst_dev, const uint8_t* src, size_t n) { flat(dst_dev, src, n); }

    // Hands out the staging buffer that is free for host writes; caller fills it and calls submit().
    uint8_t* acquire() {
        if (pending_[cur_]) {
            CUDA_CHECK(cudaEventSynchronize(ev_[cur_]));
            pending_[cur_] = false;
        }
        return host_[cur_];
    }

    void submit(uint8_t* dst_dev, size_t n) {
        CUDA_CHECK(cudaMemcpyAsync(dst_dev, host_[cur_], n, cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaEventRecord(ev_[cur_], stream_));
        pending_[cur_] = true;
        cur_ ^= 1;
    }

private:
    int nthreads_;
    cudaStream_t stream_ = nullptr;
    uint8_t* host_[2] = {nullptr, nullptr};
    cudaEvent_t ev_[2] = {nullptr, nullptr};
    bool pending_[2] = {false, false};
    int cur_ = 0;

    template <typename F>
    void parallel_for(size_t n, size_t min_parallel, F&& fn) {
        // Small jobs are not worth thread startup.
        const size_t nt = n < min_parallel ? 1 : std::min<size_t>(nthreads_, n);
        if (nt <= 1) {
            fn(0, n);
            return;
        }
        std::vector<std::thread> pool;
        pool.reserve(nt - 1);
        for (size_t i = 1; i < nt; ++i) {
            pool.emplace_back([&, i] { fn(n * i / nt, n * (i + 1) / nt); });
        }
        fn(0, n / nt);
        for (auto& t : pool) t.join();
    }

    static void advise_willneed(const uint8_t* p, size_t n) {
        if (n < (8u << 20)) return;
        const uintptr_t page = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
        const uintptr_t lo = reinterpret_cast<uintptr_t>(p) & ~(page - 1);
        const uintptr_t hi = (reinterpret_cast<uintptr_t>(p) + n + page - 1) & ~(page - 1);
        madvise(reinterpret_cast<void*>(lo), hi - lo, MADV_WILLNEED);
    }
};

struct RowPart {
    std::string prefix; // e.g. "model.language_model.layers.0.self_attn.q_proj"
    int r0 = 0;         // first source row (inclusive)
    int r1 = -1;        // last source row (exclusive); -1 = all rows
};

size_t matrix_bytes(int N, int K) {
    return align_up(static_cast<size_t>(N) * K / 2) + align_up(static_cast<size_t>(N) * K / 16);
}

size_t matrix_bytes_int4(int N, int K) {
    return align_up(static_cast<size_t>(N) * K / 2) +
           2 * align_up(static_cast<size_t>(N) * (K / 256) * sizeof(__half));
}

Nvfp4Matrix load_int4(Uploader& up, DeviceArena& arena, const ShardedSafetensors& st,
                      const std::vector<RowPart>& parts, int k0, int k1) {
    if (parts.empty() || parts.size() > 4) throw std::runtime_error("load_int4: 1..4 segments supported");
    struct Resolved {
        const TensorInfo* w;
        const TensorInfo* s;
        const TensorInfo* o;
        int r0, r1;
    };
    std::vector<Resolved> res;
    int Kfull = -1;
    int N = 0;
    for (const auto& p : parts) {
        const std::string wn = p.prefix + ".weight_packed";
        const std::string sn = p.prefix + ".weight_scale";
        const std::string on = p.prefix + ".weight_offset";
        const TensorInfo& w = st.info(wn);
        const TensorInfo& s = st.info(sn);
        const TensorInfo& o = st.info(on);
        if (w.dtype != "U8" || w.shape.size() != 2) throw std::runtime_error(wn + ": expected 2-D U8 packed INT4");
        if (s.dtype != "F16" || s.shape.size() != 2 || o.dtype != "F16" || o.shape.size() != 2) {
            throw std::runtime_error(p.prefix + ": expected 2-D F16 scale and offset");
        }
        const int n_full = static_cast<int>(w.shape[0]);
        const int k_full = static_cast<int>(w.shape[1]) * 2;
        if (s.shape[0] != n_full || s.shape[1] != k_full / 256 ||
            o.shape[0] != n_full || o.shape[1] != k_full / 256) {
            throw std::runtime_error(p.prefix + ": scale/offset shape does not match weight shape");
        }
        if (Kfull >= 0 && Kfull != k_full) throw std::runtime_error(p.prefix + ": segments disagree on K");
        Kfull = k_full;
        const int r1 = p.r1 < 0 ? n_full : p.r1;
        if (p.r0 < 0 || r1 > n_full || p.r0 > r1) throw std::runtime_error(wn + ": row slice out of range");
        res.push_back({&w, &s, &o, p.r0, r1});
        N += r1 - p.r0;
    }
    if (k1 < 0) {
        k0 = 0;
        k1 = Kfull;
    }
    if (k0 < 0 || k1 > Kfull || k0 >= k1) throw std::runtime_error(parts[0].prefix + ": column slice out of range");
    if (k0 % 256 != 0 || k1 % 256 != 0) {
        throw std::runtime_error(parts[0].prefix + ": K slice must be a multiple of 256 (scale group size)");
    }
    const int K = k1 - k0;
    Nvfp4Matrix m;
    m.N = N;
    m.K = K;
    m.num_segments = static_cast<int>(parts.size());
    m.quant = WeightQuant::INT4_G256;
    m.weight = arena.alloc<uint8_t>(static_cast<size_t>(N) * K / 2);
    m.scale = arena.alloc<uint8_t>(static_cast<size_t>(N) * (K / 256) * sizeof(__half));
    m.offset = arena.alloc<__half>(static_cast<size_t>(N) * (K / 256));

    const size_t w_row = static_cast<size_t>(K) / 2;
    const size_t s_row = static_cast<size_t>(K) / 256;
    const size_t w_stride = static_cast<size_t>(Kfull) / 2;
    const size_t s_stride = static_cast<size_t>(Kfull) / 256;
    int row_cursor = 0;
    for (size_t i = 0; i < parts.size(); ++i) {
        const Resolved& r = res[i];
        const size_t nrows = static_cast<size_t>(r.r1 - r.r0);
        up.rows(m.weight + static_cast<size_t>(row_cursor) * w_row,
                r.w->ptr + static_cast<size_t>(r.r0) * w_stride + static_cast<size_t>(k0) / 2,
                nrows, w_row, w_stride);
        up.rows(m.scale + static_cast<size_t>(row_cursor) * s_row * sizeof(__half),
                r.s->ptr + (static_cast<size_t>(r.r0) * s_stride + static_cast<size_t>(k0) / 256) * sizeof(__half),
                nrows, s_row * sizeof(__half), s_stride * sizeof(__half));
        up.rows(reinterpret_cast<uint8_t*>(m.offset) + static_cast<size_t>(row_cursor) * s_row * sizeof(__half),
                r.o->ptr + (static_cast<size_t>(r.r0) * s_stride + static_cast<size_t>(k0) / 256) * sizeof(__half),
                nrows, s_row * sizeof(__half), s_stride * sizeof(__half));
        row_cursor += static_cast<int>(nrows);
        m.seg_ends[i] = row_cursor;
        m.seg_scale2[i] = 1.0f;
    }
    return m;
}

// Loads `parts` (row slices, concatenated in order) and columns [k0, k1) of each into one Nvfp4Matrix.
// k1 < 0 means "all columns". The packed weight is sliced along K/2 bytes and the FP8 block scales
// along K/16 bytes; both k0 and k1 must be multiples of 16 so that whole scale groups are kept.
Nvfp4Matrix load_nvfp4(Uploader& up, DeviceArena& arena, const ShardedSafetensors& st,
                       const std::vector<RowPart>& parts, int k0, int k1, bool want_input_scale,
                       bool want_swizzle) {
    if (parts.empty() || parts.size() > 4) throw std::runtime_error("load_nvfp4: 1..4 segments supported");

    struct Resolved {
        const TensorInfo* w;
        const TensorInfo* s;
        int r0, r1;
    };
    std::vector<Resolved> res;
    int Kfull = -1;
    int N = 0;
    for (const auto& p : parts) {
        const std::string wn = p.prefix + ".weight";
        const std::string sn = p.prefix + ".weight_scale";
        const TensorInfo& w = st.info(wn);
        const TensorInfo& s = st.info(sn);
        if (w.dtype != "U8" || w.shape.size() != 2) throw std::runtime_error(wn + ": expected 2-D U8 packed FP4");
        if (s.dtype != "F8_E4M3" || s.shape.size() != 2) throw std::runtime_error(sn + ": expected 2-D F8_E4M3");
        const int n_full = static_cast<int>(w.shape[0]);
        const int k_full = static_cast<int>(w.shape[1]) * 2;
        if (s.shape[0] != n_full || s.shape[1] != k_full / 16) {
            throw std::runtime_error(sn + ": scale shape does not match weight shape");
        }
        if (Kfull >= 0 && Kfull != k_full) throw std::runtime_error(p.prefix + ": segments disagree on K");
        Kfull = k_full;
        const int r1 = p.r1 < 0 ? n_full : p.r1;
        if (p.r0 < 0 || r1 > n_full || p.r0 > r1) throw std::runtime_error(wn + ": row slice out of range");
        res.push_back({&w, &s, p.r0, r1});
        N += r1 - p.r0;
    }
    if (k1 < 0) {
        k0 = 0;
        k1 = Kfull;
    }
    if (k0 < 0 || k1 > Kfull || k0 >= k1) throw std::runtime_error(parts[0].prefix + ": column slice out of range");
    if (k0 % 16 != 0 || k1 % 16 != 0) {
        throw std::runtime_error(parts[0].prefix + ": K slice must be a multiple of 16 (scale group size)");
    }
    const int K = k1 - k0;

    Nvfp4Matrix m;
    m.N = N;
    m.K = K;
    m.num_segments = static_cast<int>(parts.size());
    m.weight = arena.alloc<uint8_t>(static_cast<size_t>(N) * K / 2);
    m.scale = arena.alloc<uint8_t>(static_cast<size_t>(N) * K / 16);
    if (want_swizzle) m.scale_swizzled = arena.alloc<uint8_t>(nvfp4_swizzled_scale_bytes(N, K));

    const size_t w_row = static_cast<size_t>(K) / 2;
    const size_t s_row = static_cast<size_t>(K) / 16;
    const size_t w_stride = static_cast<size_t>(Kfull) / 2;
    const size_t s_stride = static_cast<size_t>(Kfull) / 16;
    int row_cursor = 0;
    for (size_t i = 0; i < parts.size(); ++i) {
        const Resolved& r = res[i];
        const size_t nrows = static_cast<size_t>(r.r1 - r.r0);
        up.rows(m.weight + static_cast<size_t>(row_cursor) * w_row,
                r.w->ptr + static_cast<size_t>(r.r0) * w_stride + static_cast<size_t>(k0) / 2,
                nrows, w_row, w_stride);
        up.rows(m.scale + static_cast<size_t>(row_cursor) * s_row,
                r.s->ptr + static_cast<size_t>(r.r0) * s_stride + static_cast<size_t>(k0) / 16,
                nrows, s_row, s_stride);
        row_cursor += static_cast<int>(nrows);
        m.seg_ends[i] = row_cursor;
        m.seg_scale2[i] = st.read_f32_scalar(parts[i].prefix + ".weight_scale_2");
    }
    if (want_input_scale && st.has(parts[0].prefix + ".input_scale")) {
        m.input_scale = st.read_f32_scalar(parts[0].prefix + ".input_scale");
    }
    return m;
}

// Norm weights are stored BF16 in the checkpoint; F32/F16 are converted on the host.
__nv_bfloat16* load_bf16_vector(Uploader& up, DeviceArena& arena, const ShardedSafetensors& st,
                                const std::string& name, int n) {
    const TensorInfo& t = st.info(name);
    if (t.numel() != n) throw std::runtime_error(name + ": unexpected element count");
    auto* dst = arena.alloc<__nv_bfloat16>(static_cast<size_t>(n));
    if (t.dtype == "BF16") {
        up.bytes(reinterpret_cast<uint8_t*>(dst), t.ptr, static_cast<size_t>(n) * 2);
    } else if (t.dtype == "F32") {
        uint8_t* buf = up.acquire();
        auto* out = reinterpret_cast<__nv_bfloat16*>(buf);
        const float* src = reinterpret_cast<const float*>(t.ptr);
        for (int i = 0; i < n; ++i) out[i] = __float2bfloat16(src[i]);
        up.submit(reinterpret_cast<uint8_t*>(dst), static_cast<size_t>(n) * 2);
    } else if (t.dtype == "F16") {
        uint8_t* buf = up.acquire();
        auto* out = reinterpret_cast<__nv_bfloat16*>(buf);
        const __half* src = reinterpret_cast<const __half*>(t.ptr);
        for (int i = 0; i < n; ++i) out[i] = __float2bfloat16(__half2float(src[i]));
        up.submit(reinterpret_cast<uint8_t*>(dst), static_cast<size_t>(n) * 2);
    } else {
        throw std::runtime_error(name + ": unsupported norm dtype " + t.dtype);
    }
    return dst;
}

} // namespace

HostEmbedTable::~HostEmbedTable() {
    if (base) cudaFreeHost(base);
}

std::unique_ptr<HostEmbedTable> HostEmbedTable::create(const std::string& model_dir, const GlimmerConfig& cfg,
                                                       const std::vector<int>& devices, bool verbose) {
    const char* host_off = std::getenv("NVBLINK_DISABLE_HOST_EMBED");
    if (devices.empty() || (host_off && std::strcmp(host_off, "1") == 0)) return nullptr;
    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();
    ShardedSafetensors st(model_dir);
    // INT4-g256 only: the NVFP4 (Blackwell) embed table stays in VRAM, byte-for-byte as before.
    if (!st.has("lm_head.weight_packed")) return nullptr;
    const int N = cfg.vocab_size, K = cfg.hidden_size;
    // Leave widths unsupported by the single-pass host kernel (e.g. K > 8192) on the device path.
    if (!int4_host_embed_supported(K)) return nullptr;
    const std::string name = "model.language_model.embed_tokens";
    const TensorInfo& w = st.info(name + ".weight_packed");
    const TensorInfo& s = st.info(name + ".weight_scale");
    const TensorInfo& o = st.info(name + ".weight_offset");
    const size_t wb = size_t(N) * (K / 2), sb = size_t(N) * (K / 256) * sizeof(__half);
    if (N <= 0 || w.dtype != "U8" || w.shape.size() != 2 || w.shape[0] != N || w.shape[1] != K / 2 || w.nbytes != wb ||
        s.dtype != "F16" || s.shape.size() != 2 || s.shape[0] != N || s.shape[1] != K / 256 || s.nbytes != sb ||
        o.dtype != "F16" || o.shape.size() != 2 || o.shape[0] != N || o.shape[1] != K / 256 || o.nbytes != sb)
        throw std::runtime_error("host embed: embed_tokens is not a valid INT4-g256 [vocab, hidden] table");

    auto t = std::make_unique<HostEmbedTable>();
    t->N = N;
    t->K = K;
    t->bytes = align_up(wb) + 2 * align_up(sb);
    CUDA_CHECK(cudaSetDevice(devices[0]));
    const cudaError_t alloc_err = cudaHostAlloc(reinterpret_cast<void**>(&t->base), t->bytes, cudaHostAllocMapped | cudaHostAllocPortable);
    if (alloc_err != cudaSuccess) {
        cudaGetLastError();
        if (verbose) {
            std::fprintf(stderr, "[weights] pinned host embed_tokens (%.1f MB) unavailable (%s); falling back to device VRAM\n",
                         t->bytes / 1e6, cudaGetErrorString(alloc_err));
        }
        return nullptr;
    }
    t->dev_bases.reserve(devices.size());
    for (int d : devices) {
        CUDA_CHECK(cudaSetDevice(d));
        void* dev_ptr = nullptr;
        const cudaError_t map_err = cudaHostGetDevicePointer(&dev_ptr, t->base, 0);
        if (map_err != cudaSuccess) {
            cudaGetLastError();
            if (verbose) {
                std::fprintf(stderr, "[weights] mapped host embed_tokens unavailable on GPU %d (%s); falling back to device VRAM\n",
                             d, cudaGetErrorString(map_err));
            }
            return nullptr;
        }
        t->dev_bases.emplace_back(d, static_cast<uint8_t*>(dev_ptr));
    }
    t->weight = t->base;
    t->scale = t->base + align_up(wb);
    t->offset = t->scale + align_up(sb);
    struct Job { uint8_t* dst; const uint8_t* src; size_t n; };
    const Job jobs[3] = {{t->weight, w.ptr, wb}, {t->scale, s.ptr, sb}, {t->offset, o.ptr, sb}};
    constexpr int kThreads = 8;
    auto copy_slice = [&](int i) {
        for (const Job& j : jobs) {
            const size_t lo = j.n * i / kThreads, hi = j.n * (i + 1) / kThreads;
            std::memcpy(j.dst + lo, j.src + lo, hi - lo);
        }
    };
    {
        std::vector<std::jthread> pool;
        pool.reserve(kThreads);
        for (int i = 0; i < kThreads; ++i) {
            try {
                pool.emplace_back(copy_slice, i);
            } catch (const std::system_error&) {
                // If an OS/container thread limit rejects a worker, finish the remaining slices synchronously
                // while std::jthread cleanly joins every already-started worker on scope exit.
                for (; i < kThreads; ++i) copy_slice(i);
                break;
            }
        }
    }
    if (verbose) {
        std::fprintf(stderr, "[weights] embed_tokens: %.1f MB INT4-g256 in mapped pinned host RAM (shared by all ranks), copied in %.2f s\n",
                     t->bytes / 1e6, std::chrono::duration<double>(clock::now() - t0).count());
    }
    return t;
}

void GlimmerWeights::load(const std::string& model_dir, const GlimmerConfig& cfg, const RankShard& shard, int dev,
                          const HostEmbedTable* host_embed) {
    using clock = std::chrono::steady_clock;
    const auto t_start = clock::now();
    device_id = dev;
    CUDA_CHECK(cudaSetDevice(dev));

    const int H = cfg.hidden_size;
    const int L = cfg.num_hidden_layers;
    const int lq = shard.local_q_dim();
    const int lkv = shard.local_kv_dim();
    const int li = shard.local_inter;

    ShardedSafetensors st(model_dir);
    const bool is_int4 = st.has("lm_head.weight_packed");
    const auto bytes_for = is_int4 ? matrix_bytes_int4 : matrix_bytes;
    int cc_major = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev));
    const bool swizzle_nvfp4 = !is_int4 && (cc_major >= 12);
    const auto swizzled_bytes = [&](int N, int K) {
        return swizzle_nvfp4 ? align_up(nvfp4_swizzled_scale_bytes(N, K)) : size_t{0};
    };

    uint8_t* const host_dev_base =
        (is_int4 && host_embed && host_embed->N == cfg.vocab_size && host_embed->K == H &&
         int4_host_embed_supported(H))
            ? host_embed->device_base(dev)
            : nullptr;
    const bool use_host_embed = host_dev_base != nullptr;

    // Exact arena size: every allocation is 256-byte aligned, so add per-allocation slack.
    size_t need = 0;
    if (!use_host_embed) need += bytes_for(cfg.vocab_size, H);
    need += bytes_for(shard.local_vocab, H) + swizzled_bytes(shard.local_vocab, H);
    need += align_up(static_cast<size_t>(H) * 2);
    const size_t per_layer = 4 * align_up(static_cast<size_t>(H) * 2) + bytes_for(2 * lq + 2 * lkv, H) +
                             bytes_for(H, lq) + bytes_for(2 * li, H) + bytes_for(H, li) +
                             swizzled_bytes(2 * lq + 2 * lkv, H) + swizzled_bytes(H, lq) +
                             swizzled_bytes(2 * li, H) + swizzled_bytes(H, li);
    need += per_layer * L + (1u << 20);

    arena.init(dev, need);
    Uploader up;
    const std::string lm = "model.language_model.";
    auto load_matrix = [&](const std::vector<RowPart>& parts, int k0, int k1, bool want_input_scale,
                           bool want_swizzle = true) {
        return is_int4 ? load_int4(up, arena, st, parts, k0, k1)
                       : load_nvfp4(up, arena, st, parts, k0, k1, want_input_scale,
                                    want_swizzle && swizzle_nvfp4);
    };

    if (use_host_embed) {
        // Mapped pinned host table (INT4 only): this rank reads it over PCIe; the pointers are plain kernel arguments.
        uint8_t* b = host_dev_base;
        embed_tokens = Nvfp4Matrix{};
        embed_tokens.quant = WeightQuant::INT4_G256;
        embed_tokens.N = host_embed->N;
        embed_tokens.K = host_embed->K;
        embed_tokens.weight = b + (host_embed->weight - host_embed->base);
        embed_tokens.scale = b + (host_embed->scale - host_embed->base);
        embed_tokens.offset = reinterpret_cast<__half*>(b + (host_embed->offset - host_embed->base));
        embed_tokens.host_resident = true;
        embed_tokens.seg_ends[0] = host_embed->N;
    } else {
        embed_tokens = load_matrix({{lm + "embed_tokens", 0, -1}}, 0, -1, false, false);
    }
    if (embed_tokens.K != H || embed_tokens.N != cfg.vocab_size) {
        throw std::runtime_error("embed_tokens shape does not match config");
    }
    final_norm = load_bf16_vector(up, arena, st, lm + "norm.weight", H);
    lm_head = load_matrix({{"lm_head", shard.vocab_start, shard.vocab_start + shard.local_vocab}}, 0, -1, false);
    if (lm_head.K != H || lm_head.N != shard.local_vocab) throw std::runtime_error("lm_head shape does not match config");

    layers.assign(L, LayerWeights{});
    for (int i = 0; i < L; ++i) {
        LayerWeights& lw = layers[i];
        const std::string p = lm + "layers." + std::to_string(i) + ".";
        lw.in_norm = load_bf16_vector(up, arena, st, p + "input_layernorm.weight", H);
        lw.post_attn_norm = load_bf16_vector(up, arena, st, p + "post_attention_layernorm.weight", H);
        lw.pre_ff_norm = load_bf16_vector(up, arena, st, p + "pre_feedforward_layernorm.weight", H);
        lw.post_ff_norm = load_bf16_vector(up, arena, st, p + "post_feedforward_layernorm.weight", H);

        const int q0 = shard.q_head_start * cfg.head_dim;
        const int kv0 = shard.kv_head_start * cfg.head_dim;
        const std::string a = p + "self_attn.";
        lw.qkvg_proj = load_matrix({{a + "q_proj", q0, q0 + lq},
                                    {a + "k_proj", kv0, kv0 + lkv},
                                    {a + "v_proj", kv0, kv0 + lkv},
                                    {a + "gate_proj", q0, q0 + lq}},
                                   0, -1, false);
        lw.o_proj = load_matrix({{a + "o_proj", 0, -1}}, q0, q0 + lq, false);

        const std::string m = p + "mlp.";
        lw.mlp_gate_up = load_matrix({{m + "gate_proj", shard.inter_start, shard.inter_start + li},
                                      {m + "up_proj", shard.inter_start, shard.inter_start + li}},
                                     0, -1, true);
        lw.mlp_down = load_matrix({{m + "down_proj", 0, -1}}, shard.inter_start, shard.inter_start + li, true);

        if (lw.qkvg_proj.K != H || lw.mlp_gate_up.K != H || lw.o_proj.N != H || lw.mlp_down.N != H) {
            throw std::runtime_error("layer " + std::to_string(i) + ": tensor shapes do not match config");
        }
    }
    up.sync();
    auto swizzle_scales = [](Nvfp4Matrix& m, bool glu = false) {
        if (m.quant == WeightQuant::INT4_G256) pack_int4_arena_matrix(m, 0, glu);
        if (m.scale_swizzled) launch_nvfp4_swizzle_scales(m.scale, m.scale_swizzled, m.N, m.K, 0);
    };
    swizzle_scales(lm_head);
    for (LayerWeights& lw : layers) {
        swizzle_scales(lw.qkvg_proj);
        swizzle_scales(lw.o_proj);
        swizzle_scales(lw.mlp_gate_up, true);
        swizzle_scales(lw.mlp_down);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    total_bytes = arena.used_bytes();
    const double sec = std::chrono::duration<double>(clock::now() - t_start).count();
    std::fprintf(stderr, "[weights] dev %d rank %d/%d: %.2f GB loaded in %.1f s (%.2f GB/s) (%s)\n", dev, shard.rank,
                 shard.tp_size, total_bytes / 1e9, sec, total_bytes / 1e9 / std::max(sec, 1e-9),
                 is_int4 ? "INT4-g256" : "NVFP4");
}

void GlimmerWeights::destroy() {
    layers.clear();
    layers.shrink_to_fit();
    embed_tokens = Nvfp4Matrix{};
    lm_head = Nvfp4Matrix{};
    final_norm = nullptr;
    arena.destroy();
    total_bytes = 0;
}

} // namespace nvb
