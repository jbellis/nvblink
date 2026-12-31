#include "kernels_int4.cuh"

#include "fp4_fp8_ptx.cuh"

#include <math_constants.h>

#include <algorithm>
#include <atomic>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace nvb {
namespace {

__global__ void pack_qe_kernel(const uint8_t* raw, const __half* scales, const __half* offsets,
                               uint4* dst, uint2* so, int G, int inter) {
    const int i = threadIdx.x, r = (i >> 2) & 7;
    const int tile = blockIdx.x / G, g = blockIdx.x % G;
    const int base = tile * (inter ? 8 : 16);
    const int row = base + r, delta = inter ? inter : 8;
    if (i < 8) {
        auto pair = [&](int n) {
            int p = n * G + g;
            return unsigned(__half_as_ushort(scales[p])) | (unsigned(__half_as_ushort(offsets[p])) << 16);
        };
        so[blockIdx.x * 8 + i] = make_uint2(pair(base + i), pair(base + i + delta));
    }
    uint4 v;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int k = g * 256 + (i >> 5) * 64 + j * 16 + (i & 3) * 4;
        auto expand = [&](int n) {
            unsigned a = reinterpret_cast<const uint16_t*>(raw)[size_t(n) * G * 64 + k / 4];
            a = (a | (a << 8)) & 0x00ff00ff;
            return (a | (a << 4)) & 0x0f0f0f0f;
        };
        reinterpret_cast<unsigned*>(&v)[j] = expand(row) | ((expand(row + delta) << 4) ^ 0x80808080);
    }
    dst[blockIdx.x * 128 + i] = v;
}

__device__ __forceinline__ float2 qe_pair(unsigned bits) {
    return __half22float2(*reinterpret_cast<const __half2*>(&bits));
}

__device__ float qe_weight(Nvfp4Matrix w, int n, int k) {
    if (w.int4_glu_packed) {
        int col = n % (w.N / 2);
        n = col / 8 * 16 + (col & 7) + (n >= w.N / 2 ? 8 : 0);
    }
    size_t group = size_t(n / 16) * (w.K / 256) + k / 256;
    int lane = (n & 7) * 4 + ((k >> 2) & 3);
    int b = w.weight[((group * 4 + ((k >> 6) & 3)) * 32 + lane) * 16 + ((k >> 4) & 3) * 4 + (k & 3)];
    uint2 so = w.int4_so[group * 8 + (n & 7)];
    float2 f = qe_pair(n & 8 ? so.y : so.x);
    return ((n & 8 ? ((b >> 4) ^ 8) : (b & 15)) + f.y) * f.x;
}

__device__ __forceinline__ uint4 decode_int4x8(const uint8_t* wrow, const __half* srow,
                                                const __half* orow, int chunk, float mul) {
    const uint32_t packed = __ldg(reinterpret_cast<const uint32_t*>(wrow) + chunk);
    const int group = chunk >> 5;
    const float scale = __half2float(__ldg(srow + group));
    const float offset = __half2float(__ldg(orow + group));
    uint32_t out[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t byte = (packed >> (j * 8)) & 0xffu;
        const float even = (float(byte & 0x0fu) + offset) * scale * mul;
        const float odd = (float(byte >> 4) + offset) * scale * mul;
        const __nv_bfloat162 pair = __floats2bfloat162_rn(even, odd);
        out[j] = *reinterpret_cast<const uint32_t*>(&pair);
    }
    return make_uint4(out[0], out[1], out[2], out[3]);
}

__global__ void __launch_bounds__(256)
int4_embed_kernel(const Nvfp4Matrix w, const int32_t* __restrict__ token_ids,
                  __nv_bfloat16* __restrict__ out, bool rms, float eps) {
    __shared__ float warp_sums[8];
    const int token = blockIdx.x;
    const int id = token_ids[token];
    const int chunks = w.K >> 3;
    __nv_bfloat16* dst = out + static_cast<size_t>(token) * w.K;
    if (id < 0 || id >= w.N) {
        for (int c = threadIdx.x; c < chunks; c += 256) {
            reinterpret_cast<uint4*>(dst)[c] = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }
    const uint8_t* wrow = w.weight + static_cast<size_t>(id) * (w.K >> 1);
    const __half* srow = reinterpret_cast<const __half*>(w.scale) + static_cast<size_t>(id) * (w.K >> 8);
    const __half* orow = w.offset + static_cast<size_t>(id) * (w.K >> 8);
    float inv = 1.0f;
    if (rms) {
        float ss = 0.0f;
        for (int c = threadIdx.x; c < chunks; c += 256) {
            const uint32_t packed = __ldg(reinterpret_cast<const uint32_t*>(wrow) + c);
            const int group = c >> 5;
            const float scale = __half2float(__ldg(srow + group));
            const float offset = __half2float(__ldg(orow + group));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t byte = (packed >> (j * 8)) & 0xffu;
                const float even = (float(byte & 0x0fu) + offset) * scale;
                const float odd = (float(byte >> 4) + offset) * scale;
                ss += even * even + odd * odd;
            }
        }
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
        if ((threadIdx.x & 31) == 0) warp_sums[threadIdx.x >> 5] = ss;
        __syncthreads();
        float total = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) total += warp_sums[i];
        inv = rsqrtf(total / static_cast<float>(w.K) + eps);
    }
    for (int c = threadIdx.x; c < chunks; c += 256) {
        reinterpret_cast<uint4*>(dst)[c] = decode_int4x8(wrow, srow, orow, c, inv);
    }
}

// Host-resident INT4 embed (weight/scale/offset live in mapped pinned host RAM, read over PCIe).
// Single pass: each row (K/2 code bytes + K/256 scales + K/256 offsets = 3,432 B at K=6656) is read exactly
// once, 16 B per thread with all loads independent, and held in registers for the RMS pass and the decode.
// Arithmetic per element is identical to int4_embed_kernel: ((nibble + offset) * scale) * inv.
static_assert(kInt4HostEmbedMaxVec == 256 && int4_host_embed_supported(6656) && int4_host_embed_supported(8192) &&
                  !int4_host_embed_supported(8448) && !int4_host_embed_supported(0) && !int4_host_embed_supported(128),
              "int4_embed_host_kernel expects 8 warps (256 threads) covering up to K=8192");
__global__ void __launch_bounds__(kInt4HostEmbedMaxVec)
int4_embed_host_kernel(const Nvfp4Matrix w, const int32_t* __restrict__ token_ids,
                       __nv_bfloat16* __restrict__ out, bool rms, float eps) {
    __shared__ float warp_sums[8];
    const int token = blockIdx.x;
    const int id = token_ids[token];
    const int K = w.K, nvec = K >> 5, t = threadIdx.x;
    uint4* dst = reinterpret_cast<uint4*>(out + static_cast<size_t>(token) * K);
    if (id < 0 || id >= w.N) {
        for (int c = t; c < (K >> 3); c += 256) dst[c] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    float val[32];
    float ss = 0.0f;
    if (t < nvec) {
        const uint4 packed = __ldcs(reinterpret_cast<const uint4*>(w.weight + static_cast<size_t>(id) * (K >> 1)) + t);
        const int group = t >> 3;
        const float scale = __half2float(__ldg(reinterpret_cast<const __half*>(w.scale) + static_cast<size_t>(id) * (K >> 8) + group));
        const float offset = __half2float(__ldg(w.offset + static_cast<size_t>(id) * (K >> 8) + group));
        const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t byte = (words[c] >> (j * 8)) & 0xffu;
                const float even = (float(byte & 0x0fu) + offset) * scale;
                const float odd = (float(byte >> 4) + offset) * scale;
                val[c * 8 + j * 2] = even;
                val[c * 8 + j * 2 + 1] = odd;
                ss += even * even + odd * odd;
            }
        }
    }
    float inv = 1.0f;
    if (rms) {
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
        if ((t & 31) == 0) warp_sums[t >> 5] = ss;
        __syncthreads();
        float total = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) total += warp_sums[i];
        inv = rsqrtf(total / static_cast<float>(K) + eps);
    }
    if (t < nvec) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint32_t o[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const __nv_bfloat162 pair = __floats2bfloat162_rn(val[c * 8 + j * 2] * inv, val[c * 8 + j * 2 + 1] * inv);
                o[j] = *reinterpret_cast<const uint32_t*>(&pair);
            }
            dst[t * 4 + c] = make_uint4(o[0], o[1], o[2], o[3]);
        }
    }
}

__global__ void __launch_bounds__(256)
int4_dequant_rows_kernel(const Nvfp4Matrix w, int row_start, int row_count,
                         __nv_bfloat16* __restrict__ out) {
    const int chunks = w.K >> 3;
    const size_t index = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (index >= static_cast<size_t>(row_count) * chunks) return;
    const int r = static_cast<int>(index / chunks);
    const int c = static_cast<int>(index % chunks);
    const int row = row_start + r;
    if (w.int4_so) {
        for (int j = 0; j < 8; ++j)
            out[index * 8 + j] = __float2bfloat16_rn(qe_weight(w, row, c * 8 + j));
        return;
    }
    const uint8_t* wrow = w.weight + static_cast<size_t>(row) * (w.K >> 1);
    const __half* srow = reinterpret_cast<const __half*>(w.scale) + static_cast<size_t>(row) * (w.K >> 8);
    const __half* orow = w.offset + static_cast<size_t>(row) * (w.K >> 8);
    reinterpret_cast<uint4*>(out + static_cast<size_t>(r) * w.K)[c] = decode_int4x8(wrow, srow, orow, c, 1.0f);
}

__device__ __forceinline__ int quantize_int8(float value, float inv_scale) {
    return min(127, max(-127, static_cast<int>(rintf(value * inv_scale))));
}

__device__ __forceinline__ uint32_t pack_i8x4(int a, int b, int c, int d) {
    return (static_cast<uint32_t>(a) & 0xffu) | ((static_cast<uint32_t>(b) & 0xffu) << 8) |
           ((static_cast<uint32_t>(c) & 0xffu) << 16) | ((static_cast<uint32_t>(d) & 0xffu) << 24);
}

__device__ __forceinline__ int quantize_int8x8(uint4 v, float inv_scale, uint32_t& even, uint32_t& odd) {
    const uint32_t words[4] = {v.x, v.y, v.z, v.w};
    int q[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        q[j * 2] = quantize_int8(__uint_as_float(words[j] << 16), inv_scale);
        q[j * 2 + 1] = quantize_int8(__uint_as_float(words[j] & 0xffff0000u), inv_scale);
    }
    even = pack_i8x4(q[0], q[2], q[4], q[6]);
    odd = pack_i8x4(q[1], q[3], q[5], q[7]);
    return q[0] + q[1] + q[2] + q[3] + q[4] + q[5] + q[6] + q[7];
}

__global__ void __launch_bounds__(256)
quantize_bf16_to_int8_eo32_kernel(const __nv_bfloat16* __restrict__ x,
                                  int8_t* __restrict__ x_q,
                                  float* __restrict__ x_gsum,
                                  float* __restrict__ x_scale, int M, int K) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* row = x + static_cast<size_t>(m) * K;
    float amax = 0.0f;
    for (int q = tid; q < (K >> 3); q += 256) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(row) + q);
        const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            amax = fmaxf(amax, fabsf(__uint_as_float(words[j] << 16)));
            amax = fmaxf(amax, fabsf(__uint_as_float(words[j] & 0xffff0000u)));
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
    __shared__ float warp_amax[8];
    __shared__ float row_scale;
    if ((tid & 31) == 0) warp_amax[tid >> 5] = amax;
    __syncthreads();
    if (tid == 0) {
#pragma unroll
        for (int i = 1; i < 8; ++i) amax = fmaxf(amax, warp_amax[i]);
        const __half scale_h = __float2half_rn(fmaxf(amax * (1.0f / 127.0f), 0x1p-24f));
        row_scale = __half2float(scale_h);
        x_scale[m] = row_scale;
    }
    __syncthreads();
    const float inv_scale = 1.0f / row_scale;
    for (int blk = tid; blk < (K >> 5); blk += 256) {
        const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(row + blk * 32) + 0);
        const uint4 v1 = __ldg(reinterpret_cast<const uint4*>(row + blk * 32) + 1);
        const uint4 v2 = __ldg(reinterpret_cast<const uint4*>(row + blk * 32) + 2);
        const uint4 v3 = __ldg(reinterpret_cast<const uint4*>(row + blk * 32) + 3);
        uint32_t ep[4], op[4];
        int sum32 = quantize_int8x8(v0, inv_scale, ep[0], op[0]);
        sum32 += quantize_int8x8(v1, inv_scale, ep[1], op[1]);
        sum32 += quantize_int8x8(v2, inv_scale, ep[2], op[2]);
        sum32 += quantize_int8x8(v3, inv_scale, ep[3], op[3]);
#pragma unroll
        for (int d = 1; d <= 4; d <<= 1) sum32 += __shfl_xor_sync(0xffffffffu, sum32, d);
        if ((tid & 7) == 0) x_gsum[static_cast<size_t>(m) * (K >> 8) + (blk >> 3)] = float(sum32);
        const uint4 even = make_uint4(ep[0], ep[1], ep[2], ep[3]);
        const uint4 odd = make_uint4(op[0], op[1], op[2], op[3]);
        uint4* dst = reinterpret_cast<uint4*>(x_q + static_cast<size_t>(m) * K + blk * 32);
        dst[0] = even;
        dst[1] = odd;
    }
}

template <int BM_CAP>
__global__ void __launch_bounds__(256)
int4_w4a8_dp4a_gemv_kernel(const Nvfp4Matrix w, const int8_t* __restrict__ x_q,
                           const float* __restrict__ x_gsum, const float* __restrict__ x_scale,
                           __nv_bfloat16* __restrict__ y, int M) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    const int row = n < w.N ? n : 0;
    const uint8_t* wrow = w.weight + static_cast<size_t>(row) * (w.K >> 1);
    const __half* srow = reinterpret_cast<const __half*>(w.scale) + static_cast<size_t>(row) * (w.K >> 8);
    const __half* orow = w.offset + static_cast<size_t>(row) * (w.K >> 8);
    const int blk_in_g = lane >> 2;
    const int t_in_blk = lane & 3;
    float facc[BM_CAP];
#pragma unroll
    for (int m = 0; m < BM_CAP; ++m) facc[m] = 0.0f;
    for (int group = 0; group < (w.K >> 8); ++group) {
        const uint32_t w4 = __ldcs(reinterpret_cast<const uint32_t*>(wrow + group * 128 + lane * 4));
        const int32_t w_even = static_cast<int32_t>(w4 & 0x0f0f0f0fu);
        const int32_t w_odd = static_cast<int32_t>((w4 >> 4) & 0x0f0f0f0fu);
        const float scale = __half2float(__ldg(srow + group));
        const float offset_scale = __half2float(__ldg(orow + group)) * scale;
#pragma unroll
        for (int m = 0; m < BM_CAP; ++m) {
            if (m < M) {
                const int8_t* xg = x_q + static_cast<size_t>(m) * w.K + group * 256 + blk_in_g * 32 + t_in_blk * 4;
                const int32_t xe = __ldg(reinterpret_cast<const int32_t*>(xg));
                const int32_t xo = __ldg(reinterpret_cast<const int32_t*>(xg + 16));
                int32_t dot = __dp4a(xe, w_even, 0);
                dot = __dp4a(xo, w_odd, dot);
                facc[m] += float(dot) * scale;
                if (lane == 0) facc[m] += offset_scale * __ldg(x_gsum + static_cast<size_t>(m) * (w.K >> 8) + group);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < BM_CAP; ++m) {
        if (m < M) {
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) facc[m] += __shfl_xor_sync(0xffffffffu, facc[m], d);
            if (lane == 0 && n < w.N) {
                y[static_cast<size_t>(m) * w.N + n] = __float2bfloat16_rn(facc[m] * __ldg(x_scale + m));
            }
        }
    }
}

__global__ void __launch_bounds__(256)
int4_bf16_gemv_fallback_kernel(const Nvfp4Matrix w, const __nv_bfloat16* __restrict__ x,
                               __nv_bfloat16* __restrict__ y, int M) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    if (n >= w.N) return;
    for (int m = 0; m < M; ++m) {
        float acc = 0.0f;
        for (int k = lane; k < w.K; k += 32) {
            float weight;
            if (w.int4_so) weight = qe_weight(w, n, k);
            else {
                int byte = w.weight[size_t(n) * (w.K / 2) + k / 2];
                int q = k & 1 ? byte >> 4 : byte & 15;
                int g = n * (w.K / 256) + k / 256;
                weight = (q + __half2float(w.offset[g])) * __half2float(reinterpret_cast<__half*>(w.scale)[g]);
            }
            acc += weight * __bfloat162float(__ldg(x + static_cast<size_t>(m) * w.K + k));
        }
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, d);
        if (lane == 0) y[static_cast<size_t>(m) * w.N + n] = __float2bfloat16_rn(acc);
    }
}

__device__ __forceinline__ int swiz_q64(int row, int q) { return q ^ ((row >> 1) & 3); }
__device__ __forceinline__ int swiz_q32(int row, int q) { return q ^ ((row >> 2) & 1); }

template <int BM, int BN>
struct alignas(16) Int4GemmSmem {
    union {
        struct {
            int8_t a[4][BM][64];
            uint8_t b[4][BN][32];
        } in;
        __nv_bfloat16 out[BM][BN + 8];
    };
};

__device__ __forceinline__ uint32_t smem_u32addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async_16(uint32_t dst, const void* src, bool valid) {
    const int bytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(bytes) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                            const int8_t* p) {
    const uint32_t addr = smem_u32addr(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

template <int BM_CAP>
__global__ void __maxnreg__(96)
int4_w4a8_gemv_mma_kernel(const Nvfp4Matrix w, const int8_t* __restrict__ x_q,
                          const float* __restrict__ x_gsum, const float* __restrict__ x_scale,
                          __nv_bfloat16* __restrict__ y, int M) {
    constexpr int WM = BM_CAP / 16;
    __shared__ int8_t a_smem[BM_CAP][256];
    __shared__ uint32_t b_smem[4][8][33];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g_id = lane >> 2;
    const int t = lane & 3;
    const int n_base = blockIdx.x * 32 + warp * 8;
    float facc[WM][4];
    int32_t iacc[WM][4];
#pragma unroll
    for (int wm = 0; wm < WM; ++wm) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            facc[wm][i] = 0.0f;
            iacc[wm][i] = 0;
        }
    }
    for (int group = 0; group < (w.K >> 8); ++group) {
        for (int idx = threadIdx.x; idx < BM_CAP * 16; idx += 128) {
            const int r = idx >> 4;
            const int q = idx & 15;
            const bool valid = r < M;
            const uint4 value = valid ? __ldg(reinterpret_cast<const uint4*>(
                x_q + static_cast<size_t>(r) * w.K + group * 256 + q * 16)) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&a_smem[r][swiz_q64(r, q) * 16]) = value;
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int n = n_base + r;
            const size_t row = n < w.N ? static_cast<size_t>(n) : 0;
            b_smem[warp][r][lane] = __ldcs(reinterpret_cast<const uint32_t*>(
                w.weight + row * (w.K >> 1) + group * 128 + lane * 4));
        }
        __syncthreads();
#pragma unroll 1
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t a[WM][4];
#pragma unroll
            for (int wm = 0; wm < WM; ++wm) {
                const int arow = wm * 16 + (lane & 15);
                ldmatrix_x4(a[wm][0], a[wm][1], a[wm][2], a[wm][3],
                            &a_smem[arow][swiz_q64(arow, ks * 2 + (lane >> 4)) * 16]);
            }
            const uint32_t vp = b_smem[warp][g_id][ks * 4 + t];
            const uint32_t b0 = vp & 0x0f0f0f0fu;
            const uint32_t b1 = (vp >> 4) & 0x0f0f0f0fu;
#pragma unroll
            for (int wm = 0; wm < WM; ++wm) {
                mma_s8_m16n8k32(iacc[wm][0], iacc[wm][1], iacc[wm][2], iacc[wm][3],
                                a[wm][0], a[wm][1], a[wm][2], a[wm][3], b0, b1,
                                iacc[wm][0], iacc[wm][1], iacc[wm][2], iacc[wm][3]);
            }
        }
        const int col0 = n_base + 2 * t;
        const int col1 = col0 + 1;
        const __half* scales = reinterpret_cast<const __half*>(w.scale);
        const float sc0 = col0 < w.N ? __half2float(__ldg(scales + static_cast<size_t>(col0) * (w.K >> 8) + group)) : 0.0f;
        const float sc1 = col1 < w.N ? __half2float(__ldg(scales + static_cast<size_t>(col1) * (w.K >> 8) + group)) : 0.0f;
        const float off0 = col0 < w.N ? __half2float(__ldg(w.offset + static_cast<size_t>(col0) * (w.K >> 8) + group)) * sc0 : 0.0f;
        const float off1 = col1 < w.N ? __half2float(__ldg(w.offset + static_cast<size_t>(col1) * (w.K >> 8) + group)) * sc1 : 0.0f;
#pragma unroll
        for (int wm = 0; wm < WM; ++wm) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int row = wm * 16 + g_id + half * 8;
                const float xg = row < M ? __ldg(x_gsum + static_cast<size_t>(row) * (w.K >> 8) + group) : 0.0f;
                const int i = half * 2;
                facc[wm][i] += float(iacc[wm][i]) * sc0 + off0 * xg;
                facc[wm][i + 1] += float(iacc[wm][i + 1]) * sc1 + off1 * xg;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) iacc[wm][i] = 0;
        }
        __syncthreads();
    }
#pragma unroll
    for (int wm = 0; wm < WM; ++wm) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = wm * 16 + g_id + half * 8;
            if (row >= M) continue;
            const float xs = __ldg(x_scale + row);
            const int col0 = n_base + 2 * t;
            const int i = half * 2;
            if (col0 < w.N) y[static_cast<size_t>(row) * w.N + col0] = __float2bfloat16_rn(facc[wm][i] * xs);
            if (col0 + 1 < w.N) y[static_cast<size_t>(row) * w.N + col0 + 1] = __float2bfloat16_rn(facc[wm][i + 1] * xs);
        }
    }
}

template <int BM, int BN, int THREADS>
__device__ __forceinline__ void load_int4_tile(Int4GemmSmem<BM, BN>& smem, int stage,
                                               int m_base, int n_base, int k0, int M,
                                               const int8_t* __restrict__ x_q,
                                               const Nvfp4Matrix& w) {
    for (int idx = threadIdx.x; idx < BM * 4; idx += THREADS) {
        const int r = idx >> 2;
        const int q = idx & 3;
        const bool valid = m_base + r < M;
        const size_t row = valid ? static_cast<size_t>(m_base + r) : 0;
        cp_async_16(smem_u32addr(&smem.in.a[stage][r][swiz_q64(r, q) * 16]),
                    x_q + row * w.K + k0 + q * 16, valid);
    }
    for (int idx = threadIdx.x; idx < BN * 2; idx += THREADS) {
        const int r = idx >> 1;
        const int q = idx & 1;
        const bool valid = n_base + r < w.N;
        const size_t row = valid ? static_cast<size_t>(n_base + r) : 0;
        cp_async_16(smem_u32addr(&smem.in.b[stage][r][swiz_q32(r, q) * 16]),
                    w.weight + row * (w.K >> 1) + (k0 >> 1) + q * 16, valid);
    }
    cp_async_commit();
}

template <int BM, int BN>
__device__ __forceinline__ void int4_tile_base(int& m_base, int& n_base, int M, int N) {
    constexpr int GROUP_M = 8;
    const int tiles_m = (M + BM - 1) / BM;
    const int tiles_n = (N + BN - 1) / BN;
    const int tile = blockIdx.x;
    const int tiles_per_group = GROUP_M * tiles_n;
    const int group_id = tile / tiles_per_group;
    const int first_m = group_id * GROUP_M;
    const int actual_gm = min(GROUP_M, tiles_m - first_m);
    const int in_group = tile - group_id * tiles_per_group;
    const int tile_m = first_m + (in_group % actual_gm);
    int tile_n = in_group / actual_gm;
    if (group_id & 1) tile_n = tiles_n - 1 - tile_n;
    m_base = tile_m * BM;
    n_base = tile_n * BN;
}

template <int BM, int BN, int THREADS>
__device__ __forceinline__ void int4_mma_body(Int4GemmSmem<BM, BN>& smem,
                                              const int8_t* __restrict__ x_q,
                                              const float* __restrict__ x_gsum,
                                              const float* __restrict__ x_scale,
                                              const Nvfp4Matrix& w,
                                              __nv_bfloat16* __restrict__ y, int M) {
    constexpr int WARPS_M = 2;
    constexpr int WARPS_N = THREADS / 64;
    constexpr int WM = BM / 32;
    constexpr int WN = BN / (WARPS_N * 8);
    int m_base, n_base;
    int4_tile_base<BM, BN>(m_base, n_base, M, w.N);
    const int warp = threadIdx.x >> 5;
    const int warp_m = warp & (WARPS_M - 1);
    const int warp_n = warp / WARPS_M;
    const int lane = threadIdx.x & 31;
    int32_t iacc[WM][WN][4];
    float facc[WM][WN][4];
#pragma unroll
    for (int wm = 0; wm < WM; ++wm)
#pragma unroll
        for (int wn = 0; wn < WN; ++wn)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                iacc[wm][wn][i] = 0;
                facc[wm][wn][i] = 0.0f;
            }

    const int num_k = w.K >> 6;
    if (num_k < 4) return;
#pragma unroll 1
    for (int s = 0; s < 3; ++s) {
        load_int4_tile<BM, BN, THREADS>(smem, s, m_base, n_base, s * 64, M, x_q, w);
    }
    for (int ki = 0; ki < num_k; ++ki) {
        const int rem = min(2, num_k - 1 - ki);
        if (rem == 2) cp_async_wait_group<2>();
        else if (rem == 1) cp_async_wait_group<1>();
        else cp_async_wait_group<0>();
        __syncthreads();
        if (ki + 3 < num_k) {
            load_int4_tile<BM, BN, THREADS>(smem, (ki + 3) & 3, m_base, n_base, (ki + 3) * 64, M, x_q, w);
        }
        const int cur = ki & 3;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t a[WM][4];
#pragma unroll
            for (int wm = 0; wm < WM; ++wm) {
                const int arow = warp_m * (BM / 2) + wm * 16 + (lane & 15);
                ldmatrix_x4(a[wm][0], a[wm][1], a[wm][2], a[wm][3],
                            &smem.in.a[cur][arow][swiz_q64(arow, ks * 2 + (lane >> 4)) * 16]);
            }
#pragma unroll
            for (int wn = 0; wn < WN; ++wn) {
                const int n0 = warp_n * (BN / WARPS_N) + wn * 8;
                const int brow = n0 + (lane >> 2);
                const uint32_t vp = *reinterpret_cast<const uint32_t*>(
                    &smem.in.b[cur][brow][swiz_q32(brow, ks) * 16 + (lane & 3) * 4]);
                const uint32_t b0 = vp & 0x0f0f0f0fu;
                const uint32_t b1 = (vp >> 4) & 0x0f0f0f0fu;
#pragma unroll
                for (int wm = 0; wm < WM; ++wm) {
                    mma_s8_m16n8k32(iacc[wm][wn][0], iacc[wm][wn][1], iacc[wm][wn][2], iacc[wm][wn][3],
                                    a[wm][0], a[wm][1], a[wm][2], a[wm][3], b0, b1,
                                    iacc[wm][wn][0], iacc[wm][wn][1], iacc[wm][wn][2], iacc[wm][wn][3]);
                }
            }
        }
        if ((ki & 3) == 3) {
            const int group = ki >> 2;
#pragma unroll
            for (int wn = 0; wn < WN; ++wn) {
                const int c = warp_n * (BN / WARPS_N) + wn * 8 + 2 * (lane & 3);
                const int col0 = n_base + c;
                const int col1 = col0 + 1;
                const __half* scales = reinterpret_cast<const __half*>(w.scale);
                const float sc0 = col0 < w.N ? __half2float(__ldg(scales + static_cast<size_t>(col0) * (w.K >> 8) + group)) : 0.0f;
                const float sc1 = col1 < w.N ? __half2float(__ldg(scales + static_cast<size_t>(col1) * (w.K >> 8) + group)) : 0.0f;
                const float off0 = col0 < w.N ? __half2float(__ldg(w.offset + static_cast<size_t>(col0) * (w.K >> 8) + group)) * sc0 : 0.0f;
                const float off1 = col1 < w.N ? __half2float(__ldg(w.offset + static_cast<size_t>(col1) * (w.K >> 8) + group)) * sc1 : 0.0f;
#pragma unroll
                for (int wm = 0; wm < WM; ++wm) {
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const int i = half * 2;
                        const int row = m_base + warp_m * (BM / 2) + wm * 16 + (lane >> 2) + half * 8;
                        const float xg = row < M ? __ldg(x_gsum + static_cast<size_t>(row) * (w.K >> 8) + group) : 0.0f;
                        facc[wm][wn][i] += float(iacc[wm][wn][i]) * sc0 + off0 * xg;
                        facc[wm][wn][i + 1] += float(iacc[wm][wn][i + 1]) * sc1 + off1 * xg;
                    }
#pragma unroll
                    for (int i = 0; i < 4; ++i) iacc[wm][wn][i] = 0;
                }
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int wm = 0; wm < WM; ++wm) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int r = warp_m * (BM / 2) + wm * 16 + (lane >> 2) + half * 8;
            const int row = m_base + r;
            if (row >= M) continue;
            const float xs = __ldg(x_scale + row);
#pragma unroll
            for (int wn = 0; wn < WN; ++wn) {
                const int c = warp_n * (BN / WARPS_N) + wn * 8 + 2 * (lane & 3);
                const int i = half * 2;
                if (n_base + c < w.N) {
                    *reinterpret_cast<__nv_bfloat162*>(&smem.out[r][c]) =
                        __floats2bfloat162_rn(facc[wm][wn][i] * xs, facc[wm][wn][i + 1] * xs);
                }
            }
        }
    }
    __syncthreads();
    if (n_base + BN <= w.N && (w.N & 7) == 0) {
        constexpr int CHUNKS = BN / 8;
        for (int idx = threadIdx.x; idx < BM * CHUNKS; idx += THREADS) {
            const int r = idx / CHUNKS;
            const int c = idx % CHUNKS;
            const int row = m_base + r;
            if (row < M) {
                *reinterpret_cast<uint4*>(y + static_cast<size_t>(row) * w.N + n_base + c * 8) =
                    *reinterpret_cast<const uint4*>(&smem.out[r][c * 8]);
            }
        }
    } else {
        for (int idx = threadIdx.x; idx < BM * BN; idx += THREADS) {
            const int r = idx / BN;
            const int c = idx % BN;
            const int row = m_base + r;
            const int col = n_base + c;
            if (row < M && col < w.N) y[static_cast<size_t>(row) * w.N + col] = smem.out[r][c];
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define NVB_INT4_GEMM_MIN_BLOCKS 1
#else
#define NVB_INT4_GEMM_MIN_BLOCKS 2
#endif

template <int BM, int BN>
__global__ void __launch_bounds__(BM == 64 ? 256 : 128, BM == 32 ? 4 : NVB_INT4_GEMM_MIN_BLOCKS)
int4_w4a8_mma_gemm_kernel(const int8_t* __restrict__ x_q, const float* __restrict__ x_gsum,
                          const float* __restrict__ x_scale, const Nvfp4Matrix w,
                          __nv_bfloat16* __restrict__ y, int M) {
    constexpr int THREADS = BM == 64 ? 256 : 128;
    __shared__ Int4GemmSmem<BM, BN> smem;
    int4_mma_body<BM, BN, THREADS>(smem, x_q, x_gsum, x_scale, w, y, M);
}

// Exchange one bit of the lane index with the same bit of the word index.
template<int B>
__device__ __forceinline__ void qe_swap(unsigned& a, unsigned& b, int t, unsigned mask) {
    unsigned incoming = __shfl_xor_sync(mask, (t & B) ? a : b, B);
    if (t & B) a = incoming;
    else b = incoming;
}

template<bool Cache, bool Premax = false>
__global__ void quantize_bf16_to_int8_qe_kernel(const __nv_bfloat16* x, uint4* q, float* sums,
                                                float* scales, int M, int K, const unsigned* row_amax = nullptr) {
    int m = blockIdx.x, pad = gridDim.x, tid = threadIdx.x;
    auto src = reinterpret_cast<const uint4*>(x + size_t(m < M ? m : 0) * K);
    uint4 buf[4];
    float amax = 0;
    if constexpr (Premax) {
        if (m < M) amax = __uint_as_float(row_amax[m]);
    } else {
#pragma unroll
        for (int i = 0; i < (Cache ? 2 : (K + 4095) / 4096); ++i) {
            int b = tid + i * 256;
            if (b >= K / 16) continue;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint4 v = m < M ? src[b * 2 + j] : uint4{};
                if constexpr (Cache) buf[i * 2 + j] = v;
#pragma unroll
                for (int k = 0; k < 8; ++k)
                    amax = fmaxf(amax, fabsf(__bfloat162float(reinterpret_cast<__nv_bfloat16*>(&v)[k])));
            }
        }
        __shared__ float maxima[8];
        for (int d = 16; d; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(~0u, amax, d));
        if (!(tid & 31)) maxima[tid / 32] = amax;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, maxima[i]);
    }
    float scale = __half2float(__float2half_rn(fmaxf(amax * (1.f / 127.f), 0x1p-24f)));
    if (!tid) scales[m] = m < M ? scale : 0;
    float inv = 1.f / scale;
#pragma unroll
    for (int i = 0; i < (Cache ? 2 : (K + 4095) / 4096); ++i) {
        int b = tid + i * 256;
        if (b >= K / 16) continue;
        // K/16 is a multiple of 16, so every participating half warp is complete.
        unsigned mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
        int sum = 0;
        unsigned a[4];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            uint4 v;
            if constexpr (Cache) v = buf[i * 2 + j];
            else v = m < M ? src[b * 2 + j] : uint4{};
            int z[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                z[k] = quantize_int8(__bfloat162float(reinterpret_cast<__nv_bfloat16*>(&v)[k]), inv);
                sum += z[k];
            }
            a[2*j] = pack_i8x4(z[0], z[1], z[2], z[3]);
            a[2*j+1] = pack_i8x4(z[4], z[5], z[6], z[7]);
        }
        int t = tid & 3, g = b / 16;
        qe_swap<1>(a[0], a[1], t, mask);
        qe_swap<1>(a[2], a[3], t, mask);
        qe_swap<2>(a[0], a[2], t, mask);
        qe_swap<2>(a[1], a[3], t, mask);
        q[((size_t(g) * (pad / 8) + m / 8) * 4 + ((b / 4) & 3)) * 32 + (m & 7) * 4 + t] =
            make_uint4(a[0], a[1], a[2], a[3]);
        for (int d = 8; d; d >>= 1) sum += __shfl_xor_sync(mask, sum, d);
        if (!(tid & 15)) sums[size_t(g) * pad + m] = float(sum);
    }
}

__device__ __forceinline__ float qe_dot(int v) {
    return __fsub_rn(__uint_as_float(unsigned(v) + 0x4b400000u), 12582912.f);
}

using B16 = __nv_bfloat16;

// Match the eight BF16 values per lane and reduction order of post_vec.
__device__ __forceinline__ float qe_block_sum(float v) {
    __shared__ float partial[8];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int d = 16; d; d >>= 1) v += __shfl_down_sync(~0u, v, d);
    if (!lane) partial[warp] = v;
    __syncthreads();
    if (!warp) {
        float sum = lane < 8 ? partial[lane] : 0;
        for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(~0u, sum, d);
        if (!lane) partial[0] = sum;
    }
    __syncthreads();
    float result = partial[0];
    __syncthreads();
    return result;
}

template<bool Gate, bool AddPeer = false, bool Quantize = true>
__global__ void elementwise_to_int8_qe_kernel(
    B16* x, const B16* y, const B16* post, const B16* pre, int kd,
    uint4* q, float* sums, float* scales, int M, int H, float ep, float en,
    const B16* y_peer = nullptr, B16* out_h = nullptr) {
    int m = blockIdx.x, pad = gridDim.x, tid = threadIdx.x;
    size_t base = size_t(m) * H;
    uint4 buf[4] = {};
    float sum = 0, amax = 0;
    if (m < M) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int j = (tid + i * 256) * 8;
            if (j >= H) continue;
            buf[i] = *reinterpret_cast<const uint4*>(y + base + j);
            if constexpr (AddPeer) {
                uint4 peer = *reinterpret_cast<const uint4*>(y_peer + base + j);
                auto* local = reinterpret_cast<__nv_bfloat162*>(&buf[i]);
                auto* remote = reinterpret_cast<__nv_bfloat162*>(&peer);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 a = __bfloat1622float2(local[k]), b = __bfloat1622float2(remote[k]);
                    local[k] = __float22bfloat162_rn(make_float2(a.x + b.x, a.y + b.y));
                }
            }
            if constexpr (!Gate) {
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float v = __bfloat162float(reinterpret_cast<B16*>(&buf[i])[k]);
                    sum += v * v;
                }
            }
        }
        float norm = 1;
        if constexpr (!Gate) {
            float inv = rsqrtf(qe_block_sum(sum) / H + ep);
            float sum2 = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int j = (tid + i * 256) * 8;
                if (j >= H) continue;
                uint4 a = *reinterpret_cast<const uint4*>(x + base + j);
                uint4 p = *reinterpret_cast<const uint4*>(post + j);
                auto* v = reinterpret_cast<B16*>(&buf[i]);
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    B16 z = __float2bfloat16_rn(__bfloat162float(v[k]) * inv *
                        (1.f + __bfloat162float(reinterpret_cast<B16*>(&p)[k])));
                    v[k] = __float2bfloat16_rn(__bfloat162float(reinterpret_cast<B16*>(&a)[k]) +
                                              __bfloat162float(z));
                    float f = __bfloat162float(v[k]);
                    sum2 += f * f;
                }
                *reinterpret_cast<uint4*>(x + base + j) = buf[i];
            }
            if constexpr (!Quantize) {
                if (!out_h) return;
            }
            norm = rsqrtf(qe_block_sum(sum2) / H + en);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int j = (tid + i * 256) * 8;
            if (j >= H) continue;
            size_t off = Gate ? size_t(m) * (2 * H + 2 * kd) + H + 2 * kd : 0;
            uint4 p = *reinterpret_cast<const uint4*>(pre + off + j);
            auto* v = reinterpret_cast<B16*>(&buf[i]);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                float g = __bfloat162float(reinterpret_cast<B16*>(&p)[k]);
                float a = __bfloat162float(v[k]);
                v[k] = __float2bfloat16_rn(Gate ? a / (1.f + expf(-g)) : a * norm * (1.f + g));
                if constexpr (Quantize) amax = fmaxf(amax, fabsf(__bfloat162float(v[k])));
            }
            if constexpr (!Quantize) *reinterpret_cast<uint4*>(out_h + base + j) = buf[i];
        }
    }
    if constexpr (Quantize) {
        __shared__ float maxima[8];
        for (int d = 16; d; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(~0u, amax, d));
        if (!(tid & 31)) maxima[tid / 32] = amax;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, maxima[i]);
        float scale = __half2float(__float2half_rn(fmaxf(amax * (1.f / 127.f), 0x1p-24f)));
        if (!tid) scales[m] = m < M ? scale : 0;
        float inv = 1.f / scale;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int b = tid + i * 256;
            if (b >= H / 8) continue;
            int z[8], total = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                z[k] = quantize_int8(__bfloat162float(reinterpret_cast<B16*>(&buf[i])[k]), inv);
                total += z[k];
            }
            // Pair adjacent lanes, then transpose the four even lanes of each octet.
            unsigned a = pack_i8x4(z[0],z[1],z[2],z[3]), b1 = pack_i8x4(z[4],z[5],z[6],z[7]);
            unsigned c = __shfl_xor_sync(~0u, a, 1), d = __shfl_xor_sync(~0u, b1, 1);
            qe_swap<2>(a,b1,tid,~0u);
            qe_swap<2>(c,d,tid,~0u);
            qe_swap<4>(a,c,tid,~0u);
            qe_swap<4>(b1,d,tid,~0u);
            int g = b / 32;
            if (!(tid & 1))
                q[((size_t(g) * (pad / 8) + m / 8) * 4 + ((b / 8) & 3)) * 32 + (m & 7) * 4 + ((tid / 2) & 3)] =
                    make_uint4(a,b1,c,d);
            for (int step = 16; step; step >>= 1) total += __shfl_down_sync(~0u, total, step);
            if (!(tid & 31)) sums[size_t(g) * pad + m] = float(total);
        }
    }
}

__device__ __forceinline__ B16 qe_swiglu(float a, float b, float scale) {
    float gate = __bfloat162float(__float2bfloat16_rn(a * scale));
    float up = __bfloat162float(__float2bfloat16_rn(b * scale));
    return __float2bfloat16_rn((gate / (1.f + expf(-gate))) * up);
}

template<int BM, bool GLU_OUT>
__global__ void int4_qe_dp4a_gemv_kernel(Nvfp4Matrix w, const uint4* q, const float* sums,
                                         const float* scales, __nv_bfloat16* y, int M, unsigned* row_amax) {
    int tile = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    int r = lane / 4, c = lane & 3, G = w.K / 256;
    if (tile >= w.N / 16) return;
    float acc[BM][2] = {};
    for (int g = 0; g < G; ++g) {
        int dots[BM][2] = {};
        uint2 so = w.int4_so[(size_t(tile) * G + g) * 8 + r];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint4 v = __ldcs(reinterpret_cast<const uint4*>(w.weight) + ((size_t(tile) * G + g) * 4 + k) * 32 + lane);
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                uint4 x = q[(g * 4 + k) * 32 + m * 4 + c];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int a = reinterpret_cast<int*>(&v)[j], b = reinterpret_cast<int*>(&x)[j];
                    dots[m][0] = __dp4a(a & 0x0f0f0f0f, b, dots[m][0]);
                    dots[m][1] = __dp4a(int(a & 0xf0f0f0f0), b, dots[m][1]);
                }
            }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float2 f = qe_pair(h ? so.y : so.x);
            if (h) f = make_float2(f.x / 16, f.y * 16 + 128);
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                int d = dots[m][h];
                d += __shfl_xor_sync(~0u, d, 1);
                d += __shfl_xor_sync(~0u, d, 2);
                acc[m][h] += (qe_dot(d) + f.y * sums[g * 8 + m]) * f.x;
            }
        }
    }
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m >= M) continue;
        if constexpr (GLU_OUT) {
            B16 v = qe_swiglu(acc[m][0], acc[m][1], scales[m]);
            if (!c) y[size_t(m) * (w.N / 2) + tile * 8 + r] = v;
            float amax = fabsf(__bfloat162float(v));
            for (int d = 16; d >= 4; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(~0u, amax, d));
            if (!lane && row_amax) atomicMax(row_amax + m, __float_as_uint(amax));
        } else if (!c) {
            for (int h = 0; h < 2; ++h) {
                int col = w.int4_glu_packed ? tile * 8 + r + h * (w.N / 2) : tile * 16 + r + h * 8;
                y[size_t(m) * w.N + col] = __float2bfloat16_rn(acc[m][h] * scales[m]);
            }
        }
    }
}

struct QeWork {
    unsigned* ticket;
    unsigned* flags;
    float4* ws;
    int full, pieces, total;
};

template<int CT, int NC, int NS>
union QeStorage {
    struct {
        uint4 a[NS][CT][32], b[NS][NC][32];
        uint2 so[4][CT][8];
        float sum[4][NC * 8];
    } pipe;
    unsigned short out[NC * 8][CT * 16 + 8];
};

template<int Depth>
__device__ __forceinline__ void qe_wait(int remaining) {
    if constexpr (Depth == 0) cp_async_wait_group<0>();
    else if (remaining >= Depth) cp_async_wait_group<Depth>();
    else qe_wait<Depth - 1>(remaining);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define NVB_QE_MIN_BLOCKS(RW, TW, MR, NT, NS) 1
#else
#define NVB_QE_MIN_BLOCKS(RW, TW, MR, NT, NS) \
    (((RW) * (TW) == 8 && (MR) * (NT) <= 8 && sizeof(QeStorage<(RW) * (MR), (TW) * (NT), (NS)>) <= 49152) ? 2 : \
     ((RW) * (TW) == 4 && (MR) * (NT) <= 4 && sizeof(QeStorage<(RW) * (MR), (TW) * (NT), (NS)>) <= 32768) ? 3 : \
     ((RW) * (TW) == 4 && (MR) * (NT) > 4 && sizeof(QeStorage<(RW) * (MR), (TW) * (NT), (NS)>) <= 49152) ? 2 : \
     ((RW) * (TW) == 2 && sizeof(QeStorage<(RW) * (MR), (TW) * (NT), (NS)>) <= 16384) ? 6 : 1)
#endif

template<int RW, int TW, int MR, int NT, int NS, bool GLU_OUT>
__global__ void __launch_bounds__(RW * TW * 32, NVB_QE_MIN_BLOCKS(RW, TW, MR, NT, NS))
int4_qe_mma_kernel(Nvfp4Matrix w, const uint4* q, const float* sums, const float* scales,
                   __nv_bfloat16* y, int M, unsigned* row_amax, QeWork plan) {
    constexpr int CT = RW * MR, NC = TW * NT, R = CT * 16, T = NC * 8, W = RW * TW;
    static_assert(NS >= 3 && NS <= 8);
    using Storage = QeStorage<CT, NC, NS>;
    static_assert(sizeof(Storage) <= 99 * 1024);
    extern __shared__ __align__(128) char smem_raw[];
    auto& storage = *reinterpret_cast<Storage*>(smem_raw);
    auto& s = storage.pipe;
    __shared__ unsigned work, arrival;
    int tid = threadIdx.x, warp = tid / 32, lane = tid & 31;
    int rw = warp / TW, tw = warp % TW, r = lane / 4, c = lane % 4;
    int nr = (w.N + R - 1) / R, nm = (M + T - 1) / T;
    int G = w.K / 256, pad = (M + 7) & ~7;
    while (true) {
        // One terminal ticket per CTA wraps the counter back to zero.
        if (!tid) work = plan.ticket ? atomicInc(plan.ticket, plan.total + gridDim.x - 1) : blockIdx.x;
        __syncthreads();
        int id = work;
        if (id >= plan.total) return;
        int unit = id, g_beg = 0, g_end = G;
        int k_idx = id - plan.full, tail = 0;
        if (k_idx >= 0) {
            tail = k_idx / plan.pieces;
            int p = k_idx - tail * plan.pieces;
            unit = plan.full + tail;
            g_beg = p * G / plan.pieces;
            g_end = (p + 1) * G / plan.pieces;
        }
        int ki_beg = 4 * g_beg, total_k = 4 * (g_end - g_beg);
        // A pair of interleaved tiles and the corresponding gate/up tiles
        // must split the same logical rows, including in a partial token band.
        bool pair = plan.pieces > 1 && w.N % (2 * R) == 0;
        int row_tiles = pair ? nr / 2 : nr;
        int index = pair ? unit / 2 : unit;
        int br = index % row_tiles, bm = index / row_tiles;
        if (M > 64) {
            int band = index / (row_tiles * 8);
            int len = min(8, nm - band * 8);
            int idx = index - band * row_tiles * 8;
            br = idx / len;
            if (band & 1) br = row_tiles - 1 - br;
            bm = band * 8 + idx % len;
        }
        if (pair)
            br = w.int4_glu_packed ? br * 2 + (unit & 1) : br + (unit & 1) * row_tiles;
        auto issue = [&](int ki, int slot) {
            int g = ki / 4;
#pragma unroll
            for (int a = warp; a < CT; a += W) {
                int tile = br * CT + a;
                cp_async_16(smem_u32addr(&s.a[slot][a][lane]),
                            reinterpret_cast<const uint4*>(w.weight) + (size_t(tile) * G * 4 + ki) * 32 + lane,
                            tile < w.N / 16);
            }
#pragma unroll
            for (int b = warp; b < NC; b += W) {
                int nt = bm * NC + b;
                cp_async_16(smem_u32addr(&s.b[slot][b][lane]),
                            q + ((size_t(g) * (pad / 8) + nt) * 4 + (ki & 3)) * 32 + lane, nt < pad / 8);
            }
            if (!(ki & 3)) {
                if (tid < CT * 4) {
                    int tile = br * CT + tid / 4;
                    cp_async_16(smem_u32addr(&s.so[g & 3][tid / 4][tid % 4 * 2]),
                                w.int4_so + (size_t(tile) * G + g) * 8 + tid % 4 * 2, tile < w.N / 16);
                }
                if (tid < T / 4) {
                    int m = bm * T + tid * 4;
                    cp_async_16(smem_u32addr(&s.sum[g & 3][tid * 4]), sums + size_t(g) * pad + m, m < pad);
                }
            }
        };
        float acc[MR][NT][4] = {};
        int dots[MR][NT][4] = {};
#pragma unroll
        for (int i = 0; i < NS - 1; ++i) {
            if (i < total_k) {
                issue(ki_beg + i, i);
                cp_async_commit();
            }
        }
        for (int step = 0; step < total_k; ++step) {
            int ki = ki_beg + step;
            qe_wait<NS - 2>(total_k - 1 - step);
            // All readers of the previous slot are finished. It is now safe to refill
            // that slot while consuming this step, including across group boundaries.
            __syncthreads();
            int next = step + NS - 1;
            if (next < total_k) {
                issue(ki_beg + next, next % NS);
                cp_async_commit();
            }
            uint4 x[NT];
#pragma unroll
            for (int n = 0; n < NT; ++n) x[n] = s.b[step % NS][tw * NT + n][lane];
#pragma unroll
            for (int i = 0; i < MR; ++i) {
                uint4 v = s.a[step % NS][rw * MR + i][lane];
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    auto& d = dots[i][n];
                    constexpr unsigned L = 0x0f0f0f0f, H = ~L;
                    mma_s8_m16n8k32(d[0],d[1],d[2],d[3],v.x&L,v.x&H,v.y&L,v.y&H,
                                     x[n].x,x[n].y,d[0],d[1],d[2],d[3]);
                    mma_s8_m16n8k32(d[0],d[1],d[2],d[3],v.z&L,v.z&H,v.w&L,v.w&H,
                                     x[n].z,x[n].w,d[0],d[1],d[2],d[3]);
                }
            }
            if ((ki & 3) == 3) {
                int slot = (ki / 4) & 3;
#pragma unroll
                for (int i = 0; i < MR; ++i) {
                    uint2 so = s.so[slot][rw * MR + i][r];
                    float2 lo = qe_pair(so.x), hi = qe_pair(so.y);
                    hi = make_float2(hi.x * .0625f, hi.y * 16 + 128);
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float2 f = j < 2 ? lo : hi;
                            float sum = s.sum[slot][(tw * NT + n) * 8 + c * 2 + j % 2];
                            acc[i][n][j] += (qe_dot(dots[i][n][j]) + f.y * sum) * f.x;
                            dots[i][n][j] = 0;
                        }
                    }
                }
            }
        }
        // The last wait drained the pipeline. Synchronize readers before aliasing
        // the shared buffers with the transposed output tile.
        __syncthreads();
        if (k_idx >= 0) {
            constexpr int Threads = W * 32;
            constexpr int Stride = MR * NT * Threads;
            auto* dest = plan.ws + size_t(k_idx) * Stride + tid;
#pragma unroll
            for (int i = 0; i < MR; ++i) {
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    auto& v = acc[i][n];
                    dest[(i * NT + n) * Threads] = make_float4(v[0], v[1], v[2], v[3]);
                }
            }
            __threadfence();
            __syncthreads();
            if (!tid) arrival = atomicInc(plan.flags + tail, plan.pieces - 1);
            __syncthreads();
            if (arrival != unsigned(plan.pieces - 1)) {
                __syncthreads();
                continue;
            }
            __threadfence();
            // Read through L2, bypassing stale L1 lines from previous launches.
            auto* src = plan.ws + size_t(tail * plan.pieces) * Stride + tid;
            for (int p = 0; p < plan.pieces; ++p) {
#pragma unroll
                for (int i = 0; i < MR; ++i) {
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        float4 v = __ldcg(src + p * Stride + (i * NT + n) * Threads);
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            acc[i][n][j] = (p ? acc[i][n][j] : 0.f) + reinterpret_cast<float*>(&v)[j];
                    }
                }
            }
        }
        constexpr int Width = GLU_OUT ? R / 2 : R;
#pragma unroll
        for (int n = 0; n < NT; ++n) {
#pragma unroll
            for (int j = 0; j < (GLU_OUT ? 2 : 4); ++j) {
                int t = (tw * NT + n) * 8 + c * 2 + j % 2;
                float scale = bm * T + t < M ? scales[bm * T + t] : 0;
#pragma unroll
                for (int i = 0; i < MR; ++i) {
                    int tile = rw * MR + i;
                    if constexpr (GLU_OUT) {
                        B16 v = qe_swiglu(acc[i][n][j], acc[i][n][j + 2], scale);
                        storage.out[t][tile * 8 + r] = __bfloat16_as_ushort(v);
                    } else {
                        storage.out[t][tile * 16 + r + (j / 2) * 8] =
                            __bfloat16_as_ushort(__float2bfloat16_rn(acc[i][n][j] * scale));
                    }
                }
            }
        }
        __syncthreads();
        static_assert((T * (Width / 8)) % 32 == 0);
        for (int z = tid; z < T * Width / 8; z += W * 32) {
            int t = z / (Width / 8), m = bm * T + t, col = z * 8 % Width;
            int row = br * Width + col, stride = GLU_OUT ? w.N / 2 : w.N;
            if (!GLU_OUT && w.int4_glu_packed)
                row = row / 16 * 8 + (row & 8 ? w.N / 2 : 0);
            float amax = 0;
            if (m < M && row < stride) {
                uint4 v = *reinterpret_cast<uint4*>(&storage.out[t][col]);
                *reinterpret_cast<uint4*>(y + size_t(m) * stride + row) = v;
                if constexpr (GLU_OUT) {
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        amax = fmaxf(amax, fabsf(__bfloat162float(reinterpret_cast<B16*>(&v)[j])));
                }
            }
            if constexpr (GLU_OUT) {
                // Each token spans Width/8 consecutive lanes; all 32 lanes of every active warp enter.
                for (int d = Width / 16; d; d >>= 1)
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
                if (!col && m < M && row_amax && amax > 0.f) atomicMax(row_amax + m, __float_as_uint(amax));
            }
        }
        if (!plan.ticket) return;
        __syncthreads();
    }
}

struct Int4DevState {
    int occupancy[11][2]{};  // Dispatch tile, GLU_OUT
    std::once_flag init;
    int sm_count = 0;
    // Distinct scratch allocations may execute concurrently (e.g. draft and target).
    // Their captured graphs must never share a ticket or arrival counters.
    static constexpr int Slots = 16;
    std::atomic<uint4*> keys[Slots]{};
    unsigned* counters = nullptr;

    unsigned* control(uint4* q) {
        for (int i = 0; i < Slots; ++i) {
            auto* key = keys[i].load(std::memory_order_relaxed);
            if (key == q || (!key && (keys[i].compare_exchange_strong(key, q) || key == q)))
                return counters + i * 513;
        }
        return nullptr;
    }
};

template<class F>
void dispatch_qe_mma(int N, int M, F mma) {
    if (M <= 16) {
        if (N < 6656) mma.template operator()<0,2,1,1,2,6>();
        else if (N < 16384) mma.template operator()<1,4,1,1,2,6>();
        else mma.template operator()<2,4,1,2,2,6>();
    } else if (M <= 32) {
        if (N < 6656) mma.template operator()<3,2,2,1,2,6>();
        else if (N < 16384) mma.template operator()<4,4,1,1,4,6>();
        else mma.template operator()<5,4,2,2,2,6>();
    } else if (M <= 48) {
        if (N < 16384) mma.template operator()<6,4,2,1,3,8>();
        else mma.template operator()<7,4,2,2,3,6>();
    } else if (M > 64 && ((N+127)/128) * ((M+63)/64) >= 96) mma.template operator()<8,2,2,4,4,4>();
    else if (N <= 512 || (M <= 64 && N < 16384)) mma.template operator()<9,4,2,1,4,6>();
    else mma.template operator()<10,4,2,2,4,5>();
}

Int4DevState& ensure_int4_device_init() {
    // Per-device state keyed by CUDA ordinal. The map mutex only guards lookup/insert; one-time
    // initialization runs outside it so concurrent TP=2 init threads do not serialize each other.
    static std::mutex map_mutex;
    static std::unordered_map<int, std::unique_ptr<Int4DevState>> states;
    thread_local int cached_dev = -1;
    thread_local Int4DevState* cached_state = nullptr;
    int dev;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (dev < 0) throw std::runtime_error("INT4 device ordinal out of range");
    if (dev == cached_dev) return *cached_state;
    Int4DevState* ptr;
    {
        std::lock_guard<std::mutex> lock(map_mutex);
        auto& slot = states[dev];
        if (!slot) slot = std::make_unique<Int4DevState>();
        ptr = slot.get();
    }
    auto& state = *ptr;
    std::call_once(state.init, [&] {
        CUDA_CHECK(cudaDeviceGetAttribute(&state.sm_count, cudaDevAttrMultiProcessorCount, dev));
        auto init = [&]<int Tile, int RW, int TW, int MR, int NT, int NS>() {
            constexpr int bytes = sizeof(QeStorage<RW * MR, TW * NT, NS>);
            auto configure = [&](auto kernel, bool glu) {
                auto& occ = state.occupancy[Tile][glu];
                if (occ) return;
                CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
                CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kernel, RW * TW * 32, bytes));
            };
            configure(int4_qe_mma_kernel<RW,TW,MR,NT,NS,false>, false);
            configure(int4_qe_mma_kernel<RW,TW,MR,NT,NS,true>, true);
        };
        for (int m : {16, 32, 48, 64})
            for (int n : {4352, 6656, 17408}) dispatch_qe_mma(n, m, init);
        dispatch_qe_mma(6656, 2048, init);
        constexpr size_t bytes = Int4DevState::Slots * 513 * sizeof(unsigned);
        CUDA_CHECK(cudaMalloc(&state.counters, bytes));
        CUDA_CHECK(cudaMemset(state.counters, 0, bytes));
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
    });
    cached_dev = dev;
    cached_state = ptr;
    return state;
}

struct TailPlan { int full, pieces; };

TailPlan plan_ksplit(int units, int groups, int grid, int capacity, int granularity) {
    TailPlan best{units, 1};
    if (!units || groups < 4 || capacity < 4) return best;
    int waves = (units + grid - 1) / grid;
    double ideal = double(units) * groups / grid;
    double cost = waves * groups;
    if (cost <= ideal * 1.04) return best;
    int remainder = units % grid;
    // Splitting most of a nearly full first wave costs more than it saves.
    if (units < grid && units * 2 > grid) return best;
    // Price a partial final wave in group steps. Include a small reduction
    // penalty per piece and prefer fewer split tiles for equal costs.
    for (int tail = ((remainder + granularity - 1) / granularity) * granularity;
         tail <= std::min({units, grid, 512, capacity / 2}); tail += granularity) {
        for (int k = 2; k <= std::min({8, groups / 2, capacity / tail}); ++k) {
            int work = units + tail * (k - 1);
            int idle = (grid - work % grid) % grid;
            double estimate = ideal + double(idle) * ((groups + k - 1) / k) / grid
                              + 0.25 * k + double(tail - remainder) * groups / grid;
            if (estimate < cost) {
                cost = estimate;
                best = {units - tail, k};
            }
        }
    }
    return best;
}

template<bool GLU_OUT>
void launch_qe_gemm(Nvfp4Matrix w, uint4* q, float* sums, float* scales, B16* y, int M,
                    cudaStream_t stream, size_t capacity, unsigned* row_amax = nullptr) {
    int N = w.N;
    if (M <= 4) {
        if (M == 1) int4_qe_dp4a_gemv_kernel<1,GLU_OUT><<<(N+63)/64,128,0,stream>>>(w,q,sums,scales,y,M,row_amax);
        else int4_qe_dp4a_gemv_kernel<4,GLU_OUT><<<(N+63)/64,128,0,stream>>>(w,q,sums,scales,y,M,row_amax);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    auto& state = ensure_int4_device_init();
    unsigned* counters = state.control(q);
    auto* end = row_amax ? reinterpret_cast<uint8_t*>(row_amax + M)
                         : reinterpret_cast<uint8_t*>(scales + ((M + 7) & ~7));
    size_t offset = align_up(end - reinterpret_cast<uint8_t*>(q));
    auto mma = [&]<int Tile, int RW, int TW, int MR, int NT, int NS>() {
        constexpr int R = RW * MR * 16, T = TW * NT * 8;
        constexpr int bytes = sizeof(QeStorage<RW * MR, TW * NT, NS>);
        const int ctas_per_sm = std::max(1, state.occupancy[Tile][GLU_OUT]);
        int units = ((N + R - 1) / R) * ((M + T - 1) / T);
        int grid = state.sm_count * ctas_per_sm;
        int pieces = capacity > offset ? (capacity - offset) / (R * T * sizeof(float)) : 0;
        auto [full, k] = plan_ksplit(units, w.K / 256, grid, counters ? pieces : 0, N % (2 * R) ? 1 : 2);
        bool use_pers = counters && k > 1;
        auto* ws = use_pers ? reinterpret_cast<float4*>(reinterpret_cast<uint8_t*>(q) + offset) : nullptr;
        QeWork plan{use_pers ? counters : nullptr, use_pers ? counters + 1 : nullptr,
                    ws, full, k, full + (units - full) * k};
        int blocks = use_pers ? std::min(grid, plan.total) : units;
        int4_qe_mma_kernel<RW,TW,MR,NT,NS,GLU_OUT><<<blocks,RW*TW*32,bytes,stream>>>(
            w,q,sums,scales,y,M,row_amax,plan);
    };
    dispatch_qe_mma(N, M, mma);
    CUDA_CHECK(cudaGetLastError());
}

void launch_qe(Nvfp4Matrix w, const __nv_bfloat16* x, uint4* q, float* sums, float* scales,
               __nv_bfloat16* y, int M, cudaStream_t stream, size_t capacity) {
    int pad = (M + 7) & ~7;
    if (w.K <= 8192) quantize_bf16_to_int8_qe_kernel<true><<<pad,256,0,stream>>>(x,q,sums,scales,M,w.K);
    else quantize_bf16_to_int8_qe_kernel<false><<<pad,256,0,stream>>>(x,q,sums,scales,M,w.K);
    CUDA_CHECK(cudaGetLastError());
    launch_qe_gemm<false>(w,q,sums,scales,y,M,stream,capacity);
}

struct Int4ScratchLayout {
    size_t gsum_offset;
    size_t scale_offset;
    size_t bytes;
};

Int4ScratchLayout int4_scratch_layout(int rows, int K) {
    rows = (rows + 7) & ~7;
    const size_t xq = static_cast<size_t>(rows) * K;
    const size_t gsum_offset = align_up(xq);
    const size_t gsum = static_cast<size_t>(rows) * (K >> 8) * sizeof(float);
    const size_t scale_offset = align_up(gsum_offset + gsum);
    return {gsum_offset, scale_offset, scale_offset + static_cast<size_t>(rows) * sizeof(float)};
}

void launch_int4_fallback(const Nvfp4Matrix& w, const __nv_bfloat16* x, __nv_bfloat16* y,
                          int M, cudaStream_t stream) {
    int4_bf16_gemv_fallback_kernel<<<(w.N + 7) / 8, 256, 0, stream>>>(w, x, y, M);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void launch_int4_pack_qe(const uint8_t* raw_w, const __half* raw_s, const __half* raw_o,
                         uint8_t* dst_w, uint2* dst_so, int N, int K, cudaStream_t stream, bool glu_interleave) {
    if (N <= 0 || K <= 0 || N % 16 || K % 256) throw std::runtime_error("invalid QEngine matrix");
    ensure_int4_device_init();
    pack_qe_kernel<<<(N / 16) * (K / 256), 128, 0, stream>>>(
        raw_w, raw_s, raw_o, reinterpret_cast<uint4*>(dst_w), dst_so, K / 256, glu_interleave ? N / 2 : 0);
    CUDA_CHECK(cudaGetLastError());
}

void pack_int4_arena_matrix(Nvfp4Matrix& m, cudaStream_t stream, bool glu_interleave) {
    if (glu_interleave && (m.N % 16 || m.num_segments != 2 || m.seg_ends[0] * 2 != m.N))
        throw std::runtime_error("invalid paired gate/up matrix");
    if (m.N % 16 || m.int4_so) return;
    size_t bytes = size_t(m.N) * m.K / 2;
    size_t meta = size_t(m.N) * (m.K / 256) * 4;
    const uint8_t* off_bytes = reinterpret_cast<const uint8_t*>(m.offset);
    if (!m.scale || !m.offset || off_bytes < m.scale + meta / 2 ||
        size_t(off_bytes - m.scale) > align_up(meta / 2)) {
        throw std::runtime_error("pack_int4_arena_matrix: scale and offset must be adjacent arena allocations");
    }
    struct DevBuf {
        void* p = nullptr;
        explicit DevBuf(size_t n) { CUDA_CHECK(cudaMalloc(&p, n)); }
        ~DevBuf() { cudaFree(p); }
        DevBuf(const DevBuf&) = delete;
        DevBuf& operator=(const DevBuf&) = delete;
    };
    const int G = m.K / 256;
    if (glu_interleave) {
        // The paired layout writes each 16-row output tile over rows that later tiles still need to
        // read (gate row 8t sits inside output rows [16t, 16t+16)), so it cannot be chunked in place.
        // Bounded by one gate_up matrix (<= ~127 MiB at TP=1).
        DevBuf tmp(bytes + meta);
        auto* t = static_cast<uint8_t*>(tmp.p);
        launch_int4_pack_qe(m.weight, reinterpret_cast<__half*>(m.scale), m.offset, t,
                            reinterpret_cast<uint2*>(t + bytes), m.N, m.K, stream, true);
        CUDA_CHECK(cudaMemcpyAsync(m.weight, t, bytes, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(m.scale, t + bytes, meta, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    } else {
        // A 16-row output tile occupies exactly the bytes of its 16 raw input rows, so row chunks
        // never alias each other. Raw scale/offset stay untouched until every chunk is packed.
        const int chunk_rows = std::min(m.N, 4096);
        DevBuf tmp_meta(meta), tmp_w(size_t(chunk_rows) * m.K / 2);
        auto* tw = static_cast<uint8_t*>(tmp_w.p);
        auto* tm = static_cast<uint2*>(tmp_meta.p);
        const auto* raw_s = reinterpret_cast<const __half*>(m.scale);
        for (int row0 = 0; row0 < m.N; row0 += chunk_rows) {
            const int rows = std::min(chunk_rows, m.N - row0);
            launch_int4_pack_qe(m.weight + size_t(row0) * m.K / 2, raw_s + size_t(row0) * G,
                                m.offset + size_t(row0) * G, tw, tm + size_t(row0) * G / 2, rows, m.K,
                                stream, false);
            CUDA_CHECK(cudaMemcpyAsync(m.weight + size_t(row0) * m.K / 2, tw, size_t(rows) * m.K / 2,
                                       cudaMemcpyDeviceToDevice, stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(m.scale, tmp_meta.p, meta, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    m.int4_glu_packed = glu_interleave;
    m.int4_so = reinterpret_cast<uint2*>(m.scale);
    m.scale = nullptr;
    m.offset = nullptr;
}

namespace {
struct QeBuffers {
    uint4* q;
    float* sums;
    float* scales;
    QeBuffers(B16* scratch, int M, int K) {
        auto layout = int4_scratch_layout(M, K);
        auto* ptr = reinterpret_cast<uint8_t*>(scratch);
        q = reinterpret_cast<uint4*>(ptr);
        sums = reinterpret_cast<float*>(ptr + layout.gsum_offset);
        scales = reinterpret_cast<float*>(ptr + layout.scale_offset);
    }
};

bool can_fuse(const Nvfp4Matrix& w, int M, int K, size_t elems, bool glu,
              std::initializer_list<const void*> pointers, const B16* peer = nullptr) {
    if (uintptr_t(peer) & 15) return false;
    if (w.quant != WeightQuant::INT4_G256 || !w.int4_so || w.int4_glu_packed != glu ||
        M <= 0 || K != w.K || K <= 0 || K > 8192 || K % 256 ||
        int4_scratch_layout(M, K).bytes > elems * sizeof(B16)) return false;
    for (auto ptr : pointers) if (!ptr || (uintptr_t(ptr) & 15)) return false;
    return true;
}

void post_to_qe(B16* x, const B16* y, const B16* peer, const B16* post, const B16* pre,
                QeBuffers b, int M, int H, float ep, float en, cudaStream_t stream) {
    int pad = (M + 7) & ~7;
    if (peer)
        elementwise_to_int8_qe_kernel<false,true><<<pad,256,0,stream>>>(
            x,y,post,pre,0,b.q,b.sums,b.scales,M,H,ep,en,peer);
    else
        elementwise_to_int8_qe_kernel<false><<<pad,256,0,stream>>>(
            x,y,post,pre,0,b.q,b.sums,b.scales,M,H,ep,en);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace

void launch_post_norm_res_pre_norm_peer(
    B16* x, const B16* y, const B16* peer, const B16* post, const B16* pre, B16* out_h,
    int M, int H, float ep, float en, cudaStream_t stream) {
    if (M <= 0) return;
    if (H <= 0 || H > 8192 || H % 8 || !x || !y || !peer || !post || (out_h && !pre) ||
        ((uintptr_t(x)|uintptr_t(y)|uintptr_t(peer)|uintptr_t(post)|uintptr_t(pre)|uintptr_t(out_h)) & 15))
        throw std::runtime_error("invalid peer normalization shape or alignment");
    elementwise_to_int8_qe_kernel<false,true,false><<<M,256,0,stream>>>(
        x,y,post,pre,0,nullptr,nullptr,nullptr,M,H,ep,en,peer,out_h);
    CUDA_CHECK(cudaGetLastError());
}

void launch_post_norm_res_peer(B16* x, const B16* y, const B16* peer, const B16* post,
                               int M, int H, float ep, cudaStream_t stream) {
    launch_post_norm_res_pre_norm_peer(x,y,peer,post,nullptr,nullptr,M,H,ep,0,stream);
}

bool launch_post_norm_res_pre_norm_int4_linear(
    const Nvfp4Matrix& w, B16* x, const B16* y, const B16* post, const B16* pre, B16* out,
    int M, int H, float ep, float en, B16* scratch, size_t elems, cudaStream_t stream, const B16* peer) {
    if (!can_fuse(w,M,H,elems,false,{x,y,post,pre,out,scratch},peer)) return false;
    QeBuffers b(scratch,M,H);
    post_to_qe(x,y,peer,post,pre,b,M,H,ep,en,stream);
    launch_qe_gemm<false>(w,b.q,b.sums,b.scales,out,M,stream,elems*sizeof(B16));
    return true;
}

bool launch_attention_gate_int4_linear(
    const Nvfp4Matrix& w, const B16* qkvg, const B16* attn, B16* out, int M, int qd, int kd,
    B16* scratch, size_t elems, cudaStream_t stream) {
    if (kd < 0 || kd % 4 || !can_fuse(w,M,qd,elems,false,{qkvg,attn,out,scratch})) return false;
    QeBuffers b(scratch,M,qd);
    elementwise_to_int8_qe_kernel<true><<<(M+7)&~7,256,0,stream>>>(
        nullptr,attn,nullptr,qkvg,kd,b.q,b.sums,b.scales,M,qd,0,0);
    CUDA_CHECK(cudaGetLastError());
    launch_qe_gemm<false>(w,b.q,b.sums,b.scales,out,M,stream,elems*sizeof(B16));
    return true;
}

bool launch_fused_mlp_int4(
    const Nvfp4Matrix& gu, const Nvfp4Matrix& down, B16* x, const B16* y,
    const B16* post, const B16* pre, B16* mid, B16* out, int M, int H, int I, float ep, float en,
    B16* scratch, size_t elems, cudaStream_t stream, cudaEvent_t gate_done, const B16* peer) {
    if (!can_fuse(gu,M,H,elems,true,{x,y,post,pre,mid,out,scratch},peer) || gu.N != 2 * I ||
        I <= 0 || I % 256 || down.K != I || down.N != H || down.quant != WeightQuant::INT4_G256 ||
        !down.int4_so || down.int4_glu_packed) return false;
    // The down quantizer still reads maxima while overwriting the gate's entire input layout.
    size_t offset = align_up(std::max(int4_scratch_layout(M,H).bytes, int4_scratch_layout(M,I).bytes));
    if (offset + align_up(size_t(M) * sizeof(unsigned)) > elems * sizeof(B16)) return false;
    auto* row_amax = reinterpret_cast<unsigned*>(reinterpret_cast<uint8_t*>(scratch) + offset);
    QeBuffers a(scratch,M,H), b(scratch,M,I);
    int pad = (M+7)&~7;
    post_to_qe(x,y,peer,post,pre,a,M,H,ep,en,stream);
    CUDA_CHECK(cudaMemsetAsync(row_amax,0,M*sizeof(unsigned),stream));
    launch_qe_gemm<true>(gu,a.q,a.sums,a.scales,mid,M,stream,elems*sizeof(B16),row_amax);
    if (gate_done) CUDA_CHECK(cudaEventRecord(gate_done,stream));
    quantize_bf16_to_int8_qe_kernel<false,true><<<pad,256,0,stream>>>(
        mid,b.q,b.sums,b.scales,M,I,row_amax);
    CUDA_CHECK(cudaGetLastError());
    launch_qe_gemm<false>(down,b.q,b.sums,b.scales,out,M,stream,elems*sizeof(B16));
    return true;
}

void launch_int4_embed(const Nvfp4Matrix& embed, const int32_t* token_ids, __nv_bfloat16* out, int T,
                       bool apply_rms_norm, float rms_eps, cudaStream_t stream) {
    if (T <= 0) return;
    if (embed.quant != WeightQuant::INT4_G256 || embed.K % 256 != 0) {
        throw std::runtime_error("int4 embed: expected INT4-g256 with K a multiple of 256");
    }
    if (embed.host_resident) {
        if (!int4_host_embed_supported(embed.K)) throw std::runtime_error("int4 host embed: unsupported K");
        int4_embed_host_kernel<<<T, kInt4HostEmbedMaxVec, 0, stream>>>(embed, token_ids, out, apply_rms_norm, rms_eps);
    } else {
        int4_embed_kernel<<<T, 256, 0, stream>>>(embed, token_ids, out, apply_rms_norm, rms_eps);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_int4_dequant_rows_bf16(const Nvfp4Matrix& w, int row_start, int row_count,
                                   __nv_bfloat16* out_bf16, cudaStream_t stream) {
    if (row_count <= 0) return;
    if (w.quant != WeightQuant::INT4_G256 || w.K % 256 != 0 || row_start < 0 || row_start + row_count > w.N) {
        throw std::runtime_error("int4 dequant: invalid matrix or row range");
    }
    const size_t total = static_cast<size_t>(row_count) * (w.K >> 3);
    int4_dequant_rows_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(w, row_start, row_count, out_bf16);
    CUDA_CHECK(cudaGetLastError());
}

void launch_int4_linear(const Nvfp4Matrix& w, const __nv_bfloat16* x, __nv_bfloat16* y, int M,
                        __nv_bfloat16* dequant_scratch, size_t scratch_elems, CublasLtRunner& cublas,
                        cudaStream_t stream) {
    (void)cublas;
    if (M <= 0) return;
    if (w.quant != WeightQuant::INT4_G256 || w.K <= 0 || w.K % 256 != 0) {
        throw std::runtime_error("int4 linear: K must be a multiple of 256");
    }
    const size_t capacity = dequant_scratch ? scratch_elems * sizeof(__nv_bfloat16) : 0;
    int chunk_rows = M;
    if (M > 16 && int4_scratch_layout(M, w.K).bytes > capacity) {
        const size_t per_row = static_cast<size_t>(w.K) + (w.K >> 8) * sizeof(float) + sizeof(float);
        chunk_rows = capacity > 2048 ? static_cast<int>(std::min<size_t>(M, (capacity - 2048) / per_row)) : 0;
        while (chunk_rows > 0 && int4_scratch_layout(chunk_rows, w.K).bytes > capacity) --chunk_rows;
        if (chunk_rows < M) chunk_rows &= ~63;
    }
    if (chunk_rows <= 0 || int4_scratch_layout(std::min(M, chunk_rows), w.K).bytes > capacity) {
        launch_int4_fallback(w, x, y, M, stream);
        return;
    }
    uint8_t* scratch = reinterpret_cast<uint8_t*>(dequant_scratch);
    for (int m0 = 0; m0 < M; m0 += chunk_rows) {
        const int rows = std::min(chunk_rows, M - m0);
        const Int4ScratchLayout layout = int4_scratch_layout(rows, w.K);
        int8_t* x_q = reinterpret_cast<int8_t*>(scratch);
        float* x_gsum = reinterpret_cast<float*>(scratch + layout.gsum_offset);
        float* x_scale = reinterpret_cast<float*>(scratch + layout.scale_offset);
        if (w.int4_so) {
            launch_qe(w, x + size_t(m0) * w.K, reinterpret_cast<uint4*>(x_q), x_gsum, x_scale,
                      y + size_t(m0) * w.N, rows, stream, capacity);
            continue;
        }
        quantize_bf16_to_int8_eo32_kernel<<<rows, 256, 0, stream>>>(x + static_cast<size_t>(m0) * w.K, x_q, x_gsum, x_scale, rows, w.K);
        CUDA_CHECK(cudaGetLastError());
        __nv_bfloat16* out = y + static_cast<size_t>(m0) * w.N;
        if (rows <= 4) {
            if (rows == 1) int4_w4a8_dp4a_gemv_kernel<1><<<(w.N + 7) / 8, 256, 0, stream>>>(w, x_q, x_gsum, x_scale, out, rows);
            else int4_w4a8_dp4a_gemv_kernel<4><<<(w.N + 7) / 8, 256, 0, stream>>>(w, x_q, x_gsum, x_scale, out, rows);
        } else if (rows <= 64) {
            if (rows <= 16) int4_w4a8_gemv_mma_kernel<16><<<(w.N + 31) / 32, 128, 0, stream>>>(w, x_q, x_gsum, x_scale, out, rows);
            else if (rows <= 32) int4_w4a8_gemv_mma_kernel<32><<<(w.N + 31) / 32, 128, 0, stream>>>(w, x_q, x_gsum, x_scale, out, rows);
            else int4_w4a8_gemv_mma_kernel<64><<<(w.N + 31) / 32, 128, 0, stream>>>(w, x_q, x_gsum, x_scale, out, rows);
        } else {
            const int tiles_m64 = (rows + 63) / 64;
            const int tiles_n128 = (w.N + 127) / 128;
            if (tiles_m64 * tiles_n128 < 96) {
                const int grid = ((rows + 31) / 32) * ((w.N + 63) / 64);
                int4_w4a8_mma_gemm_kernel<32, 64><<<grid, 128, 0, stream>>>(x_q, x_gsum, x_scale, w, out, rows);
            } else {
                const int grid = tiles_m64 * tiles_n128;
                int4_w4a8_mma_gemm_kernel<64, 128><<<grid, 256, 0, stream>>>(x_q, x_gsum, x_scale, w, out, rows);
            }
        }
        CUDA_CHECK(cudaGetLastError());
    }
}

// =====================================================================================================
// Tier 2B (INT4-g256 replicas only): INT4 drafter conv_proj quantiser and the screened draft head.
//
// The screen / pick / exact structure below is derived from QEngine v2.7.3 (f5d940a):
//   src/models/glimmer/kernels/drafter_head.cuh  (k_pick, k_exact),
//   src/models/glimmer/kernels/drafter_pick.cuh  (k_pick_max, k_pick_list, reach_all),
//   src/models/glimmer/format.h                  (Int4Rows::put quantiser).
// Copyright (c) 2026 Krzysztof Jagus, MIT License (see engine/src/third_party/QENGINE_LICENSE).
// Adapted here to nvblink's BF16 score rows, 64-wide top-16 exchange layout and QE weight layout.
// =====================================================================================================
namespace {

// ---- RTN INT4-g256 quantiser (QEngine Int4Rows::put): one warp per (row, 256-column group) ----
__global__ void __launch_bounds__(256)
int4_quantize_rows_bf16_kernel(const __nv_bfloat16* __restrict__ src, int K, int total_groups,
                               uint8_t* __restrict__ w, __half* __restrict__ s, __half* __restrict__ o) {
    const int gid = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (gid >= total_groups) return;
    const int G = K >> 8, row = gid / G, g = gid - row * G;
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(src + static_cast<size_t>(row) * K + g * 256) + lane);
    float x[8];
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        x[j * 2] = __uint_as_float(words[j] << 16);
        x[j * 2 + 1] = __uint_as_float(words[j] & 0xffff0000u);
    }
    float lo = x[0], hi = x[0];
#pragma unroll
    for (int j = 1; j < 8; ++j) { lo = fminf(lo, x[j]); hi = fmaxf(hi, x[j]); }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        lo = fminf(lo, __shfl_xor_sync(0xffffffffu, lo, d));
        hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, d));
    }
    const __half scale_h = __float2half_rn(fmaxf(__fdiv_rn(hi - lo, 15.f), 0x1p-14f));
    const float sf = __half2float(scale_h);
    const __half off_h = __float2half_rn(__fdiv_rn(lo, sf));
    const float of = __half2float(off_h), inv = __frcp_rn(sf);
    auto code = [&](float v) { return min(15, max(0, static_cast<int>(rintf(fmaf(v, inv, -of))))); };
    uint32_t packed = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) packed |= static_cast<uint32_t>(code(x[j * 2]) | (code(x[j * 2 + 1]) << 4)) << (j * 8);
    reinterpret_cast<uint32_t*>(w + (static_cast<size_t>(row) * K + g * 256) / 2)[lane] = packed;
    if (lane == 0) { s[gid] = scale_h; o[gid] = off_h; }
}

// dst[c][dst_col0 + r] = src[r][c] for a [rows, cols] BF16 slab (dst row stride dst_ld)
__global__ void transpose_slab_bf16_kernel(const __nv_bfloat16* __restrict__ src, int rows, int cols,
                                           __nv_bfloat16* __restrict__ dst, int dst_ld, int dst_col0) {
    __shared__ __nv_bfloat16 tile[32][33];
    const int c0 = blockIdx.x * 32, r0 = blockIdx.y * 32;
    for (int i = threadIdx.y; i < 32; i += 8) {
        const int r = r0 + i, c = c0 + threadIdx.x;
        if (r < rows && c < cols) tile[i][threadIdx.x] = src[static_cast<size_t>(r) * cols + c];
    }
    __syncthreads();
    for (int i = threadIdx.y; i < 32; i += 8) {
        const int c = c0 + i, r = r0 + threadIdx.x;
        if (r < rows && c < cols) dst[static_cast<size_t>(c) * dst_ld + dst_col0 + r] = tile[threadIdx.x][i];
    }
}

// ---- Screened draft head ----
constexpr int kScrGrp = 64;                       // tokens per maximum
constexpr int kScrTh = 512;                       // threads of the pick-list block
constexpr int kScrBins = 256;
constexpr int kScrCands = 16;
constexpr int kScrExactWarps = 8;

__device__ __forceinline__ float bf16lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf16hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }

// Largest score of every 64 tokens of a row; `parts` blocks per row so that every SM reads.
__global__ void __launch_bounds__(256)
screen_pick_max_kernel(const __nv_bfloat16* __restrict__ z, int lv, int parts, float* __restrict__ gmx) {
    const int q = blockIdx.x / parts, part = blockIdx.x - q * parts, ng = lv / kScrGrp;
    const int g0 = static_cast<int>(static_cast<long long>(ng) * part / parts);
    const int g1 = static_cast<int>(static_cast<long long>(ng) * (part + 1) / parts);
    const uint4* r = reinterpret_cast<const uint4*>(z + static_cast<size_t>(q) * lv);
    float* o = gmx + static_cast<size_t>(q) * kInt4ScreenMaxGroups;
    for (int g = g0 + threadIdx.x; g < g1; g += 256) {
        uint4 v[kScrGrp / 8];
#pragma unroll
        for (int i = 0; i < kScrGrp / 8; ++i) v[i] = __ldg(r + static_cast<size_t>(g) * (kScrGrp / 8) + i);
        float x = -1e38f;
#pragma unroll
        for (int i = 0; i < kScrGrp / 8; ++i) {
            const uint32_t w[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
#pragma unroll
            for (int j = 0; j < 4; ++j) x = fmaxf(x, fmaxf(bf16lo(w[j]), bf16hi(w[j])));
        }
        o[g] = x;
    }
}

__device__ __forceinline__ float block_max_512(float v, float* sv) {
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if ((threadIdx.x & 31) == 0) sv[threadIdx.x >> 5] = v;
    __syncthreads();
    v = -1e38f;
    for (int k = 0; k < kScrTh / 32; ++k) v = fmaxf(v, sv[k]);
    __syncthreads();
    return v;
}

// The first bin at which `want` entries are counted (or one more bin would exceed `most`), for all bins
// at once: every thread owns a bin; a block prefix sum gives the counts up to it (QEngine reach_all).
__device__ __forceinline__ int screen_reach_all(const int* bins, int want, int most, int* wsum, int* wmin,
                                                int* before_out = nullptr) {
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int own = tid < kScrBins ? bins[tid] : 0;
    int c = own;
    const int nx = tid + 1 < kScrBins ? bins[tid + 1] : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, c, o); if (lane >= o) c += v; }
    if (lane == 31) wsum[w] = c;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < kScrTh / 32; ++i) if (i < w) c += wsum[i];
    const int excl = c - own;
    int b = tid < kScrBins - 1 && c < want && (c < kScrCands || c + nx <= most) ? 1 << 30 : tid;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) b = min(b, __shfl_xor_sync(0xffffffffu, b, o));
    if (lane == 0) wmin[w] = b;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < kScrTh / 32; ++i) b = min(b, wmin[i]);
    if (before_out && tid == b) *before_out = excl;
    __syncthreads();
    return b;
}

// Candidate list of a place from the group maxima: at least `want` tokens whose score is within a distance
// of the best one (fewer, but 16 at least, when the next bin would overflow the list).
__global__ void __launch_bounds__(kScrTh)
screen_pick_list_kernel(const __nv_bfloat16* __restrict__ z, const float* __restrict__ gmx, int lv, int want,
                        int* __restrict__ list, int* __restrict__ count) {
    __shared__ float gm[kInt4ScreenMaxGroups], sv[kScrTh / 32];
    __shared__ int bins[kScrBins], si[kScrTh / 32], sj[kScrTh / 32], near[kInt4ScreenMaxGroups], ci[kInt4ScreenMaxGroups], ln, n_hi, n_eq, kept;
    const int tid = threadIdx.x, q = blockIdx.x, ng = lv / kScrGrp;
    const __nv_bfloat16* r = z + static_cast<size_t>(q) * lv;
    list += static_cast<size_t>(q) * kInt4ScreenList;
    float top = -1e38f, low = 1e38f;
    for (int g = tid; g < ng; g += kScrTh) {
        const float x = gmx[static_cast<size_t>(q) * kInt4ScreenMaxGroups + g];
        gm[g] = x, top = fmaxf(top, x), low = fminf(low, x);
    }
    if (tid < kScrBins) bins[tid] = 0;
    if (tid == 0) ln = n_hi = n_eq = kept = 0;
    top = block_max_512(top, sv);
    low = -block_max_512(-low, sv);
    if (!(top - low < 1e30f)) { if (tid == 0) count[q] = 0; return; }   // not finite: the exact stage scores tokens 0..15
    const float s1 = fmaxf((top - low) * (1.f / kScrBins), 1e-6f);
    for (int g = tid; g < ng; g += kScrTh) atomicAdd(bins + min(kScrBins - 1, static_cast<int>((top - gm[g]) / s1)), 1);
    __syncthreads();
    const float D = (screen_reach_all(bins, want, ng, si, sj) + 1.01f) * s1, s2 = D * (1.f / kScrBins);
    __syncthreads();
    if (tid < kScrBins) bins[tid] = 0;
    for (int g = tid; g < ng; g += kScrTh) if (top - gm[g] < D) near[atomicAdd(&ln, 1)] = g;
    __syncthreads();
    // The near groups in pieces of 8 tokens, two 16-byte loads in flight a thread.
    auto each = [&](const auto& f) {
        const int n8 = ln * (kScrGrp / 8);
        for (int e = tid; e < n8; e += kScrTh * 2) {
            uint4 v[2];
            int at[2];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int k = e + u * kScrTh;
                at[u] = k < n8 ? near[k / (kScrGrp / 8)] * kScrGrp + (k % (kScrGrp / 8)) * 8 : -1;
                if (at[u] >= 0) v[u] = *reinterpret_cast<const uint4*>(r + at[u]);
            }
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                if (at[u] < 0) continue;
                const uint32_t w[4] = {v[u].x, v[u].y, v[u].z, v[u].w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float x0 = bf16lo(w[j]), x1 = bf16hi(w[j]);
                    float d = top - x0;
                    if (d < D) f(min(kScrBins - 1, static_cast<int>(d / s2)), at[u] + j * 2, d);
                    d = top - x1;
                    if (d < D) f(min(kScrBins - 1, static_cast<int>(d / s2)), at[u] + j * 2 + 1, d);
                }
            }
        }
    };
    each([&](int b, int i, float d) {                        // (gm is free: the near groups are known)
        atomicAdd(bins + b, 1);
        const int k = atomicAdd(&kept, 1);
        if (k < kInt4ScreenMaxGroups) gm[k] = d, ci[k] = i;
    });
    __syncthreads();
    const int last = screen_reach_all(bins, want, kInt4ScreenList, si, sj, &n_eq);
    // Reserve [0, before) for bins strictly above `last` so an overflowing cutoff bin can only fill
    // the remaining [before, kInt4ScreenList) slots without displacing higher-scoring candidates.
    const int before = n_eq;
    __syncthreads();
    auto take = [&](int b, int i) {
        if (b < last) {
            const int k = atomicAdd(&n_hi, 1);
            if (k < before) list[k] = i;
        } else if (b == last) {
            const int k = atomicAdd(&n_eq, 1);
            if (k < kInt4ScreenList) list[k] = i;
        }
    };
    if (kept <= kInt4ScreenMaxGroups) { for (int e = tid; e < kept; e += kScrTh) take(min(kScrBins - 1, static_cast<int>(gm[e] / s2)), ci[e]); }
    else each([&](int b, int i, float) { take(b, i); });
    __syncthreads();
    if (tid == 0) count[q] = min(n_eq, kInt4ScreenList);
}

__device__ __forceinline__ int screen_dp4a(uint32_t a, uint32_t b, int c) {
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

// Exact logits of a place's candidates from the target's QE-layout INT4 lm_head slice, bit-for-bit the
// arithmetic of int4_qe_dp4a_gemv_kernel (integer group dots; fp32 terms summed in group order; BF16 round),
// then the best 16 by (value desc, id asc) into the [S, 64] local top-16 layout with -inf/-1 padding.
// A block = a place; a warp = a candidate: lane = 8 groups x 4 columns-of-16-bytes.
__global__ void __launch_bounds__(kScrExactWarps * 32)
screen_exact_kernel(const Nvfp4Matrix lm, const uint4* __restrict__ q, const float* __restrict__ sums,
                    const float* __restrict__ scales, int pad, const int* __restrict__ list,
                    const int* __restrict__ count, int vstart, float* __restrict__ vals, int32_t* __restrict__ ids) {
    __shared__ float zs[kInt4ScreenList], term[kScrExactWarps][32];
    __shared__ int zi[kInt4ScreenList];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, c = lane & 3, gg = lane >> 2;
    const int s = blockIdx.x, G = lm.K >> 8;                  // G <= 32
    const int cnt = count[s];
    const bool listed = cnt > 0;
    const int n = listed ? min(cnt, kInt4ScreenList) : kScrCands;
    const int* cand = list + static_cast<size_t>(s) * kInt4ScreenList;
    const float scale_m = scales[s];
    constexpr int U = 4;                                      // groups per lane: g = gg + 8 * i
    uint4 xr[U][4];
    float xs[U];
#pragma unroll
    for (int i = 0; i < U; ++i) {
        const int g = gg + 8 * i;
        xs[i] = 0.f;
        if (g < G) {
#pragma unroll
            for (int k = 0; k < 4; ++k) xr[i][k] = q[((static_cast<size_t>(g) * (pad / 8) + (s >> 3)) * 4 + k) * 32 + (s & 7) * 4 + c];
            xs[i] = sums[static_cast<size_t>(g) * pad + s];
        }
    }
    for (int e = warp; e < n; e += kScrExactWarps) {
        const int t = listed ? cand[e] : e;
        const size_t tile = static_cast<size_t>(t >> 4);
        const int r = t & 7, h = (t >> 3) & 1;
        const uint32_t mask = h ? 0xf0f0f0f0u : 0x0f0f0f0fu;
        uint4 wv[U][4];
        uint2 so[U];
#pragma unroll
        for (int i = 0; i < U; ++i) {
            const int g = gg + 8 * i;
            if (g < G) {
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    wv[i][k] = __ldcs(reinterpret_cast<const uint4*>(lm.weight) + ((tile * G + g) * 4 + k) * 32 + r * 4 + c);
                so[i] = lm.int4_so[(tile * G + g) * 8 + r];
            }
        }
#pragma unroll
        for (int i = 0; i < U; ++i) {
            const int g = gg + 8 * i;
            int d = 0;
            if (g < G) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    d = screen_dp4a(wv[i][k].x & mask, xr[i][k].x, d);
                    d = screen_dp4a(wv[i][k].y & mask, xr[i][k].y, d);
                    d = screen_dp4a(wv[i][k].z & mask, xr[i][k].z, d);
                    d = screen_dp4a(wv[i][k].w & mask, xr[i][k].w, d);
                }
            }
            d += __shfl_xor_sync(0xffffffffu, d, 1);
            d += __shfl_xor_sync(0xffffffffu, d, 2);
            if (g < G && c == 0) {
                float2 f = qe_pair(h ? so[i].y : so[i].x);
                if (h) f = make_float2(f.x / 16, f.y * 16 + 128);
                term[warp][g] = (qe_dot(d) + f.y * xs[i]) * f.x;
            }
        }
        __syncwarp();
        if (lane == 0) {
            float acc = 0.f;
            for (int g = 0; g < G; ++g) acc += term[warp][g];
            zs[e] = __bfloat162float(__float2bfloat16_rn(acc * scale_m));
            zi[e] = vstart + t;
        }
        __syncwarp();
    }
    __syncthreads();
    float* ov = vals + static_cast<size_t>(s) * 64;
    int32_t* oi = ids + static_cast<size_t>(s) * 64;
    for (int e = tid; e < n; e += kScrExactWarps * 32) {
        int rank = 0;
        const float ze = zs[e];
        const int ie = zi[e];
        for (int j = 0; j < n; ++j) rank += zs[j] > ze || (zs[j] == ze && zi[j] < ie);
        if (rank < kScrCands) { ov[rank] = ze; oi[rank] = ie; }
    }
    for (int k = min(n, kScrCands) + tid; k < 64; k += kScrExactWarps * 32) { ov[k] = -CUDART_INF_F; oi[k] = -1; }
}

} // namespace

void launch_int4_quantize_bf16_rows(const __nv_bfloat16* src, int N, int K, uint8_t* weight, __half* scale,
                                    __half* offset, cudaStream_t stream) {
    if (N <= 0) return;
    if (K <= 0 || K % 256) throw std::runtime_error("int4 quantize: K must be a multiple of 256");
    const int groups = N * (K / 256);
    int4_quantize_rows_bf16_kernel<<<(groups + 7) / 8, 256, 0, stream>>>(src, K, groups, weight, scale, offset);
    CUDA_CHECK(cudaGetLastError());
}

void launch_transpose_slab_bf16(const __nv_bfloat16* src, int rows, int cols, __nv_bfloat16* dst, int dst_ld,
                                int dst_col0, cudaStream_t stream) {
    transpose_slab_bf16_kernel<<<dim3((cols + 31) / 32, (rows + 31) / 32), dim3(32, 8), 0, stream>>>(
        src, rows, cols, dst, dst_ld, dst_col0);
    CUDA_CHECK(cudaGetLastError());
}

bool int4_screen_supported(const Nvfp4Matrix& lm) {
    return lm.quant == WeightQuant::INT4_G256 && lm.weight && lm.int4_so && !lm.int4_glu_packed && lm.K > 0 &&
           lm.K % 256 == 0 && lm.K <= 8192 && lm.N % 64 == 0 && lm.N / 64 <= kInt4ScreenMaxGroups &&
           lm.N >= 64 * 16;
}

void launch_int4_screen_head(const Nvfp4Matrix& lm, const __nv_bfloat16* slots, const __nv_bfloat16* scores,
                             int S, int vstart, int want, const Int4ScreenBuffers& b, float* vals, int32_t* ids,
                             cudaStream_t stream) {
    if (S <= 0) return;
    if (!int4_screen_supported(lm) || want < kScrCands || want > kInt4ScreenList)
        throw std::runtime_error("screened head: unsupported lm_head slice or candidate count");
    const int pad = (S + 7) & ~7, lv = lm.N;
    quantize_bf16_to_int8_qe_kernel<true><<<pad, 256, 0, stream>>>(slots, b.q, b.sums, b.scales, S, lm.K);
    CUDA_CHECK(cudaGetLastError());
    const int parts = 8;
    screen_pick_max_kernel<<<S * parts, 256, 0, stream>>>(scores, lv, parts, b.gmx);
    CUDA_CHECK(cudaGetLastError());
    screen_pick_list_kernel<<<S, kScrTh, 0, stream>>>(scores, b.gmx, lv, want, b.list, b.count);
    CUDA_CHECK(cudaGetLastError());
    screen_exact_kernel<<<S, kScrExactWarps * 32, 0, stream>>>(lm, b.q, b.sums, b.scales, pad, b.list, b.count,
                                                              vstart, vals, ids);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace nvb
