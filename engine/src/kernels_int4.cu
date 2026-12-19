#include "kernels_int4.cuh"

#include "fp4_fp8_ptx.cuh"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace nvb {
namespace {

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

__global__ void __launch_bounds__(256)
int4_dequant_rows_kernel(const Nvfp4Matrix w, int row_start, int row_count,
                         __nv_bfloat16* __restrict__ out) {
    const int chunks = w.K >> 3;
    const size_t index = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (index >= static_cast<size_t>(row_count) * chunks) return;
    const int r = static_cast<int>(index / chunks);
    const int c = static_cast<int>(index % chunks);
    const int row = row_start + r;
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
    const uint8_t* wrow = w.weight + static_cast<size_t>(n) * (w.K >> 1);
    const __half* srow = reinterpret_cast<const __half*>(w.scale) + static_cast<size_t>(n) * (w.K >> 8);
    const __half* orow = w.offset + static_cast<size_t>(n) * (w.K >> 8);
    for (int m = 0; m < M; ++m) {
        float acc = 0.0f;
        for (int k = lane; k < w.K; k += 32) {
            const uint8_t byte = __ldg(wrow + (k >> 1));
            const int q = (k & 1) ? (byte >> 4) : (byte & 15);
            const int group = k >> 8;
            const float weight = (float(q) + __half2float(__ldg(orow + group))) * __half2float(__ldg(srow + group));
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

struct Int4ScratchLayout {
    size_t gsum_offset;
    size_t scale_offset;
    size_t bytes;
};

Int4ScratchLayout int4_scratch_layout(int rows, int K) {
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

void launch_int4_embed(const Nvfp4Matrix& embed, const int32_t* token_ids, __nv_bfloat16* out, int T,
                       bool apply_rms_norm, float rms_eps, cudaStream_t stream) {
    if (T <= 0) return;
    if (embed.quant != WeightQuant::INT4_G256 || embed.K % 256 != 0) {
        throw std::runtime_error("int4 embed: expected INT4-g256 with K a multiple of 256");
    }
    int4_embed_kernel<<<T, 256, 0, stream>>>(embed, token_ids, out, apply_rms_norm, rms_eps);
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

} // namespace nvb
