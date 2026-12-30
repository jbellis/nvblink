#include "kernels_nvfp4.cuh"

#include "fp4_fp8_ptx.cuh"
#include "kernels_int4.cuh"

#include <algorithm>
#include <cstdlib>
#include <cuda/atomic>
#include <stdexcept>
#include <string>

namespace nvb {

namespace {

__device__ __forceinline__ uint32_t h2_bits(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ __half2 bits_h2(uint32_t u) { return *reinterpret_cast<__half2*>(&u); }

// weight_scale_2 of the segment containing `row` (segments are cumulative row ranges).
__device__ __forceinline__ float seg_scale2_of_row(const Nvfp4Matrix& w, int row) {
    float s = w.seg_scale2[0];
#pragma unroll
    for (int j = 1; j < 4; ++j) {
        if (j < w.num_segments && row >= w.seg_ends[j - 1]) s = w.seg_scale2[j];
    }
    return s;
}

// Packs two BF16 values (one 32-bit word) into half2, saturating to the finite FP16 range.
__device__ __forceinline__ uint32_t bf16x2_to_half2_sat(uint32_t w) {
    const float lo = __uint_as_float(w << 16);
    const float hi = __uint_as_float(w & 0xffff0000u);
    uint32_t r;
    asm("cvt.rn.satfinite.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

// Decodes 8 packed E2M1 values (one 32-bit word, `sc` = FP16 block scale broadcast) to 4 scaled half2.
// E2M1 * E4M3 products are exact in FP16.
__device__ __forceinline__ void decode_word_scaled(uint32_t word, __half2 sc, uint32_t out[4]) {
    __half2 h0, h1, h2, h3;
    fp4x8_to_half2x4(word, h0, h1, h2, h3);
    out[0] = h2_bits(__hmul2(h0, sc));
    out[1] = h2_bits(__hmul2(h1, sc));
    out[2] = h2_bits(__hmul2(h2, sc));
    out[3] = h2_bits(__hmul2(h3, sc));
}

// ---------------------------------------------------------------------------------------------
// Tensor-core NVFP4 GEMV / skinny GEMM (M <= 16).
//
// Swap-AB formulation of mma.m16n8k16 (f16 inputs, f32 accumulate): A = 16 weight rows (decoded and
// scaled to FP16, exact), B = x^T (up to 8 tokens per MMA, NB MMA column blocks), so one weight read
// is reused for all tokens.  A warp covers R tiles of 16 rows; lane (g = lane/4, t = lane%4) reads one
// 16-byte vector (32 FP4 values = two scale groups) from rows g and g+8 of every tile per 128-wide K
// "superstep", i.e. 4 lanes read 64 contiguous bytes per row.  The MMA k-slots are permuted so each
// lane's 32 values (bytes 0..15 of its vector) map to the same x[32 t .. 32 t + 31] it loads itself;
// the permutation is shared by A and B so the dot product is unchanged.  Warps split K (UB supersteps
// per batch, round-robin) and are reduced through shared memory once at the end.
// ---------------------------------------------------------------------------------------------
template <int NB, int R, int UB, int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
nvfp4_gemv_mma_kernel(const Nvfp4Matrix w, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ y, int M) {
    constexpr int kTileRows = 16 * R;
    constexpr int kRedStride = NB * 8 + 1;
    __shared__ float red[WARPS][kTileRows][kRedStride];

    const int N = w.N;
    const int K = w.K;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int S = K >> 7; // 128-wide supersteps (K % 128 == 0, checked on the host)
    const size_t w_row_bytes = static_cast<size_t>(K) >> 1;
    const size_t s_row_bytes = static_cast<size_t>(K) >> 4;

    const int row_base = blockIdx.x * kTileRows;
    const uint8_t* wp[R][2];
    const uint8_t* sp[R][2];
    bool rv[R][2];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = row_base + r * 16 + g + h * 8;
            rv[r][h] = row < N;
            const size_t rr = rv[r][h] ? static_cast<size_t>(row) : 0;
            wp[r][h] = w.weight + rr * w_row_bytes + t * 16;
            sp[r][h] = w.scale + rr * s_row_bytes + t * 2;
        }
    }
    const __nv_bfloat16* xp[NB];
    bool xv[NB];
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
        const int tok = nb * 8 + g;
        xv[nb] = tok < M;
        xp[nb] = x + static_cast<size_t>(xv[nb] ? tok : 0) * K + t * 32;
    }

    float acc[R][NB][4];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int nb = 0; nb < NB; ++nb)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[r][nb][i] = 0.0f;

    for (int b0 = warp * UB; b0 < S; b0 += WARPS * UB) {
        uint4 wv[R][2][UB];
        uint32_t sv[R][2][UB];
#pragma unroll
        for (int u = 0; u < UB; ++u) {
            const int sb = b0 + u;
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    if (sb < S && rv[r][h]) {
                        wv[r][h][u] = __ldcs(reinterpret_cast<const uint4*>(wp[r][h] + static_cast<size_t>(sb) * 64));
                        sv[r][h][u] = __ldg(reinterpret_cast<const unsigned short*>(sp[r][h] + static_cast<size_t>(sb) * 8));
                    } else {
                        wv[r][h][u] = make_uint4(0u, 0u, 0u, 0u);
                        sv[r][h][u] = 0u;
                    }
                }
            }
        }

#pragma unroll
        for (int u = 0; u < UB; ++u) {
            const int sb = b0 + u;
            if (sb >= S) break;

            // B fragments: x[tok][128*sb + 32*t + 0..31] as 16 half2 per token block.
            uint32_t xh[NB][16];
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                if (xv[nb]) {
                    const uint4* src = reinterpret_cast<const uint4*>(xp[nb] + static_cast<size_t>(sb) * 128);
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint4 v = __ldg(src + q);
                        xh[nb][4 * q + 0] = bf16x2_to_half2_sat(v.x);
                        xh[nb][4 * q + 1] = bf16x2_to_half2_sat(v.y);
                        xh[nb][4 * q + 2] = bf16x2_to_half2_sat(v.z);
                        xh[nb][4 * q + 3] = bf16x2_to_half2_sat(v.w);
                    }
                } else {
#pragma unroll
                    for (int q = 0; q < 16; ++q) xh[nb][q] = 0u;
                }
            }

#pragma unroll
            for (int r = 0; r < R; ++r) {
                // Scale groups: elements 0..15 of this lane's vector use the low scale byte, 16..31 the high one.
                const __half2 s0 = fp8x2_e4m3_to_half2(static_cast<uint16_t>(sv[r][0][u]));
                const __half2 s1 = fp8x2_e4m3_to_half2(static_cast<uint16_t>(sv[r][1][u]));
                const __half2 sc0[2] = {__low2half2(s0), __high2half2(s0)};
                const __half2 sc1[2] = {__low2half2(s1), __high2half2(s1)};
                const uint32_t wa[4] = {wv[r][0][u].x, wv[r][0][u].y, wv[r][0][u].z, wv[r][0][u].w};
                const uint32_t wb[4] = {wv[r][1][u].x, wv[r][1][u].y, wv[r][1][u].z, wv[r][1][u].w};
#pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    uint32_t da[4], db[4];
                    decode_word_scaled(wa[wi], sc0[wi >> 1], da); // row g
                    decode_word_scaled(wb[wi], sc1[wi >> 1], db); // row g + 8
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int s = 2 * wi + sub; // k16 step: weight bytes 2s, 2s+1 <-> x pairs 2s, 2s+1
#pragma unroll
                        for (int nb = 0; nb < NB; ++nb) {
                            mma_f16_m16n8k16(acc[r][nb][0], acc[r][nb][1], acc[r][nb][2], acc[r][nb][3],
                                             da[2 * sub], db[2 * sub], da[2 * sub + 1], db[2 * sub + 1],
                                             xh[nb][2 * s], xh[nb][2 * s + 1],
                                             acc[r][nb][0], acc[r][nb][1], acc[r][nb][2], acc[r][nb][3]);
                        }
                    }
                }
            }
        }
    }

    // C fragment: c0,c1 = (row g, tokens 2t, 2t+1); c2,c3 = (row g+8, tokens 2t, 2t+1).
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            const int tok = nb * 8 + 2 * t;
            red[warp][r * 16 + g][tok] = acc[r][nb][0];
            red[warp][r * 16 + g][tok + 1] = acc[r][nb][1];
            red[warp][r * 16 + g + 8][tok] = acc[r][nb][2];
            red[warp][r * 16 + g + 8][tok + 1] = acc[r][nb][3];
        }
    }
    __syncthreads();

    constexpr int kOutputs = kTileRows * NB * 8;
    for (int idx = threadIdx.x; idx < kOutputs; idx += WARPS * 32) {
        const int rloc = idx % kTileRows;
        const int tok = idx / kTileRows;
        const int row = row_base + rloc;
        if (row >= N || tok >= M) continue;
        float v = 0.0f;
#pragma unroll
        for (int wi = 0; wi < WARPS; ++wi) v += red[wi][rloc][tok];
        y[static_cast<size_t>(tok) * N + row] = __float2bfloat16_rn(v * seg_scale2_of_row(w, row));
    }
}

template <int NB, int R, int UB, int WARPS>
void launch_gemv_cfg(const Nvfp4Matrix& w, const __nv_bfloat16* x, __nv_bfloat16* y, int M, cudaStream_t stream) {
    const int blocks = (w.N + 16 * R - 1) / (16 * R);
    nvfp4_gemv_mma_kernel<NB, R, UB, WARPS><<<blocks, WARPS * 32, 0, stream>>>(w, x, y, M);
    CUDA_CHECK(cudaGetLastError());
}

template <int NB, int UB, int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
nvfp4_gemv_mma_m64_kernel(const Nvfp4Matrix w, const __nv_bfloat16* __restrict__ x,
                          __nv_bfloat16* __restrict__ y, int M) {
    constexpr int kTileRows = 32;
    constexpr int kRedStride = NB * 8 + 1;
    __shared__ float red[kTileRows][kRedStride];
    const int N = w.N;
    const int K = w.K;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int S = K >> 7;
    const size_t w_row_bytes = static_cast<size_t>(K) >> 1;
    const size_t s_row_bytes = static_cast<size_t>(K) >> 4;
    const int row_base = blockIdx.x * kTileRows;

    const uint8_t* wp[2][2];
    const uint8_t* sp[2][2];
    bool rv[2][2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = row_base + r * 16 + g + h * 8;
            rv[r][h] = row < N;
            const size_t rr = rv[r][h] ? static_cast<size_t>(row) : 0;
            wp[r][h] = w.weight + rr * w_row_bytes + t * 16;
            sp[r][h] = w.scale + rr * s_row_bytes + t * 2;
        }
    }
    const __nv_bfloat16* xp[NB];
    bool xv[NB];
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
        const int tok = nb * 8 + g;
        xv[nb] = tok < M;
        xp[nb] = x + static_cast<size_t>(xv[nb] ? tok : 0) * K + t * 32;
    }

    float acc[2][NB][4];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int nb = 0; nb < NB; ++nb)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[r][nb][i] = 0.0f;

    for (int b0 = warp * UB; b0 < S; b0 += WARPS * UB) {
        uint4 wv[2][2][UB];
        uint32_t sv[2][2][UB];
#pragma unroll
        for (int u = 0; u < UB; ++u) {
            const int sb = b0 + u;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    if (sb < S && rv[r][h]) {
                        wv[r][h][u] = __ldcs(reinterpret_cast<const uint4*>(wp[r][h] + static_cast<size_t>(sb) * 64));
                        sv[r][h][u] = __ldg(reinterpret_cast<const unsigned short*>(sp[r][h] + static_cast<size_t>(sb) * 8));
                    } else {
                        wv[r][h][u] = make_uint4(0u, 0u, 0u, 0u);
                        sv[r][h][u] = 0u;
                    }
                }
            }
        }
#pragma unroll
        for (int u = 0; u < UB; ++u) {
            const int sb = b0 + u;
            if (sb >= S) break;
#pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                uint32_t xh[NB][4];
#pragma unroll
                for (int nb = 0; nb < NB; ++nb) {
                    if (xv[nb]) {
                        const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                            xp[nb] + static_cast<size_t>(sb) * 128 + wi * 8));
                        xh[nb][0] = bf16x2_to_half2_sat(v.x);
                        xh[nb][1] = bf16x2_to_half2_sat(v.y);
                        xh[nb][2] = bf16x2_to_half2_sat(v.z);
                        xh[nb][3] = bf16x2_to_half2_sat(v.w);
                    } else {
#pragma unroll
                        for (int q = 0; q < 4; ++q) xh[nb][q] = 0u;
                    }
                }
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const __half2 s0 = fp8x2_e4m3_to_half2(static_cast<uint16_t>(sv[r][0][u]));
                    const __half2 s1 = fp8x2_e4m3_to_half2(static_cast<uint16_t>(sv[r][1][u]));
                    const __half2 sc0[2] = {__low2half2(s0), __high2half2(s0)};
                    const __half2 sc1[2] = {__low2half2(s1), __high2half2(s1)};
                    const uint32_t wa[4] = {wv[r][0][u].x, wv[r][0][u].y, wv[r][0][u].z, wv[r][0][u].w};
                    const uint32_t wb[4] = {wv[r][1][u].x, wv[r][1][u].y, wv[r][1][u].z, wv[r][1][u].w};
                    uint32_t da[4], db[4];
                    decode_word_scaled(wa[wi], sc0[wi >> 1], da);
                    decode_word_scaled(wb[wi], sc1[wi >> 1], db);
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
#pragma unroll
                        for (int nb = 0; nb < NB; ++nb) {
                            mma_f16_m16n8k16(acc[r][nb][0], acc[r][nb][1], acc[r][nb][2], acc[r][nb][3],
                                             da[2 * sub], db[2 * sub], da[2 * sub + 1], db[2 * sub + 1],
                                             xh[nb][2 * sub], xh[nb][2 * sub + 1],
                                             acc[r][nb][0], acc[r][nb][1], acc[r][nb][2], acc[r][nb][3]);
                        }
                    }
                }
            }
        }
    }

    constexpr int kOutputs = kTileRows * NB * 8;
    for (int idx = threadIdx.x; idx < kOutputs; idx += WARPS * 32) {
        const int rloc = idx % kTileRows;
        const int tok = idx / kTileRows;
        red[rloc][tok] = 0.0f;
    }
    __syncthreads();
#pragma unroll
    for (int red_warp = 0; red_warp < WARPS; ++red_warp) {
        if (warp == red_warp) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
#pragma unroll
                for (int nb = 0; nb < NB; ++nb) {
                    const int tok = nb * 8 + 2 * t;
                    red[r * 16 + g][tok] += acc[r][nb][0];
                    red[r * 16 + g][tok + 1] += acc[r][nb][1];
                    red[r * 16 + g + 8][tok] += acc[r][nb][2];
                    red[r * 16 + g + 8][tok + 1] += acc[r][nb][3];
                }
            }
        }
        __syncthreads();
    }
    for (int idx = threadIdx.x; idx < kOutputs; idx += WARPS * 32) {
        const int rloc = idx % kTileRows;
        const int tok = idx / kTileRows;
        const int row = row_base + rloc;
        if (row >= N || tok >= M) continue;
        const float v = red[rloc][tok];
        y[static_cast<size_t>(tok) * N + row] = __float2bfloat16_rn(v * seg_scale2_of_row(w, row));
    }
}

void launch_gemv_m64(const Nvfp4Matrix& w, const __nv_bfloat16* x, __nv_bfloat16* y, int M,
                     cudaStream_t stream) {
    nvfp4_gemv_mma_m64_kernel<8, 1, 8><<<(w.N + 31) / 32, 256, 0, stream>>>(w, x, y, M);
    CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------------------------
// Dynamic activation quantization and native block-scaled FP4 GEMM for SM120.
// ---------------------------------------------------------------------------------------------

__host__ __device__ __forceinline__ size_t nvfp4_sf_swiz_idx(int row, int kb, int K_blocks) {
    const int K_tiles = (K_blocks + 3) >> 2;
    const size_t tile = static_cast<size_t>(row >> 7) * K_tiles + (kb >> 2);
    return (tile << 9) + static_cast<size_t>(row & 31) * 16
                         + static_cast<size_t>((row & 127) >> 5) * 4
                         + static_cast<size_t>(kb & 3);
}

__global__ void swizzle_nvfp4_scales_kernel(const uint8_t* __restrict__ linear_scale,
                                            uint8_t* __restrict__ swizzled_scale,
                                            int N, int K) {
    const int row = blockIdx.x;
    const int K_blocks = K >> 4;
    const int sf_k = ((K_blocks + 3) >> 2) << 2;
    for (int kb = threadIdx.x; kb < sf_k; kb += 256) {
        const uint8_t value = (row < N && kb < K_blocks)
                                  ? linear_scale[static_cast<size_t>(row) * K_blocks + kb]
                                  : 0;
        swizzled_scale[nvfp4_sf_swiz_idx(row, kb, K_blocks)] = value;
    }
}

__global__ void __launch_bounds__(256)
nvfp4_tensor_amax_kernel(const __nv_bfloat16* __restrict__ x, size_t total,
                         uint32_t* __restrict__ d_amax_u32) {
    const size_t total_vec8 = total >> 3;
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    float amax = 0.0f;
    for (size_t q = index; q < total_vec8; q += stride) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(x) + q);
        const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float lo = fabsf(__uint_as_float(words[j] << 16));
            const float hi = fabsf(__uint_as_float(words[j] & 0xffff0000u));
            if (isfinite(lo)) amax = fmaxf(amax, lo);
            if (isfinite(hi)) amax = fmaxf(amax, hi);
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
    __shared__ float warp_max[8];
    if ((threadIdx.x & 31) == 0) warp_max[threadIdx.x >> 5] = amax;
    __syncthreads();
    if (threadIdx.x == 0) {
#pragma unroll
        for (int i = 1; i < 8; ++i) amax = fmaxf(amax, warp_max[i]);
        const uint32_t u = __float_as_uint(amax);
        cuda::atomic_ref<uint32_t, cuda::thread_scope_device> amax_ref(*d_amax_u32);
        if (u > amax_ref.load(cuda::memory_order_relaxed)) {
            amax_ref.fetch_max(u, cuda::memory_order_relaxed);
        }
    }
}

__global__ void __launch_bounds__(256)
quantize_bf16_to_nvfp4_kernel(const __nv_bfloat16* __restrict__ x,
                              uint8_t* __restrict__ x_fp4,
                              uint8_t* __restrict__ x_sf,
                              float* __restrict__ x_row_scale2,
                              int M, int K) {
#if NVB_HW_FP4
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
    for (int offset = 16; offset > 0; offset >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
    __shared__ float warp_amax[8];
    __shared__ float row_s2;
    if ((tid & 31) == 0) warp_amax[tid >> 5] = amax;
    __syncthreads();
    if (tid == 0) {
#pragma unroll
        for (int i = 1; i < 8; ++i) amax = fmaxf(amax, warp_amax[i]);
        row_s2 = fmaxf(amax / 2048.0f, 1e-12f);
        x_row_scale2[m] = row_s2;
    }
    __syncthreads();
    const float inv_s2 = 1.0f / row_s2;
    uint8_t* out_fp4 = x_fp4 + static_cast<size_t>(m) * (K >> 1);
    uint8_t* out_sf = x_sf + static_cast<size_t>(m) * (K >> 4);
    for (int g = tid; g < (K >> 4); g += 256) {
        const uint4 lo = __ldg(reinterpret_cast<const uint4*>(row + g * 16));
        const uint4 hi = __ldg(reinterpret_cast<const uint4*>(row + g * 16) + 1);
        const uint32_t words[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        float v[16];
        float grp_amax = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[2 * j] = __uint_as_float(words[j] << 16) * inv_s2;
            v[2 * j + 1] = __uint_as_float(words[j] & 0xffff0000u) * inv_s2;
            grp_amax = fmaxf(grp_amax, fmaxf(fabsf(v[2 * j]), fabsf(v[2 * j + 1])));
        }
        const float sf_f = fminf(448.0f, grp_amax * (1.0f / 6.0f));
        uint8_t sf_byte = (sf_f > 0.0f) ? (quantize_f32_to_fp8_e4m3(sf_f) & 0x7fu) : 0u;
        if (sf_byte == 0x7fu) sf_byte = 0x7eu;
        const float sf_val = fp8_e4m3_to_f32(sf_byte);
        const float inv_sf = (sf_val > 0.0f) ? (1.0f / sf_val) : 0.0f;
        uint64_t packed = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint64_t byte = f32x2_to_fp4x2(v[2 * j] * inv_sf, v[2 * j + 1] * inv_sf);
            packed |= byte << (8 * j);
        }
        *reinterpret_cast<uint64_t*>(out_fp4 + g * 8) = packed;
        out_sf[g] = sf_byte;
    }
#endif
}

__global__ void __launch_bounds__(256)
quantize_bf16_to_nvfp4_swizzled_kernel(const __nv_bfloat16* __restrict__ x,
                                       uint8_t* __restrict__ x_fp4,
                                       uint8_t* __restrict__ x_sf_swiz,
                                       const uint32_t* __restrict__ d_amax_u32,
                                       float* __restrict__ d_alpha,
                                       float* __restrict__ d_beta,
                                       float seg_scale2, int M, int K) {
#if NVB_HW_FP4
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int K_blocks = K >> 4;
    const int sf_k = ((K_blocks + 3) >> 2) << 2;
    const float global_amax = __uint_as_float(*d_amax_u32);
    const float x_scale2 = fmaxf(global_amax / (6.0f * 448.0f), 1e-12f);
    if (m == 0 && tid == 0) {
        *d_alpha = x_scale2 * seg_scale2;
        *d_beta = 0.0f;
    }
    if (m >= M) {
        for (int kb = tid; kb < sf_k; kb += 256)
            x_sf_swiz[nvfp4_sf_swiz_idx(m, kb, K_blocks)] = 0;
        return;
    }

    const float inv_s2 = 1.0f / x_scale2;
    const __nv_bfloat16* row = x + static_cast<size_t>(m) * K;
    uint8_t* out_fp4 = x_fp4 + static_cast<size_t>(m) * (K >> 1);
    for (int kb = tid; kb < K_blocks; kb += 256) {
        const uint4 lo = __ldg(reinterpret_cast<const uint4*>(row + kb * 16));
        const uint4 hi = __ldg(reinterpret_cast<const uint4*>(row + kb * 16) + 1);
        const uint32_t words[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        float v[16];
        float blk_amax = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[2 * j] = __uint_as_float(words[j] << 16) * inv_s2;
            v[2 * j + 1] = __uint_as_float(words[j] & 0xffff0000u) * inv_s2;
            blk_amax = fmaxf(blk_amax, fmaxf(fabsf(v[2 * j]), fabsf(v[2 * j + 1])));
        }
        const float sf_f = fminf(448.0f, blk_amax * (1.0f / 6.0f));
        uint8_t sf_byte = (sf_f > 0.0f) ? (quantize_f32_to_fp8_e4m3(sf_f) & 0x7fu) : 0u;
        if (sf_byte == 0x7fu) sf_byte = 0x7eu;
        const float sf_val = fp8_e4m3_to_f32(sf_byte);
        const float inv_s = (sf_val == 0.0f) ? 0.0f : (1.0f / sf_val);
        uint2 packed = make_uint2(0u, 0u);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t byte = f32x2_to_fp4x2(v[2 * j] * inv_s, v[2 * j + 1] * inv_s);
            if (j < 4) packed.x |= byte << (8 * j);
            else packed.y |= byte << (8 * (j - 4));
        }
        *reinterpret_cast<uint2*>(out_fp4 + kb * 8) = packed;
        x_sf_swiz[nvfp4_sf_swiz_idx(m, kb, K_blocks)] = sf_byte;
    }
    for (int kb = K_blocks + tid; kb < sf_k; kb += 256)
        x_sf_swiz[nvfp4_sf_swiz_idx(m, kb, K_blocks)] = 0;
#endif
}

#if NVB_HW_FP4
__device__ __forceinline__ void store_fp4_group(const float v[16], uint64_t* out_fp4,
                                                 uint8_t* out_sf) {
    float grp_amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 16; ++k) grp_amax = fmaxf(grp_amax, fabsf(v[k]));
    const float sf_f = fminf(448.0f, grp_amax * (1.0f / 6.0f));
    uint8_t sf_byte = (sf_f > 0.0f) ? (quantize_f32_to_fp8_e4m3(sf_f) & 0x7fu) : 0u;
    if (sf_byte == 0x7fu) sf_byte = 0x7eu;
    const float sf_val = fp8_e4m3_to_f32(sf_byte);
    const float inv_sf = (sf_val > 0.0f) ? (1.0f / sf_val) : 0.0f;
    uint64_t packed = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint64_t byte = f32x2_to_fp4x2(v[2 * j] * inv_sf, v[2 * j + 1] * inv_sf);
        packed |= byte << (8 * j);
    }
    *out_fp4 = packed;
    *out_sf = sf_byte;
}
#endif

__global__ void __launch_bounds__(256)
swiglu_to_nvfp4_swizzled_kernel(const __nv_bfloat16* __restrict__ gate_up,
                                uint8_t* __restrict__ x_fp4,
                                uint8_t* __restrict__ x_sf_swiz,
                                float* __restrict__ d_alpha,
                                float* __restrict__ d_beta,
                                float input_scale, float seg_scale2, int M, int I) {
#if NVB_HW_FP4
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int K_blocks = I >> 4;
    const int sf_k = ((K_blocks + 3) >> 2) << 2;
    if (m == 0 && tid == 0) {
        *d_alpha = input_scale * seg_scale2;
        *d_beta = 0.0f;
    }
    if (m >= M) {
        for (int kb = tid; kb < sf_k; kb += 256)
            x_sf_swiz[nvfp4_sf_swiz_idx(m, kb, K_blocks)] = 0;
        return;
    }
    const float inv_x_scale2 = 1.0f / input_scale;
    const __nv_bfloat16* row = gate_up + static_cast<size_t>(m) * 2 * I;
    uint8_t* out_fp4 = x_fp4 + static_cast<size_t>(m) * (I >> 1);
    for (int g = tid; g < K_blocks; g += 256) {
        const uint4 a_lo = __ldg(reinterpret_cast<const uint4*>(row + g * 16));
        const uint4 a_hi = __ldg(reinterpret_cast<const uint4*>(row + g * 16) + 1);
        const uint4 b_lo = __ldg(reinterpret_cast<const uint4*>(row + I + g * 16));
        const uint4 b_hi = __ldg(reinterpret_cast<const uint4*>(row + I + g * 16) + 1);
        const __nv_bfloat16* a = reinterpret_cast<const __nv_bfloat16*>(&a_lo);
        const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&b_lo);
        float v[16];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float av = __bfloat162float(a[k]);
            v[k] = (av / (1.0f + expf(-av))) * __bfloat162float(b[k]) * inv_x_scale2;
        }
        a = reinterpret_cast<const __nv_bfloat16*>(&a_hi);
        b = reinterpret_cast<const __nv_bfloat16*>(&b_hi);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float av = __bfloat162float(a[k]);
            v[8 + k] = (av / (1.0f + expf(-av))) * __bfloat162float(b[k]) * inv_x_scale2;
        }
        store_fp4_group(v, reinterpret_cast<uint64_t*>(out_fp4 + g * 8),
                        &x_sf_swiz[nvfp4_sf_swiz_idx(m, g, K_blocks)]);
    }
    for (int kb = K_blocks + tid; kb < sf_k; kb += 256)
        x_sf_swiz[nvfp4_sf_swiz_idx(m, kb, K_blocks)] = 0;
#endif
}

__global__ void __launch_bounds__(256)
nvfp4_pad_sf_kernel(uint8_t* __restrict__ x_sf_swiz, int M, int sf_n, int K_blocks, int sf_k) {
#if NVB_HW_FP4
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    if (m >= M && m < sf_n) {
        for (int kb = tid; kb < sf_k; kb += 256)
            x_sf_swiz[nvfp4_sf_swiz_idx(m, kb, K_blocks)] = 0;
    } else if (m < M && sf_k > K_blocks) {
        for (int kb = K_blocks + tid; kb < sf_k; kb += 256)
            x_sf_swiz[nvfp4_sf_swiz_idx(m, kb, K_blocks)] = 0;
    }
#endif
}

__global__ void __launch_bounds__(256)
swiglu_slice_to_nvfp4_swizzled_kernel(const __nv_bfloat16* __restrict__ gate,
                                      const __nv_bfloat16* __restrict__ up,
                                      uint8_t* __restrict__ x_fp4,
                                      uint8_t* __restrict__ x_sf_swiz,
                                      float* __restrict__ d_alpha,
                                      float* __restrict__ d_beta,
                                      float input_scale, float seg_scale2,
                                      int M, int I, int col_start, int ns, bool write_meta_pad) {
#if NVB_HW_FP4
    const int K_blocks = I >> 4;
    const int g0 = col_start >> 4;
    const int g_cnt = ns >> 4;
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (write_meta_pad && idx == 0) {
        *d_alpha = input_scale * seg_scale2;
        *d_beta = 0.0f;
    }
    const size_t total = static_cast<size_t>(M) * g_cnt;
    if (idx >= total) return;
    const int m = static_cast<int>(idx / g_cnt);
    const int lg = static_cast<int>(idx % g_cnt);
    const float inv_x_scale2 = 1.0f / input_scale;
    const __nv_bfloat16* g_row = gate + static_cast<size_t>(m) * ns + lg * 16;
    const __nv_bfloat16* u_row = up + static_cast<size_t>(m) * ns + lg * 16;
    const uint4 a_lo = __ldg(reinterpret_cast<const uint4*>(g_row));
    const uint4 a_hi = __ldg(reinterpret_cast<const uint4*>(g_row) + 1);
    const uint4 b_lo = __ldg(reinterpret_cast<const uint4*>(u_row));
    const uint4 b_hi = __ldg(reinterpret_cast<const uint4*>(u_row) + 1);
    const __nv_bfloat16* a = reinterpret_cast<const __nv_bfloat16*>(&a_lo);
    const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&b_lo);
    float v[16];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float av = __bfloat162float(a[k]);
        v[k] = (av / (1.0f + expf(-av))) * __bfloat162float(b[k]) * inv_x_scale2;
    }
    a = reinterpret_cast<const __nv_bfloat16*>(&a_hi);
    b = reinterpret_cast<const __nv_bfloat16*>(&b_hi);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float av = __bfloat162float(a[k]);
        v[8 + k] = (av / (1.0f + expf(-av))) * __bfloat162float(b[k]) * inv_x_scale2;
    }
    const int g = g0 + lg;
    store_fp4_group(v, reinterpret_cast<uint64_t*>(x_fp4 + static_cast<size_t>(m) * (I >> 1) + g * 8),
                    &x_sf_swiz[nvfp4_sf_swiz_idx(m, g, K_blocks)]);
#endif
}

#if NVB_HW_FP4
__device__ __forceinline__ float nvfp4_block_sum(float v) {
    __shared__ float partial[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int d = 16; d; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
    if (!lane) partial[warp] = v;
    __syncthreads();
    float sum = threadIdx.x < 8 ? partial[lane] : 0.0f;
    if (warp == 0) {
#pragma unroll
        for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
        if (!lane) partial[0] = sum;
    }
    __syncthreads();
    const float result = partial[0];
    __syncthreads();
    return result;
}
#endif

__global__ void __launch_bounds__(256)
post_norm_res_pre_norm_to_nvfp4_swizzled_kernel(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ y_in,
    const __nv_bfloat16* __restrict__ post_w, const __nv_bfloat16* __restrict__ pre_w,
    uint8_t* __restrict__ x_fp4, uint8_t* __restrict__ x_sf_swiz,
    float* __restrict__ d_alpha, float* __restrict__ d_beta,
    float input_scale, float seg_scale2, int M, int H, float eps_post, float eps_pre) {
#if NVB_HW_FP4
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int K_blocks = H >> 4;
    const int sf_k = ((K_blocks + 3) >> 2) << 2;
    if (m == 0 && tid == 0) {
        *d_alpha = input_scale * seg_scale2;
        *d_beta = 0.0f;
    }
    if (m >= M) {
        for (int kb = tid; kb < sf_k; kb += 256)
            x_sf_swiz[nvfp4_sf_swiz_idx(m, kb, K_blocks)] = 0;
        return;
    }

    uint4 ylo[2], yhi[2];
    const size_t base = static_cast<size_t>(m) * H;
    float sum = 0.0f;
#pragma unroll
    for (int idx = 0; idx < 2; ++idx) {
        const int g = tid + idx * 256;
        if (g < K_blocks) {
            ylo[idx] = __ldg(reinterpret_cast<const uint4*>(y_in + base + g * 16));
            yhi[idx] = __ldg(reinterpret_cast<const uint4*>(y_in + base + g * 16) + 1);
            const __nv_bfloat16* lo = reinterpret_cast<const __nv_bfloat16*>(&ylo[idx]);
            const __nv_bfloat16* hi = reinterpret_cast<const __nv_bfloat16*>(&yhi[idx]);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float a = __bfloat162float(lo[k]);
                sum += a * a;
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float b = __bfloat162float(hi[k]);
                sum += b * b;
            }
        }
    }
    const float inv_post = rsqrtf(nvfp4_block_sum(sum) / H + eps_post);
    float sum2 = 0.0f;
#pragma unroll
    for (int idx = 0; idx < 2; ++idx) {
        const int g = tid + idx * 256;
        if (g < K_blocks) {
            uint4 xlo = *reinterpret_cast<const uint4*>(x + base + g * 16);
            uint4 xhi = *(reinterpret_cast<const uint4*>(x + base + g * 16) + 1);
            const uint4 plo = __ldg(reinterpret_cast<const uint4*>(post_w + g * 16));
            const uint4 phi = __ldg(reinterpret_cast<const uint4*>(post_w + g * 16) + 1);
            const __nv_bfloat16* xv_lo = reinterpret_cast<const __nv_bfloat16*>(&xlo);
            const __nv_bfloat16* xv_hi = reinterpret_cast<const __nv_bfloat16*>(&xhi);
            const __nv_bfloat16* yv_lo = reinterpret_cast<const __nv_bfloat16*>(&ylo[idx]);
            const __nv_bfloat16* yv_hi = reinterpret_cast<const __nv_bfloat16*>(&yhi[idx]);
            const __nv_bfloat16* pw_lo = reinterpret_cast<const __nv_bfloat16*>(&plo);
            const __nv_bfloat16* pw_hi = reinterpret_cast<const __nv_bfloat16*>(&phi);
            __nv_bfloat16* out_lo = reinterpret_cast<__nv_bfloat16*>(&ylo[idx]);
            __nv_bfloat16* out_hi = reinterpret_cast<__nv_bfloat16*>(&yhi[idx]);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const __nv_bfloat16 z = __float2bfloat16_rn(
                    __bfloat162float(yv_lo[k]) * inv_post * (1.0f + __bfloat162float(pw_lo[k])));
                out_lo[k] = __float2bfloat16_rn(__bfloat162float(xv_lo[k]) + __bfloat162float(z));
                const float v = __bfloat162float(out_lo[k]);
                sum2 += v * v;
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const __nv_bfloat16 z = __float2bfloat16_rn(
                    __bfloat162float(yv_hi[k]) * inv_post * (1.0f + __bfloat162float(pw_hi[k])));
                out_hi[k] = __float2bfloat16_rn(__bfloat162float(xv_hi[k]) + __bfloat162float(z));
                const float v = __bfloat162float(out_hi[k]);
                sum2 += v * v;
            }
            *reinterpret_cast<uint4*>(x + base + g * 16) = ylo[idx];
            *(reinterpret_cast<uint4*>(x + base + g * 16) + 1) = yhi[idx];
        }
    }
    const float inv_pre = rsqrtf(nvfp4_block_sum(sum2) / H + eps_pre);
    const float inv_x_scale2 = 1.0f / input_scale;
    uint8_t* out_fp4 = x_fp4 + static_cast<size_t>(m) * (H >> 1);
#pragma unroll
    for (int idx = 0; idx < 2; ++idx) {
        const int g = tid + idx * 256;
        if (g < K_blocks) {
            const uint4 plo = __ldg(reinterpret_cast<const uint4*>(pre_w + g * 16));
            const uint4 phi = __ldg(reinterpret_cast<const uint4*>(pre_w + g * 16) + 1);
            const __nv_bfloat16* xn_lo = reinterpret_cast<const __nv_bfloat16*>(&ylo[idx]);
            const __nv_bfloat16* xn_hi = reinterpret_cast<const __nv_bfloat16*>(&yhi[idx]);
            const __nv_bfloat16* pw_lo = reinterpret_cast<const __nv_bfloat16*>(&plo);
            const __nv_bfloat16* pw_hi = reinterpret_cast<const __nv_bfloat16*>(&phi);
            float v[16];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                v[k] = (__bfloat162float(xn_lo[k]) * inv_pre *
                        (1.0f + __bfloat162float(pw_lo[k]))) * inv_x_scale2;
                v[8 + k] = (__bfloat162float(xn_hi[k]) * inv_pre *
                            (1.0f + __bfloat162float(pw_hi[k]))) * inv_x_scale2;
            }
            store_fp4_group(v, reinterpret_cast<uint64_t*>(out_fp4 + g * 8),
                            &x_sf_swiz[nvfp4_sf_swiz_idx(m, g, K_blocks)]);
        }
    }
    for (int kb = K_blocks + tid; kb < sf_k; kb += 256)
        x_sf_swiz[nvfp4_sf_swiz_idx(m, kb, K_blocks)] = 0;
#endif
}

#if NVB_HW_FP4
__device__ __forceinline__ int swiz_q64(int row, int q) { return q ^ ((row >> 1) & 3); }
__device__ __forceinline__ int swiz_q128(int row, int q) { return q ^ (row & 7); }

template <int BK>
__device__ __forceinline__ int swiz_q(int row, int q) {
    if constexpr (BK == 256) return swiz_q128(row, q);
    return swiz_q64(row, q);
}

template <int BM, int BN, int BK, int STAGES>
struct alignas(16) Sm120GemmSmem {
    union {
        struct {
            uint8_t a[STAGES][BM][BK / 2];
            uint8_t b[STAGES][BN][BK / 2];
            uint8_t sfa[STAGES][BM][BK / 16];
            uint8_t sfb[STAGES][BN][BK / 16];
        } in;
        __nv_bfloat16 out[BM][BN + 8];
    };
};

struct Sm120BFrag {
    uint32_t b0, b1, b2, b3;
    uint32_t sf0, sf1;
};

__device__ __forceinline__ uint32_t smem_u32addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async_16(uint32_t dst, const void* src, bool valid) {
    const int bytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(dst), "l"(src), "r"(bytes) : "memory");
}

__device__ __forceinline__ void cp_async_8(uint32_t dst, const void* src, bool valid) {
    const int bytes = valid ? 8 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(dst), "l"(src), "r"(bytes) : "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                            const uint8_t* p) {
    const uint32_t addr = smem_u32addr(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

template <int BM, int BN, int BK, int STAGES, int THREADS>
__device__ __forceinline__ void load_sm120_tile(Sm120GemmSmem<BM, BN, BK, STAGES>& smem, int stage,
                                                int m_base, int n_base, int k0, int M, int N,
                                                const uint8_t* __restrict__ x_fp4,
                                                const uint8_t* __restrict__ x_sf,
                                                const Nvfp4Matrix& w) {
    constexpr int kChunksPerRow = BK / 32;
    const size_t row_bytes = static_cast<size_t>(w.K) >> 1;
    const size_t sf_row_bytes = static_cast<size_t>(w.K) >> 4;
    for (int idx = threadIdx.x; idx < BM * kChunksPerRow; idx += THREADS) {
        const int r = idx / kChunksPerRow;
        const int q = idx % kChunksPerRow;
        const int sq = swiz_q<BK>(r, q);
        const bool valid = m_base + r < M;
        const size_t row = valid ? static_cast<size_t>(m_base + r) : 0;
        cp_async_16(smem_u32addr(&smem.in.a[stage][r][sq * 16]),
                    x_fp4 + row * row_bytes + (k0 >> 1) + q * 16, valid);
    }
    for (int idx = threadIdx.x; idx < BN * kChunksPerRow; idx += THREADS) {
        const int r = idx / kChunksPerRow;
        const int q = idx % kChunksPerRow;
        const int sq = swiz_q<BK>(r, q);
        const bool valid = n_base + r < N;
        const size_t row = valid ? static_cast<size_t>(n_base + r) : 0;
        cp_async_16(smem_u32addr(&smem.in.b[stage][r][sq * 16]),
                    w.weight + row * row_bytes + (k0 >> 1) + q * 16, valid);
    }
    for (int r = threadIdx.x; r < BM; r += THREADS) {
        const bool valid = m_base + r < M;
        const size_t row = valid ? static_cast<size_t>(m_base + r) : 0;
        if constexpr (BK == 256) {
            cp_async_16(smem_u32addr(&smem.in.sfa[stage][r][0]),
                        x_sf + row * sf_row_bytes + (k0 >> 4), valid);
        } else {
            cp_async_8(smem_u32addr(&smem.in.sfa[stage][r][0]),
                       x_sf + row * sf_row_bytes + (k0 >> 4), valid);
        }
    }
    for (int r = threadIdx.x; r < BN; r += THREADS) {
        const bool valid = n_base + r < N;
        const size_t row = valid ? static_cast<size_t>(n_base + r) : 0;
        if constexpr (BK == 256) {
            cp_async_16(smem_u32addr(&smem.in.sfb[stage][r][0]),
                        w.scale + row * sf_row_bytes + (k0 >> 4), valid);
        } else {
            cp_async_8(smem_u32addr(&smem.in.sfb[stage][r][0]),
                       w.scale + row * sf_row_bytes + (k0 >> 4), valid);
        }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int BM, int BN, int BK, int STAGES>
__device__ __forceinline__ Sm120BFrag load_sm120_b(Sm120GemmSmem<BM, BN, BK, STAGES>& smem, int stage,
                                                   int n0, int ks, int lane, int g) {
    Sm120BFrag f;
    const int bcol = n0 + (lane >> 4) * 8 + (lane & 7);
    const int q = ks * 2 + ((lane >> 3) & 1);
    ldmatrix_x4(f.b0, f.b1, f.b2, f.b3,
                &smem.in.b[stage][bcol][swiz_q<BK>(bcol, q) * 16]);
    const int kgrp = ks * 4;
    f.sf0 = *reinterpret_cast<const uint32_t*>(&smem.in.sfb[stage][n0 + g][kgrp]);
    f.sf1 = *reinterpret_cast<const uint32_t*>(&smem.in.sfb[stage][n0 + 8 + g][kgrp]);
    return f;
}

template <int BM, int BN>
__device__ __forceinline__ void sm120_tile_base(int& m_base, int& n_base, int M, int N) {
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

template <int BM, int BN, int BK, int STAGES, int THREADS>
__device__ __forceinline__ void nvfp4_gemm_sm120_body(Sm120GemmSmem<BM, BN, BK, STAGES>& smem,
                                                      const uint8_t* __restrict__ x_fp4,
                                                      const uint8_t* __restrict__ x_sf,
                                                      const float* __restrict__ x_row_scale2,
                                                      const Nvfp4Matrix& w,
                                                      __nv_bfloat16* __restrict__ y, int M) {
    constexpr int WARPS_N = THREADS == 512 ? 4 : 2;
    constexpr int WARPS_M = THREADS / (32 * WARPS_N);
    constexpr int WARP_BN = BN / WARPS_N;
    constexpr int WN = WARP_BN / 8;
    const int N = w.N;
    const int K = w.K;
    int m_base, n_base;
    sm120_tile_base<BM, BN>(m_base, n_base, M, N);
    const int warp = threadIdx.x >> 5;
    const int warp_m = warp & (WARPS_M - 1);
    const int warp_n = warp / WARPS_M;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    float acc[2][WN][4];
#pragma unroll
    for (int wm = 0; wm < 2; ++wm)
#pragma unroll
        for (int wn = 0; wn < WN; ++wn)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[wm][wn][i] = 0.0f;

    const int num_k = K / BK;
    const int pre = min(STAGES - 1, num_k);
    for (int s = 0; s < pre; ++s)
        load_sm120_tile<BM, BN, BK, STAGES, THREADS>(smem, s, m_base, n_base, s * BK, M, N,
                                                x_fp4, x_sf, w);
    int cur = 0;
    int next = (STAGES - 1) % STAGES;
    for (int ki = 0; ki < num_k; ++ki) {
        const int rem = min(STAGES - 2, num_k - 1 - ki);
        if (rem >= 2) cp_async_wait_group<2>();
        else if (rem == 1) cp_async_wait_group<1>();
        else cp_async_wait_group<0>();
        __syncthreads();
        if (ki + STAGES - 1 < num_k) {
            load_sm120_tile<BM, BN, BK, STAGES, THREADS>(smem, next, m_base, n_base,
                                                    (ki + STAGES - 1) * BK, M, N,
                                                    x_fp4, x_sf, w);
            if (++next == STAGES) next = 0;
        }
#pragma unroll (BK == 256 ? 4 : 1)
        for (int ks = 0; ks < BK / 64; ++ks) {
            uint32_t a[2][4];
            uint32_t sfa[2];
#pragma unroll
            for (int wm = 0; wm < 2; ++wm) {
                const int m0 = warp_m * 32 + wm * 16;
                const int arow = m0 + (lane & 15);
                const int q = ks * 2 + (lane >> 4);
                ldmatrix_x4(a[wm][0], a[wm][1], a[wm][2], a[wm][3],
                            &smem.in.a[cur][arow][swiz_q<BK>(arow, q) * 16]);
                const int sf_m = m0 + g + 8 * (lane & 1);
                sfa[wm] = *reinterpret_cast<const uint32_t*>(&smem.in.sfa[cur][sf_m][ks * 4]);
            }
            Sm120BFrag b_cur = load_sm120_b(smem, cur, warp_n * WARP_BN, ks, lane, g);
#pragma unroll
            for (int wn = 0; wn < WN; wn += 2) {
                Sm120BFrag b_nxt = b_cur;
                if (wn + 2 < WN)
                    b_nxt = load_sm120_b(smem, cur, warp_n * WARP_BN + (wn + 2) * 8,
                                         ks, lane, g);
#pragma unroll
                for (int wm = 0; wm < 2; ++wm) {
                    mma_nvfp4_m16n8k64(acc[wm][wn][0], acc[wm][wn][1],
                                       acc[wm][wn][2], acc[wm][wn][3],
                                       a[wm][0], a[wm][1], a[wm][2], a[wm][3], b_cur.b0, b_cur.b1,
                                       acc[wm][wn][0], acc[wm][wn][1],
                                       acc[wm][wn][2], acc[wm][wn][3], sfa[wm], b_cur.sf0);
                    mma_nvfp4_m16n8k64(acc[wm][wn + 1][0], acc[wm][wn + 1][1],
                                       acc[wm][wn + 1][2], acc[wm][wn + 1][3],
                                       a[wm][0], a[wm][1], a[wm][2], a[wm][3], b_cur.b2, b_cur.b3,
                                       acc[wm][wn + 1][0], acc[wm][wn + 1][1],
                                       acc[wm][wn + 1][2], acc[wm][wn + 1][3], sfa[wm], b_cur.sf1);
                }
                b_cur = b_nxt;
            }
        }
        if constexpr (STAGES == 2) cur ^= 1;
        else if (++cur == STAGES) cur = 0;
    }

    float s2_wn[WN];
#pragma unroll
    for (int wn = 0; wn < WN; ++wn) {
        const int col = n_base + warp_n * WARP_BN + wn * 8 + 2 * t;
        s2_wn[wn] = seg_scale2_of_row(w, col);
    }
    __syncthreads();
#pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        const int m0 = warp_m * 32 + wm * 16;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int r = m0 + g + half * 8;
            const int row = m_base + r;
            if (row >= M) continue;
            const float as2 = x_row_scale2[row];
#pragma unroll
            for (int wn = 0; wn < WN; ++wn) {
                const int c = warp_n * WARP_BN + wn * 8 + 2 * t;
                const float scale = as2 * s2_wn[wn];
                const int i = half * 2;
                *reinterpret_cast<__nv_bfloat162*>(&smem.out[r][c]) =
                    __floats2bfloat162_rn(acc[wm][wn][i] * scale, acc[wm][wn][i + 1] * scale);
            }
        }
    }
    __syncthreads();
    if (n_base + BN <= N && (N & 7) == 0) {
        constexpr int kChunksPerRow = BN / 8;
        for (int idx = threadIdx.x; idx < BM * kChunksPerRow; idx += THREADS) {
            const int r = idx / kChunksPerRow;
            const int c = idx % kChunksPerRow;
            const int row = m_base + r;
            if (row >= M) continue;
            const uint4 v = *reinterpret_cast<const uint4*>(&smem.out[r][c * 8]);
            *reinterpret_cast<uint4*>(y + static_cast<size_t>(row) * N + n_base + c * 8) = v;
        }
    } else {
        for (int idx = threadIdx.x; idx < BM * BN; idx += THREADS) {
            const int r = idx / BN;
            const int c = idx % BN;
            const int row = m_base + r;
            const int col = n_base + c;
            if (row < M && col < N) y[static_cast<size_t>(row) * N + col] = smem.out[r][c];
        }
    }
}
#endif

__global__ void __launch_bounds__(256, 1)
nvfp4_gemm_sm120_128x128_kernel(const uint8_t* __restrict__ x_fp4,
                                const uint8_t* __restrict__ x_sf,
                                const float* __restrict__ x_row_scale2,
                                const Nvfp4Matrix w,
                                __nv_bfloat16* __restrict__ y,
                                int M) {
#if NVB_HW_FP4
    extern __shared__ uint8_t dyn_smem[];
    auto& smem = *reinterpret_cast<Sm120GemmSmem<128, 128, 128, 3>*>(dyn_smem);
    nvfp4_gemm_sm120_body<128, 128, 128, 3, 256>(smem, x_fp4, x_sf, x_row_scale2, w, y, M);
#endif
}

__global__ void __launch_bounds__(512, 1)
nvfp4_gemm_sm120_128x128_bk256_kernel(const uint8_t* __restrict__ x_fp4,
                                      const uint8_t* __restrict__ x_sf,
                                      const float* __restrict__ x_row_scale2,
                                      const Nvfp4Matrix w,
                                      __nv_bfloat16* __restrict__ y,
                                      int M) {
#if NVB_HW_FP4
    extern __shared__ uint8_t dyn_smem[];
    auto& smem = *reinterpret_cast<Sm120GemmSmem<128, 128, 256, 2>*>(dyn_smem);
    nvfp4_gemm_sm120_body<128, 128, 256, 2, 512>(smem, x_fp4, x_sf, x_row_scale2, w, y, M);
#endif
}

__global__ void __launch_bounds__(128, 3)
nvfp4_gemm_sm120_64x64_kernel(const uint8_t* __restrict__ x_fp4,
                              const uint8_t* __restrict__ x_sf,
                              const float* __restrict__ x_row_scale2,
                              const Nvfp4Matrix w,
                              __nv_bfloat16* __restrict__ y,
                              int M) {
#if NVB_HW_FP4
    __shared__ Sm120GemmSmem<64, 64, 128, 3> smem;
    nvfp4_gemm_sm120_body<64, 64, 128, 3, 128>(smem, x_fp4, x_sf, x_row_scale2, w, y, M);
#endif
}

template <typename Kernel>
void configure_dynamic_smem(Kernel kernel, int bytes, int dev) {
    static bool configured[16] = {};
    if (!configured[dev]) {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
        configured[dev] = true;
    }
}

size_t cublaslt_nvfp4_scratch_bytes(int M, int K) {
    const size_t fp4_bytes = static_cast<size_t>(M) * (K >> 1);
    const size_t sf_offset = align_up(fp4_bytes);
    const size_t meta_offset = align_up(sf_offset + nvfp4_swizzled_scale_bytes(M, K));
    return meta_offset + 256;
}

void launch_cublaslt_nvfp4(const Nvfp4Matrix& w, const __nv_bfloat16* x, __nv_bfloat16* y, int M,
                           __nv_bfloat16* dequant_scratch, size_t scratch_elems,
                           CublasLtRunner& cublas, cudaStream_t stream) {
    const size_t fp4_bytes = static_cast<size_t>(M) * (w.K >> 1);
    const size_t sf_offset = align_up(fp4_bytes);
    const size_t sf_bytes = nvfp4_swizzled_scale_bytes(M, w.K);
    const size_t meta_offset = align_up(sf_offset + sf_bytes);
    const size_t required_bytes = meta_offset + 256;
    if (required_bytes > scratch_elems * sizeof(__nv_bfloat16))
        throw std::runtime_error("cuBLASLt NVFP4: insufficient scratch");
    uint8_t* scratch = reinterpret_cast<uint8_t*>(dequant_scratch);
    uint8_t* x_fp4 = scratch;
    uint8_t* x_sf_swiz = scratch + sf_offset;
    uint8_t* d_meta = scratch + meta_offset;
    uint32_t* d_amax_u32 = reinterpret_cast<uint32_t*>(d_meta);
    float* d_alpha = reinterpret_cast<float*>(d_meta + 4);
    float* d_beta = reinterpret_cast<float*>(d_meta + 8);

    CUDA_CHECK(cudaMemsetAsync(d_amax_u32, 0, sizeof(uint32_t), stream));
    const size_t total = static_cast<size_t>(M) * w.K;
    const size_t total_vec8 = total >> 3;
    const int grid = static_cast<int>(std::min<size_t>(512, (total_vec8 + 255) / 256));
    nvfp4_tensor_amax_kernel<<<grid, 256, 0, stream>>>(x, total, d_amax_u32);
    CUDA_CHECK(cudaGetLastError());
    const int sf_n = ((M + 127) / 128) * 128;
    quantize_bf16_to_nvfp4_swizzled_kernel<<<sf_n, 256, 0, stream>>>(
        x, x_fp4, x_sf_swiz, d_amax_u32, d_alpha, d_beta, w.seg_scale2[0], M, w.K);
    CUDA_CHECK(cudaGetLastError());
    cublas.gemm_nvfp4_nt(M, w.N, w.K, x_fp4, x_sf_swiz, w.weight, w.scale_swizzled,
                         d_alpha, d_beta, y, stream);
}

void launch_sm120_w4a4(const Nvfp4Matrix& w, const __nv_bfloat16* x, __nv_bfloat16* y, int M,
                       __nv_bfloat16* dequant_scratch, size_t scratch_elems, cudaStream_t stream) {
    const size_t fp4_bytes = static_cast<size_t>(M) * (w.K >> 1);
    const size_t sf_offset = align_up(fp4_bytes);
    const size_t sf_bytes = static_cast<size_t>(M) * (w.K >> 4);
    const size_t row_scale_offset = align_up(sf_offset + sf_bytes);
    uint8_t* scratch = reinterpret_cast<uint8_t*>(dequant_scratch);
    uint8_t* x_fp4 = scratch;
    uint8_t* x_sf = scratch + sf_offset;
    float* x_row_scale2 = reinterpret_cast<float*>(scratch + row_scale_offset);
    quantize_bf16_to_nvfp4_kernel<<<M, 256, 0, stream>>>(x, x_fp4, x_sf, x_row_scale2, M, w.K);
    CUDA_CHECK(cudaGetLastError());
    const int tiles_m128 = (M + 127) / 128;
    const int tiles_n128 = (w.N + 127) / 128;
    if (tiles_m128 * tiles_n128 < 220) {
        const int tiles_m = (M + 63) / 64;
        const int tiles_n = (w.N + 63) / 64;
        nvfp4_gemm_sm120_64x64_kernel<<<tiles_m * tiles_n, 128, 0, stream>>>(
            x_fp4, x_sf, x_row_scale2, w, y, M);
    } else {
        int dev = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        if ((w.K & 255) == 0) {
            constexpr int kDynamicSmem = 73728;
            configure_dynamic_smem(nvfp4_gemm_sm120_128x128_bk256_kernel, kDynamicSmem, dev);
            nvfp4_gemm_sm120_128x128_bk256_kernel<<<tiles_m128 * tiles_n128, 512, kDynamicSmem, stream>>>(
                x_fp4, x_sf, x_row_scale2, w, y, M);
        } else {
            constexpr int kDynamicSmem = 55296;
            configure_dynamic_smem(nvfp4_gemm_sm120_128x128_kernel, kDynamicSmem, dev);
            nvfp4_gemm_sm120_128x128_kernel<<<tiles_m128 * tiles_n128, 256, kDynamicSmem, stream>>>(
                x_fp4, x_sf, x_row_scale2, w, y, M);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    (void)scratch_elems;
}

// ---------------------------------------------------------------------------------------------
// Dequantisation helpers shared by the embedding and chunked-GEMM paths.
// ---------------------------------------------------------------------------------------------

// Decodes one 32-element chunk (16 weight bytes + 2 scale bytes) to FP32, including `mul`.
__device__ __forceinline__ void decode_chunk_f32(const uint4 wv, uint32_t sc16, float mul, float out[32]) {
    const __half2 s2 = fp8x2_e4m3_to_half2(static_cast<uint16_t>(sc16));
    const __half2 sc[2] = {__low2half2(s2), __high2half2(s2)};
    const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        uint32_t d[4];
        decode_word_scaled(words[wi], sc[wi >> 1], d);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(bits_h2(d[j]));
            out[wi * 8 + 2 * j] = f.x * mul;
            out[wi * 8 + 2 * j + 1] = f.y * mul;
        }
    }
}

__device__ __forceinline__ void store_chunk_bf16(__nv_bfloat16* dst, const float v[32], float mul) {
    uint4* d4 = reinterpret_cast<uint4*>(dst);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        uint32_t p[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const __nv_bfloat162 b = __floats2bfloat162_rn(v[q * 8 + 2 * j] * mul, v[q * 8 + 2 * j + 1] * mul);
            p[j] = *reinterpret_cast<const uint32_t*>(&b);
        }
        d4[q] = make_uint4(p[0], p[1], p[2], p[3]);
    }
}

// One thread per 32-element chunk. APPLY_S2 selects whether weight_scale_2 is folded in.
template <bool APPLY_S2>
__global__ void nvfp4_dequant_rows_kernel(const Nvfp4Matrix w, int row_start, int row_count, __nv_bfloat16* __restrict__ out) {
    const int chunks_per_row = w.K >> 5;
    const size_t total = static_cast<size_t>(row_count) * chunks_per_row;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int r = static_cast<int>(idx / chunks_per_row);
    const int c = static_cast<int>(idx % chunks_per_row);
    const int row = row_start + r;
    const uint4 wv = __ldcs(reinterpret_cast<const uint4*>(w.weight + static_cast<size_t>(row) * (w.K >> 1) + c * 16));
    const uint32_t sc = __ldg(reinterpret_cast<const unsigned short*>(w.scale + static_cast<size_t>(row) * (w.K >> 4) + c * 2));
    float v[32];
    decode_chunk_f32(wv, sc, 1.0f, v);
    store_chunk_bf16(out + static_cast<size_t>(r) * w.K + c * 32, v, APPLY_S2 ? seg_scale2_of_row(w, row) : 1.0f);
}

// One block per token: dequantise the embedding row in FP32, optional weightless RMSNorm, BF16 store.
__global__ void nvfp4_embed_kernel(const Nvfp4Matrix w, const int32_t* __restrict__ token_ids,
                                   __nv_bfloat16* __restrict__ out, bool rms, float eps) {
    __shared__ float warp_sums[32];
    const int t = blockIdx.x;
    const int id = token_ids[t];
    const int K = w.K;
    const int chunks = K >> 5;
    __nv_bfloat16* dst = out + static_cast<size_t>(t) * K;
    if (id < 0 || id >= w.N) {
        for (int c = threadIdx.x; c < chunks; c += blockDim.x) {
            uint4* d4 = reinterpret_cast<uint4*>(dst + c * 32);
#pragma unroll
            for (int q = 0; q < 4; ++q) d4[q] = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }
    const float s2 = seg_scale2_of_row(w, id);
    const uint8_t* wrow = w.weight + static_cast<size_t>(id) * (K >> 1);
    const uint8_t* srow = w.scale + static_cast<size_t>(id) * (K >> 4);

    float inv = 1.0f;
    if (rms) {
        float ss = 0.0f;
        for (int c = threadIdx.x; c < chunks; c += blockDim.x) {
            float v[32];
            decode_chunk_f32(*reinterpret_cast<const uint4*>(wrow + c * 16),
                             *reinterpret_cast<const unsigned short*>(srow + c * 2), s2, v);
#pragma unroll
            for (int i = 0; i < 32; ++i) ss += v[i] * v[i];
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if ((threadIdx.x & 31) == 0) warp_sums[threadIdx.x >> 5] = ss;
        __syncthreads();
        float tot = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) tot += warp_sums[i];
        inv = rsqrtf(tot / static_cast<float>(K) + eps);
    }
    for (int c = threadIdx.x; c < chunks; c += blockDim.x) {
        float v[32];
        decode_chunk_f32(*reinterpret_cast<const uint4*>(wrow + c * 16),
                         *reinterpret_cast<const unsigned short*>(srow + c * 2), s2, v);
        store_chunk_bf16(dst + c * 32, v, inv);
    }
}

void dequant_rows_impl(const Nvfp4Matrix& w, int row_start, int row_count, __nv_bfloat16* out, bool apply_s2,
                       cudaStream_t stream) {
    if (row_count <= 0) return;
    if (row_start < 0 || row_start + row_count > w.N) throw std::runtime_error("nvfp4 dequant: row range out of bounds");
    if (w.K % 32 != 0) throw std::runtime_error("nvfp4 dequant: K must be a multiple of 32");
    const size_t total = static_cast<size_t>(row_count) * (w.K / 32);
    const int threads = 256;
    const size_t blocks = (total + threads - 1) / threads;
    if (apply_s2) {
        nvfp4_dequant_rows_kernel<true><<<static_cast<unsigned>(blocks), threads, 0, stream>>>(w, row_start, row_count, out);
    } else {
        nvfp4_dequant_rows_kernel<false><<<static_cast<unsigned>(blocks), threads, 0, stream>>>(w, row_start, row_count, out);
    }
    CUDA_CHECK(cudaGetLastError());
}

bool device_is_sm120(int dev) {
    static int cc_major[16] = {};
    if (dev < 0 || dev >= 16) return false;
    if (cc_major[dev] == 0) {
        int major = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
        cc_major[dev] = major;
    }
    return cc_major[dev] >= 12;
}

bool w4a4_disabled() {
    static const bool disabled = [] {
        const char* value = std::getenv("NVBLINK_DISABLE_W4A4");
        return value && value[0] == '1';
    }();
    return disabled;
}

bool cublaslt_fp4_disabled() {
    static const bool disabled = [] {
        const char* value = std::getenv("NVBLINK_DISABLE_CUBLASLT_FP4");
        return value && value[0] == '1';
    }();
    return disabled;
}

bool fused_nvfp4_disabled() {
    static const bool disabled = [] {
        const char* value = std::getenv("NVBLINK_DISABLE_FUSED_NVFP4");
        return value && value[0] == '1';
    }();
    return disabled;
}

bool static_input_scale_disabled() {
    static const bool disabled = [] {
        const char* value = std::getenv("NVBLINK_DISABLE_STATIC_INPUT_SCALE");
        return value && value[0] == '1';
    }();
    return disabled;
}

bool l2_sliced_mlp_disabled() {
    static const bool disabled = [] {
        const char* value = std::getenv("NVBLINK_DISABLE_L2_SLICED_MLP");
        return value && value[0] == '1';
    }();
    return disabled;
}

bool has_uniform_scale2(const Nvfp4Matrix& w) {
    for (int s = 1; s < w.num_segments; ++s) {
        if (w.seg_scale2[s] != w.seg_scale2[0]) return false;
    }
    return true;
}

void set_cublas_stream(CublasLtRunner& cublas, cudaStream_t stream) {
    if (cublas.stream != stream) {
        CUBLAS_CHECK(cublasSetStream(cublas.handle, stream));
        cublas.stream = stream;
    }
}

} // namespace

size_t nvfp4_swizzled_scale_bytes(int N, int K) {
    const size_t sf_rows = ((static_cast<size_t>(N) + 127) / 128) * 128;
    const size_t sf_k = (((static_cast<size_t>(K) / 16) + 3) / 4) * 4;
    return sf_rows * sf_k;
}

void launch_nvfp4_swizzle_scales(const uint8_t* linear_scale, uint8_t* swizzled_scale,
                                 int N, int K, cudaStream_t stream) {
    const int sf_rows = ((N + 127) / 128) * 128;
    swizzle_nvfp4_scales_kernel<<<sf_rows, 256, 0, stream>>>(linear_scale, swizzled_scale, N, K);
    CUDA_CHECK(cudaGetLastError());
}

void launch_nvfp4_embed(const Nvfp4Matrix& embed, const int32_t* token_ids, __nv_bfloat16* out, int T,
                        bool apply_rms_norm, float rms_eps, cudaStream_t stream) {
    if (embed.quant == WeightQuant::INT4_G256) {
        launch_int4_embed(embed, token_ids, out, T, apply_rms_norm, rms_eps, stream);
        return;
    }
    if (T <= 0) return;
    if (embed.K % 32 != 0) throw std::runtime_error("nvfp4 embed: K must be a multiple of 32");
    const int chunks = embed.K / 32;
    const int threads = std::min(256, std::max(32, ((chunks + 31) / 32) * 32));
    nvfp4_embed_kernel<<<T, threads, 0, stream>>>(embed, token_ids, out, apply_rms_norm, rms_eps);
    CUDA_CHECK(cudaGetLastError());
}

void launch_nvfp4_dequant_rows_bf16(const Nvfp4Matrix& w, int row_start, int row_count, __nv_bfloat16* out_bf16,
                                    cudaStream_t stream) {
    if (w.quant == WeightQuant::INT4_G256) {
        launch_int4_dequant_rows_bf16(w, row_start, row_count, out_bf16, stream);
        return;
    }
    dequant_rows_impl(w, row_start, row_count, out_bf16, /*apply_s2=*/true, stream);
}

bool nvfp4_can_cublaslt_preamax(const Nvfp4Matrix& w, int M, size_t scratch_elems) {
    if (fused_nvfp4_disabled() || w4a4_disabled() || cublaslt_fp4_disabled() || M <= 16 ||
        w.quant != WeightQuant::NVFP4 || w.scale_swizzled == nullptr ||
        w.K % 128 != 0 || w.N % 128 != 0 || !has_uniform_scale2(w) ||
        cublaslt_nvfp4_scratch_bytes(M, w.K) > scratch_elems * sizeof(__nv_bfloat16)) {
        return false;
    }
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    return device_is_sm120(dev);
}

uint32_t* nvfp4_cublaslt_amax_ptr(__nv_bfloat16* dequant_scratch, int M, int K) {
    const size_t fp4_bytes = static_cast<size_t>(M) * (K >> 1);
    const size_t sf_offset = align_up(fp4_bytes);
    const size_t meta_offset = align_up(sf_offset + nvfp4_swizzled_scale_bytes(M, K));
    return reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(dequant_scratch) + meta_offset);
}

void launch_cublaslt_nvfp4_preamax(const Nvfp4Matrix& w, const __nv_bfloat16* x,
                                   __nv_bfloat16* y, int M, __nv_bfloat16* dequant_scratch,
                                   size_t scratch_elems, CublasLtRunner& cublas,
                                   cudaStream_t stream) {
    const size_t fp4_bytes = static_cast<size_t>(M) * (w.K >> 1);
    const size_t sf_offset = align_up(fp4_bytes);
    const size_t sf_bytes = nvfp4_swizzled_scale_bytes(M, w.K);
    const size_t meta_offset = align_up(sf_offset + sf_bytes);
    const size_t required_bytes = meta_offset + 256;
    if (required_bytes > scratch_elems * sizeof(__nv_bfloat16))
        throw std::runtime_error("cuBLASLt NVFP4: insufficient scratch");
    uint8_t* scratch = reinterpret_cast<uint8_t*>(dequant_scratch);
    uint8_t* x_fp4 = scratch;
    uint8_t* x_sf_swiz = scratch + sf_offset;
    uint8_t* d_meta = scratch + meta_offset;
    uint32_t* d_amax_u32 = reinterpret_cast<uint32_t*>(d_meta);
    float* d_alpha = reinterpret_cast<float*>(d_meta + 4);
    float* d_beta = reinterpret_cast<float*>(d_meta + 8);
    const int sf_n = ((M + 127) / 128) * 128;
    quantize_bf16_to_nvfp4_swizzled_kernel<<<sf_n, 256, 0, stream>>>(
        x, x_fp4, x_sf_swiz, d_amax_u32, d_alpha, d_beta, w.seg_scale2[0], M, w.K);
    CUDA_CHECK(cudaGetLastError());
    set_cublas_stream(cublas, stream);
    cublas.gemm_nvfp4_nt(M, w.N, w.K, x_fp4, x_sf_swiz, w.weight, w.scale_swizzled,
                         d_alpha, d_beta, y, stream);
}

bool launch_swiglu_nvfp4_linear(const Nvfp4Matrix& w, const __nv_bfloat16* gate_up,
                                __nv_bfloat16* y, int M, int I,
                                __nv_bfloat16* dequant_scratch, size_t scratch_elems,
                                CublasLtRunner& cublas, cudaStream_t stream) {
    if (!nvfp4_can_cublaslt_preamax(w, M, scratch_elems) || static_input_scale_disabled() ||
        w.input_scale <= 0.0f || I != w.K || I % 16 != 0 ||
        (reinterpret_cast<uintptr_t>(gate_up) & 15) != 0) {
        return false;
    }
    const size_t fp4_bytes = static_cast<size_t>(M) * (w.K >> 1);
    const size_t sf_offset = align_up(fp4_bytes);
    const size_t meta_offset = align_up(sf_offset + nvfp4_swizzled_scale_bytes(M, w.K));
    uint8_t* scratch = reinterpret_cast<uint8_t*>(dequant_scratch);
    uint8_t* x_fp4 = scratch;
    uint8_t* x_sf_swiz = scratch + sf_offset;
    uint8_t* d_meta = scratch + meta_offset;
    float* d_alpha = reinterpret_cast<float*>(d_meta + 4);
    float* d_beta = reinterpret_cast<float*>(d_meta + 8);
    const int sf_n = ((M + 127) / 128) * 128;
    swiglu_to_nvfp4_swizzled_kernel<<<sf_n, 256, 0, stream>>>(
        gate_up, x_fp4, x_sf_swiz, d_alpha, d_beta, w.input_scale, w.seg_scale2[0], M, I);
    CUDA_CHECK(cudaGetLastError());
    set_cublas_stream(cublas, stream);
    cublas.gemm_nvfp4_nt(M, w.N, w.K, x_fp4, x_sf_swiz, w.weight, w.scale_swizzled,
                         d_alpha, d_beta, y, stream);
    return true;
}

bool launch_post_norm_res_pre_norm_nvfp4_linear(
    const Nvfp4Matrix& w, __nv_bfloat16* x, const __nv_bfloat16* y_in,
    const __nv_bfloat16* post_w, const __nv_bfloat16* pre_w, __nv_bfloat16* out,
    int M, int H, float eps_post, float eps_pre, __nv_bfloat16* dequant_scratch,
    size_t scratch_elems, CublasLtRunner& cublas, cudaStream_t stream) {
    if (!nvfp4_can_cublaslt_preamax(w, M, scratch_elems) || static_input_scale_disabled() ||
        w.input_scale <= 0.0f || H != w.K || H % 16 != 0 || H > 8192 ||
        ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y_in) |
          reinterpret_cast<uintptr_t>(post_w) | reinterpret_cast<uintptr_t>(pre_w)) & 15) != 0) {
        return false;
    }
    const size_t fp4_bytes = static_cast<size_t>(M) * (w.K >> 1);
    const size_t sf_offset = align_up(fp4_bytes);
    const size_t meta_offset = align_up(sf_offset + nvfp4_swizzled_scale_bytes(M, w.K));
    uint8_t* scratch = reinterpret_cast<uint8_t*>(dequant_scratch);
    uint8_t* x_fp4 = scratch;
    uint8_t* x_sf_swiz = scratch + sf_offset;
    uint8_t* d_meta = scratch + meta_offset;
    float* d_alpha = reinterpret_cast<float*>(d_meta + 4);
    float* d_beta = reinterpret_cast<float*>(d_meta + 8);
    const int sf_n = ((M + 127) / 128) * 128;
    post_norm_res_pre_norm_to_nvfp4_swizzled_kernel<<<sf_n, 256, 0, stream>>>(
        x, y_in, post_w, pre_w, x_fp4, x_sf_swiz, d_alpha, d_beta,
        w.input_scale, w.seg_scale2[0], M, H, eps_post, eps_pre);
    CUDA_CHECK(cudaGetLastError());
    set_cublas_stream(cublas, stream);
    cublas.gemm_nvfp4_nt(M, w.N, w.K, x_fp4, x_sf_swiz, w.weight, w.scale_swizzled,
                         d_alpha, d_beta, out, stream);
    return true;
}

bool launch_l2_sliced_mlp_nvfp4(
    const Nvfp4Matrix& w_gu, const Nvfp4Matrix& w_down,
    __nv_bfloat16* x, const __nv_bfloat16* y_in,
    const __nv_bfloat16* post_w, const __nv_bfloat16* pre_w,
    __nv_bfloat16* gate_up_scratch, __nv_bfloat16* out,
    int M, int H, int I, float eps_post, float eps_pre,
    __nv_bfloat16* dequant_scratch, size_t scratch_elems,
    CublasLtRunner& cublas, cudaStream_t stream) {
    if (l2_sliced_mlp_disabled() || M < 1536 || static_input_scale_disabled() ||
        w_gu.input_scale <= 0.0f || w_down.input_scale <= 0.0f ||
        !nvfp4_can_cublaslt_preamax(w_gu, M, scratch_elems) ||
        !nvfp4_can_cublaslt_preamax(w_down, M, scratch_elems) ||
        w_gu.N != 2 * I || w_gu.K != H || w_down.K != I || w_down.N != H ||
        H % 16 != 0 || H > 8192 || I % 128 != 0 ||
        ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y_in) |
          reinterpret_cast<uintptr_t>(post_w) | reinterpret_cast<uintptr_t>(pre_w) |
          reinterpret_cast<uintptr_t>(gate_up_scratch)) & 15) != 0) {
        return false;
    }
    const size_t in_bytes = align_up(cublaslt_nvfp4_scratch_bytes(M, H));
    const size_t dn_bytes = cublaslt_nvfp4_scratch_bytes(M, I);
    if (in_bytes + dn_bytes > scratch_elems * sizeof(__nv_bfloat16)) {
        return false;
    }

    // Choose a uniform slice count S dividing (I/128) so each slice's [gate, up] BF16 buffer
    // stays <= 28 MiB (L2-resident on Blackwell) while keeping slice width >= 1024.
    const int i_tiles = I >> 7;
    int num_slices = 0;
    for (int s = 2; s <= i_tiles; ++s) {
        if (i_tiles % s != 0) continue;
        const int ns_cand = I / s;
        if (ns_cand < 1024) break;
        const size_t buf_bytes = static_cast<size_t>(M) * static_cast<size_t>(ns_cand) * 4;
        if (buf_bytes <= (28ULL << 20)) {
            num_slices = s;
            break;
        }
    }
    if (num_slices < 2) return false;
    const int ns = I / num_slices;

    uint8_t* scratch = reinterpret_cast<uint8_t*>(dequant_scratch);
    const size_t in_fp4_bytes = static_cast<size_t>(M) * (H >> 1);
    const size_t in_sf_offset = align_up(in_fp4_bytes);
    const size_t in_meta_offset = align_up(in_sf_offset + nvfp4_swizzled_scale_bytes(M, H));
    uint8_t* x_in_fp4 = scratch;
    uint8_t* x_in_sf = scratch + in_sf_offset;
    float* d_in_alpha = reinterpret_cast<float*>(scratch + in_meta_offset + 4);
    float* d_in_beta = reinterpret_cast<float*>(scratch + in_meta_offset + 8);

    uint8_t* dn_scratch = scratch + in_bytes;
    const size_t dn_fp4_bytes = static_cast<size_t>(M) * (I >> 1);
    const size_t dn_sf_offset = align_up(dn_fp4_bytes);
    const size_t dn_meta_offset = align_up(dn_sf_offset + nvfp4_swizzled_scale_bytes(M, I));
    uint8_t* dn_fp4 = dn_scratch;
    uint8_t* dn_sf = dn_scratch + dn_sf_offset;
    float* d_dn_alpha = reinterpret_cast<float*>(dn_scratch + dn_meta_offset + 4);
    float* d_dn_beta = reinterpret_cast<float*>(dn_scratch + dn_meta_offset + 8);

    const int sf_n = ((M + 127) / 128) * 128;
    post_norm_res_pre_norm_to_nvfp4_swizzled_kernel<<<sf_n, 256, 0, stream>>>(
        x, y_in, post_w, pre_w, x_in_fp4, x_in_sf, d_in_alpha, d_in_beta,
        w_gu.input_scale, w_gu.seg_scale2[0], M, H, eps_post, eps_pre);
    CUDA_CHECK(cudaGetLastError());

    set_cublas_stream(cublas, stream);
    const size_t k_tiles_h = ((static_cast<size_t>(H) >> 4) + 3) >> 2;
    const size_t w_row_bytes = static_cast<size_t>(H) >> 1;
    const size_t slice_elems = static_cast<size_t>(M) * ns;
    __nv_bfloat16* gate_buf = gate_up_scratch;
    __nv_bfloat16* up_buf = gate_up_scratch + slice_elems;

    const int K_blocks_dn = I >> 4;
    const int sf_k_dn = ((K_blocks_dn + 3) >> 2) << 2;
    if (sf_n > M || sf_k_dn > K_blocks_dn) {
        nvfp4_pad_sf_kernel<<<sf_n, 256, 0, stream>>>(dn_sf, M, sf_n, K_blocks_dn, sf_k_dn);
        CUDA_CHECK(cudaGetLastError());
    }
    const size_t slice_groups = static_cast<size_t>(M) * (ns >> 4);
    const int slice_blocks = static_cast<int>((slice_groups + 255) / 256);

    for (int j = 0; j < num_slices; ++j) {
        const int g_row0 = j * ns;
        const int u_row0 = I + g_row0;
        const uint8_t* g_w = w_gu.weight + static_cast<size_t>(g_row0) * w_row_bytes;
        const uint8_t* g_sf = w_gu.scale_swizzled + (static_cast<size_t>(g_row0) >> 7) * k_tiles_h * 512;
        const uint8_t* u_w = w_gu.weight + static_cast<size_t>(u_row0) * w_row_bytes;
        const uint8_t* u_sf = w_gu.scale_swizzled + (static_cast<size_t>(u_row0) >> 7) * k_tiles_h * 512;

        cublas.gemm_nvfp4_nt(M, ns, H, x_in_fp4, x_in_sf, g_w, g_sf,
                             d_in_alpha, d_in_beta, gate_buf, stream);
        cublas.gemm_nvfp4_nt(M, ns, H, x_in_fp4, x_in_sf, u_w, u_sf,
                             d_in_alpha, d_in_beta, up_buf, stream);
        swiglu_slice_to_nvfp4_swizzled_kernel<<<slice_blocks, 256, 0, stream>>>(
            gate_buf, up_buf, dn_fp4, dn_sf, d_dn_alpha, d_dn_beta,
            w_down.input_scale, w_down.seg_scale2[0], M, I, g_row0, ns, j == 0);
        CUDA_CHECK(cudaGetLastError());
    }

    cublas.gemm_nvfp4_nt(M, w_down.N, w_down.K, dn_fp4, dn_sf,
                         w_down.weight, w_down.scale_swizzled,
                         d_dn_alpha, d_dn_beta, out, stream);
    return true;
}

void launch_nvfp4_linear(const Nvfp4Matrix& w, const __nv_bfloat16* x, __nv_bfloat16* y, int M,
                         __nv_bfloat16* dequant_scratch, size_t scratch_elems, CublasLtRunner& cublas,
                         cudaStream_t stream) {
    if (w.quant == WeightQuant::INT4_G256) {
        launch_int4_linear(w, x, y, M, dequant_scratch, scratch_elems, cublas, stream);
        return;
    }
    if (M <= 0) return;
    const int N = w.N;
    const int K = w.K;

    if (K % 128 == 0) {
        if (M == 1) {
            launch_gemv_cfg<1, 1, 4, 8>(w, x, y, M, stream);
            return;
        }
        if (M <= 8) {
            launch_gemv_cfg<1, 2, 2, 8>(w, x, y, M, stream);
            return;
        }
        if (M <= 16) {
            if (N <= 65536) {
                if (K >= 16384) launch_gemv_cfg<2, 1, 2, 8>(w, x, y, M, stream);
                else launch_gemv_cfg<2, 1, 1, 8>(w, x, y, M, stream);
            } else {
                launch_gemv_cfg<2, 4, 1, 8>(w, x, y, M, stream);
            }
            return;
        }
        const size_t cublaslt_required_bytes = cublaslt_nvfp4_scratch_bytes(M, K);
        bool uniform_s2 = true;
        for (int s = 1; s < w.num_segments; ++s) {
            if (w.seg_scale2[s] != w.seg_scale2[0]) uniform_s2 = false;
        }
        int dev = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        if (device_is_sm120(dev) && !w4a4_disabled() && !cublaslt_fp4_disabled() &&
            w.scale_swizzled != nullptr && uniform_s2 && (w.K % 64 == 0) && (w.N % 16 == 0) &&
            dequant_scratch && cublaslt_required_bytes <= scratch_elems * sizeof(__nv_bfloat16)) {
            if (cublas.stream != stream) {
                CUBLAS_CHECK(cublasSetStream(cublas.handle, stream));
                cublas.stream = stream;
            }
            launch_cublaslt_nvfp4(w, x, y, M, dequant_scratch, scratch_elems, cublas, stream);
            return;
        }
        if (M <= 32) {
            launch_gemv_cfg<4, 2, 1, 8>(w, x, y, M, stream);
            return;
        }
        if (M <= 64) {
            launch_gemv_m64(w, x, y, M, stream);
            return;
        }
        const size_t fp4_bytes = static_cast<size_t>(M) * (K >> 1);
        const size_t sf_offset = align_up(fp4_bytes);
        const size_t sf_bytes = static_cast<size_t>(M) * (K >> 4);
        const size_t row_scale_offset = align_up(sf_offset + sf_bytes);
        const size_t required = row_scale_offset + static_cast<size_t>(M) * sizeof(float);
        if (device_is_sm120(dev) && !w4a4_disabled() && dequant_scratch &&
            required <= scratch_elems * sizeof(__nv_bfloat16)) {
            launch_sm120_w4a4(w, x, y, M, dequant_scratch, scratch_elems, stream);
            return;
        }
        if (M <= 96) {
            launch_gemv_m64(w, x, y, 64, stream);
            const int rem = M - 64;
            const __nv_bfloat16* xr = x + static_cast<size_t>(64) * K;
            __nv_bfloat16* yr = y + static_cast<size_t>(64) * N;
            if (rem <= 8) launch_gemv_cfg<1, 2, 2, 8>(w, xr, yr, rem, stream);
            else if (rem <= 16) launch_gemv_cfg<2, 4, 1, 8>(w, xr, yr, rem, stream);
            else launch_gemv_cfg<4, 2, 1, 8>(w, xr, yr, rem, stream);
            return;
        }
    }

    // Large M: chunked dequant to exact BF16 (scale_2 not folded in) + cuBLASLt with alpha = scale_2.
    if (K % 32 != 0) throw std::runtime_error("nvfp4 linear: K must be a multiple of 32");
    const size_t max_chunk_rows = (scratch_elems / static_cast<size_t>(K)) & ~static_cast<size_t>(15);
    if (max_chunk_rows < 16) throw std::runtime_error("nvfp4 linear: dequant scratch too small for K=" + std::to_string(K));
    if (cublas.stream != stream) {
        CUBLAS_CHECK(cublasSetStream(cublas.handle, stream));
        cublas.stream = stream;
    }
    int seg_begin = 0;
    for (int s = 0; s < w.num_segments; ++s) {
        const int seg_end = (s == w.num_segments - 1) ? N : std::min(N, w.seg_ends[s]);
        const float alpha = w.seg_scale2[s];
        for (int n0 = seg_begin; n0 < seg_end;) {
            const int rows = static_cast<int>(std::min<size_t>(max_chunk_rows, static_cast<size_t>(seg_end - n0)));
            dequant_rows_impl(w, n0, rows, dequant_scratch, /*apply_s2=*/false, stream);
            // Row-major Y[M, N] viewed column-major is Y^T[N, M] with ld = N; rows n0.. of Y^T start at y + n0.
            cublas.gemm_bf16_nt(M, rows, K, x, K, dequant_scratch, K, y + n0, N, alpha, 0.0f);
            n0 += rows;
        }
        seg_begin = std::max(seg_begin, seg_end);
    }
}

} // namespace nvb
