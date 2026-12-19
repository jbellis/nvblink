#include "kernels_nvfp4.cuh"

#include "fp4_fp8_ptx.cuh"

#include <algorithm>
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

} // namespace

void launch_nvfp4_embed(const Nvfp4Matrix& embed, const int32_t* token_ids, __nv_bfloat16* out, int T,
                        bool apply_rms_norm, float rms_eps, cudaStream_t stream) {
    if (T <= 0) return;
    if (embed.K % 32 != 0) throw std::runtime_error("nvfp4 embed: K must be a multiple of 32");
    const int chunks = embed.K / 32;
    const int threads = std::min(256, std::max(32, ((chunks + 31) / 32) * 32));
    nvfp4_embed_kernel<<<T, threads, 0, stream>>>(embed, token_ids, out, apply_rms_norm, rms_eps);
    CUDA_CHECK(cudaGetLastError());
}

void launch_nvfp4_dequant_rows_bf16(const Nvfp4Matrix& w, int row_start, int row_count, __nv_bfloat16* out_bf16,
                                    cudaStream_t stream) {
    dequant_rows_impl(w, row_start, row_count, out_bf16, /*apply_s2=*/true, stream);
}

void launch_nvfp4_linear(const Nvfp4Matrix& w, const __nv_bfloat16* x, __nv_bfloat16* y, int M,
                         __nv_bfloat16* dequant_scratch, size_t scratch_elems, CublasLtRunner& cublas,
                         cudaStream_t stream) {
    if (M <= 0) return;
    const int N = w.N;
    const int K = w.K;

    if (M <= 96 && (K % 128 == 0)) {
        if (M == 1) {
            launch_gemv_cfg<1, 1, 4, 8>(w, x, y, M, stream);
        } else if (M <= 8) {
            launch_gemv_cfg<1, 2, 2, 8>(w, x, y, M, stream);
        } else if (M <= 16) {
            launch_gemv_cfg<2, 4, 1, 8>(w, x, y, M, stream);
        } else if (M <= 32) {
            launch_gemv_cfg<4, 2, 1, 8>(w, x, y, M, stream);
        } else {
            // M in 33..96: tile in chunks of 32 (zero register spills across sm_86/89/120a,
            // avoids 60 GB BF16 weight dequantization during B=3..6 DFlash-2 verify & batched decode!)
            for (int m0 = 0; m0 < M; m0 += 32) {
                const int bm = std::min(32, M - m0);
                if (bm <= 8) launch_gemv_cfg<1, 2, 2, 8>(w, x + static_cast<size_t>(m0) * K, y + static_cast<size_t>(m0) * N, bm, stream);
                else if (bm <= 16) launch_gemv_cfg<2, 4, 1, 8>(w, x + static_cast<size_t>(m0) * K, y + static_cast<size_t>(m0) * N, bm, stream);
                else launch_gemv_cfg<4, 2, 1, 8>(w, x + static_cast<size_t>(m0) * K, y + static_cast<size_t>(m0) * N, bm, stream);
            }
        }
        return;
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
