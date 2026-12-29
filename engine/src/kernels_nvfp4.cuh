#pragma once

#include "cublas_helpers.cuh"
#include "cuda_utils.cuh"
#include "weights.hpp"

#include <cstddef>
#include <cstdint>

namespace nvb {

// out[t, :] = dequant(embed row token_ids[t]) (FP32 math, BF16 store), optionally followed by a
// weightless RMSNorm  x * rsqrt(mean(x^2) + rms_eps).  Out-of-range token ids produce zeros.
// out: [T, embed.K] BF16.
void launch_nvfp4_embed(
    const Nvfp4Matrix& embed,
    const int32_t* token_ids,
    __nv_bfloat16* out,
    int T,
    bool apply_rms_norm,
    float rms_eps,
    cudaStream_t stream);

// Dequantises rows [row_start, row_start + row_count) of `w` to BF16 [row_count, K]:
//   W[n, k] = E2M1(nibble) * fp8_e4m3(scale[n, k/16]) * seg_scale2[seg(n)]
// Requires K % 32 == 0.
void launch_nvfp4_dequant_rows_bf16(
    const Nvfp4Matrix& w,
    int row_start,
    int row_count,
    __nv_bfloat16* out_bf16,
    cudaStream_t stream);

size_t nvfp4_swizzled_scale_bytes(int N, int K);
void launch_nvfp4_swizzle_scales(const uint8_t* linear_scale, uint8_t* swizzled_scale,
                                 int N, int K, cudaStream_t stream);

// y[M, N] = x[M, K] * W^T  (row-major, BF16 in/out, FP32 accumulate).
//  * M <= 16: tensor-core NVFP4 GEMV (weights streamed once from HBM, no scratch). Needs K % 128 == 0.
//  * M  > 16 on SM120: cuBLASLt dynamically quantized W4A4 block-scaled FP4 GEMM when swizzled
//    weight scales, uniform segment scales, and scratch are available.
//  * M <= 64 fallback (non-SM120, W4A4/cuBLASLt disabled, or ineligible): weight-streaming GEMV/GEMM.
//  * M  > 64 SM120 fallback without cuBLASLt: custom SM120 W4A4 kernel when scratch fits.
//    Set NVBLINK_DISABLE_CUBLASLT_FP4=1 to select the custom kernel, or NVBLINK_DISABLE_W4A4=1
//    to disable both dynamic W4A4 paths.
//  * Other large M: rows of W are dequantised in chunks into `dequant_scratch` and multiplied with
//    cuBLASLt. The per-segment weight_scale_2 is applied as the GEMM alpha, so the BF16 copy is exact.
// `cublas` must be initialised for the same device; its stream is switched to `stream` if different.
void launch_nvfp4_linear(
    const Nvfp4Matrix& w,
    const __nv_bfloat16* x,   // [M, K]
    __nv_bfloat16* y,         // [M, N]
    int M,
    __nv_bfloat16* dequant_scratch, // reusable scratch buffer
    size_t scratch_elems,           // e.g. 64M bf16 elems = 128 MB
    CublasLtRunner& cublas,
    cudaStream_t stream);

bool nvfp4_can_cublaslt_preamax(const Nvfp4Matrix& w, int M, size_t scratch_elems);
uint32_t* nvfp4_cublaslt_amax_ptr(__nv_bfloat16* dequant_scratch, int M, int K);
void launch_cublaslt_nvfp4_preamax(
    const Nvfp4Matrix& w, const __nv_bfloat16* x, __nv_bfloat16* y, int M,
    __nv_bfloat16* dequant_scratch, size_t scratch_elems, CublasLtRunner& cublas,
    cudaStream_t stream);
bool launch_swiglu_nvfp4_linear(
    const Nvfp4Matrix& w, const __nv_bfloat16* gate_up, __nv_bfloat16* y, int M, int I,
    __nv_bfloat16* dequant_scratch, size_t scratch_elems, CublasLtRunner& cublas,
    cudaStream_t stream);
bool launch_post_norm_res_pre_norm_nvfp4_linear(
    const Nvfp4Matrix& w, __nv_bfloat16* x, const __nv_bfloat16* y_in,
    const __nv_bfloat16* post_w, const __nv_bfloat16* pre_w, __nv_bfloat16* out,
    int M, int H, float eps_post, float eps_pre, __nv_bfloat16* dequant_scratch,
    size_t scratch_elems, CublasLtRunner& cublas, cudaStream_t stream);
bool launch_l2_sliced_mlp_nvfp4(
    const Nvfp4Matrix& w_gu, const Nvfp4Matrix& w_down,
    __nv_bfloat16* x, const __nv_bfloat16* y_in,
    const __nv_bfloat16* post_w, const __nv_bfloat16* pre_w,
    __nv_bfloat16* gate_up_scratch, __nv_bfloat16* out,
    int M, int H, int I, float eps_post, float eps_pre,
    __nv_bfloat16* dequant_scratch, size_t scratch_elems,
    CublasLtRunner& cublas, cudaStream_t stream);

} // namespace nvb
