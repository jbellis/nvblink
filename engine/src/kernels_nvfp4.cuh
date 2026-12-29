#pragma once

#include "cublas_helpers.cuh"
#include "cuda_utils.cuh"
#include "weights.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace nvb {

enum class Nvfp4Policy : uint8_t {
    Baseline = 0,
    W4A16LmHead = 1,
    W4A16Kv = 2,
    W4A16KvLmHead = 3,
    W4A16KvOLmHead = 4,
    W4A16QkvgLmHead = 5,
    W4A16AttnLmHead = 6,
    W4A16All = 7,
    W4A16O = 8,
    W4A16OLmHead = 9,
};

struct Nvfp4ProjectionMask {
    bool qg_w4a4 = true;
    bool kv_w4a4 = true;
    bool o_w4a4 = true;
    bool ffn_w4a4 = true;
    bool lm_head_w4a4 = true;
    bool fc_w4a4 = true;
};

Nvfp4Policy parse_nvfp4_policy(const std::string& name, bool is_draft = false);
const char* nvfp4_policy_name(Nvfp4Policy policy);
Nvfp4ProjectionMask nvfp4_policy_mask(Nvfp4Policy policy);
Nvfp4Policy resolve_nvfp4_policy(const std::string& cli_value, const char* env_var, bool is_draft = false);


enum class Nvfp4ResidualMode : uint8_t { None, OProj, Attn };
Nvfp4ResidualMode parse_nvfp4_residual_mode(const std::string& name);
Nvfp4ResidualMode resolve_nvfp4_residual_mode(const std::string& cli);
const char* nvfp4_residual_mode_name(Nvfp4ResidualMode mode);
Nvfp4Policy resolve_phase_policy(const std::string& cli, const char* key, Nvfp4Policy fallback);
float validate_nvfp4_scale(double value, const char* label);
bool nvfp4_static_scale(const Nvfp4Matrix& w);
bool nvfp4_can_cublaslt_residual(const Nvfp4Matrix& w, int M, size_t elems, bool allow, bool two);
struct ResidualOptions {
    float scale = 4.0f;
    bool two_gemm = false;
    bool auto_strategy = true; // Auto: stacked [2M,K] for M<=512 (weight-BW bound), two-GEMM beta=1 for M>512 (compute bound)
    __host__ __device__ bool use_two_gemm(int M) const {
        return auto_strategy ? (M > 512) : two_gemm;
    }
};
void launch_cublaslt_nvfp4_residual(const Nvfp4Matrix& w, const __nv_bfloat16* x, __nv_bfloat16* y,
    int M, __nv_bfloat16* scratch, size_t elems, CublasLtRunner& blas, cudaStream_t stream,
    __nv_bfloat16* stack, ResidualOptions opt, bool preamax);
void launch_attention_gate_nvfp4_linear(const Nvfp4Matrix& w, const __nv_bfloat16* qkvg,
    const __nv_bfloat16* attn, __nv_bfloat16* y, int M, int kd, __nv_bfloat16* scratch,
    size_t elems, CublasLtRunner& blas, cudaStream_t stream, __nv_bfloat16* stack,
    ResidualOptions opt, bool residual);
void launch_cublaslt_nvfp4_from_scratch(const Nvfp4Matrix& w, __nv_bfloat16* y, int M,
    __nv_bfloat16* scratch, CublasLtRunner& blas, cudaStream_t stream);
bool launch_post_norm_res_pre_norm_to_nvfp4_static(
    const Nvfp4Matrix& w, __nv_bfloat16* x, const __nv_bfloat16* y_in,
    const __nv_bfloat16* post_w, const __nv_bfloat16* pre_w,
    int M, int H, float eps_post, float eps_pre, __nv_bfloat16* dequant_scratch,
    size_t scratch_elems, cudaStream_t stream, bool allow_w4a4);

bool nvfp4_has_uniform_scale2(const Nvfp4Matrix& w);
void launch_nvfp4_dequant_rows_bf16_unscaled(const Nvfp4Matrix& w, int row_start, int row_count,
                                              __nv_bfloat16* out, cudaStream_t stream);

// Zero-copy view of the contiguous [K, V] rows [qd .. qd + 2*kd) inside fused qkvg_proj.
Nvfp4Matrix slice_qkvg_to_kv(const Nvfp4Matrix& qkvg, int qd, int kd);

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
//  * M <= 32: tensor-core NVFP4 GEMV (weights streamed once from HBM, no scratch). Needs K % 128 == 0.
//  * M <= 64: single-pass tensor-core NVFP4 GEMM with the same weight-streaming scheme.
//  * M  > 64 on SM120: dynamically quantized W4A4 block-scaled FP4 tensor-core GEMM when scratch fits.
//    cuBLASLt is used when swizzled weight scales and uniform segment scales are available.
//    Set NVBLINK_DISABLE_CUBLASLT_FP4=1 to select the custom kernel, or NVBLINK_DISABLE_W4A4=1
//    to disable both dynamic W4A4 paths.
//  * Other large M: rows of W are dequantised in chunks into `dequant_scratch` and multiplied with
//    cuBLASLt. The per-segment weight_scale_2 is applied as the GEMM alpha, so the BF16 copy is exact.
// `cublas` must be initialised for the same device; its stream is switched to `stream` if different.
bool launch_nvfp4_linear(
    const Nvfp4Matrix& w,
    const __nv_bfloat16* x,   // [M, K]
    __nv_bfloat16* y,         // [M, N]
    int M,
    __nv_bfloat16* dequant_scratch, // reusable scratch buffer
    size_t scratch_elems,           // e.g. 64M bf16 elems = 128 MB
    CublasLtRunner& cublas,
    cudaStream_t stream, bool allow_w4a4 = true, int y_ld = 0);

bool nvfp4_can_cublaslt_preamax(const Nvfp4Matrix& w, int M, size_t scratch_elems, bool allow_w4a4 = true);
uint32_t* nvfp4_cublaslt_amax_ptr(__nv_bfloat16* dequant_scratch, int M, int K);
void launch_cublaslt_nvfp4_preamax(
    const Nvfp4Matrix& w, const __nv_bfloat16* x, __nv_bfloat16* y, int M,
    __nv_bfloat16* dequant_scratch, size_t scratch_elems, CublasLtRunner& cublas,
    cudaStream_t stream);
bool launch_swiglu_nvfp4_linear(
    const Nvfp4Matrix& w, const __nv_bfloat16* gate_up, __nv_bfloat16* y, int M, int I,
    __nv_bfloat16* dequant_scratch, size_t scratch_elems, CublasLtRunner& cublas,
    cudaStream_t stream, bool allow_w4a4 = true);
bool launch_post_norm_res_pre_norm_nvfp4_linear(
    const Nvfp4Matrix& w, __nv_bfloat16* x, const __nv_bfloat16* y_in,
    const __nv_bfloat16* post_w, const __nv_bfloat16* pre_w, __nv_bfloat16* out,
    int M, int H, float eps_post, float eps_pre, __nv_bfloat16* dequant_scratch,
    size_t scratch_elems, CublasLtRunner& cublas, cudaStream_t stream, bool allow_w4a4 = true);

} // namespace nvb
