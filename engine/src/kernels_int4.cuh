#pragma once

#include "cublas_helpers.cuh"
#include "cuda_utils.cuh"
#include "weights.hpp"

#include <cstddef>
#include <cstdint>

namespace nvb {

void launch_int4_pack_qe(const uint8_t* raw_w, const __half* raw_s, const __half* raw_o,
                         uint8_t* dst_w, uint2* dst_so, int N, int K, cudaStream_t stream, bool glu_interleave = false);

// Requires adjacent arena allocations for raw scale and offset (alignment gaps allowed).
void pack_int4_arena_matrix(Nvfp4Matrix& m, cudaStream_t stream, bool glu_interleave = false);

bool launch_post_norm_res_pre_norm_int4_linear(
    const Nvfp4Matrix& w, __nv_bfloat16* x, const __nv_bfloat16* y_in,
    const __nv_bfloat16* post_w, const __nv_bfloat16* pre_w, __nv_bfloat16* out,
    int M, int H, float eps_post, float eps_pre, __nv_bfloat16* dequant_scratch,
    size_t scratch_elems, cudaStream_t stream, const __nv_bfloat16* y_peer = nullptr);

bool launch_attention_gate_int4_linear(
    const Nvfp4Matrix& w, const __nv_bfloat16* qkvg, const __nv_bfloat16* attn_out,
    __nv_bfloat16* out, int M, int qd, int kd, __nv_bfloat16* dequant_scratch,
    size_t scratch_elems, cudaStream_t stream);

bool launch_fused_mlp_int4(
    const Nvfp4Matrix& w_gu, const Nvfp4Matrix& w_down,
    __nv_bfloat16* x, const __nv_bfloat16* y_in,
    const __nv_bfloat16* post_w, const __nv_bfloat16* pre_w,
    __nv_bfloat16* mlp_mid_scratch, __nv_bfloat16* out,
    int M, int H, int I, float eps_post, float eps_pre,
    __nv_bfloat16* dequant_scratch, size_t scratch_elems, cudaStream_t stream,
    cudaEvent_t gate_done = nullptr, const __nv_bfloat16* y_peer = nullptr);

void launch_post_norm_res_peer(__nv_bfloat16* x, const __nv_bfloat16* y, const __nv_bfloat16* y_peer,
                               const __nv_bfloat16* post, int M, int H, float ep, cudaStream_t stream);
void launch_post_norm_res_pre_norm_peer(
    __nv_bfloat16* x, const __nv_bfloat16* y, const __nv_bfloat16* y_peer,
    const __nv_bfloat16* post, const __nv_bfloat16* pre, __nv_bfloat16* out_h,
    int M, int H, float ep, float en, cudaStream_t stream);


void launch_int4_embed(
    const Nvfp4Matrix& embed,
    const int32_t* token_ids,
    __nv_bfloat16* out,
    int T,
    bool apply_rms_norm,
    float rms_eps,
    cudaStream_t stream);

void launch_int4_dequant_rows_bf16(
    const Nvfp4Matrix& w,
    int row_start,
    int row_count,
    __nv_bfloat16* out_bf16,
    cudaStream_t stream);

void launch_int4_linear(
    const Nvfp4Matrix& w,
    const __nv_bfloat16* x,
    __nv_bfloat16* y,
    int M,
    __nv_bfloat16* dequant_scratch,
    size_t scratch_elems,
    CublasLtRunner& cublas,
    cudaStream_t stream);

} // namespace nvb
