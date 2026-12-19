#pragma once

#include "cublas_helpers.cuh"
#include "cuda_utils.cuh"
#include "weights.hpp"

#include <cstddef>
#include <cstdint>

namespace nvb {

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
