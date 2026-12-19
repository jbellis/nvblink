#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
namespace nvb {
using bf16=__nv_bfloat16;
void launch_rmsnorm(const bf16* x,const bf16* w,bf16* y,int T,int H,float eps,bool centered,cudaStream_t s);
void launch_post_norm_res_pre_norm(bf16* x,const bf16* y,const bf16* post,const bf16* pre,bf16* h,int T,int H,float post_eps,float pre_eps,cudaStream_t s);
void launch_post_norm_res(bf16* x,const bf16* y,const bf16* post,int T,int H,float eps,cudaStream_t s);
void launch_swiglu(const bf16* x,bf16* y,int T,int I,cudaStream_t s);
void launch_attention_gate(const bf16* qkvg,const bf16* attention,bf16* out,int T,int qdim,int kvdim,cudaStream_t s);
void launch_logit_softcap_argmax(const bf16* logits,float* max_values,int32_t* ids,float* softcapped,int T,int vocab,int vocab_start,float multiplier,float cap,cudaStream_t s);
}
