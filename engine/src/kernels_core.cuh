#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
namespace nvb {
using bf16=__nv_bfloat16;
void launch_copy_capture_layer_indexed(const bf16* src_x,const int32_t* capture_indices,bf16* dst_capture,int cap_T,int H,int layer_slot,int num_capture_layers,cudaStream_t stream);
void launch_copy_ring_tail_f16(__half* ring,__half* tail,int slot,int seq_len,int num_layers,int ring_stride,int sliding_window,int kv_heads,bool restore,cudaStream_t stream);
void launch_rmsnorm(const bf16* x,const bf16* w,bf16* y,int T,int H,float eps,bool centered,cudaStream_t s,uint32_t* d_amax_u32=nullptr);
void launch_post_norm_res_pre_norm(bf16* x,const bf16* y,const bf16* post,const bf16* pre,bf16* h,int T,int H,float post_eps,float pre_eps,cudaStream_t s,uint32_t* d_amax_u32=nullptr);
void launch_post_norm_res(bf16* x,const bf16* y,const bf16* post,int T,int H,float eps,cudaStream_t s);
void launch_swiglu(const bf16* x,bf16* y,int T,int I,cudaStream_t s);
void launch_attention_gate(const bf16* qkvg,const bf16* attention,bf16* out,int T,int qdim,int kvdim,cudaStream_t s,uint32_t* d_amax_u32=nullptr);
void launch_logit_softcap_argmax(const bf16* logits,float* max_values,int32_t* ids,float* softcapped,int T,int vocab,int vocab_start,float multiplier,float cap,cudaStream_t s);
// Candidate arrays are sorted by decreasing score, with token ID as tie breaker.
void launch_logit_softcap_topk64(const bf16* logits,float* topk_vals,int32_t* topk_ids,int T,int vocab,int vocab_start,float multiplier,float cap,cudaStream_t stream);
void launch_sample_from_topk(const float* topk_vals,const int32_t* topk_ids,int K,const float* temperatures,const float* top_ps,const int32_t* top_ks,const uint64_t* seeds,const uint64_t* step_pos,int32_t* out_ids,int T,cudaStream_t stream);
void launch_sample_full_vocab_tp1(const bf16* logits,int T,int vocab,int vocab_start,float multiplier,float cap,const float* temperatures,const float* top_ps,const int32_t* top_ks,const uint64_t* seeds,const uint64_t* step_pos,int32_t* out_ids,cudaStream_t stream);
}
