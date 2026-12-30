#include "kernels_core.cuh"
#include "cuda_utils.cuh"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cuda/atomic>
namespace nvb {
__global__ void copy_capture_layer_indexed_kernel(const bf16* src, const int32_t* indices,
                                                bf16* dst, int H, int layer_slot, int num_layers) {
 int r = blockIdx.x;
 const uint4* in = reinterpret_cast<const uint4*>(src + size_t(indices[r]) * H);
 uint4* out = reinterpret_cast<uint4*>(dst + (size_t(r) * num_layers + layer_slot) * H);
 for (int j = threadIdx.x; j < H / 8; j += blockDim.x) out[j] = in[j];
}
void launch_copy_capture_layer_indexed(const bf16* src, const int32_t* indices, bf16* dst,
                                       int cap_T, int H, int layer_slot, int num_layers, cudaStream_t stream) {
 if (cap_T > 0) copy_capture_layer_indexed_kernel<<<cap_T, 256, 0, stream>>>(src, indices, dst, H, layer_slot, num_layers);
}
__device__ float block_sum(float v) {
 __shared__ float partial[8];
 int lane=threadIdx.x%32, warp=threadIdx.x/32;
 for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffff,v,d);
 if(!lane) partial[warp]=v;
 __syncthreads();
 float sum=threadIdx.x<8?partial[lane]:0.f;
 if(warp==0) { for(int d=16;d;d>>=1) sum+=__shfl_down_sync(0xffffffff,sum,d); if(!lane) partial[0]=sum; }
 __syncthreads(); float result=partial[0]; __syncthreads(); return result;
}
__device__ __forceinline__ void block_amax(float v,uint32_t* d_amax_u32) {
 #pragma unroll
 for(int offset=16;offset>0;offset>>=1)v=fmaxf(v,__shfl_xor_sync(0xffffffffu,v,offset));
 __shared__ float partial[8];
 if((threadIdx.x&31)==0)partial[threadIdx.x>>5]=v;
 __syncthreads();
 if(threadIdx.x==0){
  #pragma unroll
  for(int i=1;i<8;++i)v=fmaxf(v,partial[i]);
  const uint32_t u=__float_as_uint(v);
  cuda::atomic_ref<uint32_t,cuda::thread_scope_device> amax_ref(*d_amax_u32);
  if(u>amax_ref.load(cuda::memory_order_relaxed))amax_ref.fetch_max(u,cuda::memory_order_relaxed);
 }
}
__device__ __forceinline__ void track_amax(bf16 v,float& amax) {
 float a=fabsf(__bfloat162float(v));
 if(isfinite(a))amax=fmaxf(amax,a);
}
template<bool TRACK_AMAX>
__global__ void __launch_bounds__(256) norm_kernel(const bf16* x,const bf16* w,bf16* y,int H,float eps,bool centered,uint32_t* d_amax_u32) {
 size_t base=size_t(blockIdx.x)*H;float sum=0,amax=0;
 for(int j=threadIdx.x;j<H;j+=256){float z=__bfloat162float(x[base+j]);sum+=z*z;}
 float inv=rsqrtf(block_sum(sum)/H+eps);
 for(int j=threadIdx.x;j<H;j+=256){
  float scale=w?__bfloat162float(w[j])+(centered?1.f:0.f):1.f;
  bf16 o=__float2bfloat16_rn(__bfloat162float(x[base+j])*inv*scale);
  y[base+j]=o;
  if constexpr(TRACK_AMAX)track_amax(o,amax);
 }
 if constexpr(TRACK_AMAX)block_amax(amax,d_amax_u32);
}
template<bool TRACK_AMAX>
__global__ void __launch_bounds__(256) norm_vec(const bf16* x,const bf16* w,bf16* y,int H,float eps,bool centered,uint32_t* d_amax_u32) {
 size_t base=size_t(blockIdx.x)*H;float sum=0,amax=0;
 uint4 buf[4];
 #pragma unroll
 for(int idx=0;idx<4;++idx){
  int j=(threadIdx.x+idx*256)*8;
  if(j<H){
   buf[idx]=*reinterpret_cast<const uint4*>(x+base+j);
   const bf16* v=reinterpret_cast<const bf16*>(&buf[idx]);
   #pragma unroll
   for(int k=0;k<8;k++){float z=__bfloat162float(v[k]);sum+=z*z;}
  }
 }
 float inv=rsqrtf(block_sum(sum)/H+eps);
 #pragma unroll
 for(int idx=0;idx<4;++idx){
  int j=(threadIdx.x+idx*256)*8;
  if(j<H){
   uint4 g{},o;
   if(w)g=*reinterpret_cast<const uint4*>(w+j);
   const bf16* v=reinterpret_cast<const bf16*>(&buf[idx]);
   const bf16* ww=reinterpret_cast<const bf16*>(&g);
   bf16* dst=reinterpret_cast<bf16*>(&o);
   #pragma unroll
   for(int k=0;k<8;k++){
    dst[k]=__float2bfloat16_rn(__bfloat162float(v[k])*inv*(w?__bfloat162float(ww[k])+(centered?1.f:0.f):1.f));
    if constexpr(TRACK_AMAX)track_amax(dst[k],amax);
   }
   *reinterpret_cast<uint4*>(y+base+j)=o;
  }
 }
 if constexpr(TRACK_AMAX)block_amax(amax,d_amax_u32);
}
template<bool TRACK_AMAX>
__global__ void __launch_bounds__(256) post_vec(bf16* x,const bf16* y,const bf16* post,const bf16* pre,bf16* h,int H,float ep,float en,uint32_t* d_amax_u32) {
 size_t base=size_t(blockIdx.x)*H;float sum=0,amax=0;
 uint4 buf[4];
 #pragma unroll
 for(int idx=0;idx<4;++idx){
  int j=(threadIdx.x+idx*256)*8;
  if(j<H){
   buf[idx]=*reinterpret_cast<const uint4*>(y+base+j);
   const bf16* v=reinterpret_cast<const bf16*>(&buf[idx]);
   #pragma unroll
   for(int k=0;k<8;k++){float z=__bfloat162float(v[k]);sum+=z*z;}
  }
 }
 float inv=rsqrtf(block_sum(sum)/H+ep),sum2=0;
 #pragma unroll
 for(int idx=0;idx<4;++idx){
  int j=(threadIdx.x+idx*256)*8;
  if(j<H){
   uint4 a=*reinterpret_cast<const uint4*>(x+base+j);
   uint4 p=*reinterpret_cast<const uint4*>(post+j),o;
   const bf16* av=reinterpret_cast<const bf16*>(&a);
   const bf16* bv=reinterpret_cast<const bf16*>(&buf[idx]);
   const bf16* pv=reinterpret_cast<const bf16*>(&p);
   bf16* dst=reinterpret_cast<bf16*>(&o);
   #pragma unroll
   for(int k=0;k<8;k++){
    bf16 z=__float2bfloat16_rn(__bfloat162float(bv[k])*inv*(1.f+__bfloat162float(pv[k])));
    dst[k]=__float2bfloat16_rn(__bfloat162float(av[k])+__bfloat162float(z));
    float v=__bfloat162float(dst[k]);sum2+=v*v;
   }
   *reinterpret_cast<uint4*>(x+base+j)=o;
   buf[idx]=o;
  }
 }
 if(h){
  float r=rsqrtf(block_sum(sum2)/H+en);
  #pragma unroll
  for(int idx=0;idx<4;++idx){
   int j=(threadIdx.x+idx*256)*8;
   if(j<H){
    uint4 b=*reinterpret_cast<const uint4*>(pre+j),o;
    const bf16* av=reinterpret_cast<const bf16*>(&buf[idx]);
    const bf16* bv=reinterpret_cast<const bf16*>(&b);
    bf16* dst=reinterpret_cast<bf16*>(&o);
    #pragma unroll
    for(int k=0;k<8;k++){
     dst[k]=__float2bfloat16_rn(__bfloat162float(av[k])*r*(1.f+__bfloat162float(bv[k])));
     if constexpr(TRACK_AMAX)track_amax(dst[k],amax);
    }
    *reinterpret_cast<uint4*>(h+base+j)=o;
   }
  }
 }
 if constexpr(TRACK_AMAX)block_amax(amax,d_amax_u32);
}
void launch_rmsnorm(const bf16* x,const bf16* w,bf16* y,int T,int H,float e,bool c,cudaStream_t s,uint32_t* d_amax_u32){
 if(T>0){
  bool vec=H<=8192&&H%8==0&&((uintptr_t(x)|uintptr_t(w)|uintptr_t(y))&15)==0;
  if(d_amax_u32){
   if(vec)norm_vec<true><<<T,256,0,s>>>(x,w,y,H,e,c,d_amax_u32);
   else norm_kernel<true><<<T,256,0,s>>>(x,w,y,H,e,c,d_amax_u32);
  }else{
   if(vec)norm_vec<false><<<T,256,0,s>>>(x,w,y,H,e,c,nullptr);
   else norm_kernel<false><<<T,256,0,s>>>(x,w,y,H,e,c,nullptr);
  }
 }
}
template<bool TRACK_AMAX>
__global__ void __launch_bounds__(256) post_kernel(bf16* x,const bf16* y,const bf16* post,const bf16* pre,bf16* h,int H,float ep,float en,uint32_t* d_amax_u32) {
 size_t base=size_t(blockIdx.x)*H;float sum=0,amax=0;
 for(int j=threadIdx.x;j<H;j+=256){float v=__bfloat162float(y[base+j]);sum+=v*v;}
 float inv=rsqrtf(block_sum(sum)/H+ep);float sum2=0;
 for(int j=threadIdx.x;j<H;j+=256){bf16 norm=__float2bfloat16_rn(__bfloat162float(y[base+j])*inv*(1.f+__bfloat162float(post[j])));bf16 z=__float2bfloat16_rn(__bfloat162float(x[base+j])+__bfloat162float(norm));x[base+j]=z;float v=__bfloat162float(z);sum2+=v*v;}
 if(h){
  float r=rsqrtf(block_sum(sum2)/H+en);
  for(int j=threadIdx.x;j<H;j+=256){
   bf16 o=__float2bfloat16_rn(__bfloat162float(x[base+j])*r*(1.f+__bfloat162float(pre[j])));
   h[base+j]=o;
   if constexpr(TRACK_AMAX)track_amax(o,amax);
  }
 }
 if constexpr(TRACK_AMAX)block_amax(amax,d_amax_u32);
}
void launch_post_norm_res_pre_norm(bf16* x,const bf16* y,const bf16* p,const bf16* n,bf16* h,int T,int H,float ep,float en,cudaStream_t s,uint32_t* d_amax_u32){
 if(T>0){
  bool vec=H<=8192&&H%8==0&&((uintptr_t(x)|uintptr_t(y)|uintptr_t(p)|uintptr_t(n)|uintptr_t(h))&15)==0;
  if(d_amax_u32){
   if(vec)post_vec<true><<<T,256,0,s>>>(x,y,p,n,h,H,ep,en,d_amax_u32);
   else post_kernel<true><<<T,256,0,s>>>(x,y,p,n,h,H,ep,en,d_amax_u32);
  }else{
   if(vec)post_vec<false><<<T,256,0,s>>>(x,y,p,n,h,H,ep,en,nullptr);
   else post_kernel<false><<<T,256,0,s>>>(x,y,p,n,h,H,ep,en,nullptr);
  }
 }
}
void launch_post_norm_res(bf16* x,const bf16* y,const bf16* p,int T,int H,float e,cudaStream_t s){
 if(T>0){
  if(H<=8192&&H%8==0&&((uintptr_t(x)|uintptr_t(y)|uintptr_t(p))&15)==0)post_vec<false><<<T,256,0,s>>>(x,y,p,nullptr,nullptr,H,e,0,nullptr);
  else post_kernel<false><<<T,256,0,s>>>(x,y,p,nullptr,nullptr,H,e,0,nullptr);
 }
}
__global__ void swiglu_kernel(const bf16* x,bf16* y,int I,size_t n){size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n){size_t t=i/I,j=i%I;float a=__bfloat162float(x[t*2*I+j]),b=__bfloat162float(x[t*2*I+I+j]);y[i]=__float2bfloat16_rn((a/(1.f+expf(-a)))*b);}}
// A row and both halves start on a 16-byte boundary when I is divisible by 8.
__global__ void swiglu_vec_kernel(const bf16* x,bf16* y,int I,size_t n) {
 size_t v=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
 if(v>=n/8) return;
 size_t i=v*8, t=i/I, j=i%I;
 uint4 ap=*reinterpret_cast<const uint4*>(x+t*2*I+j);
 uint4 bp=*reinterpret_cast<const uint4*>(x+t*2*I+I+j), op;
 const bf16* a=reinterpret_cast<const bf16*>(&ap);
 const bf16* b=reinterpret_cast<const bf16*>(&bp);
 bf16* o=reinterpret_cast<bf16*>(&op);
 #pragma unroll
 for(int k=0;k<8;k++){float z=__bfloat162float(a[k]);o[k]=__float2bfloat16_rn((z/(1.f+expf(-z)))*__bfloat162float(b[k]));}
 *reinterpret_cast<uint4*>(y+i)=op;
}
void launch_swiglu(const bf16* x,bf16* y,int T,int I,cudaStream_t s){size_t n=size_t(T)*I;if(n){if(I%8==0 && ((uintptr_t(x)|uintptr_t(y))&15)==0)swiglu_vec_kernel<<<(n/8+255)/256,256,0,s>>>(x,y,I,n);else swiglu_kernel<<<(n+255)/256,256,0,s>>>(x,y,I,n);}}
template<bool TRACK_AMAX>
__global__ void __launch_bounds__(256) gate_kernel(const bf16* q,const bf16* a,bf16* o,int qd,int kd,size_t n,uint32_t* d_amax_u32){
 size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;float amax=0;
 if(i<n){
  size_t t=i/qd,j=i%qd;float g=__bfloat162float(q[t*(2*qd+2*kd)+qd+2*kd+j]);
  bf16 out=__float2bfloat16_rn(__bfloat162float(a[i])/(1.f+expf(-g)));o[i]=out;
  if constexpr(TRACK_AMAX)track_amax(out,amax);
 }
 if constexpr(TRACK_AMAX)block_amax(amax,d_amax_u32);
}
template<bool TRACK_AMAX>
__global__ void __launch_bounds__(256) gate_vec_kernel(const bf16* q,const bf16* a,bf16* o,int qd,int kd,size_t n,uint32_t* d_amax_u32) {
 size_t v=size_t(blockIdx.x)*blockDim.x+threadIdx.x;float amax=0;
 if(v<n/8){
  size_t i=v*8,t=i/qd,j=i%qd;
  uint4 gp=__ldg(reinterpret_cast<const uint4*>(q+t*(2*qd+2*kd)+qd+2*kd+j));
  uint4 ap=__ldg(reinterpret_cast<const uint4*>(a+i)),op;
  const bf16* g=reinterpret_cast<const bf16*>(&gp);
  const bf16* av=reinterpret_cast<const bf16*>(&ap);
  bf16* dst=reinterpret_cast<bf16*>(&op);
  #pragma unroll
  for(int k=0;k<8;k++){
   dst[k]=__float2bfloat16_rn(__bfloat162float(av[k])/(1.f+expf(-__bfloat162float(g[k]))));
   if constexpr(TRACK_AMAX)track_amax(dst[k],amax);
  }
  *reinterpret_cast<uint4*>(o+i)=op;
 }
 if constexpr(TRACK_AMAX)block_amax(amax,d_amax_u32);
}
void launch_attention_gate(const bf16* q,const bf16* a,bf16* o,int T,int qd,int kd,cudaStream_t s,uint32_t* d_amax_u32){
 size_t n=size_t(T)*qd;
 if(n){
  bool vec=qd%8==0&&kd%4==0&&((uintptr_t(q)|uintptr_t(a)|uintptr_t(o))&15)==0;
  if(d_amax_u32){
   if(vec)gate_vec_kernel<true><<<(n/8+255)/256,256,0,s>>>(q,a,o,qd,kd,n,d_amax_u32);
   else gate_kernel<true><<<(n+255)/256,256,0,s>>>(q,a,o,qd,kd,n,d_amax_u32);
  }else{
   if(vec)gate_vec_kernel<false><<<(n/8+255)/256,256,0,s>>>(q,a,o,qd,kd,n,nullptr);
   else gate_kernel<false><<<(n+255)/256,256,0,s>>>(q,a,o,qd,kd,n,nullptr);
  }
 }
}
__global__ void argmax_kernel(const bf16* x,float* maxv,int32_t* ids,float* out,int V,int off,float mul,float cap){__shared__ float v[256];__shared__ int ix[256];int t=blockIdx.x,tid=threadIdx.x;float best=-INFINITY;int bi=-1;for(int j=tid;j<V;j+=256){float z=cap*tanhf(__bfloat162float(x[size_t(t)*V+j])*mul/cap);if(out)out[size_t(t)*V+j]=z;if(!isnan(z)&&(z>best||(z==best&&(bi<0||j<bi)))){best=z;bi=j;}}v[tid]=best;ix[tid]=bi;__syncthreads();for(int d=128;d;d>>=1){if(tid<d&&(v[tid+d]>v[tid]||(v[tid+d]==v[tid]&&ix[tid+d]>=0&&(ix[tid]<0||ix[tid+d]<ix[tid])))){v[tid]=v[tid+d];ix[tid]=ix[tid+d];}__syncthreads();}if(!tid){maxv[t]=v[0];ids[t]=ix[0]<0?-1:off+ix[0];}}
void launch_logit_softcap_argmax(const bf16* x,float* v,int32_t* ids,float* out,int T,int V,int off,float mul,float cap,cudaStream_t s){if(T>0)argmax_kernel<<<T,256,0,s>>>(x,v,ids,out,V,off,mul,cap);}
}
#include "sampling_math.hpp"
namespace nvb {
__device__ __forceinline__ bool sample_better(float a,int ai,float b,int bi){return ai>=0 && (bi<0||a>b||(a==b&&ai<bi));}
__device__ __forceinline__ bool bf16_is_nan(uint16_t u) { return (u & 0x7fffu) > 0x7f80u; }
__device__ __forceinline__ uint16_t bf16_to_ord(uint16_t u) {
    if (u == 0x8000u) u = 0;
    return (u & 0x8000u) ? uint16_t(~u) : uint16_t(u | 0x8000u);
}
__device__ __forceinline__ uint16_t ord_to_bf16(uint16_t o) {
    return (o & 0x8000u) ? uint16_t(o & 0x7fffu) : uint16_t(~o);
}
// Exact zero-spill 2-pass histogram top-64 over softcapped logits in [-cap, +cap].
__global__ void top64_kernel(const bf16* x, float* vals, int32_t* ids, int V, int off, float mul, float cap) {
    constexpr int kBins = 256;
    constexpr int kMaxCand = 1024;
    __shared__ uint32_t hist[kBins];
    __shared__ float cv[kMaxCand];
    __shared__ int32_t ci[kMaxCand];
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    __shared__ int spos[256];
    __shared__ uint32_t cand_count;
    __shared__ int b_cut;
    __shared__ int strict_above;

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const bf16* row = x + size_t(t) * V;
    const float inv_cap = mul / cap;
    const float bin_scale = 255.0f / (2.0f * cap);

    // A maximum per thread supplies a lower bound on the global 64th element.
    __shared__ int s_ord[256];
    __shared__ int fast_threshold;
    __shared__ int fast_fallback;
    if (mul > 0.0f && cap > 0.0f && isfinite(inv_cap) && inv_cap > 0.0f && isfinite(cap)) {
        int local_max = -1;
        const bool aligned = (reinterpret_cast<uintptr_t>(row) & 15u) == 0 && V >= 8;
        const int nvec = aligned ? V / 8 : 0;
        for (int v = tid; v < nvec; v += 256) {
            uint4 q = reinterpret_cast<const uint4*>(row)[v];
            uint32_t words[4] = {q.x, q.y, q.z, q.w};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint16_t u = uint16_t(words[k / 2] >> ((k & 1) * 16));
                if (!bf16_is_nan(u)) local_max = max(local_max, int(bf16_to_ord(u)));
            }
        }
        for (int j = nvec * 8 + tid; j < V; j += 256) {
            uint16_t u = __bfloat16_as_ushort(row[j]);
            if (!bf16_is_nan(u)) local_max = max(local_max, int(bf16_to_ord(u)));
        }
        s_ord[tid] = local_max;
        __syncthreads();
        for (int k = 2; k <= 256; k <<= 1) {
            for (int d = k >> 1; d; d >>= 1) {
                int other = tid ^ d;
                if (other > tid) {
                    int a = s_ord[tid], b = s_ord[other];
                    bool descending = (tid & k) == 0;
                    if ((descending && a < b) || (!descending && a > b)) {
                        s_ord[tid] = b; s_ord[other] = a;
                    }
                }
                __syncthreads();
            }
        }
        if (!tid) {
            int threshold = max(0, s_ord[63]);
            float u = __bfloat162float(__ushort_as_bfloat16(ord_to_bf16(uint16_t(threshold)))) * inv_cap;
            fast_fallback = u <= -6.5f || (isfinite(u) && fabsf(u) < 1.0f && (fabsf(u) < 1.0e-30f || cap < 1.0e-30f / fabsf(u))) || cap < 1.0e-30f;
            if (u >= 6.5f) {
                float boundary = 6.5f / inv_cap;
                if (isfinite(boundary) && boundary <= 3.38953139e38f)
                    threshold = int(bf16_to_ord(__bfloat16_as_ushort(__float2bfloat16_rd(boundary))));
            }
            fast_threshold = threshold;
            cand_count = 0;
        }
        __syncthreads();
        if (!fast_fallback) {
            for (int v = tid; v < nvec; v += 256) {
                uint4 q = reinterpret_cast<const uint4*>(row)[v];
                uint32_t words[4] = {q.x, q.y, q.z, q.w};
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    uint16_t u = uint16_t(words[k / 2] >> ((k & 1) * 16));
                    if (!bf16_is_nan(u) && int(bf16_to_ord(u)) >= fast_threshold) {
                        float z = cap * tanhf(__bfloat162float(__ushort_as_bfloat16(u)) * inv_cap);
                        uint32_t pos = atomicAdd(&cand_count, 1u);
                        if (pos < kMaxCand) { cv[pos] = z; ci[pos] = off + v * 8 + k; }
                    }
                }
            }
            for (int j = nvec * 8 + tid; j < V; j += 256) {
                uint16_t u = __bfloat16_as_ushort(row[j]);
                if (!bf16_is_nan(u) && int(bf16_to_ord(u)) >= fast_threshold) {
                    float z = cap * tanhf(__bfloat162float(row[j]) * inv_cap);
                    uint32_t pos = atomicAdd(&cand_count, 1u);
                    if (pos < kMaxCand) { cv[pos] = z; ci[pos] = off + j; }
                }
            }
            __syncthreads();
            if (cand_count <= kMaxCand) {
                int p = 64; while (p < int(cand_count)) p <<= 1;
                for (int i = int(cand_count) + tid; i < p; i += 256) { cv[i] = -INFINITY; ci[i] = -1; }
                __syncthreads();
                for (int k = 2; k <= p; k <<= 1) {
                    for (int d = k >> 1; d; d >>= 1) {
                        for (int i = tid; i < p; i += 256) {
                            int j = i ^ d;
                            if (j > i) {
                                float a = cv[i], b = cv[j]; int ai = ci[i], bi = ci[j];
                                bool swap = (i & k) == 0 ? sample_better(b, bi, a, ai) : sample_better(a, ai, b, bi);
                                if (swap) { cv[i] = b; ci[i] = bi; cv[j] = a; ci[j] = ai; }
                            }
                        }
                        __syncthreads();
                    }
                }
                if (tid < 64) { vals[size_t(t) * 64 + tid] = cv[tid]; ids[size_t(t) * 64 + tid] = ci[tid]; }
                return;
            }
        }
    }

    hist[tid] = 0;
    if (tid == 0) cand_count = 0;
    __syncthreads();

    // Pass 1: 256-bin histogram of softcapped logits (0 local-memory spills)
    for (int j = tid; j < V; j += 256) {
        float z = cap * tanhf(__bfloat162float(row[j]) * inv_cap);
        if (isnan(z)) continue;
        int b = __float2int_rd((z + cap) * bin_scale);
        b = max(0, min(kBins - 1, b));
        atomicAdd(&hist[b], 1u);
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        int cut = 0;
        int above = 0;
        for (int b = kBins - 1; b >= 0; --b) {
            if (acc + int(hist[b]) >= 64) {
                cut = b;
                above = acc;
                break;
            }
            acc += int(hist[b]);
        }
        b_cut = cut;
        strict_above = above;
    }
    __syncthreads();

    const int cut = b_cut;
    const int above = strict_above;
    const bool fits_smem = (above + int(hist[cut]) <= kMaxCand);

    if (fits_smem) {
        // Fast exact path (99.9999% of rows): collect all entries in bins >= cut into shared memory
        for (int j = tid; j < V; j += 256) {
            float z = cap * tanhf(__bfloat162float(row[j]) * inv_cap);
            if (isnan(z)) continue;
            int b = __float2int_rd((z + cap) * bin_scale);
            b = max(0, min(kBins - 1, b));
            if (b >= cut) {
                uint32_t pos = atomicAdd(&cand_count, 1u);
                if (pos < kMaxCand) {
                    cv[pos] = z;
                    ci[pos] = off + j;
                }
            }
        }
        __syncthreads();

        const int nc = min(int(cand_count), kMaxCand);
        const int K_out = min(64, nc);
        for (int k = 0; k < K_out; ++k) {
            float best = -INFINITY;
            int bi = -1;
            int bpos = -1;
            for (int p = tid; p < nc; p += 256) {
                if (ci[p] >= 0 && sample_better(cv[p], ci[p], best, bi)) {
                    best = cv[p];
                    bi = ci[p];
                    bpos = p;
                }
            }
            sv[tid] = best;
            si[tid] = bi;
            spos[tid] = bpos;
            __syncthreads();
            for (int d = 128; d > 0; d >>= 1) {
                if (tid < d && sample_better(sv[tid + d], si[tid + d], sv[tid], si[tid])) {
                    sv[tid] = sv[tid + d];
                    si[tid] = si[tid + d];
                    spos[tid] = spos[tid + d];
                }
                __syncthreads();
            }
            if (tid == 0) {
                vals[size_t(t) * 64 + k] = sv[0];
                ids[size_t(t) * 64 + k] = si[0];
                if (spos[0] >= 0) ci[spos[0]] = -1;
            }
            __syncthreads();
        }
        if (tid >= K_out && tid < 64) {
            vals[size_t(t) * 64 + tid] = -INFINITY;
            ids[size_t(t) * 64 + tid] = -1;
        }
    } else {
        // Rare tie/flat-distribution exact fallback: collect strict_above (<64), then select remaining from bin==cut
        for (int j = tid; j < V; j += 256) {
            float z = cap * tanhf(__bfloat162float(row[j]) * inv_cap);
            if (isnan(z)) continue;
            int b = __float2int_rd((z + cap) * bin_scale);
            b = max(0, min(kBins - 1, b));
            if (b > cut) {
                uint32_t pos = atomicAdd(&cand_count, 1u);
                if (pos < kMaxCand) { cv[pos] = z; ci[pos] = off + j; }
            }
        }
        __syncthreads();
        const int n_ab = min(int(cand_count), 64);
        for (int k = 0; k < n_ab; ++k) {
            float best = -INFINITY; int bi = -1; int bpos = -1;
            for (int p = tid; p < n_ab; p += 256) {
                if (ci[p] >= 0 && sample_better(cv[p], ci[p], best, bi)) { best = cv[p]; bi = ci[p]; bpos = p; }
            }
            sv[tid] = best; si[tid] = bi;
            spos[tid] = bpos;
            __syncthreads();
            for (int d = 128; d > 0; d >>= 1) {
                if (tid < d && sample_better(sv[tid + d], si[tid + d], sv[tid], si[tid])) {
                    sv[tid] = sv[tid + d]; si[tid] = si[tid + d]; spos[tid] = spos[tid + d];
                }
                __syncthreads();
            }
            if (tid == 0) {
                vals[size_t(t) * 64 + k] = sv[0];
                ids[size_t(t) * 64 + k] = si[0];
                if (spos[0] >= 0) ci[spos[0]] = -1;
            }
            __syncthreads();
        }
        float prev_v = INFINITY;
        int prev_i = -1;
        for (int k = n_ab; k < 64; ++k) {
            float best = -INFINITY; int bi = -1;
            for (int j = tid; j < V; j += 256) {
                float z = cap * tanhf(__bfloat162float(row[j]) * inv_cap);
                if (isnan(z)) continue;
                int b = __float2int_rd((z + cap) * bin_scale);
                b = max(0, min(kBins - 1, b));
                int id = off + j;
                if (b == cut && (z < prev_v || (z == prev_v && id > prev_i)) && sample_better(z, id, best, bi)) {
                    best = z; bi = id;
                }
            }
            sv[tid] = best; si[tid] = bi;
            __syncthreads();
            for (int d = 128; d > 0; d >>= 1) {
                if (tid < d && sample_better(sv[tid + d], si[tid + d], sv[tid], si[tid])) {
                    sv[tid] = sv[tid + d]; si[tid] = si[tid + d];
                }
                __syncthreads();
            }
            prev_v = sv[0]; prev_i = si[0];
            if (tid == 0) {
                vals[size_t(t) * 64 + k] = (bi >= 0 || si[0] >= 0) ? sv[0] : -INFINITY;
                ids[size_t(t) * 64 + k] = si[0];
            }
            __syncthreads();
        }
    }
}
void launch_logit_softcap_topk64(const bf16* x,float* v,int32_t* ids,int T,int V,int off,float mul,float cap,cudaStream_t s){if(T>0)top64_kernel<<<T,256,0,s>>>(x,v,ids,V,off,mul,cap);}
__global__ void sample_top_kernel(const float* vals,const int32_t* ids,int K,const float* temp,const float* ps,const int32_t* ks,const uint64_t* seeds,const uint64_t* pos,int32_t* out){
 int t=blockIdx.x;if(threadIdx.x)return;const float* v=vals+size_t(t)*K;const int32_t* id=ids+size_t(t)*K;int n=K;if(ks[t]>0)n=min(n,ks[t]);if(n<=0){out[t]=-1;return;}if(temp[t]<=0){out[t]=id[0];return;}float mx=v[0],total=0;for(int i=0;i<n;i++)if(id[i]>=0)total+=expf((v[i]-mx)/temp[t]);float cumulative=0,best=-INFINITY;int bi=-1;uint64_t base=seeds[t]^splitmix64(pos[t]);for(int i=0;i<n;i++){if(id[i]<0)continue;if(i>0&&ps[t]<1.f&&cumulative>=ps[t]*total)break;float z=(v[i]-mx)/temp[t];cumulative+=expf(z);float u=rng_u01_f32_from_base(base,uint64_t(id[i])+1),score=z-logf(-logf(u));if(sample_better(score,id[i],best,bi)){best=score;bi=id[i];}}out[t]=bi;
}
void launch_sample_from_topk(const float* v,const int32_t* id,int K,const float* temp,const float* p,const int32_t* k,const uint64_t* seeds,const uint64_t* pos,int32_t* out,int T,cudaStream_t s){if(T>0)sample_top_kernel<<<T,32,0,s>>>(v,id,K,temp,p,k,seeds,pos,out);}
__device__ __forceinline__ uint64_t sample_key(float z,int id){return (uint64_t(float_to_ordered_u32(z))<<32)|uint64_t(0xffffffffu-uint32_t(id));}
__global__ void sample_full_kernel(const bf16* x,int V,int off,float mul,float cap,const float* temps,const float* ps,const int32_t* ks,const uint64_t* seeds,const uint64_t* pos,int32_t* out){
 int t=blockIdx.x,tid=threadIdx.x;const bf16* row=x+size_t(t)*V;float temp=temps[t];__shared__ float maxs[256];__shared__ int maxid[256];float best=-INFINITY;int bi=-1;
 for(int j=tid;j<V;j+=256){float z=cap*tanhf(__bfloat162float(row[j])*mul/cap);if(!isnan(z)&&sample_better(z,off+j,best,bi)){best=z;bi=off+j;}}maxs[tid]=best;maxid[tid]=bi;__syncthreads();for(int d=128;d;d>>=1){if(tid<d&&sample_better(maxs[tid+d],maxid[tid+d],maxs[tid],maxid[tid])){maxs[tid]=maxs[tid+d];maxid[tid]=maxid[tid+d];}__syncthreads();}float mx=maxs[0];if(temp<=0||maxid[0]<0){if(!tid)out[t]=maxid[0];return;}
 int k=ks[t]>0?min(ks[t],V):V;uint64_t kth=0;
 if(k<V){uint64_t low=0,high=~uint64_t(0);while(low<high){uint64_t mid=low+(high-low)/2+1;float count=0;for(int j=tid;j<V;j+=256){float z=cap*tanhf(__bfloat162float(row[j])*mul/cap);if(!isnan(z)&&sample_key(z,off+j)>=mid)count+=1;}count=block_sum(count);if(count>=k)low=mid;else high=mid-1;}kth=low;}
 float total=0;for(int j=tid;j<V;j+=256){float z=cap*tanhf(__bfloat162float(row[j])*mul/cap);if(!isnan(z)&&sample_key(z,off+j)>=kth)total+=expf((z-mx)/temp);}total=block_sum(total);
 uint64_t cutoff=kth;if(ps[t]<1.f){uint64_t low=kth,high=~uint64_t(0);float target=fmaxf(ps[t],0.f)*total;while(low<high){uint64_t mid=low+(high-low)/2+1;float mass=0;for(int j=tid;j<V;j+=256){float z=cap*tanhf(__bfloat162float(row[j])*mul/cap);if(!isnan(z)&&sample_key(z,off+j)>=mid)mass+=expf((z-mx)/temp);}mass=block_sum(mass);if(mass>=target && mass>0)low=mid;else high=mid-1;}cutoff=low;}
 best=-INFINITY;bi=-1;uint64_t base=seeds[t]^splitmix64(pos[t]);for(int j=tid;j<V;j+=256){float z=cap*tanhf(__bfloat162float(row[j])*mul/cap);int id=off+j;if(isnan(z)||sample_key(z,id)<cutoff)continue;float u=rng_u01_f32_from_base(base,uint64_t(id)+1),score=z/temp-logf(-logf(u));if(sample_better(score,id,best,bi)){best=score;bi=id;}}maxs[tid]=best;maxid[tid]=bi;__syncthreads();for(int d=128;d;d>>=1){if(tid<d&&sample_better(maxs[tid+d],maxid[tid+d],maxs[tid],maxid[tid])){maxs[tid]=maxs[tid+d];maxid[tid]=maxid[tid+d];}__syncthreads();}if(!tid)out[t]=maxid[0];
}
void launch_sample_full_vocab_tp1(const bf16* x,int T,int V,int off,float mul,float cap,const float* temp,const float* p,const int32_t* k,const uint64_t* seeds,const uint64_t* pos,int32_t* out,cudaStream_t s){if(T>0)sample_full_kernel<<<T,256,0,s>>>(x,V,off,mul,cap,temp,p,k,seeds,pos,out);}
}

namespace nvb {
__global__ void copy_ring_tail_f16_kernel(__half* ring,__half* tail,int slot,int n,int start,int layers,int stride,int heads,bool restore) {
 int plane=blockIdx.x, layer=plane/2, kv=plane%2, row_u4=heads*16;
 for(int i=blockIdx.y;i<n;i+=gridDim.y) {
  int pos=(start+i)%stride;
  auto* r=reinterpret_cast<uint4*>(ring+(((size_t(slot)*layers+layer)*2+kv)*stride+pos)*heads*128);
  auto* t=reinterpret_cast<uint4*>(tail+((size_t(layer)*2+kv)*n+i)*heads*128);
  for(int j=threadIdx.x;j<row_u4;j+=blockDim.x) { if(restore) r[j]=t[j]; else t[j]=r[j]; }
 }
}
void launch_copy_ring_tail_f16(__half* ring,__half* tail,int slot,int len,int layers,int stride,int window,int heads,bool restore,cudaStream_t stream) {
 int n=std::min(len,window); if(n<=0)return;
 copy_ring_tail_f16_kernel<<<dim3(layers*2,std::min(n,256)),256,0,stream>>>(ring,tail,slot,n,len-n,layers,stride,heads,restore);
 CUDA_CHECK_LAUNCH();
}
}
