#include "kernels_core.cuh"
#include <cmath>
#include <cstddef>
namespace nvb {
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
__global__ void norm_kernel(const bf16* x,const bf16* w,bf16* y,int H,float eps,bool centered) {
 size_t base=size_t(blockIdx.x)*H; float sum=0;
 for(int j=threadIdx.x;j<H;j+=256){float z=__bfloat162float(x[base+j]);sum+=z*z;}
 float inv=rsqrtf(block_sum(sum)/H+eps);
 for(int j=threadIdx.x;j<H;j+=256){float scale=w?__bfloat162float(w[j])+(centered?1.f:0.f):1.f;y[base+j]=__float2bfloat16_rn(__bfloat162float(x[base+j])*inv*scale);}
}
void launch_rmsnorm(const bf16* x,const bf16* w,bf16* y,int T,int H,float e,bool c,cudaStream_t s){if(T>0)norm_kernel<<<T,256,0,s>>>(x,w,y,H,e,c);}
__global__ void post_kernel(bf16* x,const bf16* y,const bf16* post,const bf16* pre,bf16* h,int H,float ep,float en) {
 size_t base=size_t(blockIdx.x)*H; float sum=0;
 for(int j=threadIdx.x;j<H;j+=256){float v=__bfloat162float(y[base+j]);sum+=v*v;}
 float inv=rsqrtf(block_sum(sum)/H+ep); float sum2=0;
 for(int j=threadIdx.x;j<H;j+=256){bf16 norm=__float2bfloat16_rn(__bfloat162float(y[base+j])*inv*(1.f+__bfloat162float(post[j])));bf16 z=__float2bfloat16_rn(__bfloat162float(x[base+j])+__bfloat162float(norm));x[base+j]=z;float v=__bfloat162float(z);sum2+=v*v;}
 if(h){float r=rsqrtf(block_sum(sum2)/H+en);for(int j=threadIdx.x;j<H;j+=256)h[base+j]=__float2bfloat16_rn(__bfloat162float(x[base+j])*r*(1.f+__bfloat162float(pre[j])));}
}
void launch_post_norm_res_pre_norm(bf16* x,const bf16* y,const bf16* p,const bf16* n,bf16* h,int T,int H,float ep,float en,cudaStream_t s){if(T>0)post_kernel<<<T,256,0,s>>>(x,y,p,n,h,H,ep,en);}
void launch_post_norm_res(bf16* x,const bf16* y,const bf16* p,int T,int H,float e,cudaStream_t s){if(T>0)post_kernel<<<T,256,0,s>>>(x,y,p,nullptr,nullptr,H,e,0);}
__global__ void swiglu_kernel(const bf16* x,bf16* y,int I,size_t n){size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n){size_t t=i/I,j=i%I;float a=__bfloat162float(x[t*2*I+j]),b=__bfloat162float(x[t*2*I+I+j]);y[i]=__float2bfloat16_rn((a/(1.f+expf(-a)))*b);}}
void launch_swiglu(const bf16* x,bf16* y,int T,int I,cudaStream_t s){size_t n=size_t(T)*I;if(n)swiglu_kernel<<<(n+255)/256,256,0,s>>>(x,y,I,n);}
__global__ void gate_kernel(const bf16* q,const bf16* a,bf16* o,int qd,int kd,size_t n){size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n){size_t t=i/qd,j=i%qd;float g=__bfloat162float(q[t*(2*qd+2*kd)+qd+2*kd+j]);o[i]=__float2bfloat16_rn(__bfloat162float(a[i])/(1.f+expf(-g)));}}
void launch_attention_gate(const bf16* q,const bf16* a,bf16* o,int T,int qd,int kd,cudaStream_t s){size_t n=size_t(T)*qd;if(n)gate_kernel<<<(n+255)/256,256,0,s>>>(q,a,o,qd,kd,n);}
__global__ void argmax_kernel(const bf16* x,float* maxv,int32_t* ids,float* out,int V,int off,float mul,float cap){__shared__ float v[256];__shared__ int ix[256];int t=blockIdx.x,tid=threadIdx.x;float best=-INFINITY;int bi=-1;for(int j=tid;j<V;j+=256){float z=cap*tanhf(__bfloat162float(x[size_t(t)*V+j])*mul/cap);if(out)out[size_t(t)*V+j]=z;if(!isnan(z)&&(z>best||(z==best&&(bi<0||j<bi)))){best=z;bi=j;}}v[tid]=best;ix[tid]=bi;__syncthreads();for(int d=128;d;d>>=1){if(tid<d&&(v[tid+d]>v[tid]||(v[tid+d]==v[tid]&&ix[tid+d]>=0&&(ix[tid]<0||ix[tid+d]<ix[tid])))){v[tid]=v[tid+d];ix[tid]=ix[tid+d];}__syncthreads();}if(!tid){maxv[t]=v[0];ids[t]=ix[0]<0?-1:off+ix[0];}}
void launch_logit_softcap_argmax(const bf16* x,float* v,int32_t* ids,float* out,int T,int V,int off,float mul,float cap,cudaStream_t s){if(T>0)argmax_kernel<<<T,256,0,s>>>(x,v,ids,out,V,off,mul,cap);}
}
