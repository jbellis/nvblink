#include "dflash2.hpp"

#include <stdexcept>
#include <climits>
#include <algorithm>
#include <cstdio>
#include "safetensors.hpp"
#include "kernels_nvfp4.cuh"
#include "comm.cuh"
#include "sampling_math.hpp"
#include <cuda_fp16.h>
#include <math_constants.h>

namespace nvb {
namespace {
int required_int(const JsonValue& obj, const char* key) {
    if (!obj.contains(key) || !obj.at(key).is_number())
        throw std::runtime_error(std::string("DFlash2Config: missing numeric ") + key);
    return static_cast<int>(obj.at(key).as_int());
}
float required_float(const JsonValue& obj, const char* key) {
    if (!obj.contains(key) || !obj.at(key).is_number())
        throw std::runtime_error(std::string("DFlash2Config: missing numeric ") + key);
    return static_cast<float>(obj.at(key).as_double());
}
}

DFlash2Config DFlash2Config::load(const std::string& draft_dir) {
    const JsonValue root = parse_json(detail::read_text_file(draft_dir + "/config.json"));
    const JsonValue& dc = root.at("dflash_config");
    DFlash2Config c;
    c.hidden_size = required_int(root, "hidden_size");
    c.intermediate_size = required_int(root, "intermediate_size");
    c.num_hidden_layers = required_int(root, "num_hidden_layers");
    c.num_attention_heads = required_int(root, "num_attention_heads");
    c.num_key_value_heads = required_int(root, "num_key_value_heads");
    c.head_dim = required_int(root, "head_dim");
    c.vocab_size = required_int(root, "vocab_size");
    c.sliding_window = required_int(root, "sliding_window");
    c.rms_norm_eps = required_float(root, "rms_norm_eps");
    c.rope_theta = required_float(root.at("rope_parameters"), "rope_theta");
    c.block_size = required_int(dc, "block_size");
    c.mask_token_id = required_int(dc, "mask_token_id");
    for (const auto& x : dc.at("target_layer_ids").as_array())
        c.target_layer_ids.push_back(static_cast<int>(x.as_int()));
    c.conv_kernel_size = required_int(dc, "conv_kernel_size");
    c.conv_group_size = required_int(dc, "conv_group_size");
    c.selector_rank = required_int(dc, "selector_rank");
    c.selector_top_k = required_int(dc, "selector_top_k");
    if (c.hidden_size != 6656 || c.intermediate_size != 19968 || c.num_hidden_layers != 5 ||
        c.num_attention_heads != 32 || c.num_key_value_heads != 8 || c.head_dim != 128 ||
        c.vocab_size != 202048 || c.sliding_window != 2048 || c.block_size != 16 ||
        c.mask_token_id != 201818 || c.target_layer_ids != std::vector<int>{1,13,25,37,49} ||
        c.conv_kernel_size != 2 || c.conv_group_size != 16 || c.selector_rank != 256 ||
        c.selector_top_k != 16 || c.rms_norm_eps != 1e-5f || c.rope_theta != 500000.0f)
        throw std::runtime_error("DFlash2Config: unsupported draft model configuration");
    return c;
}


namespace {
constexpr int H=6656, WINDOW=2048, RING=2080, GROUPS=416, DELTA=1664;
__global__ void add_norm_kernel(const bf16* x,bf16* residual,const bf16* gain,bf16* out,int H,float eps) {
    size_t off=size_t(blockIdx.x)*H;float sum=0;
    for(int c=threadIdx.x;c<H;c+=blockDim.x){bf16 v=__float2bfloat16_rn(__bfloat162float(x[off+c])+__bfloat162float(residual[off+c]));residual[off+c]=v;float f=__bfloat162float(v);sum+=f*f;}
    __shared__ float tmp[256];tmp[threadIdx.x]=sum;__syncthreads();
    for(int n=128;n;n>>=1){if(threadIdx.x<n)tmp[threadIdx.x]+=tmp[threadIdx.x+n];__syncthreads();}
    float inv=rsqrtf(tmp[0]/H+eps);
    for(int c=threadIdx.x;c<H;c+=blockDim.x)out[off+c]=__float2bfloat16_rn(__bfloat162float(residual[off+c])*inv*__bfloat162float(gain[c]));
}
__global__ void draft_swiglu_kernel(const bf16* x,bf16* y,int rows,int width) {
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=size_t(rows)*width)return;
    size_t row=i/width, col=i%width;
    float gate=__bfloat162float(x[row*2*width+col]);
    float activation=__bfloat162float(__float2bfloat16_rn(gate/(1.f+expf(-gate))));
    y[i]=__float2bfloat16_rn(activation*__bfloat162float(x[row*2*width+width+col]));
}
__global__ void conv_kernel(const bf16* x,bf16* y,const bf16* base,const bf16* delta,int side,int rows) {
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=size_t(rows)*H)return;
    int row=i/H,c=i%H,g=c/16;
    float a=__bfloat162float(base[(side*2)*H+c])+__bfloat162float(delta[row*DELTA+side*2*GROUPS+g]);
    float v=a*__bfloat162float(x[i]);
    if(row%16) {
        float b=__bfloat162float(base[(side*2+1)*H+c])+__bfloat162float(delta[row*DELTA+side*2*GROUPS+GROUPS+g]);
        v+=b*__bfloat162float(x[i-H]);
    }
    y[i]=__float2bfloat16_rn(v);
}
// One CTA per head. Normalize to BF16, then follow the reference's BF16 RoPE operations.
__global__ void head_rope_kernel(const bf16* src,bf16* dst,const bf16* gain,int stride,int offset,
                                 int heads,int rows,const DFlash2DraftRequest* req,int start,int ingest,const int32_t* positions=nullptr) {
    int row=blockIdx.x/heads, head=blockIdx.x%heads, d=threadIdx.x;
    if(row>=rows||d>=128)return;
    __shared__ float sum[128]; __shared__ bf16 v[128];
    float x=__bfloat162float(src[size_t(row)*stride+offset+head*128+d]);
    sum[d]=x*x; __syncthreads();
    for(int n=64;n;n>>=1){if(d<n)sum[d]+=sum[d+n];__syncthreads();}
    v[d]=__float2bfloat16_rn(x*rsqrtf(sum[0]/128.f+1e-5f)*__bfloat162float(gain[d]));
    __syncthreads();
    int p=positions?positions[row]:(ingest?start+row:req[row/16].start_pos+row%16);
    float f=float(p)*powf(500000.f,-float(2*(d%64))/128.f);
    float c=__bfloat162float(__float2bfloat16_rn(cosf(f)));
    float s=__bfloat162float(__float2bfloat16_rn(sinf(f)));
    float a=__bfloat162float(__float2bfloat16_rn(__bfloat162float(v[d])*c));
    float b=__bfloat162float(__float2bfloat16_rn(__bfloat162float(v[(d+64)%128])*s*(d<64?-1.f:1.f)));
    dst[(size_t(row)*heads+head)*128+d]=__float2bfloat16_rn(a+b);
}
__global__ void store_context_kernel(const bf16* k,const bf16* kv,__half* ring,int slot,int layer,int start,int rows,int kd) {
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=size_t(rows)*kd)return;
    int row=i/kd, d=i%kd, pos=(start+row)%RING;
    size_t base=((size_t(slot)*5+layer)*2)*RING*kd+size_t(pos)*kd+d;
    ring[base]=__float2half(__bfloat162float(k[i]));
    ring[base+size_t(RING)*kd]=__float2half(__bfloat162float(kv[size_t(row)*2*kd+kd+d]));
}
__global__ void gather_capture_feats_kernel(const bf16* src,bf16* dst,const int32_t* rows) {
 auto* d=reinterpret_cast<uint4*>(dst)+size_t(blockIdx.x)*(5*H/8);
 auto* s=reinterpret_cast<const uint4*>(src)+size_t(rows[blockIdx.x])*(5*H/8);
 for(int i=threadIdx.x;i<5*H/8;i+=blockDim.x)d[i]=s[i];
}
__global__ void store_context_batch_kernel(const bf16* k,const bf16* kv,__half* ring,const int32_t* slots,const int32_t* positions,int layer,int rows,int kd) {
 size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=size_t(rows)*kd)return;
 int row=i/kd,d=i%kd,pos=positions[row]%RING;
 size_t base=((size_t(slots[row])*5+layer)*2)*RING*kd+size_t(pos)*kd+d;
 ring[base]=__float2half(__bfloat162float(k[i]));
 ring[base+size_t(RING)*kd]=__float2half(__bfloat162float(kv[size_t(row)*2*kd+kd+d]));
}
__global__ void block_v_kernel(const bf16* qkv,__half* out,int rows,int qd,int kd) {
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<size_t(rows)*kd)out[i]=__float2half(__bfloat162float(qkv[(i/kd)*(qd+2*kd)+qd+kd+i%kd]));
}
__global__ void bf16_to_half_kernel(const bf16* x,__half* y,size_t n){size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n)y[i]=__float2half(__bfloat162float(x[i]));}
__global__ void attention_kernel(const bf16* q,const __half* bk,const __half* bv,const __half* ring,
                                 bf16* out,const DFlash2DraftRequest* req,int layer,int qh,int kh) {
    int b=blockIdx.x/16, row=blockIdx.x%16, h=blockIdx.y, lane=threadIdx.x;
    int kd=kh*128, qd=qh*128, kvh=h/4, nctx=min(req[b].ctx_len,WINDOW), start=req[b].ctx_len-nctx;
    int count=nctx+16;
    __shared__ float scores[WINDOW+16];
    float x[4];
    #pragma unroll
    for(int z=0;z<4;++z)x[z]=__bfloat162float(q[(size_t(b)*16+row)*qd+h*128+lane+32*z]);
    size_t rb=((size_t(req[b].slot)*5+layer)*2)*RING*kd;
    for(int j=0;j<count;++j) {
        size_t base=j<nctx?rb+size_t((start+j)%RING)*kd+kvh*128:(size_t(b)*16+j-nctx)*kd+kvh*128;
        const __half* keys=j<nctx?ring:bk;float sum=0;
        #pragma unroll
        for(int z=0;z<4;++z)sum+=x[z]*__half2float(keys[base+lane+32*z]);
        for(int z=16;z;z>>=1)sum+=__shfl_down_sync(0xffffffff,sum,z);
        if(!lane)scores[j]=sum*0.08838834764831845f;
    }
    __syncwarp();float mx=-CUDART_INF_F;
    for(int j=lane;j<count;j+=32)mx=fmaxf(mx,scores[j]);
    for(int z=16;z;z>>=1)mx=fmaxf(mx,__shfl_down_sync(0xffffffff,mx,z));
    mx=__shfl_sync(0xffffffff,mx,0);float sm=0;
    for(int j=lane;j<count;j+=32){float v=expf(scores[j]-mx);scores[j]=v;sm+=v;}
    for(int z=16;z;z>>=1)sm+=__shfl_down_sync(0xffffffff,sm,z);
    sm=__shfl_sync(0xffffffff,sm,0);
    for(int j=lane;j<count;j+=32)scores[j]=__bfloat162float(__float2bfloat16_rn(scores[j]/sm));
    __syncwarp();float acc[4]={0,0,0,0};
    for(int j=0;j<count;++j){size_t base=j<nctx?rb+size_t(RING)*kd+size_t((start+j)%RING)*kd+kvh*128:(size_t(b)*16+j-nctx)*kd+kvh*128;
        const __half* values=j<nctx?ring:bv;float p=scores[j];
        #pragma unroll
        for(int z=0;z<4;++z)acc[z]+=p*__half2float(values[base+lane+32*z]);}
    #pragma unroll
    for(int z=0;z<4;++z)out[(size_t(b)*16+row)*qd+h*128+lane+32*z]=__float2bfloat16_rn(acc[z]);
}
__global__ void make_ids_kernel(const DFlash2DraftRequest* r,int32_t* ids,int rows){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<rows)ids[i]=(i%16)?201818:r[i/16].anchor_id;}
__global__ void extract_kernel(const bf16* x,bf16* y,int rows){size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<size_t(rows)*H){size_t r=i/H;y[i]=x[(r/15*16+r%15+1)*H+i%H];}}
__device__ __forceinline__ bool df_better(float a, int ai, float b, int bi) {
    return ai >= 0 && (bi < 0 || a > b || (a == b && ai < bi));
}
// Single-pass top-16 per row, padded to 64 slots with (-INF, -1) for launch_top64_reduce_2gpu.
__global__ void top64_kernel(const bf16* logits, float* vals, int32_t* ids, int vocab, int start) {
    int row = blockIdx.x, t = threadIdx.x;
    __shared__ float sv[256];
    __shared__ int si[256], owner[256];
    float lv[16];
    int li[16];
    int count = 0, head = 0;
    const bf16* src = logits + size_t(row) * vocab;
    for (int i = t; i < vocab; i += 256) {
        float v = __bfloat162float(src[i]);
        int id = start + i;
        if (isnan(v)) continue;
        if (count == 16 && !df_better(v, id, lv[15], li[15])) continue;
        int at = count;
        while (at > 0 && df_better(v, id, lv[at - 1], li[at - 1])) --at;
        int end = min(count, 15);
        for (int k = end; k > at; --k) { lv[k] = lv[k - 1]; li[k] = li[k - 1]; }
        lv[at] = v; li[at] = id;
        if (count < 16) ++count;
    }
    for (int k = 0; k < 16; ++k) {
        sv[t] = (head < count) ? lv[head] : -CUDART_INF_F;
        si[t] = (head < count) ? li[head] : -1;
        owner[t] = t;
        __syncthreads();
        for (int d = 128; d > 0; d >>= 1) {
            if (t < d && df_better(sv[t + d], si[t + d], sv[t], si[t])) {
                sv[t] = sv[t + d]; si[t] = si[t + d]; owner[t] = owner[t + d];
            }
            __syncthreads();
        }
        if (t == 0) { vals[row * 64 + k] = sv[0]; ids[row * 64 + k] = si[0]; }
        if (si[0] >= 0 && owner[0] == t) ++head;
        __syncthreads();
    }
    if (t >= 16 && t < 64) {
        vals[row * 64 + t] = -CUDART_INF_F;
        ids[row * 64 + t] = -1;
    }
}
__global__ void selector_kernel(const bf16* hp,const bf16* pred,const bf16* succ,const float* vals,const int32_t* ids,
                                const DFlash2DraftRequest* req,int32_t* out,float* prob,int32_t* out_cands,float* out_cand_q) {
    int b=blockIdx.x,t=threadIdx.x;__shared__ float sums[16][256], scores[16];__shared__ int chosen;
    if(t==0)chosen=req[b].anchor_id;__syncthreads();
    for(int e=0;e<req[b].n_draft;++e){int row=b*15+e;
        for(int c=0;c<16;++c){int id=ids[row*64+c];sums[c][t]=__bfloat162float(pred[size_t(chosen)*256+t])*__bfloat162float(hp[row*256+t])*__bfloat162float(succ[size_t(id)*256+t]);}
        __syncthreads();for(int z=128;z;z>>=1){if(t<z)for(int c=0;c<16;++c)sums[c][t]+=sums[c][t+z];__syncthreads();}
        if(t<16)scores[t]=vals[row*64+t]+sums[t][0];__syncthreads();
        if(!t){int pick=0;float p=1.f;
          if(req[b].temperature<=0){
            for(int c=1;c<16;++c)if(scores[c]>scores[pick])pick=c;
            for(int c=0;c<16;++c){out_cands[row*16+c]=ids[row*64+c];out_cand_q[row*16+c]=(c==pick)?1.f:0.f;}
          } else {
            float m=-CUDART_INF_F;for(int c=0;c<16;++c)m=fmaxf(m,scores[c]/req[b].temperature);
            float z=0;for(int c=0;c<16;++c){scores[c]=expf(scores[c]/req[b].temperature-m);z+=scores[c];}
            double u=rng_u01(req[b].seed,uint64_t(req[b].start_pos+e),0xDF1A5202ULL)*z;
            float acc=0;pick=15;for(int c=0;c<16;++c){acc+=scores[c];if(u<acc){pick=c;break;}}
            float inv_z=1.f/z;p=scores[pick]*inv_z;
            for(int c=0;c<16;++c){out_cands[row*16+c]=ids[row*64+c];out_cand_q[row*16+c]=scores[c]*inv_z;}
          }
          chosen=ids[row*64+pick];out[b*15+e]=chosen;prob[b*15+e]=p;}
        __syncthreads();
    }
}
}

struct DFlash2Worker::Impl {
    struct Layer {
        bf16 *in=nullptr,*post=nullptr,*qn=nullptr,*kn=nullptr,*ab=nullptr,*ak=nullptr,*mb=nullptr,*mk=nullptr;
        Nvfp4Matrix qkv,kv,o,gu,down;
    };
    DeviceArena arena;
    int dev=0,max_batch=0,tp=0,rank=0,qd=0,kd=0,li=0,vstart=0,lv=0;
    cudaStream_t stream=nullptr; CublasLtRunner* blas=nullptr;
    Nvfp4Matrix fc; Layer layer[5];
    bf16 *hn=nullptr,*fn=nullptr,*hp=nullptr,*pred=nullptr,*succ=nullptr;
    __half *ring=nullptr,*bk=nullptr,*bv=nullptr;
    bf16 *ctx=nullptr,*ctxkv=nullptr,*ctxk=nullptr,*ing_feats=nullptr;
    int32_t *ing_src=nullptr,*ing_slot=nullptr,*ing_pos=nullptr;
    bf16 *x=nullptr,*res=nullptr,*tmp=nullptr,*delta=nullptr,*qkv=nullptr,*q=nullptr,*k=nullptr,*att=nullptr,*gu=nullptr,*mid=nullptr,*slots=nullptr,*logits=nullptr,*hproj=nullptr;
    int32_t *ids=nullptr,*outids=nullptr,*localids=nullptr,*globalids=nullptr,*outcands=nullptr;
    float *outprob=nullptr,*localvals=nullptr,*globalvals=nullptr,*outcandq=nullptr;
    DFlash2DraftRequest* req=nullptr;
    std::vector<int> ctx_len;
};

namespace {
struct Part {std::string p;int first,count;};
struct Layout {
    DeviceArena* a; size_t n=0; bool loading; const ShardedSafetensors* st;
    template<class T>T* alloc(size_t count) {n=align_up(n);size_t off=n;n+=count*sizeof(T);return loading?reinterpret_cast<T*>(a->base+off):nullptr;}
    bf16* tensor(const std::string& name,size_t count) {
        bf16* d=alloc<bf16>(count);if(loading){const auto& t=st->info(name);if(t.dtype!="BF16"||size_t(t.numel())!=count)throw std::runtime_error(name+": invalid BF16 tensor");CUDA_CHECK(cudaMemcpy(d,t.ptr,count*2,cudaMemcpyHostToDevice));}return d;
    }
    Nvfp4Matrix matrix(const std::vector<Part>& parts,int Kfull,int k0,int klen) {
        Nvfp4Matrix m;for(auto& p:parts)m.N+=p.count;m.K=klen;m.num_segments=int(parts.size());
        m.weight=alloc<uint8_t>(size_t(m.N)*klen/2);m.scale=alloc<uint8_t>(size_t(m.N)*klen/16);
        int row=0;
        for(size_t i=0;i<parts.size();++i){const auto& p=parts[i];row+=p.count;m.seg_ends[i]=row;
            if(loading){const auto& w=st->info(p.p+".weight");const auto& s=st->info(p.p+".weight_scale");
                if(w.dtype!="U8"||w.shape.size()!=2||w.shape[1]!=Kfull/2||s.dtype!="F8_E4M3"||s.shape.size()!=2||s.shape[0]!=w.shape[0]||s.shape[1]!=Kfull/16||p.first<0||p.count<=0||p.first+p.count>w.shape[0]||k0<0||k0+klen>Kfull||k0%16||klen%16)throw std::runtime_error(p.p+": invalid NVFP4 shape or shard");
                int dest=row-p.count;
                CUDA_CHECK(cudaMemcpy2D(m.weight+size_t(dest)*klen/2,klen/2,w.ptr+size_t(p.first)*Kfull/2+k0/2,Kfull/2,klen/2,p.count,cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy2D(m.scale+size_t(dest)*klen/16,klen/16,s.ptr+size_t(p.first)*Kfull/16+k0/16,Kfull/16,klen/16,p.count,cudaMemcpyHostToDevice));
                m.seg_scale2[i]=st->read_f32_scalar(p.p+".weight_scale_2");
            }
        }
        return m;
    }
};
}

DFlash2Worker::DFlash2Worker()=default;
DFlash2Worker::~DFlash2Worker(){destroy();}
size_t DFlash2Worker::total_bytes() const{return impl_?impl_->arena.capacity:0;}
void DFlash2Worker::destroy(){if(impl_){impl_->arena.destroy();delete impl_;impl_=nullptr;}}
void DFlash2Worker::init(const std::string& dir,const GlimmerConfig& target,const RankShard& shard,int dev,int max_batch,cudaStream_t stream,CublasLtRunner* blas,bool verbose) {
    destroy();config_=DFlash2Config::load(dir);
    if(!blas||max_batch<=0||target.hidden_size!=H||target.vocab_size!=config_.vocab_size||target.intermediate_size!=config_.intermediate_size||shard.tp_size<1||shard.tp_size>2||shard.rank<0||shard.rank>=shard.tp_size||shard.local_inter<=0||shard.inter_start<0||shard.inter_start+shard.local_inter>config_.intermediate_size||shard.local_vocab<64||shard.vocab_start<0||shard.vocab_start+shard.local_vocab>config_.vocab_size)throw std::invalid_argument("DFlash2Worker: invalid target or shard");
    impl_=new Impl;auto& w=*impl_;w.dev=dev;w.max_batch=max_batch;w.tp=shard.tp_size;w.rank=shard.rank;w.qd=4096/w.tp;w.kd=1024/w.tp;w.li=shard.local_inter;w.vstart=shard.vocab_start;w.lv=shard.local_vocab;w.stream=stream;w.blas=blas;w.ctx_len.assign(max_batch,0);
    try {
      CUDA_CHECK(cudaSetDevice(dev));ShardedSafetensors st(dir);
      auto layout=[&](bool load){Layout a{&w.arena,0,load,&st};
        w.fc=a.matrix({{"fc",0,H}},5*H,0,5*H);
        w.hn=a.tensor("hidden_norm.weight",H);w.fn=a.tensor("norm.weight",H);
        w.hp=a.tensor("candidate_selector.hidden_projection.weight",size_t(256)*H);
        w.pred=a.tensor("candidate_selector.predecessor_codebook",size_t(config_.vocab_size)*256);
        w.succ=a.tensor("candidate_selector.successor_codebook",size_t(config_.vocab_size)*256);
        for(int i=0;i<5;++i){auto& l=w.layer[i];std::string p="layers."+std::to_string(i)+".";
            l.in=a.tensor(p+"input_layernorm.weight",H);l.post=a.tensor(p+"post_attention_layernorm.weight",H);
            l.qn=a.tensor(p+"self_attn.q_norm.weight",128);l.kn=a.tensor(p+"self_attn.k_norm.weight",128);
            l.ab=a.tensor(p+"attention_conv.base_kernel",4*H);l.ak=a.tensor(p+"attention_conv.kernel_projection.weight",size_t(DELTA)*H);
            l.mb=a.tensor(p+"mlp_conv.base_kernel",4*H);l.mk=a.tensor(p+"mlp_conv.kernel_projection.weight",size_t(DELTA)*H);
            std::string x=p+"self_attn.";int q0=w.rank*w.qd,k0=w.rank*w.kd;
            l.qkv=a.matrix({{x+"q_proj",q0,w.qd},{x+"k_proj",k0,w.kd},{x+"v_proj",k0,w.kd}},H,0,H);
            l.kv=l.qkv;l.kv.N=2*w.kd;l.kv.num_segments=2;l.kv.seg_ends[0]=w.kd;l.kv.seg_ends[1]=2*w.kd;l.kv.seg_scale2[0]=l.qkv.seg_scale2[1];l.kv.seg_scale2[1]=l.qkv.seg_scale2[2];
            if(load){l.kv.weight=l.qkv.weight+size_t(w.qd)*H/2;l.kv.scale=l.qkv.scale+size_t(w.qd)*H/16;}
            l.o=a.matrix({{x+"o_proj",0,H}},4096,q0,w.qd);
            x=p+"mlp.";l.gu=a.matrix({{x+"gate_proj",shard.inter_start,w.li},{x+"up_proj",shard.inter_start,w.li}},H,0,H);
            l.down=a.matrix({{x+"down_proj",0,H}},config_.intermediate_size,shard.inter_start,w.li);
        }
        size_t n=size_t(max_batch)*16, nr=size_t(max_batch)*15;
        w.ring=a.alloc<__half>(size_t(max_batch)*5*2*RING*w.kd);
        w.ing_src=a.alloc<int32_t>(WINDOW);w.ing_slot=a.alloc<int32_t>(WINDOW);w.ing_pos=a.alloc<int32_t>(WINDOW);
        w.ing_feats=a.alloc<bf16>(size_t(256)*5*H);
        w.ctx=a.alloc<bf16>(size_t(WINDOW)*H);w.ctxkv=a.alloc<bf16>(size_t(WINDOW)*2*w.kd);w.ctxk=a.alloc<bf16>(size_t(WINDOW)*w.kd);
        w.x=a.alloc<bf16>(n*H);w.res=a.alloc<bf16>(n*H);w.tmp=a.alloc<bf16>(n*H);w.delta=a.alloc<bf16>(n*DELTA);
        w.qkv=a.alloc<bf16>(n*(w.qd+2*w.kd));w.q=a.alloc<bf16>(n*w.qd);w.k=a.alloc<bf16>(n*w.kd);
        w.bk=a.alloc<__half>(n*w.kd);w.bv=a.alloc<__half>(n*w.kd);w.att=a.alloc<bf16>(n*w.qd);
        w.gu=a.alloc<bf16>(n*2*w.li);w.mid=a.alloc<bf16>(n*w.li);w.slots=a.alloc<bf16>(nr*H);
        w.logits=a.alloc<bf16>(nr*w.lv);w.hproj=a.alloc<bf16>(nr*256);
        w.ids=a.alloc<int32_t>(n);w.req=a.alloc<DFlash2DraftRequest>(max_batch);
        w.outids=a.alloc<int32_t>(nr);w.outprob=a.alloc<float>(nr);
        w.outcands=a.alloc<int32_t>(nr*16);w.outcandq=a.alloc<float>(nr*16);
        w.localids=a.alloc<int32_t>(nr*64);w.globalids=a.alloc<int32_t>(nr*64);
        w.localvals=a.alloc<float>(nr*64);w.globalvals=a.alloc<float>(nr*64);
        return a.n;
      };
      size_t bytes=layout(false);w.arena.init(dev,bytes);layout(true);w.arena.offset=bytes;
      if(verbose)std::fprintf(stderr,"[dflash2] rank %d dev %d allocated %zu bytes\n",w.rank,w.dev,bytes);
    }catch(...){destroy();throw;}
}

void DFlash2Worker::ingest_context(int slot,const bf16* feats,int start,int T,bf16* scratch,size_t scratch_n) {
    if(!impl_)throw std::runtime_error("DFlash2Worker: not initialized");auto& w=*impl_;
    if(slot<0||slot>=w.max_batch||start<0||T<0||(T&&!feats)||start>INT_MAX-T)throw std::invalid_argument("DFlash2Worker: invalid context");
    CUDA_CHECK(cudaSetDevice(w.dev));if(w.blas->stream!=w.stream){w.blas->stream=w.stream;CUBLAS_CHECK(cublasSetStream(w.blas->handle,w.stream));}
    int skip=std::max(0,T-WINDOW), n=T-skip, pos=start+skip;
    if(n>16 && (!scratch || scratch_n<size_t(16)*5*H))throw std::invalid_argument("DFlash2Worker: insufficient ingestion dequant scratch");
    if(n){
        launch_nvfp4_linear(w.fc,feats+size_t(skip)*5*H,w.ctx,n,scratch,scratch_n,*w.blas,w.stream);
        launch_rmsnorm(w.ctx,w.hn,w.ctx,n,H,config_.rms_norm_eps,false,w.stream);
        for(int l=0;l<5;++l){auto& a=w.layer[l];
            launch_nvfp4_linear(a.kv,w.ctx,w.ctxkv,n,scratch,scratch_n,*w.blas,w.stream);
            head_rope_kernel<<<n*(w.kd/128),128,0,w.stream>>>(w.ctxkv,w.ctxk,a.kn,2*w.kd,0,w.kd/128,n,nullptr,pos,1);
            size_t count=size_t(n)*w.kd;store_context_kernel<<<(count+255)/256,256,0,w.stream>>>(w.ctxk,w.ctxkv,w.ring,slot,l,pos,n,w.kd);
        }
        CUDA_CHECK_LAUNCH();
    }
    w.ctx_len[slot]=start+T;
}
__half* DFlash2Worker::ring_ptr() const { return impl_?impl_->ring:nullptr; }
int DFlash2Worker::local_kv_heads() const { return impl_?impl_->kd/128:0; }
void DFlash2Worker::set_ctx_len(int slot,int len) {
 if(!impl_ || slot<0 || slot>=impl_->max_batch || len<0) throw std::invalid_argument("DFlash2Worker: invalid context length");
 impl_->ctx_len[slot]=len;
}
void DFlash2Worker::ingest_context_batch(const std::vector<DFlash2IngestItem>& items,const bf16* feats,bf16* scratch,size_t scratch_n) {
 if(!impl_)throw std::runtime_error("DFlash2Worker: not initialized");auto& w=*impl_;
 size_t total=0;for(const auto& x:items){
  if(x.slot<0||x.slot>=w.max_batch||x.start_pos<0||x.count<0||x.src_row_offset<0||x.start_pos>INT_MAX-x.count||x.src_row_offset>INT_MAX-x.count)throw std::invalid_argument("DFlash2Worker: invalid batch context");
  total+=std::min(x.count,WINDOW);
 }
 if(total && !feats)throw std::invalid_argument("DFlash2Worker: missing features");
 if(total>WINDOW){for(const auto& x:items)ingest_context(x.slot,feats+size_t(x.src_row_offset)*5*H,x.start_pos,x.count,scratch,scratch_n);return;}
 if(total>16 && (!scratch||scratch_n<size_t(16)*5*H))throw std::invalid_argument("DFlash2Worker: insufficient ingestion dequant scratch");
 std::vector<int32_t> src,slots,pos;src.reserve(total);slots.reserve(total);pos.reserve(total);
 for(const auto& x:items){int skip=std::max(0,x.count-WINDOW);for(int j=skip;j<x.count;++j){src.push_back(x.src_row_offset+j);slots.push_back(x.slot);pos.push_back(x.start_pos+j);}}
 CUDA_CHECK(cudaSetDevice(w.dev));if(w.blas->stream!=w.stream){w.blas->stream=w.stream;CUBLAS_CHECK(cublasSetStream(w.blas->handle,w.stream));}
 for(size_t off=0;off<total;off+=256){int n=int(std::min(size_t(256),total-off));
  CUDA_CHECK(cudaMemcpyAsync(w.ing_src,src.data()+off,n*sizeof(int32_t),cudaMemcpyHostToDevice,w.stream));
  CUDA_CHECK(cudaMemcpyAsync(w.ing_slot,slots.data()+off,n*sizeof(int32_t),cudaMemcpyHostToDevice,w.stream));
  CUDA_CHECK(cudaMemcpyAsync(w.ing_pos,pos.data()+off,n*sizeof(int32_t),cudaMemcpyHostToDevice,w.stream));
  gather_capture_feats_kernel<<<n,256,0,w.stream>>>(feats,w.ing_feats,w.ing_src);
  launch_nvfp4_linear(w.fc,w.ing_feats,w.ctx,n,scratch,scratch_n,*w.blas,w.stream);
  launch_rmsnorm(w.ctx,w.hn,w.ctx,n,H,config_.rms_norm_eps,false,w.stream);
  for(int l=0;l<5;++l){auto& a=w.layer[l];
   launch_nvfp4_linear(a.kv,w.ctx,w.ctxkv,n,scratch,scratch_n,*w.blas,w.stream);
   head_rope_kernel<<<n*(w.kd/128),128,0,w.stream>>>(w.ctxkv,w.ctxk,a.kn,2*w.kd,0,w.kd/128,n,nullptr,0,1,w.ing_pos);
   size_t count=size_t(n)*w.kd;store_context_batch_kernel<<<(count+255)/256,256,0,w.stream>>>(w.ctxk,w.ctxkv,w.ring,w.ing_slot,w.ing_pos,l,n,w.kd);
  }
 }
 if(total){CUDA_CHECK_LAUNCH();CUDA_CHECK(cudaStreamSynchronize(w.stream));}
 for(const auto& x:items)w.ctx_len[x.slot]=x.start_pos+x.count;
}
void DFlash2Worker::draft_batch(const std::vector<DFlash2DraftRequest>& reqs,const Nvfp4Matrix& embed,const Nvfp4Matrix& lm,bf16* scratch,size_t scratch_n,DualGpuComm* comm,std::vector<DFlash2DraftResult>& results) {
    if(!impl_)throw std::runtime_error("DFlash2Worker: not initialized");auto& w=*impl_;
    int B=int(reqs.size());if(B>w.max_batch)throw std::invalid_argument("DFlash2Worker: batch too large");
    if(embed.K!=H||embed.N!=config_.vocab_size||lm.K!=H||lm.N!=w.lv||(w.tp==2&&!comm))throw std::invalid_argument("DFlash2Worker: invalid target matrices or communicator");
    for(const auto& r:reqs)if(r.slot<0||r.slot>=w.max_batch||r.anchor_id<0||r.anchor_id>=config_.vocab_size||r.start_pos<0||r.start_pos>INT_MAX-15||r.ctx_len<0||r.ctx_len>w.ctx_len[r.slot]||r.n_draft<0||r.n_draft>15)throw std::invalid_argument("DFlash2Worker: invalid request");
    results.assign(B,{});if(!B)return;
    if(B>1 && (!scratch || scratch_n<size_t(16)*std::max(H,w.li)))throw std::invalid_argument("DFlash2Worker: insufficient draft dequant scratch");
    CUDA_CHECK(cudaSetDevice(w.dev));if(w.blas->stream!=w.stream){w.blas->stream=w.stream;CUBLAS_CHECK(cublasSetStream(w.blas->handle,w.stream));}
    int N=B*16, S=B*15, qh=w.qd/128, kh=w.kd/128;
    CUDA_CHECK(cudaMemcpyAsync(w.req,reqs.data(),sizeof(DFlash2DraftRequest)*B,cudaMemcpyHostToDevice,w.stream));
    make_ids_kernel<<<(N+255)/256,256,0,w.stream>>>(w.req,w.ids,N);
    launch_nvfp4_embed(embed,w.ids,w.x,N,false,config_.rms_norm_eps,w.stream);
    CUDA_CHECK(cudaMemcpyAsync(w.res,w.x,size_t(N)*H*sizeof(bf16),cudaMemcpyDeviceToDevice,w.stream));
    for(int l=0;l<5;++l){auto& a=w.layer[l];size_t nh=size_t(N)*H;
        if(l) add_norm_kernel<<<N,256,0,w.stream>>>(w.x,w.res,a.in,w.x,H,config_.rms_norm_eps);
        else launch_rmsnorm(w.res,a.in,w.x,N,H,config_.rms_norm_eps,false,w.stream);
        w.blas->gemm_bf16_nt(N,DELTA,H,w.x,H,a.ak,H,w.delta,DELTA);
        conv_kernel<<<(nh+255)/256,256,0,w.stream>>>(w.x,w.tmp,a.ab,w.delta,0,N);
        launch_nvfp4_linear(a.qkv,w.tmp,w.qkv,N,scratch,scratch_n,*w.blas,w.stream);
        head_rope_kernel<<<N*qh,128,0,w.stream>>>(w.qkv,w.q,a.qn,w.qd+2*w.kd,0,qh,N,w.req,0,0);
        head_rope_kernel<<<N*kh,128,0,w.stream>>>(w.qkv,w.k,a.kn,w.qd+2*w.kd,w.qd,kh,N,w.req,0,0);
        size_t nk=size_t(N)*w.kd;
        bf16_to_half_kernel<<<(nk+255)/256,256,0,w.stream>>>(w.k,w.bk,nk);
        block_v_kernel<<<(nk+255)/256,256,0,w.stream>>>(w.qkv,w.bv,N,w.qd,w.kd);
        attention_kernel<<<dim3(N,qh),32,0,w.stream>>>(w.q,w.bk,w.bv,w.ring,w.att,w.req,l,qh,kh);
        launch_nvfp4_linear(a.o,w.att,w.tmp,N,scratch,scratch_n,*w.blas,w.stream);
        if(w.tp==2)launch_allreduce_bf16_2gpu(*comm,w.rank,w.tmp,w.tmp,int(nh),w.stream);
        conv_kernel<<<(nh+255)/256,256,0,w.stream>>>(w.tmp,w.x,a.ab,w.delta,1,N);
        add_norm_kernel<<<N,256,0,w.stream>>>(w.x,w.res,a.post,w.x,H,config_.rms_norm_eps);
        w.blas->gemm_bf16_nt(N,DELTA,H,w.x,H,a.mk,H,w.delta,DELTA);
        conv_kernel<<<(nh+255)/256,256,0,w.stream>>>(w.x,w.tmp,a.mb,w.delta,0,N);
        launch_nvfp4_linear(a.gu,w.tmp,w.gu,N,scratch,scratch_n,*w.blas,w.stream);
        size_t nm=size_t(N)*w.li;
        draft_swiglu_kernel<<<(nm+255)/256,256,0,w.stream>>>(w.gu,w.mid,N,w.li);
        launch_nvfp4_linear(a.down,w.mid,w.tmp,N,scratch,scratch_n,*w.blas,w.stream);
        if(w.tp==2)launch_allreduce_bf16_2gpu(*comm,w.rank,w.tmp,w.tmp,int(nh),w.stream);
        conv_kernel<<<(nh+255)/256,256,0,w.stream>>>(w.tmp,w.x,a.mb,w.delta,1,N);
    }
    add_norm_kernel<<<N,256,0,w.stream>>>(w.x,w.res,w.fn,w.x,H,config_.rms_norm_eps);
    size_t ns=size_t(S)*H;extract_kernel<<<(ns+255)/256,256,0,w.stream>>>(w.x,w.slots,S);
    launch_nvfp4_linear(lm,w.slots,w.logits,S,scratch,scratch_n,*w.blas,w.stream);
    top64_kernel<<<S,256,0,w.stream>>>(w.logits,w.localvals,w.localids,w.lv,w.vstart);
    const float* vals=w.localvals;const int32_t* ids=w.localids;
    if(w.tp==2){launch_top64_reduce_2gpu(*comm,w.rank,w.localvals,w.localids,w.globalvals,w.globalids,S,w.stream);vals=w.globalvals;ids=w.globalids;}
    w.blas->gemm_bf16_nt(S,256,H,w.slots,H,w.hp,H,w.hproj,256);
    selector_kernel<<<B,256,0,w.stream>>>(w.hproj,w.pred,w.succ,vals,ids,w.req,w.outids,w.outprob,w.outcands,w.outcandq);
    CUDA_CHECK_LAUNCH();
    for(int b=0;b<B;++b){results[b].n_draft=reqs[b].n_draft;int n=reqs[b].n_draft;if(n){CUDA_CHECK(cudaMemcpyAsync(results[b].draft_ids,w.outids+b*15,size_t(n)*sizeof(int32_t),cudaMemcpyDeviceToHost,w.stream));CUDA_CHECK(cudaMemcpyAsync(results[b].q_probs,w.outprob+b*15,size_t(n)*sizeof(float),cudaMemcpyDeviceToHost,w.stream));CUDA_CHECK(cudaMemcpyAsync(results[b].cand_ids,w.outcands+b*15*16,size_t(n)*16*sizeof(int32_t),cudaMemcpyDeviceToHost,w.stream));CUDA_CHECK(cudaMemcpyAsync(results[b].cand_q,w.outcandq+b*15*16,size_t(n)*16*sizeof(float),cudaMemcpyDeviceToHost,w.stream));}}
    CUDA_CHECK(cudaStreamSynchronize(w.stream));
}
} // namespace nvb
