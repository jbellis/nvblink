#include "comm.cuh"

#include <stdexcept>
#include <string>

namespace nvb {

namespace {

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* ptr) {
    uint32_t val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ void st_release_sys_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" : : "l"(ptr), "r"(val) : "memory");
}

__global__ void p2p_barrier_kernel(uint32_t* seq, uint32_t* peer_flag,
                                   const uint32_t* local_flag) {
    uint32_t next = ++*seq;
    __threadfence_system();
    st_release_sys_u32(peer_flag, next);
    while (ld_acquire_sys_u32(local_flag) < next) __nanosleep(64);
}

// Per-block push-then-pull 2-GPU AllReduce for BF16 tensors.
// Each block handles a contiguous slice of int4 (8 BF16 elements per int4):
//   1. Push local slice to peer_recv[slot] via coalesced 128-bit posted writes.
//   2. __threadfence_system() + st.release.sys to peer_flags[slot][bid] = seq.
//   3. Spin on local_flags[slot][bid] >= seq (local VRAM read — zero PCIe traffic).
//   4. Read local_in and local_recv[slot], add in FP32, store to out.
__global__ void allreduce_bf16_2gpu_kernel(
    const __nv_bfloat16* __restrict__ local_in,
    __nv_bfloat16* __restrict__ out,
    __nv_bfloat16* __restrict__ peer_recv0,
    __nv_bfloat16* __restrict__ peer_recv1,
    const __nv_bfloat16* __restrict__ local_recv0,
    const __nv_bfloat16* __restrict__ local_recv1,
    uint32_t* __restrict__ peer_flags0,
    uint32_t* __restrict__ peer_flags1,
    const uint32_t* __restrict__ local_flags0,
    const uint32_t* __restrict__ local_flags1,
    uint32_t* __restrict__ seq_counter,
    int num_vec8, bool use_sleep) {

    __shared__ uint32_t s_seq;
    if (threadIdx.x == 0) {
        uint32_t next = seq_counter[blockIdx.x] + 1;
        seq_counter[blockIdx.x] = next;
        s_seq = next;
    }
    __syncthreads();

    const uint32_t seq = s_seq;
    const uint32_t slot = seq & 1u;

    __nv_bfloat16* peer_recv = slot ? peer_recv1 : peer_recv0;
    const __nv_bfloat16* local_recv = slot ? local_recv1 : local_recv0;
    uint32_t* peer_flags = slot ? peer_flags1 : peer_flags0;
    const uint32_t* local_flags = slot ? local_flags1 : local_flags0;

    const int total_chunks = gridDim.x;
    const int chunk_start = (int64_t(num_vec8) * blockIdx.x) / total_chunks;
    const int chunk_end = (int64_t(num_vec8) * (blockIdx.x + 1)) / total_chunks;

    const int4* in_v = reinterpret_cast<const int4*>(local_in);
    int4* peer_v = reinterpret_cast<int4*>(peer_recv);

    // 1. Push local slice to peer via coalesced 128-bit posted writes
    for (int i = chunk_start + threadIdx.x; i < chunk_end; i += blockDim.x) {
        peer_v[i] = in_v[i];
    }
    __threadfence_system();
    __syncthreads();

    // 2. Signal peer's block flag (all threads fenced above)
    if (threadIdx.x == 0) {
        st_release_sys_u32(peer_flags + blockIdx.x, seq);
        // 3. Wait for peer's push into our local_recv[slot]
        while (ld_acquire_sys_u32(local_flags + blockIdx.x) < seq) {
            if (use_sleep) __nanosleep(64);
        }
    }
    __syncthreads();

    // 4. Local read + add + store
    const int4* recv_v = reinterpret_cast<const int4*>(local_recv);
    int4* out_v = reinterpret_cast<int4*>(out);

    for (int i = chunk_start + threadIdx.x; i < chunk_end; i += blockDim.x) {
        int4 a4 = in_v[i];
        int4 b4 = recv_v[i];
        __nv_bfloat162* a2 = reinterpret_cast<__nv_bfloat162*>(&a4);
        __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&b4);
        int4 o4;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&o4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fa = __bfloat1622float2(a2[j]);
            float2 fb = __bfloat1622float2(b2[j]);
            o2[j] = __float22bfloat162_rn(make_float2(fa.x + fb.x, fa.y + fb.y));
        }
        out_v[i] = o4;
    }
}

__global__ void argmax_reduce_2gpu_kernel(
    const float* __restrict__ local_val,
    const int32_t* __restrict__ local_id,
    int32_t* __restrict__ global_id,
    uint64_t* __restrict__ peer_sca0,
    uint64_t* __restrict__ peer_sca1,
    const uint64_t* __restrict__ local_sca0,
    const uint64_t* __restrict__ local_sca1,
    uint32_t* __restrict__ peer_flags0,
    uint32_t* __restrict__ peer_flags1,
    const uint32_t* __restrict__ local_flags0,
    const uint32_t* __restrict__ local_flags1,
    uint32_t* __restrict__ seq_counter,
    int num_tokens, bool use_sleep) {

    constexpr int kFlagSlot = DualGpuComm::kMaxChunks - 1;
    __shared__ uint32_t s_seq;
    if (threadIdx.x == 0) {
        uint32_t next = seq_counter[kFlagSlot] + 1;
        seq_counter[kFlagSlot] = next;
        s_seq = next;
    }
    __syncthreads();
    const uint32_t seq = s_seq;
    const uint32_t slot = seq & 1u;

    uint64_t* peer_sca = slot ? peer_sca1 : peer_sca0;
    const uint64_t* local_sca = slot ? local_sca1 : local_sca0;
    uint32_t* peer_flags = slot ? peer_flags1 : peer_flags0;
    const uint32_t* local_flags = slot ? local_flags1 : local_flags0;

    for (int t = threadIdx.x; t < num_tokens; t += blockDim.x) {
        uint32_t vbits = __float_as_uint(local_val[t]);
        uint32_t idu = static_cast<uint32_t>(local_id[t]);
        peer_sca[t] = (static_cast<uint64_t>(vbits) << 32) | static_cast<uint64_t>(idu);
    }
    __threadfence_system();
    __syncthreads();

    if (threadIdx.x == 0) {
        st_release_sys_u32(peer_flags + kFlagSlot, seq);
        while (ld_acquire_sys_u32(local_flags + kFlagSlot) < seq) { if (use_sleep) __nanosleep(64); }
    }
    __syncthreads();

    for (int t = threadIdx.x; t < num_tokens; t += blockDim.x) {
        float lv = local_val[t];
        int32_t li = local_id[t];
        uint64_t packed = local_sca[t];
        float pv = __uint_as_float(static_cast<uint32_t>(packed >> 32));
        int32_t pi = static_cast<int32_t>(packed & 0xffffffffu);
        if (pv > lv || (pv == lv && pi < li)) {
            global_id[t] = pi;
        } else {
            global_id[t] = li;
        }
    }
}


__device__ uint64_t tree_pack(float x, uint32_t y) { return (uint64_t(__float_as_uint(x))<<32)|y; }

__global__ void top64_reduce_kernel(const float* vals,const int32_t* ids,float* out,int32_t* outid,
    uint64_t* peer0,uint64_t* peer1,const uint64_t* local0,const uint64_t* local1,
    uint32_t* pf0,uint32_t* pf1,const uint32_t* lf0,const uint32_t* lf1,uint32_t* counter,int n,bool use_sleep) {
    constexpr int flag=DualGpuComm::kMaxChunks-1; __shared__ uint32_t seq;
    if (!threadIdx.x) seq=++counter[flag]; __syncthreads();
    auto* peer=(seq&1)?peer1:peer0; const auto* local=(seq&1)?local1:local0;
    auto* pf=(seq&1)?pf1:pf0; const auto* lf=(seq&1)?lf1:lf0;
    for(int i=threadIdx.x;i<n*64;i+=blockDim.x) peer[i]=tree_pack(vals[i],uint32_t(ids[i]));
    __threadfence_system(); __syncthreads();
    if(!threadIdx.x){st_release_sys_u32(pf+flag,seq);while(ld_acquire_sys_u32(lf+flag)<seq){if(use_sleep)__nanosleep(64);}} __syncthreads();
    __shared__ uint64_t sh_rem[64 * 64];
    for (int i=threadIdx.x;i<n*64;i+=blockDim.x) sh_rem[i]=local[i];
    __syncthreads();
    for(int r=threadIdx.x;r<n;r+=blockDim.x) {
        int a=0,b=0;
        for(int k=0;k<64;++k){
            float av=a<64?vals[r*64+a]:-INFINITY; int ai=a<64?ids[r*64+a]:-1;
            uint64_t z=b<64?sh_rem[r*64+b]:0; float bv=b<64?__uint_as_float(uint32_t(z>>32)):-INFINITY; int bi=b<64?int(uint32_t(z)):-1;
            bool take=a<64 && (b>=64 || (ai>=0 && (bi<0 || av>bv || (av==bv && ai<bi))));
            out[r*64+k]=take?av:bv; outid[r*64+k]=take?ai:bi; if(take)++a;else ++b;
        }
    }
    // Both peers must finish reading before either reuses a scalar slot.
    __syncthreads();
    if(!threadIdx.x){
        __threadfence_system();
        st_release_sys_u32(pf+flag,seq+1);
        while(ld_acquire_sys_u32(lf+flag)<seq+1){if(use_sleep)__nanosleep(64);}
        counter[flag]=seq+1;
    }
}

__global__ void top16_reduce_rank0_kernel(const float* vals,const int32_t* ids,float* out,int32_t* outid,
    uint64_t* peer0,uint64_t* peer1,const uint64_t* local0,const uint64_t* local1,
    uint32_t* pf0,uint32_t* pf1,const uint32_t* lf0,const uint32_t* lf1,uint32_t* counter,int n,int rank,bool use_sleep) {
    constexpr int flag=DualGpuComm::kMaxChunks-1;
    __shared__ uint32_t seq;
    __shared__ uint64_t sh_rem[256 * 16];
    if (!threadIdx.x) seq=++counter[flag];
    __syncthreads();
    auto* peer=(seq&1)?peer1:peer0; const auto* local=(seq&1)?local1:local0;
    auto* pf=(seq&1)?pf1:pf0; const auto* lf=(seq&1)?lf1:lf0;
    if (rank == 1) {
        for(int i=threadIdx.x;i<n*16;i+=blockDim.x) {
            int j=(i/16)*64+i%16; peer[i]=tree_pack(vals[j],uint32_t(ids[j]));
        }
        __threadfence_system(); __syncthreads();
        if (!threadIdx.x) {
            st_release_sys_u32(pf+flag,seq);
            while(ld_acquire_sys_u32(lf+flag)<seq+1) { if(use_sleep) __nanosleep(64); }
            counter[flag]=seq+1;
        }
    } else {
        if (!threadIdx.x) while(ld_acquire_sys_u32(lf+flag)<seq) { if(use_sleep) __nanosleep(64); }
        __syncthreads();
        for(int i=threadIdx.x;i<n*16;i+=blockDim.x) sh_rem[i]=local[i];
        __syncthreads();
        for(int r=threadIdx.x;r<n;r+=blockDim.x) {
            int a=0,b=0;
            for(int k=0;k<16;++k) {
                float av=a<16?vals[r*64+a]:-INFINITY; int ai=a<16?ids[r*64+a]:-1;
                uint64_t z=b<16?sh_rem[r*16+b]:0;
                float bv=b<16?__uint_as_float(uint32_t(z>>32)):-INFINITY; int bi=b<16?int(uint32_t(z)):-1;
                bool take=a<16 && (b>=16 || (ai>=0 && (bi<0 || av>bv || (av==bv && ai<bi))));
                out[r*64+k]=take?av:bv; outid[r*64+k]=take?ai:bi; if(take) ++a; else ++b;
            }
            for(int k=16;k<64;++k) { out[r*64+k]=-INFINITY; outid[r*64+k]=-1; }
        }
        __syncthreads();
        if (!threadIdx.x) { __threadfence_system(); st_release_sys_u32(pf+flag,seq+1); counter[flag]=seq+1; }
    }
}

// Streaming read of the whole buffer; per-thread XOR is stored so the loads cannot be eliminated.
__global__ void bw_read_kernel(const uint4* __restrict__ src, size_t n_vec, uint32_t* __restrict__ sink) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0;
    for (; i + 3 * stride < n_vec; i += 4 * stride) {
        const uint4 a = __ldcs(src + i);
        const uint4 b = __ldcs(src + i + stride);
        const uint4 c = __ldcs(src + i + 2 * stride);
        const uint4 d = __ldcs(src + i + 3 * stride);
        acc ^= a.x ^ a.y ^ a.z ^ a.w ^ b.x ^ b.y ^ b.z ^ b.w ^ c.x ^ c.y ^ c.z ^ c.w ^ d.x ^ d.y ^ d.z ^ d.w;
    }
    for (; i < n_vec; i += stride) {
        const uint4 a = __ldcs(src + i);
        acc ^= a.x ^ a.y ^ a.z ^ a.w;
    }
    if (acc == 0x12345678u) sink[0] = acc; // practically never taken
}

} // namespace

void launch_p2p_barrier_2gpu(DualGpuComm& comm, int rank, cudaStream_t stream) {
    p2p_barrier_kernel<<<1, 1, 0, stream>>>(comm.barrier_seq[rank], comm.barrier_flags[1-rank], comm.barrier_flags[rank]);
    CUDA_CHECK(cudaGetLastError());
}

void launch_allreduce_bf16_2gpu(
    const DualGpuComm& comm,
    int rank,
    const __nv_bfloat16* local_in,
    __nv_bfloat16* out,
    int num_elems,
    cudaStream_t stream) {
    if (num_elems <= 0) return;
    if (num_elems % 8 != 0) throw std::runtime_error("allreduce_bf16_2gpu: num_elems must be a multiple of 8");
    if (static_cast<size_t>(num_elems) * sizeof(__nv_bfloat16) > comm.max_bytes) {
        throw std::runtime_error("allreduce_bf16_2gpu: tensor larger than DualGpuComm::max_bytes");
    }
    const int kFixedBlocks = comm.ar_blocks;
    constexpr int kThreads = 256;
    const int peer = 1 - rank;
    const int num_vec8 = num_elems / 8;
    allreduce_bf16_2gpu_kernel<<<kFixedBlocks, kThreads, 0, stream>>>(
        local_in, out,
        comm.recv_buf[peer][0], comm.recv_buf[peer][1],
        comm.recv_buf[rank][0], comm.recv_buf[rank][1],
        comm.recv_flags[peer][0], comm.recv_flags[peer][1],
        comm.recv_flags[rank][0], comm.recv_flags[rank][1],
        comm.dev_seq_counter[rank],
        num_vec8, !comm.p2p_enabled);
    CUDA_CHECK(cudaGetLastError());
}

void launch_argmax_reduce_2gpu(
    const DualGpuComm& comm,
    int rank,
    const float* local_max_val,
    const int32_t* local_max_id,
    int32_t* global_max_id,
    int num_tokens,
    cudaStream_t stream) {
    if (num_tokens <= 0) return;
    if (num_tokens > 4096) throw std::runtime_error("argmax_reduce_2gpu: num_tokens must be <= 4096");
    const int peer = 1 - rank;
    argmax_reduce_2gpu_kernel<<<1, 128, 0, stream>>>(
        local_max_val, local_max_id, global_max_id,
        comm.scalar_buf[peer][0], comm.scalar_buf[peer][1],
        comm.scalar_buf[rank][0], comm.scalar_buf[rank][1],
        comm.recv_flags[peer][0], comm.recv_flags[peer][1],
        comm.recv_flags[rank][0], comm.recv_flags[rank][1],
        comm.dev_seq_counter[rank],
        num_tokens, !comm.p2p_enabled);
    CUDA_CHECK(cudaGetLastError());
}

void launch_top64_reduce_2gpu(const DualGpuComm& c,int rank,const float* v,const int32_t* id,float* out,int32_t* outid,int n,cudaStream_t stream) {
    if (n <= 0) return;
    int p=1-rank;
    for(int base=0;base<n;base+=64){int count=(n-base<64)?n-base:64;
        top64_reduce_kernel<<<1,128,0,stream>>>(v+base*64,id+base*64,out+base*64,outid+base*64,c.scalar_buf[p][0],c.scalar_buf[p][1],c.scalar_buf[rank][0],c.scalar_buf[rank][1],c.recv_flags[p][0],c.recv_flags[p][1],c.recv_flags[rank][0],c.recv_flags[rank][1],c.dev_seq_counter[rank],count,!c.p2p_enabled);
        CUDA_CHECK(cudaGetLastError());
    }
}

void launch_top16_reduce_rank0_2gpu(const DualGpuComm& c,int rank,const float* v,const int32_t* id,float* out,int32_t* outid,int n,cudaStream_t stream) {
    int p=1-rank;
    for(int base=0;base<n;base+=256) {
        int count=(n-base<256)?n-base:256;
        top16_reduce_rank0_kernel<<<1,128,0,stream>>>(v+base*64,id+base*64,out+base*64,outid+base*64,c.scalar_buf[p][0],c.scalar_buf[p][1],c.scalar_buf[rank][0],c.scalar_buf[rank][1],c.recv_flags[p][0],c.recv_flags[p][1],c.recv_flags[rank][0],c.recv_flags[rank][1],c.dev_seq_counter[rank],count,rank,!c.p2p_enabled);
        CUDA_CHECK(cudaGetLastError());
    }
}

float probe_gpu_bandwidth_gbps(int dev) {
    int prev = 0;
    CUDA_CHECK(cudaGetDevice(&prev));
    CUDA_CHECK(cudaSetDevice(dev));
    cudaDeviceProp p{};
    CUDA_CHECK(cudaGetDeviceProperties(&p, dev));

    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    // 1 GiB (well beyond any L2) unless the device is nearly full.
    size_t bytes = std::min<size_t>(1ull << 30, free_b / 4) & ~static_cast<size_t>(4095);
    if (bytes < (64ull << 20)) {
        CUDA_CHECK(cudaSetDevice(prev));
        throw std::runtime_error("probe_gpu_bandwidth_gbps: not enough free device memory");
    }
    uint4* buf = nullptr;
    uint32_t* sink = nullptr;
    CUDA_CHECK(cudaMalloc(&buf, bytes));
    CUDA_CHECK(cudaMalloc(&sink, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(buf, 0x5a, bytes));
    CUDA_CHECK(cudaMemset(sink, 0, sizeof(uint32_t)));

    cudaStream_t s;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    const int blocks = p.multiProcessorCount * 16;
    const size_t n_vec = bytes / sizeof(uint4);
    for (int i = 0; i < 3; ++i) bw_read_kernel<<<blocks, 256, 0, s>>>(buf, n_vec, sink);
    CUDA_CHECK(cudaEventRecord(e0, s));
    constexpr int kIters = 10;
    for (int i = 0; i < kIters; ++i) bw_read_kernel<<<blocks, 256, 0, s>>>(buf, n_vec, sink);
    CUDA_CHECK(cudaEventRecord(e1, s));
    CUDA_CHECK(cudaEventSynchronize(e1));
    CUDA_CHECK(cudaGetLastError());
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaStreamDestroy(s);
    cudaFree(buf);
    cudaFree(sink);
    CUDA_CHECK(cudaSetDevice(prev));
    return static_cast<float>(static_cast<double>(bytes) * kIters / (static_cast<double>(ms) * 1e6));
}

} // namespace nvb
