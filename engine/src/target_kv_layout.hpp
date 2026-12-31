#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include "kv_int8_layout.hpp"

namespace nvb {
inline constexpr int kNumLayers=52, kNumGlobalLayers=13, kNumLocalLayers=39;
inline constexpr int kHeadDim=128, kSlidingWindow=2048, kLocalRingStride=2080;
inline constexpr int kGlobalBlockTokens=32;
inline constexpr int kDraftNumLayers=5;
static_assert(kKvNumLayers==kNumLayers && kKvNumGlobalLayers==kNumGlobalLayers && kKvNumLocalLayers==kNumLocalLayers && kKvHeadDim==kHeadDim && kKvLocalRingStride==kLocalRingStride && kKvGlobalBlockTokens==kGlobalBlockTokens && kKvTailRows==kSlidingWindow, "INT8 KV layout constants must match the target layout");
constexpr size_t draft_slot_elements(int heads) { return size_t(kDraftNumLayers)*2*kLocalRingStride*heads*kHeadDim; }
constexpr size_t draft_slot_bytes(int heads) { return draft_slot_elements(heads)*sizeof(__half); }
constexpr size_t draft_slot_bytes_fp8(int heads) { return draft_slot_elements(heads); }
constexpr size_t draft_tail_elements(int seq_len,int heads) { return size_t(kDraftNumLayers)*2*std::min(seq_len,kSlidingWindow)*heads*kHeadDim; }
constexpr size_t global_block_elements(int heads) { return size_t(kNumGlobalLayers)*2*kGlobalBlockTokens*heads*kHeadDim; }
constexpr size_t local_slot_elements(int heads) { return size_t(kNumLocalLayers)*2*kLocalRingStride*heads*kHeadDim; }
constexpr size_t global_block_bytes(int heads) { return global_block_elements(heads)*sizeof(__half); }
constexpr size_t local_slot_bytes(int heads) { return local_slot_elements(heads)*sizeof(__half); }
__host__ __device__ constexpr size_t global_block_bytes_fp8(int heads) { return size_t(kNumGlobalLayers)*2*kGlobalBlockTokens*heads*kHeadDim; }
__host__ __device__ constexpr size_t local_slot_bytes_fp8(int heads) { return size_t(kNumLocalLayers)*2*kLocalRingStride*heads*kHeadDim; }
__host__ __device__ __forceinline__ int fp8_v_perm_slot(int k16) {
    return (((k16 & 7) >> 1) << 2) | ((k16 >> 3) << 1) | (k16 & 1);
}
constexpr size_t local_tail_elements(int seq_len, int heads) { return size_t(kNumLocalLayers)*2*std::min(seq_len,kSlidingWindow)*heads*kHeadDim; }
// Snapshot is chronological [layer, K/V, min(seq_len,2048), head, dim].
// Caller owns both device buffers and must keep them alive until stream completes.
inline void copy_local_tail(__half* ring, __half* tail, int slot, int seq_len,
                            int heads, bool restore, cudaStream_t stream) {
    if (slot<0 || seq_len<0 || heads<=0) throw std::invalid_argument("invalid local tail dimensions");
    const int n=std::min(seq_len,kSlidingWindow), start=seq_len-n;
    const size_t row=size_t(heads)*kHeadDim;
    for (int layer=0;layer<kNumLocalLayers;++layer) for(int kv=0;kv<2;++kv) {
        __half* r=ring+((size_t(slot)*kNumLocalLayers+layer)*2+kv)*kLocalRingStride*row;
        __half* t=tail+(size_t(layer)*2+kv)*n*row;
        const int p=start%kLocalRingStride, first=std::min(n,kLocalRingStride-p);
        if (!n) continue;
        cudaError_t e=restore?cudaMemcpyAsync(r+p*row,t,size_t(first)*row*sizeof(__half),cudaMemcpyDeviceToDevice,stream):cudaMemcpyAsync(t,r+p*row,size_t(first)*row*sizeof(__half),cudaMemcpyDeviceToDevice,stream);
        if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
        if(first<n) {
            e=restore?cudaMemcpyAsync(r,t+first*row,size_t(n-first)*row*sizeof(__half),cudaMemcpyDeviceToDevice,stream):cudaMemcpyAsync(t+first*row,r,size_t(n-first)*row*sizeof(__half),cudaMemcpyDeviceToDevice,stream);
            if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
        }
    }
}
inline void snapshot_local_tail(__half* ring,__half* tail,int slot,int len,int heads,cudaStream_t s){copy_local_tail(ring,tail,slot,len,heads,false,s);}
inline void restore_local_tail(__half* ring,__half* tail,int slot,int len,int heads,cudaStream_t s){copy_local_tail(ring,tail,slot,len,heads,true,s);}
}
