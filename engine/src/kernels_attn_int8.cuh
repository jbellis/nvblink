// SM86+ INT4(g32)/INT8 quantized-KV attention path: write, commit, tail copy and the universal INT8
// tensor-core attention kernel. Layout contract: kv_int8_layout.hpp. Routed from kernels_attn.cu
// when AttentionCache::kv_mode == KV_INT4_INT8; the FP16/FP8 kernels are untouched.
//
// Provenance: derived from QEngine (MIT, Copyright (c) 2026 Krzysztof Jagus, f5d940a) attention
// arithmetic (integer widening, per-tile ordered dithering of probabilities) and informed by the
// Glimmer Forge (MIT, Copyright (c) 2026 Glimmer Forge contributors, 7a2ef3f) scheduling notes; see
// third_party/QENGINE_LICENSE and third_party/GLIMMER_FORGE_LICENSE.
#pragma once

#include "kernels_attn.cuh"
#include "kv_int8_layout.hpp"

namespace nvb {

// Returns true if this binary contains a loadable kernel image for the current CUDA device.
bool int8_kv_kernel_image_available();

// QK-norm + RoPE + Q scale + quantized KV write. q may be null when q_heads == 0 (KV-only layer).
void launch_qk_norm_rope_kv_store_int8(
    const bf16* qkvg, uint8_t* q, const int32_t* slots, const int32_t* positions,
    int T, int q_heads, int kv_heads, int layer, bool sliding, float theta, float eps, float q_scale,
    AttentionCache cache, SlidingChunkBuffer chunk, cudaStream_t stream, TreeVerifySpec tree);

// Commits the last min(T, 2080) rows of one chunk segment (rows [row0, row0+T) of the planar chunk
// planes of capacity chunk_rows) to the ring of `slot`. Call only after all attention reads.
void launch_commit_sliding_chunk_int8(
    const uint8_t* chunk_k, const uint8_t* chunk_v, int chunk_rows, int row0,
    uint8_t* local_ring, int slot, int local_layer, int kv_heads, int start_pos, int T, cudaStream_t stream);

void launch_commit_tree_kv_int8(
    const void* tree_k, const void* tree_v, int max_tree_T, const TreeCommitItem* d_items, int num_items,
    AttentionCache cache, cudaStream_t stream);

// Ring <-> compact stage [39, 2, n, H] planar with n = min(len, 2048) chronological rows [len-n, len).
void launch_copy_ring_tail_int8(uint8_t* local_ring, uint8_t* stage, int slot, int len, int kv_heads,
                                bool restore, cudaStream_t stream);

// Bytes of staged INT8 K/V tile storage launch_staged_int8 places at the start of its scratch (kv_heads local heads).
size_t staged_int8_stage_bytes(int kv_heads);

// Returns false without launching when the segment layout or scratch is unsuitable.
// Segments too short to fill the GPU through the staged path (and ineligible ones) run split-KV direct
// attention sized from sm_count. Returns false when no segment is worth staging.
bool launch_staged_int8(const uint8_t* q, bf16* out, const int32_t* slots, const int32_t* positions,
                        int T, int qh, int layer, bool sliding, AttentionCache cache, SlidingChunkBuffer chunk,
                        float* scratch, size_t scratch_bytes, int sm_count, cudaStream_t stream);

// Universal INT8 tensor-core attention partials/output. For splits > 1 writes the 132-float split
// scratch ([m*ln2, L, pad2, O128]); the caller runs the existing attn_merge_kernel.
void launch_attention_int8_kernel(
    const uint8_t* q, bf16* out, const int32_t* slots, const int32_t* positions, int T, int q_heads,
    int layer, bool sliding, AttentionCache cache, SlidingChunkBuffer chunk, int splits, float* scratch,
    cudaStream_t stream, int group_bq, TreeVerifySpec tree, const AttnGroup* groups, int num_groups);

}  // namespace nvb
