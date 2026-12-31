#pragma once

#include "kernels_core.cuh"
#include "target_kv_layout.hpp"

namespace nvb {

// Device arrays slots and positions have one entry per input token.
// block_table is [max_batch, max_blocks_per_slot] containing physical block indices.
// When fp8_kv is true, pools and Q/chunk buffers use the FP8 layouts in target_kv_layout.hpp.
struct AttentionCache {
    __half* global_pool = nullptr;
    __half* local_ring = nullptr;
    const int32_t* block_table = nullptr;
    int max_blocks_per_slot = 0;
    int local_kv_heads = 2;
    bool fp8_kv = false;
    // KvMode (target_kv_layout.hpp): KV_FP16 / KV_FP8 / KV_INT4_INT8. fp8_kv mirrors kv_mode == KV_FP8.
    // For KV_INT4_INT8 the pool/ring/chunk/Q/tree buffers use the byte contract of kv_int8_layout.hpp;
    // q_rows_cap / chunk_rows_cap are the row capacities N of the planar Q and chunk planes.
    int kv_mode = 0;
    int q_rows_cap = 0;
    int chunk_rows_cap = 0;
};

// Optional contiguous scratch for sliding-window prefill chunks so arbitrarily
// large prefill chunks never overwrite needed prior entries in the 2080-slot ring.
static constexpr int kMaxChunkSegs = 8;
struct SlidingChunkSeg { int32_t row0 = 0, len = 0, start_pos = 0, v_blk0 = 0; };
struct AttnGroup { int32_t row0 = 0, count = 0; };
struct GlobalAttnTask { int32_t row0 = 0, count = 0, sp = 0, splits = 1, scratch_base = 0; };
struct GlobalAttnMergeItem { int32_t row = 0, splits = 1, scratch_base = 0; };

struct SlidingChunkBuffer {
    __half* k = nullptr;       // [T, local_kv_heads, 128]
    __half* v = nullptr;       // [T, local_kv_heads, 128]
    int start_pos = 0;         // absolute position of token 0 in chunk
    int num_segs = 0;
    SlidingChunkSeg segs[kMaxChunkSegs] = {};
};

struct TreeVerifySpec {
    bool enabled = false;
    void* tree_k = nullptr;
    void* tree_v = nullptr;
    int max_tree_T = 0;
    int tree_layer = -1;
    const int32_t* prefix_len = nullptr;
    const int32_t* group_base = nullptr;
    const int32_t* group_len = nullptr;
    const uint16_t* tree_mask = nullptr;
};

struct TreeCommitItem {
    int32_t src_row = 0;
    int32_t slot = 0;
    int32_t pos = 0;
};

void launch_qk_norm_rope_kv_store(
    const bf16* qkvg,
    __half* q,
    const int32_t* slots,
    const int32_t* positions,
    int T,
    int q_heads,
    int kv_heads,
    int layer,
    bool sliding,
    float theta,
    float eps,
    float q_scale,
    AttentionCache cache,
    SlidingChunkBuffer chunk,
    cudaStream_t stream,
    TreeVerifySpec tree = {});

void launch_commit_sliding_chunk_to_ring(
    const __half* chunk_k,
    const __half* chunk_v,
    __half* local_ring,
    int slot,
    int local_layer,
    int kv_heads,
    int start_pos,
    int T,
    cudaStream_t stream,
    bool fp8_kv = false);

size_t attention_scratch_elements(int T, int q_heads, int num_splits);

// Merges `splits` partials per (row, head) written by a split-KV attention launch into `out` (T rows).
void launch_attn_merge(const float* scratch, bf16* out, int T, int q_heads, int splits, cudaStream_t stream);

void launch_attention_gqa16(
    const __half* q,
    bf16* out,
    const int32_t* slots,
    const int32_t* positions,
    int T,
    int q_heads,
    int layer,
    bool sliding,
    AttentionCache cache,
    SlidingChunkBuffer chunk,
    int num_splits,
    float* scratch,
    cudaStream_t stream,
    int group_bq = 1,
    TreeVerifySpec tree = {},
    const AttnGroup* groups = nullptr, int num_groups = 0,
    const GlobalAttnTask* prop_tasks = nullptr, int num_prop_tasks = 0,
    const GlobalAttnMergeItem* prop_merge = nullptr, int num_prop_merge = 0);

void launch_commit_tree_kv(
    const void* tree_k,
    const void* tree_v,
    int max_tree_T,
    const TreeCommitItem* d_items,
    int num_items,
    AttentionCache cache,
    cudaStream_t stream);

} // namespace nvb
