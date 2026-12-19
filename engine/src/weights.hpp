#pragma once

#include "config.hpp"
#include "cuda_utils.cuh"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace nvb {

// ModelOpt NVFP4 matrix: W[n, k] = E2M1(nibble) * fp8_e4m3(scale[n, k/16]) * seg_scale2[seg(n)]
// Row-major [N, K]; low nibble = even k, high nibble = odd k.
struct Nvfp4Matrix {
    uint8_t* weight = nullptr;  // [N, K/2] packed E2M1 (lo nibble = even k, hi nibble = odd k)
    uint8_t* scale = nullptr;   // [N, K/16] FP8 E4M3FN
    int N = 0;
    int K = 0;
    int num_segments = 1;
    int seg_ends[4] = {0, 0, 0, 0};            // exclusive end row of each segment (cumulative)
    float seg_scale2[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float input_scale = 0.0f;   // >0 if input_scale present in checkpoint
};

struct LayerWeights {
    __nv_bfloat16* in_norm = nullptr;        // [hidden]
    __nv_bfloat16* post_attn_norm = nullptr; // [hidden]
    __nv_bfloat16* pre_ff_norm = nullptr;    // [hidden]
    __nv_bfloat16* post_ff_norm = nullptr;   // [hidden]
    Nvfp4Matrix qkvg_proj;    // fused [2*local_q_dim + 2*local_kv_dim, hidden], segments: Q, K, V, Gate
    Nvfp4Matrix o_proj;       // [hidden, local_q_dim] (row-parallel along K on TP2)
    Nvfp4Matrix mlp_gate_up;  // fused [2*local_inter, hidden], segments: gate, up
    Nvfp4Matrix mlp_down;     // [hidden, local_inter] (row-parallel along K on TP2)
};

struct GlimmerWeights {
    int device_id = 0;
    DeviceArena arena;
    Nvfp4Matrix embed_tokens;            // [vocab_size, hidden] full table on each rank
    __nv_bfloat16* final_norm = nullptr; // [hidden]
    Nvfp4Matrix lm_head;                 // [local_vocab, hidden] rows [vocab_start, vocab_start+local_vocab)
    std::vector<LayerWeights> layers;    // size 52
    size_t total_bytes = 0;

    void load(const std::string& model_dir, const GlimmerConfig& cfg, const RankShard& shard, int dev);
    void destroy();
};

} // namespace nvb
