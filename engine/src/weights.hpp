#pragma once

#include "config.hpp"
#include "cuda_utils.cuh"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace nvb {

enum class WeightQuant : uint8_t { NVFP4 = 0, INT4_G256 = 1 };

// Row-major [N, K]; low nibble = even k, high nibble = odd k. NVFP4 uses FP8 scales per 16
// elements; INT4_G256 uses FP16 scales and fractional offsets per 256 elements.
struct Nvfp4Matrix {
    uint8_t* weight = nullptr;  // [N, K/2] packed nibbles
    uint8_t* scale = nullptr;   // [N, K/16] FP8 or [N, K/256] raw FP16
    __half* offset = nullptr;   // [N, K/256] FP16 for INT4_G256
    uint8_t* scale_swizzled = nullptr; // [pad128(N), pad4(K/16)] 128x4 swizzled UE4M3 scales for sm_120 cuBLASLt NVFP4
    const __nv_bfloat16* bf16_cache = nullptr; // [N,K], before scale_2
    WeightQuant quant = WeightQuant::NVFP4;
    int N = 0;
    int K = 0;
    int num_segments = 1;
    int seg_ends[4] = {0, 0, 0, 0};            // exclusive end row of each segment (cumulative)
    float seg_scale2[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float input_scale = 0.0f;            // >0 if input_scale present in checkpoint or calibrated
    bool input_scale_fused_only = false; // checkpoint FFN scale: fused paths only, generic paths stay dynamic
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
