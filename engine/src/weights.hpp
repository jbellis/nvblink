#pragma once

#include "config.hpp"
#include "cuda_utils.cuh"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace nvb {

enum class WeightQuant : uint8_t { NVFP4 = 0, INT4_G256 = 1 };

// Row-major [N, K]; low nibble = even k, high nibble = odd k. NVFP4 uses FP8 scales per 16
// elements; INT4_G256 uses FP16 scales and fractional offsets per 256 elements.
struct Nvfp4Matrix {
    uint8_t* weight = nullptr;  // [N, K/2] packed nibbles
    uint8_t* scale = nullptr;   // [N, K/16] FP8 or [N, K/256] raw FP16
    __half* offset = nullptr;   // [N, K/256] FP16 for INT4_G256
    bool int4_glu_packed = false; // Each tile pairs eight gate rows with matching up rows.
    bool host_resident = false;   // INT4 rows live in mapped pinned host RAM (read over PCIe by the embed kernel only)
    uint2* int4_so = nullptr; // QEngine [N/16,K/256,8] paired half2(scale, offset)
    uint8_t* scale_swizzled = nullptr; // [pad128(N), pad4(K/16)] 128x4 swizzled UE4M3 scales for sm_120 cuBLASLt NVFP4
    WeightQuant quant = WeightQuant::NVFP4;
    int N = 0;
    int K = 0;
    int num_segments = 1;
    int seg_ends[4] = {0, 0, 0, 0};            // exclusive end row of each segment (cumulative)
    float seg_scale2[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float input_scale = 0.0f;   // >0 if input_scale present in checkpoint
};

// Zero-copy view of the contiguous [K, V] rows [qd .. qd + 2*kd) inside fused qkvg_proj.
inline Nvfp4Matrix slice_qkvg_to_kv(const Nvfp4Matrix& qkvg, int qd, int kd) {
    Nvfp4Matrix kv{};
    kv.quant = qkvg.quant;
    kv.N = 2 * kd;
    kv.K = qkvg.K;
    kv.weight = qkvg.weight + size_t(qd) * (size_t(qkvg.K) >> 1);
    kv.num_segments = 2;
    kv.seg_ends[0] = kd;
    kv.seg_ends[1] = 2 * kd;
    if (qkvg.int4_so) {
        if (qd % 16 || (2 * kd) % 16) throw std::runtime_error("unaligned QEngine slice");
        kv.int4_so = qkvg.int4_so + size_t(qd / 16) * (qkvg.K / 256) * 8;
    } else if (qkvg.quant == WeightQuant::INT4_G256) {
        const size_t s_row = size_t(qkvg.K) / 256;
        kv.scale = qkvg.scale + size_t(qd) * s_row * sizeof(__half);
        kv.offset = qkvg.offset + size_t(qd) * s_row;
    } else {
        kv.scale = qkvg.scale + size_t(qd) * (size_t(qkvg.K) >> 4);
        if (qkvg.scale_swizzled && (qd % 128 == 0) && ((2 * kd) % 128 == 0)) {
            const size_t k_tiles = ((size_t(qkvg.K) >> 4) + 3) >> 2;
            kv.scale_swizzled = qkvg.scale_swizzled + (size_t(qd) >> 7) * k_tiles * 512;
        }
        kv.seg_scale2[0] = qkvg.seg_scale2[1];
        kv.seg_scale2[1] = qkvg.seg_scale2[2];
        kv.input_scale = qkvg.input_scale;
    }
    return kv;
}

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

// One INT4-g256 `embed_tokens` table in mapped, portable pinned host RAM, shared by every rank of a
// replica (693 MB of host RAM instead of 693 MB of VRAM per card). Raw row-major layout:
// weight [N, K/2], scale [N, K/256] FP16, offset [N, K/256] FP16.
struct HostEmbedTable {
    uint8_t* base = nullptr;
    size_t bytes = 0;
    uint8_t* weight = nullptr;
    uint8_t* scale = nullptr;
    uint8_t* offset = nullptr;
    int N = 0, K = 0;
    std::vector<std::pair<int, uint8_t*>> dev_bases;  // per-rank mapped device pointer for each selected ordinal

    HostEmbedTable() = default;
    HostEmbedTable(const HostEmbedTable&) = delete;
    HostEmbedTable& operator=(const HostEmbedTable&) = delete;
    ~HostEmbedTable();

    uint8_t* device_base(int dev) const {
        for (const auto& [d, ptr] : dev_bases) {
            if (d == dev) return ptr;
        }
        return nullptr;
    }

    // Optional optimization: returns null when the checkpoint is not INT4-g256, NVBLINK_DISABLE_HOST_EMBED
    // is set, the hidden width is unsupported by the host embed kernel, devices is empty, or pinned
    // allocation/mapping fails on any selected device (callers then load embed_tokens into VRAM as before).
    // Throws only for malformed INT4 embed_tokens metadata/payloads or device-selection errors.
    // Selects only ordinals in `devices` and leaves the last selected device current.
    static std::unique_ptr<HostEmbedTable> create(const std::string& model_dir, const GlimmerConfig& cfg,
                                                  const std::vector<int>& devices, bool verbose);
};

struct GlimmerWeights {
    int device_id = 0;
    DeviceArena arena;
    Nvfp4Matrix embed_tokens;            // [vocab_size, hidden] full table on each rank
    __nv_bfloat16* final_norm = nullptr; // [hidden]
    Nvfp4Matrix lm_head;                 // [local_vocab, hidden] rows [vocab_start, vocab_start+local_vocab)
    std::vector<LayerWeights> layers;    // size 52
    size_t total_bytes = 0;

    void load(const std::string& model_dir, const GlimmerConfig& cfg, const RankShard& shard, int dev,
              const HostEmbedTable* host_embed = nullptr);
    void destroy();
};

} // namespace nvb
