#pragma once

#include "config.hpp"
#include "kernels_core.cuh"
#include "weights.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace nvb {

struct CublasLtRunner;
struct DualGpuComm;

struct DFlash2Config {
    int hidden_size = 0, intermediate_size = 0, num_hidden_layers = 0;
    int num_attention_heads = 0, num_key_value_heads = 0, head_dim = 0;
    int vocab_size = 0, sliding_window = 0;
    float rms_norm_eps = 0, rope_theta = 0;
    int block_size = 0, mask_token_id = 0;
    std::vector<int> target_layer_ids;
    int conv_kernel_size = 0, conv_group_size = 0;
    int selector_rank = 0, selector_top_k = 0;
    static DFlash2Config load(const std::string& draft_dir);
};

struct DFlash2IngestItem { int slot=0, start_pos=0, count=0, src_row_offset=0; };

struct DFlash2DraftRequest {
    int slot = 0;
    int32_t anchor_id = 0;
    int start_pos = 0, ctx_len = 0, n_draft = 15;
    float temperature = 0;
    uint64_t seed = 0;
    float ze_beta = 0.25f;
    bool use_tree = false;
};

struct DFlash2DraftResult {
    int32_t draft_ids[15] = {};
    float q_probs[15] = {};
    int32_t cand_ids[15][16] = {};
    float cand_q[15][16] = {};
    int n_draft = 0;
    bool is_tree = false;
    int num_nodes = 0;
    int32_t node_tokens[16] = {};
    int8_t node_parent[16] = {};
    int8_t node_depth[16] = {};
    uint16_t node_mask[16] = {};
    // Joint log-probability of reaching each node (node 0 = anchor = 0.0); ZE tree only.
    float node_logp[16] = {};
};

class DFlash2Worker {
public:
    DFlash2Worker();
    ~DFlash2Worker();
    DFlash2Worker(const DFlash2Worker&) = delete;
    DFlash2Worker& operator=(const DFlash2Worker&) = delete;
    void init(const std::string& draft_dir, const GlimmerConfig& target_cfg,
              const RankShard& target_shard, int dev, int max_batch,
              cudaStream_t stream, CublasLtRunner* cublas_ptr, bool verbose,
              bool enable_fp8_kv = false);
    void destroy();
    const DFlash2Config& config() const { return config_; }
    void ingest_context(int slot, const bf16* d_feats_cat, int start_pos, int T,
                        bf16* d_dequant_scratch, size_t scratch_elems);
    __half* ring_ptr() const;
    bool use_fp8_kv() const;
    // Bytes per slot in ring_ptr(): FP8 E4M3 when use_fp8_kv(), FP16 otherwise.
    size_t ring_slot_bytes() const;
    int local_kv_heads() const;
    void set_ctx_len(int slot,int len);
    void ingest_context_batch(const std::vector<DFlash2IngestItem>& items,const bf16* feats,bf16* scratch,size_t scratch_elems);
    void draft_batch(const std::vector<DFlash2DraftRequest>& reqs,
                     const Nvfp4Matrix& target_embed, const Nvfp4Matrix& target_lm_head,
                     bf16* d_dequant_scratch, size_t scratch_elems, DualGpuComm* comm,
                     std::vector<DFlash2DraftResult>& out_results);
    // Tier 2B (INT4-g256 targets only): builds this rank's rank-768 screened draft head from the target's
    // `lm_head` slice. A no-op (full-vocabulary head) on NVFP4 or when NVBLINK_DISABLE_SCREENED_DRAFT=1.
    void prepare_screen(const Nvfp4Matrix& lm_head, bf16* d_dequant_scratch, size_t scratch_elems, bool verbose);
    size_t total_bytes() const;
private:
    struct Impl;
    Impl* impl_ = nullptr;
    DFlash2Config config_;
};

} // namespace nvb
