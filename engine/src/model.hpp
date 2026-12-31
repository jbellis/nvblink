#pragma once

#include "comm.cuh"
#include "config.hpp"
#include "cublas_helpers.cuh"
#include "cuda_utils.cuh"
#include "dflash2.hpp"
#include "kernels_attn.cuh"
#include "kernels_attn_int8.cuh"
#include "kernels_core.cuh"
#include "kernels_nvfp4.cuh"
#include "server.hpp"
#include "target_kv_layout.hpp"
#include "weights.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nvb {

struct LayerTraceEntry {
    float rms = 0.0f;
    float first8[8] = {};
};

struct LayerTrace {
    bool enabled = false;
    std::vector<int> record_layers; // -1=embed, 0..51=layer, 999=final_norm
    std::map<std::string, LayerTraceEntry> entries;
};

struct EngineOptions {
    std::string model_dir;
    std::string draft_model_dir;
    std::vector<int> devices = {0};
    float tp_split = -1.0f; // <0 means auto bandwidth-weighted; (0,1) explicit rank0 fraction
    int max_batch = 8;
    int max_context = 131072;
    int prefill_chunk = 2048;
    float gpu_mem_util = 0.90f;
    float gpu_reserve_gb = 0.75f;
    int ar_blocks = 24;
    int dflash_n_draft = 15;
    bool use_cuda_graphs = true;
    bool verbose = true;
};

struct StepTiming {
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    int prompt_tokens = 0;
    int gen_tokens = 0;
    int verify_steps = 0;
    double mean_accept_len = 1.0;
};

struct ForwardRequest {
    const int32_t* token_ids = nullptr; // host [T]
    const int32_t* slots = nullptr;     // host [T]
    const int32_t* positions = nullptr; // host [T]
    int T = 0;
    // Which token indices in [0, T) need logits computed (if empty, only token T-1).
    const int32_t* logit_indices = nullptr;
    int num_logits = 1;
    // If true, all T tokens belong to `chunk_slot` starting at `chunk_start_pos`
    // and sliding layers use the contiguous chunk scratch buffer before committing to ring.
    struct PrefillChunkSpec { int32_t row0 = 0, len = 0, slot = 0, start_pos = 0; };
    const PrefillChunkSpec* chunks = nullptr;
    int num_chunks = 0;
    bool use_sliding_chunk = false;
    int chunk_slot = 0;
    int chunk_start_pos = 0;
    // Optional per-logit-row sampling parameters (nullptr -> greedy argmax)
    const ServeSampleParams* sample_params = nullptr;
    // Capture post-residual target hidden states for DFlash-2 layers [1,13,25,37,49]
    bool capture_dflash_feats = false;
    const int32_t* capture_indices = nullptr; // optional host row indices
    int num_capture_rows = 0;
    // Return [num_logits * 64] global softcapped top-64 (vals, ids) for lossless stochastic DFlash-2 verify
    bool return_topk64 = false;
    bool is_tree = false;
    // Mixed prefill + tree verify: rows [0, mixed_prefill_T) are packed prefill chunks (described by
    // `chunks`); rows [mixed_prefill_T, T) are tree verify nodes. Tree metadata arrays and
    // tree_group_base are tree-local (index 0 == row mixed_prefill_T) and hold T - mixed_prefill_T
    // entries. logit_indices must list the prefill logit rows first, then every verify row in order.
    int mixed_prefill_T = 0;
    const int32_t* tree_prefix_len = nullptr;
    const int32_t* tree_group_base = nullptr;
    const int32_t* tree_group_len = nullptr;
    const uint16_t* tree_mask = nullptr;
    // Optional diagnostic outputs (populated on rank 0 / merged across TP2)
    bool return_top10 = false;
    LayerTrace* trace = nullptr;
};

struct ForwardResult {
    std::vector<int32_t> argmax_ids;
    std::vector<std::pair<int32_t, float>> top10; // for last logit row when return_top10=true
    std::vector<float> topk64_vals;   // [num_logits * 64] when return_topk64=true
    std::vector<int32_t> topk64_ids;  // [num_logits * 64] when return_topk64=true
};

struct DecodeGraphKey {
    int T = 0;
    int num_logits = 0;
    int splits_sliding = 1;
    int splits_global = 1;
    int prop_global_tasks = 0;
    int attn_bq = 1;
    int sample_mode = 0;       // 0 = greedy, 1 = topk64
    bool custom_logit_idx = false;
    bool capture_feats = false;
    bool is_tree = false;
    int kv_mode = 0;           // constant per worker; keeps keys distinct if a worker ever switches families
    int global_bq = 1;
    int global_groups = 0;
    bool operator==(const DecodeGraphKey&) const = default;
};

struct DecodeGraphKeyHash {
    size_t operator()(const DecodeGraphKey& k) const noexcept {
        size_t h = size_t(k.T) * 1315423911ULL;
        h ^= size_t(k.num_logits) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= size_t(k.splits_sliding) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= size_t(k.splits_global) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= size_t(k.prop_global_tasks) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= size_t(k.global_bq * 256 + k.global_groups) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= size_t(k.attn_bq) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= size_t((k.sample_mode << 2) | (int(k.custom_logit_idx) << 1) | int(k.capture_feats));
        h ^= size_t(k.is_tree) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= size_t(k.kv_mode) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

struct DecodeGraphEntry {
    int hits = 0;
    cudaGraphExec_t exec = nullptr;
};

struct GlimmerWorker {
    int device_id = 0;
    int sm_count = 0;
    int cc_major = 0;
    int cc_minor = 0;
    int kv_mode = KV_FP16;        // KvMode: FP16 / FP8 / INT4_INT8 (SM86+ quantized KV)
    bool use_fp8_kv = false;      // kv_mode == KV_FP8
    bool use_int8_kv = false;     // kv_mode == KV_INT4_INT8
    GlimmerConfig cfg;
    RankShard shard;
    GlimmerWeights weights;
    CublasLtRunner cublas;
    cudaStream_t stream = nullptr;

    int max_batch = 8;
    int max_context = 131072;
    int max_T = 2048;
    int max_logits = 64;
    int max_blocks_per_slot = 0;
    int num_global_blocks = 0;

    // KV caches
    __half* d_global_pool = nullptr;
    __half* d_local_ring = nullptr;
    int32_t* d_block_table = nullptr;

    // Scratch & activations (DeviceArena for zero-alloc forward)
    DeviceArena scratch_arena;
    int32_t* d_token_ids = nullptr;
    int32_t* d_slots = nullptr;
    int32_t* d_positions = nullptr;
    int32_t* d_logit_indices = nullptr;
    int32_t* d_logit_slots = nullptr;
    int32_t* d_logit_positions = nullptr;
    AttnGroup* d_attn_groups = nullptr;
    AttnGroup* d_global_attn_groups = nullptr;
    int max_prop_tasks = 0;
    GlobalAttnTask* d_global_prop_tasks = nullptr;
    GlobalAttnMergeItem* d_global_prop_merge = nullptr;

    bf16* d_x = nullptr;
    bf16* d_h = nullptr;
    bf16* d_qkvg = nullptr;
    __half* d_q = nullptr;
    __half* d_chunk_k = nullptr;
    __half* d_chunk_v = nullptr;
    bf16* d_attn_out = nullptr;
    bf16* d_gated = nullptr;
    bf16* d_o_out = nullptr;
    bf16* d_gate_up = nullptr;
    bf16* d_mlp_mid = nullptr;
    bf16* d_mlp_out = nullptr;
    bf16* d_final_h = nullptr;
    bf16* d_logits = nullptr;
    float* d_max_val = nullptr;
    int32_t* d_max_id = nullptr;
    int32_t* d_global_id = nullptr;
    float* d_topk_vals = nullptr;
    int32_t* d_topk_ids = nullptr;
    float* d_global_topk_vals = nullptr;
    int32_t* d_global_topk_ids = nullptr;
    float* d_sample_temps = nullptr;
    float* d_sample_top_ps = nullptr;
    int32_t* d_sample_top_ks = nullptr;
    uint64_t* d_sample_seeds = nullptr;
    uint64_t* d_sample_pos = nullptr;

    bf16* d_dequant_scratch = nullptr;
    size_t dequant_scratch_elems = 0;
    float* d_attn_scratch = nullptr;
    size_t attn_scratch_elems = 0;

    int max_tree_T = 0;
    void* d_tree_k = nullptr;
    void* d_tree_v = nullptr;
    int32_t* d_tree_prefix_len = nullptr;
    int32_t* d_tree_group_base = nullptr;
    int32_t* d_tree_group_len = nullptr;
    uint16_t* d_tree_mask = nullptr;
    TreeCommitItem* d_tree_commits = nullptr;

    // Optional DFlash-2 captured target features [max_capture_T, 5 * hidden]
    static constexpr int kDFlashNumCaptureLayers = 5;
    static constexpr int kDFlashCaptureLayers[5] = {1, 13, 25, 37, 49};
    bf16* d_capture_feats = nullptr;
    int max_capture_T = 0;
    int32_t* d_capture_indices = nullptr;
    int32_t* h_pinned_capture_i32 = nullptr;

    // Pinned host staging for fast H2D/D2H
    AttnGroup* h_pinned_attn_groups = nullptr;
    AttnGroup* h_pinned_global_attn_groups = nullptr;
    GlobalAttnTask* h_pinned_prop_tasks = nullptr;
    GlobalAttnMergeItem* h_pinned_prop_merge = nullptr;
    int32_t* h_pinned_i32 = nullptr;
    float* h_pinned_sample_f32 = nullptr;    // [2 * max_logits]: temps, top_ps
    int32_t* h_pinned_sample_i32 = nullptr;  // [max_logits]: top_ks
    uint64_t* h_pinned_sample_u64 = nullptr; // [2 * max_logits]: seeds, pos
    int32_t* h_pinned_tree_i32 = nullptr;
    uint16_t* h_pinned_tree_u16 = nullptr;
    TreeCommitItem* h_pinned_tree_commits = nullptr;

    bool use_cuda_graphs = true;
    std::unordered_map<DecodeGraphKey, DecodeGraphEntry, DecodeGraphKeyHash> decode_graphs;

    // Optional DFlash-2 speculative draft model
    std::unique_ptr<DFlash2Worker> dflash;

    void init(const GlimmerConfig& config,
              const RankShard& rank_shard,
              const std::string& model_dir,
              const std::string& draft_model_dir,
              int dev,
              int max_b,
              int max_ctx,
              int prefill_chunk,
              int forced_global_blocks,
              float gpu_mem_util,
              float gpu_reserve_gb,
              int kv_mode_sel,
              bool enable_cuda_graphs,
              bool verbose,
              bool enable_dflash_fp8_kv = false,
              const HostEmbedTable* host_embed = nullptr);

    void destroy();

    void set_block_table_entry(int slot, int logical_block, int physical_block);
    void sync_block_table_slot(int slot, const std::vector<int32_t>& blocks);

    void run_forward(const ForwardRequest& req,
                     DualGpuComm* comm,
                     ForwardResult* out_result);
    void commit_tree_kv(const std::vector<TreeCommitItem>& items);

private:
    int choose_attn_splits(int T, int max_kv_len, bool sliding, int group_bq) const;
    void record_trace_tensor(const bf16* d_buf, int tok_idx, int H, const std::string& key, LayerTrace* trace);
};

class GlimmerEngine {
public:
    GlimmerEngine() = default;
    ~GlimmerEngine();

    GlimmerEngine(const GlimmerEngine&) = delete;
    GlimmerEngine& operator=(const GlimmerEngine&) = delete;

    void init(const EngineOptions& opts);
    void destroy();

    const GlimmerConfig& config() const { return cfg_; }
    int tp_size() const { return tp_size_; }
    int num_global_blocks() const { return num_global_blocks_; }
    int max_batch() const { return opts_.max_batch; }
    int max_context() const { return max_context_; }
    GlimmerWorker& worker(int r) { return *workers_[r]; }

    // Simple offline slot block allocator (used by CLI verify/bench)
    void reset_slot(int slot);
    void ensure_slot_blocks(int slot, int seq_len);

    ForwardResult forward(const ForwardRequest& req);
    ForwardResult forward_sample(const ForwardRequest& req, const std::vector<ServeSampleParams>& params);

    bool has_dflash2() const { return !workers_.empty() && workers_[0]->dflash != nullptr; }
    int dflash_n_draft() const { return opts_.dflash_n_draft; }
    void dflash2_set_ctx_len(int slot,int len);
    void dflash2_ingest_batch(const std::vector<DFlash2IngestItem>& items);
    void commit_tree_kv(const std::vector<TreeCommitItem>& items);
    bool all_sm120() const;
    bool use_fp8_kv() const;
    int kv_mode() const;
    bool use_int8_kv() const { return kv_mode() == KV_INT4_INT8; }
    size_t global_block_bytes_active() const;
    size_t local_slot_bytes_active() const;
    // Bytes of the per-slot target tail snapshot for the active KV mode (compact for INT4/INT8).
    size_t local_tail_bytes_active(int len) const;
    void dflash2_ingest(int slot, int start_pos, int T, int feat_row_offset = 0);
    std::vector<DFlash2DraftResult> dflash2_draft(const std::vector<DFlash2DraftRequest>& reqs);

    // Offline helper: prefill prompt in chunks and greedily generate max_new_tokens.
    void generate_greedy(int slot,
                         const std::vector<int32_t>& prompt_ids,
                         int max_new_tokens,
                         std::vector<int32_t>& out_generated,
                         std::vector<std::pair<int32_t, float>>* out_step0_top10 = nullptr,
                         StepTiming* out_timing = nullptr,
                         LayerTrace* trace = nullptr);

private:
    void worker_thread_loop(int rank);
    void dispatch_tp2(std::function<void(int)> fn);

    EngineOptions opts_;
    GlimmerConfig cfg_;
    int tp_size_ = 1;
    int max_context_ = 131072;
    int num_global_blocks_ = 0;

    std::vector<std::unique_ptr<GlimmerWorker>> workers_;
    std::unique_ptr<DualGpuComm> comm_;
    // INT4 replicas: one shared mapped-pinned host copy of embed_tokens (null on NVFP4 / when disabled)
    std::unique_ptr<HostEmbedTable> host_embed_;

    // Simple offline block pool
    std::vector<int32_t> free_blocks_;
    std::vector<std::vector<int32_t>> slot_blocks_;

    // Persistent TP=2 worker threads
    std::thread threads_[2];
    std::mutex tp_mu_;
    std::condition_variable tp_cv_start_;
    std::condition_variable tp_cv_done_;
    std::function<void(int)> tp_task_;
    uint64_t tp_gen_ = 0;
    int tp_done_count_ = 0;
    bool tp_stop_ = false;
    std::exception_ptr tp_exc_[2];
};

} // namespace nvb
