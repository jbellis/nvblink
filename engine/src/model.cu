#include "kernels_attn_int8.cuh"
#include "kernels_int4.cuh"
#include "model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace nvb {

namespace {

__global__ void gather_rows_bf16_kernel(
    const bf16* __restrict__ src,
    const int32_t* __restrict__ indices,
    bf16* __restrict__ dst,
    int num_rows,
    int H) {
    int r = blockIdx.x;
    if (r >= num_rows) return;
    int src_row = indices[r];
    const bf16* in = src + size_t(src_row) * H;
    bf16* out = dst + size_t(r) * H;
    for (int j = threadIdx.x; j < H; j += blockDim.x) {
        out[j] = in[j];
    }
}

void launch_gather_rows_bf16(const bf16* src, const int32_t* indices, bf16* dst, int num_rows, int H, cudaStream_t s) {
    if (num_rows > 0) {
        gather_rows_bf16_kernel<<<num_rows, 256, 0, s>>>(src, indices, dst, num_rows, H);
    }
}

__global__ void softcap_row_to_f32_kernel(
    const bf16* __restrict__ logits,
    float* __restrict__ out_f32,
    int V,
    float mul,
    float cap) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < V) {
        float x = __bfloat162float(logits[i]);
        out_f32[i] = cap * tanhf(x * (mul / cap));
    }
}

__global__ void copy_capture_layer_bf16_kernel(
    const bf16* __restrict__ src,
    bf16* __restrict__ dst,
    int src_row_start,
    int cap_T,
    int H,
    int slot_idx,
    int num_slots) {
    int t = blockIdx.x;
    if (t >= cap_T) return;
    const uint4* s4 = reinterpret_cast<const uint4*>(src + size_t(src_row_start + t) * H);
    uint4* d4 = reinterpret_cast<uint4*>(dst + (size_t(t) * num_slots + slot_idx) * H);
    const int n4 = H / 8;
    for (int j = threadIdx.x; j < n4; j += blockDim.x) {
        d4[j] = s4[j];
    }
}

void launch_copy_capture_layer(
    const bf16* src, bf16* dst, int src_row_start, int cap_T, int H, int slot_idx, int num_slots, cudaStream_t s) {
    if (cap_T > 0) {
        copy_capture_layer_bf16_kernel<<<cap_T, 256, 0, s>>>(src, dst, src_row_start, cap_T, H, slot_idx, num_slots);
    }
}

} // namespace

void GlimmerWorker::init(
    const GlimmerConfig& config,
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
    bool enable_dflash_fp8_kv,
    const HostEmbedTable* host_embed) {
    kv_mode = kv_mode_sel;
    use_fp8_kv = kv_mode == KV_FP8;
    use_int8_kv = kv_mode == KV_INT4_INT8;
    cfg = config;
    shard = rank_shard;
    device_id = dev;
    use_cuda_graphs = enable_cuda_graphs;
    max_batch = max_b;
    max_context = max_ctx;
    max_T = std::max(prefill_chunk, max_b * 16);
    max_logits = std::max(64, max_b * 16 + kMaxChunkSegs); // + prefill logit rows of a mixed prefill/verify forward
    max_tree_T = max_batch * 16;
    max_prop_tasks = std::max(max_T * 2, 2048);
    max_blocks_per_slot = (max_context + kGlobalBlockTokens - 1) / kGlobalBlockTokens + 2;

    CUDA_CHECK(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    sm_count = prop.multiProcessorCount;
    cc_major = prop.major;
    cc_minor = prop.minor;

    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cublas.init(dev, stream);

    // Load weights first
    weights.load(model_dir, cfg, shard, dev, host_embed);

    // Size scratch buffers (smaller dequant scratch on <=20GB cards to preserve KV headroom)
    size_t total_mem = 0, free_mem = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));
    const bool small_gpu = (total_mem < 24ULL * 1024 * 1024 * 1024);
    const bool has_draft = !draft_model_dir.empty();
    max_capture_T = (has_draft && !small_gpu) ? max_T : std::min(max_T, kSlidingWindow);
    dequant_scratch_elems = small_gpu ? (32ULL * 1024 * 1024) : (64ULL * 1024 * 1024); // 64 MB or 128 MB BF16
    attn_scratch_elems = 16ULL * 1024 * 1024; // 64 MB FP32
    if (use_int8_kv) {
        // Staged INT8 prefill needs the 32K staged tile area plus FP32 split state for a full chunk of rows;
        // a TP=1 replica (2 KV heads, 32 Q heads) would otherwise silently fall back to unstaged attention.
        const size_t need_bytes = staged_int8_stage_bytes(shard.local_kv_heads) +
                                  size_t(max_T) * shard.local_q_heads * 132 * sizeof(float);
        attn_scratch_elems = std::max<size_t>(attn_scratch_elems, (need_bytes + sizeof(float) - 1) / sizeof(float));
    }

    const int H = cfg.hidden_size;
    const int qd = shard.local_q_dim();
    const int kd = shard.local_kv_dim();
    const int inter = shard.local_inter;

    const size_t chunk_v_blks = (size_t(max_T) + 15) / 16 + 1 + kMaxChunkSegs * 2;
    const size_t chunk_v_bytes = use_int8_kv ? kv_i8_plane_bytes(size_t(max_T), size_t(shard.local_kv_heads))
                               : use_fp8_kv ? chunk_v_blks * shard.local_kv_heads * 2048 : size_t(max_T) * kd * sizeof(__half);
    size_t scratch_bytes = 0;
    scratch_bytes += align_up(size_t(max_T) * 4 * sizeof(int32_t));
    scratch_bytes += align_up(size_t(max_logits) * sizeof(int32_t)) * 3;
    scratch_bytes += align_up(size_t(max_T) * H * sizeof(bf16)) * 4;              // x, h, o_out, mlp_out
    scratch_bytes += align_up(size_t(max_T) * (2 * qd + 2 * kd) * sizeof(bf16)); // qkvg
    scratch_bytes += align_up(size_t(max_T) * qd * sizeof(__half));              // q
    scratch_bytes += align_up(size_t(max_T) * kd * sizeof(__half)) + align_up(chunk_v_bytes);
    scratch_bytes += align_up(size_t(max_T) * sizeof(AttnGroup)) * 2;
    scratch_bytes += align_up(size_t(max_prop_tasks) * sizeof(GlobalAttnTask));
    scratch_bytes += align_up(size_t(max_T) * sizeof(GlobalAttnMergeItem));
    scratch_bytes += align_up(size_t(max_T) * qd * sizeof(bf16)) * 2;            // attn_out, gated
    scratch_bytes += align_up(size_t(max_T) * 2 * inter * sizeof(bf16));         // gate_up
    scratch_bytes += align_up(size_t(max_T) * inter * sizeof(bf16));             // mlp_mid
    scratch_bytes += align_up(size_t(max_logits) * H * sizeof(bf16));            // final_h
    scratch_bytes += align_up(size_t(max_logits) * shard.local_vocab * sizeof(bf16)); // logits
    scratch_bytes += align_up(size_t(max_logits) * sizeof(float));               // max_val
    scratch_bytes += align_up(size_t(max_logits) * sizeof(int32_t)) * 2;         // max_id, global_id
    scratch_bytes += align_up(size_t(max_logits) * 64 * sizeof(float)) * 2;      // topk_vals, global_topk_vals
    scratch_bytes += align_up(size_t(max_logits) * 64 * sizeof(int32_t)) * 2;    // topk_ids, global_topk_ids
    scratch_bytes += align_up(size_t(max_logits) * sizeof(float)) * 2;           // sample temps, top_ps
    scratch_bytes += align_up(size_t(max_logits) * sizeof(int32_t));             // sample top_ks
    scratch_bytes += align_up(size_t(max_logits) * sizeof(uint64_t)) * 2;        // sample seeds, pos
    scratch_bytes += align_up(dequant_scratch_elems * sizeof(bf16));
    scratch_bytes += align_up(attn_scratch_elems * sizeof(float));
    scratch_bytes += align_up(size_t(max_capture_T) * kDFlashNumCaptureLayers * H * sizeof(bf16));
    scratch_bytes += align_up(size_t(max_capture_T) * sizeof(int32_t));
    const size_t tree_plane_bytes = use_int8_kv ? tree_plane_bytes_int8(max_tree_T, shard.local_kv_heads)
                                  : size_t(kNumLayers) * max_tree_T * shard.local_kv_heads * kHeadDim * (use_fp8_kv ? 1 : 2);
    if (use_int8_kv && (max_tree_T % 4 != 0 || kv_i8_plane_bytes(size_t(max_T), size_t(qd / kHeadDim)) > size_t(max_T) * qd * sizeof(__half)))
        throw std::logic_error("INT8 KV layout alignment/capacity");
    scratch_bytes += align_up(tree_plane_bytes) * 2;
    scratch_bytes += align_up(size_t(max_tree_T) * sizeof(int32_t)) * 3;
    scratch_bytes += align_up(size_t(max_tree_T) * sizeof(uint16_t));
    scratch_bytes += align_up(size_t(max_tree_T) * sizeof(TreeCommitItem));
    scratch_bytes += 4ULL * 1024 * 1024; // alignment slack

    scratch_arena.init(dev, scratch_bytes);
    d_token_ids = scratch_arena.alloc<int32_t>(max_T);
    d_slots = scratch_arena.alloc<int32_t>(max_T);
    d_positions = scratch_arena.alloc<int32_t>(max_T);
    d_logit_indices = scratch_arena.alloc<int32_t>(max_logits);
    d_logit_slots = scratch_arena.alloc<int32_t>(max_logits);
    d_logit_positions = scratch_arena.alloc<int32_t>(max_logits);
    d_x = scratch_arena.alloc<bf16>(size_t(max_T) * H);
    d_h = scratch_arena.alloc<bf16>(size_t(max_T) * H);
    d_qkvg = scratch_arena.alloc<bf16>(size_t(max_T) * (2 * qd + 2 * kd));
    d_q = scratch_arena.alloc<__half>(size_t(max_T) * qd);
    d_chunk_k = scratch_arena.alloc<__half>(size_t(max_T) * kd);
    d_chunk_v = scratch_arena.alloc<__half>((chunk_v_bytes + sizeof(__half) - 1) / sizeof(__half));
    if (use_fp8_kv || use_int8_kv) CUDA_CHECK(cudaMemset(d_chunk_v, 0, chunk_v_bytes));
    if (use_int8_kv) CUDA_CHECK(cudaMemset(d_chunk_k, 0, kv_i8_plane_bytes(size_t(max_T), size_t(shard.local_kv_heads))));
    d_attn_groups = scratch_arena.alloc<AttnGroup>(max_T);
    d_global_attn_groups = scratch_arena.alloc<AttnGroup>(max_T);
    d_global_prop_tasks = scratch_arena.alloc<GlobalAttnTask>(max_prop_tasks);
    d_global_prop_merge = scratch_arena.alloc<GlobalAttnMergeItem>(max_T);
    d_attn_out = scratch_arena.alloc<bf16>(size_t(max_T) * qd);
    d_gated = scratch_arena.alloc<bf16>(size_t(max_T) * qd);
    d_o_out = scratch_arena.alloc<bf16>(size_t(max_T) * H);
    d_gate_up = scratch_arena.alloc<bf16>(size_t(max_T) * 2 * inter);
    d_mlp_mid = scratch_arena.alloc<bf16>(size_t(max_T) * inter);
    d_mlp_out = scratch_arena.alloc<bf16>(size_t(max_T) * H);
    d_final_h = scratch_arena.alloc<bf16>(size_t(max_logits) * H);
    d_logits = scratch_arena.alloc<bf16>(size_t(max_logits) * shard.local_vocab);
    d_max_val = scratch_arena.alloc<float>(max_logits);
    d_max_id = scratch_arena.alloc<int32_t>(max_logits);
    d_global_id = scratch_arena.alloc<int32_t>(max_logits);
    d_topk_vals = scratch_arena.alloc<float>(size_t(max_logits) * 64);
    d_topk_ids = scratch_arena.alloc<int32_t>(size_t(max_logits) * 64);
    d_global_topk_vals = scratch_arena.alloc<float>(size_t(max_logits) * 64);
    d_global_topk_ids = scratch_arena.alloc<int32_t>(size_t(max_logits) * 64);
    d_sample_temps = scratch_arena.alloc<float>(max_logits);
    d_sample_top_ps = scratch_arena.alloc<float>(max_logits);
    d_sample_top_ks = scratch_arena.alloc<int32_t>(max_logits);
    d_sample_seeds = scratch_arena.alloc<uint64_t>(max_logits);
    d_sample_pos = scratch_arena.alloc<uint64_t>(max_logits);
    d_dequant_scratch = scratch_arena.alloc<bf16>(dequant_scratch_elems);
    d_attn_scratch = scratch_arena.alloc<float>(attn_scratch_elems);
    d_capture_feats = scratch_arena.alloc<bf16>(size_t(max_capture_T) * kDFlashNumCaptureLayers * H);
    d_capture_indices = scratch_arena.alloc<int32_t>(max_capture_T);
    d_tree_k = scratch_arena.alloc<uint8_t>(tree_plane_bytes);
    d_tree_v = scratch_arena.alloc<uint8_t>(tree_plane_bytes);
    d_tree_prefix_len = scratch_arena.alloc<int32_t>(max_tree_T);
    d_tree_group_base = scratch_arena.alloc<int32_t>(max_tree_T);
    d_tree_group_len = scratch_arena.alloc<int32_t>(max_tree_T);
    d_tree_mask = scratch_arena.alloc<uint16_t>(max_tree_T);
    d_tree_commits = scratch_arena.alloc<TreeCommitItem>(max_tree_T);

    // Local SWA ring buffer
    const size_t local_ring_bytes = size_t(max_batch) * (use_int8_kv ? local_slot_bytes_int8(shard.local_kv_heads)
                                                         : use_fp8_kv ? local_slot_bytes_fp8(shard.local_kv_heads)
                                                                      : local_slot_bytes(shard.local_kv_heads));
    CUDA_CHECK(cudaMalloc(&d_local_ring, local_ring_bytes));
    CUDA_CHECK(cudaMemset(d_local_ring, 0, local_ring_bytes));

    const size_t bt_bytes = size_t(max_batch) * max_blocks_per_slot * sizeof(int32_t);
    CUDA_CHECK(cudaMalloc(&d_block_table, bt_bytes));
    CUDA_CHECK(cudaMemset(d_block_table, 0, bt_bytes));

    // Pinned host staging (3 * max_T + 3 * max_logits ints + sample params)
    CUDA_CHECK(cudaHostAlloc(&h_pinned_attn_groups, size_t(max_T) * sizeof(AttnGroup), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_pinned_global_attn_groups, size_t(max_T) * sizeof(AttnGroup), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_pinned_prop_tasks, size_t(max_prop_tasks) * sizeof(GlobalAttnTask), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_pinned_prop_merge, size_t(max_T) * sizeof(GlobalAttnMergeItem), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_pinned_i32, (size_t(max_T) * 3 + max_logits * 3) * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_pinned_capture_i32, size_t(max_capture_T) * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_pinned_sample_f32, size_t(max_logits) * 2 * sizeof(float), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_pinned_sample_i32, size_t(max_logits) * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_pinned_sample_u64, size_t(max_logits) * 2 * sizeof(uint64_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_pinned_tree_i32, size_t(max_tree_T) * 3 * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_pinned_tree_u16, size_t(max_tree_T) * sizeof(uint16_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_pinned_tree_commits, size_t(max_tree_T) * sizeof(TreeCommitItem), cudaHostAllocDefault));

    // Load optional DFlash-2 draft model BEFORE sizing global KV pool so VRAM budget accounts for it!
    if (!draft_model_dir.empty()) {
        dflash = std::make_unique<DFlash2Worker>();
        dflash->init(draft_model_dir, cfg, shard, dev, max_batch, stream, &cublas, verbose, enable_dflash_fp8_kv,
                     &weights.lm_head, d_dequant_scratch, dequant_scratch_elems);
    }

    // Size global paged KV pool from remaining free VRAM
    CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));
    const size_t block_bytes = use_int8_kv ? global_block_bytes_int8(shard.local_kv_heads)
                             : use_fp8_kv ? global_block_bytes_fp8(shard.local_kv_heads)
                                          : global_block_bytes(shard.local_kv_heads);
    if (forced_global_blocks > 0) {
        num_global_blocks = forced_global_blocks;
    } else {
        const size_t reserve_bytes = static_cast<size_t>(gpu_reserve_gb * 1024.0 * 1024.0 * 1024.0);
        const size_t usable = (free_mem > reserve_bytes) ? static_cast<size_t>((free_mem - reserve_bytes) * gpu_mem_util) : 0;
        // Cap global blocks at a sensible ceiling (up to 131072 blocks = 4M tokens on 48GB+ GPUs)
        size_t max_useful = std::min<size_t>(131072, size_t(max_batch) * max_blocks_per_slot);
        num_global_blocks = static_cast<int>(std::min(usable / block_bytes, max_useful));
        if (num_global_blocks < 64) {
            throw std::runtime_error("Insufficient VRAM on GPU " + std::to_string(dev) +
                                     " for global KV cache (free=" + std::to_string(free_mem / (1024 * 1024)) + " MiB)");
        }
    }
    const size_t global_pool_bytes = size_t(num_global_blocks) * block_bytes;
    CUDA_CHECK(cudaMalloc(&d_global_pool, global_pool_bytes));
    if (use_fp8_kv || use_int8_kv) CUDA_CHECK(cudaMemset(d_global_pool, 0, global_pool_bytes));

    if (verbose) {
        std::fprintf(stderr,
                     "[nvblink] GPU %d (%s, SM %d.%d, %d SMs) rank %d/%d | inter=[%d..%d) vocab=[%d..%d) | "
                     "weights=%.2f GB, local_ring=%.1f MB, global_kv=%d blocks (%.2f GB = %lld toks, free_before_pool=%.2f GB), kv=%s\n",
                     dev, prop.name, cc_major, cc_minor, sm_count, shard.rank, shard.tp_size,
                     shard.inter_start, shard.inter_start + shard.local_inter,
                     shard.vocab_start, shard.vocab_start + shard.local_vocab,
                     double(weights.total_bytes) / 1e9,
                     double(local_ring_bytes) / (1024.0 * 1024.0),
                     num_global_blocks,
                     double(global_pool_bytes) / 1e9,
                     static_cast<long long>(num_global_blocks) * kGlobalBlockTokens,
                     double(free_mem) / 1e9,
                     use_int8_kv ? "INT4/INT8" : (use_fp8_kv ? "FP8" : "FP16"));
    }
}

void GlimmerWorker::destroy() {
    CUDA_CHECK(cudaSetDevice(device_id));
    for (auto& kv : decode_graphs) {
        if (kv.second.exec) cudaGraphExecDestroy(kv.second.exec);
    }
    decode_graphs.clear();
    if (dflash) { dflash->destroy(); dflash.reset(); }
    if (d_global_pool) { cudaFree(d_global_pool); d_global_pool = nullptr; }
    if (d_local_ring) { cudaFree(d_local_ring); d_local_ring = nullptr; }
    if (d_block_table) { cudaFree(d_block_table); d_block_table = nullptr; }
    if (h_pinned_attn_groups) { cudaFreeHost(h_pinned_attn_groups); h_pinned_attn_groups = nullptr; }
    if (h_pinned_global_attn_groups) { cudaFreeHost(h_pinned_global_attn_groups); h_pinned_global_attn_groups = nullptr; }
    if (h_pinned_prop_tasks) { cudaFreeHost(h_pinned_prop_tasks); h_pinned_prop_tasks = nullptr; }
    if (h_pinned_prop_merge) { cudaFreeHost(h_pinned_prop_merge); h_pinned_prop_merge = nullptr; }
    if (h_pinned_i32) { cudaFreeHost(h_pinned_i32); h_pinned_i32 = nullptr; }
    if (h_pinned_capture_i32) { cudaFreeHost(h_pinned_capture_i32); h_pinned_capture_i32 = nullptr; }
    if (h_pinned_sample_f32) { cudaFreeHost(h_pinned_sample_f32); h_pinned_sample_f32 = nullptr; }
    if (h_pinned_sample_i32) { cudaFreeHost(h_pinned_sample_i32); h_pinned_sample_i32 = nullptr; }
    if (h_pinned_sample_u64) { cudaFreeHost(h_pinned_sample_u64); h_pinned_sample_u64 = nullptr; }
    if (h_pinned_tree_i32) { cudaFreeHost(h_pinned_tree_i32); h_pinned_tree_i32 = nullptr; }
    if (h_pinned_tree_u16) { cudaFreeHost(h_pinned_tree_u16); h_pinned_tree_u16 = nullptr; }
    if (h_pinned_tree_commits) { cudaFreeHost(h_pinned_tree_commits); h_pinned_tree_commits = nullptr; }
    scratch_arena.destroy();
    weights.destroy();
    cublas.destroy(device_id);
    if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
}

void GlimmerWorker::set_block_table_entry(int slot, int logical_block, int physical_block) {
    CUDA_CHECK(cudaSetDevice(device_id));
    int32_t val = physical_block;
    CUDA_CHECK(cudaMemcpyAsync(
        d_block_table + size_t(slot) * max_blocks_per_slot + logical_block,
        &val, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
}

void GlimmerWorker::sync_block_table_slot(int slot, const std::vector<int32_t>& blocks) {
    if (blocks.empty()) return;
    CUDA_CHECK(cudaSetDevice(device_id));
    CUDA_CHECK(cudaMemcpyAsync(
        d_block_table + size_t(slot) * max_blocks_per_slot,
        blocks.data(), blocks.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
}

int GlimmerWorker::choose_attn_splits(int T, int max_kv_len, bool sliding, int group_bq) const {
    const int eff_kv = sliding ? std::min(max_kv_len, kSlidingWindow) : max_kv_len;
    const int base_ctas = ((T + group_bq - 1) / group_bq) * shard.local_kv_heads;
    const bool long_global = !sliding && eff_kv >= 4096;
    const int target_ctas = std::max(sm_count * (long_global ? 4 : 2), 64);
    if (base_ctas >= target_ctas || eff_kv < 128) return 1;
    const int desired = (target_ctas + base_ctas - 1) / base_ctas;
    const int max_by_len = std::max(1, eff_kv / 64);
    const int max_by_scratch = static_cast<int>(attn_scratch_elems / (size_t(T) * shard.local_q_heads * 132));
    const int limit = std::max(1, std::min({max_by_len, max_by_scratch, 64}));
    if (use_int8_kv && group_bq >= 4 && T <= 128) {
        // The paired kernel occupies a full SM. Four-warp CTAs can coexist
        // on the same SM, so aim for three CTAs per SM on long prefixes.
        int waves = group_bq == 4 && long_global ? 3 : 1;
        if (sliding && group_bq == 4 && T >= sm_count) waves = 2;
        const int target = group_bq == 16 && !long_global ? sm_count / 2 : sm_count * waves;
        return std::clamp(target / base_ctas, 1, limit);
    }
    if (long_global) {
        constexpr int buckets[] = {1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64};
        int result = 1;
        for (int bucket : buckets) {
            if (bucket > limit) break;
            result = bucket;
            if (bucket >= desired) break;
        }
        return result;
    }
    const int splits = std::min(desired, limit);
    for (int bucket = 64; bucket > 1; bucket >>= 1) {
        if (splits >= bucket) return bucket;
    }
    return 1;
}

void GlimmerWorker::record_trace_tensor(const bf16* d_buf, int tok_idx, int H, const std::string& key, LayerTrace* trace) {
    if (!trace || !trace->enabled || shard.rank != 0) return;
    std::vector<bf16> h_row(H);
    CUDA_CHECK(cudaMemcpyAsync(h_row.data(), d_buf + size_t(tok_idx) * H, size_t(H) * sizeof(bf16), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    double sum_sq = 0.0;
    LayerTraceEntry e{};
    for (int i = 0; i < H; ++i) {
        float v = __bfloat162float(h_row[i]);
        sum_sq += double(v) * double(v);
        if (i < 8) e.first8[i] = v;
    }
    e.rms = static_cast<float>(std::sqrt(sum_sq / double(H)));
    trace->entries[key] = e;
}

void GlimmerWorker::run_forward(const ForwardRequest& req, DualGpuComm* comm, ForwardResult* out_result) {
    const int T = req.T;
    if (T <= 0 || T > max_T) {
        throw std::invalid_argument("ForwardRequest T out of range: " + std::to_string(T));
    }
    // Mixed forward: rows [0, T_pre) are packed prefill chunks, rows [T_pre, T) are tree verify nodes.
    if (req.mixed_prefill_T < 0 || req.mixed_prefill_T >= T) {
        throw std::invalid_argument("invalid mixed forward request");
    }
    const bool is_mixed = req.mixed_prefill_T > 0;
    const int T_pre = is_mixed ? req.mixed_prefill_T : T;
    const int T_dec = is_mixed ? (T - T_pre) : (req.is_tree ? T : 0);
    const bool tree_main = req.is_tree && !is_mixed; // whole request is one tree verify batch
    if (req.num_capture_rows < 0 || req.num_capture_rows > max_capture_T)
        throw std::invalid_argument("ForwardRequest num_capture_rows out of range");
    const bool indexed_capture = req.capture_dflash_feats && req.capture_indices && req.num_capture_rows > 0;
    if (indexed_capture) {
        for (int i = 0; i < req.num_capture_rows; ++i)
            if (req.capture_indices[i] < 0 || req.capture_indices[i] >= T)
                throw std::invalid_argument("ForwardRequest capture index out of range");
    }
    if (req.num_chunks < 0 || req.num_chunks > kMaxChunkSegs || (req.num_chunks && !req.chunks) || (req.is_tree && req.num_chunks && !is_mixed))
        throw std::invalid_argument("invalid prefill chunks");
    if (is_mixed && (!req.is_tree || req.num_chunks <= 0 || req.use_sliding_chunk || T_dec > max_tree_T ||
                     req.logit_indices == nullptr || req.num_logits < T_dec)) {
        throw std::invalid_argument("invalid mixed forward request");
    }
    if (req.is_tree && (T_dec > max_tree_T || !req.tree_prefix_len || !req.tree_group_base ||
                        !req.tree_group_len || !req.tree_mask || req.use_sliding_chunk)) {
        throw std::invalid_argument("invalid tree forward request");
    }
    const int num_logits = req.num_logits;
    if (num_logits < 0 || num_logits > max_logits) {
        throw std::invalid_argument("ForwardRequest num_logits out of range: " + std::to_string(num_logits));
    }

    CUDA_CHECK(cudaSetDevice(device_id));
    if (indexed_capture) {
        std::memcpy(h_pinned_capture_i32, req.capture_indices, size_t(req.num_capture_rows) * sizeof(int32_t));
        CUDA_CHECK(cudaMemcpyAsync(d_capture_indices, h_pinned_capture_i32, size_t(req.num_capture_rows) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    }

    // Stage token_ids, slots, positions, logit_indices (+ gathered logit slots/positions) via pinned memory
    int32_t* p_tok = h_pinned_i32;
    int32_t* p_slt = p_tok + max_T;
    int32_t* p_pos = p_slt + max_T;
    int32_t* p_lidx = p_pos + max_T;
    int32_t* p_lslt = p_lidx + max_logits;
    int32_t* p_lpos = p_lslt + max_logits;

    std::memcpy(p_tok, req.token_ids, size_t(T) * sizeof(int32_t));
    std::memcpy(p_slt, req.slots, size_t(T) * sizeof(int32_t));
    std::memcpy(p_pos, req.positions, size_t(T) * sizeof(int32_t));
    int max_pos = 0;
    for (int t = 0; t < T_pre; ++t) max_pos = std::max(max_pos, req.positions[t]);

    // Mixed layout: [pre_logits prefill logit rows in [0, T_pre)] ++ [T_dec verify rows, T_pre + k].
    const int pre_logits = is_mixed ? num_logits - T_dec : num_logits;
    if (is_mixed) {
        for (int i = 0; i < pre_logits; ++i)
            if (req.logit_indices[i] < 0 || req.logit_indices[i] >= T_pre)
                throw std::invalid_argument("mixed forward prefill logit index out of range");
        for (int k = 0; k < T_dec; ++k)
            if (req.logit_indices[pre_logits + k] != T_pre + k)
                throw std::invalid_argument("mixed forward verify logit indices must be T_pre + k");
        for (int s = 0; s < req.num_chunks; ++s)
            for (int k = 0; k < T_dec; ++k)
                if (req.chunks[s].slot == req.slots[T_pre + k])
                    throw std::invalid_argument("mixed forward prefill and verify slots overlap");
    }

    int max_logit_pos = 0; // over the prefill logit rows only (sparse final layer splits)
    if (num_logits > 0) {
        if (req.logit_indices != nullptr) {
            std::memcpy(p_lidx, req.logit_indices, size_t(num_logits) * sizeof(int32_t));
        } else {
            for (int i = 0; i < num_logits; ++i) {
                p_lidx[i] = T - num_logits + i;
            }
        }
        for (int i = 0; i < num_logits; ++i) {
            const int idx = p_lidx[i];
            if (idx < 0 || idx >= T) throw std::invalid_argument("ForwardRequest logit index out of range");
            p_lslt[i] = req.slots[idx];
            p_lpos[i] = req.positions[idx];
            if (i < pre_logits) max_logit_pos = std::max(max_logit_pos, p_lpos[i]);
        }
    }

    CUDA_CHECK(cudaMemcpyAsync(d_token_ids, p_tok, size_t(T) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_slots, p_slt, size_t(T) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_positions, p_pos, size_t(T) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    if (num_logits > 0) {
        CUDA_CHECK(cudaMemcpyAsync(d_logit_indices, p_lidx, size_t(num_logits) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_logit_slots, p_lslt, size_t(num_logits) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_logit_positions, p_lpos, size_t(num_logits) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    }
    int max_tree_prefix = 0;
    if (req.is_tree) {
        int32_t* h_base = h_pinned_tree_i32 + max_tree_T;
        int32_t* h_len = h_base + max_tree_T;
        std::memcpy(h_pinned_tree_i32, req.tree_prefix_len, size_t(T_dec) * sizeof(int32_t));
        std::memcpy(h_base, req.tree_group_base, size_t(T_dec) * sizeof(int32_t));
        std::memcpy(h_len, req.tree_group_len, size_t(T_dec) * sizeof(int32_t));
        std::memcpy(h_pinned_tree_u16, req.tree_mask, size_t(T_dec) * sizeof(uint16_t));
        for (int t = 0; t < T_dec; ++t) max_tree_prefix = std::max(max_tree_prefix, req.tree_prefix_len[t]);
        CUDA_CHECK(cudaMemcpyAsync(d_tree_prefix_len, h_pinned_tree_i32, size_t(T_dec) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_tree_group_base, h_base, size_t(T_dec) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_tree_group_len, h_len, size_t(T_dec) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_tree_mask, h_pinned_tree_u16, size_t(T_dec) * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
    }

    const int H = cfg.hidden_size;
    const int q_heads = shard.local_q_heads;
    const int kv_heads = shard.local_kv_heads;
    const int qd = shard.local_q_dim();
    const int kd = shard.local_kv_dim();
    const int inter = shard.local_inter;

    // Row grouping for the decode/verify rows: all T rows normally, or the T_dec tree rows after the prefill rows.
    const int dec_rows = is_mixed ? T_dec : T;
    const int dec_row0 = is_mixed ? T_pre : 0;
    auto can_group_bq = [&](int bq) {
        if (dec_rows < bq || (req.is_tree && dec_rows % bq != 0)) return false;
        for (int f = 0; f < dec_rows; f += bq) {
            const int e = std::min(f + bq, dec_rows);
            for (int t = f + 1; t < e; ++t) {
                if (req.slots[dec_row0 + t] != req.slots[dec_row0 + f]) return false;
                if (req.is_tree) {
                    if (req.tree_group_base[t] != req.tree_group_base[f] ||
                        req.tree_group_len[t] != req.tree_group_len[f] ||
                        req.tree_prefix_len[t] != req.tree_prefix_len[f]) return false;
                } else if (req.positions[dec_row0 + t] != req.positions[dec_row0 + f] + (t - f)) {
                    return false;
                }
            }
        }
        return true;
    };
    const int attn_bq_dec = can_group_bq(8) ? 8 : (can_group_bq(4) ? 4 : 1);
    int attn_bq = attn_bq_dec;
    const AttnGroup* groups_ptr = nullptr;
    int num_attn_groups = 0;
    if (req.num_chunks) {
        // Group boundaries must never cross a segment, even if slots happen to match.
        int seg_for_row = -1;
        for (int t = 0; t < T_pre;) {
            seg_for_row = -1;
            for (int s = 0; s < req.num_chunks; ++s) {
                const auto& c = req.chunks[s];
                if (c.row0 < 0 || c.len <= 0 || c.row0 > T_pre - c.len || c.start_pos < 0)
                    throw std::invalid_argument("invalid prefill chunk range");
                if (t >= c.row0 && t < c.row0 + c.len) {
                    if (seg_for_row >= 0) throw std::invalid_argument("overlapping prefill chunks");
                    seg_for_row = s;
                }
            }
            int e = t + 1;
            while (e < T_pre && e < t + 8 && req.slots[e] == req.slots[t] && req.positions[e] == req.positions[t] + e - t) {
                int next_seg = -1;
                for (int s = 0; s < req.num_chunks; ++s) if (e >= req.chunks[s].row0 && e < req.chunks[s].row0 + req.chunks[s].len) {
                    if (next_seg >= 0) throw std::invalid_argument("overlapping prefill chunks");
                    next_seg = s;
                }
                if (next_seg != seg_for_row) break;
                ++e;
            }
            if (seg_for_row >= 0) {
                const auto& c = req.chunks[seg_for_row];
                if (req.slots[t] != c.slot || req.positions[t] != c.start_pos + t - c.row0)
                    throw std::invalid_argument("prefill chunk slot or position mismatch");
            }
            h_pinned_attn_groups[num_attn_groups++] = {t, e - t};
            t = e;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_attn_groups, h_pinned_attn_groups, size_t(num_attn_groups) * sizeof(AttnGroup), cudaMemcpyHostToDevice, stream));
        groups_ptr = d_attn_groups;
        attn_bq = 8;
    }
    // Pair two queries per warp only when all 16 rows share a prefix.
    // Sliding verify uses smaller CTAs to keep more prefix tiles in flight.
    const bool int8_verify = use_int8_kv && !req.num_chunks && !req.use_sliding_chunk && T <= 128;
    const int global_bq = int8_verify && can_group_bq(16) ? 16 : attn_bq;
    if (int8_verify && attn_bq == 8 && T < 128) attn_bq = 4;
    const AttnGroup* global_groups_ptr = groups_ptr;
    int num_global_groups = num_attn_groups;
    if (groups_ptr) {
        std::copy_n(h_pinned_attn_groups, num_attn_groups, h_pinned_global_attn_groups);
        std::stable_sort(h_pinned_global_attn_groups, h_pinned_global_attn_groups + num_attn_groups,
            [&](const AttnGroup& a, const AttnGroup& b) {
                return req.positions[a.row0 + a.count - 1] > req.positions[b.row0 + b.count - 1];
            });
        bool changed = false;
        for (int i = 0; i < num_attn_groups; ++i)
            changed |= h_pinned_global_attn_groups[i].row0 != h_pinned_attn_groups[i].row0;
        if (changed) {
            CUDA_CHECK(cudaMemcpyAsync(d_global_attn_groups, h_pinned_global_attn_groups, size_t(num_attn_groups) * sizeof(AttnGroup), cudaMemcpyHostToDevice, stream));
            global_groups_ptr = d_global_attn_groups;
        }
    } else if (!req.use_sliding_chunk && T > global_bq) {
        num_global_groups = 0;
        for (int f = 0; f < T; f += global_bq)
            h_pinned_global_attn_groups[num_global_groups++] = {f, std::min(global_bq, T - f)};
        if (req.is_tree) {
            std::stable_sort(h_pinned_global_attn_groups, h_pinned_global_attn_groups + num_global_groups,
                [&](const AttnGroup& a, const AttnGroup& b) { return req.tree_prefix_len[a.row0] > req.tree_prefix_len[b.row0]; });
        } else {
            std::stable_sort(h_pinned_global_attn_groups, h_pinned_global_attn_groups + num_global_groups,
                [&](const AttnGroup& a, const AttnGroup& b) { return req.positions[a.row0 + a.count - 1] > req.positions[b.row0 + b.count - 1]; });
        }
        CUDA_CHECK(cudaMemcpyAsync(d_global_attn_groups, h_pinned_global_attn_groups, size_t(num_global_groups) * sizeof(AttnGroup), cudaMemcpyHostToDevice, stream));
        global_groups_ptr = d_global_attn_groups;
    }
    // Mixed verify rows: tree-sorted global groups stored right after the prefill groups
    // (num_attn_groups + dec groups <= T_pre + T_dec <= max_T).
    const AttnGroup* dec_global_groups_ptr = nullptr;
    int num_dec_global_groups = 0;
    if (is_mixed && T_dec > attn_bq_dec) {
        AttnGroup* h_dec = h_pinned_global_attn_groups + num_attn_groups;
        for (int f = 0; f < T_dec; f += attn_bq_dec)
            h_dec[num_dec_global_groups++] = {f, std::min(attn_bq_dec, T_dec - f)};
        std::stable_sort(h_dec, h_dec + num_dec_global_groups,
            [&](const AttnGroup& a, const AttnGroup& b) { return req.tree_prefix_len[a.row0] > req.tree_prefix_len[b.row0]; });
        CUDA_CHECK(cudaMemcpyAsync(d_global_attn_groups + num_attn_groups, h_dec,
            size_t(num_dec_global_groups) * sizeof(AttnGroup), cudaMemcpyHostToDevice, stream));
        dec_global_groups_ptr = d_global_attn_groups + num_attn_groups;
    }
    // For a mixed request the main attention state below describes the prefill rows [0, T_pre);
    // the verify rows get their own bq / splits.
    const int max_kv_len = tree_main ? max_tree_prefix + 16 : max_pos + 1;
    const int splits_sliding = choose_attn_splits(T_pre, max_kv_len, true, attn_bq);
    const int splits_global = choose_attn_splits(T_pre, max_kv_len, false, global_bq);
    const int splits_dec_sliding = is_mixed ? choose_attn_splits(T_dec, max_tree_prefix + 16, true, attn_bq_dec) : 1;
    const int splits_dec_global = is_mixed ? choose_attn_splits(T_dec, max_tree_prefix + 16, false, attn_bq_dec) : 1;

    AttentionCache cache{};
    cache.global_pool = d_global_pool;
    cache.local_ring = d_local_ring;
    cache.block_table = d_block_table;
    cache.max_blocks_per_slot = max_blocks_per_slot;
    cache.local_kv_heads = kv_heads;
    cache.fp8_kv = use_fp8_kv;
    cache.kv_mode = kv_mode;
    cache.q_rows_cap = max_T;
    cache.chunk_rows_cap = max_T;

    SlidingChunkBuffer chunk{};
    if (req.num_chunks) {
        chunk.k = d_chunk_k; chunk.v = d_chunk_v; chunk.num_segs = req.num_chunks;
        int v_blk = 0;
        for (int s = 0; s < req.num_chunks; ++s) {
            const auto& c = req.chunks[s];
            chunk.segs[s] = {c.row0, c.len, c.start_pos, v_blk};
            v_blk += ((c.start_pos & 15) + c.len + 15) / 16;
        }
        if (use_fp8_kv && size_t(v_blk) > (size_t(max_T) + 15) / 16 + 1 + kMaxChunkSegs * 2) throw std::invalid_argument("prefill chunks exceed V scratch");
    } else if (req.use_sliding_chunk) {
        chunk.k = d_chunk_k;
        chunk.v = d_chunk_v;
        chunk.start_pos = req.chunk_start_pos;
    }
    TreeVerifySpec tree{};
    if (req.is_tree) {
        tree.enabled = true;
        tree.tree_k = d_tree_k;
        tree.tree_v = d_tree_v;
        tree.max_tree_T = max_tree_T;
        tree.prefix_len = d_tree_prefix_len;
        tree.group_base = d_tree_group_base;
        tree.group_len = d_tree_group_len;
        tree.tree_mask = d_tree_mask;
    }

    // Determine sampling mode & stage sample params BEFORE graph body
    bool any_stochastic = false;
    bool all_topk64 = true;
    if (req.sample_params != nullptr) {
        for (int i = 0; i < num_logits; ++i) {
            if (req.sample_params[i].temperature > 0.0f) {
                any_stochastic = true;
                if (req.sample_params[i].top_k <= 0 || req.sample_params[i].top_k > 64) {
                    all_topk64 = false;
                }
            }
        }
    }
    int sample_mode = 0; // 0 = greedy, 1 = topk64, 2 = full_vocab_tp1, 3 = topk64_only
    if (num_logits > 0 && req.return_topk64) {
        sample_mode = 3;
    } else if (any_stochastic) {
        float* h_temps = h_pinned_sample_f32;
        float* h_top_ps = h_pinned_sample_f32 + max_logits;
        int32_t* h_top_ks = h_pinned_sample_i32;
        uint64_t* h_seeds = h_pinned_sample_u64;
        uint64_t* h_pos = h_pinned_sample_u64 + max_logits;
        for (int i = 0; i < num_logits; ++i) {
            h_temps[i] = req.sample_params[i].temperature;
            h_top_ps[i] = req.sample_params[i].top_p;
            h_top_ks[i] = req.sample_params[i].top_k;
            h_seeds[i] = req.sample_params[i].seed;
            h_pos[i] = req.sample_params[i].pos;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_sample_temps, h_temps, size_t(num_logits) * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_sample_top_ps, h_top_ps, size_t(num_logits) * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_sample_top_ks, h_top_ks, size_t(num_logits) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_sample_seeds, h_seeds, size_t(num_logits) * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_sample_pos, h_pos, size_t(num_logits) * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
        sample_mode = (shard.tp_size == 1 && !all_topk64) ? 2 : 1;
    }

    const bool custom_logit_idx = (num_logits != T || req.logit_indices != nullptr);
    const int cap_T = req.capture_dflash_feats ? std::min(T, std::min(max_capture_T, kSlidingWindow)) : 0;
    const int cap_src_start = T - cap_T;
    static const bool sparse_last_disabled = []() {
        const char* v = std::getenv("NVBLINK_DISABLE_SPARSE_LAST_LAYER");
        return v != nullptr && v[0] == '1';
    }();
    const bool trace_on_req = (req.trace && req.trace->enabled);
    const int last_layer_idx = cfg.num_hidden_layers - 1;
    const bool sparse_last_layer =
        !sparse_last_disabled && !trace_on_req && (!req.is_tree || is_mixed) &&
        !cfg.is_sliding[last_layer_idx] &&
        last_layer_idx > kDFlashCaptureLayers[kDFlashNumCaptureLayers - 1] &&
        weights.layers[last_layer_idx].qkvg_proj.num_segments == 4 &&
        (num_logits == 0 || (num_logits < T && T >= 32 && num_logits <= T / 2));
    const Nvfp4Matrix kv_last_slice = sparse_last_layer
        ? slice_qkvg_to_kv(weights.layers[last_layer_idx].qkvg_proj, qd, kd)
        : Nvfp4Matrix{};
    const int splits_last = (sparse_last_layer && pre_logits > 0)
        ? choose_attn_splits(pre_logits, max_logit_pos + 1, false, 1)
        : 1;

    const bool graph_eligible = use_cuda_graphs && num_logits > 0 && !req.use_sliding_chunk && !req.num_chunks && !indexed_capture &&
                                !sparse_last_layer && (req.trace == nullptr) && !req.return_top10 &&
                                (T <= 512) && (sample_mode != 2);

    // Outshine Exp 225 proportional per-group global attention splits:
    // - In graph_eligible (verify) mode, always emit into a single fixed grid (2*sm_count) so DecodeGraphKey
    //   never fragments across split counts or skew regimes (even fewer graph captures than uniform splits_global).
    // - In non-graph (packed prefill) mode, use an O(ng) analytical makespan check and fire only on skewed chunks.
    static const bool prop_splits_disabled = []() {
        const char* v = std::getenv("NVBLINK_DISABLE_PROP_SPLITS");
        return v != nullptr && v[0] == '1';
    }();
    bool use_prop_global = false;
    int prop_task_grid_x = 0;
    int num_prop_merge = 0;
    if (!prop_splits_disabled && !use_int8_kv && num_global_groups >= 2 && global_groups_ptr != nullptr && (graph_eligible || max_kv_len >= 128)) {
        const int tile_k = use_fp8_kv ? 64 : 32;
        const int ng = num_global_groups;
        std::vector<int> group_tiles(ng);
        int longest = 1;
        int shortest = INT_MAX;
        for (int i = 0; i < ng; ++i) {
            const AttnGroup& g = h_pinned_global_attn_groups[i];
            const int end_i = tree_main ? req.tree_prefix_len[g.row0] : (req.positions[g.row0 + g.count - 1] + 1);
            const int tiles_i = std::max(1, (end_i + tile_k - 1) / tile_k);
            group_tiles[i] = tiles_i;
            longest = std::max(longest, tiles_i);
            shortest = std::min(shortest, tiles_i);
        }
        const size_t max_slots = attn_scratch_elems / (size_t(q_heads) * 132);
        const int wave_ctas = std::max(1, sm_count * (use_fp8_kv && attn_bq == 8 ? 2 : 1));
        const int fixed_graph_grid = std::min(max_prop_tasks, std::max(sm_count * 2, 220));
        const int task_limit = graph_eligible ? fixed_graph_grid : max_prop_tasks;
        const bool want_search = (ng <= task_limit) && (max_kv_len >= 128) && (graph_eligible ? (longest > shortest + 4) : (longest >= 2 * shortest && longest >= 16));

        std::vector<int> best_sp;
        if (graph_eligible && ng <= task_limit) {
            const int u_sp = std::max(1, std::min(splits_global, task_limit / ng));
            size_t u_slots = (u_sp > 1) ? size_t(T) * u_sp : 0;
            if (u_slots <= max_slots) best_sp.assign(ng, u_sp);
        }

        if (want_search) {
            std::vector<int> mach;
            if (ng <= 32) mach.resize(wave_ctas);
            auto eval_plan = [&](const std::vector<int>& sp_vec, int& out_tasks, size_t& out_slots) -> double {
                out_tasks = 0;
                out_slots = 0;
                if (ng <= 32) {
                    std::fill(mach.begin(), mach.end(), 0);
                    auto cmp = [](int a, int b) { return a > b; };
                    for (int i = 0; i < ng; ++i) {
                        const int sp = sp_vec[i];
                        out_tasks += sp;
                        if (sp > 1) out_slots += size_t(h_pinned_global_attn_groups[i].count) * sp;
                        const int w = (group_tiles[i] + sp - 1) / sp + 2;
                        const int cnt = sp * kv_heads;
                        for (int c = 0; c < cnt; ++c) {
                            std::pop_heap(mach.begin(), mach.end(), cmp);
                            mach.back() += w;
                            std::push_heap(mach.begin(), mach.end(), cmp);
                        }
                    }
                    int mk = 0;
                    for (int v : mach) mk = std::max(mk, v);
                    const double merge_pen = out_slots > 0 ? (2.0 + 0.015 * double(out_slots)) : 0.0;
                    return double(mk) + merge_pen;
                }
                double total_work = 0.0;
                int max_w = 0;
                for (int i = 0; i < ng; ++i) {
                    const int sp = sp_vec[i];
                    out_tasks += sp;
                    if (sp > 1) out_slots += size_t(h_pinned_global_attn_groups[i].count) * sp;
                    const int w = (group_tiles[i] + sp - 1) / sp + 2;
                    if (w > max_w) max_w = w;
                    total_work += double(sp * kv_heads) * double(w);
                }
                const double mk = std::max(double(max_w), total_work / double(wave_ctas));
                const double merge_pen = out_slots > 0 ? (2.0 + 0.015 * double(out_slots)) : 0.0;
                return mk + merge_pen;
            };

            std::vector<int> unif_sp(ng, graph_eligible && !best_sp.empty() ? best_sp[0] : splits_global);
            int unif_tasks = 0;
            size_t unif_slots = 0;
            const double unif_score = eval_plan(unif_sp, unif_tasks, unif_slots);

            double best_score = unif_score;
            constexpr int kCands[] = {1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 64};
            std::vector<int> cur_sp(ng);
            const int s_cap = std::min(64, longest);
            const double improve_thresh = graph_eligible ? 0.96 : 0.94;
            for (int s : kCands) {
                if (s > s_cap) break;
                int tasks_cand = 0;
                size_t slots_cand = 0;
                for (int i = 0; i < ng; ++i) {
                    const int sp = std::max(1, (group_tiles[i] * s + longest - 1) / longest);
                    cur_sp[i] = sp;
                    tasks_cand += sp;
                    if (sp > 1) slots_cand += size_t(h_pinned_global_attn_groups[i].count) * sp;
                }
                if (tasks_cand > task_limit || slots_cand > max_slots) break;
                const double sc = eval_plan(cur_sp, tasks_cand, slots_cand);
                if (sc < best_score && sc < unif_score * improve_thresh) {
                    best_score = sc;
                    best_sp = cur_sp;
                }
            }
        }

        if (!best_sp.empty()) {
            int actual_tasks = 0;
            int32_t cur_slot = 0;
            if (graph_eligible) {
                for (int t = 0; t < T; ++t) h_pinned_prop_merge[t] = {t, 1, 0};
                num_prop_merge = T;
            } else {
                num_prop_merge = 0;
            }
            for (int i = 0; i < ng; ++i) {
                const AttnGroup& g = h_pinned_global_attn_groups[i];
                const int sp_cnt = best_sp[i];
                int32_t sb = 0;
                if (sp_cnt > 1) {
                    sb = cur_slot;
                    for (int r = 0; r < g.count; ++r) {
                        const int row = g.row0 + r;
                        if (graph_eligible) {
                            h_pinned_prop_merge[row] = {row, sp_cnt, cur_slot};
                        } else {
                            h_pinned_prop_merge[num_prop_merge++] = {row, sp_cnt, cur_slot};
                        }
                        cur_slot += sp_cnt;
                    }
                }
                for (int sp = 0; sp < sp_cnt; ++sp) {
                    h_pinned_prop_tasks[actual_tasks++] = {g.row0, g.count, sp, sp_cnt, sb};
                }
            }
            prop_task_grid_x = graph_eligible ? fixed_graph_grid : actual_tasks;
            if (actual_tasks > prop_task_grid_x || prop_task_grid_x > max_prop_tasks) {
                throw std::runtime_error("proportional global attention task overflow");
            }
            for (int k = actual_tasks; k < prop_task_grid_x; ++k) {
                h_pinned_prop_tasks[k] = {0, 0, 0, 1, 0};
            }
            CUDA_CHECK(cudaMemcpyAsync(
                d_global_prop_tasks, h_pinned_prop_tasks,
                size_t(prop_task_grid_x) * sizeof(GlobalAttnTask), cudaMemcpyHostToDevice, stream));
            if (num_prop_merge > 0) {
                CUDA_CHECK(cudaMemcpyAsync(
                    d_global_prop_merge, h_pinned_prop_merge,
                    size_t(num_prop_merge) * sizeof(GlobalAttnMergeItem), cudaMemcpyHostToDevice, stream));
            }
            use_prop_global = true;
        }
    }

    const int32_t* out_id_ptr = (sample_mode == 0 && shard.tp_size == 1) ? d_max_id : d_global_id;

    auto launch_body = [&]() {
        // 1. Embedding lookup + weightless RMSNorm (eps=1e-5)
        launch_nvfp4_embed(weights.embed_tokens, d_token_ids, d_x, T, true, cfg.rms_norm_eps, stream);
        if (req.trace && req.trace->enabled &&
            std::find(req.trace->record_layers.begin(), req.trace->record_layers.end(), -1) != req.trace->record_layers.end()) {
            record_trace_tensor(d_x, T - 1, H, "embed", req.trace);
        }

        // 2. 52 Decoder layers
        const bool trace_on = trace_on_req;
        const bool pre0 = !trace_on && nvfp4_can_cublaslt_preamax(weights.layers[0].qkvg_proj, T, dequant_scratch_elems);
        if (pre0) {
            uint32_t* amax_ptr = nvfp4_cublaslt_amax_ptr(d_dequant_scratch, T, H);
            CUDA_CHECK(cudaMemsetAsync(amax_ptr, 0, sizeof(uint32_t), stream));
            launch_rmsnorm(d_x, weights.layers[0].in_norm, d_h, T, H, cfg.rms_norm_eps, true, stream, amax_ptr);
        } else {
            launch_rmsnorm(d_x, weights.layers[0].in_norm, d_h, T, H, cfg.rms_norm_eps, true, stream);
        }
        const char* disable = std::getenv("NVBLINK_DISABLE_FUSED_INT4");
        const bool fuse_int4 = !trace_on && !(disable && std::strcmp(disable, "1") == 0);
        const auto& first = weights.layers.front();
        int T0 = 0;
        // Use the same eligibility bounds on both ranks even for asymmetric shards.
        int other_inter = cfg.intermediate_size - inter;
        bool use_ce_pov = shard.tp_size == 2 && comm && comm->ce_enabled && fuse_int4 &&
            !req.is_tree && req.mixed_prefill_T == 0 && !graph_eligible && T >= 256 &&
            first.qkvg_proj.quant == WeightQuant::INT4_G256 && first.qkvg_proj.int4_so &&
            first.mlp_gate_up.int4_glu_packed && 2 * std::min(inter, other_inter) >= H;
        if (use_ce_pov) {
            cudaStreamCaptureStatus capture;
            CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
            const char* pct = std::getenv("NVBLINK_POV_SPLIT_PCT");
            int split = pct ? std::clamp(std::atoi(pct), 25, 75) : 50;
            // Align T0 to the 128-row prefill MMA token tile (256..2048 -> 128..1024).
            T0 = std::clamp((T * split / 100 + 64) & ~127, 128, T - 128);
            // Reserve the smaller device's 64 MiB budget for either shard's
            // largest activation, FP32 group sums, scales, maxima and padding.
            size_t rows = (std::max(T0, T - T0) + 7) & ~7;
            size_t k = std::max({H, qd, inter, other_inter});
            use_ce_pov = capture == cudaStreamCaptureStatusNone && H <= 8192 && H % 256 == 0 &&
                qd <= 8192 && qd % 256 == 0 && kd % 4 == 0 &&
                rows * (k + k / 64 + 8) + 1024 <= (64ULL << 20);
        }
        bool next_qkvg_int4_ready = false;
        bool next_qkvg_has_amax = pre0;
        bool last_layer_gathered = false;
        for (int i = 0; i < cfg.num_hidden_layers; ++i) {
            const LayerWeights& L = weights.layers[i];
            const bool sliding = cfg.is_sliding[i];
            const int kv_layer = sliding ? cfg.local_layer_idx[i] : cfg.global_layer_idx[i];

            // Final global layer with fewer logit rows than T: project & store K/V for all T tokens,
            // then run Q/G, global attention, o_proj, and MLP ONLY on the num_logits output rows.
            if (sparse_last_layer && i == last_layer_idx) {
                // K/V of the T_pre prefill rows (T_pre == T unless mixed). Mixed verify rows are all logit
                // rows, so their K/V come from the full qkvg projection on the gathered rows below.
                if (next_qkvg_int4_ready) {
                    // Previous layer already projected directly into d_qkvg (never set for a mixed forward:
                    // the sparse layer needs the gathered normalized d_h whenever num_logits > 0).
                } else if (next_qkvg_has_amax) {
                    launch_cublaslt_nvfp4_preamax(kv_last_slice, d_h, d_qkvg, T_pre, d_dequant_scratch, dequant_scratch_elems, cublas, stream);
                } else {
                    launch_nvfp4_linear(kv_last_slice, d_h, d_qkvg, T_pre, d_dequant_scratch, dequant_scratch_elems, cublas, stream);
                }
                TreeVerifySpec empty_tree{};
                launch_qk_norm_rope_kv_store(
                    d_qkvg, nullptr, d_slots, d_positions, T_pre, /*q_heads=*/0, kv_heads, kv_layer,
                    false, 0.0f, cfg.rms_norm_eps, cfg.qk_scale_factor,
                    cache, SlidingChunkBuffer{}, stream, empty_tree);
                if (num_logits == 0) {
                    break;
                }
                launch_gather_rows_bf16(d_h, d_logit_indices, d_o_out, num_logits, H, stream);
                launch_gather_rows_bf16(d_x, d_logit_indices, d_final_h, num_logits, H, stream);
                CUDA_CHECK(cudaMemcpyAsync(d_x, d_final_h, size_t(num_logits) * H * sizeof(bf16), cudaMemcpyDeviceToDevice, stream));

                launch_nvfp4_linear(L.qkvg_proj, d_o_out, d_qkvg, num_logits, d_dequant_scratch, dequant_scratch_elems, cublas, stream);
                if (!is_mixed) {
                    launch_qk_norm_rope_kv_store(
                        d_qkvg, d_q, d_logit_slots, d_logit_positions, num_logits, q_heads, kv_heads, kv_layer,
                        false, 0.0f, cfg.rms_norm_eps, cfg.qk_scale_factor,
                        cache, SlidingChunkBuffer{}, stream, empty_tree);
                    launch_attention_gqa16(
                        d_q, d_attn_out, d_logit_slots, d_logit_positions, num_logits, q_heads, kv_layer,
                        false, cache, SlidingChunkBuffer{}, splits_last,
                        d_attn_scratch, stream, 1, empty_tree, nullptr, 0);
                } else {
                    if (pre_logits > 0) {
                        launch_qk_norm_rope_kv_store(
                            d_qkvg, d_q, d_logit_slots, d_logit_positions, pre_logits, q_heads, kv_heads, kv_layer,
                            false, 0.0f, cfg.rms_norm_eps, cfg.qk_scale_factor,
                            cache, SlidingChunkBuffer{}, stream, empty_tree);
                        launch_attention_gqa16(
                            d_q, d_attn_out, d_logit_slots, d_logit_positions, pre_logits, q_heads, kv_layer,
                            false, cache, SlidingChunkBuffer{}, splits_last,
                            d_attn_scratch, stream, 1, empty_tree, nullptr, 0);
                    }
                    TreeVerifySpec last_tree = tree;
                    last_tree.tree_layer = i;
                    const size_t qrow = size_t(q_heads) * kHeadDim;
                    const bf16* qkvg_dec = d_qkvg + size_t(pre_logits) * (2 * qd + 2 * kd);
                    // INT8 Q is planar: reuse d_q at offset 0 (prefill-logit attention above already consumed rows [0, pre_logits)).
                    __half* q_dec = use_int8_kv ? d_q
                                  : use_fp8_kv ? reinterpret_cast<__half*>(reinterpret_cast<uint8_t*>(d_q) + size_t(pre_logits) * qrow)
                                               : d_q + size_t(pre_logits) * qrow;
                    bf16* attn_out_dec = d_attn_out + size_t(pre_logits) * qrow;
                    launch_qk_norm_rope_kv_store(
                        qkvg_dec, q_dec, d_slots + T_pre, d_positions + T_pre, T_dec, q_heads, kv_heads, kv_layer,
                        false, 0.0f, cfg.rms_norm_eps, cfg.qk_scale_factor,
                        cache, SlidingChunkBuffer{}, stream, last_tree);
                    launch_attention_gqa16(
                        q_dec, attn_out_dec, d_slots + T_pre, d_positions + T_pre, T_dec, q_heads, kv_layer,
                        false, cache, SlidingChunkBuffer{}, splits_dec_global,
                        d_attn_scratch, stream, attn_bq_dec, last_tree, dec_global_groups_ptr, num_dec_global_groups);
                }
                launch_attention_gate(d_qkvg, d_attn_out, d_gated, num_logits, qd, kd, stream);
                launch_nvfp4_linear(L.o_proj, d_gated, d_o_out, num_logits, d_dequant_scratch, dequant_scratch_elems, cublas, stream);
                if (shard.tp_size == 2) {
                    launch_allreduce_bf16_2gpu(*comm, shard.rank, d_o_out, d_o_out, num_logits * H, stream);
                }
                launch_post_norm_res_pre_norm(
                    d_x, d_o_out, L.post_attn_norm, L.pre_ff_norm, d_h,
                    num_logits, H, cfg.post_norm_eps, cfg.rms_norm_eps, stream);
                launch_nvfp4_linear(L.mlp_gate_up, d_h, d_gate_up, num_logits, d_dequant_scratch, dequant_scratch_elems, cublas, stream);
                launch_swiglu(d_gate_up, d_mlp_mid, num_logits, inter, stream);
                launch_nvfp4_linear(L.mlp_down, d_mlp_mid, d_mlp_out, num_logits, d_dequant_scratch, dequant_scratch_elems, cublas, stream);
                if (shard.tp_size == 2) {
                    launch_allreduce_bf16_2gpu(*comm, shard.rank, d_mlp_out, d_mlp_out, num_logits * H, stream);
                }
                launch_post_norm_res(d_x, d_mlp_out, L.post_ff_norm, num_logits, H, cfg.post_norm_eps, stream);
                last_layer_gathered = true;
                break;
            }

            if (next_qkvg_int4_ready) {
                // Previous layer already projected directly into d_qkvg.
            } else if (next_qkvg_has_amax) {
                launch_cublaslt_nvfp4_preamax(L.qkvg_proj, d_h, d_qkvg, T, d_dequant_scratch, dequant_scratch_elems, cublas, stream);
            } else {
                launch_nvfp4_linear(L.qkvg_proj, d_h, d_qkvg, T, d_dequant_scratch, dequant_scratch_elems, cublas, stream);
            }

            SlidingChunkBuffer layer_chunk = sliding ? chunk : SlidingChunkBuffer{};
            TreeVerifySpec layer_tree = tree;
            layer_tree.tree_layer = i;
            // Attention over the first T_pre rows (all T rows unless mixed). For a mixed request this is
            // the packed prefill part and carries no tree spec.
            const TreeVerifySpec pre_tree = is_mixed ? TreeVerifySpec{} : layer_tree;
            launch_qk_norm_rope_kv_store(
                d_qkvg, d_q, d_slots, d_positions, T_pre, q_heads, kv_heads, kv_layer,
                sliding, cfg.layer_rope_theta[i], cfg.rms_norm_eps, cfg.qk_scale_factor,
                cache, layer_chunk, stream, pre_tree);
            // Final global layer with no logits/trace/capture: K/V are now stored, remaining ops are dead.
            if (num_logits == 0 && !trace_on && !sliding &&
                i == cfg.num_hidden_layers - 1 &&
                i > kDFlashCaptureLayers[kDFlashNumCaptureLayers - 1]) {
                break;
            }

            // Staged Forge-style INT8 prefill attention (non-tree, non-mixed packed chunks only).
            const bool staged = use_int8_kv && !req.is_tree && !is_mixed && chunk.k &&
                  launch_staged_int8(reinterpret_cast<const uint8_t*>(d_q), d_attn_out, d_slots, d_positions,
                                     T_pre, q_heads, kv_layer, sliding, cache, chunk, d_attn_scratch,
                                     attn_scratch_elems * sizeof(float), sm_count, stream);
            if (!staged) {
                launch_attention_gqa16(
                    d_q, d_attn_out, d_slots, d_positions, T_pre, q_heads, kv_layer,
                    sliding, cache, layer_chunk,
                    sliding ? splits_sliding : (use_prop_global ? 1 : splits_global),
                    d_attn_scratch, stream, sliding ? attn_bq : global_bq, pre_tree,
                    sliding ? groups_ptr : global_groups_ptr,
                    sliding ? num_attn_groups : num_global_groups,
                    (!sliding && use_prop_global) ? d_global_prop_tasks : nullptr,
                    (!sliding && use_prop_global) ? prop_task_grid_x : 0,
                    (!sliding && use_prop_global) ? d_global_prop_merge : nullptr,
                    (!sliding && use_prop_global) ? num_prop_merge : 0);
            }

            if (sliding && layer_chunk.k != nullptr && use_int8_kv) {
                if (layer_chunk.num_segs) {
                    for (int s = 0; s < layer_chunk.num_segs; ++s) {
                        const auto& c = layer_chunk.segs[s];
                        launch_commit_sliding_chunk_int8(reinterpret_cast<const uint8_t*>(layer_chunk.k), reinterpret_cast<const uint8_t*>(layer_chunk.v),
                            max_T, c.row0, reinterpret_cast<uint8_t*>(d_local_ring), req.chunks[s].slot, kv_layer, kv_heads, c.start_pos, c.len, stream);
                    }
                } else {
                    launch_commit_sliding_chunk_int8(reinterpret_cast<const uint8_t*>(layer_chunk.k), reinterpret_cast<const uint8_t*>(layer_chunk.v),
                        max_T, 0, reinterpret_cast<uint8_t*>(d_local_ring), req.chunk_slot, kv_layer, kv_heads, req.chunk_start_pos, T, stream);
                }
            } else if (sliding && layer_chunk.k != nullptr) {
                if (layer_chunk.num_segs) {
                    for (int s = 0; s < layer_chunk.num_segs; ++s) {
                        const auto& c = layer_chunk.segs[s];
                        size_t off = size_t(c.row0) * kv_heads * kHeadDim;
                        const __half* kp = use_fp8_kv ? reinterpret_cast<const __half*>(reinterpret_cast<const uint8_t*>(layer_chunk.k) + off) : layer_chunk.k + off;
                        const __half* vp = use_fp8_kv ? reinterpret_cast<const __half*>(reinterpret_cast<const uint8_t*>(layer_chunk.v) + size_t(c.v_blk0) * kv_heads * 2048) : layer_chunk.v + off;
                        launch_commit_sliding_chunk_to_ring(kp, vp, d_local_ring, req.chunks[s].slot, kv_layer, kv_heads, c.start_pos, c.len, stream, use_fp8_kv);
                    }
                } else {
                    launch_commit_sliding_chunk_to_ring(layer_chunk.k, layer_chunk.v, d_local_ring, req.chunk_slot, kv_layer,
                        kv_heads, req.chunk_start_pos, T, stream, use_fp8_kv);
                }
            }

            if (is_mixed) {
                // Verify tree rows [T_pre, T): tree-local metadata, K/V into tree scratch, own bq/splits.
                const size_t qrow = size_t(q_heads) * kHeadDim;
                const bf16* qkvg_dec = d_qkvg + size_t(T_pre) * (2 * qd + 2 * kd);
                // INT8 Q is planar with a fixed row capacity: a row offset would also shift the scale plane.
                // Prefill attention over rows [0, T_pre) was issued earlier on this stream, so rows [0, T_dec) are free.
                __half* q_dec = use_int8_kv ? d_q
                              : use_fp8_kv ? reinterpret_cast<__half*>(reinterpret_cast<uint8_t*>(d_q) + size_t(T_pre) * qrow)
                                           : d_q + size_t(T_pre) * qrow;
                bf16* attn_out_dec = d_attn_out + size_t(T_pre) * qrow;
                launch_qk_norm_rope_kv_store(
                    qkvg_dec, q_dec, d_slots + T_pre, d_positions + T_pre, T_dec, q_heads, kv_heads, kv_layer,
                    sliding, cfg.layer_rope_theta[i], cfg.rms_norm_eps, cfg.qk_scale_factor,
                    cache, SlidingChunkBuffer{}, stream, layer_tree);
                launch_attention_gqa16(
                    q_dec, attn_out_dec, d_slots + T_pre, d_positions + T_pre, T_dec, q_heads, kv_layer,
                    sliding, cache, SlidingChunkBuffer{}, sliding ? splits_dec_sliding : splits_dec_global,
                    d_attn_scratch, stream, attn_bq_dec, layer_tree,
                    sliding ? nullptr : dec_global_groups_ptr, sliding ? 0 : num_dec_global_groups);
            }

            bool trace_next_norm = false;
            if (use_ce_pov) {
                // The fused MLP never materializes gate/up. Both exchanges reuse
                // its storage, with disjoint row ranges for the two parts.
                bf16* peer = d_gate_up;
                CeArHandle oh[2], mh[2];
                for (int p = 0; p < 2; ++p) {
                    int row = p ? T0 : 0, len = p ? T - T0 : T0;
                    size_t off = size_t(row) * H;
                    if (!launch_attention_gate_int4_linear(
                            L.o_proj, d_qkvg + size_t(row) * (2 * qd + 2 * kd),
                            d_attn_out + size_t(row) * qd, d_o_out + off, len, qd, kd,
                            d_dequant_scratch, dequant_scratch_elems, stream))
                        throw std::runtime_error("overlapped prefill requires fused attention projection");
                    oh[p] = launch_ce_allreduce_start(*comm, shard.rank, d_o_out + off, peer + off,
                                                       size_t(len) * H * sizeof(bf16), stream);
                }
                for (int p = 0; p < 2; ++p) {
                    int row = p ? T0 : 0, len = p ? T - T0 : T0;
                    size_t off = size_t(row) * H;
                    finish_ce_allreduce_parts(oh[p], stream);
                    if (!launch_fused_mlp_int4(
                            L.mlp_gate_up, L.mlp_down, d_x + off, d_o_out + off, L.post_attn_norm, L.pre_ff_norm,
                            d_mlp_mid + size_t(row) * inter, d_mlp_out + off, len, H, inter,
                            cfg.post_norm_eps, cfg.rms_norm_eps, d_dequant_scratch, dequant_scratch_elems,
                            stream, nullptr, peer + off))
                        throw std::runtime_error("overlapped prefill requires fused MLP");
                    // The ready event follows the last read of this part's peer buffer.
                    mh[p] = launch_ce_allreduce_start(*comm, shard.rank, d_mlp_out + off, peer + off,
                                                       size_t(len) * H * sizeof(bf16), stream);
                }
                next_qkvg_int4_ready = false;
                next_qkvg_has_amax = false;
                for (int p = 0; p < 2; ++p) {
                    int row = p ? T0 : 0, len = p ? T - T0 : T0;
                    size_t off = size_t(row) * H;
                    finish_ce_allreduce_parts(mh[p], stream);
                    if (i == last_layer_idx) {
                        launch_post_norm_res_peer(d_x + off, d_mlp_out + off, peer + off,
                                                  L.post_ff_norm, len, H, cfg.post_norm_eps, stream);
                        continue;
                    }
                    const auto& next = weights.layers[i + 1];
                    bool sparse = sparse_last_layer && i + 1 == last_layer_idx;
                    if (sparse && num_logits > 0) {
                        launch_post_norm_res_pre_norm_peer(
                            d_x + off, d_mlp_out + off, peer + off, L.post_ff_norm, next.in_norm, d_h + off,
                            len, H, cfg.post_norm_eps, cfg.rms_norm_eps, stream);
                    } else {
                        const auto& proj = sparse ? kv_last_slice : next.qkvg_proj;
                        if (!launch_post_norm_res_pre_norm_int4_linear(
                                proj, d_x + off, d_mlp_out + off, L.post_ff_norm, next.in_norm,
                                d_qkvg + size_t(row) * proj.N, len, H, cfg.post_norm_eps, cfg.rms_norm_eps,
                                d_dequant_scratch, dequant_scratch_elems, stream, peer + off))
                            throw std::runtime_error("overlapped prefill requires fused QKVG projection");
                        next_qkvg_int4_ready = true;
                    }
                }
            } else {
                if (fuse_int4 && launch_attention_gate_int4_linear(
                        L.o_proj, d_qkvg, d_attn_out, d_o_out, T, qd, kd,
                        d_dequant_scratch, dequant_scratch_elems, stream)) {
                } else if (!trace_on && nvfp4_can_cublaslt_preamax(L.o_proj, T, dequant_scratch_elems)) {
                    uint32_t* amax_ptr = nvfp4_cublaslt_amax_ptr(d_dequant_scratch, T, qd);
                    CUDA_CHECK(cudaMemsetAsync(amax_ptr, 0, sizeof(uint32_t), stream));
                    launch_attention_gate(d_qkvg, d_attn_out, d_gated, T, qd, kd, stream, amax_ptr);
                    launch_cublaslt_nvfp4_preamax(L.o_proj, d_gated, d_o_out, T, d_dequant_scratch, dequant_scratch_elems, cublas, stream);
                } else {
                    launch_attention_gate(d_qkvg, d_attn_out, d_gated, T, qd, kd, stream);
                    launch_nvfp4_linear(L.o_proj, d_gated, d_o_out, T, d_dequant_scratch, dequant_scratch_elems, cublas, stream);
                }
                if (shard.tp_size == 2) {
                    launch_allreduce_bf16_2gpu(*comm, shard.rank, d_o_out, d_o_out, T * H, stream);
                }

                if (fuse_int4 && launch_fused_mlp_int4(
                        L.mlp_gate_up, L.mlp_down, d_x, d_o_out, L.post_attn_norm, L.pre_ff_norm,
                        d_mlp_mid, d_mlp_out, T, H, inter, cfg.post_norm_eps, cfg.rms_norm_eps,
                        d_dequant_scratch, dequant_scratch_elems, stream)) {
                } else if (!trace_on && launch_l2_sliced_mlp_nvfp4(
                        L.mlp_gate_up, L.mlp_down, d_x, d_o_out, L.post_attn_norm, L.pre_ff_norm,
                        d_gate_up, d_mlp_out, T, H, inter, cfg.post_norm_eps, cfg.rms_norm_eps,
                        d_dequant_scratch, dequant_scratch_elems, cublas, stream)) {
                } else {
                    if (!trace_on && launch_post_norm_res_pre_norm_nvfp4_linear(
                            L.mlp_gate_up, d_x, d_o_out, L.post_attn_norm, L.pre_ff_norm, d_gate_up,
                            T, H, cfg.post_norm_eps, cfg.rms_norm_eps, d_dequant_scratch,
                            dequant_scratch_elems, cublas, stream)) {
                    } else if (!trace_on && nvfp4_can_cublaslt_preamax(L.mlp_gate_up, T, dequant_scratch_elems)) {
                        uint32_t* amax_ptr = nvfp4_cublaslt_amax_ptr(d_dequant_scratch, T, H);
                        CUDA_CHECK(cudaMemsetAsync(amax_ptr, 0, sizeof(uint32_t), stream));
                        launch_post_norm_res_pre_norm(
                            d_x, d_o_out, L.post_attn_norm, L.pre_ff_norm, d_h,
                            T, H, cfg.post_norm_eps, cfg.rms_norm_eps, stream, amax_ptr);
                        launch_cublaslt_nvfp4_preamax(L.mlp_gate_up, d_h, d_gate_up, T, d_dequant_scratch, dequant_scratch_elems, cublas, stream);
                    } else {
                        launch_post_norm_res_pre_norm(
                            d_x, d_o_out, L.post_attn_norm, L.pre_ff_norm, d_h,
                            T, H, cfg.post_norm_eps, cfg.rms_norm_eps, stream);
                        launch_nvfp4_linear(L.mlp_gate_up, d_h, d_gate_up, T, d_dequant_scratch, dequant_scratch_elems, cublas, stream);
                    }

                    if (!trace_on && launch_swiglu_nvfp4_linear(
                            L.mlp_down, d_gate_up, d_mlp_out, T, inter, d_dequant_scratch,
                            dequant_scratch_elems, cublas, stream)) {
                    } else {
                        launch_swiglu(d_gate_up, d_mlp_mid, T, inter, stream);
                        launch_nvfp4_linear(L.mlp_down, d_mlp_mid, d_mlp_out, T, d_dequant_scratch, dequant_scratch_elems, cublas, stream);
                    }
                }
                if (shard.tp_size == 2) {
                    launch_allreduce_bf16_2gpu(*comm, shard.rank, d_mlp_out, d_mlp_out, T * H, stream);
                }

                if (!trace_on && i + 1 < cfg.num_hidden_layers) {
                    const Nvfp4Matrix& next_qkvg = (sparse_last_layer && i + 1 == last_layer_idx)
                        ? kv_last_slice
                        : weights.layers[i + 1].qkvg_proj;
                    // A mixed sparse-final-layer slice projects only T_pre rows, so its amax cannot be fused here.
                    const bool mixed_sparse_next = is_mixed && sparse_last_layer && i + 1 == last_layer_idx;
                    const bool pre_next = !mixed_sparse_next && nvfp4_can_cublaslt_preamax(next_qkvg, T, dequant_scratch_elems);
                    uint32_t* next_amax = nullptr;
                    if (pre_next) {
                        next_amax = nvfp4_cublaslt_amax_ptr(d_dequant_scratch, T, H);
                        CUDA_CHECK(cudaMemsetAsync(next_amax, 0, sizeof(uint32_t), stream));
                    }
                    // Sparse logits gather normalized d_h again after storing KV. Otherwise
                    // d_qkvg is dead here and capture only reads the updated residual d_x.
                    next_qkvg_int4_ready = fuse_int4 &&
                        !(sparse_last_layer && i + 1 == last_layer_idx && num_logits > 0) &&
                        launch_post_norm_res_pre_norm_int4_linear(
                            next_qkvg, d_x, d_mlp_out, L.post_ff_norm, weights.layers[i + 1].in_norm,
                            d_qkvg, T, H, cfg.post_norm_eps, cfg.rms_norm_eps,
                            d_dequant_scratch, dequant_scratch_elems, stream);
                    if (!next_qkvg_int4_ready)
                        launch_post_norm_res_pre_norm(
                            d_x, d_mlp_out, L.post_ff_norm, weights.layers[i + 1].in_norm, d_h,
                            T, H, cfg.post_norm_eps, cfg.rms_norm_eps, stream, next_amax);
                    next_qkvg_has_amax = pre_next;
                } else {
                    launch_post_norm_res(d_x, d_mlp_out, L.post_ff_norm, T, H, cfg.post_norm_eps, stream);
                    trace_next_norm = trace_on && i + 1 < cfg.num_hidden_layers;
                    next_qkvg_has_amax = false;
                }
            }

            if (cap_T > 0) {
                for (int cs = 0; cs < kDFlashNumCaptureLayers; ++cs) {
                    if (i == kDFlashCaptureLayers[cs]) {
                        if (indexed_capture)
                            launch_copy_capture_layer_indexed(d_x, d_capture_indices, d_capture_feats, req.num_capture_rows, H, cs, kDFlashNumCaptureLayers, stream);
                        else
                            launch_copy_capture_layer(d_x, d_capture_feats, cap_src_start, cap_T, H, cs, kDFlashNumCaptureLayers, stream);
                        break;
                    }
                }
            }

            if (req.trace && req.trace->enabled &&
                std::find(req.trace->record_layers.begin(), req.trace->record_layers.end(), i) != req.trace->record_layers.end()) {
                record_trace_tensor(d_x, T - 1, H, "layer_" + std::to_string(i), req.trace);
            }
            if (trace_next_norm) {
                launch_rmsnorm(d_x, weights.layers[i + 1].in_norm, d_h, T, H, cfg.rms_norm_eps, true, stream);
            }
        }

        // 3. Final PLAIN RMSNorm (gain = w, NOT 1+w!)
        if (num_logits > 0) {
        const bf16* norm_in = d_x;
        if (custom_logit_idx && !last_layer_gathered) {
            launch_gather_rows_bf16(d_x, d_logit_indices, d_h, num_logits, H, stream);
            norm_in = d_h;
        }
        launch_rmsnorm(norm_in, weights.final_norm, d_final_h, num_logits, H, cfg.rms_norm_eps, false, stream);
        if (req.trace && req.trace->enabled &&
            std::find(req.trace->record_layers.begin(), req.trace->record_layers.end(), 999) != req.trace->record_layers.end()) {
            record_trace_tensor(d_final_h, num_logits - 1, H, "final_norm", req.trace);
        }

        // 4. LM head + softcap argmax / stochastic sampling
        launch_nvfp4_linear(weights.lm_head, d_final_h, d_logits, num_logits, d_dequant_scratch, dequant_scratch_elems, cublas, stream);

        if (sample_mode == 0) {
            launch_logit_softcap_argmax(
                d_logits, d_max_val, d_max_id, nullptr, num_logits, shard.local_vocab,
                shard.vocab_start, cfg.output_multiplier, cfg.final_logit_softcapping, stream);
            if (shard.tp_size == 2) {
                launch_argmax_reduce_2gpu(*comm, shard.rank, d_max_val, d_max_id, d_global_id, num_logits, stream);
            }
        } else if (sample_mode == 2) {
            launch_sample_full_vocab_tp1(
                d_logits, num_logits, shard.local_vocab, shard.vocab_start,
                cfg.output_multiplier, cfg.final_logit_softcapping,
                d_sample_temps, d_sample_top_ps, d_sample_top_ks, d_sample_seeds, d_sample_pos,
                d_global_id, stream);
        } else {
            launch_logit_softcap_topk64(
                d_logits, d_topk_vals, d_topk_ids, num_logits, shard.local_vocab, shard.vocab_start,
                cfg.output_multiplier, cfg.final_logit_softcapping, stream);
            const float* vals_ptr = d_topk_vals;
            const int32_t* ids_ptr = d_topk_ids;
            if (shard.tp_size == 2) {
                launch_top64_reduce_2gpu(
                    *comm, shard.rank, d_topk_vals, d_topk_ids,
                    d_global_topk_vals, d_global_topk_ids, num_logits, stream);
                vals_ptr = d_global_topk_vals;
                ids_ptr = d_global_topk_ids;
            }
            if (sample_mode == 1) {
                launch_sample_from_topk(
                    vals_ptr, ids_ptr, 64,
                    d_sample_temps, d_sample_top_ps, d_sample_top_ks, d_sample_seeds, d_sample_pos,
                    d_global_id, num_logits, stream);
            }
        }
        }
    };

    if (graph_eligible) {
        DecodeGraphKey key{T, num_logits, splits_sliding, use_prop_global ? 0 : splits_global,
                           use_prop_global ? prop_task_grid_x : 0, attn_bq, sample_mode,
                           custom_logit_idx, req.capture_dflash_feats, req.is_tree,
                           kv_mode, global_bq, num_global_groups};
        auto& entry = decode_graphs[key];
        ++entry.hits;
        if (entry.exec != nullptr) {
            CUDA_CHECK(cudaGraphLaunch(entry.exec, stream));
        } else if (entry.hits >= 2 && decode_graphs.size() <= 256) {
            // Capture on 2nd hit (1st hit warmed cuBLASLt plan cache)
            bool prev_tune = cublas.enable_autotune;
            cublas.enable_autotune = false;
            cudaGraph_t graph = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            launch_body();
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            cublas.enable_autotune = prev_tune;
            CUDA_CHECK(cudaGraphInstantiate(&entry.exec, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(graph));
            CUDA_CHECK(cudaGraphLaunch(entry.exec, stream));
        } else {
            launch_body();
        }
    } else {
        launch_body();
    }

    // Optional top-10 logits extraction (used for --verify-ref)
    std::vector<std::pair<int32_t, float>> local_top10;
    if (num_logits > 0 && req.return_top10) {
        float* d_sc = reinterpret_cast<float*>(d_attn_scratch); // reuse scratch (>= 202048 floats)
        const bf16* last_row = d_logits + size_t(num_logits - 1) * shard.local_vocab;
        int blocks = (shard.local_vocab + 255) / 256;
        softcap_row_to_f32_kernel<<<blocks, 256, 0, stream>>>(
            last_row, d_sc, shard.local_vocab, cfg.output_multiplier, cfg.final_logit_softcapping);
        std::vector<float> h_logits(shard.local_vocab);
        CUDA_CHECK(cudaMemcpyAsync(h_logits.data(), d_sc, size_t(shard.local_vocab) * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<int32_t> order(shard.local_vocab);
        std::iota(order.begin(), order.end(), 0);
        int k = std::min(10, shard.local_vocab);
        std::partial_sort(order.begin(), order.begin() + k, order.end(),
                          [&](int32_t a, int32_t b) { return h_logits[a] > h_logits[b]; });
        for (int j = 0; j < k; ++j) {
            local_top10.emplace_back(shard.vocab_start + order[j], h_logits[order[j]]);
        }
        if (shard.tp_size == 2) {
            float send_buf[20];
            float recv_buf[20];
            for (int j = 0; j < 10; ++j) {
                send_buf[2 * j] = (j < (int)local_top10.size()) ? float(local_top10[j].first) : -1.0f;
                send_buf[2 * j + 1] = (j < (int)local_top10.size()) ? local_top10[j].second : -1e30f;
            }
            comm->exchange_f32_host(shard.rank, send_buf, recv_buf, 20);
            if (shard.rank == 0) {
                for (int j = 0; j < 10; ++j) {
                    int32_t tid = static_cast<int32_t>(std::llround(recv_buf[2 * j]));
                    if (tid >= 0) local_top10.emplace_back(tid, recv_buf[2 * j + 1]);
                }
                std::sort(local_top10.begin(), local_top10.end(),
                          [](const auto& a, const auto& b) { return a.second > b.second; });
                if (local_top10.size() > 10) local_top10.resize(10);
            }
        }
    }

    if (shard.rank == 0 && out_result != nullptr) {
        if (num_logits == 0) {
            out_result->argmax_ids.clear();
            out_result->topk64_vals.clear();
            out_result->topk64_ids.clear();
            CUDA_CHECK(cudaStreamSynchronize(stream));
        } else if (req.return_topk64) {
            const float* vals_ptr = (shard.tp_size == 2) ? d_global_topk_vals : d_topk_vals;
            const int32_t* ids_ptr = (shard.tp_size == 2) ? d_global_topk_ids : d_topk_ids;
            out_result->topk64_vals.resize(size_t(num_logits) * 64);
            out_result->topk64_ids.resize(size_t(num_logits) * 64);
            CUDA_CHECK(cudaMemcpyAsync(out_result->topk64_vals.data(), vals_ptr, size_t(num_logits) * 64 * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(out_result->topk64_ids.data(), ids_ptr, size_t(num_logits) * 64 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            out_result->argmax_ids.resize(num_logits);
            for (int i = 0; i < num_logits; ++i) out_result->argmax_ids[i] = out_result->topk64_ids[size_t(i) * 64];
        } else {
            out_result->argmax_ids.resize(num_logits);
            CUDA_CHECK(cudaMemcpyAsync(
                out_result->argmax_ids.data(), out_id_ptr,
                size_t(num_logits) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        if (req.return_top10) {
            out_result->top10 = std::move(local_top10);
        }
    } else {
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

void GlimmerWorker::commit_tree_kv(const std::vector<TreeCommitItem>& items) {
    if (items.empty()) return;
    if (items.size() > size_t(max_tree_T)) throw std::invalid_argument("too many tree KV commits");
    for (const auto& item : items) {
        if (item.src_row < 0 || item.src_row >= max_tree_T || item.slot < 0 || item.slot >= max_batch || item.pos < 0)
            throw std::invalid_argument("invalid tree KV commit");
    }
    CUDA_CHECK(cudaSetDevice(device_id));
    std::memcpy(h_pinned_tree_commits, items.data(), items.size() * sizeof(TreeCommitItem));
    CUDA_CHECK(cudaMemcpyAsync(d_tree_commits, h_pinned_tree_commits, items.size() * sizeof(TreeCommitItem),
                               cudaMemcpyHostToDevice, stream));
    AttentionCache cache{};
    cache.global_pool = d_global_pool;
    cache.local_ring = d_local_ring;
    cache.block_table = d_block_table;
    cache.max_blocks_per_slot = max_blocks_per_slot;
    cache.local_kv_heads = shard.local_kv_heads;
    cache.fp8_kv = use_fp8_kv;
    cache.kv_mode = kv_mode;
    cache.q_rows_cap = max_T;
    cache.chunk_rows_cap = max_T;
    launch_commit_tree_kv(d_tree_k, d_tree_v, max_tree_T, d_tree_commits, int(items.size()), cache, stream);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

// ------------------------- GlimmerEngine -------------------------

GlimmerEngine::~GlimmerEngine() {
    destroy();
}

void GlimmerEngine::init(const EngineOptions& opts) {
    opts_ = opts;
    if (opts_.devices.empty() || opts_.devices.size() > 2) {
        throw std::invalid_argument("GlimmerEngine supports 1 or 2 devices per replica");
    }
    tp_size_ = static_cast<int>(opts_.devices.size());
    cfg_ = GlimmerConfig::load(opts_.model_dir);
    max_context_ = std::min(opts_.max_context, cfg_.max_position_embeddings);
    // Bind this startup thread to a replica device before any CUDA call so helpers that query
    // or restore the current device never initialize an unselected GPU (such as ordinal 0).
    CUDA_CHECK(cudaSetDevice(opts_.devices.front()));
    // KV mode, selected once per replica from the device capabilities (see kv_int8_device_ok):
    //   every device is cc 8.6 / 8.7 / 8.9 -> INT4/INT8 unless NVBLINK_DISABLE_INT8_KV=1
    //   otherwise (and with INT8 disabled)  -> legacy selection: FP8 if all >= sm_89 and not disabled, else FP16
    // Real INT8 KV kernels are compiled for all sm_8x images (including sm_80), so any sm_8x image loaded
    // on an sm_86/87/89 device executes real kernels, while sm_90+/Blackwell keep legacy selection untouched.
    const bool int8_disabled = [] { const char* v = std::getenv("NVBLINK_DISABLE_INT8_KV"); return v && std::strcmp(v, "1") == 0; }();
    bool fp8_ok = std::getenv("NVBLINK_DISABLE_FP8_KV") == nullptr;
    bool enable_dflash_fp8_kv = fp8_ok;
    bool all_ge_89 = true, all_int8_cc = true;
    for (int dev : opts_.devices) {
        int major = 0, minor = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
        all_ge_89 = all_ge_89 && (major > 8 || (major == 8 && minor >= 9));
        all_int8_cc = all_int8_cc && kv_int8_device_ok(major, minor);
        enable_dflash_fp8_kv = enable_dflash_fp8_kv && (major >= 12);
    }
    int kv_mode_sel = KV_FP16;
    if (all_int8_cc && !int8_disabled) kv_mode_sel = KV_INT4_INT8;
    else if (fp8_ok && all_ge_89) kv_mode_sel = KV_FP8;

    // Determine TP=2 rank0 split fraction (heterogeneous bandwidth-weighted when auto!)
    float rank0_frac = 0.5f;
    if (tp_size_ == 2) {
        if (opts_.tp_split > 0.0f && opts_.tp_split < 1.0f) {
            rank0_frac = opts_.tp_split;
        } else {
            float bw0 = probe_gpu_bandwidth_gbps(opts_.devices[0]);
            float bw1 = probe_gpu_bandwidth_gbps(opts_.devices[1]);
            if (bw0 > 1.0f && bw1 > 1.0f) {
                float raw_frac = bw0 / (bw0 + bw1);
                // Check VRAM bounds so neither card gets squeezed out of KV headroom
                size_t free0 = 0, tot0 = 0, free1 = 0, tot1 = 0;
                CUDA_CHECK(cudaSetDevice(opts_.devices[0]));
                CUDA_CHECK(cudaMemGetInfo(&free0, &tot0));
                CUDA_CHECK(cudaSetDevice(opts_.devices[1]));
                CUDA_CHECK(cudaMemGetInfo(&free1, &tot1));
                // If the faster card has <=16GB VRAM (e.g. A4000 15.6GB), cap its weight share at 0.56
                float min_frac = (tot1 < 18ULL * 1024 * 1024 * 1024) ? 0.44f : 0.35f;
                float max_frac = (tot0 < 18ULL * 1024 * 1024 * 1024) ? 0.56f : 0.65f;
                rank0_frac = std::clamp(raw_frac, min_frac, max_frac);
                // If within 5% of 0.50 (homogeneous pair), keep exact 0.50
                if (std::fabs(rank0_frac - 0.5f) < 0.04f) rank0_frac = 0.5f;
            }
            if (opts_.verbose) {
                std::fprintf(stderr, "[nvblink] TP=2 bandwidth probe: GPU %d=%.1f GB/s, GPU %d=%.1f GB/s -> rank0_split=%.3f\n",
                             opts_.devices[0], bw0, opts_.devices[1], bw1, rank0_frac);
            }
        }
        comm_ = std::make_unique<DualGpuComm>();
        size_t max_ar_bytes = size_t(std::max(opts_.prefill_chunk, opts_.max_batch * 16)) * cfg_.hidden_size * sizeof(bf16);
        comm_->ar_blocks = opts_.ar_blocks;
        // Copy-engine staging buffers are only needed by the overlapped INT4 prefill; they are created
        // after the weights are loaded, once eligibility is known.
        comm_->init(opts_.devices[0], opts_.devices[1], max_ar_bytes, /*enable_ce=*/false);
    }

    // INT4 replicas: ONE mapped pinned host copy of embed_tokens shared by all ranks (before the init threads start).
    host_embed_ = HostEmbedTable::create(opts_.model_dir, cfg_, opts_.devices, opts_.verbose);

    workers_.resize(tp_size_);
    for (int r = 0; r < tp_size_; ++r) {
        workers_[r] = std::make_unique<GlimmerWorker>();
        workers_[r]->device_id = opts_.devices[r];
    }

    if (tp_size_ == 1) {
        RankShard s = make_rank_shard(cfg_, 1, 0, 1.0f);
        workers_[0]->init(cfg_, s, opts_.model_dir, opts_.draft_model_dir, opts_.devices[0], opts_.max_batch, max_context_,
                          opts_.prefill_chunk, 0, opts_.gpu_mem_util, opts_.gpu_reserve_gb, kv_mode_sel, opts_.use_cuda_graphs, opts_.verbose, enable_dflash_fp8_kv, host_embed_.get());
        num_global_blocks_ = workers_[0]->num_global_blocks;
    } else {
        // Probe uniform global block count across both TP2 ranks (min of both cards' capacity)
        RankShard s0 = make_rank_shard(cfg_, 2, 0, rank0_frac);
        RankShard s1 = make_rank_shard(cfg_, 2, 1, rank0_frac);
        // Load weights and init both workers in parallel; cap global blocks to min(card0, card1)
        std::exception_ptr e0, e1;
        std::thread t0([&] {
            try {
                workers_[0]->init(cfg_, s0, opts_.model_dir, opts_.draft_model_dir, opts_.devices[0], opts_.max_batch, max_context_,
                                  opts_.prefill_chunk, 0, opts_.gpu_mem_util, opts_.gpu_reserve_gb, kv_mode_sel, opts_.use_cuda_graphs, opts_.verbose, enable_dflash_fp8_kv, host_embed_.get());
            } catch (...) { e0 = std::current_exception(); }
        });
        std::thread t1([&] {
            try {
                workers_[1]->init(cfg_, s1, opts_.model_dir, opts_.draft_model_dir, opts_.devices[1], opts_.max_batch, max_context_,
                                  opts_.prefill_chunk, 0, opts_.gpu_mem_util, opts_.gpu_reserve_gb, kv_mode_sel, opts_.use_cuda_graphs, opts_.verbose, enable_dflash_fp8_kv, host_embed_.get());
            } catch (...) { e1 = std::current_exception(); }
        });
        t0.join();
        t1.join();
        if (e0) std::rethrow_exception(e0);
        if (e1) std::rethrow_exception(e1);
        num_global_blocks_ = std::min(workers_[0]->num_global_blocks, workers_[1]->num_global_blocks);

        // Overlapped (copy-engine) INT4 prefill eligibility; mirrors the per-forward use_ce_pov checks that
        // do not depend on the request. Everything else (NVFP4, NVBLINK_DISABLE_FUSED_INT4=1, P2P) skips staging.
        {
            const char* fused_off = std::getenv("NVBLINK_DISABLE_FUSED_INT4");
            const auto& first = workers_[0]->weights.layers.front();
            const int H = cfg_.hidden_size;
            auto dims_ok = [&](const RankShard& s) {
                return s.local_q_dim() <= 8192 && s.local_q_dim() % 256 == 0 && s.local_kv_dim() % 4 == 0;
            };
            const bool ce_eligible = !comm_->p2p_enabled && opts_.prefill_chunk >= 256 &&
                !(fused_off && std::strcmp(fused_off, "1") == 0) &&
                first.qkvg_proj.quant == WeightQuant::INT4_G256 && first.qkvg_proj.int4_so &&
                first.mlp_gate_up.int4_glu_packed &&
                2 * std::min(s0.local_inter, s1.local_inter) >= H && H <= 8192 && H % 256 == 0 &&
                dims_ok(s0) && dims_ok(s1);
            if (ce_eligible) comm_->init_ce();
            if (opts_.verbose) {
                std::fprintf(stderr, "[nvblink] DualGpuComm(%d, %d): p2p=%s, ce=%s, max_ar_bytes=%.2f MB\n",
                             opts_.devices[0], opts_.devices[1], comm_->p2p_enabled ? "yes" : "no (mapped-host)",
                             comm_->ce_enabled ? "yes" : "no",
                             double(size_t(std::max(opts_.prefill_chunk, opts_.max_batch * 16)) * cfg_.hidden_size * sizeof(bf16)) / (1024.0 * 1024.0));
            }
        }

        // Start persistent lockstep TP=2 worker threads
        tp_stop_ = false;
        tp_gen_ = 0;
        for (int r = 0; r < 2; ++r) {
            threads_[r] = std::thread(&GlimmerEngine::worker_thread_loop, this, r);
        }
    }

    // Clamp max_context to actual global KV pool capacity
    const int64_t kv_cap_tokens = static_cast<int64_t>(num_global_blocks_) * kGlobalBlockTokens;
    if (max_context_ > kv_cap_tokens) {
        max_context_ = static_cast<int>(kv_cap_tokens);
    }

    // Initialize simple offline block pool
    free_blocks_.resize(num_global_blocks_);
    for (int i = 0; i < num_global_blocks_; ++i) {
        free_blocks_[i] = num_global_blocks_ - 1 - i;
    }
    slot_blocks_.assign(opts_.max_batch, {});
}

void GlimmerEngine::destroy() {
    if (tp_size_ == 2 && threads_[0].joinable()) {
        {
            std::lock_guard<std::mutex> lk(tp_mu_);
            tp_stop_ = true;
            ++tp_gen_;
        }
        tp_cv_start_.notify_all();
        for (int r = 0; r < 2; ++r) {
            if (threads_[r].joinable()) threads_[r].join();
        }
    }
    for (auto& w : workers_) {
        if (w) w->destroy();
    }
    workers_.clear();
    host_embed_.reset();
    if (comm_) {
        comm_->destroy();
        comm_.reset();
    }
}

void GlimmerEngine::worker_thread_loop(int rank) {
    CUDA_CHECK(cudaSetDevice(opts_.devices[rank]));
    uint64_t seen_gen = 0;
    while (true) {
        std::function<void(int)> fn;
        {
            std::unique_lock<std::mutex> lk(tp_mu_);
            tp_cv_start_.wait(lk, [&] { return tp_gen_ != seen_gen; });
            if (tp_stop_) break;
            seen_gen = tp_gen_;
            fn = tp_task_;
        }
        try {
            fn(rank);
        } catch (...) {
            tp_exc_[rank] = std::current_exception();
        }
        {
            std::lock_guard<std::mutex> lk(tp_mu_);
            if (++tp_done_count_ == 2) {
                tp_cv_done_.notify_one();
            }
        }
    }
}

void GlimmerEngine::dispatch_tp2(std::function<void(int)> fn) {
    {
        std::lock_guard<std::mutex> lk(tp_mu_);
        tp_task_ = std::move(fn);
        tp_exc_[0] = nullptr;
        tp_exc_[1] = nullptr;
        tp_done_count_ = 0;
        ++tp_gen_;
    }
    tp_cv_start_.notify_all();
    {
        std::unique_lock<std::mutex> lk(tp_mu_);
        tp_cv_done_.wait(lk, [&] { return tp_done_count_ == 2; });
    }
    if (tp_exc_[0]) std::rethrow_exception(tp_exc_[0]);
    if (tp_exc_[1]) std::rethrow_exception(tp_exc_[1]);
}

void GlimmerEngine::reset_slot(int slot) {
    for (int32_t b : slot_blocks_[slot]) {
        free_blocks_.push_back(b);
    }
    slot_blocks_[slot].clear();
}

void GlimmerEngine::ensure_slot_blocks(int slot, int seq_len) {
    int need = (seq_len + kGlobalBlockTokens - 1) / kGlobalBlockTokens;
    bool changed = false;
    while (static_cast<int>(slot_blocks_[slot].size()) < need) {
        if (free_blocks_.empty()) {
            throw std::runtime_error("Out of global KV blocks for slot " + std::to_string(slot));
        }
        int32_t b = free_blocks_.back();
        free_blocks_.pop_back();
        slot_blocks_[slot].push_back(b);
        changed = true;
    }
    if (changed) {
        if (tp_size_ == 1) {
            workers_[0]->sync_block_table_slot(slot, slot_blocks_[slot]);
        } else {
            for (int r = 0; r < 2; ++r) {
                workers_[r]->sync_block_table_slot(slot, slot_blocks_[slot]);
            }
        }
    }
}

ForwardResult GlimmerEngine::forward(const ForwardRequest& req) {
    ForwardResult res;
    if (tp_size_ == 1) {
        workers_[0]->run_forward(req, nullptr, &res);
    } else {
        dispatch_tp2([&](int r) {
            workers_[r]->run_forward(req, comm_.get(), r == 0 ? &res : nullptr);
        });
    }
    return res;
}

ForwardResult GlimmerEngine::forward_sample(const ForwardRequest& req, const std::vector<ServeSampleParams>& params) {
    ForwardRequest copy = req;
    if (!params.empty()) {
        if (static_cast<int>(params.size()) != req.num_logits) {
            throw std::invalid_argument("forward_sample: params.size() != num_logits");
        }
        copy.sample_params = params.data();
    }
    return forward(copy);
}

bool GlimmerEngine::all_sm120() const { for(const auto& w:workers_)if(w->cc_major<12)return false;return !workers_.empty(); }
bool GlimmerEngine::use_fp8_kv() const { return !workers_.empty() && workers_[0]->use_fp8_kv; }
int GlimmerEngine::kv_mode() const { return workers_.empty() ? int(KV_FP16) : workers_[0]->kv_mode; }
size_t GlimmerEngine::global_block_bytes_active() const {
    const int h = workers_[0]->shard.local_kv_heads;
    return use_int8_kv() ? global_block_bytes_int8(h) : use_fp8_kv() ? global_block_bytes_fp8(h) : global_block_bytes(h);
}
size_t GlimmerEngine::local_slot_bytes_active() const {
    const int h = workers_[0]->shard.local_kv_heads;
    return use_int8_kv() ? local_slot_bytes_int8(h) : use_fp8_kv() ? local_slot_bytes_fp8(h) : local_slot_bytes(h);
}
size_t GlimmerEngine::local_tail_bytes_active(int len) const {
    const int h = workers_[0]->shard.local_kv_heads;
    return use_int8_kv() ? local_tail_bytes_int8(len, h) : use_fp8_kv() ? local_slot_bytes_fp8(h) : local_tail_elements(len, h) * sizeof(__half);
}
void GlimmerEngine::dflash2_set_ctx_len(int slot,int len) { if(has_dflash2())for(auto& w:workers_)w->dflash->set_ctx_len(slot,len); }
void GlimmerEngine::dflash2_ingest_batch(const std::vector<DFlash2IngestItem>& items) {
 if(!has_dflash2() || items.empty())return;
 auto run_rank=[&](int r){auto& w=*workers_[r];w.dflash->ingest_context_batch(items,w.d_capture_feats,w.d_dequant_scratch,w.dequant_scratch_elems);};
 if(tp_size_==1)run_rank(0);else dispatch_tp2(run_rank);
}

void GlimmerEngine::commit_tree_kv(const std::vector<TreeCommitItem>& items) {
    if (items.empty()) return;
    auto run_rank = [&](int r) { workers_[r]->commit_tree_kv(items); };
    if (tp_size_ == 1) run_rank(0);
    else dispatch_tp2(run_rank);
}

void GlimmerEngine::dflash2_ingest(int slot, int start_pos, int T, int feat_row_offset) {
    if (!has_dflash2() || T <= 0) return;
    const size_t row_stride = size_t(GlimmerWorker::kDFlashNumCaptureLayers) * cfg_.hidden_size;
    auto run_rank = [&](int r) {
        auto& w = *workers_[r];
        w.dflash->ingest_context(
            slot, w.d_capture_feats + size_t(feat_row_offset) * row_stride,
            start_pos, T, w.d_dequant_scratch, w.dequant_scratch_elems);
    };
    if (tp_size_ == 1) {
        run_rank(0);
    } else {
        dispatch_tp2(run_rank);
    }
}

std::vector<DFlash2DraftResult> GlimmerEngine::dflash2_draft(const std::vector<DFlash2DraftRequest>& reqs) {
    std::vector<DFlash2DraftResult> res0;
    if (!has_dflash2() || reqs.empty()) return res0;
    if (tp_size_ == 1) {
        auto& w = *workers_[0];
        w.dflash->draft_batch(reqs, w.weights.embed_tokens, w.weights.lm_head,
                              w.d_dequant_scratch, w.dequant_scratch_elems, nullptr, res0);
    } else {
        std::vector<DFlash2DraftResult> res1;
        dispatch_tp2([&](int r) {
            auto& w = *workers_[r];
            w.dflash->draft_batch(reqs, w.weights.embed_tokens, w.weights.lm_head,
                                  w.d_dequant_scratch, w.dequant_scratch_elems, comm_.get(),
                                  r == 0 ? res0 : res1);
        });
    }
    return res0;
}

void GlimmerEngine::generate_greedy(
    int slot,
    const std::vector<int32_t>& prompt_ids,
    int max_new_tokens,
    std::vector<int32_t>& out_generated,
    std::vector<std::pair<int32_t, float>>* out_step0_top10,
    StepTiming* out_timing,
    LayerTrace* trace) {
    out_generated.clear();
    if (prompt_ids.empty() || max_new_tokens <= 0) return;

    const bool use_df = has_dflash2() && (opts_.dflash_n_draft > 0);
    const int extra_slack = use_df ? 16 : 0;
    reset_slot(slot);
    const int prompt_len = static_cast<int>(prompt_ids.size());
    ensure_slot_blocks(slot, prompt_len + max_new_tokens + extra_slack);

    auto t_prefill0 = std::chrono::steady_clock::now();
    ForwardResult step0_res;
    const int chunk_sz = opts_.prefill_chunk;
    const int df_win_start = std::max(0, prompt_len - kSlidingWindow);
    for (int start = 0; start < prompt_len; start += chunk_sz) {
        const int len = std::min(chunk_sz, prompt_len - start);
        const bool is_last = (start + len == prompt_len);
        const bool need_cap = use_df && (start + len > df_win_start);
        std::vector<int32_t> slots(len, slot);
        std::vector<int32_t> pos(len);
        for (int j = 0; j < len; ++j) pos[j] = start + j;

        ForwardRequest req{};
        req.token_ids = prompt_ids.data() + start;
        req.slots = slots.data();
        req.positions = pos.data();
        req.T = len;
        req.num_logits = 1;
        req.use_sliding_chunk = true;
        req.chunk_slot = slot;
        req.chunk_start_pos = start;
        req.capture_dflash_feats = need_cap;
        req.return_top10 = is_last && (out_step0_top10 != nullptr);
        req.trace = is_last ? trace : nullptr;

        ForwardResult r = forward(req);
        if (need_cap) {
            int cap_lim = workers_[0]->max_capture_T;
            for (int r = 1; r < tp_size_; ++r) cap_lim = std::min(cap_lim, workers_[r]->max_capture_T);
            int cap_T = std::min(len, std::min(cap_lim, kSlidingWindow));
            int cap_start_pos = start + (len - cap_T);
            dflash2_ingest(slot, cap_start_pos, cap_T, 0);
        }
        if (is_last) step0_res = std::move(r);
    }
    auto t_prefill1 = std::chrono::steady_clock::now();

    if (out_step0_top10 != nullptr) {
        *out_step0_top10 = step0_res.top10;
    }
    int32_t next_tok = step0_res.argmax_ids[0];
    out_generated.push_back(next_tok);

    auto t_dec0 = std::chrono::steady_clock::now();
    int cur_pos = prompt_len;
    int verify_steps = 0;
    int total_committed_in_decode = 0;

    if (!use_df) {
        for (int step = 1; step < max_new_tokens; ++step) {
            int32_t tok = next_tok;
            int32_t s = slot;
            int32_t p = cur_pos;
            ForwardRequest req{};
            req.token_ids = &tok;
            req.slots = &s;
            req.positions = &p;
            req.T = 1;
            req.num_logits = 1;
            req.use_sliding_chunk = false;

            ForwardResult r = forward(req);
            next_tok = r.argmax_ids[0];
            out_generated.push_back(next_tok);
            ++cur_pos;
            ++verify_steps;
            ++total_committed_in_decode;
        }
    } else {
        const int max_nd = std::min(opts_.dflash_n_draft, 15);
        while (static_cast<int>(out_generated.size()) < max_new_tokens) {
            int remain = max_new_tokens - static_cast<int>(out_generated.size());
            int nd = std::min(max_nd, remain);
            DFlash2DraftRequest dreq{};
            dreq.slot = slot;
            dreq.anchor_id = next_tok;
            dreq.start_pos = cur_pos;
            dreq.ctx_len = cur_pos;
            dreq.n_draft = nd;
            dreq.temperature = 0.0f;
            dreq.seed = 0;

            auto dres = dflash2_draft({dreq});
            const auto& dr = dres[0];

            // Build [anchor, d_1, ..., d_nd] (T = nd + 1, up to 16)
            int32_t blk_ids[16];
            int32_t blk_slots[16];
            int32_t blk_pos[16];
            blk_ids[0] = next_tok;
            blk_slots[0] = slot;
            blk_pos[0] = cur_pos;
            for (int j = 0; j < nd; ++j) {
                blk_ids[j + 1] = dr.draft_ids[j];
                blk_slots[j + 1] = slot;
                blk_pos[j + 1] = cur_pos + j + 1;
            }

            ForwardRequest vreq{};
            vreq.token_ids = blk_ids;
            vreq.slots = blk_slots;
            vreq.positions = blk_pos;
            vreq.T = nd + 1;
            vreq.num_logits = nd + 1;
            vreq.use_sliding_chunk = false;
            vreq.capture_dflash_feats = true;

            ForwardResult vres = forward(vreq);
            int accepted = 0;
            while (accepted < nd && vres.argmax_ids[accepted] == dr.draft_ids[accepted]) {
                ++accepted;
            }
            for (int j = 0; j < accepted && static_cast<int>(out_generated.size()) < max_new_tokens; ++j) {
                out_generated.push_back(dr.draft_ids[j]);
            }
            int32_t bonus = vres.argmax_ids[accepted];
            if (static_cast<int>(out_generated.size()) < max_new_tokens) {
                out_generated.push_back(bonus);
            }
            const int advance = accepted + 1;
            dflash2_ingest(slot, cur_pos, advance, 0);
            cur_pos += advance;
            next_tok = bonus;
            ++verify_steps;
            total_committed_in_decode += advance;
        }
    }
    auto t_dec1 = std::chrono::steady_clock::now();

    if (out_timing != nullptr) {
        out_timing->prompt_tokens = prompt_len;
        out_timing->gen_tokens = static_cast<int>(out_generated.size());
        out_timing->prefill_ms = std::chrono::duration<double, std::milli>(t_prefill1 - t_prefill0).count();
        out_timing->decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
        out_timing->verify_steps = verify_steps;
        out_timing->mean_accept_len = verify_steps > 0 ? (double(total_committed_in_decode) / double(verify_steps)) : 1.0;
    }
}

} // namespace nvb
