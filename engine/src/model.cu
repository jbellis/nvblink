#include "model.hpp"
#include "json_minimal.hpp"
#include <fstream>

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
    bool enable_fp8_kv,
    bool enable_cuda_graphs,
    bool verbose, Nvfp4Policy target_policy, Nvfp4Policy draft_policy, const EngineOptions& options) {
    target_nvfp4_policy = target_policy;
    draft_nvfp4_policy = draft_policy;
    prefill_nvfp4_policy = parse_nvfp4_policy(options.prefill_nvfp4_policy);
    verify_nvfp4_policy = parse_nvfp4_policy(options.verify_nvfp4_policy);
    prefill_nvfp4_mask = nvfp4_policy_mask(prefill_nvfp4_policy);
    verify_nvfp4_mask = nvfp4_policy_mask(verify_nvfp4_policy);
    nvfp4_residual_mode = parse_nvfp4_residual_mode(options.nvfp4_residual_mode);
    if (nvfp4_residual_mode != Nvfp4ResidualMode::None) {
        if (const char* value = std::getenv("NVBLINK_RESIDUAL_FP4_SCALE")) {
            char* end;
            double s = std::strtod(value, &end);
            if (*end) throw std::invalid_argument("Invalid NVBLINK_RESIDUAL_FP4_SCALE");
            residual_options.scale = validate_nvfp4_scale(s, "NVBLINK_RESIDUAL_FP4_SCALE");
        }
        if (const char* value = std::getenv("NVBLINK_RESIDUAL_FP4_TWOGEMM")) {
            if (!std::strcmp(value, "auto")) {
                residual_options.auto_strategy = true;
            } else if (!std::strcmp(value, "0") || !std::strcmp(value, "1")) {
                residual_options.auto_strategy = false;
                residual_options.two_gemm = (*value == '1');
            } else {
                throw std::invalid_argument("Invalid NVBLINK_RESIDUAL_FP4_TWOGEMM");
            }
        }
    }
    use_fp8_kv = enable_fp8_kv;
    cfg = config;
    shard = rank_shard;
    device_id = dev;
    use_cuda_graphs = enable_cuda_graphs;
    max_batch = max_b;
    max_context = max_ctx;
    max_T = std::max(prefill_chunk, max_b * 16);
    max_logits = std::max(64, max_b * 16);
    max_capture_T = std::min(max_T, kSlidingWindow);
    max_tree_T = max_batch * 16;
    max_blocks_per_slot = (max_context + kGlobalBlockTokens - 1) / kGlobalBlockTokens + 2;

    CUDA_CHECK(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    sm_count = prop.multiProcessorCount;
    cc_major = prop.major;
    cc_minor = prop.minor;

    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cublas.init(dev, stream);
    const auto& p = prefill_nvfp4_mask;
    const auto& v = verify_nvfp4_mask;
    Nvfp4ProjectionMask mask{p.qg_w4a4 && v.qg_w4a4, p.kv_w4a4 && v.kv_w4a4,
        p.o_w4a4 && v.o_w4a4, p.ffn_w4a4 && v.ffn_w4a4, p.lm_head_w4a4 && v.lm_head_w4a4};
    const bool use_w4a16 = cc_major >= 12 &&
        !(mask.qg_w4a4 && mask.kv_w4a4 && mask.o_w4a4 && mask.ffn_w4a4 && mask.lm_head_w4a4);
    const char* disable_tune = std::getenv("NVBLINK_DISABLE_BF16_AUTOTUNE");
    cublas.enable_autotune = use_w4a16 && (!disable_tune || std::strcmp(disable_tune, "1") != 0);

    // Load weights first
    weights.load(model_dir, cfg, shard, dev);
    if (!options.attn_static_scales_path.empty()) {
        std::ifstream file(options.attn_static_scales_path);
        if (!file) throw std::runtime_error("Cannot open " + options.attn_static_scales_path);
        std::string data{std::istreambuf_iterator<char>(file), {}};
        auto scales = JsonParser(data).parse();
        if (!scales.is_object()) throw std::invalid_argument("Expected static scales object");
        auto assign_scale = [&](Nvfp4Matrix& w, const JsonValue& val, const std::string& label) {
            const float scale = validate_nvfp4_scale(val.as_double(), label.c_str());
            for (int s = 0; s < w.num_segments; ++s) {
                const float alpha = scale * w.seg_scale2[s];
                if (!std::isfinite(alpha) || (w.seg_scale2[s] > 0.0f && !std::isnormal(alpha)))
                    throw std::invalid_argument("Static scale out of range for " + label);
                if (nvfp4_residual_mode != Nvfp4ResidualMode::None) {
                    const float res_alpha = (scale / residual_options.scale) * w.seg_scale2[s];
                    if (!std::isfinite(res_alpha) || (w.seg_scale2[s] > 0.0f && !std::isnormal(res_alpha)))
                        throw std::invalid_argument("Residual static scale out of range for " + label);
                }
            }
            w.input_scale = scale;
            w.input_scale_fused_only = false;
        };
        for (const auto& [name, value] : scales.as_object()) {
            if (name == "lm_head") {
                assign_scale(weights.lm_head, value, "static scale for lm_head");
                continue;
            }
            if ((name != "qkvg_proj" && name != "o_proj") || !value.is_array() ||
                value.as_array().size() != size_t(cfg.num_hidden_layers))
                throw std::invalid_argument("Invalid static scales for " + name);
            for (int i = 0; i < cfg.num_hidden_layers; ++i) {
                auto& layer = weights.layers[i];
                auto& w = name == "qkvg_proj" ? layer.qkvg_proj : layer.o_proj;
                assign_scale(w, value.as_array()[i],
                             "static scale for " + name + "[" + std::to_string(i) + "]");
            }
        }
    }

    // Size scratch buffers (smaller dequant scratch on <=20GB cards to preserve KV headroom)
    size_t total_mem = 0, free_mem = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));
    const bool small_gpu = (total_mem < 24ULL * 1024 * 1024 * 1024);
    dequant_scratch_elems = small_gpu ? (32ULL * 1024 * 1024) : (64ULL * 1024 * 1024); // 64 MB or 128 MB BF16
    attn_scratch_elems = 16ULL * 1024 * 1024; // 64 MB FP32

    const int H = cfg.hidden_size;
    const int qd = shard.local_q_dim();
    const int kd = shard.local_kv_dim();
    const int inter = shard.local_inter;

    const size_t chunk_v_blks = (size_t(max_T) + 15) / 16 + 1 + kMaxChunkSegs * 2;
    const size_t chunk_v_bytes = use_fp8_kv ? chunk_v_blks * shard.local_kv_heads * 2048 : size_t(max_T) * kd * sizeof(__half);
    size_t scratch_bytes = 0;
    scratch_bytes += align_up(size_t(max_T) * 4 * sizeof(int32_t));
    scratch_bytes += align_up(size_t(max_logits) * sizeof(int32_t)) * 3;
    scratch_bytes += align_up(size_t(max_T) * H * sizeof(bf16)) * 4;              // x, h, o_out, mlp_out
    scratch_bytes += align_up(size_t(max_T) * (2 * qd + 2 * kd) * sizeof(bf16)); // qkvg
    scratch_bytes += align_up(size_t(max_T) * qd * sizeof(__half));              // q
    scratch_bytes += align_up(size_t(max_T) * kd * sizeof(__half)) + align_up(chunk_v_bytes);
    scratch_bytes += align_up(size_t(max_T) * sizeof(AttnGroup)) * 2;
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
    const size_t tree_plane_bytes = size_t(kNumLayers) * max_tree_T * shard.local_kv_heads * kHeadDim * (use_fp8_kv ? 1 : 2);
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
    if (use_fp8_kv) CUDA_CHECK(cudaMemset(d_chunk_v, 0, chunk_v_bytes));
    d_attn_groups = scratch_arena.alloc<AttnGroup>(max_T);
    d_global_attn_groups = scratch_arena.alloc<AttnGroup>(max_T);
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
    const size_t local_ring_bytes = size_t(max_batch) * (use_fp8_kv ? local_slot_bytes_fp8(shard.local_kv_heads)
                                                                    : local_slot_bytes(shard.local_kv_heads));
    CUDA_CHECK(cudaMalloc(&d_local_ring, local_ring_bytes));
    CUDA_CHECK(cudaMemset(d_local_ring, 0, local_ring_bytes));

    const size_t bt_bytes = size_t(max_batch) * max_blocks_per_slot * sizeof(int32_t);
    CUDA_CHECK(cudaMalloc(&d_block_table, bt_bytes));
    CUDA_CHECK(cudaMemset(d_block_table, 0, bt_bytes));

    // Pinned host staging (3 * max_T + 3 * max_logits ints + sample params)
    CUDA_CHECK(cudaHostAlloc(&h_pinned_attn_groups, size_t(max_T) * sizeof(AttnGroup), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_pinned_global_attn_groups, size_t(max_T) * sizeof(AttnGroup), cudaHostAllocDefault));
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
        dflash->init(draft_model_dir, cfg, shard, dev, max_batch, stream, &cublas, verbose, draft_policy);
    }

    // Size and allocate global paged KV pool BEFORE optional BF16 weight caching so
    // non-baseline policies retain the exact same KV block capacity as baseline.
    CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));
    const size_t block_bytes = use_fp8_kv ? global_block_bytes_fp8(shard.local_kv_heads)
                                          : global_block_bytes(shard.local_kv_heads);
    constexpr size_t GiB = 1ULL << 30;
    const size_t reserve_bytes = size_t(gpu_reserve_gb * double(GiB));
    const size_t max_useful = std::min<size_t>(65536, size_t(max_batch) * max_blocks_per_slot);
    if (forced_global_blocks > 0) {
        num_global_blocks = forced_global_blocks;
    } else {
        const size_t usable = (free_mem > reserve_bytes) ? static_cast<size_t>((free_mem - reserve_bytes) * gpu_mem_util) : 0;
        // Cap global blocks at a sensible ceiling (e.g. max_batch * max_blocks_per_slot or 65536 blocks = 2M tokens)
        num_global_blocks = static_cast<int>(std::min(usable / block_bytes, max_useful));
        if (num_global_blocks < 64) {
            throw std::runtime_error("Insufficient VRAM on GPU " + std::to_string(dev) +
                                     " for global KV cache (free=" + std::to_string(free_mem / (1024 * 1024)) + " MiB)");
        }
    }
    const size_t global_pool_bytes = size_t(num_global_blocks) * block_bytes;
    CUDA_CHECK(cudaMalloc(&d_global_pool, global_pool_bytes));
    if (use_fp8_kv) CUDA_CHECK(cudaMemset(d_global_pool, 0, global_pool_bytes));

    const char* disable_cache = std::getenv("NVBLINK_DISABLE_W4A16_BF16_CACHE");
    if (use_w4a16 && (!disable_cache || std::strcmp(disable_cache, "1") != 0) &&
        weights.layers[0].qkvg_proj.quant == WeightQuant::NVFP4) {
        CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));
        const size_t keep = reserve_bytes + GiB / 2;
        const size_t budget = free_mem > keep ? free_mem - keep : 0;
        std::vector<Nvfp4Matrix*> plan;
        auto consider = [&](Nvfp4Matrix& w) {
            const size_t bytes = align_up(size_t(w.N) * w.K * sizeof(bf16));
            if (bytes <= budget - bf16_cache_bytes && nvfp4_has_uniform_scale2(w)) {
                plan.push_back(&w);
                bf16_cache_bytes += bytes;
            }
        };
        if (!mask.lm_head_w4a4) consider(weights.lm_head);
        if ((!p.kv_w4a4 && p.qg_w4a4) || (!v.kv_w4a4 && v.qg_w4a4)) {
            cached_kv_slices.resize(cfg.num_hidden_layers);
            for (int i = 0; i < cfg.num_hidden_layers; ++i) {
                cached_kv_slices[i] = slice_qkvg_to_kv(weights.layers[i].qkvg_proj, qd, kd);
                consider(cached_kv_slices[i]);
            }
        }
        if (!mask.o_w4a4)
            for (auto& layer : weights.layers) consider(layer.o_proj);
        if (!mask.qg_w4a4 && !mask.kv_w4a4)
            for (auto& layer : weights.layers) consider(layer.qkvg_proj);

        if (bf16_cache_bytes) {
            bf16_cache_arena.init(dev, bf16_cache_bytes);
            for (auto* w : plan) {
                auto* dst = bf16_cache_arena.alloc<bf16>(size_t(w->N) * w->K);
                for (int row = 0; row < w->N; row += 4096) {
                    launch_nvfp4_dequant_rows_bf16_unscaled(*w, row, std::min(4096, w->N - row),
                                                             dst + size_t(row) * w->K, stream);
                }
                w->bf16_cache = dst;
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }

    if (verbose) {
        std::fprintf(stderr,
                     "[nvblink] GPU %d (%s, SM %d.%d, %d SMs) rank %d/%d | inter=[%d..%d) vocab=[%d..%d) | "
                     "weights=%.2f GB, local_ring=%.1f MB, global_kv=%d blocks (%.2f GB = %lld toks), kv=%s",
                     dev, prop.name, cc_major, cc_minor, sm_count, shard.rank, shard.tp_size,
                     shard.inter_start, shard.inter_start + shard.local_inter,
                     shard.vocab_start, shard.vocab_start + shard.local_vocab,
                     double(weights.total_bytes) / 1e9,
                     double(local_ring_bytes) / (1024.0 * 1024.0),
                     num_global_blocks,
                     double(global_pool_bytes) / 1e9,
                     static_cast<long long>(num_global_blocks) * kGlobalBlockTokens,
                     use_fp8_kv ? "FP8" : "FP16");
        if (bf16_cache_bytes) std::fprintf(stderr, ", bf16_cache=%.2f GB", double(bf16_cache_bytes) / 1e9);
        std::fputc('\n', stderr);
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
    if (h_pinned_i32) { cudaFreeHost(h_pinned_i32); h_pinned_i32 = nullptr; }
    if (h_pinned_capture_i32) { cudaFreeHost(h_pinned_capture_i32); h_pinned_capture_i32 = nullptr; }
    if (h_pinned_sample_f32) { cudaFreeHost(h_pinned_sample_f32); h_pinned_sample_f32 = nullptr; }
    if (h_pinned_sample_i32) { cudaFreeHost(h_pinned_sample_i32); h_pinned_sample_i32 = nullptr; }
    if (h_pinned_sample_u64) { cudaFreeHost(h_pinned_sample_u64); h_pinned_sample_u64 = nullptr; }
    if (h_pinned_tree_i32) { cudaFreeHost(h_pinned_tree_i32); h_pinned_tree_i32 = nullptr; }
    if (h_pinned_tree_u16) { cudaFreeHost(h_pinned_tree_u16); h_pinned_tree_u16 = nullptr; }
    if (h_pinned_tree_commits) { cudaFreeHost(h_pinned_tree_commits); h_pinned_tree_commits = nullptr; }
    cached_kv_slices.clear();
    bf16_cache_arena.destroy();
    bf16_cache_bytes = 0;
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
    const bool is_prefill = req.phase == ForwardPhase::Prefill ||
        (req.phase == ForwardPhase::Auto && (req.use_sliding_chunk || req.num_chunks > 0 ||
                                             (req.num_logits <= 1 && req.T > 64)));
    const auto& active_mask = is_prefill ? prefill_nvfp4_mask : verify_nvfp4_mask;
    const int T = req.T;
    if (T <= 0 || T > max_T) {
        throw std::invalid_argument("ForwardRequest T out of range: " + std::to_string(T));
    }
    if (req.num_capture_rows < 0 || req.num_capture_rows > max_capture_T)
        throw std::invalid_argument("ForwardRequest num_capture_rows out of range");
    const bool indexed_capture = req.capture_dflash_feats && req.capture_indices && req.num_capture_rows > 0;
    if (indexed_capture) {
        for (int i = 0; i < req.num_capture_rows; ++i)
            if (req.capture_indices[i] < 0 || req.capture_indices[i] >= T)
                throw std::invalid_argument("ForwardRequest capture index out of range");
    }
    if (req.num_chunks < 0 || req.num_chunks > kMaxChunkSegs || (req.num_chunks && !req.chunks) || (req.is_tree && req.num_chunks))
        throw std::invalid_argument("invalid prefill chunks");
    if (req.is_tree && (T > max_tree_T || !req.tree_prefix_len || !req.tree_group_base ||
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
    for (int t = 0; t < T; ++t) max_pos = std::max(max_pos, req.positions[t]);

    int max_logit_pos = 0;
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
            max_logit_pos = std::max(max_logit_pos, p_lpos[i]);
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
        std::memcpy(h_pinned_tree_i32, req.tree_prefix_len, size_t(T) * sizeof(int32_t));
        std::memcpy(h_base, req.tree_group_base, size_t(T) * sizeof(int32_t));
        std::memcpy(h_len, req.tree_group_len, size_t(T) * sizeof(int32_t));
        std::memcpy(h_pinned_tree_u16, req.tree_mask, size_t(T) * sizeof(uint16_t));
        for (int t = 0; t < T; ++t) max_tree_prefix = std::max(max_tree_prefix, req.tree_prefix_len[t]);
        CUDA_CHECK(cudaMemcpyAsync(d_tree_prefix_len, h_pinned_tree_i32, size_t(T) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_tree_group_base, h_base, size_t(T) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_tree_group_len, h_len, size_t(T) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_tree_mask, h_pinned_tree_u16, size_t(T) * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
    }

    const int H = cfg.hidden_size;
    const int q_heads = shard.local_q_heads;
    const int kv_heads = shard.local_kv_heads;
    const int qd = shard.local_q_dim();
    const int kd = shard.local_kv_dim();
    const int inter = shard.local_inter;

    auto can_group_bq = [&](int bq) {
        if (T < bq || (req.is_tree && T % bq != 0)) return false;
        for (int f = 0; f < T; f += bq) {
            const int e = std::min(f + bq, T);
            for (int t = f + 1; t < e; ++t) {
                if (req.slots[t] != req.slots[f]) return false;
                if (req.is_tree) {
                    if (req.tree_group_base[t] != req.tree_group_base[f] ||
                        req.tree_group_len[t] != req.tree_group_len[f] ||
                        req.tree_prefix_len[t] != req.tree_prefix_len[f]) return false;
                } else if (req.positions[t] != req.positions[f] + (t - f)) {
                    return false;
                }
            }
        }
        return true;
    };
    int attn_bq = can_group_bq(8) ? 8 : (can_group_bq(4) ? 4 : 1);
    const AttnGroup* groups_ptr = nullptr;
    int num_attn_groups = 0;
    if (req.num_chunks) {
        // Group boundaries must never cross a segment, even if slots happen to match.
        int seg_for_row = -1;
        for (int t = 0; t < T;) {
            seg_for_row = -1;
            for (int s = 0; s < req.num_chunks; ++s) {
                const auto& c = req.chunks[s];
                if (c.row0 < 0 || c.len <= 0 || c.row0 > T - c.len || c.start_pos < 0)
                    throw std::invalid_argument("invalid prefill chunk range");
                if (t >= c.row0 && t < c.row0 + c.len) {
                    if (seg_for_row >= 0) throw std::invalid_argument("overlapping prefill chunks");
                    seg_for_row = s;
                }
            }
            int e = t + 1;
            while (e < T && e < t + 8 && req.slots[e] == req.slots[t] && req.positions[e] == req.positions[t] + e - t) {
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
    } else if (req.is_tree && T > attn_bq) {
        num_global_groups = 0;
        for (int f = 0; f < T; f += attn_bq)
            h_pinned_global_attn_groups[num_global_groups++] = {f, std::min(attn_bq, T - f)};
        std::stable_sort(h_pinned_global_attn_groups, h_pinned_global_attn_groups + num_global_groups,
            [&](const AttnGroup& a, const AttnGroup& b) { return req.tree_prefix_len[a.row0] > req.tree_prefix_len[b.row0]; });
        CUDA_CHECK(cudaMemcpyAsync(d_global_attn_groups, h_pinned_global_attn_groups, size_t(num_global_groups) * sizeof(AttnGroup), cudaMemcpyHostToDevice, stream));
        global_groups_ptr = d_global_attn_groups;
    }
    const int max_kv_len = req.is_tree ? max_tree_prefix + 16 : max_pos + 1;
    const int splits_sliding = choose_attn_splits(T, max_kv_len, true, attn_bq);
    const int splits_global = choose_attn_splits(T, max_kv_len, false, attn_bq);

    AttentionCache cache{};
    cache.global_pool = d_global_pool;
    cache.local_ring = d_local_ring;
    cache.block_table = d_block_table;
    cache.max_blocks_per_slot = max_blocks_per_slot;
    cache.local_kv_heads = kv_heads;
    cache.fp8_kv = use_fp8_kv;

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
    const int cap_T = req.capture_dflash_feats ? std::min(T, max_capture_T) : 0;
    const int cap_src_start = T - cap_T;
    static const bool sparse_last_disabled = []() {
        const char* v = std::getenv("NVBLINK_DISABLE_SPARSE_LAST_LAYER");
        return v != nullptr && v[0] == '1';
    }();
    const bool trace_on_req = (req.trace && req.trace->enabled);
    const int last_layer_idx = cfg.num_hidden_layers - 1;
    const bool sparse_last_layer =
        !sparse_last_disabled && !trace_on_req && !req.is_tree &&
        !cfg.is_sliding[last_layer_idx] &&
        last_layer_idx > kDFlashCaptureLayers[kDFlashNumCaptureLayers - 1] &&
        weights.layers[last_layer_idx].qkvg_proj.num_segments == 4 &&
        (num_logits == 0 || (num_logits < T && T >= 32 && num_logits <= T / 2));
    const Nvfp4Matrix kv_last_slice = sparse_last_layer
        ? (cached_kv_slices.empty() ? slice_qkvg_to_kv(weights.layers[last_layer_idx].qkvg_proj, qd, kd)
                                    : cached_kv_slices[last_layer_idx])
        : Nvfp4Matrix{};
    const int splits_last = (sparse_last_layer && num_logits > 0)
        ? choose_attn_splits(num_logits, max_logit_pos + 1, false, 1)
        : 1;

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
        bool next_static = false;
        auto residual_for = [&](const Nvfp4Matrix& w, int M, bool allow) {
            const bool two = residual_options.use_two_gemm(M);
            return (two || size_t(M)*w.N <= size_t(max_T)*inter) &&
                nvfp4_can_cublaslt_residual(w, M, dequant_scratch_elems, allow, two);
        };
        auto run_o_proj = [&](const Nvfp4Matrix& w, int M, bool sparse) {
            const bool residual = nvfp4_residual_mode != Nvfp4ResidualMode::None &&
                                  residual_for(w, M, active_mask.o_w4a4);
            const bool fuse = !trace_on && (!sparse || residual || nvfp4_static_scale(w)) &&
                nvfp4_can_cublaslt_preamax(w, M, dequant_scratch_elems, active_mask.o_w4a4);
            if (fuse && nvfp4_static_scale(w)) {
                launch_attention_gate_nvfp4_linear(w, d_qkvg, d_attn_out, d_o_out, M, kd,
                    d_dequant_scratch, dequant_scratch_elems, cublas, stream, d_gate_up, residual_options, residual);
                return;
            }
            uint32_t* amax = nullptr;
            if (fuse) {
                int rows = residual && !residual_options.use_two_gemm(M) ? 2*M : M;
                amax = nvfp4_cublaslt_amax_ptr(d_dequant_scratch, rows, qd);
                CUDA_CHECK(cudaMemsetAsync(amax, 0, sizeof(*amax), stream));
            }
            launch_attention_gate(d_qkvg, d_attn_out, d_gated, M, qd, kd, stream, amax);
            if (residual)
                launch_cublaslt_nvfp4_residual(w, d_gated, d_o_out, M, d_dequant_scratch,
                    dequant_scratch_elems, cublas, stream, d_gate_up, residual_options, fuse);
            else if (fuse)
                launch_cublaslt_nvfp4_preamax(w, d_gated, d_o_out, M, d_dequant_scratch,
                    dequant_scratch_elems, cublas, stream);
            else
                launch_nvfp4_linear(w, d_gated, d_o_out, M, d_dequant_scratch,
                    dequant_scratch_elems, cublas, stream, active_mask.o_w4a4);
        };
        auto run_qkvg_proj = [&](int layer_idx, const __nv_bfloat16* in_h,
                                 __nv_bfloat16* out_qkvg, int M, bool has_preamax) {
            const auto& qkvg = weights.layers[layer_idx].qkvg_proj;
            bool used_w4a4 = has_preamax;
            if (next_static) {
                launch_cublaslt_nvfp4_from_scratch(qkvg, out_qkvg, M, d_dequant_scratch, cublas, stream);
                next_static = false;
                used_w4a4 = true;
            } else if (nvfp4_residual_mode == Nvfp4ResidualMode::Attn &&
                       residual_for(qkvg, M, active_mask.qg_w4a4)) {
                launch_cublaslt_nvfp4_residual(qkvg, in_h, out_qkvg, M, d_dequant_scratch,
                    dequant_scratch_elems, cublas, stream, d_gate_up, residual_options, false);
                used_w4a4 = true;
            } else if (has_preamax) {
                launch_cublaslt_nvfp4_preamax(qkvg, in_h, out_qkvg, M, d_dequant_scratch,
                                              dequant_scratch_elems, cublas, stream);
            } else {
                used_w4a4 = launch_nvfp4_linear(qkvg, in_h, out_qkvg, M, d_dequant_scratch,
                    dequant_scratch_elems, cublas, stream, active_mask.qg_w4a4);
            }
            if (used_w4a4 && !active_mask.kv_w4a4 &&
                qkvg.quant == WeightQuant::NVFP4 && qkvg.num_segments == 4) {
                auto kv = cached_kv_slices.empty() ? slice_qkvg_to_kv(qkvg, qd, kd) : cached_kv_slices[layer_idx];
                launch_nvfp4_linear(kv, in_h, out_qkvg + qd, M, d_dequant_scratch,
                    dequant_scratch_elems, cublas, stream, false, 2 * qd + 2 * kd);
            }
        };
        const bool pre0 = !trace_on && nvfp4_residual_mode != Nvfp4ResidualMode::Attn &&
            !nvfp4_static_scale(weights.layers[0].qkvg_proj) && nvfp4_can_cublaslt_preamax(weights.layers[0].qkvg_proj, T, dequant_scratch_elems, active_mask.qg_w4a4);
        if (pre0) {
            uint32_t* amax_ptr = nvfp4_cublaslt_amax_ptr(d_dequant_scratch, T, H);
            CUDA_CHECK(cudaMemsetAsync(amax_ptr, 0, sizeof(uint32_t), stream));
            launch_rmsnorm(d_x, weights.layers[0].in_norm, d_h, T, H, cfg.rms_norm_eps, true, stream, amax_ptr);
        } else {
            launch_rmsnorm(d_x, weights.layers[0].in_norm, d_h, T, H, cfg.rms_norm_eps, true, stream);
        }
        bool next_qkvg_has_amax = pre0;
        bool last_layer_gathered = false;
        for (int i = 0; i < cfg.num_hidden_layers; ++i) {
            const LayerWeights& L = weights.layers[i];
            const bool sliding = cfg.is_sliding[i];
            const int kv_layer = sliding ? cfg.local_layer_idx[i] : cfg.global_layer_idx[i];

            // Final global layer with fewer logit rows than T: project & store K/V for all T tokens,
            // then run Q/G, global attention, o_proj, and MLP ONLY on the num_logits output rows.
            if (sparse_last_layer && i == last_layer_idx) {
                if (nvfp4_residual_mode == Nvfp4ResidualMode::Attn &&
                    residual_for(kv_last_slice, T, active_mask.kv_w4a4)) {
                    launch_cublaslt_nvfp4_residual(kv_last_slice, d_h, d_qkvg, T, d_dequant_scratch,
                        dequant_scratch_elems, cublas, stream, d_gate_up, residual_options, false);
                } else if (next_qkvg_has_amax) {
                    launch_cublaslt_nvfp4_preamax(kv_last_slice, d_h, d_qkvg, T, d_dequant_scratch, dequant_scratch_elems, cublas, stream);
                } else {
                    launch_nvfp4_linear(kv_last_slice, d_h, d_qkvg, T, d_dequant_scratch, dequant_scratch_elems, cublas, stream, active_mask.kv_w4a4);
                }
                TreeVerifySpec empty_tree{};
                launch_qk_norm_rope_kv_store(
                    d_qkvg, nullptr, d_slots, d_positions, T, /*q_heads=*/0, kv_heads, kv_layer,
                    false, 0.0f, cfg.rms_norm_eps, cfg.qk_scale_factor,
                    cache, SlidingChunkBuffer{}, stream, empty_tree);
                if (num_logits == 0) {
                    break;
                }
                launch_gather_rows_bf16(d_h, d_logit_indices, d_o_out, num_logits, H, stream);
                launch_gather_rows_bf16(d_x, d_logit_indices, d_final_h, num_logits, H, stream);
                CUDA_CHECK(cudaMemcpyAsync(d_x, d_final_h, size_t(num_logits) * H * sizeof(bf16), cudaMemcpyDeviceToDevice, stream));

                run_qkvg_proj(i, d_o_out, d_qkvg, num_logits, false);
                launch_qk_norm_rope_kv_store(
                    d_qkvg, d_q, d_logit_slots, d_logit_positions, num_logits, q_heads, kv_heads, kv_layer,
                    false, 0.0f, cfg.rms_norm_eps, cfg.qk_scale_factor,
                    cache, SlidingChunkBuffer{}, stream, empty_tree);
                launch_attention_gqa16(
                    d_q, d_attn_out, d_logit_slots, d_logit_positions, num_logits, q_heads, kv_layer,
                    false, cache, SlidingChunkBuffer{}, splits_last,
                    d_attn_scratch, stream, 1, empty_tree, nullptr, 0);
                run_o_proj(L.o_proj, num_logits, true);
                if (shard.tp_size == 2) {
                    launch_allreduce_bf16_2gpu(*comm, shard.rank, d_o_out, d_o_out, num_logits * H, stream);
                }
                launch_post_norm_res_pre_norm(
                    d_x, d_o_out, L.post_attn_norm, L.pre_ff_norm, d_h,
                    num_logits, H, cfg.post_norm_eps, cfg.rms_norm_eps, stream);
                launch_nvfp4_linear(L.mlp_gate_up, d_h, d_gate_up, num_logits, d_dequant_scratch, dequant_scratch_elems, cublas, stream, active_mask.ffn_w4a4);
                launch_swiglu(d_gate_up, d_mlp_mid, num_logits, inter, stream);
                launch_nvfp4_linear(L.mlp_down, d_mlp_mid, d_mlp_out, num_logits, d_dequant_scratch, dequant_scratch_elems, cublas, stream, active_mask.ffn_w4a4);
                if (shard.tp_size == 2) {
                    launch_allreduce_bf16_2gpu(*comm, shard.rank, d_mlp_out, d_mlp_out, num_logits * H, stream);
                }
                launch_post_norm_res(d_x, d_mlp_out, L.post_ff_norm, num_logits, H, cfg.post_norm_eps, stream);
                last_layer_gathered = true;
                break;
            }

            run_qkvg_proj(i, d_h, d_qkvg, T, next_qkvg_has_amax);

            SlidingChunkBuffer layer_chunk = sliding ? chunk : SlidingChunkBuffer{};
            TreeVerifySpec layer_tree = tree;
            layer_tree.tree_layer = i;
            launch_qk_norm_rope_kv_store(
                d_qkvg, d_q, d_slots, d_positions, T, q_heads, kv_heads, kv_layer,
                sliding, cfg.layer_rope_theta[i], cfg.rms_norm_eps, cfg.qk_scale_factor,
                cache, layer_chunk, stream, layer_tree);
            // Final global layer with no logits/trace/capture: K/V are now stored, remaining ops are dead.
            if (num_logits == 0 && !trace_on && !sliding &&
                i == cfg.num_hidden_layers - 1 &&
                i > kDFlashCaptureLayers[kDFlashNumCaptureLayers - 1]) {
                break;
            }

            launch_attention_gqa16(
                d_q, d_attn_out, d_slots, d_positions, T, q_heads, kv_layer,
                sliding, cache, layer_chunk, sliding ? splits_sliding : splits_global,
                d_attn_scratch, stream, attn_bq, layer_tree, sliding ? groups_ptr : global_groups_ptr,
                sliding ? num_attn_groups : num_global_groups);

            if (sliding && layer_chunk.k != nullptr) {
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

            run_o_proj(L.o_proj, T, false);
            if (shard.tp_size == 2) {
                launch_allreduce_bf16_2gpu(*comm, shard.rank, d_o_out, d_o_out, T * H, stream);
            }

            if (!trace_on && launch_post_norm_res_pre_norm_nvfp4_linear(
                    L.mlp_gate_up, d_x, d_o_out, L.post_attn_norm, L.pre_ff_norm, d_gate_up,
                    T, H, cfg.post_norm_eps, cfg.rms_norm_eps, d_dequant_scratch,
                    dequant_scratch_elems, cublas, stream, active_mask.ffn_w4a4)) {
            } else if (!trace_on && nvfp4_can_cublaslt_preamax(L.mlp_gate_up, T, dequant_scratch_elems, active_mask.ffn_w4a4)) {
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
                launch_nvfp4_linear(L.mlp_gate_up, d_h, d_gate_up, T, d_dequant_scratch, dequant_scratch_elems, cublas, stream, active_mask.ffn_w4a4);
            }

            if (!trace_on && launch_swiglu_nvfp4_linear(
                    L.mlp_down, d_gate_up, d_mlp_out, T, inter, d_dequant_scratch,
                    dequant_scratch_elems, cublas, stream, active_mask.ffn_w4a4)) {
            } else {
                launch_swiglu(d_gate_up, d_mlp_mid, T, inter, stream);
                launch_nvfp4_linear(L.mlp_down, d_mlp_mid, d_mlp_out, T, d_dequant_scratch, dequant_scratch_elems, cublas, stream, active_mask.ffn_w4a4);
            }
            if (shard.tp_size == 2) {
                launch_allreduce_bf16_2gpu(*comm, shard.rank, d_mlp_out, d_mlp_out, T * H, stream);
            }

            bool trace_next_norm = false;
            if (!trace_on && i + 1 < cfg.num_hidden_layers) {
                const Nvfp4Matrix& next_qkvg = (sparse_last_layer && i + 1 == last_layer_idx)
                    ? kv_last_slice
                    : weights.layers[i + 1].qkvg_proj;
                const bool next_allow_w4a4 = (sparse_last_layer && i + 1 == last_layer_idx)
                    ? active_mask.kv_w4a4 : active_mask.qg_w4a4;
                next_static = nvfp4_static_scale(next_qkvg) && !(sparse_last_layer && i + 1 == last_layer_idx) &&
                    active_mask.qg_w4a4 && active_mask.kv_w4a4 && nvfp4_residual_mode != Nvfp4ResidualMode::Attn &&
                    launch_post_norm_res_pre_norm_to_nvfp4_static(next_qkvg, d_x, d_mlp_out, L.post_ff_norm,
                        weights.layers[i + 1].in_norm, T, H, cfg.post_norm_eps, cfg.rms_norm_eps,
                        d_dequant_scratch, dequant_scratch_elems, stream, true);
                const bool pre_next = !nvfp4_static_scale(next_qkvg) &&
                    nvfp4_residual_mode != Nvfp4ResidualMode::Attn && nvfp4_can_cublaslt_preamax(next_qkvg, T, dequant_scratch_elems, next_allow_w4a4);
                uint32_t* next_amax = nullptr;
                if (pre_next) {
                    next_amax = nvfp4_cublaslt_amax_ptr(d_dequant_scratch, T, H);
                    CUDA_CHECK(cudaMemsetAsync(next_amax, 0, sizeof(uint32_t), stream));
                }
                if (!next_static) launch_post_norm_res_pre_norm(
                    d_x, d_mlp_out, L.post_ff_norm, weights.layers[i + 1].in_norm, d_h,
                    T, H, cfg.post_norm_eps, cfg.rms_norm_eps, stream, next_amax);
                next_qkvg_has_amax = pre_next;
            } else {
                launch_post_norm_res(d_x, d_mlp_out, L.post_ff_norm, T, H, cfg.post_norm_eps, stream);
                trace_next_norm = trace_on && i + 1 < cfg.num_hidden_layers;
                next_qkvg_has_amax = false;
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
        launch_nvfp4_linear(weights.lm_head, d_final_h, d_logits, num_logits, d_dequant_scratch, dequant_scratch_elems, cublas, stream, active_mask.lm_head_w4a4);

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

    const bool graph_eligible = use_cuda_graphs && num_logits > 0 && !req.use_sliding_chunk && !req.num_chunks && !indexed_capture &&
                                !sparse_last_layer && (req.trace == nullptr) && !req.return_top10 &&
                                (T <= 192) && (sample_mode != 2);
    if (graph_eligible) {
        DecodeGraphKey key{T, num_logits, splits_sliding, splits_global, attn_bq, sample_mode, custom_logit_idx, req.capture_dflash_feats, req.is_tree, is_prefill};
        auto& entry = decode_graphs[key];
        ++entry.hits;
        if (entry.exec != nullptr) {
            CUDA_CHECK(cudaGraphLaunch(entry.exec, stream));
        } else if (entry.hits >= 2 && decode_graphs.size() <= 128) {
            // Capture on 2nd hit (1st hit warmed cuBLASLt plan cache)
            cudaGraph_t graph = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            launch_body();
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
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
    const auto target_policy = resolve_nvfp4_policy(opts.target_nvfp4_policy, "NVBLINK_NVFP4_POLICY");
    const auto draft_policy = resolve_nvfp4_policy(opts.draft_nvfp4_policy, "NVBLINK_DRAFT_NVFP4_POLICY", true);
    opts_.prefill_nvfp4_policy = nvfp4_policy_name(resolve_phase_policy(
        opts.prefill_nvfp4_policy, "NVBLINK_PREFILL_NVFP4_POLICY", target_policy));
    opts_.verify_nvfp4_policy = nvfp4_policy_name(resolve_phase_policy(
        opts.verify_nvfp4_policy, "NVBLINK_VERIFY_NVFP4_POLICY", target_policy));
    opts_.nvfp4_residual_mode = nvfp4_residual_mode_name(resolve_nvfp4_residual_mode(opts.nvfp4_residual_mode));
    if (const char* path = std::getenv("NVBLINK_ATTN_STATIC_SCALES"); path && opts_.attn_static_scales_path.empty())
        opts_.attn_static_scales_path = path;
    if (opts.verbose) std::fprintf(stderr, "[nvfp4] target=%s draft=%s prefill=%s verify=%s residual=%s static=%s\n",
        nvfp4_policy_name(target_policy), nvfp4_policy_name(draft_policy), opts_.prefill_nvfp4_policy.c_str(),
        opts_.verify_nvfp4_policy.c_str(), opts_.nvfp4_residual_mode.c_str(),
        opts_.attn_static_scales_path.empty() ? "off" : opts_.attn_static_scales_path.c_str());
    if (opts_.devices.empty() || opts_.devices.size() > 2) {
        throw std::invalid_argument("GlimmerEngine supports 1 or 2 devices per replica");
    }
    tp_size_ = static_cast<int>(opts_.devices.size());
    cfg_ = GlimmerConfig::load(opts_.model_dir);
    max_context_ = std::min(opts_.max_context, cfg_.max_position_embeddings);
    bool enable_fp8_kv = std::getenv("NVBLINK_DISABLE_FP8_KV") == nullptr;
    for (int dev : opts_.devices) {
        int major = 0, minor = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
        enable_fp8_kv = enable_fp8_kv && (major > 8 || (major == 8 && minor >= 9));
    }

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
        comm_->init(opts_.devices[0], opts_.devices[1], max_ar_bytes);
        if (opts_.verbose) {
            std::fprintf(stderr, "[nvblink] DualGpuComm(%d, %d): p2p=%s, max_ar_bytes=%.2f MB\n",
                         opts_.devices[0], opts_.devices[1], comm_->p2p_enabled ? "yes" : "no (mapped-host)",
                         double(max_ar_bytes) / (1024.0 * 1024.0));
        }
    }

    workers_.resize(tp_size_);
    for (int r = 0; r < tp_size_; ++r) {
        workers_[r] = std::make_unique<GlimmerWorker>();
    }

    if (tp_size_ == 1) {
        RankShard s = make_rank_shard(cfg_, 1, 0, 1.0f);
        workers_[0]->init(cfg_, s, opts_.model_dir, opts_.draft_model_dir, opts_.devices[0], opts_.max_batch, max_context_,
                          opts_.prefill_chunk, 0, opts_.gpu_mem_util, opts_.gpu_reserve_gb, enable_fp8_kv, opts_.use_cuda_graphs, opts_.verbose, target_policy, draft_policy, opts_);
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
                                  opts_.prefill_chunk, 0, opts_.gpu_mem_util, opts_.gpu_reserve_gb, enable_fp8_kv, opts_.use_cuda_graphs, opts_.verbose, target_policy, draft_policy, opts_);
            } catch (...) { e0 = std::current_exception(); }
        });
        std::thread t1([&] {
            try {
                workers_[1]->init(cfg_, s1, opts_.model_dir, opts_.draft_model_dir, opts_.devices[1], opts_.max_batch, max_context_,
                                  opts_.prefill_chunk, 0, opts_.gpu_mem_util, opts_.gpu_reserve_gb, enable_fp8_kv, opts_.use_cuda_graphs, opts_.verbose, target_policy, draft_policy, opts_);
            } catch (...) { e1 = std::current_exception(); }
        });
        t0.join();
        t1.join();
        if (e0) std::rethrow_exception(e0);
        if (e1) std::rethrow_exception(e1);
        num_global_blocks_ = std::min(workers_[0]->num_global_blocks, workers_[1]->num_global_blocks);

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
size_t GlimmerEngine::global_block_bytes_active() const {
    return use_fp8_kv() ? global_block_bytes_fp8(workers_[0]->shard.local_kv_heads)
                        : global_block_bytes(workers_[0]->shard.local_kv_heads);
}
size_t GlimmerEngine::local_slot_bytes_active() const {
    return use_fp8_kv() ? local_slot_bytes_fp8(workers_[0]->shard.local_kv_heads)
                        : local_slot_bytes(workers_[0]->shard.local_kv_heads);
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
            int cap_T = std::min(len, workers_[0]->max_capture_T);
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
