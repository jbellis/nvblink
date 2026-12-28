#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace nvb {
struct ServeConfig {
    std::string target_nvfp4_policy, draft_nvfp4_policy;
    std::string prefill_nvfp4_policy, verify_nvfp4_policy, nvfp4_residual_mode, attn_static_scales_path;
    std::string socket_path;
    std::string model_dir;
    std::string draft_model_dir;
    std::vector<int> devices{0};
    float tp_split = -1.0f;
    int max_batch = 8;
    int max_context = 131072;
    int prefill_chunk = 2048;
    int prefix_checkpoint_interval = 0;
    float gpu_mem_util = 0.90f;
    float gpu_reserve_gb = 0.75f;
    float cpu_kv_gb = 0.0f;
    int cpu_tail_slots = 0;
    std::string disk_kv_dir;
    float disk_kv_gb = 0.0f;
    int disk_tail_slots = 0;
    std::string speculative = "none";
    int dflash_n_draft = 7;
    int dflash_max_verify_rows = 0; // 0 = auto (192 on all-SM120, 64 otherwise)
    int ar_blocks = 24;
};
struct ServeSampleParams {
    float temperature = 0.0f;
    float top_p = 0.95f;
    int top_k = 64;
    uint64_t seed = 0;
    uint64_t pos = 0;
};
int run_serve_daemon(const ServeConfig& sc);
}
