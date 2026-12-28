#include "json_minimal.hpp"
#include "model.hpp"
#include "server.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<int> parse_devices(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoi(item));
    }
    return out;
}

int run_verify_ref(nvb::GlimmerEngine& engine, const std::string& ref_path, bool trace_layers) {
    std::ifstream ifs(ref_path);
    if (!ifs) {
        std::fprintf(stderr, "Failed to open reference file: %s\n", ref_path.c_str());
        return 2;
    }
    std::string text((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    nvb::JsonValue root = nvb::parse_json(text);
    const auto& prompts = root.at("prompts").as_array();
    const int max_new = static_cast<int>(root.at("max_new_tokens").as_int());

    int failures = 0;
    int total_prefix = 0;
    int min_prefix = 1000000;

    for (size_t idx = 0; idx < prompts.size(); ++idx) {
        const auto& p = prompts[idx];
        const std::string name = p.at("name").as_string();
        std::vector<int32_t> prompt_ids;
        for (const auto& v : p.at("prompt_ids").as_array()) {
            prompt_ids.push_back(static_cast<int32_t>(v.as_int()));
        }
        std::vector<int32_t> ref_gen;
        for (const auto& v : p.at("generated_ids").as_array()) {
            ref_gen.push_back(static_cast<int32_t>(v.as_int()));
        }
        std::vector<int32_t> ref_top10_ids;
        std::vector<float> ref_top10_logits;
        for (const auto& v : p.at("step0_top10_ids").as_array()) ref_top10_ids.push_back(static_cast<int32_t>(v.as_int()));
        for (const auto& v : p.at("step0_top10_logits").as_array()) ref_top10_logits.push_back(static_cast<float>(v.as_double()));

        nvb::LayerTrace trace;
        if (trace_layers && idx == 0) {
            trace.enabled = true;
            trace.record_layers = {-1, 0, 1, 2, 3, 51, 999};
        }

        std::vector<int32_t> gen;
        std::vector<std::pair<int32_t, float>> top10;
        nvb::StepTiming timing{};
        engine.generate_greedy(0, prompt_ids, max_new, gen, &top10, &timing, trace.enabled ? &trace : nullptr);

        int prefix_match = 0;
        int cmp_n = static_cast<int>(std::min(gen.size(), ref_gen.size()));
        while (prefix_match < cmp_n && gen[prefix_match] == ref_gen[prefix_match]) {
            ++prefix_match;
        }
        total_prefix += prefix_match;
        min_prefix = std::min(min_prefix, prefix_match);

        bool top1_ok = (!top10.empty() && !ref_top10_ids.empty() && top10[0].first == ref_top10_ids[0]);
        float top1_logit_diff = (!top10.empty() && !ref_top10_logits.empty())
                                    ? std::fabs(top10[0].second - ref_top10_logits[0])
                                    : 999.0f;

        double prefill_tps = timing.prefill_ms > 0 ? (timing.prompt_tokens * 1000.0 / timing.prefill_ms) : 0.0;
        double decode_tps = (timing.decode_ms > 0 && timing.gen_tokens > 1)
                                ? ((timing.gen_tokens - 1) * 1000.0 / timing.decode_ms)
                                : 0.0;

        std::printf("[%s] len=%zu | step0 top1=%d (ref=%d, %s) logit=%.4f (ref=%.4f, diff=%.4f) | "
                    "prefix=%d/%d | prefill=%.0f tok/s | decode=%.1f tok/s (accept=%.2f)\n",
                    name.c_str(), prompt_ids.size(),
                    top10.empty() ? -1 : top10[0].first,
                    ref_top10_ids.empty() ? -1 : ref_top10_ids[0],
                    top1_ok ? "OK" : "MISMATCH",
                    top10.empty() ? 0.0f : top10[0].second,
                    ref_top10_logits.empty() ? 0.0f : ref_top10_logits[0],
                    top1_logit_diff,
                    prefix_match, cmp_n,
                    prefill_tps, decode_tps, timing.mean_accept_len);

        if (trace.enabled && p.contains("layer_traces")) {
            const auto& ref_traces = p.at("layer_traces");
            for (const auto& [k, entry] : trace.entries) {
                if (!ref_traces.contains(k)) continue;
                float ref_rms = static_cast<float>(ref_traces.at(k).at("rms").as_double());
                float max_d8 = 0.0f;
                const auto& r8 = ref_traces.at(k).at("first8").as_array();
                for (int j = 0; j < 8 && j < (int)r8.size(); ++j) {
                    max_d8 = std::max(max_d8, std::fabs(entry.first8[j] - static_cast<float>(r8[j].as_double())));
                }
                std::printf("  trace %-10s: rms=%.6f (ref=%.6f, diff=%.6f) max_first8_diff=%.6f\n",
                            k.c_str(), entry.rms, ref_rms, std::fabs(entry.rms - ref_rms), max_d8);
            }
        }

        if (!top1_ok || prefix_match < 4) {
            ++failures;
            std::printf("  first mismatch at step %d: got=%d ref=%d\n",
                        prefix_match,
                        prefix_match < cmp_n ? gen[prefix_match] : -1,
                        prefix_match < cmp_n ? ref_gen[prefix_match] : -1);
            std::printf("  top5 got: ");
            for (int j = 0; j < 5 && j < (int)top10.size(); ++j) {
                std::printf("(%d, %.4f) ", top10[j].first, top10[j].second);
            }
            std::printf("\n");
        }
    }

    double mean_prefix = prompts.empty() ? 0.0 : double(total_prefix) / double(prompts.size());
    std::printf("\nVERIFY SUMMARY: prompts=%zu failures=%d min_prefix=%d mean_prefix=%.1f\n",
                prompts.size(), failures, min_prefix, mean_prefix);
    return failures == 0 ? 0 : 1;
}

void run_bench(nvb::GlimmerEngine& engine) {
    std::printf("\n=== NVBLINK BENCHMARK (tp=%d) ===\n", engine.tp_size());

    // 1. Prefill benchmark
    for (int plen : {512, 2048, 4096}) {
        std::vector<int32_t> prompt(plen, 1000);
        prompt[0] = 200000;
        std::vector<int32_t> gen;
        nvb::StepTiming tm{};
        // warmup
        engine.generate_greedy(0, prompt, 2, gen, nullptr, &tm);
        // timed
        engine.generate_greedy(0, prompt, 2, gen, nullptr, &tm);
        double tps = tm.prefill_ms > 0 ? (plen * 1000.0 / tm.prefill_ms) : 0.0;
        std::printf("Prefill len=%4d: %7.2f ms (%8.1f tok/s)\n", plen, tm.prefill_ms, tps);
    }

    // 2. Single-stream decode benchmark at various contexts
    for (int ctx : {64, 2048, 8192}) {
        std::vector<int32_t> prompt(ctx, 1000);
        prompt[0] = 200000;
        std::vector<int32_t> gen;
        nvb::StepTiming tm{};
        engine.generate_greedy(0, prompt, 33, gen, nullptr, &tm);
        double tps = tm.decode_ms > 0 ? (32.0 * 1000.0 / tm.decode_ms) : 0.0;
        std::printf("Decode B=1 ctx=%5d (32 steps): %7.2f ms (%.2f ms/tok, %6.1f tok/s)\n",
                    ctx, tm.decode_ms, tm.decode_ms / 32.0, tps);
    }

    // 3. Batched decode benchmark (B=4, B=8)
    for (int B : {4, 8}) {
        if (B > engine.max_batch()) continue;
        const int ctx = 256;
        for (int s = 0; s < B; ++s) {
            engine.reset_slot(s);
            engine.ensure_slot_blocks(s, ctx + 64);
            std::vector<int32_t> p(ctx, 1000 + s);
            p[0] = 200000;
            std::vector<int32_t> slots(ctx, s);
            std::vector<int32_t> pos(ctx);
            for (int j = 0; j < ctx; ++j) pos[j] = j;
            nvb::ForwardRequest req{};
            req.token_ids = p.data();
            req.slots = slots.data();
            req.positions = pos.data();
            req.T = ctx;
            req.num_logits = 1;
            req.use_sliding_chunk = true;
            req.chunk_slot = s;
            req.chunk_start_pos = 0;
            engine.forward(req);
        }
        std::vector<int32_t> toks(B, 1000);
        std::vector<int32_t> slots(B);
        std::vector<int32_t> pos(B, ctx);
        for (int s = 0; s < B; ++s) slots[s] = s;
        // warmup
        for (int w = 0; w < 2; ++w) {
            nvb::ForwardRequest req{};
            req.token_ids = toks.data();
            req.slots = slots.data();
            req.positions = pos.data();
            req.T = B;
            req.num_logits = B;
            auto r = engine.forward(req);
            toks = r.argmax_ids;
            for (int s = 0; s < B; ++s) pos[s]++;
        }
        auto t0 = std::chrono::steady_clock::now();
        constexpr int kSteps = 32;
        for (int st = 0; st < kSteps; ++st) {
            nvb::ForwardRequest req{};
            req.token_ids = toks.data();
            req.slots = slots.data();
            req.positions = pos.data();
            req.T = B;
            req.num_logits = B;
            auto r = engine.forward(req);
            toks = r.argmax_ids;
            for (int s = 0; s < B; ++s) pos[s]++;
        }
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double total_tps = (B * kSteps) * 1000.0 / ms;
        std::printf("Decode B=%d ctx=%5d (32 steps): %7.2f ms (%.2f ms/step, %6.1f tok/s total, %.1f tok/s/user)\n",
                    B, ctx, ms, ms / kSteps, total_tps, total_tps / B);
    }
}

void print_usage(const char* argv0) {
    std::fprintf(stderr,
                 "Usage: %s --model-dir <dir> [--devices 0 | 0,1] [--tp 1|2] [--tp-split auto|<float>]\n"
                 "          [--max-batch 8] [--max-context 131072] [--prefill-chunk 2048]\n"
                 "          [--verify-ref bench/reference_outputs.json] [--trace-layers] [--bench]\n"
                 "          [--serve --socket <path> [--cpu-kv-gb F] [--cpu-tail-slots N]\n"
                 "           [--disk-kv-dir P --disk-kv-gb F --disk-tail-slots N]\n"
                 "           [--nvfp4-policy NAME] [--draft-nvfp4-policy NAME]\n"
                 "           [--prefill-nvfp4-policy NAME] [--verify-nvfp4-policy NAME]\n"
                 "           [--nvfp4-residual none|o|attn] [--attn-static-scales PATH]\n"
                 "           [--draft-model-dir D] [--speculative none|dflash2] [--dflash-n-draft N] [--dflash-max-verify-rows N]]\n",
                 argv0);
}

} // namespace

int main(int argc, char** argv) {
    nvb::EngineOptions opts;
    opts.model_dir = "/nfs/morannon/ssd/models/Muse-Glimmer-1.5-30B-NVFP4";
    nvb::ServeConfig serve_cfg;
    serve_cfg.model_dir = opts.model_dir;
    bool serve_mode = false;
    int tp_arg = 0;
    std::string verify_ref_path;
    bool trace_layers = false;
    bool do_bench = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_arg = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("Missing value for " + a);
            return argv[++i];
        };
        if (a == "--model-dir") {
            opts.model_dir = next_arg();
            serve_cfg.model_dir = opts.model_dir;
        } else if (a == "--nvfp4-policy") {
            serve_cfg.target_nvfp4_policy = opts.target_nvfp4_policy = next_arg();
        } else if (a == "--prefill-nvfp4-policy") {
            serve_cfg.prefill_nvfp4_policy = opts.prefill_nvfp4_policy = next_arg();
        } else if (a == "--verify-nvfp4-policy") {
            serve_cfg.verify_nvfp4_policy = opts.verify_nvfp4_policy = next_arg();
        } else if (a == "--nvfp4-residual") {
            serve_cfg.nvfp4_residual_mode = opts.nvfp4_residual_mode = next_arg();
        } else if (a == "--attn-static-scales") {
            serve_cfg.attn_static_scales_path = opts.attn_static_scales_path = next_arg();
        } else if (a == "--draft-nvfp4-policy") {
            serve_cfg.draft_nvfp4_policy = opts.draft_nvfp4_policy = next_arg();
        } else if (a == "--draft-model-dir") {
            opts.draft_model_dir = next_arg();
            serve_cfg.draft_model_dir = opts.draft_model_dir;
        } else if (a == "--devices") {
            opts.devices = parse_devices(next_arg());
            serve_cfg.devices = opts.devices;
        } else if (a == "--tp") {
            tp_arg = std::stoi(next_arg());
        } else if (a == "--tp-split") {
            std::string v = next_arg();
            opts.tp_split = (v == "auto") ? -1.0f : std::stof(v);
            serve_cfg.tp_split = opts.tp_split;
        } else if (a == "--max-batch") {
            opts.max_batch = std::stoi(next_arg());
            serve_cfg.max_batch = opts.max_batch;
        } else if (a == "--max-context") {
            opts.max_context = std::stoi(next_arg());
            serve_cfg.max_context = opts.max_context;
        } else if (a == "--prefill-chunk") {
            opts.prefill_chunk = std::stoi(next_arg());
            serve_cfg.prefill_chunk = opts.prefill_chunk;
        } else if (a == "--prefix-checkpoint-interval") {
            serve_cfg.prefix_checkpoint_interval = std::stoi(next_arg());
            if (serve_cfg.prefix_checkpoint_interval < 0) throw std::invalid_argument("prefix checkpoint interval must be nonnegative");
        } else if (a == "--gpu-mem-util") {
            opts.gpu_mem_util = std::stof(next_arg());
            serve_cfg.gpu_mem_util = opts.gpu_mem_util;
        } else if (a == "--gpu-reserve-gb") {
            opts.gpu_reserve_gb = std::stof(next_arg());
            serve_cfg.gpu_reserve_gb = opts.gpu_reserve_gb;
        } else if (a == "--ar-blocks") {
            opts.ar_blocks = std::stoi(next_arg());
            serve_cfg.ar_blocks = opts.ar_blocks;
        } else if (a == "--serve") {
            serve_mode = true;
        } else if (a == "--socket") {
            serve_cfg.socket_path = next_arg();
        } else if (a == "--cpu-kv-gb") {
            serve_cfg.cpu_kv_gb = std::stof(next_arg());
        } else if (a == "--cpu-tail-slots") {
            serve_cfg.cpu_tail_slots = std::stoi(next_arg());
        } else if (a == "--disk-kv-dir") {
            serve_cfg.disk_kv_dir = next_arg();
        } else if (a == "--disk-kv-gb") {
            serve_cfg.disk_kv_gb = std::stof(next_arg());
        } else if (a == "--disk-tail-slots") {
            serve_cfg.disk_tail_slots = std::stoi(next_arg());
        } else if (a == "--speculative") {
            serve_cfg.speculative = next_arg();
        } else if (a == "--dflash-n-draft") {
            opts.dflash_n_draft = std::stoi(next_arg());
            serve_cfg.dflash_n_draft = opts.dflash_n_draft;
        } else if (a == "--dflash-max-verify-rows") {
            serve_cfg.dflash_max_verify_rows = std::stoi(next_arg());
            if (serve_cfg.dflash_max_verify_rows < 0) throw std::invalid_argument("--dflash-max-verify-rows must be >= 0");
        } else if (a == "--no-cuda-graphs") {
            opts.use_cuda_graphs = false;
        } else if (a == "--tree-size") {
            (void)next_arg(); // accepted for compatibility
        } else if (a == "--verify-ref") {
            verify_ref_path = next_arg();
        } else if (a == "--trace-layers") {
            trace_layers = true;
        } else if (a == "--bench") {
            do_bench = true;
        } else if (a == "--help" || a == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }

    if (tp_arg > 0 && static_cast<int>(opts.devices.size()) != tp_arg) {
        std::fprintf(stderr, "Error: --tp %d does not match device count (%zu)\n", tp_arg, opts.devices.size());
        return 2;
    }

    if (serve_mode) {
        return nvb::run_serve_daemon(serve_cfg);
    }

    try {
        nvb::GlimmerEngine engine;
        engine.init(opts);
        int rc = 0;
        if (!verify_ref_path.empty()) {
            rc = run_verify_ref(engine, verify_ref_path, trace_layers);
        }
        if (do_bench) {
            run_bench(engine);
        }
        if (verify_ref_path.empty() && !do_bench) {
            std::fprintf(stderr, "Engine initialized cleanly. Pass --verify-ref or --bench.\n");
        }
        return rc;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FATAL: %s\n", ex.what());
        return 1;
    }
}
