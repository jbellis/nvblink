#pragma once

#include "json_minimal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace nvb {

struct GlimmerConfig {
    int hidden_size = 6656;
    int intermediate_size = 19968;
    int num_hidden_layers = 52;
    int num_attention_heads = 32;
    int num_key_value_heads = 2;
    int head_dim = 128;
    int vocab_size = 202048;
    int sliding_window = 2048;
    int max_position_embeddings = 1048576;
    int bos_token_id = 200000;
    int eos_token_id = 200001;
    int pad_token_id = 200018;
    float rms_norm_eps = 1e-5f;
    float post_norm_eps = 1e-8f;
    float qk_scale_factor = 3.87f;
    float output_multiplier = 0.19611613513818404f;
    float final_logit_softcapping = 20.0f;
    float rope_theta = 500000.0f;
    std::vector<bool> is_sliding;        // size 52; true for sliding_attention, false for full_attention
    std::vector<float> layer_rope_theta; // size 52; 500000.0 for sliding, 0.0 for full (NoPE)
    std::vector<int> global_layer_idx;   // size 52; 0..12 for global, -1 for sliding
    std::vector<int> local_layer_idx;    // size 52; 0..38 for sliding, -1 for global
    int num_global_layers = 13;
    int num_local_layers = 39;

    static GlimmerConfig load(const std::string& model_dir);
};

struct RankShard {
    int tp_size = 1;
    int rank = 0;
    int local_q_heads = 32;
    int local_kv_heads = 2;
    int q_head_start = 0;
    int kv_head_start = 0;
    int inter_start = 0;
    int local_inter = 19968;
    int vocab_start = 0;
    int local_vocab = 202048;

    int local_q_dim() const { return local_q_heads * 128; }
    int local_kv_dim() const { return local_kv_heads * 128; }
};

namespace detail {

inline std::string read_text_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

inline int json_int(const JsonValue& obj, const char* key, int dflt) {
    return obj.contains(key) && obj.at(key).is_number() ? static_cast<int>(obj.at(key).as_int()) : dflt;
}

inline float json_float(const JsonValue& obj, const char* key, float dflt) {
    return obj.contains(key) && obj.at(key).is_number() ? static_cast<float>(obj.at(key).as_double()) : dflt;
}

} // namespace detail

inline GlimmerConfig GlimmerConfig::load(const std::string& model_dir) {
    const std::string path = model_dir + "/config.json";
    const JsonValue root = parse_json(detail::read_text_file(path));
    // Multimodal checkpoints nest the LM config under "text_config".
    const JsonValue& tc = root.contains("text_config") ? root.at("text_config") : root;

    GlimmerConfig c;
    c.hidden_size = detail::json_int(tc, "hidden_size", c.hidden_size);
    c.intermediate_size = detail::json_int(tc, "intermediate_size", c.intermediate_size);
    c.num_hidden_layers = detail::json_int(tc, "num_hidden_layers", c.num_hidden_layers);
    c.num_attention_heads = detail::json_int(tc, "num_attention_heads", c.num_attention_heads);
    c.num_key_value_heads = detail::json_int(tc, "num_key_value_heads", c.num_key_value_heads);
    c.head_dim = detail::json_int(tc, "head_dim", c.head_dim);
    c.vocab_size = detail::json_int(tc, "vocab_size", c.vocab_size);
    c.sliding_window = detail::json_int(tc, "sliding_window", c.sliding_window);
    c.max_position_embeddings = detail::json_int(tc, "max_position_embeddings", c.max_position_embeddings);
    c.bos_token_id = detail::json_int(tc, "bos_token_id", c.bos_token_id);
    c.eos_token_id = detail::json_int(tc, "eos_token_id", c.eos_token_id);
    c.pad_token_id = detail::json_int(tc, "pad_token_id", c.pad_token_id);
    c.rms_norm_eps = detail::json_float(tc, "rms_norm_eps", c.rms_norm_eps);
    c.post_norm_eps = detail::json_float(tc, "post_norm_eps", c.post_norm_eps);
    c.qk_scale_factor = detail::json_float(tc, "qk_scale_factor", c.qk_scale_factor);
    c.output_multiplier = detail::json_float(tc, "output_multiplier", c.output_multiplier);
    c.final_logit_softcapping = detail::json_float(tc, "final_logit_softcapping", c.final_logit_softcapping);

    if (tc.contains("rope_parameters") && tc.at("rope_parameters").is_object()) {
        c.rope_theta = detail::json_float(tc.at("rope_parameters"), "rope_theta", c.rope_theta);
    } else {
        c.rope_theta = detail::json_float(tc, "rope_theta", c.rope_theta);
    }

    if (c.head_dim != 128) {
        throw std::runtime_error("GlimmerConfig: head_dim must be 128 (got " + std::to_string(c.head_dim) + ")");
    }

    const int L = c.num_hidden_layers;
    c.is_sliding.assign(L, true);
    if (tc.contains("layer_types") && tc.at("layer_types").is_array()) {
        const auto& lt = tc.at("layer_types").as_array();
        if (static_cast<int>(lt.size()) != L) {
            throw std::runtime_error("GlimmerConfig: layer_types size != num_hidden_layers");
        }
        for (int i = 0; i < L; ++i) {
            const std::string& s = lt[i].as_string();
            if (s == "sliding_attention") c.is_sliding[i] = true;
            else if (s == "full_attention") c.is_sliding[i] = false;
            else throw std::runtime_error("GlimmerConfig: unknown layer type '" + s + "'");
        }
    } else {
        // Fallback: every 4th layer is global.
        for (int i = 0; i < L; ++i) c.is_sliding[i] = ((i + 1) % 4) != 0;
    }

    c.layer_rope_theta.assign(L, 0.0f);
    const bool have_theta = tc.contains("layer_rope_theta") && tc.at("layer_rope_theta").is_array() &&
                            static_cast<int>(tc.at("layer_rope_theta").as_array().size()) == L;
    for (int i = 0; i < L; ++i) {
        if (have_theta) c.layer_rope_theta[i] = static_cast<float>(tc.at("layer_rope_theta").as_array()[i].as_double());
        else c.layer_rope_theta[i] = c.is_sliding[i] ? c.rope_theta : 0.0f;
    }

    c.global_layer_idx.assign(L, -1);
    c.local_layer_idx.assign(L, -1);
    int ng = 0, nl = 0;
    for (int i = 0; i < L; ++i) {
        if (c.is_sliding[i]) c.local_layer_idx[i] = nl++;
        else c.global_layer_idx[i] = ng++;
    }
    c.num_global_layers = ng;
    c.num_local_layers = nl;
    return c;
}

inline RankShard make_rank_shard(const GlimmerConfig& cfg, int tp_size, int rank, float rank0_fraction = 0.5f) {
    RankShard s;
    s.tp_size = tp_size;
    s.rank = rank;
    if (tp_size == 1) {
        if (rank != 0) throw std::runtime_error("make_rank_shard: rank must be 0 for tp_size 1");
        s.local_q_heads = cfg.num_attention_heads;
        s.local_kv_heads = cfg.num_key_value_heads;
        s.q_head_start = 0;
        s.kv_head_start = 0;
        s.inter_start = 0;
        s.local_inter = cfg.intermediate_size;
        s.vocab_start = 0;
        s.local_vocab = cfg.vocab_size;
        return s;
    }
    if (tp_size != 2) throw std::runtime_error("make_rank_shard: only tp_size 1 or 2 is supported");
    if (rank < 0 || rank > 1) throw std::runtime_error("make_rank_shard: rank must be 0 or 1");
    if (cfg.num_attention_heads % 2 != 0 || cfg.num_key_value_heads % 2 != 0) {
        throw std::runtime_error("make_rank_shard: head counts must be even for TP2");
    }

    s.local_q_heads = cfg.num_attention_heads / 2;
    s.local_kv_heads = cfg.num_key_value_heads / 2;
    s.q_head_start = rank * s.local_q_heads;
    s.kv_head_start = rank * s.local_kv_heads;

    const float frac = std::min(0.75f, std::max(0.25f, rank0_fraction));
    // Rank 0 share is rounded to a multiple of 128 so K/16 scale groups and MMA tiles stay aligned
    // (intermediate_size is itself a multiple of 128, so rank 1 stays aligned too).
    auto split = [&](int total) {
        int r0 = static_cast<int>(std::lround(static_cast<double>(total) * frac / 128.0)) * 128;
        r0 = std::max(128, std::min(r0, total - 128));
        return r0;
    };
    const int inter0 = split(cfg.intermediate_size);
    const int vocab0 = split(cfg.vocab_size);
    if (rank == 0) {
        s.inter_start = 0;
        s.local_inter = inter0;
        s.vocab_start = 0;
        s.local_vocab = vocab0;
    } else {
        s.inter_start = inter0;
        s.local_inter = cfg.intermediate_size - inter0;
        s.vocab_start = vocab0;
        s.local_vocab = cfg.vocab_size - vocab0;
    }
    return s;
}

} // namespace nvb
