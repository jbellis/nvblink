#include "../src/sampling_math.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

namespace {
constexpr int kVocab = 8;
constexpr int kTreeNodes = 16;

struct Node {
    int token = 0;
    int parent = -1;
    int depth = 0;
    uint16_t mask = 1;
    float log_score = 0.0f;
};

struct FrontierEntry {
    float score = 0.0f;
    int token = 0;
    int parent = 0;
    int depth = 0;
    bool used = false;
};

int categorical(const std::array<float, kVocab>& p, uint64_t seed, uint64_t pos, uint64_t key) {
    const double u = nvb::rng_u01(seed, pos, key);
    double acc = 0.0;
    for (int i = 0; i < kVocab; ++i) {
        acc += p[i];
        if (u < acc) return i;
    }
    return kVocab - 1;
}

int race(const std::array<float, kVocab>& p, uint64_t seed, uint64_t pos) {
    std::array<int32_t, kVocab> ids{};
    for (int i = 0; i < kVocab; ++i) ids[i] = i;
    return nvb::sample_exp_race(ids.data(), p.data(), kVocab, seed, pos);
}

std::vector<Node> build_ze_tree(const std::array<float, kVocab>& q, uint64_t seed,
                                uint64_t start_pos, float beta) {
    std::vector<Node> nodes(1);
    std::vector<FrontierEntry> frontier;
    int expand = 0;
    for (int step = 0; step < kTreeNodes - 1; ++step) {
        if (expand >= 0 && nodes[expand].depth < kTreeNodes - 1) {
            const int parent = expand;
            const int depth = nodes[parent].depth;
            std::array<double, kVocab> a{};
            double amax = -1e300;
            const uint64_t pos = start_pos + depth + 1;
            for (int token = 0; token < kVocab; ++token) {
                if (q[token] > 1e-8f) {
                    a[token] = double(beta) * std::log(nvb::rng_u01(seed, pos, uint64_t(token) + 1)) / q[token];
                    amax = std::max(amax, a[token]);
                } else {
                    a[token] = -1e300;
                }
            }
            double z = 0.0;
            for (double x : a) if (x > -1e299) z += std::exp(x - amax);
            const double log_z = amax + std::log(z);
            for (int token = 0; token < kVocab; ++token) {
                if (a[token] > -1e299) {
                    frontier.push_back({float(nodes[parent].log_score + a[token] - log_z),
                                        token, parent, depth + 1, false});
                }
            }
        }
        int pick = -1;
        for (int i = 0; i < int(frontier.size()); ++i) {
            if (!frontier[i].used && (pick < 0 || frontier[i].score > frontier[pick].score)) pick = i;
        }
        assert(pick >= 0);
        frontier[pick].used = true;
        Node node;
        node.token = frontier[pick].token;
        node.parent = frontier[pick].parent;
        node.depth = frontier[pick].depth;
        node.mask = uint16_t(nodes[node.parent].mask | (1u << nodes.size()));
        node.log_score = frontier[pick].score;
        nodes.push_back(node);
        expand = node.depth < kTreeNodes - 1 && step + 1 < kTreeNodes - 1 ? int(nodes.size() - 1) : -1;
    }
    return nodes;
}

// Truncates a ZE tree to its first `keep` nodes, as the mixed 16/8 verify shaping does. Nodes are appended
// parent-before-child, so the prefix is a valid subtree; masks of kept nodes only ever reference kept nodes.
void truncate_tree(std::vector<Node>& nodes, int keep) {
    if (int(nodes.size()) <= keep) return;
    nodes.resize(keep);
    for (int n = 0; n < keep; ++n) nodes[n].mask &= 0xFFu;
}

void check_tree_invariants(const std::vector<Node>& nodes) {
    assert(!nodes.empty() && nodes[0].parent == -1 && nodes[0].mask == 1);
    for (int n = 1; n < int(nodes.size()); ++n) {
        assert(nodes[n].parent >= 0 && nodes[n].parent < n);                 // parent before child
        assert(nodes[n].depth == nodes[nodes[n].parent].depth + 1);
        assert(nodes[n].mask == (nodes[nodes[n].parent].mask | (1u << n)));  // ancestors + self only
        assert(nodes[n].mask < (1u << (n + 1)));
        assert(std::isfinite(nodes[n].log_score) && nodes[n].log_score <= 0.0f);
        for (int m = 0; m < n; ++m)
            assert(!(nodes[m].parent == nodes[n].parent && nodes[m].token == nodes[n].token)); // distinct children
    }
}

int ze_verify(const std::array<float, kVocab>& p, const std::array<float, kVocab>& q,
              uint64_t seed, uint64_t start_pos, std::vector<int>& emitted, int keep_nodes = kTreeNodes) {
    auto nodes = build_ze_tree(q, seed, start_pos, 0.25f);
    truncate_tree(nodes, keep_nodes);
    check_tree_invariants(nodes);
    int u = 0;
    int accepted = 0;
    while (true) {
        const int z = race(p, seed, start_pos + nodes[u].depth + 1);
        emitted.push_back(z);
        int next = -1;
        for (int n = 1; n < int(nodes.size()); ++n) {
            if (nodes[n].parent == u && nodes[n].token == z) {
                next = n;
                break;
            }
        }
        if (next < 0) break;
        u = next;
        ++accepted;
    }
    return accepted + 1;
}

int linear_accept_length(const std::array<float, kVocab>& p, const std::array<float, kVocab>& q,
                         uint64_t seed, uint64_t start_pos) {
    int accepted = 0;
    for (int depth = 0; depth < kTreeNodes - 1; ++depth) {
        const uint64_t pos = start_pos + depth + 1;
        const int draft = categorical(q, seed, pos, 0xDF1A5202ULL);
        const double u = nvb::rng_u01(seed, pos, 0xACC35701ULL);
        if (u * q[draft] > p[draft]) break;
        ++accepted;
    }
    return accepted + 1;
}
}

int main() {
    using namespace nvb;
    assert(splitmix64(0)==0xe220a8397b1dcdafULL);
    assert(splitmix64(1)==0x910a2dec89025cc1ULL);
    for(uint64_t i=0;i<10000;++i) { auto x=rng_u01(42,i,7); assert(x>0 && x<1); assert(x==rng_u01(42,i,7)); }
    const float sub=std::numeric_limits<float>::denorm_min();
    const float vals[]={-100.f,-1.f,-sub,-0.f,0.f,sub,1.f,100.f};
    for(unsigned i=0;i<sizeof(vals)/sizeof(*vals);++i) {
        float x=ordered_u32_to_float(float_to_ordered_u32(vals[i]));
        assert(x==vals[i] && std::signbit(x)==std::signbit(vals[i]));
        if(i) assert(float_to_ordered_u32(vals[i-1])<float_to_ordered_u32(vals[i]));
    }

    {
        // Host Gumbel-max sampler used for stochastic finishing prefill rows of a mixed forward.
        const float v[4] = {5.0f, 4.0f, 1.0f, -3.0f};
        const int32_t id[4] = {70, 12, 5, 9};
        assert(sample_topk_gumbel_host(v, id, 4, 0.0f, 1.0f, 0, 1, 2) == 70);   // greedy
        assert(sample_topk_gumbel_host(v, id, 4, 1.0f, 1.0f, 1, 1, 2) == 70);   // top_k = 1
        int hist[4] = {};
        for (uint64_t pos = 0; pos < 20000; ++pos) {
            const int32_t t = sample_topk_gumbel_host(v, id, 4, 1.0f, 1.0f, 0, 7, pos);
            assert(t == sample_topk_gumbel_host(v, id, 4, 1.0f, 1.0f, 0, 7, pos));
            for (int i = 0; i < 4; ++i) hist[i] += t == id[i];
        }
        double z = 0.0; for (float x : v) z += std::exp(double(x - v[0]));
        for (int i = 0; i < 4; ++i) assert(std::fabs(hist[i] / 20000.0 - std::exp(double(v[i] - v[0])) / z) < 0.02);
    }
    const std::array<float, kVocab> p = {0.34f, 0.23f, 0.16f, 0.11f, 0.07f, 0.05f, 0.025f, 0.015f};
    const std::array<int32_t, kVocab> ids = {0, 1, 2, 3, 4, 5, 6, 7};
    std::array<int, kVocab> counts{};
    constexpr int draws = 200000;
    for (int i = 0; i < draws; ++i) ++counts[sample_exp_race(ids.data(), p.data(), kVocab, 17, i)];
    float max_abs_error = 0.0f;
    for (int i = 0; i < kVocab; ++i) {
        max_abs_error = std::max(max_abs_error, std::fabs(float(counts[i]) / draws - p[i]));
    }
    assert(max_abs_error < 0.004f);

    std::array<float, kVocab> q{};
    float q_sum = 0.0f;
    for (int i = 0; i < kVocab; ++i) {
        q[i] = p[(i + 1) % kVocab];
        q_sum += q[i];
    }
    for (float& x : q) x /= q_sum;
    assert(q != p);

    double ze_total = 0.0;
    double linear_total = 0.0;
    int verifies = 0;
    for (int rollout = 0; rollout < 500; ++rollout) {
        const uint64_t seed = 0x12345678ULL + uint64_t(rollout) * 0x9e3779b9ULL;
        std::vector<int> reference;
        for (int pos = 1; pos <= 24; ++pos) reference.push_back(race(p, seed, pos));
        std::vector<int> actual;
        uint64_t pos = 0;
        while (actual.size() < reference.size()) {
            const int ze_advance = ze_verify(p, q, seed, pos, actual);
            const int linear_advance = linear_accept_length(p, q, seed, pos);
            ze_total += ze_advance;
            linear_total += linear_advance;
            ++verifies;
            pos += ze_advance;
        }
        assert(std::equal(reference.begin(), reference.end(), actual.begin()));
    }
    // Mixed 16/8 verify shaping: a tree cut to its first 8 nodes must stay lossless (every emitted token is
    // still the target's exponential-race sample) and, with fewer nodes, can only accept fewer tokens.
    {
        double trunc_total = 0.0;
        int trunc_verifies = 0;
        for (int rollout = 0; rollout < 500; ++rollout) {
            const uint64_t seed = 0xabcdef01ULL + uint64_t(rollout) * 0x9e3779b9ULL;
            std::vector<int> reference;
            for (int pos = 1; pos <= 24; ++pos) reference.push_back(race(p, seed, pos));
            std::vector<int> actual;
            uint64_t pos = 0;
            while (actual.size() < reference.size()) {
                const int advance = ze_verify(p, q, seed, pos, actual, 8);
                assert(advance >= 1 && advance <= 8);
                trunc_total += advance;
                ++trunc_verifies;
                pos += advance;
            }
            assert(std::equal(reference.begin(), reference.end(), actual.begin()));
        }
        const double trunc_mean = trunc_total / trunc_verifies;
        std::fprintf(stderr, "ZE 8-node mean_accept_len=%.3f\n", trunc_mean);
        assert(trunc_mean > 1.0);
        // The log-prob ranking used to pick which lanes keep 16 nodes: values are finite, <= 0, and the
        // expected extra accepted mass of nodes [8,16) is non-negative and bounded by the node count.
        const auto nodes = build_ze_tree(q, 99, 0, 0.25f);
        check_tree_invariants(nodes);
        float extra = 0.0f;
        for (int k = 8; k < int(nodes.size()); ++k) extra += std::exp(nodes[k].log_score);
        assert(extra >= 0.0f && extra <= float(kTreeNodes - 8));
    }
    const double ze_mean = ze_total / verifies;
    const double linear_mean = linear_total / verifies;
    std::fprintf(stderr, "sample_exp_race max_abs_error=%.6f; ZE mean_accept_len=%.3f; linear=%.3f\n",
                 max_abs_error, ze_mean, linear_mean);
    assert(ze_mean > linear_mean);
}
