#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#ifdef __CUDACC__
#define NVB_HD __host__ __device__
#else
#define NVB_HD
#endif
namespace nvb {
NVB_HD inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
NVB_HD inline double rng_u01(uint64_t seed, uint64_t pos, uint64_t key) {
    uint64_t x = splitmix64(seed ^ splitmix64(pos) ^ splitmix64(key));
    return (double(x >> 12) + 0.5) * 0x1p-52;
}
NVB_HD inline double exp_race_key(float prob, uint64_t seed, uint64_t pos, int32_t token_id) {
    if (prob <= 0.0f) return -1e300;
    const double u = rng_u01(seed, pos, static_cast<uint64_t>(token_id) + 1ULL);
    return log(u) / static_cast<double>(prob);
}
NVB_HD inline int32_t sample_exp_race(const int32_t* ids, const float* probs, int count,
                                      uint64_t seed, uint64_t pos) {
    if (count <= 0) return 0;
    int best = 0;
    double best_key = exp_race_key(probs[0], seed, pos, ids[0]);
    for (int i = 1; i < count; ++i) {
        const double key = exp_race_key(probs[i], seed, pos, ids[i]);
        if (key > best_key || (key == best_key && ids[i] < ids[best])) {
            best = i;
            best_key = key;
        }
    }
    return ids[best];
}
NVB_HD inline float rng_u01_f32_from_base(uint64_t base_mix, uint64_t key) {
    uint64_t x = splitmix64(base_mix ^ splitmix64(key));
    float u = (float(uint32_t(x >> 41)) + 0.5f) * 0x1p-23f;
    return u < 1.0f ? u : 0x1.fffffep-1f;
}
// Host mirror of sample_top_kernel (kernels_core.cu): Gumbel-max over a sorted softcapped top-K row,
// honoring top_k and top_p. Used for stochastic prefill-final tokens sampled on the host in mixed
// prefill/verify forwards. Differs from the device kernel only by expf/logf rounding (device uses fast-math).
inline int32_t sample_topk_gumbel_host(const float* vals, const int32_t* ids, int K, float temp, float top_p,
                                       int top_k, uint64_t seed, uint64_t pos) {
    int n = K;
    if (top_k > 0) n = n < top_k ? n : top_k;
    if (n <= 0) return -1;
    if (temp <= 0.0f) return ids[0];
    const float mx = vals[0];
    float total = 0.0f;
    for (int i = 0; i < n; ++i) if (ids[i] >= 0) total += expf((vals[i] - mx) / temp);
    float cumulative = 0.0f, best = -INFINITY;
    int bi = -1;
    const uint64_t base = seed ^ splitmix64(pos);
    for (int i = 0; i < n; ++i) {
        if (ids[i] < 0) continue;
        if (i > 0 && top_p < 1.0f && cumulative >= top_p * total) break;
        const float z = (vals[i] - mx) / temp;
        cumulative += expf(z);
        const float u = rng_u01_f32_from_base(base, uint64_t(ids[i]) + 1);
        const float score = z - logf(-logf(u));
        if (bi < 0 || score > best || (score == best && ids[i] < bi)) { best = score; bi = ids[i]; }
    }
    return bi;
}
NVB_HD inline uint32_t float_to_ordered_u32(float x) {
    union {float f; uint32_t u;} bits; bits.f=x;
    return bits.u ^ (uint32_t(-int32_t(bits.u >> 31)) | 0x80000000u);
}
NVB_HD inline float ordered_u32_to_float(uint32_t x) {
    union {float f; uint32_t u;} bits;
    bits.u = x ^ ((x & 0x80000000u) ? 0x80000000u : 0xffffffffu);
    return bits.f;
}
}
#undef NVB_HD
