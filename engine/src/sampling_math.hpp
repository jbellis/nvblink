#pragma once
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
NVB_HD inline float rng_u01_f32_from_base(uint64_t base_mix, uint64_t key) {
    uint64_t x = splitmix64(base_mix ^ splitmix64(key));
    float u = (float(uint32_t(x >> 41)) + 0.5f) * 0x1p-23f;
    return u < 1.0f ? u : 0x1.fffffep-1f;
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
