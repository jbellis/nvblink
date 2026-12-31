// SM86+ quantized KV cache layout and scalar reference codec (INT4 asymmetric group-32 global
// layers + INT8 sliding-window layers). Plain C++/CUDA header: the CPU unit test and the CUDA
// kernels share every byte offset and the scalar arithmetic defined here.
//
// Provenance: the global INT4 record (nibble order, precomputed widening words with the 13-bit
// multiplier, three scale bits per group, +128 rounding offset, "up5" scale rounding) and the INT8
// row quantizer (up5 scale, V floor 2^-14) follow QEngine (MIT, Copyright (c) 2026 Krzysztof Jagus,
// https://github.com/bpx03/QEngine, commit f5d940ad8a86535e42a49d8abb2c9e17c1a83ccd,
// src/models/glimmer/{kv_form.h,kernels/kv_rows.cuh}); see third_party/QENGINE_LICENSE. The idea of
// precomputed widening metadata in the page and the planar scale placement were cross-checked with
// Glimmer Forge (MIT, Copyright (c) 2026 Glimmer Forge contributors,
// https://github.com/ApatheticMioz/glimmer-forge, commit
// 7a2ef3fe7e8c6332609f48042f3fb7079e19cab8, cuda/glimmer_common.cuh); see
// third_party/GLIMMER_FORGE_LICENSE. The two readers use different coefficient conventions and
// must never be mixed.
//
// Byte contract (all arrays row-major, H = local KV heads):
//   Global pool   [phys_block, 13, 2, 32, H]  80 B records: bytes 0..63 INT4 codes
//                 (byte 16g+j = a[32g+j] | a[32g+j+16] << 4, j < 16), bytes 64..79 four LE u32
//                 widening words (m & 8191) | (scale bits of group g << 13) | (c << 16).
//   Local ring    [slot, 39, 2, 2080, H]      planar 132 B/row: INT8 data at 128*i, float scale at
//                 128*N*H + 4*i inside each [N, H] plane (i = row*H + head, N = 2080).
//   Chunk K, V    [T, H] planes, same planar layout with N = chunk row capacity.
//   Tree K, V     [52, max_tree_T, H] planes (stride 132*N*H per layer). Global layers store the
//                 exact 80 B packed record at 80*i from the layer base (rest unused), so a commit
//                 copies the accepted bytes without re-quantizing.
//   Q             [T, 16*H heads] planar, N = row capacity, heads = number of query heads.
#pragma once
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#define NVB_KV_HD __host__ __device__
#else
#define NVB_KV_HD
#endif

namespace nvb {

inline constexpr int kKvNumLayers = 52, kKvNumGlobalLayers = 13, kKvNumLocalLayers = 39;
inline constexpr int kKvHeadDim = 128, kKvGlobalBlockTokens = 32, kKvLocalRingStride = 2080, kKvTailRows = 2048;
inline constexpr int kKvGroup = 32, kKvGroups = 4;
inline constexpr int kKvGlobalRecordBytes = 80, kKvGlobalCodeBytes = 64, kKvLocalRecordBytes = 132;

enum KvMode : int { KV_FP16 = 0, KV_FP8 = 1, KV_INT4_INT8 = 2 };

// Physical GPU selection policy: INT4/INT8 KV is auto-selected only when every device in a replica is
// compute capability 8.6/8.7/8.9 (sm_80 and sm_90+/Blackwell keep legacy FP8/FP16 selection).
// Because the INT8 KV kernels require only sm_80 instructions (cp.async, ldmatrix, mma.m16n8k32.s8/u8),
// real kernels are compiled into every sm_8x image (including compute_80/sm_80) and stubbed only in
// sm_90+ images (never selected on sm_90+ and never loadable by a physical sm_8x GPU).
constexpr bool kv_int8_device_ok(int cc_major, int cc_minor) { return cc_major == 8 && cc_minor >= 6; }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800 || __CUDA_ARCH__ >= 900)
#define NVB_INT8_KV_STUB 1
#else
#define NVB_INT8_KV_STUB 0
#endif

// ---- sizes ---------------------------------------------------------------------------------
NVB_KV_HD constexpr size_t kv_i8_plane_bytes(size_t rows, size_t heads) { return size_t(kKvLocalRecordBytes) * rows * heads; }
NVB_KV_HD constexpr size_t kv_i8_scale_base(size_t rows, size_t heads) { return size_t(kKvHeadDim) * rows * heads; }
NVB_KV_HD constexpr size_t kv_i8_data_off(size_t i) { return size_t(kKvHeadDim) * i; }
NVB_KV_HD constexpr size_t kv_i8_scale_off(size_t rows, size_t heads, size_t i) { return kv_i8_scale_base(rows, heads) + 4 * i; }

NVB_KV_HD constexpr size_t global_plane_bytes_int8(int heads) { return size_t(kKvGlobalBlockTokens) * kKvGlobalRecordBytes * heads; }
NVB_KV_HD constexpr size_t global_block_bytes_int8(int heads) { return size_t(kKvNumGlobalLayers) * 2 * global_plane_bytes_int8(heads); }
NVB_KV_HD constexpr size_t local_plane_bytes_int8(int heads) { return kv_i8_plane_bytes(kKvLocalRingStride, heads); }
NVB_KV_HD constexpr size_t local_slot_bytes_int8(int heads) { return size_t(kKvNumLocalLayers) * 2 * local_plane_bytes_int8(heads); }
// Compact chronological tail snapshot [39, 2, n, H] planar, n = min(len, 2048).
NVB_KV_HD constexpr size_t local_tail_rows_int8(int len) { return size_t(len < kKvTailRows ? (len < 0 ? 0 : len) : kKvTailRows); }
NVB_KV_HD constexpr size_t local_tail_bytes_int8(int len, int heads) {
    return size_t(kKvNumLocalLayers) * 2 * kv_i8_plane_bytes(local_tail_rows_int8(len), heads);
}
NVB_KV_HD constexpr size_t tree_layer_bytes_int8(int max_tree_T, int heads) { return kv_i8_plane_bytes(max_tree_T, heads); }
NVB_KV_HD constexpr size_t tree_plane_bytes_int8(int max_tree_T, int heads) { return size_t(kKvNumLayers) * tree_layer_bytes_int8(max_tree_T, heads); }

// ---- addresses (byte offsets) ----------------------------------------------------------------
NVB_KV_HD constexpr size_t global_plane_off_int8(size_t block, int layer, int kv, int heads) {
    return ((block * kKvNumGlobalLayers + size_t(layer)) * 2 + size_t(kv)) * global_plane_bytes_int8(heads);
}
NVB_KV_HD constexpr size_t global_record_off_int8(size_t block, int layer, int kv, int tok, int head, int heads) {
    return global_plane_off_int8(block, layer, kv, heads) + size_t(kKvGlobalRecordBytes) * (size_t(tok) * heads + size_t(head));
}
NVB_KV_HD constexpr size_t ring_plane_off_int8(size_t slot, int layer, int kv, int heads) {
    return ((slot * kKvNumLocalLayers + size_t(layer)) * 2 + size_t(kv)) * local_plane_bytes_int8(heads);
}
// Row offset inside any planar [N, H] plane (data); scale offset uses N.
NVB_KV_HD constexpr size_t plane_row_index(int row, int head, int heads) { return size_t(row) * heads + size_t(head); }
NVB_KV_HD constexpr size_t tail_plane_off_int8(int layer, int kv, int n, int heads) {
    return (size_t(layer) * 2 + size_t(kv)) * kv_i8_plane_bytes(size_t(n), size_t(heads));
}
NVB_KV_HD constexpr int ring_row_of_pos(int pos) { return pos % kKvLocalRingStride; }

// Shape of the partial-block copy: cudaMemcpy2DAsync width/pitch/height. Copies the first n tokens
// of each of the 26 (layer, K/V) planes; never the first n/32 of the whole block.
struct KvPartialCopy { size_t width, pitch; int height; };
NVB_KV_HD constexpr KvPartialCopy global_partial_copy_int8(int n, int heads) {
    return {size_t(n) * kKvGlobalRecordBytes * heads, global_plane_bytes_int8(heads), kKvNumGlobalLayers * 2};
}

// ---- scalar helpers (shared by host oracle and device code) ------------------------------------
NVB_KV_HD inline uint32_t kv_f2u(float x) {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(x);
#else
    uint32_t u; std::memcpy(&u, &x, 4); return u;
#endif
}
NVB_KV_HD inline float kv_u2f(uint32_t u) {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(u);
#else
    float x; std::memcpy(&x, &u, 4); return x;
#endif
}
NVB_KV_HD inline float kv_max(float a, float b) { return a > b ? a : b; }
NVB_KV_HD inline float kv_min(float a, float b) { return a < b ? a : b; }
NVB_KV_HD inline float kv_abs(float a) { return a < 0.0f ? -a : a; }
NVB_KV_HD inline int kv_rint(float x) {
#if defined(__CUDA_ARCH__)
    return __float2int_rn(x);
#else
    return int(__builtin_lrintf(x));
#endif
}
NVB_KV_HD inline float kv_div(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fdiv_rn(a, b);
#else
    return a / b;
#endif
}
NVB_KV_HD inline float kv_half_rn(float x) { return __half2float(__float2half_rn(x)); }
NVB_KV_HD inline bool kv_finite(float x) { return (kv_f2u(x) & 0x7f800000u) != 0x7f800000u; }
NVB_KV_HD inline int kv_clamp_i(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

// Round a positive float up to 5 significant bits so products with small integers stay exact.
NVB_KV_HD inline float kv_up5(float m) {
    return kv_u2f((kv_f2u(kv_max(m, 1e-30f)) + 0x0007ffffu) & 0xfff80000u);
}
inline constexpr float kKvInv127 = 1.0f / 127.0f;
inline constexpr float kKvVFloor = 6.103515625e-05f;  // 2^-14
inline constexpr float kKvDMin = 5.9604644775390625e-08f;  // 2^-24

// INT8 row: scale = up5(max(amax/127, V ? 2^-14 : 0)); code = clamp(RNE(x * 1/scale), -127, 127).
NVB_KV_HD inline float kv_i8_scale(float amax, bool is_v) {
    return kv_up5(kv_max(amax * kKvInv127, is_v ? kKvVFloor : 0.0f));
}
// Q row: scale = max(amax/127, 1e-30) (not rounded), same code rule.
NVB_KV_HD inline float kv_q_scale(float amax) { return kv_max(amax * kKvInv127, 1e-30f); }
NVB_KV_HD inline int kv_i8_code(float x, float inv_scale) { return kv_clamp_i(kv_rint(x * inv_scale), -127, 127); }

// INT4 group parameters: d (half) and o (half): x ~= d * (a + o), a in [0,15].
NVB_KV_HD inline void kv_g4_group_params(float lo, float hi, float* d_out, float* o_out) {
    float span = hi - lo;
    if (!(span > 0.0f)) span = kv_abs(hi);
    float d = kv_half_rn(kv_max(kv_div(span, 15.0f), kKvDMin));
    float o = kv_half_rn(kv_div(lo, d));
    if (!kv_finite(d) || !kv_finite(o)) {  // near-constant large group: constant-range fallback
        d = kv_half_rn(kv_max(kv_div(kv_max(kv_abs(lo), kv_abs(hi)), 15.0f), kKvDMin));
        o = kv_half_rn(kv_div(lo, d));
    }
    d = kv_min(d, 65504.0f);
    o = kv_min(kv_max(o, -65504.0f), 65504.0f);
    *d_out = d;
    *o_out = o;
}
NVB_KV_HD inline int kv_g4_code(float x, float d, float o) { return kv_clamp_i(kv_rint(kv_div(x, d) - o), 0, 15); }
// Magnitude bound of a group after dequantization (feeds the row scale).
NVB_KV_HD inline float kv_g4_big(float d, float o) { return kv_max(kv_abs(o * d), kv_abs((o + 15.0f) * d)); }
NVB_KV_HD inline uint32_t kv_g4_word(float d, float o, float row_scale, int group) {
    const float z = kv_div(256.0f, row_scale);
    const int m = kv_rint(d * z);
    const int c = kv_rint(o * d * z) + 128;
    const uint32_t sb = (kv_f2u(row_scale) >> 19 >> (3 * group)) & 7u;
    return (uint32_t(m) & 8191u) | (sb << 13) | (uint32_t(c) << 16);
}
NVB_KV_HD inline float kv_g4_row_scale(const uint32_t w[4]) {
    const uint32_t s = ((w[0] >> 13) & 7u) | (((w[1] >> 13) & 7u) << 3) | (((w[2] >> 13) & 7u) << 6) | (((w[3] >> 13) & 7u) << 9);
    return kv_u2f(s << 19);
}
NVB_KV_HD inline int kv_g4_widen_one(uint32_t word, int a) {
    const int m = int(word & 0x1fffu);
    const int c = int32_t(word) >> 16;
    return (m * a + c) >> 8;
}

// Encode one 128-value K or V row (float, already normalized/rotated) as an 80 B global record.
inline void kv_g4_encode(const float* x, bool is_v, uint8_t* rec) {
    float d[kKvGroups], o[kKvGroups], big = 0.0f;
    int a[kKvHeadDim];
    for (int g = 0; g < kKvGroups; ++g) {
        float lo = x[32 * g], hi = x[32 * g];
        for (int j = 1; j < kKvGroup; ++j) { lo = kv_min(lo, x[32 * g + j]); hi = kv_max(hi, x[32 * g + j]); }
        kv_g4_group_params(lo, hi, &d[g], &o[g]);
        for (int j = 0; j < kKvGroup; ++j) a[32 * g + j] = kv_g4_code(x[32 * g + j], d[g], o[g]);
        big = kv_max(big, kv_g4_big(d[g], o[g]));
    }
    const float S = kv_up5(kv_max(big * kKvInv127, is_v ? kKvVFloor : 0.0f));
    for (int g = 0; g < kKvGroups; ++g) {
        for (int j = 0; j < 16; ++j) rec[16 * g + j] = uint8_t(a[32 * g + j] | (a[32 * g + j + 16] << 4));
        const uint32_t w = kv_g4_word(d[g], o[g], S, g);
        for (int b = 0; b < 4; ++b) rec[kKvGlobalCodeBytes + 4 * g + b] = uint8_t(w >> (8 * b));
    }
}
inline uint32_t kv_g4_load_word(const uint8_t* rec, int g) {
    const uint8_t* p = rec + kKvGlobalCodeBytes + 4 * g;
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
// Widen a record to INT8 codes and the row scale (scalar oracle of the device widening).
inline float kv_g4_widen(const uint8_t* rec, int8_t* q) {
    uint32_t w[4];
    for (int g = 0; g < 4; ++g) w[g] = kv_g4_load_word(rec, g);
    for (int e = 0; e < kKvHeadDim; ++e) {
        const int g = e >> 5, j = e & 15, hi = (e >> 4) & 1;
        const int byte = rec[16 * g + j];
        q[e] = int8_t(kv_g4_widen_one(w[g], hi ? (byte >> 4) : (byte & 15)));
    }
    return kv_g4_row_scale(w);
}
// Encode a 128-value row as INT8 codes + float scale (window K/V rows).
inline float kv_i8_encode(const float* x, bool is_v, int8_t* q) {
    float amax = 0.0f;
    for (int e = 0; e < kKvHeadDim; ++e) amax = kv_max(amax, kv_abs(x[e]));
    const float s = kv_i8_scale(amax, is_v), inv = 1.0f / s;
    for (int e = 0; e < kKvHeadDim; ++e) q[e] = int8_t(kv_i8_code(x[e], inv));
    return s;
}
inline float kv_q_encode(const float* x, int8_t* q) {
    float amax = 0.0f;
    for (int e = 0; e < kKvHeadDim; ++e) amax = kv_max(amax, kv_abs(x[e]));
    const float s = kv_q_scale(amax), inv = 1.0f / s;
    for (int e = 0; e < kKvHeadDim; ++e) q[e] = int8_t(kv_i8_code(x[e], inv));
    return s;
}

// ---- host emulation of the ring tail gather/scatter (same index math as the device kernel) ------
// ring: one slot's base is ring + local_slot_bytes_int8(heads)*slot. stage: [39, 2, n, H] planar with
// n = min(len, 2048) chronological rows [len-n, len).
inline void copy_local_tail_int8_host(uint8_t* ring, uint8_t* stage, int slot, int len, int heads, bool restore) {
    const int n = int(local_tail_rows_int8(len));
    for (int layer = 0; layer < kKvNumLocalLayers; ++layer)
        for (int kv = 0; kv < 2; ++kv) {
            uint8_t* rp = ring + size_t(slot) * local_slot_bytes_int8(heads) + ring_plane_off_int8(0, layer, kv, heads);
            uint8_t* sp = stage + tail_plane_off_int8(layer, kv, n, heads);
            for (int i = 0; i < n; ++i) {
                const int r = ring_row_of_pos(len - n + i);
                for (int h = 0; h < heads; ++h) {
                    const size_t ri = plane_row_index(r, h, heads), si = plane_row_index(i, h, heads);
                    uint8_t* rd = rp + kv_i8_data_off(ri);
                    uint8_t* rs = rp + kv_i8_scale_off(kKvLocalRingStride, heads, ri);
                    uint8_t* sd = sp + kv_i8_data_off(si);
                    uint8_t* ss = sp + kv_i8_scale_off(size_t(n), heads, si);
                    if (restore) { std::memcpy(rd, sd, kKvHeadDim); std::memcpy(rs, ss, 4); }
                    else { std::memcpy(sd, rd, kKvHeadDim); std::memcpy(ss, rs, 4); }
                }
            }
        }
}

}  // namespace nvb
