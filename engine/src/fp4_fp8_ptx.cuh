#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cstdint>

// Hardware E2M1 conversion (cvt.rn.f16x2.e2m1x2) and block-scaled FP4 MMA exist only on
// architecture-specific Blackwell targets (sm_120a / sm_120f). Other targets use software paths.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && \
    (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
#define NVB_HW_FP4 1
#else
#define NVB_HW_FP4 0
#endif

namespace nvb {

__device__ __forceinline__ uint8_t quantize_f32_to_fp8_e4m3(float x) {
    return __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}

// Software E2M1 nibble decode fallback for SM86/SM89 (used in 4-GPU heterogeneous mode).
__device__ __forceinline__ float e2m1_nibble_to_f32_sw(uint32_t code) {
    // 16-entry exact E2M1 table: 0, 0.5, 1, 1.5, 2, 3, 4, 6 and negatives
    static constexpr float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[code & 0xFu];
}

#if NVB_HW_FP4
__device__ __forceinline__ uint8_t f32x2_to_fp4x2(float lo, float hi) {
    uint16_t out;
    asm volatile(
        "{\n"
        "  .reg .b8 b;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b, %1, %2;\n"
        "  mov.b16 %0, {b, 0};\n"
        "}\n"
        : "=h"(out) : "f"(hi), "f"(lo));
    return static_cast<uint8_t>(out & 0xFFu);
}
#endif

// Decode 2 packed E2M1 FP4 nibbles (low nibble = elem 0, high nibble = elem 1) to half2.
__device__ __forceinline__ __half2 fp4x2_to_half2(uint8_t packed) {
#if NVB_HW_FP4
    uint32_t out;
    uint16_t in16 = static_cast<uint16_t>(packed);
    asm volatile(
        "{\n"
        "  .reg .b8 b;\n"
        "  mov.b16 {b, _}, %1;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b;\n"
        "}\n"
        : "=r"(out)
        : "h"(in16));
    return *reinterpret_cast<__half2*>(&out);
#else
    uint32_t p = packed;
    uint32_t raw = ((p & 0x08u) << 12) | ((p & 0x07u) << 9) |
                   ((p & 0x80u) << 24) | ((p & 0x70u) << 21);
    const uint32_t scale = 0x74007400u;
    return __hmul2(*reinterpret_cast<const __half2*>(&raw), *reinterpret_cast<const __half2*>(&scale));
#endif
}

// Decode 4 bytes (8 E2M1 FP4 values) packed in uint32_t into 4 x half2.
__device__ __forceinline__ void fp4x8_to_half2x4(uint32_t packed4,
                                                 __half2& h0, __half2& h1,
                                                 __half2& h2, __half2& h3) {
#if NVB_HW_FP4
    uint32_t r0, r1, r2, r3;
    asm volatile(
        "{\n"
        "  .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(packed4));
    h0 = *reinterpret_cast<__half2*>(&r0);
    h1 = *reinterpret_cast<__half2*>(&r1);
    h2 = *reinterpret_cast<__half2*>(&r2);
    h3 = *reinterpret_cast<__half2*>(&r3);
#else
    h0 = fp4x2_to_half2(static_cast<uint8_t>(packed4 & 0xFFu));
    h1 = fp4x2_to_half2(static_cast<uint8_t>((packed4 >> 8) & 0xFFu));
    h2 = fp4x2_to_half2(static_cast<uint8_t>((packed4 >> 16) & 0xFFu));
    h3 = fp4x2_to_half2(static_cast<uint8_t>((packed4 >> 24) & 0xFFu));
#endif
}

// Decode single FP8 E4M3FN byte to float32.
__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t s) {
    __nv_fp8_e4m3 v;
    v.__x = s;
    return static_cast<float>(v);
}

// Decode 2 FP8 E4M3FN bytes packed in uint16_t into half2.
__device__ __forceinline__ __half2 fp8x2_e4m3_to_half2(uint16_t packed2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t out;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(packed2));
    return *reinterpret_cast<__half2*>(&out);
#else
    uint32_t p = packed2;
    uint32_t raw = ((p & 0x0080u) << 8) | ((p & 0x007fu) << 7) |
                   ((p & 0x8000u) << 16) | ((p & 0x7f00u) << 15);
    const uint32_t scale = 0x5c005c00u;
    __half2 result = __hmul2(*reinterpret_cast<const __half2*>(&raw), *reinterpret_cast<const __half2*>(&scale));
    // E4M3FN reserves both 0x7f and 0xff for NaNs.
    uint32_t bits = *reinterpret_cast<uint32_t*>(&result);
    if ((p & 0x7fu) == 0x7fu) bits = (bits & 0xffff0000u) | 0x7fffu;
    if ((p & 0x7f00u) == 0x7f00u) bits = (bits & 0x0000ffffu) | 0x7fff0000u;
    return *reinterpret_cast<__half2*>(&bits);
#endif
}

// Decode 4 FP8 E4M3FN bytes packed in uint32_t into 2 x half2.
__device__ __forceinline__ void fp8x4_e4m3_to_half2x2(uint32_t packed4, __half2& h0, __half2& h1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t r0, r1;
    asm volatile(
        "{\n"
        "  .reg .b16 w0, w1;\n"
        "  mov.b32 {w0, w1}, %2;\n"
        "  cvt.rn.f16x2.e4m3x2 %0, w0;\n"
        "  cvt.rn.f16x2.e4m3x2 %1, w1;\n"
        "}\n"
        : "=r"(r0), "=r"(r1)
        : "r"(packed4));
    h0 = *reinterpret_cast<__half2*>(&r0);
    h1 = *reinterpret_cast<__half2*>(&r1);
#else
    h0 = fp8x2_e4m3_to_half2(static_cast<uint16_t>(packed4 & 0xFFFFu));
    h1 = fp8x2_e4m3_to_half2(static_cast<uint16_t>(packed4 >> 16));
#endif
}

__device__ __forceinline__ uint32_t half2_to_bf16x2_u32(__half2 h) {
    float2 f = __half22float2(h);
    __nv_bfloat162 b = __float22bfloat162_rn(f);
    return *reinterpret_cast<uint32_t*>(&b);
}

__device__ __forceinline__ float4 fp8x4_e4m3_to_float4(uint32_t packed4) {
    __half2 h0, h1;
    fp8x4_e4m3_to_half2x2(packed4, h0, h1);
    float2 a = __half22float2(h0), b = __half22float2(h1);
    return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ uint4 fp8x8_e4m3_to_f16x8(uint2 packed8) {
    __half2 h0, h1, h2, h3;
    fp8x4_e4m3_to_half2x2(packed8.x, h0, h1);
    fp8x4_e4m3_to_half2x2(packed8.y, h2, h3);
    return make_uint4(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1),
                      *reinterpret_cast<uint32_t*>(&h2), *reinterpret_cast<uint32_t*>(&h3));
}

__device__ __forceinline__ uint4 bf16x8_to_f16x8(uint4 x) {
    uint32_t in[4] = {x.x, x.y, x.z, x.w};
    uint32_t out[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float a = __bfloat162float(__ushort_as_bfloat16(in[i] & 0xffff));
        float b = __bfloat162float(__ushort_as_bfloat16(in[i] >> 16));
        __half2 h = __floats2half2_rn(fminf(fmaxf(a, -65504.0f), 65504.0f),
                                       fminf(fmaxf(b, -65504.0f), 65504.0f));
        out[i] = *reinterpret_cast<uint32_t*>(&h);
    }
    return make_uint4(out[0], out[1], out[2], out[3]);
}

__device__ __forceinline__ uint32_t pack_probs_f16(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ void mma_bf16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, float c0, float c1, float c2, float c3) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ void mma_f16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, float c0, float c1, float c2, float c3) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ void mma_s8_m16n8k32(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}

// Decode UE8M0 exponent byte (MXFP8 scale) to float32.
__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    uint32_t bits = (e == 0) ? 0x00400000u : (static_cast<uint32_t>(e) << 23);
    return __uint_as_float(bits);
}

#if NVB_HW_FP4
__device__ __forceinline__ void mma_nvfp4_m16n8k64(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3,
    uint32_t sfa, uint32_t sfb,
    uint16_t bidA = 0, uint16_t tidA = 0,
    uint16_t bidB = 0, uint16_t tidB = 0) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13}, "
        "%14, {%15, %16}, "
        "%17, {%18, %19};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3),
          "r"(sfa), "h"(bidA), "h"(tidA),
          "r"(sfb), "h"(bidB), "h"(tidB));
}

__device__ __forceinline__ void mma_mxfp8_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3,
    uint32_t sfa, uint32_t sfb,
    uint16_t bidA = 0, uint16_t tidA = 0,
    uint16_t bidB = 0, uint16_t tidB = 0) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13}, "
        "%14, {%15, %16}, "
        "%17, {%18, %19};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3),
          "r"(sfa), "h"(bidA), "h"(tidA),
          "r"(sfb), "h"(bidB), "h"(tidB));
}
#endif

} // namespace nvb
