#include "kernels_int4.cuh"
#include "dflash2.hpp"
#include "drafter_basis.h"

#include <stdexcept>
#include <chrono>
#include <climits>
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <tuple>
#include "safetensors.hpp"
#include "kernels_nvfp4.cuh"
#include "comm.cuh"
#include "sampling_math.hpp"
#include "fp4_fp8_ptx.cuh"
#include "target_kv_layout.hpp"
#include <cuda_fp16.h>
#include <math_constants.h>

namespace nvb {
namespace {
int required_int(const JsonValue& obj, const char* key) {
    if (!obj.contains(key) || !obj.at(key).is_number())
        throw std::runtime_error(std::string("DFlash2Config: missing numeric ") + key);
    return static_cast<int>(obj.at(key).as_int());
}
float required_float(const JsonValue& obj, const char* key) {
    if (!obj.contains(key) || !obj.at(key).is_number())
        throw std::runtime_error(std::string("DFlash2Config: missing numeric ") + key);
    return static_cast<float>(obj.at(key).as_double());
}
}

DFlash2Config DFlash2Config::load(const std::string& draft_dir) {
    const JsonValue root = parse_json(detail::read_text_file(draft_dir + "/config.json"));
    const JsonValue& dc = root.at("dflash_config");
    DFlash2Config c;
    c.hidden_size = required_int(root, "hidden_size");
    c.intermediate_size = required_int(root, "intermediate_size");
    c.num_hidden_layers = required_int(root, "num_hidden_layers");
    c.num_attention_heads = required_int(root, "num_attention_heads");
    c.num_key_value_heads = required_int(root, "num_key_value_heads");
    c.head_dim = required_int(root, "head_dim");
    c.vocab_size = required_int(root, "vocab_size");
    c.sliding_window = required_int(root, "sliding_window");
    c.rms_norm_eps = required_float(root, "rms_norm_eps");
    c.rope_theta = required_float(root.at("rope_parameters"), "rope_theta");
    c.block_size = required_int(dc, "block_size");
    c.mask_token_id = required_int(dc, "mask_token_id");
    for (const auto& x : dc.at("target_layer_ids").as_array())
        c.target_layer_ids.push_back(static_cast<int>(x.as_int()));
    c.conv_kernel_size = required_int(dc, "conv_kernel_size");
    c.conv_group_size = required_int(dc, "conv_group_size");
    c.selector_rank = required_int(dc, "selector_rank");
    c.selector_top_k = required_int(dc, "selector_top_k");
    if (c.hidden_size != 6656 || c.intermediate_size != 19968 || c.num_hidden_layers != 5 ||
        c.num_attention_heads != 32 || c.num_key_value_heads != 8 || c.head_dim != 128 ||
        c.vocab_size != 202048 || c.sliding_window != 2048 || c.block_size != 16 ||
        c.mask_token_id != 201818 || c.target_layer_ids != std::vector<int>{1,13,25,37,49} ||
        c.conv_kernel_size != 2 || c.conv_group_size != 16 || c.selector_rank != 256 ||
        c.selector_top_k != 16 || c.rms_norm_eps != 1e-5f || c.rope_theta != 500000.0f)
        throw std::runtime_error("DFlash2Config: unsupported draft model configuration");
    return c;
}

namespace {
constexpr int H = 6656, WINDOW = 2048, RING = 2080, GROUPS = 416, DELTA = 1664;
constexpr int kDfTileBK = 32;
constexpr float kDfScaleLog2e = 0.08838834764831845f * 1.4426950408889634f;
constexpr float kDfLog2RopeTheta = 18.931568569324174f;

__device__ __forceinline__ float df_warp_sum(float v) {
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
    return v;
}

// Block-wide max of non-negative finite values, merged into *out with one atomicMax per block.
// Non-negative IEEE floats order like their bit patterns, so the max runs on uint32 bits.
// Every thread of the block must call this (it contains __syncthreads()); blockDim.x % 32 == 0.
__device__ __forceinline__ void df_block_amax(float v, uint32_t* out) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    __shared__ float partial[32];
    if ((threadIdx.x & 31) == 0) partial[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < int(blockDim.x >> 5); ++i) v = fmaxf(v, partial[i]);
        if (v > 0.0f) atomicMax(out, __float_as_uint(v));
    }
}

__device__ __forceinline__ float df_abs_finite(float x) {
    const float a = fabsf(x);
    return isfinite(a) ? a : 0.0f;
}

__device__ __forceinline__ uint4 df_bf16_to_half8(uint4 src) {
    const bf16* in = reinterpret_cast<const bf16*>(&src);
    uint4 dst;
    __half* out = reinterpret_cast<__half*>(&dst);
    #pragma unroll
    for (int j = 0; j < 8; ++j) out[j] = __float2half_rn(__bfloat162float(in[j]));
    return dst;
}

__global__ void add_norm_kernel(const bf16* x, bf16* residual, const bf16* gain, bf16* out,
                                int width, float eps) {
    const size_t off = size_t(blockIdx.x) * width;
    const int vectors = width / 8;
    float sum = 0.0f;
    for (int v = threadIdx.x; v < vectors; v += blockDim.x) {
        uint4 xv = reinterpret_cast<const uint4*>(x + off)[v];
        uint4 rv = reinterpret_cast<const uint4*>(residual + off)[v];
        const bf16* xs = reinterpret_cast<const bf16*>(&xv);
        const bf16* rs = reinterpret_cast<const bf16*>(&rv);
        bf16* rd = reinterpret_cast<bf16*>(&rv);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            bf16 value = __float2bfloat16_rn(__bfloat162float(xs[j]) + __bfloat162float(rs[j]));
            rd[j] = value;
            const float f = __bfloat162float(value);
            sum += f * f;
        }
        reinterpret_cast<uint4*>(residual + off)[v] = rv;
    }
    __shared__ float tmp[256];
    tmp[threadIdx.x] = sum;
    __syncthreads();
    for (int n = 128; n; n >>= 1) {
        if (threadIdx.x < n) tmp[threadIdx.x] += tmp[threadIdx.x + n];
        __syncthreads();
    }
    const float inv = rsqrtf(tmp[0] / width + eps);
    for (int v = threadIdx.x; v < vectors; v += blockDim.x) {
        uint4 rv = reinterpret_cast<const uint4*>(residual + off)[v];
        const uint4 gv = reinterpret_cast<const uint4*>(gain)[v];
        const bf16* rs = reinterpret_cast<const bf16*>(&rv);
        const bf16* gs = reinterpret_cast<const bf16*>(&gv);
        bf16* rd = reinterpret_cast<bf16*>(&rv);
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            rd[j] = __float2bfloat16_rn(__bfloat162float(rs[j]) * inv * __bfloat162float(gs[j]));
        reinterpret_cast<uint4*>(out + off)[v] = rv;
    }
}

__global__ void draft_swiglu_kernel(const bf16* x, bf16* y, int rows, int width,
                                    uint32_t* amax_out = nullptr) {
    float amax = 0.0f;
    if (width % 8 == 0) {
        const int vectors = width / 8;
        const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i < size_t(rows) * vectors) {
            const int row = int(i / vectors);
            const int v = int(i % vectors);
            uint4 gate_v = reinterpret_cast<const uint4*>(x + size_t(row) * 2 * width)[v];
            const uint4 up_v = reinterpret_cast<const uint4*>(x + size_t(row) * 2 * width + width)[v];
            const bf16* gates = reinterpret_cast<const bf16*>(&gate_v);
            const bf16* ups = reinterpret_cast<const bf16*>(&up_v);
            bf16* out = reinterpret_cast<bf16*>(&gate_v);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float gate = __bfloat162float(gates[j]);
                const float activation = __bfloat162float(__float2bfloat16_rn(gate / (1.0f + expf(-gate))));
                out[j] = __float2bfloat16_rn(activation * __bfloat162float(ups[j]));
                amax = fmaxf(amax, df_abs_finite(__bfloat162float(out[j])));
            }
            reinterpret_cast<uint4*>(y + size_t(row) * width)[v] = gate_v;
        }
    } else {
        const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i < size_t(rows) * width) {
            const size_t row = i / width, col = i % width;
            const float gate = __bfloat162float(x[row * 2 * width + col]);
            const float activation = __bfloat162float(__float2bfloat16_rn(gate / (1.0f + expf(-gate))));
            y[i] = __float2bfloat16_rn(activation * __bfloat162float(x[row * 2 * width + width + col]));
            amax = df_abs_finite(__bfloat162float(y[i]));
        }
    }
    if (amax_out) df_block_amax(amax, amax_out);
}

__global__ void conv_kernel(const bf16* x, bf16* y, const bf16* base, const bf16* delta,
                            int side, int rows, int block_n, uint32_t* amax_out = nullptr) {
    constexpr int vectors = H / 8;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    float amax = 0.0f;
    if (i < size_t(rows) * vectors) {
        const int row = int(i / vectors), v = int(i % vectors), c = v * 8, g = c / 16;
        const bool has_prev = (row % block_n) != 0;
        uint4 xv = reinterpret_cast<const uint4*>(x + size_t(row) * H)[v];
        uint4 prev;
        if (has_prev) prev = reinterpret_cast<const uint4*>(x + size_t(row - 1) * H)[v];
        uint4 av = reinterpret_cast<const uint4*>(base + (side * 2) * H)[v];
        uint4 bv;
        if (has_prev) bv = reinterpret_cast<const uint4*>(base + (side * 2 + 1) * H)[v];
        const bf16* xs = reinterpret_cast<const bf16*>(&xv);
        const bf16* ps = reinterpret_cast<const bf16*>(&prev);
        const bf16* as = reinterpret_cast<const bf16*>(&av);
        const bf16* bs = reinterpret_cast<const bf16*>(&bv);
        const float da = __bfloat162float(delta[size_t(row) * DELTA + side * 2 * GROUPS + g]);
        float db = 0.0f;
        if (has_prev)
            db = __bfloat162float(delta[size_t(row) * DELTA + side * 2 * GROUPS + GROUPS + g]);
        bf16* out = reinterpret_cast<bf16*>(&xv);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float a = __bfloat162float(as[j]) + da;
            float value = a * __bfloat162float(xs[j]);
            if (has_prev) value += (__bfloat162float(bs[j]) + db) * __bfloat162float(ps[j]);
            out[j] = __float2bfloat16_rn(value);
            amax = fmaxf(amax, df_abs_finite(__bfloat162float(out[j])));
        }
        reinterpret_cast<uint4*>(y + size_t(row) * H)[v] = xv;
    }
    if (amax_out) df_block_amax(amax, amax_out);
}

__device__ __forceinline__ void df_norm_rope4(const bf16* src, const bf16* gain, int lane,
                                               float position, float (&x)[4]) {
    const uint2 src_v = *reinterpret_cast<const uint2*>(src + lane * 4);
    const uint2 gain_v = *reinterpret_cast<const uint2*>(gain + lane * 4);
    const bf16* src4 = reinterpret_cast<const bf16*>(&src_v);
    const bf16* gain4 = reinterpret_cast<const bf16*>(&gain_v);
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        x[j] = __bfloat162float(src4[j]);
        sum += x[j] * x[j];
    }
    const float inv = rsqrtf(df_warp_sum(sum) * (1.0f / 128.0f) + 1e-5f);
    const int partner_lane = lane ^ 16;
    const float sign = lane < 16 ? -1.0f : 1.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        x[j] = x[j] * inv * __bfloat162float(gain4[j]);
        const float other = __shfl_sync(0xffffffffu, x[j], partner_lane);
        const int d_mod = (lane & 15) * 4 + j;
        const float inv_freq = exp2f(-2.0f * d_mod / 128.0f * kDfLog2RopeTheta);
        float sn, cs;
        __sincosf(position * inv_freq, &sn, &cs);
        x[j] = x[j] * cs + sign * other * sn;
    }
}

__global__ void head_rope_kernel(const bf16* src, bf16* dst, const bf16* gain, int stride,
                                 int offset, int heads, int rows, const DFlash2DraftRequest* req,
                                 int start, int ingest, const int32_t* positions = nullptr) {
    const int row = blockIdx.x / heads, head = blockIdx.x % heads, lane = threadIdx.x;
    if (row >= rows) return;
    const int p = positions ? positions[row] : (ingest ? start + row : req[row / 16].start_pos + row % 16);
    float x[4];
    df_norm_rope4(src + size_t(row) * stride + offset + head * 128, gain, lane, float(p), x);
    uint2 packed;
    bf16* out = reinterpret_cast<bf16*>(&packed);
    #pragma unroll
    for (int j = 0; j < 4; ++j) out[j] = __float2bfloat16_rn(x[j]);
    *reinterpret_cast<uint2*>(dst + (size_t(row) * heads + head) * 128 + lane * 4) = packed;
}

__global__ void dflash2_qkv_prep_kernel(const bf16* qkv, __half* q, __half* bk, __half* bv,
                                        const bf16* qn, const bf16* kn,
                                        const DFlash2DraftRequest* req, int qh, int kh, int block_n) {
    const int row = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    const int qd = qh * 128, kd = kh * 128;
    const bf16* src_row = qkv + size_t(row) * (qd + 2 * kd);
    if (h < qh + kh) {
        const bool is_q = h < qh;
        const int head = is_q ? h : h - qh;
        const bf16* src = src_row + (is_q ? head * 128 : qd + head * 128);
        float x[4];
        const float position = float(req[row / block_n].start_pos + row % block_n);
        df_norm_rope4(src, is_q ? qn : kn, lane, position, x);
        uint2 packed;
        __half* out = reinterpret_cast<__half*>(&packed);
        #pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = __float2half_rn(x[j]);
        __half* dst = is_q ? q + (size_t(row) * qh + head) * 128
                           : bk + (size_t(row) * kh + head) * 128;
        *reinterpret_cast<uint2*>(dst + lane * 4) = packed;
    } else {
        const int head = h - qh - kh;
        const uint2 src = *reinterpret_cast<const uint2*>(src_row + qd + kd + head * 128 + lane * 4);
        const bf16* in = reinterpret_cast<const bf16*>(&src);
        uint2 packed;
        __half* out = reinterpret_cast<__half*>(&packed);
        #pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = __float2half_rn(__bfloat162float(in[j]));
        *reinterpret_cast<uint2*>(bv + (size_t(row) * kh + head) * 128 + lane * 4) = packed;
    }
}

__global__ void store_context_kernel(const bf16* k, const bf16* kv, __half* ring, int slot,
                                     int layer, int start, int rows, int kd) {
    const int vectors = kd / 8;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(rows) * vectors) return;
    const int row = int(i / vectors), v = int(i % vectors), d = v * 8;
    const int pos = (start + row) % RING;
    const size_t base = ((size_t(slot) * 5 + layer) * 2) * RING * kd + size_t(pos) * kd + d;
    const uint4 kv4 = reinterpret_cast<const uint4*>(k + size_t(row) * kd)[v];
    const uint4 vv4 = reinterpret_cast<const uint4*>(kv + size_t(row) * 2 * kd + kd)[v];
    *reinterpret_cast<uint4*>(ring + base) = df_bf16_to_half8(kv4);
    *reinterpret_cast<uint4*>(ring + base + size_t(RING) * kd) = df_bf16_to_half8(vv4);
}

__global__ void gather_capture_feats_kernel(const bf16* src, bf16* dst, const int32_t* rows) {
    auto* d = reinterpret_cast<uint4*>(dst) + size_t(blockIdx.x) * (5 * H / 8);
    auto* s = reinterpret_cast<const uint4*>(src) + size_t(rows[blockIdx.x]) * (5 * H / 8);
    for (int i = threadIdx.x; i < 5 * H / 8; i += blockDim.x) d[i] = s[i];
}

__global__ void store_context_batch_kernel(const bf16* k, const bf16* kv, __half* ring,
                                           const int32_t* slots, const int32_t* positions,
                                           int layer, int rows, int kd) {
    const int vectors = kd / 8;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(rows) * vectors) return;
    const int row = int(i / vectors), v = int(i % vectors), d = v * 8;
    const int pos = positions[row] % RING;
    const size_t base = ((size_t(slots[row]) * 5 + layer) * 2) * RING * kd + size_t(pos) * kd + d;
    const uint4 kv4 = reinterpret_cast<const uint4*>(k + size_t(row) * kd)[v];
    const uint4 vv4 = reinterpret_cast<const uint4*>(kv + size_t(row) * 2 * kd + kd)[v];
    *reinterpret_cast<uint4*>(ring + base) = df_bf16_to_half8(kv4);
    *reinterpret_cast<uint4*>(ring + base + size_t(RING) * kd) = df_bf16_to_half8(vv4);
}

__device__ __forceinline__ void df_attn_ld4(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d,
                                             const void* p) {
    const unsigned x = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(x));
}

__device__ __forceinline__ void df_attn_ld4t(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d,
                                              const void* p) {
    const unsigned x = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(x));
}

__device__ __forceinline__ int df_swiz_col(int row, int c) {
    return ((c >> 3) ^ (row & 7)) << 3;
}

__device__ __forceinline__ void df_cp_async_cg_16(void* smem_dst, const void* gmem_src,
                                                   int src_bytes) {
    if (src_bytes == 0) {
        *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0, 0, 0, 0);
        return;
    }
    const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(dst), "l"(gmem_src), "r"(src_bytes));
}

__device__ __forceinline__ void df_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template<int N>
__device__ __forceinline__ void df_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void load_df_kv_tile(__half dst[kDfTileBK][128], int base, int hi,
                                                 int nctx, int start, int kd,
                                                 const __half* ring_src, const __half* block_src) {
    #pragma unroll 1
    for (int i = threadIdx.x; i < kDfTileBK * 16; i += 128) {
        const int row = i / 16, c = (i % 16) * 8;
        const int j = base + row;
        const __half* src = ring_src;
        if (j < hi) {
            src = j < nctx ? ring_src + size_t((start + j) % RING) * kd + c
                           : block_src + size_t(j - nctx) * kd + c;
        }
        df_cp_async_cg_16(&dst[row][df_swiz_col(row, c)], src, j < hi ? 16 : 0);
    }
}

__global__ void __maxnreg__(128) dflash2_attn_tc_kernel(
    const __half* q, const __half* bk, const __half* bv, const __half* ring,
    bf16* out, const DFlash2DraftRequest* req, int layer, int qh, int kh,
    int splits, float* scratch, int block_n) {
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int gid = lane / 4, tg = lane % 4;
    const int b = blockIdx.x, kvh = blockIdx.y, sp = blockIdx.z;
    const int kd = kh * 128, qd = qh * 128;
    const int ctx_len = req[b].ctx_len;
    const int slot = req[b].slot;
    const int nctx = min(ctx_len, WINDOW);
    const int start = ctx_len - nctx;
    const int count = nctx + block_n;
    const int lo = count * sp / splits;
    const int hi = count * (sp + 1) / splits;
    const size_t ring_base = ((size_t(slot) * 5 + layer) * 2) * RING * kd + kvh * 128;
    const __half* ring_k = ring + ring_base;
    const __half* ring_v = ring_k + size_t(RING) * kd;
    const __half* block_k = bk + (size_t(b) * block_n) * kd + kvh * 128;
    const __half* block_v = bv + (size_t(b) * block_n) * kd + kvh * 128;

    __shared__ __half sq[4][16][128];
    __shared__ __half sk[kDfTileBK][128];
    __shared__ __half sv[kDfTileBK][128];
    for (int i = tid; i < 4 * 16 * 16; i += 128) {
        const int w = i / 256, row = (i / 16) % 16, c = (i % 16) * 8;
        const uint4 x = row < block_n
            ? *reinterpret_cast<const uint4*>(
                  q + ((size_t(b) * block_n + row) * qh + kvh * 4 + w) * 128 + c)
            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sq[w][row][df_swiz_col(row, c)]) = x;
    }

    float o[16][4] = {};
    float m[2] = {-CUDART_INF_F, -CUDART_INF_F};
    float l[2] = {0.0f, 0.0f};
    if (lo < hi) {
        load_df_kv_tile(sk, lo, hi, nctx, start, kd, ring_k, block_k);
        df_cp_async_commit();
    }
    for (int base = lo; base < hi; base += kDfTileBK) {
        load_df_kv_tile(sv, base, hi, nctx, start, kd, ring_v, block_v);
        df_cp_async_commit();
        df_cp_async_wait<1>();
        __syncthreads();

        float s[4][4] = {};
        #pragma unroll 1
        for (int d = 0; d < 128; d += 16) {
            uint32_t a0, a1, a2, a3;
            const int qrow = lane & 15;
            df_attn_ld4(a0, a1, a2, a3, &sq[warp][qrow][df_swiz_col(qrow, d + (lane >> 4) * 8)]);
            uint32_t b0, b1, b2, b3;
            const int krow0 = (lane >> 4) * 8 + (lane & 7);
            const int kc = d + ((lane >> 3) & 1) * 8;
            df_attn_ld4(b0, b1, b2, b3, &sk[krow0][df_swiz_col(krow0, kc)]);
            mma_f16_m16n8k16(s[0][0], s[0][1], s[0][2], s[0][3], a0, a1, a2, a3, b0, b1,
                             s[0][0], s[0][1], s[0][2], s[0][3]);
            mma_f16_m16n8k16(s[1][0], s[1][1], s[1][2], s[1][3], a0, a1, a2, a3, b2, b3,
                             s[1][0], s[1][1], s[1][2], s[1][3]);
            const int krow1 = 16 + krow0;
            df_attn_ld4(b0, b1, b2, b3, &sk[krow1][df_swiz_col(krow1, kc)]);
            mma_f16_m16n8k16(s[2][0], s[2][1], s[2][2], s[2][3], a0, a1, a2, a3, b0, b1,
                             s[2][0], s[2][1], s[2][2], s[2][3]);
            mma_f16_m16n8k16(s[3][0], s[3][1], s[3][2], s[3][3], a0, a1, a2, a3, b2, b3,
                             s[3][0], s[3][1], s[3][2], s[3][3]);
        }

        __syncthreads();
        if (base + kDfTileBK < hi) {
            load_df_kv_tile(sk, base + kDfTileBK, hi, nctx, start, kd, ring_k, block_k);
            df_cp_async_commit();
        }
        const bool full_valid = base + 31 < hi;
        if (__builtin_expect(full_valid, true)) {
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                #pragma unroll
                for (int ix = 0; ix < 4; ++ix) s[h][ix] *= kDfScaleLog2e;
            }
        } else {
            #pragma unroll
            for (int row = 0; row < 2; ++row) {
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int key = base + h * 8 + tg * 2 + j;
                        const int ix = row * 2 + j;
                        s[h][ix] = key < hi ? s[h][ix] * kDfScaleLog2e : -CUDART_INF_F;
                    }
                }
            }
        }

        uint32_t p_f16[2][4];
        #pragma unroll
        for (int row = 0; row < 2; ++row) {
            const int ix = row * 2;
            float rm = fmaxf(s[0][ix], s[0][ix + 1]);
            #pragma unroll
            for (int h = 1; h < 4; ++h) rm = fmaxf(rm, fmaxf(s[h][ix], s[h][ix + 1]));
            rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 1));
            rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 2));
            float ps = 0.0f;
            if (isfinite(rm)) {
                const float nm = fmaxf(m[row], rm);
                const float alpha = l[row] > 0.0f ? exp2f(m[row] - nm) : 0.0f;
                l[row] *= alpha;
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    o[dt][ix] *= alpha;
                    o[dt][ix + 1] *= alpha;
                }
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const float p0 = exp2f(s[h][ix] - nm);
                    const float p1 = exp2f(s[h][ix + 1] - nm);
                    p_f16[row][h] = pack_probs_f16(p0, p1);
                    ps += p0 + p1;
                }
                m[row] = nm;
            } else {
                #pragma unroll
                for (int h = 0; h < 4; ++h) p_f16[row][h] = 0;
            }
            ps += __shfl_xor_sync(0xffffffffu, ps, 1);
            ps += __shfl_xor_sync(0xffffffffu, ps, 2);
            l[row] += ps;
        }

        if (base + kDfTileBK < hi) df_cp_async_wait<1>();
        else df_cp_async_wait<0>();
        __syncthreads();

        #pragma unroll
        for (int tile = 0; tile < 2; ++tile) {
            const uint32_t a0 = p_f16[0][tile * 2];
            const uint32_t a1 = p_f16[1][tile * 2];
            const uint32_t a2 = p_f16[0][tile * 2 + 1];
            const uint32_t a3 = p_f16[1][tile * 2 + 1];
            #pragma unroll
            for (int d = 0; d < 16; d += 2) {
                uint32_t b0, b1, b2, b3;
                const int vrow = tile * 16 + (lane & 15);
                df_attn_ld4t(b0, b1, b2, b3, &sv[vrow][df_swiz_col(vrow, (d + (lane >> 4)) * 8)]);
                mma_f16_m16n8k16(o[d][0], o[d][1], o[d][2], o[d][3], a0, a1, a2, a3, b0, b1,
                                 o[d][0], o[d][1], o[d][2], o[d][3]);
                mma_f16_m16n8k16(o[d + 1][0], o[d + 1][1], o[d + 1][2], o[d + 1][3], a0, a1, a2, a3, b2, b3,
                                 o[d + 1][0], o[d + 1][1], o[d + 1][2], o[d + 1][3]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int row = 0; row < 2; ++row) {
        const int r = gid + row * 8;
        if (r >= block_n) continue;
        const int h = kvh * 4 + warp;
        const int ix = row * 2;
        if (splits == 1) {
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    out[(size_t(b) * block_n + r) * qd + h * 128 + d * 8 + tg * 2 + j] =
                        __float2bfloat16_rn(l[row] > 0.0f ? o[d][ix + j] / l[row] : 0.0f);
                }
            }
        } else {
            float* dst = scratch + (((size_t(b) * block_n + r) * qh + h) * splits + sp) * 130;
            if (tg == 0) {
                dst[0] = m[row] * 0.6931471805599453f;
                dst[1] = l[row];
            }
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) dst[2 + d * 8 + tg * 2 + j] = o[d][ix + j];
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// FP8 E4M3 KV path (SM89+). Ring layout per (slot, layer), per KV head planes of RING*128 bytes:
//   K plane  [RING][128]            row-major, token rp at rp*128
//   V plane  [RING/16][128][16]     16-token blocks pre-transposed; token r of a block sits at
//                                   byte df_v_perm(r) within each 16-byte (d) row
//   K plane index = ((slot*5 + layer)*2 + 0)*kh + kvh, V plane index = ((slot*5 + layer)*2 + 1)*kh + kvh
// RING is a multiple of 16, so a 16-token V block never wraps.
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ int df_v_perm(int k16) { return fp8_v_perm_slot(k16); }
__device__ __forceinline__ int df_swiz8(int row, int byte_col) { return byte_col ^ ((row & 7) << 4); }
__device__ __forceinline__ int df_swiz4(int row, int byte_col) { return byte_col ^ (((row >> 1) & 3) << 4); }

[[maybe_unused]] __device__ __forceinline__ void df_mma_e4m3_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#endif
}

__device__ __forceinline__ uint16_t df_f32x2_to_e4m3x2(float a, float b) {
    uint16_t out = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(b), "f"(a));
#endif
    return out;
}

__device__ __forceinline__ uint32_t df_pack_e4m3_4(float a, float b, float c, float d) {
    return uint32_t(df_f32x2_to_e4m3x2(a, b)) | (uint32_t(df_f32x2_to_e4m3x2(c, d)) << 16);
}

__device__ __forceinline__ uint32_t df_pack_bf16x4_e4m3(const bf16* p) {
    const uint2 raw = *reinterpret_cast<const uint2*>(p);
    const bf16* v = reinterpret_cast<const bf16*>(&raw);
    return df_pack_e4m3_4(__bfloat162float(v[0]), __bfloat162float(v[1]),
                          __bfloat162float(v[2]), __bfloat162float(v[3]));
}

// One warp stores one (row, kv head): lane handles dims lane*4..lane*4+3.
__device__ __forceinline__ void df_store_ring_row_fp8(uint8_t* ring, int slot, int layer, int kvh,
                                                      int kh, int rp, int lane,
                                                      const bf16* k_src, const bf16* v_src) {
    uint8_t* kp = ring + ((size_t(slot) * 5 + layer) * 2 * kh + kvh) * size_t(RING) * 128;
    uint8_t* vp = ring + (((size_t(slot) * 5 + layer) * 2 + 1) * kh + kvh) * size_t(RING) * 128;
    *reinterpret_cast<uint32_t*>(kp + size_t(rp) * 128 + lane * 4) = df_pack_bf16x4_e4m3(k_src);
    const uint32_t pv = df_pack_bf16x4_e4m3(v_src);
    const uint8_t* vb = reinterpret_cast<const uint8_t*>(&pv);
    uint8_t* vblk = vp + size_t(rp >> 4) * 2048;
    const int perm = df_v_perm(rp & 15);
    #pragma unroll
    for (int j = 0; j < 4; ++j) vblk[(lane * 4 + j) * 16 + perm] = vb[j];
}

__global__ void store_context_fp8_kernel(const bf16* k, const bf16* kv, uint8_t* ring, int slot,
                                         int layer, int start, int rows, int kh) {
    const int row = blockIdx.x / kh, kvh = blockIdx.x % kh, lane = threadIdx.x;
    if (row >= rows) return;
    const int kd = kh * 128;
    df_store_ring_row_fp8(ring, slot, layer, kvh, kh, (start + row) % RING, lane,
                          k + size_t(row) * kd + kvh * 128 + lane * 4,
                          kv + size_t(row) * 2 * kd + kd + kvh * 128 + lane * 4);
}

__global__ void store_context_batch_fp8_kernel(const bf16* k, const bf16* kv, uint8_t* ring,
                                               const int32_t* slots, const int32_t* positions,
                                               int layer, int rows, int kh) {
    const int row = blockIdx.x / kh, kvh = blockIdx.x % kh, lane = threadIdx.x;
    if (row >= rows) return;
    const int kd = kh * 128;
    df_store_ring_row_fp8(ring, slots[row], layer, kvh, kh, positions[row] % RING, lane,
                          k + size_t(row) * kd + kvh * 128 + lane * 4,
                          kv + size_t(row) * 2 * kd + kd + kvh * 128 + lane * 4);
}

// Q/K: norm + RoPE -> E4M3 [N, heads, 128]. V: E4M3, pre-transposed [B, kh, 128, 16] with the
// row's V-permuted slot (block_n <= 16; slots >= block_n are masked by the attention kernel).
__global__ void dflash2_qkv_prep_fp8_kernel(const bf16* qkv, uint8_t* q8, uint8_t* bk8, uint8_t* bv8,
                                            const bf16* qn, const bf16* kn,
                                            const DFlash2DraftRequest* req, int qh, int kh, int block_n) {
    const int row = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    const int qd = qh * 128, kd = kh * 128;
    const bf16* src_row = qkv + size_t(row) * (qd + 2 * kd);
    if (h < qh + kh) {
        const bool is_q = h < qh;
        const int head = is_q ? h : h - qh;
        const bf16* src = src_row + (is_q ? head * 128 : qd + head * 128);
        float x[4];
        const float position = float(req[row / block_n].start_pos + row % block_n);
        df_norm_rope4(src, is_q ? qn : kn, lane, position, x);
        uint8_t* dst = is_q ? q8 + (size_t(row) * qh + head) * 128
                            : bk8 + (size_t(row) * kh + head) * 128;
        *reinterpret_cast<uint32_t*>(dst + lane * 4) = df_pack_e4m3_4(x[0], x[1], x[2], x[3]);
    } else {
        const int head = h - qh - kh;
        const uint32_t pv = df_pack_bf16x4_e4m3(src_row + qd + kd + head * 128 + lane * 4);
        const uint8_t* vb = reinterpret_cast<const uint8_t*>(&pv);
        const int b = row / block_n, perm = df_v_perm(row % block_n);
        uint8_t* dst = bv8 + (size_t(b) * kh + head) * 2048;
        #pragma unroll
        for (int j = 0; j < 4; ++j) dst[(lane * 4 + j) * 16 + perm] = vb[j];
    }
}

// K tile: 64 rows x 128 B. Positions outside [start, hi) are zero-filled.
[[maybe_unused]] __device__ __forceinline__ void df_fp8_load_k(uint8_t sk[2][64][128], int st, int base, int start,
                                              int hi, const uint8_t* ring_k) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = threadIdx.x + j * 128;
        const int row = i >> 3, c = (i & 7) * 16, pos = base + row;
        const bool ok = pos >= start && pos < hi;
        df_cp_async_cg_16(&sk[st][row][df_swiz8(row, c)],
                          ok ? ring_k + size_t(pos % RING) * 128 + c : ring_k, ok ? 16 : 0);
    }
}

// V tile: 128 d-rows x 64 tokens (four 16-token blocks). A block that straddles [start, hi) is
// loaded synchronously with out-of-range tokens zeroed, so stale ring bytes (possibly NaN) never
// reach the PV MMA (0 * NaN = NaN).
[[maybe_unused]] __device__ __forceinline__ void df_fp8_load_v(uint8_t sv[2][128][64], int st, int base, int start,
                                              int hi, const uint8_t* ring_v) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = threadIdx.x + j * 128;
        const int d = i >> 2, h = i & 3, pos = base + h * 16;
        uint8_t* dst = &sv[st][d][df_swiz4(d, h * 16)];
        if (pos >= hi) {
            df_cp_async_cg_16(dst, ring_v, 0);
            continue;
        }
        const uint8_t* src = ring_v + size_t((pos % RING) >> 4) * 2048 + d * 16;
        if (pos >= start && pos + 16 <= hi) {
            df_cp_async_cg_16(dst, src, 16);
        } else {
            const uint4 raw = *reinterpret_cast<const uint4*>(src);
            uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                if (pos + r < start || pos + r >= hi) {
                    const int slot = df_v_perm(r);
                    w[slot >> 2] &= ~(0xffu << ((slot & 3) * 8));
                }
            }
            *reinterpret_cast<uint4*>(dst) = make_uint4(w[0], w[1], w[2], w[3]);
        }
    }
}

__global__ void __maxnreg__(128) dflash2_attn_tc_fp8_kernel(
    const uint8_t* q8, const uint8_t* bk8, const uint8_t* bv8, const uint8_t* ring8,
    bf16* out, const DFlash2DraftRequest* req, int layer, int qh, int kh,
    int splits, float* scratch, int block_n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr int kDfTileBK8 = 64;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tg = lane & 3;
    const int b = blockIdx.x, kvh = blockIdx.y, sp = blockIdx.z;
    const int qd = qh * 128;
    const int ctx_len = req[b].ctx_len;
    const int slot = req[b].slot;
    const int nctx = min(ctx_len, WINDOW);
    const int start = ctx_len - nctx;
    const int end_ctx = ctx_len;
    const int begin16 = start & ~15;
    const int num_tiles = (end_ctx - begin16 + 63) / 64;
    const int lo = begin16 + int((long long)num_tiles * sp / splits) * 64;
    const int hi = min(end_ctx, begin16 + int((long long)num_tiles * (sp + 1) / splits) * 64);
    const uint8_t* ring_k = ring8 + (((size_t(slot) * 5 + layer) * 2) * kh + kvh) * size_t(RING) * 128;
    const uint8_t* ring_v = ring8 + (((size_t(slot) * 5 + layer) * 2 + 1) * kh + kvh) * size_t(RING) * 128;

    __shared__ uint8_t sq[4][16][128];
    __shared__ uint8_t sk[2][64][128];
    __shared__ uint8_t sv[2][128][64];

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = tid + j * 128;
        const int w = i >> 7, row = (i >> 3) & 15, c = (i & 7) * 16;
        const uint4 x = row < block_n
            ? *reinterpret_cast<const uint4*>(
                  q8 + ((size_t(b) * block_n + row) * qh + kvh * 4 + w) * 128 + c)
            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sq[w][row][df_swiz8(row, c)]) = x;
    }

    float o[16][4] = {};
    float m[2] = {-CUDART_INF_F, -CUDART_INF_F};
    float l[2] = {0.0f, 0.0f};
    int cur = 0;
    if (lo < hi) {
        df_fp8_load_k(sk, 0, lo, start, hi, ring_k);
        df_fp8_load_v(sv, 0, lo, start, hi, ring_v);
    }
    df_cp_async_commit();

    for (int base = lo; base < hi; base += kDfTileBK8) {
        const int next = base + kDfTileBK8;
        if (next < hi) {
            df_fp8_load_k(sk, cur ^ 1, next, start, hi, ring_k);
            df_fp8_load_v(sv, cur ^ 1, next, start, hi, ring_v);
            df_cp_async_commit();
            df_cp_async_wait<1>();
        } else {
            df_cp_async_wait<0>();
        }
        __syncthreads();

        float s[8][4] = {};
        #pragma unroll 1
        for (int d = 0; d < 128; d += 32) {
            uint32_t a0, a1, a2, a3;
            const int qrow = lane & 15;
            df_attn_ld4(a0, a1, a2, a3, &sq[warp][qrow][df_swiz8(qrow, d + (lane >> 4) * 16)]);
            #pragma unroll
            for (int kb = 0; kb < 64; kb += 16) {
                uint32_t b0, b1, b2, b3;
                const int krow = kb + (lane >> 4) * 8 + (lane & 7);
                const int kc = d + ((lane >> 3) & 1) * 16;
                df_attn_ld4(b0, b1, b2, b3, &sk[cur][krow][df_swiz8(krow, kc)]);
                const int h = kb >> 3;
                df_mma_e4m3_m16n8k32(s[h][0], s[h][1], s[h][2], s[h][3], a0, a1, a2, a3, b0, b1,
                                     s[h][0], s[h][1], s[h][2], s[h][3]);
                df_mma_e4m3_m16n8k32(s[h + 1][0], s[h + 1][1], s[h + 1][2], s[h + 1][3],
                                     a0, a1, a2, a3, b2, b3,
                                     s[h + 1][0], s[h + 1][1], s[h + 1][2], s[h + 1][3]);
            }
        }

        // Every draft row attends to all context keys in [start, end_ctx): no causal mask.
        const bool full_valid = base >= start && base + 63 < hi;
        if (!__builtin_expect(full_valid, true)) {
            #pragma unroll
            for (int h = 0; h < 8; ++h) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int key = base + h * 8 + tg * 2 + j;
                    if (key < start || key >= hi) {
                        s[h][j] = -CUDART_INF_F;
                        s[h][2 + j] = -CUDART_INF_F;
                    }
                }
            }
        }

        uint32_t p8[2][4] = {};
        #pragma unroll
        for (int row = 0; row < 2; ++row) {
            const int ix = row * 2;
            float rm_raw = fmaxf(s[0][ix], s[0][ix + 1]);
            #pragma unroll
            for (int h = 1; h < 8; ++h) rm_raw = fmaxf(rm_raw, fmaxf(s[h][ix], s[h][ix + 1]));
            rm_raw = fmaxf(rm_raw, __shfl_xor_sync(0xffffffffu, rm_raw, 1));
            rm_raw = fmaxf(rm_raw, __shfl_xor_sync(0xffffffffu, rm_raw, 2));
            const float rm = rm_raw * kDfScaleLog2e;
            float ps = 0.0f;
            if (isfinite(rm)) {
                if (rm > m[row]) {
                    const float alpha = l[row] > 0.0f ? exp2f(m[row] - rm) : 0.0f;
                    l[row] *= alpha;
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        o[dt][ix] *= alpha;
                        o[dt][ix + 1] *= alpha;
                    }
                    m[row] = rm;
                }
                const float neg_shift = 8.0f - m[row];
                #pragma unroll
                for (int kt = 0; kt < 2; ++kt) {
                    const int h = kt * 4;
                    const float p00 = exp2f(fmaf(s[h][ix], kDfScaleLog2e, neg_shift));
                    const float p01 = exp2f(fmaf(s[h][ix + 1], kDfScaleLog2e, neg_shift));
                    const float p10 = exp2f(fmaf(s[h + 1][ix], kDfScaleLog2e, neg_shift));
                    const float p11 = exp2f(fmaf(s[h + 1][ix + 1], kDfScaleLog2e, neg_shift));
                    const float p20 = exp2f(fmaf(s[h + 2][ix], kDfScaleLog2e, neg_shift));
                    const float p21 = exp2f(fmaf(s[h + 2][ix + 1], kDfScaleLog2e, neg_shift));
                    const float p30 = exp2f(fmaf(s[h + 3][ix], kDfScaleLog2e, neg_shift));
                    const float p31 = exp2f(fmaf(s[h + 3][ix + 1], kDfScaleLog2e, neg_shift));
                    ps += p00 + p01 + p10 + p11 + p20 + p21 + p30 + p31;
                    p8[kt][row] = uint32_t(df_f32x2_to_e4m3x2(p00, p01))
                                | (uint32_t(df_f32x2_to_e4m3x2(p10, p11)) << 16);
                    p8[kt][row + 2] = uint32_t(df_f32x2_to_e4m3x2(p20, p21))
                                    | (uint32_t(df_f32x2_to_e4m3x2(p30, p31)) << 16);
                }
            }
            ps += __shfl_xor_sync(0xffffffffu, ps, 1);
            ps += __shfl_xor_sync(0xffffffffu, ps, 2);
            l[row] += ps;
        }

        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            #pragma unroll
            for (int d = 0; d < 16; d += 2) {
                uint32_t b0, b1, b2, b3;
                const int vrow = d * 8 + (lane >> 4) * 8 + (lane & 7);
                const int vc = kt * 32 + ((lane >> 3) & 1) * 16;
                df_attn_ld4(b0, b1, b2, b3, &sv[cur][vrow][df_swiz4(vrow, vc)]);
                df_mma_e4m3_m16n8k32(o[d][0], o[d][1], o[d][2], o[d][3],
                                     p8[kt][0], p8[kt][1], p8[kt][2], p8[kt][3], b0, b1,
                                     o[d][0], o[d][1], o[d][2], o[d][3]);
                df_mma_e4m3_m16n8k32(o[d + 1][0], o[d + 1][1], o[d + 1][2], o[d + 1][3],
                                     p8[kt][0], p8[kt][1], p8[kt][2], p8[kt][3], b2, b3,
                                     o[d + 1][0], o[d + 1][1], o[d + 1][2], o[d + 1][3]);
            }
        }
        if (next < hi) __syncthreads();
        cur ^= 1;
    }

    if (sp == splits - 1) {
        // Draft block: block_n bidirectional keys, one 16-key MMA tile held in sk[0] / sv[0].
        df_cp_async_wait<0>();
        __syncthreads();
        for (int i = tid; i < 16 * 8; i += 128) {
            const int row = i >> 3, c = (i & 7) * 16;
            const uint4 x = row < block_n
                ? *reinterpret_cast<const uint4*>(
                      bk8 + ((size_t(b) * block_n + row) * kh + kvh) * 128 + c)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sk[0][row][df_swiz8(row, c)]) = x;
        }
        // Zero V slots of rows >= block_n (their stale/uninitialized bytes must not meet p == 0 in the MMA).
        uint32_t wmask[4] = {0, 0, 0, 0};
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            if (r < block_n) wmask[df_v_perm(r) >> 2] |= 0xffu << ((df_v_perm(r) & 3) * 8);
        }
        for (int d = tid; d < 128; d += 128) {
            uint4 x = *reinterpret_cast<const uint4*>(bv8 + ((size_t(b) * kh + kvh) * 128 + d) * 16);
            x.x &= wmask[0];
            x.y &= wmask[1];
            x.z &= wmask[2];
            x.w &= wmask[3];
            *reinterpret_cast<uint4*>(&sv[0][d][df_swiz4(d, 0)]) = x;
            *reinterpret_cast<uint4*>(&sv[0][d][df_swiz4(d, 16)]) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        float s[2][4] = {};
        #pragma unroll 1
        for (int d = 0; d < 128; d += 32) {
            uint32_t a0, a1, a2, a3;
            const int qrow = lane & 15;
            df_attn_ld4(a0, a1, a2, a3, &sq[warp][qrow][df_swiz8(qrow, d + (lane >> 4) * 16)]);
            uint32_t b0, b1, b2, b3;
            const int krow = (lane >> 4) * 8 + (lane & 7);
            const int kc = d + ((lane >> 3) & 1) * 16;
            df_attn_ld4(b0, b1, b2, b3, &sk[0][krow][df_swiz8(krow, kc)]);
            df_mma_e4m3_m16n8k32(s[0][0], s[0][1], s[0][2], s[0][3], a0, a1, a2, a3, b0, b1,
                                 s[0][0], s[0][1], s[0][2], s[0][3]);
            df_mma_e4m3_m16n8k32(s[1][0], s[1][1], s[1][2], s[1][3], a0, a1, a2, a3, b2, b3,
                                 s[1][0], s[1][1], s[1][2], s[1][3]);
        }
        #pragma unroll
        for (int row = 0; row < 2; ++row) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int key_local = h * 8 + tg * 2 + j;
                    const int ix = row * 2 + j;
                    s[h][ix] = key_local < block_n ? s[h][ix] * kDfScaleLog2e : -CUDART_INF_F;
                }
            }
        }

        uint32_t p8[4] = {};
        #pragma unroll
        for (int row = 0; row < 2; ++row) {
            const int ix = row * 2;
            float rm = fmaxf(fmaxf(s[0][ix], s[0][ix + 1]), fmaxf(s[1][ix], s[1][ix + 1]));
            rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 1));
            rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 2));
            float ps = 0.0f;
            if (isfinite(rm)) {
                if (rm > m[row]) {
                    const float alpha = l[row] > 0.0f ? exp2f(m[row] - rm) : 0.0f;
                    l[row] *= alpha;
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        o[dt][ix] *= alpha;
                        o[dt][ix + 1] *= alpha;
                    }
                    m[row] = rm;
                }
                const float neg_shift = 8.0f - m[row];
                const float p00 = exp2f(s[0][ix] + neg_shift);
                const float p01 = exp2f(s[0][ix + 1] + neg_shift);
                const float p10 = exp2f(s[1][ix] + neg_shift);
                const float p11 = exp2f(s[1][ix + 1] + neg_shift);
                ps += p00 + p01 + p10 + p11;
                p8[row] = uint32_t(df_f32x2_to_e4m3x2(p00, p01))
                        | (uint32_t(df_f32x2_to_e4m3x2(p10, p11)) << 16);
                p8[row + 2] = 0;
            }
            ps += __shfl_xor_sync(0xffffffffu, ps, 1);
            ps += __shfl_xor_sync(0xffffffffu, ps, 2);
            l[row] += ps;
        }

        #pragma unroll
        for (int d = 0; d < 16; d += 2) {
            uint32_t b0, b1, b2, b3;
            const int vrow = d * 8 + (lane >> 4) * 8 + (lane & 7);
            const int vc = ((lane >> 3) & 1) * 16;
            df_attn_ld4(b0, b1, b2, b3, &sv[0][vrow][df_swiz4(vrow, vc)]);
            df_mma_e4m3_m16n8k32(o[d][0], o[d][1], o[d][2], o[d][3],
                                 p8[0], p8[1], p8[2], p8[3], b0, b1,
                                 o[d][0], o[d][1], o[d][2], o[d][3]);
            df_mma_e4m3_m16n8k32(o[d + 1][0], o[d + 1][1], o[d + 1][2], o[d + 1][3],
                                 p8[0], p8[1], p8[2], p8[3], b2, b3,
                                 o[d + 1][0], o[d + 1][1], o[d + 1][2], o[d + 1][3]);
        }
    }

    #pragma unroll
    for (int row = 0; row < 2; ++row) {
        const int r = gid + row * 8;
        if (r >= block_n) continue;
        const int h = kvh * 4 + warp;
        const int ix = row * 2;
        if (splits == 1) {
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    out[(size_t(b) * block_n + r) * qd + h * 128 + d * 8 + tg * 2 + j] =
                        __float2bfloat16_rn(l[row] > 0.0f ? o[d][ix + j] / l[row] : 0.0f);
                }
            }
        } else {
            float* dst = scratch + (((size_t(b) * block_n + r) * qh + h) * splits + sp) * 130;
            if (tg == 0) {
                dst[0] = m[row] * 0.6931471805599453f;
                dst[1] = l[row];
            }
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) dst[2 + d * 8 + tg * 2 + j] = o[d][ix + j];
            }
        }
    }
#endif
}

__global__ void dflash2_attn_merge_kernel(const float* __restrict__ scratch,
                                           bf16* __restrict__ out, int qh, int splits) {
    const int t = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    float m = -CUDART_INF_F;
    float l = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int sp = 0; sp < splits; ++sp) {
        const float* src = scratch + ((size_t(t) * qh + h) * splits + sp) * 130;
        const float sm = src[0], sl = src[1];
        if (sl == 0.0f) continue;
        const float nm = fmaxf(m, sm);
        const float a = expf(m - nm), b = expf(sm - nm);
        l = l * a + sl * b;
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] = acc[j] * a + src[2 + lane * 4 + j] * b;
        m = nm;
    }
    const float inv_l = l > 0.0f ? 1.0f / l : 0.0f;
    bf16* dst = out + (size_t(t) * qh + h) * 128 + lane * 4;
    #pragma unroll
    for (int j = 0; j < 4; ++j) dst[j] = __float2bfloat16_rn(acc[j] * inv_l);
}

__global__ void make_ids_kernel(const DFlash2DraftRequest* r, int32_t* ids, int rows, int block_n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) ids[i] = (i % block_n) ? 201818 : r[i / block_n].anchor_id;
}

__global__ void extract_kernel(const bf16* x, bf16* y, int rows, int stride_s, int block_n) {
    constexpr int vectors = H / 8;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < size_t(rows) * vectors) {
        const int r = int(i / vectors), v = int(i % vectors);
        reinterpret_cast<uint4*>(y + size_t(r) * H)[v] =
            reinterpret_cast<const uint4*>(x + size_t(r / stride_s * block_n + r % stride_s + 1) * H)[v];
    }
}

__device__ __forceinline__ bool df_better(float a, int ai, float b, int bi) {
    return ai >= 0 && (bi < 0 || a > b || (a == b && ai < bi));
}

__device__ __forceinline__ bool df_bf16_is_nan(uint16_t u) { return (u & 0x7fffu) > 0x7f80u; }
__device__ __forceinline__ uint16_t df_bf16_to_ord(uint16_t u) {
    if (u == 0x8000u) u = 0;
    return (u & 0x8000u) ? uint16_t(~u) : uint16_t(u | 0x8000u);
}

// Exact zero-spill 2-pass bf16_to_ord pigeonhole top-16 (with exact radix fallback for >1024 ties).
__global__ void __launch_bounds__(512)
top64_kernel(const bf16* __restrict__ logits, float* __restrict__ vals, int32_t* __restrict__ ids, int vocab, int start) {
    constexpr int kThreads = 512;
    constexpr int kWarps = kThreads >> 5;
    constexpr int kMaxCand = 1024;
    __shared__ float cv[kMaxCand];
    __shared__ int32_t ci[kMaxCand];
    __shared__ int s_ord[kThreads];
    __shared__ uint32_t hist[256];
    __shared__ int wcnt[kWarps];
    __shared__ uint32_t cand_count;
    __shared__ int s_hi_cut, s_exact_cut, s_above, s_eq_found;

    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const bf16* src = logits + size_t(row) * vocab;
    const bool aligned = (reinterpret_cast<uintptr_t>(src) & 15u) == 0 && vocab >= 8;
    const int nvec = aligned ? (vocab >> 3) : 0;
    const uint4* src4 = reinterpret_cast<const uint4*>(src);

    int local_max = -1;
    for (int v = tid; v < nvec; v += kThreads) {
        const uint4 q = src4[v];
        const uint32_t words[4] = {q.x, q.y, q.z, q.w};
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint16_t u0 = uint16_t(words[w] & 0xffffu);
            const uint16_t u1 = uint16_t(words[w] >> 16);
            if (!df_bf16_is_nan(u0)) local_max = max(local_max, int(df_bf16_to_ord(u0)));
            if (!df_bf16_is_nan(u1)) local_max = max(local_max, int(df_bf16_to_ord(u1)));
        }
    }
    for (int j = nvec * 8 + tid; j < vocab; j += kThreads) {
        const uint16_t u = __bfloat16_as_ushort(src[j]);
        if (!df_bf16_is_nan(u)) local_max = max(local_max, int(df_bf16_to_ord(u)));
    }
    s_ord[tid] = local_max;
    __syncthreads();

    for (int k = 2; k <= kThreads; k <<= 1) {
        for (int d = k >> 1; d > 0; d >>= 1) {
            const int other = tid ^ d;
            if (other > tid) {
                const int a = s_ord[tid], b = s_ord[other];
                const bool desc = (tid & k) == 0;
                if ((desc && a < b) || (!desc && a > b)) { s_ord[tid] = b; s_ord[other] = a; }
            }
            __syncthreads();
        }
    }
    const int threshold = max(0, s_ord[15]);
    if (tid == 0) cand_count = 0;
    __syncthreads();

    for (int v = tid; v < nvec; v += kThreads) {
        const uint4 q = src4[v];
        const uint32_t words[4] = {q.x, q.y, q.z, q.w};
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint16_t u0 = uint16_t(words[w] & 0xffffu);
            const uint16_t u1 = uint16_t(words[w] >> 16);
            if (!df_bf16_is_nan(u0) && int(df_bf16_to_ord(u0)) >= threshold) {
                const uint32_t pos = atomicAdd(&cand_count, 1u);
                if (pos < kMaxCand) { cv[pos] = __uint_as_float(uint32_t(u0) << 16); ci[pos] = start + v * 8 + w * 2; }
            }
            if (!df_bf16_is_nan(u1) && int(df_bf16_to_ord(u1)) >= threshold) {
                const uint32_t pos = atomicAdd(&cand_count, 1u);
                if (pos < kMaxCand) { cv[pos] = __uint_as_float(uint32_t(u1) << 16); ci[pos] = start + v * 8 + w * 2 + 1; }
            }
        }
    }
    for (int j = nvec * 8 + tid; j < vocab; j += kThreads) {
        const uint16_t u = __bfloat16_as_ushort(src[j]);
        if (!df_bf16_is_nan(u) && int(df_bf16_to_ord(u)) >= threshold) {
            const uint32_t pos = atomicAdd(&cand_count, 1u);
            if (pos < kMaxCand) { cv[pos] = __uint_as_float(uint32_t(u) << 16); ci[pos] = start + j; }
        }
    }
    __syncthreads();

    if (cand_count <= kMaxCand) {
        int p = 16;
        while (p < int(cand_count)) p <<= 1;
        for (int i = int(cand_count) + tid; i < p; i += kThreads) { cv[i] = -CUDART_INF_F; ci[i] = -1; }
        __syncthreads();
        for (int k = 2; k <= p; k <<= 1) {
            for (int d = k >> 1; d > 0; d >>= 1) {
                for (int i = tid; i < p; i += kThreads) {
                    const int j = i ^ d;
                    if (j > i) {
                        const float a = cv[i], b = cv[j];
                        const int ai = ci[i], bi = ci[j];
                        const bool swap = (i & k) == 0 ? df_better(b, bi, a, ai) : df_better(a, ai, b, bi);
                        if (swap) { cv[i] = b; ci[i] = bi; cv[j] = a; ci[j] = ai; }
                    }
                }
                __syncthreads();
            }
        }
        if (tid < 16) { vals[row * 64 + tid] = cv[tid]; ids[row * 64 + tid] = ci[tid]; }
        else if (tid < 64) { vals[row * 64 + tid] = -CUDART_INF_F; ids[row * 64 + tid] = -1; }
        return;
    }

    if (tid < 256) hist[tid] = 0;
    __syncthreads();
    for (int j = tid; j < vocab; j += kThreads) {
        const uint16_t u = __bfloat16_as_ushort(src[j]);
        if (!df_bf16_is_nan(u)) atomicAdd(&hist[df_bf16_to_ord(u) >> 8], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        int acc = 0, hc = 0;
        for (int b = 255; b >= 0; --b) {
            if (acc + int(hist[b]) >= 16) { hc = b; break; }
            acc += int(hist[b]);
        }
        s_hi_cut = hc;
        s_above = acc;
    }
    __syncthreads();
    const int hi_cut = s_hi_cut;
    if (tid < 256) hist[tid] = 0;
    __syncthreads();
    for (int j = tid; j < vocab; j += kThreads) {
        const uint16_t u = __bfloat16_as_ushort(src[j]);
        if (!df_bf16_is_nan(u)) {
            const uint16_t o = df_bf16_to_ord(u);
            if ((o >> 8) == hi_cut) atomicAdd(&hist[o & 0xffu], 1u);
        }
    }
    __syncthreads();
    if (tid == 0) {
        int acc = s_above, lc = 0;
        for (int b = 255; b >= 0; --b) {
            if (acc + int(hist[b]) >= 16) { lc = b; break; }
            acc += int(hist[b]);
        }
        s_exact_cut = (hi_cut << 8) | lc;
        s_above = acc;
        cand_count = 0;
        s_eq_found = 0;
    }
    __syncthreads();

    const int exact_cut = s_exact_cut;
    const int above = s_above;
    const int need = 16 - above;
    if (above > 0) {
        for (int j = tid; j < vocab; j += kThreads) {
            const uint16_t u = __bfloat16_as_ushort(src[j]);
            if (!df_bf16_is_nan(u) && int(df_bf16_to_ord(u)) > exact_cut) {
                const uint32_t pos = atomicAdd(&cand_count, 1u);
                if (pos < 16u) { cv[pos] = __uint_as_float(uint32_t(u) << 16); ci[pos] = start + j; }
            }
        }
        __syncthreads();
        if (tid < 16 && tid >= above) { cv[tid] = -CUDART_INF_F; ci[tid] = -1; }
        __syncthreads();
        for (int k = 2; k <= 16; k <<= 1) {
            for (int d = k >> 1; d > 0; d >>= 1) {
                if (tid < 16) {
                    const int j = tid ^ d;
                    if (j > tid) {
                        const float a = cv[tid], b = cv[j];
                        const int ai = ci[tid], bi = ci[j];
                        const bool swap = (tid & k) == 0 ? df_better(b, bi, a, ai) : df_better(a, ai, b, bi);
                        if (swap) { cv[tid] = b; ci[tid] = bi; cv[j] = a; ci[j] = ai; }
                    }
                }
                __syncthreads();
            }
        }
    }
    for (int base = 0; base < vocab; base += kThreads) {
        const int prev_found = s_eq_found;
        if (prev_found >= need) break;
        const int j = base + tid;
        uint16_t u = 0;
        bool hit = false;
        if (j < vocab) {
            u = __bfloat16_as_ushort(src[j]);
            hit = !df_bf16_is_nan(u) && int(df_bf16_to_ord(u)) == exact_cut;
        }
        const uint32_t mask = __ballot_sync(0xffffffffu, hit);
        if (lane == 0) wcnt[warp] = __popc(mask);
        __syncthreads();
        int warp_off = 0;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (w < warp) warp_off += wcnt[w];
        }
        if (hit) {
            const int rank = prev_found + warp_off + __popc(mask & ((1u << lane) - 1u));
            if (rank < need) {
                cv[above + rank] = __uint_as_float(uint32_t(u) << 16);
                ci[above + rank] = start + j;
            }
        }
        if (tid == 0) {
            int tot = 0;
            #pragma unroll
            for (int w = 0; w < kWarps; ++w) tot += wcnt[w];
            s_eq_found = prev_found + tot;
        }
        __syncthreads();
    }
    if (tid < 16) { vals[row * 64 + tid] = cv[tid]; ids[row * 64 + tid] = ci[tid]; }
    else if (tid < 64) { vals[row * 64 + tid] = -CUDART_INF_F; ids[row * 64 + tid] = -1; }
}

__global__ void selector_kernel(const bf16* hp, const bf16* pred, const bf16* succ,
                                const float* vals, const int32_t* ids,
                                const DFlash2DraftRequest* req, DFlash2DraftResult* out, int stride_s) {
    const int b = blockIdx.x, t = threadIdx.x;
    const int warp = t >> 5, lane = t & 31;
    __shared__ float warp_sums[16][8], scores[16];
    __shared__ int chosen;
    if (req[b].use_tree) {
        __shared__ float f_score[256], t_logp[16], r_vals[8];
        __shared__ int32_t f_tok[256], t_tok[16], r_ids[8];
        __shared__ int8_t f_parent[256], f_depth[256], t_par[16], t_dep[16];
        __shared__ uint8_t f_used[256];
        __shared__ uint16_t t_mask[16];
        __shared__ int f_count, exp_node, num_nodes;
        const int K_prop = min(req[b].n_draft, 15);
        if (t == 0) {
            f_count = 0;
            exp_node = 0;
            num_nodes = 1;
            t_tok[0] = req[b].anchor_id;
            t_par[0] = -1;
            t_dep[0] = 0;
            t_mask[0] = 1u;
            t_logp[0] = 0.0f;
        }
        __syncthreads();
        for (int step = 0; step < K_prop; ++step) {
            const int parent = exp_node;
            const int exp_depth = parent >= 0 ? t_dep[parent] : K_prop;
            if (parent >= 0 && exp_depth < K_prop) {
                const int exp_tok = t_tok[parent];
                const int row = b * stride_s + exp_depth;
                const float ph = __bfloat162float(pred[size_t(exp_tok) * 256 + t]) *
                                 __bfloat162float(hp[row * 256 + t]);
                #pragma unroll 4
                for (int c = 0; c < 16; ++c) {
                    const int id = __ldg(&ids[row * 64 + c]);
                    float s = id >= 0 ? ph * __bfloat162float(succ[size_t(id) * 256 + t]) : 0.0f;
                    #pragma unroll
                    for (int d = 16; d > 0; d >>= 1) s += __shfl_down_sync(0xffffffffu, s, d);
                    if (lane == 0) warp_sums[c][warp] = s;
                }
                __syncthreads();
                if (t < 16) {
                    const int c = t;
                    float tot = vals[row * 64 + c];
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) tot += warp_sums[c][w];
                    const bool stochastic = req[b].temperature > 0.0f;
                    const float scaled = stochastic ? tot / req[b].temperature : tot;
                    float mx = scaled;
                    #pragma unroll
                    for (int d = 8; d > 0; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffu, mx, d));
                    const float ex = expf(scaled - mx);
                    float z = ex;
                    #pragma unroll
                    for (int d = 8; d > 0; d >>= 1) z += __shfl_xor_sync(0xffffu, z, d);
                    const int cid = ids[row * 64 + c];
                    bool valid = cid >= 0;
                    float score;
                    if (stochastic) {
                        const double q = double(ex / z);
                        const uint64_t pos = uint64_t(req[b].start_pos + exp_depth + 1);
                        valid = valid && q > 1e-8;
                        const double a = valid ? double(req[b].ze_beta) * log(rng_u01(req[b].seed, pos, uint64_t(cid) + 1ULL)) / q : -1e300;
                        double amax = a;
                        #pragma unroll
                        for (int d = 8; d > 0; d >>= 1) amax = fmax(amax, __shfl_xor_sync(0xffffu, amax, d));
                        const double phi = valid ? exp(a - amax) : 0.0;
                        double z_phi = phi;
                        #pragma unroll
                        for (int d = 8; d > 0; d >>= 1) z_phi += __shfl_xor_sync(0xffffu, z_phi, d);
                        valid = valid && z_phi > 0.0;
                        const double log_z = amax + log(z_phi);
                        score = float(double(t_logp[parent]) + a - log_z);
                    } else {
                        const float log_p = (tot - mx) - logf(z);
                        score = t_logp[parent] + log_p;
                    }
                    const int base_f = f_count;
                    const int f = base_f + c;
                    if (f < 256) {
                        if (valid) {
                            f_score[f] = score;
                            f_tok[f] = cid;
                            f_parent[f] = int8_t(parent);
                            f_depth[f] = int8_t(exp_depth + 1);
                            f_used[f] = 0;
                        } else {
                            f_used[f] = 1;
                        }
                    }
                    __syncwarp(0xffffu);
                    if (c == 0) f_count = min(256, base_f + 16);
                }
            }
            __syncthreads();
            float best_v = -CUDART_INF_F;
            int best_i = -1;
            const int fc = f_count;
            if (t < fc && !f_used[t]) {
                best_v = f_score[t];
                best_i = t;
            }
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, best_v, d);
                const int oi = __shfl_down_sync(0xffffffffu, best_i, d);
                if (oi >= 0 && (best_i < 0 || ov > best_v || (ov == best_v && oi < best_i))) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            if (lane == 0) {
                r_vals[warp] = best_v;
                r_ids[warp] = best_i;
            }
            __syncthreads();
            if (warp == 0) {
                float gv = lane < 8 ? r_vals[lane] : -CUDART_INF_F;
                int gi = lane < 8 ? r_ids[lane] : -1;
                #pragma unroll
                for (int d = 4; d > 0; d >>= 1) {
                    const float ov = __shfl_down_sync(0xffffffffu, gv, d);
                    const int oi = __shfl_down_sync(0xffffffffu, gi, d);
                    if (oi >= 0 && (gi < 0 || ov > gv || (ov == gv && oi < gi))) {
                        gv = ov;
                        gi = oi;
                    }
                }
                if (lane == 0) {
                    if (gi >= 0) {
                        f_used[gi] = 1;
                        const int nn = num_nodes++;
                        t_logp[nn] = f_score[gi];
                        t_tok[nn] = f_tok[gi];
                        t_par[nn] = f_parent[gi];
                        t_dep[nn] = f_depth[gi];
                        t_mask[nn] = uint16_t(t_mask[t_par[nn]] | (1u << nn));
                        exp_node = (t_dep[nn] < K_prop && step + 1 < K_prop) ? nn : -1;
                    } else {
                        exp_node = -1;
                    }
                }
            }
            __syncthreads();
        }
        if (t == 0) {
            out[b].is_tree = true;
            out[b].num_nodes = num_nodes;
            out[b].n_draft = num_nodes - 1;
        }
        if (t < num_nodes) {
            out[b].node_tokens[t] = t_tok[t];
            out[b].node_parent[t] = t_par[t];
            out[b].node_depth[t] = t_dep[t];
            out[b].node_mask[t] = t_mask[t];
            out[b].node_logp[t] = t_logp[t];
        }
        return;
    }
    if (t == 0) {
        chosen = req[b].anchor_id;
        out[b].n_draft = req[b].n_draft;
        out[b].is_tree = false;
    }
    __syncthreads();
    for (int e = 0; e < req[b].n_draft; ++e) {
        const int row = b * stride_s + e;
        const float ph = __bfloat162float(pred[size_t(chosen) * 256 + t]) *
                         __bfloat162float(hp[row * 256 + t]);
        #pragma unroll 4
        for (int c = 0; c < 16; ++c) {
            const int id = __ldg(&ids[row * 64 + c]);
            float s = id >= 0 ? ph * __bfloat162float(succ[size_t(id) * 256 + t]) : 0.0f;
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) s += __shfl_down_sync(0xffffffffu, s, d);
            if (lane == 0) warp_sums[c][warp] = s;
        }
        __syncthreads();
        if (t < 16) {
            float tot = vals[row * 64 + t];
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += warp_sums[t][w];
            scores[t] = tot;
        }
        __syncthreads();
        if (!t) {
            int pick = 0;
            float p = 1.0f;
            if (req[b].temperature <= 0) {
                for (int c = 1; c < 16; ++c) if (scores[c] > scores[pick]) pick = c;
                for (int c = 0; c < 16; ++c) {
                    out[b].cand_ids[e][c] = ids[row * 64 + c];
                    out[b].cand_q[e][c] = c == pick ? 1.0f : 0.0f;
                }
            } else {
                float mx = -CUDART_INF_F;
                for (int c = 0; c < 16; ++c) mx = fmaxf(mx, scores[c] / req[b].temperature);
                float z = 0.0f;
                for (int c = 0; c < 16; ++c) {
                    scores[c] = expf(scores[c] / req[b].temperature - mx);
                    z += scores[c];
                }
                const double u = rng_u01(req[b].seed, uint64_t(req[b].start_pos + e), 0xDF1A5202ULL) * z;
                float acc = 0.0f;
                pick = 15;
                for (int c = 0; c < 16; ++c) {
                    acc += scores[c];
                    if (u < acc) {
                        pick = c;
                        break;
                    }
                }
                const float inv_z = 1.0f / z;
                p = scores[pick] * inv_z;
                for (int c = 0; c < 16; ++c) {
                    out[b].cand_ids[e][c] = ids[row * 64 + c];
                    out[b].cand_q[e][c] = scores[c] * inv_z;
                }
            }
            chosen = ids[row * 64 + pick];
            out[b].draft_ids[e] = chosen;
            out[b].q_probs[e] = p;
        }
        __syncthreads();
    }
}

// NVBLINK_SCREEN_AUDIT=1: compares the screened head's local top-16 with the full-vocab head's (same logits).
// counters: [0] rows, [1] top-1 id equal, [2] sum of |top16 ∩ full top16|, [3] rows with all 16, [4] matched
// pairs, [5] matched pairs with bit-identical BF16 logits.
__global__ void screen_audit_kernel(const float* sv, const int32_t* si, const float* fv, const int32_t* fi,
                                    unsigned long long* c) {
    const int row = blockIdx.x, t = threadIdx.x;  // 16 threads
    const int id = si[row * 64 + t];
    int hit = 0, eq = 0;
    for (int j = 0; j < 16; ++j) {
        if (fi[row * 64 + j] == id && id >= 0) {
            hit = 1;
            eq = __float_as_uint(fv[row * 64 + j]) == __float_as_uint(sv[row * 64 + t]);
        }
    }
    // Softmax mass of the full head's top-16 that the screened list also holds (probability-weighted recall).
    float mass_hit = 0.f, mass_all = 0.f;
    {
        const float top = fv[row * 64];
        const float p = __expf(fv[row * 64 + t] - top);
        mass_all = p;
        bool found = false;
        for (int j = 0; j < 16; ++j) found |= si[row * 64 + j] == fi[row * 64 + t];
        mass_hit = found ? p : 0.f;
        for (int d = 8; d > 0; d >>= 1) {
            mass_hit += __shfl_xor_sync(0xffffu, mass_hit, d);
            mass_all += __shfl_xor_sync(0xffffu, mass_all, d);
        }
    }
    const unsigned m = __ballot_sync(0xffffu, hit), me = __ballot_sync(0xffffu, eq);
    if (t == 0) {
        atomicAdd(c + 0, 1ull);
        atomicAdd(c + 1, si[row * 64] == fi[row * 64] ? 1ull : 0ull);
        atomicAdd(c + 2, (unsigned long long)__popc(m));
        atomicAdd(c + 3, __popc(m) == 16 ? 1ull : 0ull);
        atomicAdd(c + 4, (unsigned long long)__popc(m));
        atomicAdd(c + 5, (unsigned long long)__popc(me));
        atomicAdd(c + 6, (unsigned long long)(1e6f * mass_hit / mass_all));
    }
}

struct DraftGraphKey {
    int b;
    int stride_s;
    int block_n;
    const void* embed_weight;
    const void* lm_weight;
    const bf16* scratch;
    const DualGpuComm* comm;
    size_t scratch_n;
    bool operator<(const DraftGraphKey& other) const {
        return std::tie(b, stride_s, block_n, embed_weight, lm_weight, scratch, comm, scratch_n) <
               std::tie(other.b, other.stride_s, other.block_n, other.embed_weight, other.lm_weight, other.scratch, other.comm, other.scratch_n);
    }
};

struct DraftGraphEntry {
    int hits = 0;
    cudaGraphExec_t exec = nullptr;
};
}

struct DFlash2Worker::Impl {
    struct Layer {
        bf16 *in = nullptr, *post = nullptr, *qn = nullptr, *kn = nullptr;
        bf16 *ab = nullptr, *ak = nullptr, *mb = nullptr, *mk = nullptr;  // ak/mk: BF16 conv_proj (null when INT4)
        Nvfp4Matrix akq, mkq;                                             // INT4-g256 QE-layout conv_proj (INT4 drafters)
        Nvfp4Matrix qkv, kv, o, gu, down;
    };
    DeviceArena arena;
    int dev = 0, max_batch = 0, tp = 0, rank = 0, qd = 0, kd = 0, li = 0, vstart = 0, lv = 0;
    cudaStream_t stream = nullptr;
    CublasLtRunner* blas = nullptr;
    Nvfp4Matrix fc;
    Layer layer[5];
    bf16 *hn = nullptr, *fn = nullptr, *hp = nullptr, *pred = nullptr, *succ = nullptr;
    __half *ring = nullptr, *bk = nullptr, *bv = nullptr, *q = nullptr;  // ring is uint8 E4M3 when fp8_kv
    uint8_t *q8 = nullptr, *bk8 = nullptr, *bv8 = nullptr;
    bool fp8_kv = false;
    bf16 *ctx = nullptr, *ctxkv = nullptr, *ctxk = nullptr, *ing_feats = nullptr;
    int32_t *ing_src = nullptr, *ing_slot = nullptr, *ing_pos = nullptr;
    bf16 *x = nullptr, *res = nullptr, *tmp = nullptr, *delta = nullptr, *qkv = nullptr;
    bf16 *att = nullptr, *gu = nullptr, *mid = nullptr, *slots = nullptr, *logits = nullptr, *hproj = nullptr;
    int32_t *ids = nullptr, *localids = nullptr, *globalids = nullptr;
    float *localvals = nullptr, *globalvals = nullptr, *attn_scratch = nullptr;
    DFlash2DraftRequest* req = nullptr;
    DFlash2DraftResult* d_out = nullptr;
    DFlash2DraftRequest* h_req = nullptr;
    DFlash2DraftResult* h_out = nullptr;
    int32_t *h_ing_src = nullptr, *h_ing_slot = nullptr, *h_ing_pos = nullptr;
    cudaEvent_t ing_done = nullptr;
    bool ing_pending = false;
    std::map<DraftGraphKey, DraftGraphEntry> graphs;
    std::vector<int> ctx_len;

    // Tier 2B (INT4-g256 drafters on INT4 targets only)
    bool conv_i4 = false;                 // ak/mk as INT4 (opt-in via NVBLINK_ENABLE_INT4_CONV_PROJ=1; BF16 default preserves accept len)
    bool mark_valid = false;              // drafter checkpoint mark computed
    uint64_t mark = 0;
    bool screen_on = false;               // rank-768 screened draft head ready (build_screen)
    bool audit = false;                   // NVBLINK_SCREEN_AUDIT=1
    int want = 224;                       // candidates per place
    void* basis_block = nullptr;          // cudaMalloc'd INT4 basis (raw -> QE layout in place)
    void* screen_block = nullptr;         // cudaMalloc'd INT4 screen matrix [lv, 768]
    Nvfp4Matrix basis, screen;
    bf16* low = nullptr;                  // [nr, 768]
    Int4ScreenBuffers scr;                // arena-owned work buffers of the screened head
    float* aud_vals = nullptr;            // audit: full-head local top-16 [nr, 64]
    int32_t* aud_ids = nullptr;
    float* aud_gvals = nullptr;           // audit: full-head merged top-16 (TP=2, rank 0)
    int32_t* aud_gids = nullptr;
    unsigned long long* aud_cnt = nullptr;  // [16], device: local counters [0..5], merged-global counters [8..13]
    long long aud_calls = 0;
    void print_audit(const char* tag) {
        if (!aud_cnt) return;
        unsigned long long c[16] = {};
        cudaSetDevice(dev);
        if (cudaMemcpy(c, aud_cnt, sizeof(c), cudaMemcpyDeviceToHost) != cudaSuccess || !c[0]) return;
        std::fprintf(stderr,
                     "[screen-audit %s] rank %d dev %d LOCAL slice top-16: rows=%llu top1_exact=%.4f%% recall@16=%.4f%% prob_mass_recall=%.4f%% rows_all16=%.4f%% logit_bit_equal=%.4f%% (of %llu matched ids)\n",
                     tag, rank, dev, c[0], 100.0 * c[1] / c[0], 100.0 * c[2] / (16.0 * c[0]), 1e-4 * c[6] / c[0], 100.0 * c[3] / c[0],
                     c[4] ? 100.0 * c[5] / c[4] : 0.0, c[4]);
        if (c[8])
            std::fprintf(stderr,
                         "[screen-audit %s] rank %d dev %d MERGED global top-16: rows=%llu top1_exact=%.4f%% recall@16=%.4f%% prob_mass_recall=%.4f%% rows_all16=%.4f%% logit_bit_equal=%.4f%% (of %llu matched ids)\n",
                         tag, rank, dev, c[8], 100.0 * c[9] / c[8], 100.0 * c[10] / (16.0 * c[8]), 1e-4 * c[14] / c[8], 100.0 * c[11] / c[8],
                         c[12] ? 100.0 * c[13] / c[12] : 0.0, c[12]);
    }
};

namespace {
// Scoped cudaMalloc buffer: freed on every exit path (build_screen may throw part-way).
template <class T> struct DevBuf {
    T* p = nullptr;
    DevBuf() = default;
    explicit DevBuf(size_t count) { CUDA_CHECK(cudaMalloc(&p, count * sizeof(T))); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    ~DevBuf() { if (p) cudaFree(p); }
};

struct Part { std::string p; int first, count; };
struct Layout {
    DeviceArena* a;
    size_t n = 0;
    bool loading;
    const ShardedSafetensors* st;
    bool swizzle_nvfp4;
    bool audit = false;           // NVBLINK_SCREEN_AUDIT=1: weight-level cosine of INT4 vs BF16 conv_proj
    bf16* stage = nullptr;        // BF16 staging of one conv_proj matrix (load only)
    bf16* stage2 = nullptr;
    double min_cos = 1.0, max_rel = 0.0;
    ~Layout() {
        if (stage) cudaFree(stage);
        if (stage2) cudaFree(stage2);
    }
    // INT4-g256 drafter conv_proj [DELTA, H] (QEngine KP4): RTN-quantised from the BF16 checkpoint tensor at load,
    // repacked to the QE layout in place (scale/offset allocations adjacent, as pack_int4_arena_matrix requires).
    void int4_conv(Nvfp4Matrix& m, const std::string& name) {
        m = Nvfp4Matrix{};
        m.quant = WeightQuant::INT4_G256;
        m.N = DELTA;
        m.K = H;
        m.num_segments = 1;
        m.seg_ends[0] = DELTA;
        m.weight = alloc<uint8_t>(size_t(DELTA) * H / 2);
        m.scale = alloc<uint8_t>(size_t(DELTA) * (H / 256) * sizeof(__half));
        m.offset = alloc<__half>(size_t(DELTA) * (H / 256));
        if (!loading) return;
        const auto& t = st->info(name);
        if (t.dtype != "BF16" || size_t(t.numel()) != size_t(DELTA) * H)
            throw std::runtime_error(name + ": invalid BF16 tensor");
        if (!stage) CUDA_CHECK(cudaMalloc(&stage, size_t(DELTA) * H * sizeof(bf16)));
        CUDA_CHECK(cudaMemcpy(stage, t.ptr, size_t(DELTA) * H * sizeof(bf16), cudaMemcpyHostToDevice));
        launch_int4_quantize_bf16_rows(stage, DELTA, H, m.weight, reinterpret_cast<__half*>(m.scale), m.offset, 0);
        if (audit) {
            if (!stage2) CUDA_CHECK(cudaMalloc(&stage2, size_t(DELTA) * H * sizeof(bf16)));
            launch_int4_dequant_rows_bf16(m, 0, DELTA, stage2, 0);
            std::vector<bf16> a(size_t(DELTA) * H), b(a.size());
            CUDA_CHECK(cudaMemcpy(a.data(), stage, a.size() * sizeof(bf16), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(b.data(), stage2, b.size() * sizeof(bf16), cudaMemcpyDeviceToHost));
            double dot = 0, na = 0, nb = 0, err = 0;
            for (size_t i = 0; i < a.size(); ++i) {
                const double x = __bfloat162float(a[i]), y = __bfloat162float(b[i]);
                dot += x * y, na += x * x, nb += y * y, err += (x - y) * (x - y);
            }
            min_cos = std::min(min_cos, dot / std::sqrt(na * nb));
            max_rel = std::max(max_rel, std::sqrt(err / na));
        }
        pack_int4_arena_matrix(m, 0);
    }
    template<class T> T* alloc(size_t count) {
        n = align_up(n);
        const size_t off = n;
        n += count * sizeof(T);
        return loading ? reinterpret_cast<T*>(a->base + off) : nullptr;
    }
    bf16* tensor(const std::string& name, size_t count) {
        bf16* d = alloc<bf16>(count);
        if (loading) {
            const auto& t = st->info(name);
            if (t.dtype != "BF16" || size_t(t.numel()) != count)
                throw std::runtime_error(name + ": invalid BF16 tensor");
            CUDA_CHECK(cudaMemcpy(d, t.ptr, count * 2, cudaMemcpyHostToDevice));
        }
        return d;
    }
    Nvfp4Matrix matrix(const std::vector<Part>& parts, int Kfull, int k0, int klen) {
        Nvfp4Matrix m;
        for (auto& p : parts) m.N += p.count;
        m.K = klen;
        m.num_segments = int(parts.size());
        const bool is_int4 = st->has(parts[0].p + ".weight_packed");
        m.quant = is_int4 ? WeightQuant::INT4_G256 : WeightQuant::NVFP4;
        m.weight = alloc<uint8_t>(size_t(m.N) * klen / 2);
        m.scale = alloc<uint8_t>(size_t(m.N) * (klen / (is_int4 ? 256 : 16)) * (is_int4 ? 2 : 1));
        if (is_int4) m.offset = alloc<__half>(size_t(m.N) * (klen / 256));
        if (!is_int4 && swizzle_nvfp4)
            m.scale_swizzled = alloc<uint8_t>(nvfp4_swizzled_scale_bytes(m.N, klen));
        int row = 0;
        for (size_t i = 0; i < parts.size(); ++i) {
            const auto& p = parts[i];
            row += p.count;
            m.seg_ends[i] = row;
            const int dest = row - p.count;
            if (is_int4) {
                m.seg_scale2[i] = 1.0f;
                if (loading) {
                    const auto& weight = st->info(p.p + ".weight_packed");
                    const auto& scale = st->info(p.p + ".weight_scale");
                    const auto& offset = st->info(p.p + ".weight_offset");
                    if (weight.dtype != "U8" || weight.shape.size() != 2 || weight.shape[1] != Kfull / 2 ||
                        scale.dtype != "F16" || scale.shape.size() != 2 || scale.shape[0] != weight.shape[0] ||
                        scale.shape[1] != Kfull / 256 || offset.dtype != "F16" || offset.shape.size() != 2 ||
                        offset.shape[0] != weight.shape[0] || offset.shape[1] != Kfull / 256 || p.first < 0 ||
                        p.count <= 0 || p.first + p.count > weight.shape[0] || k0 < 0 || k0 + klen > Kfull ||
                        k0 % 256 || klen % 256)
                        throw std::runtime_error(p.p + ": invalid INT4-g256 shape or shard");
                    CUDA_CHECK(cudaMemcpy2D(m.weight + size_t(dest) * klen / 2, klen / 2,
                                            weight.ptr + size_t(p.first) * Kfull / 2 + k0 / 2,
                                            Kfull / 2, klen / 2, p.count, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy2D(m.scale + size_t(dest) * (klen / 256) * 2, (klen / 256) * 2,
                                            scale.ptr + (size_t(p.first) * (Kfull / 256) + k0 / 256) * 2,
                                            (Kfull / 256) * 2, (klen / 256) * 2, p.count, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy2D(m.offset + size_t(dest) * (klen / 256), (klen / 256) * 2,
                                            offset.ptr + (size_t(p.first) * (Kfull / 256) + k0 / 256) * 2,
                                            (Kfull / 256) * 2, (klen / 256) * 2, p.count, cudaMemcpyHostToDevice));
                }
            } else if (loading) {
                const auto& weight = st->info(p.p + ".weight");
                const auto& scale = st->info(p.p + ".weight_scale");
                if (weight.dtype != "U8" || weight.shape.size() != 2 || weight.shape[1] != Kfull / 2 ||
                    scale.dtype != "F8_E4M3" || scale.shape.size() != 2 || scale.shape[0] != weight.shape[0] ||
                    scale.shape[1] != Kfull / 16 || p.first < 0 || p.count <= 0 ||
                    p.first + p.count > weight.shape[0] || k0 < 0 || k0 + klen > Kfull || k0 % 16 || klen % 16)
                    throw std::runtime_error(p.p + ": invalid NVFP4 shape or shard");
                CUDA_CHECK(cudaMemcpy2D(m.weight + size_t(dest) * klen / 2, klen / 2,
                                        weight.ptr + size_t(p.first) * Kfull / 2 + k0 / 2,
                                        Kfull / 2, klen / 2, p.count, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy2D(m.scale + size_t(dest) * klen / 16, klen / 16,
                                        scale.ptr + size_t(p.first) * Kfull / 16 + k0 / 16,
                                        Kfull / 16, klen / 16, p.count, cudaMemcpyHostToDevice));
                m.seg_scale2[i] = st->read_f32_scalar(p.p + ".weight_scale_2");
            }
        }
        if (loading && is_int4) pack_int4_arena_matrix(m, 0);
        if (loading && m.scale_swizzled)
            launch_nvfp4_swizzle_scales(m.scale, m.scale_swizzled, m.N, klen, 0);
        return m;
    }
};
}

DFlash2Worker::DFlash2Worker() = default;
DFlash2Worker::~DFlash2Worker() { destroy(); }
size_t DFlash2Worker::total_bytes() const { return impl_ ? impl_->arena.capacity : 0; }

void DFlash2Worker::destroy() {
    if (!impl_) return;
    auto& w = *impl_;
    cudaSetDevice(w.dev);
    for (auto& entry : w.graphs) {
        if (entry.second.exec) cudaGraphExecDestroy(entry.second.exec);
    }
    w.graphs.clear();
    if (w.ing_pending && w.ing_done) cudaEventSynchronize(w.ing_done);
    w.ing_pending = false;
    if (w.ing_done) cudaEventDestroy(w.ing_done);
    if (w.h_req) cudaFreeHost(w.h_req);
    if (w.h_out) cudaFreeHost(w.h_out);
    if (w.h_ing_src) cudaFreeHost(w.h_ing_src);
    if (w.h_ing_slot) cudaFreeHost(w.h_ing_slot);
    if (w.h_ing_pos) cudaFreeHost(w.h_ing_pos);
    w.ing_done = nullptr;
    w.h_req = nullptr;
    w.h_out = nullptr;
    w.h_ing_src = w.h_ing_slot = w.h_ing_pos = nullptr;
    if (w.audit && w.screen_on) w.print_audit("final");
    if (w.basis_block) cudaFree(w.basis_block);
    if (w.screen_block) cudaFree(w.screen_block);
    w.basis_block = w.screen_block = nullptr;
    w.arena.destroy();
    delete impl_;
    impl_ = nullptr;
}

void DFlash2Worker::init(const std::string& dir, const GlimmerConfig& target, const RankShard& shard,
                         int dev, int max_batch, cudaStream_t stream, CublasLtRunner* blas, bool verbose,
                         bool enable_fp8_kv, const Nvfp4Matrix* target_lm_head, bf16* screen_scratch,
                         size_t screen_scratch_elems) {
    destroy();
    config_ = DFlash2Config::load(dir);
    if (!blas || max_batch <= 0 || target.hidden_size != H || target.vocab_size != config_.vocab_size ||
        target.intermediate_size != config_.intermediate_size || shard.tp_size < 1 || shard.tp_size > 2 ||
        shard.rank < 0 || shard.rank >= shard.tp_size || shard.local_inter <= 0 || shard.inter_start < 0 ||
        shard.inter_start + shard.local_inter > config_.intermediate_size || shard.local_vocab < 64 ||
        shard.vocab_start < 0 || shard.vocab_start + shard.local_vocab > config_.vocab_size)
        throw std::invalid_argument("DFlash2Worker: invalid target or shard");
    impl_ = new Impl;
    auto& w = *impl_;
    w.dev = dev;
    w.max_batch = max_batch;
    w.tp = shard.tp_size;
    w.rank = shard.rank;
    w.qd = 4096 / w.tp;
    w.kd = 1024 / w.tp;
    w.li = shard.local_inter;
    w.vstart = shard.vocab_start;
    w.lv = shard.local_vocab;
    w.stream = stream;
    w.blas = blas;
    w.ctx_len.assign(max_batch, 0);
    try {
        CUDA_CHECK(cudaSetDevice(dev));
        int cc_major = 0, cc_minor = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, dev));
        const char* fp8_off = std::getenv("NVBLINK_DISABLE_DFLASH_FP8_KV");
        w.fp8_kv = enable_fp8_kv && cc_major >= 12 && !(fp8_off && fp8_off[0] == '1');
        const bool swizzle_nvfp4 = (cc_major >= 12);
        ShardedSafetensors st(dir);
        // Tier 2B is gated on the INT4-g256 checkpoint pair (Ada/Ampere); NVFP4 (Blackwell) never enters these branches.
        auto env_enabled = [](const char* name) {
            const char* v = std::getenv(name);
            return v && std::strcmp(v, "1") == 0;
        };
        constexpr size_t kMinScreenScratch = size_t(1) << 22;
        const bool d_int4 = st.has("fc.weight_packed");
        const bool int4_pair = d_int4 && target_lm_head && target_lm_head->quant == WeightQuant::INT4_G256;
        const bool want_audit = int4_pair && env_enabled("NVBLINK_SCREEN_AUDIT");
        w.audit = want_audit;
        w.conv_i4 = int4_pair && env_enabled("NVBLINK_ENABLE_INT4_CONV_PROJ");
        if (int4_pair) {
            uint64_t mark = 0, at = 0;
            bool ok = true;
            for (const char* name : kMarkTensors) {
                if (!st.has(name)) { ok = false; break; }
                const auto& ti = st.info(name);
                mark = mark_add(mark, at, ti.ptr, ti.nbytes);
            }
            w.mark_valid = ok;
            w.mark = mark;
        }
        const DraftBasis* basis = int4_pair ? draft_basis() : nullptr;
        const bool screen_disabled = env_enabled("NVBLINK_DISABLE_SCREENED_DRAFT");
        const bool basis_matches = basis && std::memcmp(basis->magic, "GLBASIS1", 8) == 0 &&
                                   basis->rank == kScreenRank && basis->width == H &&
                                   w.mark_valid && basis->drafter == w.mark;
        const bool lm_screen_ok = target_lm_head && int4_screen_supported(*target_lm_head) &&
                                  target_lm_head->K == H && target_lm_head->N == w.lv &&
                                  screen_scratch && screen_scratch_elems >= kMinScreenScratch;
        const bool alloc_screen = int4_pair && !screen_disabled && basis_matches && lm_screen_ok;
        auto say_head = [&](const char* msg) {
            if (verbose) std::fprintf(stderr, "[dflash2] rank %d dev %d draft head: %s\n", w.rank, w.dev, msg);
        };
        if (int4_pair && !alloc_screen) {
            if (screen_disabled) say_head("full vocabulary (NVBLINK_DISABLE_SCREENED_DRAFT=1)");
            else if (!basis_matches) say_head("full vocabulary (the static basis does not belong to this drafter checkpoint)");
            else say_head("full vocabulary (unsupported lm_head slice or scratch)");
        }
        w.want = w.tp == 1 ? 256 : 224;  // QEngine pick_of(cards): scaled to the card count, not the slice
        if (const char* e = std::getenv("NVBLINK_SCREEN_CANDS")) w.want = std::clamp(std::atoi(e), 16, kInt4ScreenList);  // diagnostic
        double conv_cos = 1.0, conv_rel = 0.0;
        auto layout = [&](bool load) {
            Layout a{&w.arena, 0, load, &st, swizzle_nvfp4, w.audit};
            w.fc = a.matrix({{"fc", 0, H}}, 5 * H, 0, 5 * H);
            w.hn = a.tensor("hidden_norm.weight", H);
            w.fn = a.tensor("norm.weight", H);
            // The candidate selector only runs on rank 0 (TP=2) / the sole rank (TP=1).
            if (w.tp == 1 || w.rank == 0) {
                w.hp = a.tensor("candidate_selector.hidden_projection.weight", size_t(256) * H);
                w.pred = a.tensor("candidate_selector.predecessor_codebook", size_t(config_.vocab_size) * 256);
                w.succ = a.tensor("candidate_selector.successor_codebook", size_t(config_.vocab_size) * 256);
            }
            for (int i = 0; i < 5; ++i) {
                auto& l = w.layer[i];
                const std::string p = "layers." + std::to_string(i) + ".";
                l.in = a.tensor(p + "input_layernorm.weight", H);
                l.post = a.tensor(p + "post_attention_layernorm.weight", H);
                l.qn = a.tensor(p + "self_attn.q_norm.weight", 128);
                l.kn = a.tensor(p + "self_attn.k_norm.weight", 128);
                l.ab = a.tensor(p + "attention_conv.base_kernel", 4 * H);
                l.mb = a.tensor(p + "mlp_conv.base_kernel", 4 * H);
                if (w.conv_i4) {
                    a.int4_conv(l.akq, p + "attention_conv.kernel_projection.weight");
                    a.int4_conv(l.mkq, p + "mlp_conv.kernel_projection.weight");
                } else {
                    l.ak = a.tensor(p + "attention_conv.kernel_projection.weight", size_t(DELTA) * H);
                    l.mk = a.tensor(p + "mlp_conv.kernel_projection.weight", size_t(DELTA) * H);
                }
                std::string x = p + "self_attn.";
                const int q0 = w.rank * w.qd, k0 = w.rank * w.kd;
                l.qkv = a.matrix({{x + "q_proj", q0, w.qd}, {x + "k_proj", k0, w.kd}, {x + "v_proj", k0, w.kd}}, H, 0, H);
                if (load) l.kv = slice_qkvg_to_kv(l.qkv, w.qd, w.kd);
                l.o = a.matrix({{x + "o_proj", 0, H}}, 4096, q0, w.qd);
                x = p + "mlp.";
                l.gu = a.matrix({{x + "gate_proj", shard.inter_start, w.li}, {x + "up_proj", shard.inter_start, w.li}}, H, 0, H);
                l.down = a.matrix({{x + "down_proj", 0, H}}, config_.intermediate_size, shard.inter_start, w.li);
            }
            const size_t n = size_t(max_batch) * 16, nr = size_t(max_batch) * 15;
            if (w.fp8_kv)
                w.ring = reinterpret_cast<__half*>(a.alloc<uint8_t>(size_t(max_batch) * 5 * 2 * RING * w.kd));
            else
                w.ring = a.alloc<__half>(size_t(max_batch) * 5 * 2 * RING * w.kd);
            w.ing_src = a.alloc<int32_t>(WINDOW);
            w.ing_slot = a.alloc<int32_t>(WINDOW);
            w.ing_pos = a.alloc<int32_t>(WINDOW);
            w.ing_feats = a.alloc<bf16>(size_t(256) * 5 * H);
            w.ctx = a.alloc<bf16>(size_t(WINDOW) * H);
            w.ctxkv = a.alloc<bf16>(size_t(WINDOW) * 2 * w.kd);
            w.ctxk = a.alloc<bf16>(size_t(WINDOW) * w.kd);
            w.x = a.alloc<bf16>(n * H);
            w.res = a.alloc<bf16>(n * H);
            w.tmp = a.alloc<bf16>(n * H);
            w.delta = a.alloc<bf16>(n * DELTA);
            w.qkv = a.alloc<bf16>(n * (w.qd + 2 * w.kd));
            if (w.fp8_kv) {
                w.q8 = a.alloc<uint8_t>(n * w.qd);
                w.bk8 = a.alloc<uint8_t>(n * w.kd);
                w.bv8 = a.alloc<uint8_t>(n * w.kd);  // [max_batch, kh, 128, 16]
            } else {
                w.q = a.alloc<__half>(n * w.qd);
                w.bk = a.alloc<__half>(n * w.kd);
                w.bv = a.alloc<__half>(n * w.kd);
            }
            w.att = a.alloc<bf16>(n * w.qd);
            w.attn_scratch = a.alloc<float>(size_t(std::max<int>(32, max_batch * 2)) * 16 * (w.qd / 128) * 130);
            w.gu = a.alloc<bf16>(n * 2 * w.li);
            w.mid = a.alloc<bf16>(n * w.li);
            w.slots = a.alloc<bf16>(nr * H);
            w.logits = a.alloc<bf16>(nr * w.lv);
            if (alloc_screen) {
                const size_t pad = (nr + 7) & ~size_t(7);
                w.low = a.alloc<bf16>(nr * kScreenRank);
                w.scr.q = a.alloc<uint4>(pad * H / 16);
                w.scr.sums = a.alloc<float>(pad * (H / 256));
                w.scr.scales = a.alloc<float>(pad);
                w.scr.gmx = a.alloc<float>(nr * kInt4ScreenMaxGroups);
                w.scr.list = a.alloc<int>(nr * kInt4ScreenList);
                w.scr.count = a.alloc<int>(nr);
                if (want_audit) {
                    w.aud_vals = a.alloc<float>(nr * 64);
                    w.aud_ids = a.alloc<int32_t>(nr * 64);
                    w.aud_gvals = a.alloc<float>(nr * 64);
                    w.aud_gids = a.alloc<int32_t>(nr * 64);
                    w.aud_cnt = a.alloc<unsigned long long>(16);
                }
            }
            if (w.tp == 1 || w.rank == 0) w.hproj = a.alloc<bf16>(nr * 256);
            w.ids = a.alloc<int32_t>(n);
            w.req = a.alloc<DFlash2DraftRequest>(max_batch);
            w.d_out = a.alloc<DFlash2DraftResult>(max_batch);
            w.localids = a.alloc<int32_t>(nr * 64);
            w.globalids = a.alloc<int32_t>(nr * 64);
            w.localvals = a.alloc<float>(nr * 64);
            w.globalvals = a.alloc<float>(nr * 64);
            if (load) conv_cos = a.min_cos, conv_rel = a.max_rel;
            return a.n;
        };
        const size_t bytes = layout(false);
        w.arena.init(dev, bytes);
        layout(true);
        CUDA_CHECK(cudaDeviceSynchronize());
        if (w.audit && w.conv_i4 && verbose)
            std::fprintf(stderr, "[dflash2] rank %d conv_proj INT4 audit: min weight cosine vs BF16 = %.6f, max relative RMS error = %.4f\n",
                         w.rank, conv_cos, conv_rel);
        if (w.aud_cnt) CUDA_CHECK(cudaMemset(w.aud_cnt, 0, 16 * sizeof(unsigned long long)));
        w.arena.offset = bytes;
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&w.h_req), sizeof(DFlash2DraftRequest) * max_batch,
                                 cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&w.h_out), sizeof(DFlash2DraftResult) * max_batch,
                                 cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&w.h_ing_src), sizeof(int32_t) * WINDOW,
                                 cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&w.h_ing_slot), sizeof(int32_t) * WINDOW,
                                 cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&w.h_ing_pos), sizeof(int32_t) * WINDOW,
                                 cudaHostAllocPortable));
        CUDA_CHECK(cudaEventCreateWithFlags(&w.ing_done, cudaEventDisableTiming));
        if (verbose) std::fprintf(stderr, "[dflash2] rank %d dev %d allocated %zu bytes (KV ring %s)\n", w.rank, w.dev, bytes,
                                     w.fp8_kv ? "FP8 E4M3" : "FP16");
        if (alloc_screen) {
            build_screen(*target_lm_head, screen_scratch, screen_scratch_elems, verbose);
        }
    } catch (...) {
        destroy();
        throw;
    }
}

// Builds the rank-768 screen of this rank's lm_head slice (QEngine load_screen, MIT): screen[t][b] = lm[t] . basis[b],
// as an INT4-g256 [lv, 768] matrix in the QE layout. Each rank screens only its own vocabulary slice.
void DFlash2Worker::build_screen(const Nvfp4Matrix& lm, bf16* scratch, size_t scratch_n, bool verbose) {
    auto& w = *impl_;
    w.screen_on = false;
    const DraftBasis* b = draft_basis();
    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();
    CUDA_CHECK(cudaSetDevice(w.dev));
    if (w.blas->stream != w.stream) {
        w.blas->stream = w.stream;
        CUBLAS_CHECK(cublasSetStream(w.blas->handle, w.stream));
    }
    const int hn = lm.N, G = H / 256, R = kScreenRank;
    // 1. the basis: raw INT4 (dequantised to BF16 once for the build), then QE layout in place
    const size_t bwb = size_t(R) * H / 2, bsb = size_t(R) * G * 2;
    CUDA_CHECK(cudaMalloc(&w.basis_block, align_up(bwb) + 2 * align_up(bsb)));
    auto* bp = static_cast<uint8_t*>(w.basis_block);
    w.basis = Nvfp4Matrix{};
    w.basis.quant = WeightQuant::INT4_G256;
    w.basis.N = R, w.basis.K = H, w.basis.num_segments = 1, w.basis.seg_ends[0] = R;
    w.basis.weight = bp;
    w.basis.scale = bp + align_up(bwb);
    w.basis.offset = reinterpret_cast<__half*>(bp + align_up(bwb) + align_up(bsb));
    CUDA_CHECK(cudaMemcpyAsync(w.basis.weight, b->codes(), bwb, cudaMemcpyHostToDevice, w.stream));
    CUDA_CHECK(cudaMemcpyAsync(w.basis.scale, b->scales(), bsb, cudaMemcpyHostToDevice, w.stream));
    CUDA_CHECK(cudaMemcpyAsync(w.basis.offset, b->offsets(), bsb, cudaMemcpyHostToDevice, w.stream));
    DevBuf<bf16> basis_buf(size_t(R) * H);
    bf16* const basis_bf16 = basis_buf.p;
    launch_int4_dequant_rows_bf16(w.basis, 0, R, basis_bf16, w.stream);
    pack_int4_arena_matrix(w.basis, w.stream);
    // 2. the screen: [lv, 768] = lm_head slice x basis^T. Vocabulary rows are processed in tiles of kTile through the
    // INT8-MMA product, 128 basis rows at a time, so the temporaries stay a few MB (not [lv, 768] BF16).
    const size_t swb = size_t(hn) * R / 2, ssb = size_t(hn) * (R / 256) * 2;
    CUDA_CHECK(cudaMalloc(&w.screen_block, align_up(swb) + 2 * align_up(ssb)));
    auto* sp = static_cast<uint8_t*>(w.screen_block);
    w.screen = Nvfp4Matrix{};
    w.screen.quant = WeightQuant::INT4_G256;
    w.screen.N = hn, w.screen.K = R, w.screen.num_segments = 1, w.screen.seg_ends[0] = hn;
    w.screen.weight = sp;
    w.screen.scale = sp + align_up(swb);
    w.screen.offset = reinterpret_cast<__half*>(sp + align_up(swb) + align_up(ssb));
    constexpr int kTile = 4096;  // multiple of the 16-row QE tile
    DevBuf<bf16> slab(size_t(128) * kTile), proj(size_t(kTile) * R);
    for (int r0 = 0; r0 < hn; r0 += kTile) {
        const int tn = std::min(kTile, hn - r0);
        // Zero-copy row view of the packed QE-layout lm_head (as slice_qkvg_to_kv does for K/V rows).
        Nvfp4Matrix view{};
        view.quant = WeightQuant::INT4_G256;
        view.N = tn, view.K = lm.K, view.num_segments = 1, view.seg_ends[0] = tn;
        view.weight = lm.weight + size_t(r0) * (size_t(lm.K) >> 1);
        view.int4_so = lm.int4_so + size_t(r0 / 16) * (lm.K / 256) * 8;
        for (int i = 0; i < R / 128; ++i) {
            launch_int4_linear(view, basis_bf16 + size_t(i) * 128 * H, slab.p, 128, scratch, scratch_n, *w.blas, w.stream);
            launch_transpose_slab_bf16(slab.p, 128, tn, proj.p, R, i * 128, w.stream);
        }
        launch_int4_quantize_bf16_rows(proj.p, tn, R, w.screen.weight + size_t(r0) * R / 2,
                                       reinterpret_cast<__half*>(w.screen.scale) + size_t(r0) * (R / 256),
                                       w.screen.offset + size_t(r0) * (R / 256), w.stream);
    }
    double cos_min = 1.0, rel_max = 0.0;
    if (w.audit) {
        // G1: dequantised screen rows vs the host dot products lm_row . basis_row (sampled tokens)
        constexpr int kRows = 16;
        DevBuf<bf16> d_lm_buf(size_t(kRows) * H), d_sc_buf(size_t(kRows) * R);
        bf16* const d_lm = d_lm_buf.p;
        bf16* const d_sc = d_sc_buf.p;
        std::vector<bf16> hb(size_t(R) * H), hl(size_t(kRows) * H), hs(size_t(kRows) * R);
        CUDA_CHECK(cudaMemcpyAsync(hb.data(), basis_bf16, hb.size() * sizeof(bf16), cudaMemcpyDeviceToHost, w.stream));
        for (int part = 0; part < 3; ++part) {
            const int row0 = std::min(hn - kRows, (hn / 2) * part);
            launch_int4_dequant_rows_bf16(lm, row0, kRows, d_lm, w.stream);
            // dequantise the raw screen rows before they are packed (raw layout)
            launch_int4_dequant_rows_bf16(w.screen, row0, kRows, d_sc, w.stream);
            CUDA_CHECK(cudaMemcpyAsync(hl.data(), d_lm, hl.size() * sizeof(bf16), cudaMemcpyDeviceToHost, w.stream));
            CUDA_CHECK(cudaMemcpyAsync(hs.data(), d_sc, hs.size() * sizeof(bf16), cudaMemcpyDeviceToHost, w.stream));
            CUDA_CHECK(cudaStreamSynchronize(w.stream));
            double dot = 0, na = 0, nb = 0, err = 0;
            for (int t = 0; t < kRows; ++t)
                for (int j = 0; j < R; ++j) {
                    double ref = 0;
                    for (int k = 0; k < H; ++k) ref += double(__bfloat162float(hl[size_t(t) * H + k])) * __bfloat162float(hb[size_t(j) * H + k]);
                    const double got = __bfloat162float(hs[size_t(t) * R + j]);
                    dot += ref * got, na += ref * ref, nb += got * got, err += (ref - got) * (ref - got);
                }
            cos_min = std::min(cos_min, dot / std::sqrt(na * nb));
            rel_max = std::max(rel_max, std::sqrt(err / na));
        }
    }
    pack_int4_arena_matrix(w.screen, w.stream);
    CUDA_CHECK(cudaStreamSynchronize(w.stream));
    w.screen_on = true;
    if (verbose) {
        std::fprintf(stderr, "[dflash2] rank %d dev %d draft head: rank-%d screen over %d tokens (%.1f MB + %.1f MB basis), %d candidates/place, built in %.2f s",
                     w.rank, w.dev, R, hn, (align_up(swb) + 2 * align_up(ssb)) / 1e6, (align_up(bwb) + 2 * align_up(bsb)) / 1e6, w.want,
                     std::chrono::duration<double>(clock::now() - t0).count());
        if (w.audit) std::fprintf(stderr, "; screen audit: cosine(screen, lm.basis)=%.5f relRMS=%.4f", cos_min, rel_max);
        std::fprintf(stderr, "\n");
    }
}

void DFlash2Worker::ingest_context(int slot, const bf16* feats, int start, int T, bf16* scratch, size_t scratch_n) {
    if (!impl_) throw std::runtime_error("DFlash2Worker: not initialized");
    auto& w = *impl_;
    if (slot < 0 || slot >= w.max_batch || start < 0 || T < 0 || (T && !feats) || start > INT_MAX - T)
        throw std::invalid_argument("DFlash2Worker: invalid context");
    CUDA_CHECK(cudaSetDevice(w.dev));
    if (w.blas->stream != w.stream) {
        w.blas->stream = w.stream;
        CUBLAS_CHECK(cublasSetStream(w.blas->handle, w.stream));
    }
    const int skip = std::max(0, T - WINDOW), n = T - skip, pos = start + skip;
    if (n > 16 && (!scratch || scratch_n < size_t(16) * 5 * H))
        throw std::invalid_argument("DFlash2Worker: insufficient ingestion dequant scratch");
    if (n) {
        launch_nvfp4_linear(w.fc, feats + size_t(skip) * 5 * H, w.ctx, n, scratch, scratch_n, *w.blas, w.stream);
        launch_rmsnorm(w.ctx, w.hn, w.ctx, n, H, config_.rms_norm_eps, false, w.stream);
        for (int l = 0; l < 5; ++l) {
            auto& a = w.layer[l];
            launch_nvfp4_linear(a.kv, w.ctx, w.ctxkv, n, scratch, scratch_n, *w.blas, w.stream);
            head_rope_kernel<<<n * (w.kd / 128), 32, 0, w.stream>>>(
                w.ctxkv, w.ctxk, a.kn, 2 * w.kd, 0, w.kd / 128, n, nullptr, pos, 1);
            if (w.fp8_kv) {
                store_context_fp8_kernel<<<n * (w.kd / 128), 32, 0, w.stream>>>(
                    w.ctxk, w.ctxkv, reinterpret_cast<uint8_t*>(w.ring), slot, l, pos, n, w.kd / 128);
            } else {
                const size_t count = size_t(n) * (w.kd / 8);
                store_context_kernel<<<(count + 255) / 256, 256, 0, w.stream>>>(
                    w.ctxk, w.ctxkv, w.ring, slot, l, pos, n, w.kd);
            }
        }
        CUDA_CHECK_LAUNCH();
    }
    w.ctx_len[slot] = start + T;
}

__half* DFlash2Worker::ring_ptr() const { return impl_ ? impl_->ring : nullptr; }
bool DFlash2Worker::use_fp8_kv() const { return impl_ && impl_->fp8_kv; }
size_t DFlash2Worker::ring_slot_bytes() const {
    if (!impl_) return 0;
    const int heads = impl_->kd / 128;
    return impl_->fp8_kv ? draft_slot_bytes_fp8(heads) : draft_slot_bytes(heads);
}
int DFlash2Worker::local_kv_heads() const { return impl_ ? impl_->kd / 128 : 0; }

void DFlash2Worker::set_ctx_len(int slot, int len) {
    if (!impl_ || slot < 0 || slot >= impl_->max_batch || len < 0)
        throw std::invalid_argument("DFlash2Worker: invalid context length");
    impl_->ctx_len[slot] = len;
}

void DFlash2Worker::ingest_context_batch(const std::vector<DFlash2IngestItem>& items, const bf16* feats,
                                         bf16* scratch, size_t scratch_n) {
    if (!impl_) throw std::runtime_error("DFlash2Worker: not initialized");
    auto& w = *impl_;
    size_t total = 0;
    for (const auto& x : items) {
        if (x.slot < 0 || x.slot >= w.max_batch || x.start_pos < 0 || x.count < 0 || x.src_row_offset < 0 ||
            x.start_pos > INT_MAX - x.count || x.src_row_offset > INT_MAX - x.count)
            throw std::invalid_argument("DFlash2Worker: invalid batch context");
        total += std::min(x.count, WINDOW);
    }
    if (total && !feats) throw std::invalid_argument("DFlash2Worker: missing features");
    if (total > 16 && (!scratch || scratch_n < size_t(16) * 5 * H))
        throw std::invalid_argument("DFlash2Worker: insufficient ingestion dequant scratch");
    std::vector<int32_t> src, slots, pos;
    src.reserve(total);
    slots.reserve(total);
    pos.reserve(total);
    for (const auto& x : items) {
        const int skip = std::max(0, x.count - WINDOW);
        for (int j = skip; j < x.count; ++j) {
            src.push_back(x.src_row_offset + j);
            slots.push_back(x.slot);
            pos.push_back(x.start_pos + j);
        }
    }
    CUDA_CHECK(cudaSetDevice(w.dev));
    if (w.blas->stream != w.stream) {
        w.blas->stream = w.stream;
        CUBLAS_CHECK(cublasSetStream(w.blas->handle, w.stream));
    }
    for (size_t off = 0; off < total; ) {
        if (w.ing_pending) {
            CUDA_CHECK(cudaEventSynchronize(w.ing_done));
            w.ing_pending = false;
        }
        // Maximize contiguous runs up to WINDOW (2048); non-contiguous gathers stay within the 256-row ing_feats buffer.
        size_t max_run = std::min(size_t(WINDOW), total - off);
        size_t contig_len = 1;
        while (contig_len < max_run && src[off + contig_len] == src[off + contig_len - 1] + 1) ++contig_len;
        const bool contiguous = (contig_len == max_run) || (contig_len >= 64);
        const int n = int(contiguous ? contig_len : std::min(size_t(256), total - off));
        const bf16* fc_in = feats + size_t(src[off]) * 5 * H;
        if (!contiguous) {
            std::memcpy(w.h_ing_src, src.data() + off, size_t(n) * sizeof(int32_t));
            CUDA_CHECK(cudaMemcpyAsync(w.ing_src, w.h_ing_src, size_t(n) * sizeof(int32_t), cudaMemcpyHostToDevice, w.stream));
            gather_capture_feats_kernel<<<n, 256, 0, w.stream>>>(feats, w.ing_feats, w.ing_src);
            fc_in = w.ing_feats;
        }
        std::memcpy(w.h_ing_slot, slots.data() + off, size_t(n) * sizeof(int32_t));
        std::memcpy(w.h_ing_pos, pos.data() + off, size_t(n) * sizeof(int32_t));
        CUDA_CHECK(cudaMemcpyAsync(w.ing_slot, w.h_ing_slot, size_t(n) * sizeof(int32_t), cudaMemcpyHostToDevice, w.stream));
        CUDA_CHECK(cudaMemcpyAsync(w.ing_pos, w.h_ing_pos, size_t(n) * sizeof(int32_t), cudaMemcpyHostToDevice, w.stream));
        CUDA_CHECK(cudaEventRecord(w.ing_done, w.stream));
        w.ing_pending = true;
        launch_nvfp4_linear(w.fc, fc_in, w.ctx, n, scratch, scratch_n, *w.blas, w.stream);
        launch_rmsnorm(w.ctx, w.hn, w.ctx, n, H, config_.rms_norm_eps, false, w.stream);
        for (int l = 0; l < 5; ++l) {
            auto& a = w.layer[l];
            launch_nvfp4_linear(a.kv, w.ctx, w.ctxkv, n, scratch, scratch_n, *w.blas, w.stream);
            head_rope_kernel<<<n * (w.kd / 128), 32, 0, w.stream>>>(
                w.ctxkv, w.ctxk, a.kn, 2 * w.kd, 0, w.kd / 128, n, nullptr, 0, 1, w.ing_pos);
            if (w.fp8_kv) {
                store_context_batch_fp8_kernel<<<n * (w.kd / 128), 32, 0, w.stream>>>(
                    w.ctxk, w.ctxkv, reinterpret_cast<uint8_t*>(w.ring), w.ing_slot, w.ing_pos, l, n, w.kd / 128);
            } else {
                const size_t count = size_t(n) * (w.kd / 8);
                store_context_batch_kernel<<<(count + 255) / 256, 256, 0, w.stream>>>(
                    w.ctxk, w.ctxkv, w.ring, w.ing_slot, w.ing_pos, l, n, w.kd);
            }
        }
        off += size_t(n);
    }
    if (total) {
        CUDA_CHECK_LAUNCH();
    }
    for (const auto& x : items) w.ctx_len[x.slot] = x.start_pos + x.count;
}

void DFlash2Worker::draft_batch(const std::vector<DFlash2DraftRequest>& reqs, const Nvfp4Matrix& embed,
                                const Nvfp4Matrix& lm, bf16* scratch, size_t scratch_n, DualGpuComm* comm,
                                std::vector<DFlash2DraftResult>& results) {
    if (!impl_) throw std::runtime_error("DFlash2Worker: not initialized");
    auto& w = *impl_;
    const int B = int(reqs.size());
    if (B > w.max_batch) throw std::invalid_argument("DFlash2Worker: batch too large");
    if (embed.K != H || embed.N != config_.vocab_size || lm.K != H || lm.N != w.lv || (w.tp == 2 && !comm))
        throw std::invalid_argument("DFlash2Worker: invalid target matrices or communicator");
    for (const auto& r : reqs) {
        if (r.slot < 0 || r.slot >= w.max_batch || r.anchor_id < 0 || r.anchor_id >= config_.vocab_size ||
            r.start_pos < 0 || r.start_pos > INT_MAX - 15 || r.ctx_len < 0 || r.ctx_len > w.ctx_len[r.slot] ||
            r.n_draft < 0 || r.n_draft > 15)
            throw std::invalid_argument("DFlash2Worker: invalid request");
    }
    results.assign(B, {});
    if (!B) return;
    if (B > 1 && (!scratch || scratch_n < size_t(16) * std::max(H, w.li)))
        throw std::invalid_argument("DFlash2Worker: insufficient draft dequant scratch");
    CUDA_CHECK(cudaSetDevice(w.dev));
    if (w.blas->stream != w.stream) {
        w.blas->stream = w.stream;
        CUBLAS_CHECK(cublasSetStream(w.blas->handle, w.stream));
    }
    int max_req_nd = 1;
    for (const auto& r : reqs) max_req_nd = std::max(max_req_nd, r.n_draft);
    // Quantized slot stride: only rows 1..stride_s of each block feed lm_head/top64/selector.
    const int stride_s = (max_req_nd <= 3) ? 3 : (max_req_nd <= 7 ? 7 : 15);
    static const bool short_block_disabled = []() {
        const char* v = std::getenv("NVBLINK_DISABLE_DFLASH_SHORT_BLOCK");
        return v != nullptr && v[0] == '1';
    }();
    // Width-specific block: anchor + stride_s proposal slots. The FP8-KV (sm_120) kernels keep the 8-row minimum;
    // the FP16-KV path (INT4 / pre-Blackwell) runs exactly stride_s + 1 rows (4, 8 or 16) per request.
    const int block_n = short_block_disabled ? 16 : (w.fp8_kv ? (stride_s <= 7 ? 8 : 16) : stride_s + 1);
    const int N = B * block_n, S = B * stride_s, qh = w.qd / 128, kh = w.kd / 128;
    const int splits = B == 1 ? 8 : B <= 8 ? 4 : B <= 16 ? 2 : 1;
    const bool screened = w.screen_on && lm.N == w.lv && lm.K == H && int4_screen_supported(lm) && scratch &&
                          scratch_n >= (size_t(1) << 22);
    std::memcpy(w.h_req, reqs.data(), sizeof(DFlash2DraftRequest) * B);
    CUDA_CHECK(cudaMemcpyAsync(w.req, w.h_req, sizeof(DFlash2DraftRequest) * B, cudaMemcpyHostToDevice, w.stream));

    // Fused pre-amax: when cuBLASLt NVFP4 can take (mat, M), the producer kernel accumulates the
    // activation amax into the GEMM scratch metadata word, replacing the separate amax kernel.
    auto amax_for = [&](const Nvfp4Matrix& mat, int M) -> uint32_t* {
        if (!nvfp4_can_cublaslt_preamax(mat, M, scratch_n)) return nullptr;
        uint32_t* p = nvfp4_cublaslt_amax_ptr(scratch, M, mat.K);
        CUDA_CHECK(cudaMemsetAsync(p, 0, sizeof(uint32_t), w.stream));
        return p;
    };
    auto linear = [&](const Nvfp4Matrix& mat, const bf16* x, bf16* y, int M, const uint32_t* amax) {
        if (amax) launch_cublaslt_nvfp4_preamax(mat, x, y, M, scratch, scratch_n, *w.blas, w.stream);
        else launch_nvfp4_linear(mat, x, y, M, scratch, scratch_n, *w.blas, w.stream);
    };

    auto draft_body = [&]() {
        CUDA_CHECK(cudaMemsetAsync(w.d_out, 0, sizeof(DFlash2DraftResult) * B, w.stream));
        make_ids_kernel<<<(N + 255) / 256, 256, 0, w.stream>>>(w.req, w.ids, N, block_n);
        launch_nvfp4_embed(embed, w.ids, w.x, N, false, config_.rms_norm_eps, w.stream);
        CUDA_CHECK(cudaMemcpyAsync(w.res, w.x, size_t(N) * H * sizeof(bf16), cudaMemcpyDeviceToDevice, w.stream));
        for (int l = 0; l < 5; ++l) {
            auto& a = w.layer[l];
            const size_t nh = size_t(N) * H;
            if (l) add_norm_kernel<<<N, 256, 0, w.stream>>>(w.x, w.res, a.in, w.x, H, config_.rms_norm_eps);
            else launch_rmsnorm(w.res, a.in, w.x, N, H, config_.rms_norm_eps, false, w.stream);
            if (w.conv_i4) launch_int4_linear(a.akq, w.x, w.delta, N, scratch, scratch_n, *w.blas, w.stream);
            else w.blas->gemm_bf16_nt(N, DELTA, H, w.x, H, a.ak, H, w.delta, DELTA);
            uint32_t* amax_qkv = amax_for(a.qkv, N);
            conv_kernel<<<(nh / 8 + 255) / 256, 256, 0, w.stream>>>(
                w.x, w.tmp, a.ab, w.delta, 0, N, block_n, amax_qkv);
            linear(a.qkv, w.tmp, w.qkv, N, amax_qkv);
            if (w.fp8_kv) {
                dflash2_qkv_prep_fp8_kernel<<<dim3(N, qh + 2 * kh), 32, 0, w.stream>>>(
                    w.qkv, w.q8, w.bk8, w.bv8, a.qn, a.kn, w.req, qh, kh, block_n);
                dflash2_attn_tc_fp8_kernel<<<dim3(B, kh, splits), 128, 0, w.stream>>>(
                    w.q8, w.bk8, w.bv8, reinterpret_cast<const uint8_t*>(w.ring), w.att, w.req, l, qh, kh,
                    splits, w.attn_scratch, block_n);
            } else {
                dflash2_qkv_prep_kernel<<<dim3(N, qh + 2 * kh), 32, 0, w.stream>>>(
                    w.qkv, w.q, w.bk, w.bv, a.qn, a.kn, w.req, qh, kh, block_n);
                dflash2_attn_tc_kernel<<<dim3(B, kh, splits), 128, 0, w.stream>>>(
                    w.q, w.bk, w.bv, w.ring, w.att, w.req, l, qh, kh, splits, w.attn_scratch, block_n);
            }
            if (splits > 1) {
                dflash2_attn_merge_kernel<<<dim3(B * block_n, qh), 32, 0, w.stream>>>(
                    w.attn_scratch, w.att, qh, splits);
            }
            launch_nvfp4_linear(a.o, w.att, w.tmp, N, scratch, scratch_n, *w.blas, w.stream);
            if (w.tp == 2) launch_allreduce_bf16_2gpu(*comm, w.rank, w.tmp, w.tmp, int(nh), w.stream);
            conv_kernel<<<(nh / 8 + 255) / 256, 256, 0, w.stream>>>(w.tmp, w.x, a.ab, w.delta, 1, N, block_n);
            add_norm_kernel<<<N, 256, 0, w.stream>>>(w.x, w.res, a.post, w.x, H, config_.rms_norm_eps);
            if (w.conv_i4) launch_int4_linear(a.mkq, w.x, w.delta, N, scratch, scratch_n, *w.blas, w.stream);
            else w.blas->gemm_bf16_nt(N, DELTA, H, w.x, H, a.mk, H, w.delta, DELTA);
            uint32_t* amax_gu = amax_for(a.gu, N);
            conv_kernel<<<(nh / 8 + 255) / 256, 256, 0, w.stream>>>(
                w.x, w.tmp, a.mb, w.delta, 0, N, block_n, amax_gu);
            linear(a.gu, w.tmp, w.gu, N, amax_gu);
            const size_t swiglu_items = w.li % 8 == 0 ? size_t(N) * (w.li / 8) : size_t(N) * w.li;
            uint32_t* amax_down = amax_for(a.down, N);
            draft_swiglu_kernel<<<(swiglu_items + 255) / 256, 256, 0, w.stream>>>(
                w.gu, w.mid, N, w.li, amax_down);
            linear(a.down, w.mid, w.tmp, N, amax_down);
            if (w.tp == 2) launch_allreduce_bf16_2gpu(*comm, w.rank, w.tmp, w.tmp, int(nh), w.stream);
            conv_kernel<<<(nh / 8 + 255) / 256, 256, 0, w.stream>>>(w.tmp, w.x, a.mb, w.delta, 1, N, block_n);
        }
        add_norm_kernel<<<N, 256, 0, w.stream>>>(w.x, w.res, w.fn, w.x, H, config_.rms_norm_eps);
        const size_t extract_items = size_t(S) * (H / 8);
        extract_kernel<<<(extract_items + 255) / 256, 256, 0, w.stream>>>(
            w.x, w.slots, S, stride_s, block_n);
        if (screened) {
            // slots @ basis^T -> [S, 768]; low @ screen^T -> [S, lv] scores; candidates -> exact INT4 logits -> top-16
            launch_int4_linear(w.basis, w.slots, w.low, S, scratch, scratch_n, *w.blas, w.stream);
            launch_int4_linear(w.screen, w.low, w.logits, S, scratch, scratch_n, *w.blas, w.stream);
            launch_int4_screen_head(lm, w.slots, w.logits, S, w.vstart, w.want, w.scr, w.localvals, w.localids, w.stream);
        } else {
            launch_nvfp4_linear(lm, w.slots, w.logits, S, scratch, scratch_n, *w.blas, w.stream);
            top64_kernel<<<S, 512, 0, w.stream>>>(w.logits, w.localvals, w.localids, w.lv, w.vstart);
        }
        const float* vals = w.localvals;
        const int32_t* ids = w.localids;
        if (w.tp == 2) {
            launch_top16_reduce_rank0_2gpu(*comm, w.rank, w.localvals, w.localids, w.globalvals, w.globalids, S, w.stream);
            vals = w.globalvals;
            ids = w.globalids;
        }
        if (screened && w.audit) {
            // Audit: the same step through the full-vocabulary head (same slots), compared per rank (local top-16)
            // and, after the same exchange, for the merged global top-16 on rank 0.
            launch_nvfp4_linear(lm, w.slots, w.logits, S, scratch, scratch_n, *w.blas, w.stream);
            top64_kernel<<<S, 512, 0, w.stream>>>(w.logits, w.aud_vals, w.aud_ids, w.lv, w.vstart);
            screen_audit_kernel<<<S, 16, 0, w.stream>>>(w.localvals, w.localids, w.aud_vals, w.aud_ids, w.aud_cnt);
            if (w.tp == 2) {
                launch_top16_reduce_rank0_2gpu(*comm, w.rank, w.aud_vals, w.aud_ids, w.aud_gvals, w.aud_gids, S, w.stream);
                if (w.rank == 0)
                    screen_audit_kernel<<<S, 16, 0, w.stream>>>(w.globalvals, w.globalids, w.aud_gvals, w.aud_gids, w.aud_cnt + 8);
            }
        }
        if (w.tp == 1 || w.rank == 0) {
            w.blas->gemm_bf16_nt(S, 256, H, w.slots, H, w.hp, H, w.hproj, 256);
            selector_kernel<<<B, 256, 0, w.stream>>>(w.hproj, w.pred, w.succ, vals, ids, w.req, w.d_out, stride_s);
        }
    };

    const bool graphs_enabled = std::getenv("NVBLINK_DISABLE_DRAFT_GRAPHS") == nullptr && !(screened && w.audit);
    if (graphs_enabled) {
        const DraftGraphKey key{B, stride_s, block_n, embed.weight, lm.weight, scratch, comm, scratch_n};
        auto& entry = w.graphs[key];
        ++entry.hits;
        if (entry.exec) {
            CUDA_CHECK(cudaGraphLaunch(entry.exec, w.stream));
        } else if (entry.hits >= 2 && w.graphs.size() <= 256) {
            const bool prev_tune = w.blas->enable_autotune;
            w.blas->enable_autotune = false;
            cudaGraph_t graph = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(w.stream, cudaStreamCaptureModeThreadLocal));
            draft_body();
            CUDA_CHECK(cudaStreamEndCapture(w.stream, &graph));
            w.blas->enable_autotune = prev_tune;
            CUDA_CHECK(cudaGraphInstantiate(&entry.exec, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(graph));
            CUDA_CHECK(cudaGraphLaunch(entry.exec, w.stream));
        } else {
            draft_body();
        }
    } else {
        draft_body();
    }
    CUDA_CHECK_LAUNCH();
    if (w.tp == 1 || w.rank == 0)
        CUDA_CHECK(cudaMemcpyAsync(w.h_out, w.d_out, sizeof(DFlash2DraftResult) * B, cudaMemcpyDeviceToHost, w.stream));
    CUDA_CHECK(cudaStreamSynchronize(w.stream));
    if (w.tp == 1 || w.rank == 0)
        std::memcpy(results.data(), w.h_out, sizeof(DFlash2DraftResult) * B);
    if (screened && w.audit && (++w.aud_calls % 200) == 0) w.print_audit("running");
}
} // namespace nvb
