#include "dflash2.hpp"

#include <stdexcept>
#include <climits>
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

__global__ void draft_swiglu_kernel(const bf16* x, bf16* y, int rows, int width) {
    if (width % 8 == 0) {
        const int vectors = width / 8;
        const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= size_t(rows) * vectors) return;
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
        }
        reinterpret_cast<uint4*>(y + size_t(row) * width)[v] = gate_v;
    } else {
        const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= size_t(rows) * width) return;
        const size_t row = i / width, col = i % width;
        const float gate = __bfloat162float(x[row * 2 * width + col]);
        const float activation = __bfloat162float(__float2bfloat16_rn(gate / (1.0f + expf(-gate))));
        y[i] = __float2bfloat16_rn(activation * __bfloat162float(x[row * 2 * width + width + col]));
    }
}

__global__ void conv_kernel(const bf16* x, bf16* y, const bf16* base, const bf16* delta,
                            int side, int rows) {
    constexpr int vectors = H / 8;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(rows) * vectors) return;
    const int row = int(i / vectors), v = int(i % vectors), c = v * 8, g = c / 16;
    uint4 xv = reinterpret_cast<const uint4*>(x + size_t(row) * H)[v];
    uint4 prev;
    if (row % 16) prev = reinterpret_cast<const uint4*>(x + size_t(row - 1) * H)[v];
    uint4 av = reinterpret_cast<const uint4*>(base + (side * 2) * H)[v];
    uint4 bv;
    if (row % 16) bv = reinterpret_cast<const uint4*>(base + (side * 2 + 1) * H)[v];
    const bf16* xs = reinterpret_cast<const bf16*>(&xv);
    const bf16* ps = reinterpret_cast<const bf16*>(&prev);
    const bf16* as = reinterpret_cast<const bf16*>(&av);
    const bf16* bs = reinterpret_cast<const bf16*>(&bv);
    const float da = __bfloat162float(delta[size_t(row) * DELTA + side * 2 * GROUPS + g]);
    float db = 0.0f;
    if (row % 16)
        db = __bfloat162float(delta[size_t(row) * DELTA + side * 2 * GROUPS + GROUPS + g]);
    bf16* out = reinterpret_cast<bf16*>(&xv);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float a = __bfloat162float(as[j]) + da;
        float value = a * __bfloat162float(xs[j]);
        if (row % 16) value += (__bfloat162float(bs[j]) + db) * __bfloat162float(ps[j]);
        out[j] = __float2bfloat16_rn(value);
    }
    reinterpret_cast<uint4*>(y + size_t(row) * H)[v] = xv;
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
                                        const DFlash2DraftRequest* req, int qh, int kh) {
    const int row = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    const int qd = qh * 128, kd = kh * 128;
    const bf16* src_row = qkv + size_t(row) * (qd + 2 * kd);
    if (h < qh + kh) {
        const bool is_q = h < qh;
        const int head = is_q ? h : h - qh;
        const bf16* src = src_row + (is_q ? head * 128 : qd + head * 128);
        float x[4];
        const float position = float(req[row / 16].start_pos + row % 16);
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
    int splits, float* scratch) {
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int gid = lane / 4, tg = lane % 4;
    const int b = blockIdx.x, kvh = blockIdx.y, sp = blockIdx.z;
    const int kd = kh * 128, qd = qh * 128;
    const int ctx_len = req[b].ctx_len;
    const int slot = req[b].slot;
    const int nctx = min(ctx_len, WINDOW);
    const int start = ctx_len - nctx;
    const int count = nctx + 16;
    const int lo = count * sp / splits;
    const int hi = count * (sp + 1) / splits;
    const size_t ring_base = ((size_t(slot) * 5 + layer) * 2) * RING * kd + kvh * 128;
    const __half* ring_k = ring + ring_base;
    const __half* ring_v = ring_k + size_t(RING) * kd;
    const __half* block_k = bk + (size_t(b) * 16) * kd + kvh * 128;
    const __half* block_v = bv + (size_t(b) * 16) * kd + kvh * 128;

    __shared__ __half sq[4][16][128];
    __shared__ __half sk[kDfTileBK][128];
    __shared__ __half sv[kDfTileBK][128];
    for (int i = tid; i < 4 * 16 * 16; i += 128) {
        const int w = i / 256, row = (i / 16) % 16, c = (i % 16) * 8;
        const uint4 x = *reinterpret_cast<const uint4*>(
            q + ((size_t(b) * 16 + row) * qh + kvh * 4 + w) * 128 + c);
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
        const int h = kvh * 4 + warp;
        const int ix = row * 2;
        if (splits == 1) {
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    out[(size_t(b) * 16 + r) * qd + h * 128 + d * 8 + tg * 2 + j] =
                        __float2bfloat16_rn(l[row] > 0.0f ? o[d][ix + j] / l[row] : 0.0f);
                }
            }
        } else {
            float* dst = scratch + (((size_t(b) * 16 + r) * qh + h) * splits + sp) * 130;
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

__global__ void make_ids_kernel(const DFlash2DraftRequest* r, int32_t* ids, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) ids[i] = (i % 16) ? 201818 : r[i / 16].anchor_id;
}

__global__ void extract_kernel(const bf16* x, bf16* y, int rows, int stride_s) {
    constexpr int vectors = H / 8;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(rows) * vectors) return;
    const int r = int(i / vectors), v = int(i % vectors);
    reinterpret_cast<uint4*>(y + size_t(r) * H)[v] =
        reinterpret_cast<const uint4*>(x + size_t(r / stride_s * 16 + r % stride_s + 1) * H)[v];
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
    if (req[b].use_tree && req[b].temperature > 0.0f) {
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
                    const float scaled = tot / req[b].temperature;
                    float mx = scaled;
                    #pragma unroll
                    for (int d = 8; d > 0; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffu, mx, d));
                    const float ex = expf(scaled - mx);
                    float z = ex;
                    #pragma unroll
                    for (int d = 8; d > 0; d >>= 1) z += __shfl_xor_sync(0xffffu, z, d);
                    const int cid = ids[row * 64 + c];
                    const double q = double(ex / z);
                    const uint64_t pos = uint64_t(req[b].start_pos + exp_depth + 1);
                    const bool valid = (cid >= 0 && q > 1e-8);
                    const double a = valid ? double(req[b].ze_beta) * log(rng_u01(req[b].seed, pos, uint64_t(cid) + 1ULL)) / q : -1e300;
                    double amax = a;
                    #pragma unroll
                    for (int d = 8; d > 0; d >>= 1) amax = fmax(amax, __shfl_xor_sync(0xffffu, amax, d));
                    const double phi = valid ? exp(a - amax) : 0.0;
                    double z_phi = phi;
                    #pragma unroll
                    for (int d = 8; d > 0; d >>= 1) z_phi += __shfl_xor_sync(0xffffu, z_phi, d);
                    const int base_f = f_count;
                    const int f = base_f + c;
                    if (f < 256) {
                        if (valid && z_phi > 0.0) {
                            const double log_z = amax + log(z_phi);
                            f_score[f] = float(double(t_logp[parent]) + a - log_z);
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

struct DraftGraphKey {
    int b;
    int stride_s;
    const void* embed_weight;
    const void* lm_weight;
    const bf16* scratch;
    const DualGpuComm* comm;
    size_t scratch_n;
    bool operator<(const DraftGraphKey& other) const {
        return std::tie(b, stride_s, embed_weight, lm_weight, scratch, comm, scratch_n) <
               std::tie(other.b, other.stride_s, other.embed_weight, other.lm_weight, other.scratch, other.comm, other.scratch_n);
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
        bf16 *ab = nullptr, *ak = nullptr, *mb = nullptr, *mk = nullptr;
        Nvfp4Matrix qkv, kv, o, gu, down;
    };
    DeviceArena arena;
    int dev = 0, max_batch = 0, tp = 0, rank = 0, qd = 0, kd = 0, li = 0, vstart = 0, lv = 0;
    cudaStream_t stream = nullptr;
    CublasLtRunner* blas = nullptr;
    Nvfp4Matrix fc;
    Layer layer[5];
    bf16 *hn = nullptr, *fn = nullptr, *hp = nullptr, *pred = nullptr, *succ = nullptr;
    __half *ring = nullptr, *bk = nullptr, *bv = nullptr, *q = nullptr;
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
    std::map<DraftGraphKey, DraftGraphEntry> graphs;
    std::vector<int> ctx_len;
};

namespace {
struct Part { std::string p; int first, count; };
struct Layout {
    DeviceArena* a;
    size_t n = 0;
    bool loading;
    const ShardedSafetensors* st;
    bool swizzle_nvfp4;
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
    if (w.h_req) cudaFreeHost(w.h_req);
    if (w.h_out) cudaFreeHost(w.h_out);
    w.h_req = nullptr;
    w.h_out = nullptr;
    w.arena.destroy();
    delete impl_;
    impl_ = nullptr;
}

void DFlash2Worker::init(const std::string& dir, const GlimmerConfig& target, const RankShard& shard,
                         int dev, int max_batch, cudaStream_t stream, CublasLtRunner* blas, bool verbose) {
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
        int cc_major = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev));
        const bool swizzle_nvfp4 = (cc_major >= 12);
        ShardedSafetensors st(dir);
        auto layout = [&](bool load) {
            Layout a{&w.arena, 0, load, &st, swizzle_nvfp4};
            w.fc = a.matrix({{"fc", 0, H}}, 5 * H, 0, 5 * H);
            w.hn = a.tensor("hidden_norm.weight", H);
            w.fn = a.tensor("norm.weight", H);
            w.hp = a.tensor("candidate_selector.hidden_projection.weight", size_t(256) * H);
            w.pred = a.tensor("candidate_selector.predecessor_codebook", size_t(config_.vocab_size) * 256);
            w.succ = a.tensor("candidate_selector.successor_codebook", size_t(config_.vocab_size) * 256);
            for (int i = 0; i < 5; ++i) {
                auto& l = w.layer[i];
                const std::string p = "layers." + std::to_string(i) + ".";
                l.in = a.tensor(p + "input_layernorm.weight", H);
                l.post = a.tensor(p + "post_attention_layernorm.weight", H);
                l.qn = a.tensor(p + "self_attn.q_norm.weight", 128);
                l.kn = a.tensor(p + "self_attn.k_norm.weight", 128);
                l.ab = a.tensor(p + "attention_conv.base_kernel", 4 * H);
                l.ak = a.tensor(p + "attention_conv.kernel_projection.weight", size_t(DELTA) * H);
                l.mb = a.tensor(p + "mlp_conv.base_kernel", 4 * H);
                l.mk = a.tensor(p + "mlp_conv.kernel_projection.weight", size_t(DELTA) * H);
                std::string x = p + "self_attn.";
                const int q0 = w.rank * w.qd, k0 = w.rank * w.kd;
                l.qkv = a.matrix({{x + "q_proj", q0, w.qd}, {x + "k_proj", k0, w.kd}, {x + "v_proj", k0, w.kd}}, H, 0, H);
                l.kv = l.qkv;
                l.kv.N = 2 * w.kd;
                l.kv.num_segments = 2;
                l.kv.seg_ends[0] = w.kd;
                l.kv.seg_ends[1] = 2 * w.kd;
                l.kv.seg_scale2[0] = l.qkv.seg_scale2[1];
                l.kv.seg_scale2[1] = l.qkv.seg_scale2[2];
                if (load) {
                    l.kv.weight = l.qkv.weight + size_t(w.qd) * H / 2;
                    const bool is_int4 = l.qkv.quant == WeightQuant::INT4_G256;
                    l.kv.scale = l.qkv.scale + size_t(w.qd) * H / (is_int4 ? 256 : 16) * (is_int4 ? 2 : 1);
                    if (l.kv.offset) l.kv.offset = l.qkv.offset + size_t(w.qd) * H / 256;
                }
                if (l.qkv.scale_swizzled && (w.qd % 128 == 0)) {
                    const size_t k_tiles = ((size_t(H) / 16) + 3) / 4;
                    l.kv.scale_swizzled = l.qkv.scale_swizzled + (size_t(w.qd) / 128) * k_tiles * 512;
                } else {
                    l.kv.scale_swizzled = nullptr;
                }
                l.o = a.matrix({{x + "o_proj", 0, H}}, 4096, q0, w.qd);
                x = p + "mlp.";
                l.gu = a.matrix({{x + "gate_proj", shard.inter_start, w.li}, {x + "up_proj", shard.inter_start, w.li}}, H, 0, H);
                l.down = a.matrix({{x + "down_proj", 0, H}}, config_.intermediate_size, shard.inter_start, w.li);
            }
            const size_t n = size_t(max_batch) * 16, nr = size_t(max_batch) * 15;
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
            w.q = a.alloc<__half>(n * w.qd);
            w.bk = a.alloc<__half>(n * w.kd);
            w.bv = a.alloc<__half>(n * w.kd);
            w.att = a.alloc<bf16>(n * w.qd);
            w.attn_scratch = a.alloc<float>(size_t(std::max(8, max_batch)) * 16 * (w.qd / 128) * 130);
            w.gu = a.alloc<bf16>(n * 2 * w.li);
            w.mid = a.alloc<bf16>(n * w.li);
            w.slots = a.alloc<bf16>(nr * H);
            w.logits = a.alloc<bf16>(nr * w.lv);
            w.hproj = a.alloc<bf16>(nr * 256);
            w.ids = a.alloc<int32_t>(n);
            w.req = a.alloc<DFlash2DraftRequest>(max_batch);
            w.d_out = a.alloc<DFlash2DraftResult>(max_batch);
            w.localids = a.alloc<int32_t>(nr * 64);
            w.globalids = a.alloc<int32_t>(nr * 64);
            w.localvals = a.alloc<float>(nr * 64);
            w.globalvals = a.alloc<float>(nr * 64);
            return a.n;
        };
        const size_t bytes = layout(false);
        w.arena.init(dev, bytes);
        layout(true);
        CUDA_CHECK(cudaDeviceSynchronize());
        w.arena.offset = bytes;
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&w.h_req), sizeof(DFlash2DraftRequest) * max_batch,
                                 cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&w.h_out), sizeof(DFlash2DraftResult) * max_batch,
                                 cudaHostAllocPortable));
        if (verbose) std::fprintf(stderr, "[dflash2] rank %d dev %d allocated %zu bytes\n", w.rank, w.dev, bytes);
    } catch (...) {
        destroy();
        throw;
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
            const size_t count = size_t(n) * (w.kd / 8);
            store_context_kernel<<<(count + 255) / 256, 256, 0, w.stream>>>(
                w.ctxk, w.ctxkv, w.ring, slot, l, pos, n, w.kd);
        }
        CUDA_CHECK_LAUNCH();
    }
    w.ctx_len[slot] = start + T;
}

__half* DFlash2Worker::ring_ptr() const { return impl_ ? impl_->ring : nullptr; }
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
    if (total > WINDOW) {
        for (const auto& x : items)
            ingest_context(x.slot, feats + size_t(x.src_row_offset) * 5 * H, x.start_pos, x.count, scratch, scratch_n);
        return;
    }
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
    for (size_t off = 0; off < total; off += 256) {
        const int n = int(std::min(size_t(256), total - off));
        bool contiguous = true;
        for (int k = 1; k < n; ++k) contiguous &= src[off + k] == src[off] + k;
        const bf16* fc_in = feats + size_t(src[off]) * 5 * H;
        if (!contiguous) {
            CUDA_CHECK(cudaMemcpyAsync(w.ing_src, src.data() + off, n * sizeof(int32_t), cudaMemcpyHostToDevice, w.stream));
            gather_capture_feats_kernel<<<n, 256, 0, w.stream>>>(feats, w.ing_feats, w.ing_src);
            fc_in = w.ing_feats;
        }
        CUDA_CHECK(cudaMemcpyAsync(w.ing_slot, slots.data() + off, n * sizeof(int32_t), cudaMemcpyHostToDevice, w.stream));
        CUDA_CHECK(cudaMemcpyAsync(w.ing_pos, pos.data() + off, n * sizeof(int32_t), cudaMemcpyHostToDevice, w.stream));
        launch_nvfp4_linear(w.fc, fc_in, w.ctx, n, scratch, scratch_n, *w.blas, w.stream);
        launch_rmsnorm(w.ctx, w.hn, w.ctx, n, H, config_.rms_norm_eps, false, w.stream);
        for (int l = 0; l < 5; ++l) {
            auto& a = w.layer[l];
            launch_nvfp4_linear(a.kv, w.ctx, w.ctxkv, n, scratch, scratch_n, *w.blas, w.stream);
            head_rope_kernel<<<n * (w.kd / 128), 32, 0, w.stream>>>(
                w.ctxkv, w.ctxk, a.kn, 2 * w.kd, 0, w.kd / 128, n, nullptr, 0, 1, w.ing_pos);
            const size_t count = size_t(n) * (w.kd / 8);
            store_context_batch_kernel<<<(count + 255) / 256, 256, 0, w.stream>>>(
                w.ctxk, w.ctxkv, w.ring, w.ing_slot, w.ing_pos, l, n, w.kd);
        }
    }
    if (total) {
        CUDA_CHECK_LAUNCH();
        CUDA_CHECK(cudaStreamSynchronize(w.stream));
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
    // Quantized slot stride: only rows 1..stride_s of each 16-row block feed lm_head/top64/selector.
    const int stride_s = (max_req_nd <= 3) ? 3 : (max_req_nd <= 7 ? 7 : 15);
    const int N = B * 16, S = B * stride_s, qh = w.qd / 128, kh = w.kd / 128;
    const int splits = B == 1 ? 8 : B == 2 ? 4 : B <= 4 ? 2 : 1;
    std::memcpy(w.h_req, reqs.data(), sizeof(DFlash2DraftRequest) * B);
    CUDA_CHECK(cudaMemcpyAsync(w.req, w.h_req, sizeof(DFlash2DraftRequest) * B, cudaMemcpyHostToDevice, w.stream));

    auto draft_body = [&]() {
        CUDA_CHECK(cudaMemsetAsync(w.d_out, 0, sizeof(DFlash2DraftResult) * B, w.stream));
        make_ids_kernel<<<(N + 255) / 256, 256, 0, w.stream>>>(w.req, w.ids, N);
        launch_nvfp4_embed(embed, w.ids, w.x, N, false, config_.rms_norm_eps, w.stream);
        CUDA_CHECK(cudaMemcpyAsync(w.res, w.x, size_t(N) * H * sizeof(bf16), cudaMemcpyDeviceToDevice, w.stream));
        for (int l = 0; l < 5; ++l) {
            auto& a = w.layer[l];
            const size_t nh = size_t(N) * H;
            if (l) add_norm_kernel<<<N, 256, 0, w.stream>>>(w.x, w.res, a.in, w.x, H, config_.rms_norm_eps);
            else launch_rmsnorm(w.res, a.in, w.x, N, H, config_.rms_norm_eps, false, w.stream);
            w.blas->gemm_bf16_nt(N, DELTA, H, w.x, H, a.ak, H, w.delta, DELTA);
            conv_kernel<<<(nh / 8 + 255) / 256, 256, 0, w.stream>>>(w.x, w.tmp, a.ab, w.delta, 0, N);
            launch_nvfp4_linear(a.qkv, w.tmp, w.qkv, N, scratch, scratch_n, *w.blas, w.stream);
            dflash2_qkv_prep_kernel<<<dim3(N, qh + 2 * kh), 32, 0, w.stream>>>(
                w.qkv, w.q, w.bk, w.bv, a.qn, a.kn, w.req, qh, kh);
            dflash2_attn_tc_kernel<<<dim3(B, kh, splits), 128, 0, w.stream>>>(
                w.q, w.bk, w.bv, w.ring, w.att, w.req, l, qh, kh, splits, w.attn_scratch);
            if (splits > 1) {
                dflash2_attn_merge_kernel<<<dim3(B * 16, qh), 32, 0, w.stream>>>(
                    w.attn_scratch, w.att, qh, splits);
            }
            launch_nvfp4_linear(a.o, w.att, w.tmp, N, scratch, scratch_n, *w.blas, w.stream);
            if (w.tp == 2) launch_allreduce_bf16_2gpu(*comm, w.rank, w.tmp, w.tmp, int(nh), w.stream);
            conv_kernel<<<(nh / 8 + 255) / 256, 256, 0, w.stream>>>(w.tmp, w.x, a.ab, w.delta, 1, N);
            add_norm_kernel<<<N, 256, 0, w.stream>>>(w.x, w.res, a.post, w.x, H, config_.rms_norm_eps);
            w.blas->gemm_bf16_nt(N, DELTA, H, w.x, H, a.mk, H, w.delta, DELTA);
            conv_kernel<<<(nh / 8 + 255) / 256, 256, 0, w.stream>>>(w.x, w.tmp, a.mb, w.delta, 0, N);
            launch_nvfp4_linear(a.gu, w.tmp, w.gu, N, scratch, scratch_n, *w.blas, w.stream);
            const size_t swiglu_items = w.li % 8 == 0 ? size_t(N) * (w.li / 8) : size_t(N) * w.li;
            draft_swiglu_kernel<<<(swiglu_items + 255) / 256, 256, 0, w.stream>>>(w.gu, w.mid, N, w.li);
            launch_nvfp4_linear(a.down, w.mid, w.tmp, N, scratch, scratch_n, *w.blas, w.stream);
            if (w.tp == 2) launch_allreduce_bf16_2gpu(*comm, w.rank, w.tmp, w.tmp, int(nh), w.stream);
            conv_kernel<<<(nh / 8 + 255) / 256, 256, 0, w.stream>>>(w.tmp, w.x, a.mb, w.delta, 1, N);
        }
        add_norm_kernel<<<N, 256, 0, w.stream>>>(w.x, w.res, w.fn, w.x, H, config_.rms_norm_eps);
        const size_t extract_items = size_t(S) * (H / 8);
        extract_kernel<<<(extract_items + 255) / 256, 256, 0, w.stream>>>(w.x, w.slots, S, stride_s);
        launch_nvfp4_linear(lm, w.slots, w.logits, S, scratch, scratch_n, *w.blas, w.stream);
        top64_kernel<<<S, 512, 0, w.stream>>>(w.logits, w.localvals, w.localids, w.lv, w.vstart);
        const float* vals = w.localvals;
        const int32_t* ids = w.localids;
        if (w.tp == 2) {
            launch_top16_reduce_rank0_2gpu(*comm, w.rank, w.localvals, w.localids, w.globalvals, w.globalids, S, w.stream);
            vals = w.globalvals;
            ids = w.globalids;
        }
        if (w.tp == 1 || w.rank == 0) {
            w.blas->gemm_bf16_nt(S, 256, H, w.slots, H, w.hp, H, w.hproj, 256);
            selector_kernel<<<B, 256, 0, w.stream>>>(w.hproj, w.pred, w.succ, vals, ids, w.req, w.d_out, stride_s);
        }
    };

    const bool graphs_enabled = std::getenv("NVBLINK_DISABLE_DRAFT_GRAPHS") == nullptr;
    if (graphs_enabled) {
        const DraftGraphKey key{B, stride_s, embed.weight, lm.weight, scratch, comm, scratch_n};
        auto& entry = w.graphs[key];
        ++entry.hits;
        if (entry.exec) {
            CUDA_CHECK(cudaGraphLaunch(entry.exec, w.stream));
        } else if (entry.hits >= 2 && w.graphs.size() <= 96) {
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
}
} // namespace nvb
