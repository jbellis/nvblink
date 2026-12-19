#include "kernels_attn.cuh"
#include "fp4_fp8_ptx.cuh"

#include <cmath>
#include <stdexcept>

namespace nvb {

namespace {

__device__ __forceinline__ size_t cache_row_base(
    const AttentionCache& c, int slot, int layer, int kv, int pos, int head, bool sliding) {
    if (sliding) {
        int ring_pos = pos % kLocalRingStride;
        return ((((size_t(slot) * kNumLocalLayers + layer) * 2 + kv) * kLocalRingStride + ring_pos)
                * c.local_kv_heads + head) * kHeadDim;
    }
    int block = c.block_table[size_t(slot) * c.max_blocks_per_slot + (pos / kGlobalBlockTokens)];
    int offset = pos % kGlobalBlockTokens;
    return ((((size_t(block) * kNumGlobalLayers + layer) * 2 + kv) * kGlobalBlockTokens + offset)
            * c.local_kv_heads + head) * kHeadDim;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, d);
    }
    return v;
}

__global__ void qk_norm_rope_kv_store_kernel(
    const bf16* __restrict__ in,
    __half* __restrict__ q_out,
    const int32_t* __restrict__ slots,
    const int32_t* __restrict__ positions,
    int qh,
    int kh,
    int layer,
    bool sliding,
    float theta,
    float eps,
    float q_scale,
    AttentionCache cache,
    SlidingChunkBuffer chunk) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int lane = threadIdx.x;
    const int qd = qh * kHeadDim;
    const int kd = kh * kHeadDim;
    const bf16* row = in + size_t(t) * (2 * qd + 2 * kd);

    const bool is_q = (h < qh);
    const int head = is_q ? h : (h - qh);
    const bf16* src = row + (is_q ? head * kHeadDim : (qd + head * kHeadDim));

    const uint2 src_vec = *reinterpret_cast<const uint2*>(src + lane * 4);
    const bf16* src4 = reinterpret_cast<const bf16*>(&src_vec);
    float x[4];
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        x[j] = __bfloat162float(src4[j]);
        sum += x[j] * x[j];
    }
    const float inv = rsqrtf(warp_sum(sum) * (1.0f / float(kHeadDim)) + eps) * (is_q ? q_scale : 1.0f);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        x[j] *= inv;
    }

    if (theta != 0.0f) {
        const float pos_f = static_cast<float>(positions[t]);
        const int partner_lane = lane ^ 16;
        const bool is_first_half = (lane < 16);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d_mod = (lane & 15) * 4 + j;
            const float other = __shfl_sync(0xffffffffu, x[j], partner_lane);
            const float inv_freq = powf(theta, -2.0f * float(d_mod) * (1.0f / float(kHeadDim)));
            float sn, cs;
            __sincosf(pos_f * inv_freq, &sn, &cs);
            x[j] = x[j] * cs + (is_first_half ? -other : other) * sn;
        }
    }

    if (is_q) {
        __half* dst = q_out + (size_t(t) * qh + head) * kHeadDim + lane * 4;
        uint2 packed;
        __half* packed4 = reinterpret_cast<__half*>(&packed);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            packed4[j] = __float2half_rn(fminf(65504.0f, fmaxf(-65504.0f, x[j])));
        }
        *reinterpret_cast<uint2*>(dst) = packed;
    } else {
        __half* dst_k = nullptr;
        __half* dst_v = nullptr;
        if (sliding && chunk.k != nullptr) {
            const size_t off = (size_t(t) * kh + head) * kHeadDim + lane * 4;
            dst_k = chunk.k + off;
            dst_v = chunk.v + off;
        } else {
            __half* pool = sliding ? cache.local_ring : cache.global_pool;
            dst_k = pool + cache_row_base(cache, slots[t], layer, 0, positions[t], head, sliding) + lane * 4;
            dst_v = pool + cache_row_base(cache, slots[t], layer, 1, positions[t], head, sliding) + lane * 4;
        }
        const bf16* v_src = row + qd + kd + head * kHeadDim + lane * 4;
        const uint2 v_vec = *reinterpret_cast<const uint2*>(v_src);
        const bf16* v4 = reinterpret_cast<const bf16*>(&v_vec);
        uint2 packed_k, packed_v;
        __half* k4 = reinterpret_cast<__half*>(&packed_k);
        __half* v_out4 = reinterpret_cast<__half*>(&packed_v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            k4[j] = __float2half_rn(fminf(65504.0f, fmaxf(-65504.0f, x[j])));
            const float vf = __bfloat162float(v4[j]);
            v_out4[j] = __float2half_rn(fminf(65504.0f, fmaxf(-65504.0f, vf)));
        }
        *reinterpret_cast<uint2*>(dst_k) = packed_k;
        *reinterpret_cast<uint2*>(dst_v) = packed_v;
    }
}

__global__ void commit_sliding_chunk_kernel(
    const __half* __restrict__ chunk_k,
    const __half* __restrict__ chunk_v,
    __half* __restrict__ local_ring,
    int slot,
    int local_layer,
    int kv_heads,
    int start_pos,
    int t_begin,
    int count) {
    // Grid: count blocks, 32 * kv_heads threads per block (each lane copies 4 halfs)
    const int idx = blockIdx.x;
    if (idx >= count) return;
    const int t = t_begin + idx;
    const int pos = start_pos + t;
    const int ring_pos = pos % kLocalRingStride;
    const int head = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (head >= kv_heads) return;

    const size_t src_off = (size_t(t) * kv_heads + head) * kHeadDim + lane * 4;
    const size_t dst_k_off = ((((size_t(slot) * kNumLocalLayers + local_layer) * 2 + 0) * kLocalRingStride + ring_pos)
                              * kv_heads + head) * kHeadDim + lane * 4;
    const size_t dst_v_off = ((((size_t(slot) * kNumLocalLayers + local_layer) * 2 + 1) * kLocalRingStride + ring_pos)
                              * kv_heads + head) * kHeadDim + lane * 4;

    *reinterpret_cast<uint2*>(local_ring + dst_k_off) = *reinterpret_cast<const uint2*>(chunk_k + src_off);
    *reinterpret_cast<uint2*>(local_ring + dst_v_off) = *reinterpret_cast<const uint2*>(chunk_v + src_off);
}

// One warp owns all 16 query heads for a token. Shared tiles are reused by
// all query warps; split ranges cover their union and each warp applies its mask.
__device__ __forceinline__ void attn_ld4(uint32_t& a,uint32_t& b,uint32_t& c,uint32_t& d,const void* p) {
 unsigned x=static_cast<unsigned>(__cvta_generic_to_shared(p));
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];":"=r"(a),"=r"(b),"=r"(c),"=r"(d):"r"(x));
}
__device__ __forceinline__ void attn_ld4t(uint32_t& a,uint32_t& b,uint32_t& c,uint32_t& d,const void* p) {
 unsigned x=static_cast<unsigned>(__cvta_generic_to_shared(p));
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];":"=r"(a),"=r"(b),"=r"(c),"=r"(d):"r"(x));
}
constexpr int kTileBK = 32;
constexpr float kScaleLog2e = 0.08838834764831845f * 1.4426950408889634f;

__device__ __forceinline__ int swiz_col(int row, int c) {
    return ((c >> 3) ^ (row & 7)) << 3;
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src, int src_bytes) {
    if (src_bytes == 0) {
        *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0, 0, 0, 0);
        return;
    }
    unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(gmem_src), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template<int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

template<int BQ>
__device__ __forceinline__ void attn_barrier() {
    if constexpr (BQ == 1) {
        __syncwarp();
    } else {
        __syncthreads();
    }
}

template<int BQ, bool SLIDING, bool IS_V>
__device__ __forceinline__ void attn_load_half_plane(
    __half dst[kTileBK][kHeadDim],
    int base,
    int hi,
    int slot,
    int kh,
    int layer,
    AttentionCache cache,
    SlidingChunkBuffer chunk) {
    const int tid = threadIdx.x;
    if constexpr (!SLIDING) {
        const int blk = cache.block_table[size_t(slot) * cache.max_blocks_per_slot + (base >> 5)];
        const size_t block_base = (((size_t(blk) * kNumGlobalLayers + layer) * 2 + (IS_V ? 1 : 0))
                                   * kGlobalBlockTokens) * cache.local_kv_heads * kHeadDim + kh * kHeadDim;
        const __half* src = cache.global_pool + block_base;
        for (int i = tid; i < kTileBK * (kHeadDim / 8); i += BQ * 32) {
            const int row = i / (kHeadDim / 8);
            const int c = (i % (kHeadDim / 8)) * 8;
            const int row_off = row * cache.local_kv_heads * kHeadDim + c;
            cp_async_cg_16(&dst[row][swiz_col(row, c)], src + row_off, base + row < hi ? 16 : 0);
        }
    } else {
        for (int i = tid; i < kTileBK * (kHeadDim / 8); i += BQ * 32) {
            const int row = i / (kHeadDim / 8);
            const int c = (i % (kHeadDim / 8)) * 8;
            const int k = base + row;
            const __half* src = cache.local_ring;
            if (k < hi) {
                if (chunk.k != nullptr && k >= chunk.start_pos) {
                    const size_t off = (size_t(k - chunk.start_pos) * cache.local_kv_heads + kh) * kHeadDim + c;
                    src = (IS_V ? chunk.v : chunk.k) + off;
                } else {
                    src = cache.local_ring + cache_row_base(cache, slot, layer, IS_V ? 1 : 0, k, kh, true) + c;
                }
            }
            cp_async_cg_16(&dst[row][swiz_col(row, c)], src, k < hi ? 16 : 0);
        }
    }
}

template<int BQ, bool SLIDING>
__global__ void __maxnreg__(128) attn_tensor(
    const __half* q,
    bf16* out,
    const int32_t* slots,
    const int32_t* positions,
    int T,
    int qh,
    int layer,
    bool sliding,
    AttentionCache cache,
    SlidingChunkBuffer chunk,
    int splits,
    float* scratch) {
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int gid = lane / 4;
    const int tg = lane % 4;
    const int first_t = blockIdx.x * BQ;
    const int last_t = min(first_t + BQ, T) - 1;
    const int t = first_t + warp;
    const int kh = blockIdx.y;
    const int sp = blockIdx.z;
    const int slot = slots[first_t];
    const int p = t < T ? positions[t] : positions[last_t];
    const int begin = SLIDING ? max(0, positions[first_t] - kSlidingWindow + 1) : 0;
    const int end = positions[last_t] + 1;
    int lo, hi;
    if constexpr (SLIDING) {
        const int n = max(0, end - begin);
        lo = begin + int((long long)n * sp / splits);
        hi = begin + int((long long)n * (sp + 1) / splits);
    } else {
        const int num_tiles = (end + kTileBK - 1) / kTileBK;
        const int lo_tile = int((long long)num_tiles * sp / splits);
        const int hi_tile = int((long long)num_tiles * (sp + 1) / splits);
        lo = lo_tile * kTileBK;
        hi = min(end, hi_tile * kTileBK);
    }

    __shared__ __half sq[BQ][16][128];
    __shared__ __half sk[kTileBK][128];
    __shared__ __half sv[kTileBK][128];
    for (int i = tid; i < BQ * 16 * 16; i += BQ * 32) {
        const int w = i / 256;
        const int h = (i / 16) % 16;
        const int c = (i % 16) * 8;
        uint4 x = make_uint4(0, 0, 0, 0);
        if (first_t + w < T) {
            x = *reinterpret_cast<const uint4*>(q + (size_t(first_t + w) * qh + kh * 16 + h) * 128 + c);
        }
        *reinterpret_cast<uint4*>(&sq[w][h][swiz_col(h, c)]) = x;
    }

    float o[16][4] = {};
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};
    if (lo < hi) {
        attn_load_half_plane<BQ, SLIDING, false>(sk, lo, hi, slot, kh, layer, cache, chunk);
        cp_async_commit();
    }
    for (int base = lo; base < hi; base += kTileBK) {
        attn_load_half_plane<BQ, SLIDING, true>(sv, base, hi, slot, kh, layer, cache, chunk);
        cp_async_commit();
        cp_async_wait<1>();
        attn_barrier<BQ>();

        float s[4][4] = {};
        #pragma unroll 1
        for (int d = 0; d < 128; d += 16) {
            uint32_t a0, a1, a2, a3;
            const int qrow = lane & 15;
            attn_ld4(a0, a1, a2, a3, &sq[warp][qrow][swiz_col(qrow, d + (lane >> 4) * 8)]);
            uint32_t b0, b1, b2, b3;
            const int krow0 = (lane >> 4) * 8 + (lane & 7);
            const int kc = d + ((lane >> 3) & 1) * 8;
            attn_ld4(b0, b1, b2, b3, &sk[krow0][swiz_col(krow0, kc)]);
            mma_f16_m16n8k16(s[0][0], s[0][1], s[0][2], s[0][3], a0, a1, a2, a3, b0, b1,
                             s[0][0], s[0][1], s[0][2], s[0][3]);
            mma_f16_m16n8k16(s[1][0], s[1][1], s[1][2], s[1][3], a0, a1, a2, a3, b2, b3,
                             s[1][0], s[1][1], s[1][2], s[1][3]);
            const int krow1 = 16 + krow0;
            attn_ld4(b0, b1, b2, b3, &sk[krow1][swiz_col(krow1, kc)]);
            mma_f16_m16n8k16(s[2][0], s[2][1], s[2][2], s[2][3], a0, a1, a2, a3, b0, b1,
                             s[2][0], s[2][1], s[2][2], s[2][3]);
            mma_f16_m16n8k16(s[3][0], s[3][1], s[3][2], s[3][3], a0, a1, a2, a3, b2, b3,
                             s[3][0], s[3][1], s[3][2], s[3][3]);
        }

        attn_barrier<BQ>();
        if (base + kTileBK < hi) {
            attn_load_half_plane<BQ, SLIDING, false>(sk, base + kTileBK, hi, slot, kh, layer, cache, chunk);
            cp_async_commit();
        }
        const bool full_valid = t < T && base + 31 < hi && base + 31 <= p
                                && (!SLIDING || p - base < kSlidingWindow);
        if (__builtin_expect(full_valid, true)) {
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                #pragma unroll
                for (int ix = 0; ix < 4; ++ix) s[h][ix] *= kScaleLog2e;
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
                        s[h][ix] = (t < T && key < hi && key <= p && (!SLIDING || p - key < kSlidingWindow))
                                   ? s[h][ix] * kScaleLog2e : -INFINITY;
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
            for (int h = 1; h < 4; ++h) {
                rm = fmaxf(rm, fmaxf(s[h][ix], s[h][ix + 1]));
            }
            rm = fmaxf(rm, __shfl_xor_sync(0xffffffff, rm, 1));
            rm = fmaxf(rm, __shfl_xor_sync(0xffffffff, rm, 2));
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
            ps += __shfl_xor_sync(0xffffffff, ps, 1);
            ps += __shfl_xor_sync(0xffffffff, ps, 2);
            l[row] += ps;
        }

        if (base + kTileBK < hi) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        attn_barrier<BQ>();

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
                attn_ld4t(b0, b1, b2, b3, &sv[vrow][swiz_col(vrow, (d + (lane >> 4)) * 8)]);
                mma_f16_m16n8k16(o[d][0], o[d][1], o[d][2], o[d][3], a0, a1, a2, a3, b0, b1,
                                 o[d][0], o[d][1], o[d][2], o[d][3]);
                mma_f16_m16n8k16(o[d + 1][0], o[d + 1][1], o[d + 1][2], o[d + 1][3], a0, a1, a2, a3, b2, b3,
                                 o[d + 1][0], o[d + 1][1], o[d + 1][2], o[d + 1][3]);
            }
        }
        attn_barrier<BQ>();
    }

    if (t < T) {
        #pragma unroll
        for (int row = 0; row < 2; ++row) {
            const int h = kh * 16 + gid + row * 8;
            const int ix = row * 2;
            if (splits == 1) {
                #pragma unroll
                for (int d = 0; d < 16; ++d) {
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        out[(size_t(t) * qh + h) * 128 + d * 8 + tg * 2 + j] =
                            __float2bfloat16_rn(l[row] > 0.0f ? o[d][ix + j] / l[row] : 0.0f);
                    }
                }
            } else {
                float* dst = scratch + ((size_t(t) * qh + h) * splits + sp) * 130;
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
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 890
constexpr int kTileBK8 = 64;

__device__ __forceinline__ int swiz8(int row, int byte_col) {
    return byte_col ^ ((row & 7) << 4);
}

__device__ __forceinline__ int swiz4(int row, int byte_col) {
    return byte_col ^ (((row >> 1) & 3) << 4);
}

__device__ __forceinline__ void mma_e4m3_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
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

__device__ __forceinline__ uint16_t f32x2_to_e4m3x2(float a, float b) {
    uint16_t out = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(b), "f"(a));
#endif
    return out;
}

__device__ __forceinline__ uint32_t pack_e4m3_4(float a, float b, float c, float d) {
    return uint32_t(f32x2_to_e4m3x2(a, b)) | (uint32_t(f32x2_to_e4m3x2(c, d)) << 16);
}

__device__ __forceinline__ const uint8_t* global_fp8_plane(
    const AttentionCache& cache, int block, int layer, int kv, int kh) {
    return reinterpret_cast<const uint8_t*>(cache.global_pool)
         + size_t(block) * global_block_bytes_fp8(cache.local_kv_heads)
         + ((size_t(layer) * 2 + kv) * cache.local_kv_heads + kh) * 4096;
}

__device__ __forceinline__ const uint8_t* local_fp8_plane(
    const AttentionCache& cache, int slot, int layer, int kv, int kh) {
    return reinterpret_cast<const uint8_t*>(cache.local_ring)
         + (((size_t(slot) * kNumLocalLayers + layer) * 2 + kv) * cache.local_kv_heads + kh)
         * (size_t(kLocalRingStride) * kHeadDim);
}

__device__ __forceinline__ uint8_t* local_fp8_plane(
    __half* ring, int slot, int layer, int kv, int kh, int kh_total) {
    return reinterpret_cast<uint8_t*>(ring)
         + (((size_t(slot) * kNumLocalLayers + layer) * 2 + kv) * kh_total + kh)
         * (size_t(kLocalRingStride) * kHeadDim);
}
#endif

__global__ void qk_norm_rope_kv_store_fp8_kernel(
    const bf16* __restrict__ in,
    __half* __restrict__ q_out,
    const int32_t* __restrict__ slots,
    const int32_t* __restrict__ positions,
    int T,
    int qh,
    int kh,
    int layer,
    bool sliding,
    float theta,
    float eps,
    float q_scale,
    AttentionCache cache,
    SlidingChunkBuffer chunk) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int lane = threadIdx.x;
    const int qd = qh * kHeadDim;
    const int kd = kh * kHeadDim;
    const bf16* row = in + size_t(t) * (2 * qd + 2 * kd);

    const bool is_q = h < qh;
    const int head = is_q ? h : h - qh;
    const bf16* src = row + (is_q ? head * kHeadDim : qd + head * kHeadDim);
    const uint2 src_vec = *reinterpret_cast<const uint2*>(src + lane * 4);
    const bf16* src4 = reinterpret_cast<const bf16*>(&src_vec);
    float x[4];
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        x[j] = __bfloat162float(src4[j]);
        sum += x[j] * x[j];
    }
    const float inv = rsqrtf(warp_sum(sum) * (1.0f / float(kHeadDim)) + eps) * (is_q ? q_scale : 1.0f);
    #pragma unroll
    for (int j = 0; j < 4; ++j) x[j] *= inv;

    if (theta != 0.0f) {
        const float pos_f = static_cast<float>(positions[t]);
        const int partner_lane = lane ^ 16;
        const bool is_first_half = lane < 16;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d_mod = (lane & 15) * 4 + j;
            const float other = __shfl_sync(0xffffffffu, x[j], partner_lane);
            const float inv_freq = powf(theta, -2.0f * float(d_mod) * (1.0f / float(kHeadDim)));
            float sn, cs;
            __sincosf(pos_f * inv_freq, &sn, &cs);
            x[j] = x[j] * cs + (is_first_half ? -other : other) * sn;
        }
    }

    if (is_q) {
        uint8_t* dst = reinterpret_cast<uint8_t*>(q_out) + (size_t(t) * qh + head) * kHeadDim + lane * 4;
        *reinterpret_cast<uint32_t*>(dst) = pack_e4m3_4(x[0], x[1], x[2], x[3]);
        return;
    }

    const int pos = positions[t];
    const int slot = slots[t];
    const uint32_t packed_k = pack_e4m3_4(x[0], x[1], x[2], x[3]);
    uint8_t* dst_k = nullptr;
    uint8_t* dst_v = nullptr;
    int v_perm = 0;
    if (sliding && chunk.k != nullptr) {
        const int lead = chunk.start_pos & 15;
        const int off = lead + t;
        dst_k = reinterpret_cast<uint8_t*>(chunk.k) + (size_t(t) * kh + head) * kHeadDim;
        dst_v = reinterpret_cast<uint8_t*>(chunk.v) + (size_t(off >> 4) * kh + head) * 2048;
        v_perm = fp8_v_perm_slot(off & 15);
    } else if (sliding) {
        const int rp = pos % kLocalRingStride;
        dst_k = local_fp8_plane(cache.local_ring, slot, layer, 0, head, kh) + size_t(rp) * kHeadDim;
        dst_v = local_fp8_plane(cache.local_ring, slot, layer, 1, head, kh) + size_t(rp >> 4) * 2048;
        v_perm = fp8_v_perm_slot(rp & 15);
    } else {
        const int block = cache.block_table[size_t(slot) * cache.max_blocks_per_slot + (pos >> 5)];
        const int tok32 = pos & 31;
        uint8_t* pool = reinterpret_cast<uint8_t*>(cache.global_pool)
                      + size_t(block) * global_block_bytes_fp8(kh);
        dst_k = pool + ((size_t(layer) * 2) * kh + head) * 4096 + size_t(tok32) * kHeadDim;
        dst_v = pool + ((size_t(layer) * 2 + 1) * kh + head) * 4096 + size_t(tok32 >> 4) * 2048;
        v_perm = fp8_v_perm_slot(tok32 & 15);
    }
    *reinterpret_cast<uint32_t*>(dst_k + lane * 4) = packed_k;

    const bf16* v_src = row + qd + kd + head * kHeadDim;
    const uint2 v_vec = *reinterpret_cast<const uint2*>(v_src + lane * 4);
    const bf16* v4 = reinterpret_cast<const bf16*>(&v_vec);
    const uint32_t packed_v = pack_e4m3_4(__bfloat162float(v4[0]), __bfloat162float(v4[1]),
                                          __bfloat162float(v4[2]), __bfloat162float(v4[3]));
    const uint8_t* vb = reinterpret_cast<const uint8_t*>(&packed_v);
    #pragma unroll
    for (int j = 0; j < 4; ++j) dst_v[size_t(lane * 4 + j) * 16 + v_perm] = vb[j];

    if (sliding && chunk.k != nullptr) {
        const int lead = chunk.start_pos & 15;
        if (t == 0 && lead > 0) {
            const int base16 = chunk.start_pos & ~15;
            const uint8_t* ring_v = local_fp8_plane(cache.local_ring, slot, layer, 1, head, kh)
                                  + size_t((base16 % kLocalRingStride) >> 4) * 2048;
            for (int r = 0; r < lead; ++r) {
                const int slot8 = fp8_v_perm_slot(r);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    dst_v[size_t(lane * 4 + j) * 16 + slot8] = ring_v[size_t(lane * 4 + j) * 16 + slot8];
                }
            }
        }
        const int tail = (lead + T) & 15;
        if (t == T - 1 && tail != 0) {
            for (int r = tail; r < 16; ++r) {
                const int slot8 = fp8_v_perm_slot(r);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    dst_v[size_t(lane * 4 + j) * 16 + slot8] = 0;
                }
            }
        }
    }
#endif
}

__global__ void commit_sliding_chunk_fp8_kernel(
    const __half* __restrict__ chunk_k,
    const __half* __restrict__ chunk_v,
    __half* __restrict__ local_ring,
    int slot,
    int local_layer,
    int kv_heads,
    int start_pos,
    int b0,
    int T) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const int tid = threadIdx.x;
    const int head = tid >> 7;
    const int worker = tid & 127;
    if (head >= kv_heads) return;
    const int lead = start_pos & 15;
    const int base16 = start_pos & ~15;
    const int blk = b0 + blockIdx.x;
    const int t0 = blk * 16 - lead;
    if (t0 >= T) return;
    const int keep_begin = max(0, T - kLocalRingStride);

    const int row = worker >> 3;
    const int col = (worker & 7) * 16;
    const int t = t0 + row;
    if (t >= keep_begin && t < T) {
        const uint4* src = reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint8_t*>(chunk_k) + (size_t(t) * kv_heads + head) * kHeadDim + col);
        const int rp = (start_pos + t) % kLocalRingStride;
        uint4* dst = reinterpret_cast<uint4*>(
            local_fp8_plane(local_ring, slot, local_layer, 0, head, kv_heads) + size_t(rp) * kHeadDim + col);
        *dst = *src;
    }

    const uint8_t* src_v = reinterpret_cast<const uint8_t*>(chunk_v)
                         + (size_t(blk) * kv_heads + head) * 2048;
    const int rp0 = (base16 + blk * 16) % kLocalRingStride;
    uint8_t* dst_v = local_fp8_plane(local_ring, slot, local_layer, 1, head, kv_heads)
                   + size_t(rp0 >> 4) * 2048;
    if (t0 >= keep_begin && t0 + 16 <= T) {
        *reinterpret_cast<uint4*>(dst_v + worker * 16) = *reinterpret_cast<const uint4*>(src_v + worker * 16);
    } else {
        const int r = worker & 15;
        if (t0 + r >= keep_begin && t0 + r < T) {
            const int slot8 = fp8_v_perm_slot(r);
            for (int d = worker >> 4; d < kHeadDim; d += 8) dst_v[d * 16 + slot8] = src_v[d * 16 + slot8];
        }
    }
#endif
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 890
template<int BQ, bool SLIDING>
__device__ __forceinline__ void attn_fp8_load_k(
    uint8_t sk[2][64][128], int st, int base, int hi, int slot, int kh, int layer,
    AttentionCache cache, SlidingChunkBuffer chunk) {
    const int tid = threadIdx.x;
    int blk0 = 0, blk1 = 0;
    const uint8_t* plane0 = nullptr;
    const uint8_t* plane1 = nullptr;
    if constexpr (!SLIDING) {
        blk0 = cache.block_table[size_t(slot) * cache.max_blocks_per_slot + (base >> 5)];
        blk1 = base + 32 < hi
             ? cache.block_table[size_t(slot) * cache.max_blocks_per_slot + (base >> 5) + 1]
             : blk0;
        plane0 = global_fp8_plane(cache, blk0, layer, 0, kh);
        plane1 = global_fp8_plane(cache, blk1, layer, 0, kh);
    }
    const uint8_t* ring = SLIDING ? local_fp8_plane(cache, slot, layer, 0, kh) : nullptr;
    #pragma unroll
    for (int i = tid; i < 512; i += BQ * 32) {
        const int row = i >> 3;
        const int c = (i & 7) * 16;
        const int pos = base + row;
        const uint8_t* src = nullptr;
        if constexpr (!SLIDING) {
            src = row < 32 ? plane0 + row * 128 + c : plane1 + (row - 32) * 128 + c;
        } else if (pos < hi) {
            if (chunk.k != nullptr && pos >= chunk.start_pos) {
                src = reinterpret_cast<const uint8_t*>(chunk.k)
                    + (size_t(pos - chunk.start_pos) * cache.local_kv_heads + kh) * 128 + c;
            } else {
                src = ring + size_t(pos % kLocalRingStride) * 128 + c;
            }
        }
        cp_async_cg_16(&sk[st][row][swiz8(row, c)], src, pos < hi ? 16 : 0);
    }
}

template<int BQ, bool SLIDING>
__device__ __forceinline__ void attn_fp8_load_v(
    uint8_t sv[2][128][64], int st, int base, int hi, int slot, int kh, int layer,
    AttentionCache cache, SlidingChunkBuffer chunk) {
    const int tid = threadIdx.x;
    int blk0 = 0, blk1 = 0;
    const uint8_t* plane0 = nullptr;
    const uint8_t* plane1 = nullptr;
    if constexpr (!SLIDING) {
        blk0 = cache.block_table[size_t(slot) * cache.max_blocks_per_slot + (base >> 5)];
        blk1 = base + 32 < hi
             ? cache.block_table[size_t(slot) * cache.max_blocks_per_slot + (base >> 5) + 1]
             : blk0;
        plane0 = global_fp8_plane(cache, blk0, layer, 1, kh);
        plane1 = global_fp8_plane(cache, blk1, layer, 1, kh);
    }
    const uint8_t* ring = SLIDING ? local_fp8_plane(cache, slot, layer, 1, kh) : nullptr;
    #pragma unroll
    for (int i = tid; i < 512; i += BQ * 32) {
        const int d = i >> 2;
        const int h = i & 3;
        const int pos = base + h * 16;
        const uint8_t* src = nullptr;
        if constexpr (!SLIDING) {
            src = h < 2 ? plane0 + h * 2048 + d * 16 : plane1 + (h - 2) * 2048 + d * 16;
        } else if (pos < hi) {
            const int chunk_base16 = chunk.start_pos & ~15;
            if (chunk.k != nullptr && pos >= chunk_base16) {
                src = reinterpret_cast<const uint8_t*>(chunk.v)
                    + (size_t((pos - chunk_base16) >> 4) * cache.local_kv_heads + kh) * 2048 + d * 16;
            } else {
                src = ring + size_t((pos % kLocalRingStride) >> 4) * 2048 + d * 16;
            }
        }
        cp_async_cg_16(&sv[st][d][swiz4(d, h * 16)], src, pos < hi ? 16 : 0);
    }
}
#endif

template<int BQ, bool SLIDING>
__global__ void __maxnreg__(128) attn_tensor_fp8_kv(
    const __half* q,
    bf16* out,
    const int32_t* slots,
    const int32_t* positions,
    int T,
    int qh,
    int layer,
    bool sliding,
    AttentionCache cache,
    SlidingChunkBuffer chunk,
    int splits,
    float* scratch) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tg = lane & 3;
    const int first_t = blockIdx.x * BQ;
    const int last_t = min(first_t + BQ, T) - 1;
    const int t = first_t + warp;
    const int kh = blockIdx.y;
    const int sp = blockIdx.z;
    const int slot = slots[first_t];
    const int p = t < T ? positions[t] : positions[last_t];
    const int begin = SLIDING ? max(0, positions[first_t] - kSlidingWindow + 1) : 0;
    const int end = positions[last_t] + 1;
    int lo, hi;
    if constexpr (SLIDING) {
        const int begin16 = begin & ~15;
        const int num_tiles = (end - begin16 + 63) / 64;
        lo = begin16 + int((long long)num_tiles * sp / splits) * 64;
        hi = min(end, begin16 + int((long long)num_tiles * (sp + 1) / splits) * 64);
    } else {
        const int num_tiles = (end + 63) / 64;
        lo = int((long long)num_tiles * sp / splits) * 64;
        hi = min(end, int((long long)num_tiles * (sp + 1) / splits) * 64);
    }

    __shared__ uint8_t sq[BQ][16][128];
    __shared__ uint8_t sk[2][64][128];
    __shared__ uint8_t sv[2][128][64];
    float o[16][4] = {};
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};
    int cur = 0;
    if (lo < hi) {
        const uint8_t* q8 = reinterpret_cast<const uint8_t*>(q);
        #pragma unroll
        for (int i = tid; i < BQ * 16 * 8; i += BQ * 32) {
            const int w = i >> 7;
            const int h = (i >> 3) & 15;
            const int c = (i & 7) * 16;
            const uint8_t* src = q8 + (size_t(first_t + w) * qh + kh * 16 + h) * 128 + c;
            cp_async_cg_16(&sq[w][h][swiz8(h, c)], src, first_t + w < T ? 16 : 0);
        }
        attn_fp8_load_k<BQ, SLIDING>(sk, 0, lo, hi, slot, kh, layer, cache, chunk);
        attn_fp8_load_v<BQ, SLIDING>(sv, 0, lo, hi, slot, kh, layer, cache, chunk);
        cp_async_commit();
    }

    for (int base = lo; base < hi; base += kTileBK8) {
        const int next = base + kTileBK8;
        if (next < hi) {
            attn_fp8_load_k<BQ, SLIDING>(sk, cur ^ 1, next, hi, slot, kh, layer, cache, chunk);
            attn_fp8_load_v<BQ, SLIDING>(sv, cur ^ 1, next, hi, slot, kh, layer, cache, chunk);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        attn_barrier<BQ>();

        float s[8][4] = {};
        #pragma unroll 1
        for (int d = 0; d < 128; d += 32) {
            uint32_t a0, a1, a2, a3;
            const int qrow = lane & 15;
            attn_ld4(a0, a1, a2, a3, &sq[warp][qrow][swiz8(qrow, d + (lane >> 4) * 16)]);
            #pragma unroll
            for (int kb = 0; kb < 64; kb += 16) {
                uint32_t b0, b1, b2, b3;
                const int krow = kb + (lane >> 4) * 8 + (lane & 7);
                const int kc = d + ((lane >> 3) & 1) * 16;
                attn_ld4(b0, b1, b2, b3, &sk[cur][krow][swiz8(krow, kc)]);
                const int h = kb >> 3;
                mma_e4m3_m16n8k32(s[h][0], s[h][1], s[h][2], s[h][3], a0, a1, a2, a3, b0, b1,
                                  s[h][0], s[h][1], s[h][2], s[h][3]);
                mma_e4m3_m16n8k32(s[h + 1][0], s[h + 1][1], s[h + 1][2], s[h + 1][3],
                                  a0, a1, a2, a3, b2, b3,
                                  s[h + 1][0], s[h + 1][1], s[h + 1][2], s[h + 1][3]);
            }
        }

        const bool full_valid = t < T && base >= begin && base + 63 < hi && base + 63 <= p
                                && (!SLIDING || p - base < kSlidingWindow);
        if (__builtin_expect(full_valid, true)) {
            #pragma unroll
            for (int h = 0; h < 8; ++h) {
                #pragma unroll
                for (int ix = 0; ix < 4; ++ix) s[h][ix] *= kScaleLog2e;
            }
        } else {
            #pragma unroll
            for (int row = 0; row < 2; ++row) {
                #pragma unroll
                for (int h = 0; h < 8; ++h) {
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int key = base + h * 8 + tg * 2 + j;
                        const int ix = row * 2 + j;
                        s[h][ix] = (t < T && key >= begin && key < hi && key <= p
                                    && (!SLIDING || p - key < kSlidingWindow))
                                 ? s[h][ix] * kScaleLog2e : -INFINITY;
                    }
                }
            }
        }

        uint32_t p8[2][4] = {};
        #pragma unroll
        for (int row = 0; row < 2; ++row) {
            const int ix = row * 2;
            float rm = fmaxf(s[0][ix], s[0][ix + 1]);
            #pragma unroll
            for (int h = 1; h < 8; ++h) rm = fmaxf(rm, fmaxf(s[h][ix], s[h][ix + 1]));
            rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 1));
            rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 2));
            float ps = 0.0f;
            if (isfinite(rm)) {
                const float nm = fmaxf(m[row], rm);
                const float alpha = l[row] > 0.0f ? exp2f(m[row] - nm) : 0.0f;
                const float shift = nm - 8.0f;
                l[row] *= alpha;
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    o[dt][ix] *= alpha;
                    o[dt][ix + 1] *= alpha;
                }
                #pragma unroll
                for (int kt = 0; kt < 2; ++kt) {
                    const int h = kt * 4;
                    const float p00 = exp2f(s[h][ix] - shift);
                    const float p01 = exp2f(s[h][ix + 1] - shift);
                    const float p10 = exp2f(s[h + 1][ix] - shift);
                    const float p11 = exp2f(s[h + 1][ix + 1] - shift);
                    const float p20 = exp2f(s[h + 2][ix] - shift);
                    const float p21 = exp2f(s[h + 2][ix + 1] - shift);
                    const float p30 = exp2f(s[h + 3][ix] - shift);
                    const float p31 = exp2f(s[h + 3][ix + 1] - shift);
                    ps += p00 + p01 + p10 + p11 + p20 + p21 + p30 + p31;
                    p8[kt][row] = uint32_t(f32x2_to_e4m3x2(p00, p01))
                                | (uint32_t(f32x2_to_e4m3x2(p10, p11)) << 16);
                    p8[kt][row + 2] = uint32_t(f32x2_to_e4m3x2(p20, p21))
                                    | (uint32_t(f32x2_to_e4m3x2(p30, p31)) << 16);
                }
                m[row] = nm;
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
                attn_ld4(b0, b1, b2, b3, &sv[cur][vrow][swiz4(vrow, vc)]);
                mma_e4m3_m16n8k32(o[d][0], o[d][1], o[d][2], o[d][3],
                                  p8[kt][0], p8[kt][1], p8[kt][2], p8[kt][3], b0, b1,
                                  o[d][0], o[d][1], o[d][2], o[d][3]);
                mma_e4m3_m16n8k32(o[d + 1][0], o[d + 1][1], o[d + 1][2], o[d + 1][3],
                                  p8[kt][0], p8[kt][1], p8[kt][2], p8[kt][3], b2, b3,
                                  o[d + 1][0], o[d + 1][1], o[d + 1][2], o[d + 1][3]);
            }
        }
        if (next < hi) attn_barrier<BQ>();
        cur ^= 1;
    }

    if (t < T) {
        #pragma unroll
        for (int row = 0; row < 2; ++row) {
            const int h = kh * 16 + gid + row * 8;
            const int ix = row * 2;
            if (splits == 1) {
                #pragma unroll
                for (int d = 0; d < 16; ++d) {
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        out[(size_t(t) * qh + h) * 128 + d * 8 + tg * 2 + j] =
                            __float2bfloat16_rn(l[row] > 0.0f ? o[d][ix + j] / l[row] : 0.0f);
                    }
                }
            } else {
                float* dst = scratch + ((size_t(t) * qh + h) * splits + sp) * 130;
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
#endif
}

__global__ void attn_merge_kernel(
    const float* __restrict__ scratch,
    bf16* __restrict__ out,
    int qh,
    int splits) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int lane = threadIdx.x;

    float m = -INFINITY;
    float l = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int sp = 0; sp < splits; ++sp) {
        const float* src = scratch + ((size_t(t) * qh + h) * splits + sp) * 130;
        const float sm = src[0];
        const float sl = src[1];
        if (sl == 0.0f) continue;
        const float nm = fmaxf(m, sm);
        const float a = expf(m - nm);
        const float b = expf(sm - nm);
        l = l * a + sl * b;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[j] = acc[j] * a + src[2 + lane * 4 + j] * b;
        }
        m = nm;
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    bf16* dst = out + (size_t(t) * qh + h) * kHeadDim + lane * 4;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        dst[j] = __float2bfloat16_rn(acc[j] * inv_l);
    }
}

} // namespace

void launch_qk_norm_rope_kv_store(
    const bf16* qkvg,
    __half* q,
    const int32_t* slots,
    const int32_t* positions,
    int T,
    int q_heads,
    int kv_heads,
    int layer,
    bool sliding,
    float theta,
    float eps,
    float q_scale,
    AttentionCache cache,
    SlidingChunkBuffer chunk,
    cudaStream_t stream) {
    if (T <= 0) return;
    if (cache.fp8_kv) {
        qk_norm_rope_kv_store_fp8_kernel<<<dim3(T, q_heads + kv_heads), 32, 0, stream>>>(
            qkvg, q, slots, positions, T, q_heads, kv_heads, layer, sliding, theta, eps, q_scale, cache, chunk);
    } else {
        qk_norm_rope_kv_store_kernel<<<dim3(T, q_heads + kv_heads), 32, 0, stream>>>(
            qkvg, q, slots, positions, q_heads, kv_heads, layer, sliding, theta, eps, q_scale, cache, chunk);
    }
}

void launch_commit_sliding_chunk_to_ring(
    const __half* chunk_k,
    const __half* chunk_v,
    __half* local_ring,
    int slot,
    int local_layer,
    int kv_heads,
    int start_pos,
    int T,
    cudaStream_t stream,
    bool fp8_kv) {
    if (T <= 0) return;
    if (fp8_kv) {
        const int lead = start_pos & 15;
        const int keep_begin = max(0, T - kLocalRingStride);
        const int b0 = (lead + keep_begin) >> 4;
        const int b_end = (lead + T + 15) >> 4;
        const int blocks = b_end - b0;
        commit_sliding_chunk_fp8_kernel<<<blocks, 128 * kv_heads, 0, stream>>>(
            chunk_k, chunk_v, local_ring, slot, local_layer, kv_heads, start_pos, b0, T);
        return;
    }
    const int count = (T > kSlidingWindow) ? kSlidingWindow : T;
    const int t_begin = T - count;
    commit_sliding_chunk_kernel<<<count, 32 * kv_heads, 0, stream>>>(
        chunk_k, chunk_v, local_ring, slot, local_layer, kv_heads, start_pos, t_begin, count);
}

size_t attention_scratch_elements(int T, int q_heads, int num_splits) {
    return size_t(T) * q_heads * num_splits * 130;
}

void launch_attention_gqa16(
    const __half* q,
    bf16* out,
    const int32_t* slots,
    const int32_t* positions,
    int T,
    int q_heads,
    int layer,
    bool sliding,
    AttentionCache cache,
    SlidingChunkBuffer chunk,
    int num_splits,
    float* scratch,
    cudaStream_t stream,
    int group_bq) {
    if (T <= 0 || q_heads <= 0 || num_splits <= 0) return;
    const int kv_heads = q_heads / 16;
    if (cache.fp8_kv) {
        if (group_bq == 8) {
            if (sliding) {
                attn_tensor_fp8_kv<8, true><<<dim3((T + 7) / 8, kv_heads, num_splits), 256, 0, stream>>>(
                    q, out, slots, positions, T, q_heads, layer, sliding, cache, chunk, num_splits, scratch);
            } else {
                attn_tensor_fp8_kv<8, false><<<dim3((T + 7) / 8, kv_heads, num_splits), 256, 0, stream>>>(
                    q, out, slots, positions, T, q_heads, layer, sliding, cache, chunk, num_splits, scratch);
            }
        } else if (group_bq == 4) {
            if (sliding) {
                attn_tensor_fp8_kv<4, true><<<dim3((T + 3) / 4, kv_heads, num_splits), 128, 0, stream>>>(
                    q, out, slots, positions, T, q_heads, layer, sliding, cache, chunk, num_splits, scratch);
            } else {
                attn_tensor_fp8_kv<4, false><<<dim3((T + 3) / 4, kv_heads, num_splits), 128, 0, stream>>>(
                    q, out, slots, positions, T, q_heads, layer, sliding, cache, chunk, num_splits, scratch);
            }
        } else {
            if (sliding) {
                attn_tensor_fp8_kv<1, true><<<dim3(T, kv_heads, num_splits), 32, 0, stream>>>(
                    q, out, slots, positions, T, q_heads, layer, sliding, cache, chunk, num_splits, scratch);
            } else {
                attn_tensor_fp8_kv<1, false><<<dim3(T, kv_heads, num_splits), 32, 0, stream>>>(
                    q, out, slots, positions, T, q_heads, layer, sliding, cache, chunk, num_splits, scratch);
            }
        }
    } else if (group_bq == 8) {
        if (sliding) {
            attn_tensor<8, true><<<dim3((T + 7) / 8, kv_heads, num_splits), 256, 0, stream>>>(
                q, out, slots, positions, T, q_heads, layer, sliding, cache, chunk, num_splits, scratch);
        } else {
            attn_tensor<8, false><<<dim3((T + 7) / 8, kv_heads, num_splits), 256, 0, stream>>>(
                q, out, slots, positions, T, q_heads, layer, sliding, cache, chunk, num_splits, scratch);
        }
    } else if (group_bq == 4) {
        if (sliding) {
            attn_tensor<4, true><<<dim3((T + 3) / 4, kv_heads, num_splits), 128, 0, stream>>>(
                q, out, slots, positions, T, q_heads, layer, sliding, cache, chunk, num_splits, scratch);
        } else {
            attn_tensor<4, false><<<dim3((T + 3) / 4, kv_heads, num_splits), 128, 0, stream>>>(
                q, out, slots, positions, T, q_heads, layer, sliding, cache, chunk, num_splits, scratch);
        }
    } else {
        if (sliding) {
            attn_tensor<1, true><<<dim3(T, kv_heads, num_splits), 32, 0, stream>>>(
                q, out, slots, positions, T, q_heads, layer, sliding, cache, chunk, num_splits, scratch);
        } else {
            attn_tensor<1, false><<<dim3(T, kv_heads, num_splits), 32, 0, stream>>>(
                q, out, slots, positions, T, q_heads, layer, sliding, cache, chunk, num_splits, scratch);
        }
    }
    if (num_splits > 1) {
        attn_merge_kernel<<<dim3(T, q_heads), 32, 0, stream>>>(scratch, out, q_heads, num_splits);
    }
}

} // namespace nvb
