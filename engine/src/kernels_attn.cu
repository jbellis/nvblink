#include "kernels_attn.cuh"
#include "fp4_fp8_ptx.cuh"

#include <cmath>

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
    qk_norm_rope_kv_store_kernel<<<dim3(T, q_heads + kv_heads), 32, 0, stream>>>(
        qkvg, q, slots, positions, q_heads, kv_heads, layer, sliding, theta, eps, q_scale, cache, chunk);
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
    cudaStream_t stream) {
    if (T <= 0) return;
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
    if (group_bq == 8) {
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
