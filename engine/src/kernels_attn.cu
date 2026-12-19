#include "kernels_attn.cuh"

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

    float x[4];
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        x[j] = __bfloat162float(src[lane * 4 + j]);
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
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            dst[j] = __float2half_rn(fminf(65504.0f, fmaxf(-65504.0f, x[j])));
        }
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
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            dst_k[j] = __float2half_rn(fminf(65504.0f, fmaxf(-65504.0f, x[j])));
            float vf = __bfloat162float(v_src[j]);
            dst_v[j] = __float2half_rn(fminf(65504.0f, fmaxf(-65504.0f, vf)));
        }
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

// GQA-16 shared-KV attention kernel:
// 1 CTA = (token t, kv_head kh, split sp), 512 threads = 16 warps (one warp per Q head).
// All 16 Q heads cooperatively load BK=16 K/V rows into shared memory (8 KiB total)
// via coalesced 64-bit uint2 loads, reducing global K/V HBM reads by 16x.
constexpr int kTileBK = 16;

__global__ void attn_gqa16_split_kernel(
    const __half* __restrict__ q,
    bf16* __restrict__ direct_out, // non-null when splits == 1
    const int32_t* __restrict__ slots,
    const int32_t* __restrict__ positions,
    int qh,
    int layer,
    bool sliding,
    AttentionCache cache,
    SlidingChunkBuffer chunk,
    int splits,
    float* __restrict__ scratch) {
    const int t = blockIdx.x;
    const int kh = blockIdx.y;
    const int sp = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..15 -> Q head offset within KV group
    const int lane = tid & 31;   // 0..31 -> 4 elements of head_dim=128
    const int h = kh * 16 + warp;

    const int slot = slots[t];
    const int p = positions[t];
    const int start = sliding ? max(0, p - kSlidingWindow + 1) : 0;
    const int end = p + 1;
    const int n = max(0, end - start);
    const int lo = start + static_cast<int>((static_cast<long long>(n) * sp) / splits);
    const int hi = start + static_cast<int>((static_cast<long long>(n) * (sp + 1)) / splits);

    __shared__ __half k_smem[kTileBK][kHeadDim];
    __shared__ __half v_smem[kTileBK][kHeadDim];

    float qq[4];
    {
        const uint2 qv = *reinterpret_cast<const uint2*>(q + (size_t(t) * qh + h) * kHeadDim + lane * 4);
        const __half2* q2 = reinterpret_cast<const __half2*>(&qv);
        float2 f0 = __half22float2(q2[0]);
        float2 f1 = __half22float2(q2[1]);
        qq[0] = f0.x; qq[1] = f0.y; qq[2] = f1.x; qq[3] = f1.y;
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m = -INFINITY;
    float l = 0.0f;
    const __half* pool = sliding ? cache.local_ring : cache.global_pool;
    constexpr float kInvSqrtD = 0.08838834764831845f; // 1 / sqrt(128)

    for (int k0 = lo; k0 < hi; k0 += kTileBK) {
        const int tile_len = min(kTileBK, hi - k0);
        // 16 warps cooperatively load up to 16 K and V rows (warp b loads row k0 + b).
        if (warp < tile_len) {
            const int k_pos = k0 + warp;
            const __half* src_k = nullptr;
            const __half* src_v = nullptr;
            if (sliding && chunk.k != nullptr && k_pos >= chunk.start_pos) {
                const size_t off = (size_t(k_pos - chunk.start_pos) * cache.local_kv_heads + kh) * kHeadDim + lane * 4;
                src_k = chunk.k + off;
                src_v = chunk.v + off;
            } else {
                src_k = pool + cache_row_base(cache, slot, layer, 0, k_pos, kh, sliding) + lane * 4;
                src_v = pool + cache_row_base(cache, slot, layer, 1, k_pos, kh, sliding) + lane * 4;
            }
            *reinterpret_cast<uint2*>(&k_smem[warp][lane * 4]) = *reinterpret_cast<const uint2*>(src_k);
            *reinterpret_cast<uint2*>(&v_smem[warp][lane * 4]) = *reinterpret_cast<const uint2*>(src_v);
        }
        __syncthreads();

        for (int b = 0; b < tile_len; ++b) {
            const uint2 kv = *reinterpret_cast<const uint2*>(&k_smem[b][lane * 4]);
            const __half2* k2 = reinterpret_cast<const __half2*>(&kv);
            float2 kf0 = __half22float2(k2[0]);
            float2 kf1 = __half22float2(k2[1]);
            float dot = qq[0] * kf0.x + qq[1] * kf0.y + qq[2] * kf1.x + qq[3] * kf1.y;
            dot = warp_sum(dot) * kInvSqrtD;

            const float nm = fmaxf(m, dot);
            const float a = expf(m - nm);
            const float bw = expf(dot - nm);
            l = l * a + bw;
            m = nm;

            const uint2 vv = *reinterpret_cast<const uint2*>(&v_smem[b][lane * 4]);
            const __half2* v2 = reinterpret_cast<const __half2*>(&vv);
            float2 vf0 = __half22float2(v2[0]);
            float2 vf1 = __half22float2(v2[1]);
            acc[0] = acc[0] * a + bw * vf0.x;
            acc[1] = acc[1] * a + bw * vf0.y;
            acc[2] = acc[2] * a + bw * vf1.x;
            acc[3] = acc[3] * a + bw * vf1.y;
        }
        __syncthreads();
    }

    if (splits == 1 && direct_out != nullptr) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        bf16* dst = direct_out + (size_t(t) * qh + h) * kHeadDim + lane * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            dst[j] = __float2bfloat16_rn(acc[j] * inv_l);
        }
    } else {
        float* dst = scratch + ((size_t(t) * qh + h) * splits + sp) * 130;
        if (lane == 0) {
            dst[0] = m;
            dst[1] = l;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            dst[2 + lane * 4 + j] = acc[j];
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
    cudaStream_t stream) {
    if (T <= 0 || q_heads <= 0 || num_splits <= 0) return;
    const int kv_heads = q_heads / 16;
    attn_gqa16_split_kernel<<<dim3(T, kv_heads, num_splits), 512, 0, stream>>>(
        q, (num_splits == 1 ? out : nullptr), slots, positions, q_heads, layer, sliding, cache, chunk, num_splits, scratch);
    if (num_splits > 1) {
        attn_merge_kernel<<<dim3(T, q_heads), 32, 0, stream>>>(scratch, out, q_heads, num_splits);
    }
}

} // namespace nvb
