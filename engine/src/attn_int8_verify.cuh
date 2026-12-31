template <int BQ, bool SLIDING, bool TREE, bool STAGED = false>
__global__ void __launch_bounds__((BQ > 8 ? 8 : BQ) * 32) attn_int8_tensor(
    const uint8_t* __restrict__ q, bf16* __restrict__ out, const int32_t* __restrict__ slots,
    const int32_t* __restrict__ positions, int T, int qh, int layer, AttentionCache cache,
    SlidingChunkBuffer chunk, int splits, float* __restrict__ scratch, TreeVerifySpec tree,
    const AttnGroup* __restrict__ groups, StageRange stage = {}) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 860 || __CUDA_ARCH__ >= 900)
    // INT8 KV is only selected on sm_86/87/89 devices; keep other architectures free of dead code and spills.
    __trap();
    return;
#endif
    static_assert(!STAGED || BQ == 4);
    static_assert(BQ != 16 || !SLIDING);
    constexpr int NQ = BQ == 16 ? 2 : 1;
    constexpr int NT = BQ * 32 / NQ;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tg = lane & 3;
    const int H = cache.local_kv_heads;
    const int first_t = stage.last ? stage.row + blockIdx.x * BQ : groups ? groups[blockIdx.x].row0 : blockIdx.x * BQ;
    const int end_t = stage.last ? min(stage.last, first_t + BQ) : groups ? first_t + groups[blockIdx.x].count : min(first_t + BQ, T);
    const int last_t = end_t - 1;
    const int t = first_t + warp;
    const int kh = blockIdx.y;
    const int sp = blockIdx.z;
    const int slot = slots[first_t];

    const int begin = SLIDING ? max(0, (TREE ? tree.prefix_len[first_t] : positions[first_t]) - kSlidingWindow + 1) : 0;
    const int end = TREE ? tree.prefix_len[first_t] : positions[last_t] + 1;

    // Chunk (sliding prefill) source for this group.
    bool chunk_on = false;
    int crow0 = 0, cstart = 0;
    if (SLIDING && !TREE && chunk.k) {
        if (!chunk.num_segs) { chunk_on = true; cstart = chunk.start_pos; }
        else {
            const int s = find_seg(chunk, first_t);
            if (s >= 0) { chunk_on = true; crow0 = chunk.segs[s].row0; cstart = chunk.segs[s].start_pos; }
        }
    }

    // Tile-aligned (32 absolute positions) split range.
    int lo, hi;
    if constexpr (SLIDING) {
        const int begin32 = begin & ~31;
        const int n_tiles = end > begin32 ? (end - begin32 + 31) / 32 : 0;
        lo = begin32 + int((long long)n_tiles * sp / splits) * 32;
        hi = min(end, begin32 + int((long long)n_tiles * (sp + 1) / splits) * 32);
    } else {
        const int n_tiles = (end + 31) / 32;
        lo = int((long long)n_tiles * sp / splits) * 32;
        hi = min(end, int((long long)n_tiles * (sp + 1) / splits) * 32);
    }

    if constexpr (STAGED) {
        lo = max(stage.first_key, begin & ~31);
        hi = min(stage.end_key, end);
    }

    __shared__ __align__(16) uint8_t sq[BQ][16][128];
    __shared__ float sqs[BQ][16];
    __shared__ Int8Tile tiles[STAGED ? 2 : 1];
    auto& [sk, svt, sks, svs] = tiles[0];

    const bool do_tree = TREE && sp == splits - 1;
    if (lo < hi || do_tree) {
        for (int i = tid; i < BQ * 16 * 8; i += NT) {
            const int w = i >> 7, h = (i >> 3) & 15, c = (i & 7) * 16;
            uint4 x = make_uint4(0, 0, 0, 0);
            if (first_t + w < end_t) {
                const size_t qi = size_t(first_t + w) * qh + kh * 16 + h;
                x = *reinterpret_cast<const uint4*>(q + kv_i8_data_off(qi) + c);
            }
            *reinterpret_cast<uint4*>(&sq[w][h][swiz8(h, c)]) = x;
        }
        for (int i = tid; i < BQ * 16; i += NT) {
            const int w = i >> 4, h = i & 15;
            float s = 0.0f;
            if (first_t + w < end_t) {
                const size_t qi = size_t(first_t + w) * qh + kh * 16 + h;
                s = *reinterpret_cast<const float*>(q + kv_i8_scale_off(size_t(cache.q_rows_cap), size_t(qh), qi));
            }
            sqs[w][h] = s;
        }
    }

    struct Acc {
        float o[16][4] = {};
        float m[2] = {-INFINITY, -INFINITY};
        float l[2] = {};
    } acc[NQ];

    uint8_t* pool = reinterpret_cast<uint8_t*>(cache.global_pool);
    uint8_t* ring = reinterpret_cast<uint8_t*>(cache.local_ring);
    const uint8_t* chunk_kb = reinterpret_cast<const uint8_t*>(chunk.k);
    const uint8_t* chunk_vb = reinterpret_cast<const uint8_t*>(chunk.v);

    // Paired queries share both the widened tile and its memory traffic. Keep
    // their FP32 states separate. Limit QK unrolling and PV scheduling distance
    // for the pair so both output fragments stay in registers.
    auto process = [&](bool tree_tile, int base, int g_len, Int8Tile& tile) {
#pragma unroll
        for (int n = 0; n < NQ; ++n) {
            auto& [o,m,l] = acc[n];
            const int qw = warp + 8*n;
            const int t = first_t + qw;
            const int p = positions[t < end_t ? t : last_t];
            const uint16_t mask_t = tree_tile && t < end_t ? tree.tree_mask[t] : 0;
            auto& [sk, svt, sks, svs] = tile;
            int s[4][4];
#pragma unroll
            for (int h = 0; h < 4; ++h)
#pragma unroll
                for (int ix = 0; ix < 4; ++ix) s[h][ix] = 0;
#pragma unroll (BQ == 16 ? 1 : 4)
            for (int d = 0; d < 128; d += 32) {
                uint32_t a0, a1, a2, a3;
                const int qrow = lane & 15;
                i8_ld4(a0, a1, a2, a3, &sq[qw][qrow][swiz8(qrow, d + (lane >> 4) * 16)]);
#pragma unroll
                for (int kb = 0; kb < 32; kb += 16) {
                    uint32_t b0, b1, b2, b3;
                    const int krow = kb + (lane >> 4) * 8 + (lane & 7);
                    const int kc = d + ((lane >> 3) & 1) * 16;
                    i8_ld4(b0, b1, b2, b3, &sk[krow][swiz8(krow, kc)]);
                    int acc0[4] = {s[kb >> 3][0], s[kb >> 3][1], s[kb >> 3][2], s[kb >> 3][3]};
                    int acc1[4] = {s[(kb >> 3) + 1][0], s[(kb >> 3) + 1][1], s[(kb >> 3) + 1][2], s[(kb >> 3) + 1][3]};
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+r"(acc0[0]), "+r"(acc0[1]), "+r"(acc0[2]), "+r"(acc0[3])
                                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+r"(acc1[0]), "+r"(acc1[1]), "+r"(acc1[2]), "+r"(acc1[3])
                                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));
#pragma unroll
                    for (int ix = 0; ix < 4; ++ix) { s[kb >> 3][ix] = acc0[ix]; s[(kb >> 3) + 1][ix] = acc1[ix]; }
                }
            }

            // Scores (log2 domain) and masks.
            float sc[4][4];
            float svv[4][2];
            const bool full = !tree_tile && t < end_t && base + 31 < hi && base + 31 <= p &&
                              (!SLIDING || p - base < kSlidingWindow);
            const float rq0 = sqs[qw][gid] * kScaleLog2e, rq1 = sqs[qw][gid + 8] * kScaleLog2e;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const float2 k2 = *reinterpret_cast<const float2*>(&sks[h * 8 + tg * 2]);
                const float2 v2 = *reinterpret_cast<const float2*>(&svs[h * 8 + tg * 2]);
                svv[h][0] = v2.x; svv[h][1] = v2.y;
                const float ks[2] = {k2.x, k2.y};
#pragma unroll
                for (int ix = 0; ix < 4; ++ix) {
                    sc[h][ix] = float(s[h][ix]) * ((ix >> 1) ? rq1 : rq0) * ks[ix & 1];
                }
            }
            if (!full) {
#pragma unroll
                for (int h = 0; h < 4; ++h) {
#pragma unroll
                    for (int jj = 0; jj < 2; ++jj) {
                        const int j = h * 8 + tg * 2 + jj;
                        const int key = base + j;
                        const bool ok = tree_tile ? j < g_len && ((mask_t >> j) & 1u) :
                            key < hi && key <= p && (!SLIDING || p - key < kSlidingWindow);
                        if (!ok || t >= end_t) {
                            sc[h][jj] = sc[h][jj+2] = -INFINITY;
                            svv[h][jj] = 0.f;
                        }
                    }
                }
            }
            float svm = 0.f;
#pragma unroll
            for (int h = 0; h < 4; ++h) svm = fmaxf(svm,fmaxf(svv[h][0],svv[h][1]));
            svm = fmaxf(svm, __shfl_xor_sync(0xffffffffu, svm, 1));
            svm = fmaxf(svm, __shfl_xor_sync(0xffffffffu, svm, 2));
            const float inv_a = svm > 0.f ? __fdividef(254.f,svm) : 0.f;

            uint32_t pk[2][4];  // per row: packed P bytes for h = 0..3 (two keys each)
            float alpha[2], scl[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int ix = r * 2;
                float rm = fmaxf(fmaxf(fmaxf(sc[0][ix], sc[0][ix + 1]), fmaxf(sc[1][ix], sc[1][ix + 1])),
                                 fmaxf(fmaxf(sc[2][ix], sc[2][ix + 1]), fmaxf(sc[3][ix], sc[3][ix + 1])));
                rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 1));
                rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 2));
                alpha[r] = 1.0f;
                scl[r] = 0.0f;
                pk[r][0] = pk[r][1] = pk[r][2] = pk[r][3] = 0;
                if (rm > -INFINITY) {
                    float lt = 0.0f;
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        uint32_t bytes = 0;
#pragma unroll
                        for (int jj = 0; jj < 2; ++jj) {
                            const float pr = exp2f(sc[h][ix + jj] - rm);  // exactly 0 for masked keys
                            lt += pr;
                            const int ord = h * 8 + tg * 2 + jj;
                            const float dith = float((11 * ord) & 15) * 0.0625f + 0.03125f;
                            // pr <= 1, sv <= svm, dith < 1. The result is already in [0,255).
                            bytes |= __float2uint_rz(pr * svv[h][jj] * inv_a + dith) << (8 * jj);
                        }
                        pk[r][h] = bytes;
                    }
                    const float m_new = fmaxf(m[r], rm);
                    alpha[r] = exp2f(m[r] - m_new);
                    const float beta = exp2f(rm - m_new);
                    l[r] = l[r] * alpha[r] + lt * beta;
                    scl[r] = svm * (1.0f / 254.0f) * beta;
                    m[r] = m_new;
                }
            }
            // slot order: a0 = row0 (h0,h1), a1 = row1 (h0,h1), a2 = row0 (h2,h3), a3 = row1 (h2,h3)
            const uint32_t a0 = pk[0][0] | (pk[0][1] << 16), a1 = pk[1][0] | (pk[1][1] << 16);
            const uint32_t a2 = pk[0][2] | (pk[0][3] << 16), a3 = pk[1][2] | (pk[1][3] << 16);
#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                if (BQ == 16 && (dp % 4 == 0)) __syncwarp();
                uint32_t b0, b1, b2, b3;
                const int mi = lane >> 3;
                const int drow = dp * 16 + (mi >> 1) * 8 + (lane & 7);
                i8_ld4(b0, b1, b2, b3, &svt[drow][(((mi & 1) ^ ((drow >> 2) & 1))) << 4]);
                int c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0};
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+r"(c0[0]), "+r"(c0[1]), "+r"(c0[2]), "+r"(c0[3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+r"(c1[0]), "+r"(c1[1]), "+r"(c1[2]), "+r"(c1[3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));
                o[2 * dp][0] = o[2 * dp][0] * alpha[0] + float(c0[0]) * scl[0];
                o[2 * dp][1] = o[2 * dp][1] * alpha[0] + float(c0[1]) * scl[0];
                o[2 * dp][2] = o[2 * dp][2] * alpha[1] + float(c0[2]) * scl[1];
                o[2 * dp][3] = o[2 * dp][3] * alpha[1] + float(c0[3]) * scl[1];
                o[2 * dp + 1][0] = o[2 * dp + 1][0] * alpha[0] + float(c1[0]) * scl[0];
                o[2 * dp + 1][1] = o[2 * dp + 1][1] * alpha[0] + float(c1[1]) * scl[0];
                o[2 * dp + 1][2] = o[2 * dp + 1][2] * alpha[1] + float(c1[2]) * scl[1];
                o[2 * dp + 1][3] = o[2 * dp + 1][3] * alpha[1] + float(c1[3]) * scl[1];
            }
        }
    };

    i8_barrier<BQ>();
    if constexpr (STAGED) {
        if (stage.resume && t < end_t) {
            auto& [o,m,l] = acc[0];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const float* state = scratch + ((t-stage.row)*qh + kh*16 + gid + 8*r)*132;
                m[r] = state[0];
                l[r] = tg == 0 ? state[1] : 0.f;
#pragma unroll
                for (int d = 0; d < 16; ++d) {
                    float2 x = *reinterpret_cast<const float2*>(state+4+d*8+tg*2);
                    o[d][2*r] = x.x;
                    o[d][2*r+1] = x.y;
                }
            }
        }
        const Int8Tile* src = stage.tiles + kh*((stage.end_key-stage.first_key+31)/32)
            + (lo-stage.first_key)/32;
        if (lo < hi) fetch_int8_tile(tiles[0],src);
        for (int base = lo, n = 0; base < hi; base += 32, ++n) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if (base+32 < hi) fetch_int8_tile(tiles[(n+1)&1],src+n+1);
            process(false,base,0,tiles[n&1]);
        }
    } else if constexpr (!SLIDING) {
        // Keep the next compressed page in flight while processing the current widened tile.
        __shared__ __align__(16) uint8_t page[2][32][kKvGlobalRecordBytes];
        auto fetch = [&](int base) {
            int blk = cache.block_table[size_t(slot)*cache.max_blocks_per_slot + (base>>5)];
            const auto* k = pool + global_plane_off_int8(size_t(blk),layer,0,H);
            // Copy complete rows even in a tail page. Masked lanes are discarded before reduction.
            for (int i = tid; i < 320; i += NT) {
                const int row = i / 5;
                const int off = i * 16 + (row*(H-1) + kh)*kKvGlobalRecordBytes;
                auto dst = unsigned(__cvta_generic_to_shared(reinterpret_cast<uint4*>(page) + i));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                             "r"(dst), "l"(k+off) : "memory");
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        };
        if (lo < hi) fetch(lo);
        for (int base = lo; base < hi; base += 32) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            i8_barrier<BQ>();
            load_k_global<NT>(sk,sks,[&](int j) { return page[0][j]; });
            load_v_global<NT>(svt,svs,[&](int j) { return page[1][j]; });
            i8_barrier<BQ>();
            if (base+32 < hi) fetch(base+32);
            process(false, base, 0, tiles[0]);
        }
        i8_barrier<BQ>();
    } else {
        // Fetch row-major ring data while tensor cores consume the swizzled tile.
        __shared__ __align__(16) uint8_t raw[2][32][128];
        __shared__ float scales[2][32];
        auto fetch = [&](int base) {
            const uint8_t* rk = ring + ring_plane_off_int8(size_t(slot), layer, 0, H);
            const uint8_t* rv = ring + ring_plane_off_int8(size_t(slot), layer, 1, H);
            auto resolve = [&](int kv, int j) -> RowRef {
                const int key = base + j;
                if (key < begin || key >= hi) return {nullptr, nullptr};
                const uint8_t* plane;
                size_t n_rows, idx;
                if (chunk_on && key >= cstart) {
                    plane = kv ? chunk_vb : chunk_kb;
                    n_rows = size_t(cache.chunk_rows_cap);
                    idx = plane_row_index(crow0 + key - cstart, kh, H);
                } else {
                    plane = kv ? rv : rk;
                    n_rows = size_t(kKvLocalRingStride);
                    idx = plane_row_index(ring_row_of_pos(key), kh, H);
                }
                return {plane + kv_i8_data_off(idx), reinterpret_cast<const float*>(plane + kv_i8_scale_off(n_rows, size_t(H), idx))};
            };
            for (int i = tid; i < 512; i += NT) {
                const int kv = i >> 8, r = (i >> 3) & 31, c = i & 7;
                RowRef src = resolve(kv, r);
                auto dst = unsigned(__cvta_generic_to_shared(&raw[kv][r][16*c]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                             "r"(dst), "l"((src.data ? src.data : rk) + 16*c), "r"(src.data ? 16 : 0) : "memory");
            }
            for (int i = tid; i < 64; i += NT) {
                RowRef src = resolve(i>>5, i&31);
                auto dst = unsigned(__cvta_generic_to_shared(&scales[i>>5][i&31]));
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::
                             "r"(dst), "l"(src.scale ? src.scale : reinterpret_cast<const float*>(rk)),
                             "r"(src.data ? 4 : 0) : "memory");
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        };
        if (lo < hi) fetch(lo);
        for (int base = lo; base < hi; base += 32) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            i8_barrier<BQ>();
            load_k_local<NT>(sk, sks, [&](int j) { return RowRef{raw[0][j], &scales[0][j]}; });
            load_v_local<NT>(svt, svs, [&](int j) { return RowRef{raw[1][j], &scales[1][j]}; });
            i8_barrier<BQ>();
            if (base+32 < hi) fetch(base+32);
            process(false, base, 0, tiles[0]);
        }
        i8_barrier<BQ>();
    }

    if constexpr (TREE) {
        if (do_tree) {
            const int g_len = tree.group_len[first_t];
            const int g_base = tree.group_base[first_t];
            const int tl = tree.tree_layer >= 0 ? tree.tree_layer : layer;
            const size_t lbytes = tree_layer_bytes_int8(tree.max_tree_T, H);
            const uint8_t* tk = reinterpret_cast<const uint8_t*>(tree.tree_k) + size_t(tl) * lbytes;
            const uint8_t* tv = reinterpret_cast<const uint8_t*>(tree.tree_v) + size_t(tl) * lbytes;
            if constexpr (!SLIDING) {
                load_k_global<NT>(sk, sks, [&](int j) -> const uint8_t* {
                    return j < g_len ? tk + kKvGlobalRecordBytes * plane_row_index(g_base + j, kh, H) : nullptr; });
                load_v_global<NT>(svt, svs, [&](int j) -> const uint8_t* {
                    return j < g_len ? tv + kKvGlobalRecordBytes * plane_row_index(g_base + j, kh, H) : nullptr; });
            } else {
                const size_t sb = kv_i8_scale_base(size_t(tree.max_tree_T), size_t(H));
                auto row = [&](const uint8_t* plane, int j) -> RowRef {
                    if (j >= g_len) return {nullptr, nullptr};
                    const size_t idx = plane_row_index(g_base + j, kh, H);
                    return {plane + kv_i8_data_off(idx), reinterpret_cast<const float*>(plane + sb + 4 * idx)};
                };
                load_k_local<NT>(sk, sks, [&](int j) { return row(tk, j); });
                load_v_local<NT>(svt, svs, [&](int j) { return row(tv, j); });
            }
            i8_barrier<BQ>();
            process(true, 0, g_len, tiles[0]);
            i8_barrier<BQ>();
        }
    }

#pragma unroll
    for (int n = 0; n < NQ; ++n) {
        auto& [o,m,l] = acc[n];
        const int t = first_t + warp + n*8;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            l[r] += __shfl_xor_sync(0xffffffffu, l[r], 1);
            l[r] += __shfl_xor_sync(0xffffffffu, l[r], 2);
        }

        if (t < end_t) {
#pragma unroll
            for (int row = 0; row < 2; ++row) {
                const int h = kh * 16 + gid + row * 8;
                const int ix = row * 2;
                if (STAGED ? stage.final : splits == 1) {
                    const float inv_l = l[row] > 0.0f ? 1.0f / l[row] : 0.0f;
#pragma unroll
                    for (int d = 0; d < 16; ++d) {
                        *reinterpret_cast<__nv_bfloat162*>(&out[(size_t(t) * qh + h) * 128 + d * 8 + tg * 2]) =
                            __floats2bfloat162_rn(o[d][ix] * inv_l, o[d][ix + 1] * inv_l);
                    }
                } else {
                    float* dst = STAGED ? scratch + ((t-stage.row)*qh+h)*132 : scratch + ((size_t(t - (stage.last ? stage.row : 0)) * qh + h) * splits + sp) * 132;
                    if (tg == 0) {
                        dst[0] = STAGED ? m[row] : m[row] * 0.6931471805599453f;
                        dst[1] = l[row];
                    }
#pragma unroll
                    for (int d = 0; d < 16; ++d)
                        *reinterpret_cast<float2*>(&dst[4 + d * 8 + tg * 2]) = make_float2(o[d][ix], o[d][ix + 1]);
                }
            }
        }
    }
}
