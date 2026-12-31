// One 32-key tile in exactly the swizzled layout consumed by ldmatrix.
struct alignas(16) Int8Tile {
    uint8_t k[32][128], vt[128][32];
    float ks[32], vs[32];
};
static_assert(sizeof(Int8Tile) == 8448);
constexpr int kStageKeys = 32768;

template<bool Sliding>
__global__ void stage_int8_tiles(Int8Tile* dst, AttentionCache cache, SlidingChunkBuffer chunk,
                                 const int32_t* slots, int row, int start, int layer, int first, int end) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 860 || __CUDA_ARCH__ >= 900)
    // INT8 KV is only selected on sm_86/87/89 devices; keep other architectures free of dead code and spills.
    __trap();
    return;
#endif
    const int kh = blockIdx.y, H = gridDim.y, base = first + blockIdx.x * 32;
    const int slot = slots[row];
    __shared__ Int8Tile tile;
    if constexpr (Sliding) {
        auto source = [&](int kv, int j) -> RowRef {
            const int key = base + j;
            if (key >= end || key <= start - kSlidingWindow) return {};
            const bool fresh = key >= start;
            const auto* plane = fresh ? reinterpret_cast<const uint8_t*>(kv ? chunk.v : chunk.k)
                : reinterpret_cast<const uint8_t*>(cache.local_ring) + ring_plane_off_int8(slot, layer, kv, H);
            const size_t idx = plane_row_index(fresh ? row + key - start : ring_row_of_pos(key), kh, H);
            const int cap = fresh ? cache.chunk_rows_cap : kKvLocalRingStride;
            return {plane + kv_i8_data_off(idx), reinterpret_cast<const float*>(plane + kv_i8_scale_off(cap,H,idx))};
        };
        load_k_local<256>(tile.k, tile.ks, [&](int j) { return source(0,j); });
        load_v_local<256>(tile.vt, tile.vs, [&](int j) { return source(1,j); });
    } else {
        const int page = cache.block_table[size_t(slot)*cache.max_blocks_per_slot + (base >> 5)];
        auto source = [&](int kv, int j) -> const uint8_t* {
            if (base + j >= end) return nullptr;
            return reinterpret_cast<const uint8_t*>(cache.global_pool) + global_plane_off_int8(page,layer,kv,H)
                + kKvGlobalRecordBytes * plane_row_index(j,kh,H);
        };
        load_k_global<256>(tile.k, tile.ks, [&](int j) { return source(0,j); });
        load_v_global<256>(tile.vt, tile.vs, [&](int j) { return source(1,j); });
    }
    __syncthreads();
    auto* out = reinterpret_cast<uint4*>(&dst[kh * gridDim.x + blockIdx.x]);
    for (int i = threadIdx.x; i < int(sizeof(tile)/16); i += 256)
        out[i] = reinterpret_cast<const uint4*>(&tile)[i];
}

__device__ __forceinline__ void fetch_int8_tile(Int8Tile& dst, const Int8Tile* src) {
    for (int i = threadIdx.x; i < int(sizeof(Int8Tile)/16); i += blockDim.x) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
            "r"(unsigned(__cvta_generic_to_shared(reinterpret_cast<uint4*>(&dst)+i))),
            "l"(reinterpret_cast<const uint4*>(src)+i) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

struct StageRange {
    const Int8Tile* tiles;
    int row, last, first_key, end_key;
    bool resume, final;
};
