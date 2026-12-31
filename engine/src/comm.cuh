#pragma once

#include "cuda_utils.cuh"

#include <cuda.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <condition_variable>
#include <mutex>
#include <vector>
#include <unordered_map>

namespace nvb {

// Ultra-low-latency 2-GPU AllReduce supporting both direct CUDA P2P (posted PCIe writes)
// and zero-copy mapped host-pinned fallback. Fully CUDA-Graph compatible using a
// double-buffered monotonic sequence counter stored in device/mapped memory.
struct DualGpuComm {
    static constexpr int kMaxChunks = 64;
    static constexpr int kSlots = 2;

    int devices[2] = {0, 1};
    bool p2p_enabled = false;
    static constexpr int kCeSlots = 6;
    bool ce_enabled = false;
    size_t ce_slot_bytes = 0;
    int ce_max_pieces = 10;
    uint8_t* ce_buf[2][kCeSlots] = {};
    uint32_t* ce_flags_host = nullptr;
    CUdeviceptr ce_flag_mine[2] = {}, ce_flag_peer[2] = {};
    cudaStream_t ce_send_stream[2] = {}, ce_recv_stream[2] = {};
    cudaEvent_t ce_ready_ev[2][kCeSlots] = {};
    cudaEvent_t ce_send_done_ev[2][kCeSlots] = {};
    cudaEvent_t ce_recv_done_ev[2][kCeSlots] = {};
    struct alignas(64) CeRankState {
        uint64_t calls = 0;
        uint32_t sent = 0, received = 0;
    } ce_state[2];
    void init_ce();
    void destroy_ce();

    static constexpr int kP7MaxSizes = 64;
    static constexpr int kP7MaxBlocks = 32;
    static constexpr int kP7MaxElems = 128 * 6656;
    static constexpr size_t kP7Bytes = 64ULL << 20;
    struct P7Region {
        size_t offset;
        size_t slot_bytes;
        int seq_idx;
    };
    bool p7_enabled = false;
    uint8_t* p7_arena = nullptr;
    uint8_t* p7_mapped[2] = {};
    unsigned* p7_seq[2] = {};
    mutable std::mutex p7_mutex;
    mutable std::unordered_map<int, P7Region> p7_regions;
    mutable size_t p7_used = 0;
    void init_p7();
    void destroy_p7();
    bool p7_region(int n, P7Region& region) const;

    int ar_blocks = 24;
    size_t max_bytes = 0;

    // For each rank r in {0, 1}:
    // recv_buf[r][slot]: where peer writes its contribution for rank r to read locally.
    //   - If p2p_enabled: allocated on device r (peer writes via PCIe posted write, rank r reads locally).
    //   - Else: allocated via cudaHostAllocMapped (peer writes to host RAM, rank r reads from host RAM).
    __nv_bfloat16* recv_buf[2][kSlots] = {};
    uint32_t* recv_flags[2][kSlots] = {};     // [kMaxChunks] monotonic sequence flags
    uint32_t* dev_seq_counter[2] = {};        // [1] monotonic seq counter incremented on-device (graph-safe!)
    uint32_t* barrier_flags[2] = {};
    uint32_t* barrier_seq[2] = {};

    // Small scalar/reduction mailbox (e.g. vocab-parallel argmax: up to 1024 tokens x 8 bytes)
    uint64_t* scalar_buf[2][kSlots] = {};

    // Host collectives are called in the same order by the two TP workers.
    std::mutex host_mutex;
    std::condition_variable host_cv;
    int host_arrived = 0;
    unsigned host_generation = 0;
    std::vector<float> host_values[2];

    void exchange_f32_host(int rank, const float* send, float* recv, int n) {
        std::unique_lock<std::mutex> lock(host_mutex);
        host_values[rank].assign(send, send + n);
        auto barrier = [&] {
            unsigned generation = host_generation;
            if (++host_arrived == 2) {
                host_arrived = 0;
                ++host_generation;
                host_cv.notify_all();
            } else {
                host_cv.wait(lock, [&] { return host_generation != generation; });
            }
        };
        barrier();
        std::copy(host_values[1-rank].begin(), host_values[1-rank].end(), recv);
        barrier();
    }

    // enable_ce = false defers the copy-engine staging buffers; call init_ce() later if a replica needs them.
    void init(int dev0, int dev1, size_t max_tensor_bytes, bool enable_ce = true) {
        devices[0] = dev0;
        devices[1] = dev1;
        max_bytes = align_up(max_tensor_bytes, 256);

        int can01 = 0, can10 = 0;
        CUDA_CHECK(cudaDeviceCanAccessPeer(&can01, dev0, dev1));
        CUDA_CHECK(cudaDeviceCanAccessPeer(&can10, dev1, dev0));
        p2p_enabled = (can01 != 0 && can10 != 0);

        if (p2p_enabled) {
            CUDA_CHECK(cudaSetDevice(dev0));
            cudaError_t e0 = cudaDeviceEnablePeerAccess(dev1, 0);
            if (e0 != cudaSuccess && e0 != cudaErrorPeerAccessAlreadyEnabled) {
                cudaGetLastError();
                p2p_enabled = false;
            }
            CUDA_CHECK(cudaSetDevice(dev1));
            cudaError_t e1 = cudaDeviceEnablePeerAccess(dev0, 0);
            if (e1 != cudaSuccess && e1 != cudaErrorPeerAccessAlreadyEnabled) {
                cudaGetLastError();
                p2p_enabled = false;
            }
        }

        for (int r = 0; r < 2; ++r) {
            CUDA_CHECK(cudaSetDevice(devices[r]));
            CUDA_CHECK(cudaMalloc(&barrier_seq[r], sizeof(uint32_t)));
            CUDA_CHECK(cudaMemset(barrier_seq[r], 0, sizeof(uint32_t)));
            if (p2p_enabled) {
                CUDA_CHECK(cudaMalloc(&barrier_flags[r], sizeof(uint32_t)));
                CUDA_CHECK(cudaMemset(barrier_flags[r], 0, sizeof(uint32_t)));
            } else {
                void* flag = nullptr;
                CUDA_CHECK(cudaHostAlloc(&flag, sizeof(uint32_t), cudaHostAllocMapped | cudaHostAllocPortable));
                std::memset(flag, 0, sizeof(uint32_t));
                barrier_flags[r] = static_cast<uint32_t*>(flag);
            }
            CUDA_CHECK(cudaMalloc(&dev_seq_counter[r], kMaxChunks * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemset(dev_seq_counter[r], 0, kMaxChunks * sizeof(uint32_t)));
            for (int s = 0; s < kSlots; ++s) {
                if (p2p_enabled) {
                    CUDA_CHECK(cudaMalloc(&recv_buf[r][s], max_bytes));
                    CUDA_CHECK(cudaMalloc(&recv_flags[r][s], kMaxChunks * sizeof(uint32_t)));
                    CUDA_CHECK(cudaMemset(recv_flags[r][s], 0, kMaxChunks * sizeof(uint32_t)));
                    CUDA_CHECK(cudaMalloc(&scalar_buf[r][s], 4096 * sizeof(uint64_t)));
                } else {
                    void* h_buf = nullptr;
                    void* h_flg = nullptr;
                    void* h_sca = nullptr;
                    CUDA_CHECK(cudaHostAlloc(&h_buf, max_bytes, cudaHostAllocMapped | cudaHostAllocPortable));
                    CUDA_CHECK(cudaHostAlloc(&h_flg, kMaxChunks * sizeof(uint32_t), cudaHostAllocMapped | cudaHostAllocPortable));
                    CUDA_CHECK(cudaHostAlloc(&h_sca, 4096 * sizeof(uint64_t), cudaHostAllocMapped | cudaHostAllocPortable));
                    std::memset(h_flg, 0, kMaxChunks * sizeof(uint32_t));
                    recv_buf[r][s] = reinterpret_cast<__nv_bfloat16*>(h_buf);
                    recv_flags[r][s] = reinterpret_cast<uint32_t*>(h_flg);
                    scalar_buf[r][s] = reinterpret_cast<uint64_t*>(h_sca);
                }
            }
        }
        if (enable_ce) init_ce();
        init_p7();
    }

    void destroy() {
        destroy_p7();
        destroy_ce();
        for (int r = 0; r < 2; ++r) {
            cudaSetDevice(devices[r]);
            if (barrier_seq[r]) cudaFree(barrier_seq[r]);
            if (barrier_flags[r]) {
                if (p2p_enabled) cudaFree(barrier_flags[r]);
                else cudaFreeHost(barrier_flags[r]);
            }
            barrier_seq[r] = barrier_flags[r] = nullptr;
            if (dev_seq_counter[r]) { cudaFree(dev_seq_counter[r]); dev_seq_counter[r] = nullptr; }
            for (int s = 0; s < kSlots; ++s) {
                if (p2p_enabled) {
                    if (recv_buf[r][s]) cudaFree(recv_buf[r][s]);
                    if (recv_flags[r][s]) cudaFree(recv_flags[r][s]);
                    if (scalar_buf[r][s]) cudaFree(scalar_buf[r][s]);
                } else {
                    if (recv_buf[r][s]) cudaFreeHost(recv_buf[r][s]);
                    if (recv_flags[r][s]) cudaFreeHost(recv_flags[r][s]);
                    if (scalar_buf[r][s]) cudaFreeHost(scalar_buf[r][s]);
                }
                recv_buf[r][s] = nullptr;
                recv_flags[r][s] = nullptr;
                scalar_buf[r][s] = nullptr;
            }
        }
    }
};

struct CeArHandle {
    int slot = -1;
    cudaEvent_t recv_done = nullptr;
    cudaEvent_t send_done = nullptr;
};

// Both ranks issue matching sizes and finish the oldest exchange before a
// third start. The six-slot ring covers both ranks' maximum pipeline skew.
CeArHandle launch_ce_allreduce_start(DualGpuComm& comm, int rank, const void* local_src,
                                     void* peer_dst, size_t nbytes, cudaStream_t compute);
void finish_ce_allreduce_parts(const CeArHandle& h, cudaStream_t compute);

// Both ranks must enqueue barriers in the same order on their respective streams.
void launch_p2p_barrier_2gpu(DualGpuComm& comm, int rank, cudaStream_t stream);

// Launches on rank `rank` (0 or 1). Both ranks must invoke this on their respective streams.
// Performs out[i] = local_in[i] + peer_in[i] (or in-place when out == local_in).
void launch_allreduce_bf16_2gpu(
    const DualGpuComm& comm,
    int rank,
    const __nv_bfloat16* local_in,
    __nv_bfloat16* out,
    int num_elems,
    cudaStream_t stream);

// Exchanges per-token (max_val_f32, argmax_id_i32) packed into uint64 across 2 GPUs
// and writes the global argmax token_id per token to `global_max_id[num_tokens]`.
// local_max_id must hold GLOBAL vocab ids (vocab_start already added), so ranks with different
// vocab_start/local_vocab are handled: the (value, id) pairs are compared directly, ties -> smaller id.
// num_tokens <= 4096.
void launch_argmax_reduce_2gpu(
    const DualGpuComm& comm,
    int rank,
    const float* local_max_val,
    const int32_t* local_max_id,
    int32_t* global_max_id,
    int num_tokens,
    cudaStream_t stream);

// Merges two descending per-rank top-64 lists per token (vals/ids: [n, 64]) into the global top-64.
// `ids` must be GLOBAL vocab ids so asymmetric shards merge correctly. n may exceed 64 (chunked internally).
void launch_top64_reduce_2gpu(const DualGpuComm& comm, int rank, const float* vals, const int32_t* ids,
                              float* out_vals, int32_t* out_ids, int n, cudaStream_t stream);

void launch_top16_reduce_rank0_2gpu(const DualGpuComm& comm, int rank, const float* vals, const int32_t* ids,
                                    float* out_vals, int32_t* out_ids, int n, cudaStream_t stream);

// Measures sustained device-memory READ bandwidth (GB/s) of device `dev` with a streaming-load kernel.
// Used at init to size heterogeneous TP2 splits. Restores the caller's current device.
float probe_gpu_bandwidth_gbps(int dev);

} // namespace nvb
