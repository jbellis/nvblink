// Standalone hardware probe: device specs, measured HBM bandwidth, P2P matrix and
// DualGpuComm AllReduce latency.   usage: hw_probe [dev0 dev1]
#include "comm.cuh"
#include "cublas_helpers.cuh"
#include "cuda_utils.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace nvb;

namespace {

__global__ void bw_copy_kernel(const float4* __restrict__ src, float4* __restrict__ dst, size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) dst[i] = src[i];
}

double measure_copy_gbps(int d, int sm_count) {
    CUDA_CHECK(cudaSetDevice(d));
    const size_t bytes = 256ull * 1024 * 1024;
    const size_t n_vec = bytes / sizeof(float4);
    float4 *a = nullptr, *b = nullptr;
    CUDA_CHECK(cudaMalloc(&a, bytes));
    CUDA_CHECK(cudaMalloc(&b, bytes));
    CUDA_CHECK(cudaMemset(a, 1, bytes));
    const int blocks = sm_count * 8;
    bw_copy_kernel<<<blocks, 256>>>(a, b, n_vec);
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0));
    constexpr int kIters = 20;
    for (int it = 0; it < kIters; ++it) bw_copy_kernel<<<blocks, 256>>>(a, b, n_vec);
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(a);
    cudaFree(b);
    return (static_cast<double>(kIters) * 2.0 * bytes) / (static_cast<double>(ms) * 1e6);
}

} // namespace

int main(int argc, char** argv) {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    std::printf("CUDA device count: %d\n\n", count);

    std::vector<cudaDeviceProp> props(count);
    for (int d = 0; d < count; ++d) {
        CUDA_CHECK(cudaGetDeviceProperties(&props[d], d));
        const cudaDeviceProp& p = props[d];
        int mem_clk_khz = 0;
        cudaDeviceGetAttribute(&mem_clk_khz, cudaDevAttrMemoryClockRate, d);
        const double theo_gbs = 2.0 * (static_cast<double>(mem_clk_khz) * 1e3) * (p.memoryBusWidth / 8.0) / 1e9;
        const float read_gbs = probe_gpu_bandwidth_gbps(d);
        const double copy_gbs = measure_copy_gbps(d, p.multiProcessorCount);
        std::printf("GPU %d: %s | SM %d.%d | %d SMs | L2 %.1f MB | VRAM %.1f GB | bus %d-bit\n", d, p.name, p.major,
                    p.minor, p.multiProcessorCount, p.l2CacheSize / (1024.0 * 1024.0),
                    p.totalGlobalMem / (1024.0 * 1024.0 * 1024.0), p.memoryBusWidth);
        std::printf("       HBM/GDDR: theoretical %.0f GB/s | measured read %.1f GB/s | measured copy (R+W) %.1f GB/s\n",
                    theo_gbs, read_gbs, copy_gbs);
    }

    std::printf("\nPeer-to-peer access matrix (row can access column):\n     ");
    for (int j = 0; j < count; ++j) std::printf(" G%d", j);
    std::printf("\n");
    for (int i = 0; i < count; ++i) {
        std::printf("G%d:  ", i);
        for (int j = 0; j < count; ++j) {
            if (i == j) {
                std::printf("  -");
                continue;
            }
            int can = 0;
            CUDA_CHECK(cudaDeviceCanAccessPeer(&can, i, j));
            std::printf("  %d", can);
        }
        std::printf("\n");
    }

    if (count < 2) return 0;

    // Pair for the AllReduce benchmark: explicit args, else the two newest architectures.
    int d0 = 0, d1 = 1;
    if (argc >= 3) {
        d0 = std::atoi(argv[1]);
        d1 = std::atoi(argv[2]);
        if (d0 < 0 || d1 < 0 || d0 >= count || d1 >= count || d0 == d1) {
            std::fprintf(stderr, "invalid device pair %d %d\n", d0, d1);
            return 1;
        }
    } else {
        std::vector<int> order(count);
        for (int i = 0; i < count; ++i) order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return props[a].major * 10 + props[a].minor > props[b].major * 10 + props[b].minor;
        });
        d0 = std::min(order[0], order[1]);
        d1 = std::max(order[0], order[1]);
    }

    DualGpuComm comm;
    comm.init(d0, d1, 16 * 6656 * sizeof(__nv_bfloat16));
    std::printf("\nDualGpuComm(%d, %d): p2p_enabled=%d\n", d0, d1, comm.p2p_enabled ? 1 : 0);

    cudaStream_t s0, s1;
    __nv_bfloat16 *x0, *x1;
    const size_t max_elems = 16 * 6656;
    CUDA_CHECK(cudaSetDevice(d0));
    CUDA_CHECK(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking));
    CUDA_CHECK(cudaMalloc(&x0, max_elems * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(x0, 0, max_elems * sizeof(__nv_bfloat16)));
    cudaEvent_t a0, a1;
    CUDA_CHECK(cudaEventCreate(&a0));
    CUDA_CHECK(cudaEventCreate(&a1));
    CUDA_CHECK(cudaSetDevice(d1));
    CUDA_CHECK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
    CUDA_CHECK(cudaMalloc(&x1, max_elems * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(x1, 0, max_elems * sizeof(__nv_bfloat16)));

    for (int elems : {6656, 16 * 6656}) {
        auto issue = [&] {
            CUDA_CHECK(cudaSetDevice(d0));
            launch_allreduce_bf16_2gpu(comm, 0, x0, x0, elems, s0);
            CUDA_CHECK(cudaSetDevice(d1));
            launch_allreduce_bf16_2gpu(comm, 1, x1, x1, elems, s1);
        };
        for (int w = 0; w < 50; ++w) issue();
        CUDA_CHECK(cudaSetDevice(d0));
        CUDA_CHECK(cudaStreamSynchronize(s0));
        CUDA_CHECK(cudaSetDevice(d1));
        CUDA_CHECK(cudaStreamSynchronize(s1));

        constexpr int kIters = 500;
        CUDA_CHECK(cudaSetDevice(d0));
        CUDA_CHECK(cudaEventRecord(a0, s0));
        for (int it = 0; it < kIters; ++it) issue();
        CUDA_CHECK(cudaSetDevice(d0));
        CUDA_CHECK(cudaEventRecord(a1, s0));
        CUDA_CHECK(cudaEventSynchronize(a1));
        CUDA_CHECK(cudaSetDevice(d1));
        CUDA_CHECK(cudaStreamSynchronize(s1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, a0, a1));
        const double us = static_cast<double>(ms) * 1000.0 / kIters;
        std::printf("  AllReduce BF16 elems=%7d (%6.1f KB, T=%2d): %.2f us/call  (x104 calls/token = %.2f ms)\n", elems,
                    elems * 2.0 / 1024.0, elems / 6656, us, us * 104.0 / 1000.0);
    }

    CUDA_CHECK(cudaSetDevice(d0));
    cudaFree(x0);
    cudaStreamDestroy(s0);
    cudaEventDestroy(a0);
    cudaEventDestroy(a1);
    CUDA_CHECK(cudaSetDevice(d1));
    cudaFree(x1);
    cudaStreamDestroy(s1);
    comm.destroy();
    return 0;
}
