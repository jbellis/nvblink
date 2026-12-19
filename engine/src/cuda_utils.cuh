#pragma once

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#define CUDA_CHECK(expr)                                                                   \
    do {                                                                                   \
        cudaError_t _err = (expr);                                                         \
        if (_err != cudaSuccess) {                                                         \
            char _buf[512];                                                                \
            std::snprintf(_buf, sizeof(_buf), "CUDA error %d (%s) at %s:%d in %s",         \
                          int(_err), cudaGetErrorString(_err), __FILE__, __LINE__, #expr); \
            throw std::runtime_error(_buf);                                                \
        }                                                                                  \
    } while (0)

#define CUBLAS_CHECK(expr)                                                                 \
    do {                                                                                   \
        cublasStatus_t _st = (expr);                                                       \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                                \
            char _buf[512];                                                                \
            std::snprintf(_buf, sizeof(_buf), "cuBLAS error %d at %s:%d in %s",            \
                          int(_st), __FILE__, __LINE__, #expr);                            \
            throw std::runtime_error(_buf);                                                \
        }                                                                                  \
    } while (0)

#define CUDA_CHECK_LAUNCH() CUDA_CHECK(cudaGetLastError())

namespace nvb {

#ifdef __CUDACC__
#define NVB_HD_FN __host__ __device__
#else
#define NVB_HD_FN
#endif

NVB_HD_FN constexpr int ceil_div(int a, int b) { return (a + b - 1) / b; }
NVB_HD_FN constexpr size_t ceil_div_sz(size_t a, size_t b) { return (a + b - 1) / b; }

inline size_t align_up(size_t n, size_t align = 256) {
    return (n + align - 1) & ~(align - 1);
}

struct DeviceArena {
    int device_id = 0;
    uint8_t* base = nullptr;
    size_t capacity = 0;
    size_t offset = 0;

    void init(int dev, size_t bytes) {
        device_id = dev;
        CUDA_CHECK(cudaSetDevice(dev));
        CUDA_CHECK(cudaMalloc(&base, bytes));
        capacity = bytes;
        offset = 0;
    }

    void destroy() {
        if (base) {
            cudaSetDevice(device_id);
            cudaFree(base);
            base = nullptr;
        }
        capacity = 0;
        offset = 0;
    }

    void reset() { offset = 0; }

    template <typename T>
    T* alloc(size_t count, size_t align = 256) {
        size_t start = align_up(offset, align);
        size_t need = start + count * sizeof(T);
        if (need > capacity) {
            throw std::runtime_error("DeviceArena OOM: need " + std::to_string(need) +
                                     " > cap " + std::to_string(capacity));
        }
        offset = need;
        return reinterpret_cast<T*>(base + start);
    }

    size_t used_bytes() const { return offset; }
};

} // namespace nvb
