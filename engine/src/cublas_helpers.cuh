#pragma once

#include "cuda_utils.cuh"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace nvb {

inline double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

struct CudaTimer {
    cudaEvent_t start_ev = nullptr;
    cudaEvent_t stop_ev = nullptr;

    void init() {
        CUDA_CHECK(cudaEventCreate(&start_ev));
        CUDA_CHECK(cudaEventCreate(&stop_ev));
    }

    void destroy() {
        if (start_ev) cudaEventDestroy(start_ev);
        if (stop_ev) cudaEventDestroy(stop_ev);
        start_ev = stop_ev = nullptr;
    }

    void begin(cudaStream_t stream) { CUDA_CHECK(cudaEventRecord(start_ev, stream)); }
    void end(cudaStream_t stream) { CUDA_CHECK(cudaEventRecord(stop_ev, stream)); }

    float elapsed_ms() {
        CUDA_CHECK(cudaEventSynchronize(stop_ev));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start_ev, stop_ev));
        return ms;
    }
};

struct GemmCacheKey {
    int M, N, K, lda, ldb, ldc;
    bool f32_out;
    bool operator==(const GemmCacheKey& o) const = default;
};

struct GemmCacheHash {
    size_t operator()(const GemmCacheKey& k) const noexcept {
        size_t h = static_cast<size_t>(k.M) * 1315423911ULL;
        h ^= static_cast<size_t>(k.N) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.K) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.lda) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.ldb) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.ldc) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.f32_out) * 0x517cc1b727220a95ULL;
        return h;
    }
};

struct CachedLtPlan {
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool valid = false;
};

struct Nvfp4LtKey {
    int M, N, K;
    bool operator==(const Nvfp4LtKey&) const = default;
};

struct Nvfp4LtHash {
    size_t operator()(const Nvfp4LtKey& k) const noexcept {
        size_t h = static_cast<size_t>(k.M) * 1315423911ULL;
        h ^= static_cast<size_t>(k.N) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.K) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

struct CachedNvfp4LtPlan {
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool valid = false;
};

struct CublasLtRunner {
    cublasHandle_t handle = nullptr;
    cublasLtHandle_t lt_handle = nullptr;
    cudaStream_t stream = nullptr;
    void* workspace = nullptr;
    bool enable_autotune = false;
    size_t workspace_size = 32 * 1024 * 1024; // 32 MB
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    mutable std::unordered_map<GemmCacheKey, CachedLtPlan, GemmCacheHash> plan_cache;
    mutable std::unordered_map<Nvfp4LtKey, CachedNvfp4LtPlan, Nvfp4LtHash> nvfp4_plan_cache;
    mutable std::unordered_map<Nvfp4LtKey, cublasLtMatmulAlgo_t, Nvfp4LtHash> nvfp4_algo_cache;
    mutable double nvfp4_tune_s = 0.0;
    mutable uint64_t nvfp4_tune_calls = 0;

    void init(int dev, cudaStream_t s) {
        CUDA_CHECK(cudaSetDevice(dev));
        stream = s;
        CUBLAS_CHECK(cublasCreate(&handle));
        CUBLAS_CHECK(cublasSetStream(handle, stream));
        CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));
        CUBLAS_CHECK(cublasLtCreate(&lt_handle));
        CUDA_CHECK(cudaMalloc(&workspace, workspace_size));
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
    }

    void destroy(int dev) {
        CUDA_CHECK(cudaSetDevice(dev));
        for (auto& kv : plan_cache) {
            if (kv.second.op_desc) cublasLtMatmulDescDestroy(kv.second.op_desc);
            if (kv.second.a_desc) cublasLtMatrixLayoutDestroy(kv.second.a_desc);
            if (kv.second.b_desc) cublasLtMatrixLayoutDestroy(kv.second.b_desc);
            if (kv.second.c_desc) cublasLtMatrixLayoutDestroy(kv.second.c_desc);
        }
        plan_cache.clear();
        for (auto& kv : nvfp4_plan_cache) {
            if (kv.second.op_desc) cublasLtMatmulDescDestroy(kv.second.op_desc);
            if (kv.second.a_desc) cublasLtMatrixLayoutDestroy(kv.second.a_desc);
            if (kv.second.b_desc) cublasLtMatrixLayoutDestroy(kv.second.b_desc);
            if (kv.second.c_desc) cublasLtMatrixLayoutDestroy(kv.second.c_desc);
        }
        nvfp4_plan_cache.clear();
        nvfp4_algo_cache.clear();
        if (ev0) cudaEventDestroy(ev0);
        if (ev1) cudaEventDestroy(ev1);
        ev0 = ev1 = nullptr;
        if (workspace) cudaFree(workspace);
        if (lt_handle) cublasLtDestroy(lt_handle);
        if (handle) cublasDestroy(handle);
        workspace = nullptr;
        lt_handle = nullptr;
        handle = nullptr;
        stream = nullptr;
    }

    const CachedLtPlan* get_or_tune_plan(
        int M, int N, int K,
        int lda_rm, int ldb_rm, int ldc_rm,
        bool f32_out,
        const __nv_bfloat16* A,
        const __nv_bfloat16* B,
        void* C,
        float beta,
        bool allow_tune = true) const {

        GemmCacheKey key{M, N, K, lda_rm, ldb_rm, ldc_rm, f32_out};
        auto it = plan_cache.find(key);
        if (it != plan_cache.end()) {
            return it->second.valid ? &it->second : nullptr;
        }

        CachedLtPlan plan{};
        cudaDataType_t out_type = f32_out ? CUDA_R_32F : CUDA_R_16BF;
        cublasOperation_t opA = CUBLAS_OP_T;
        cublasOperation_t opB = CUBLAS_OP_N;

        if (cublasLtMatmulDescCreate(&plan.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&plan.a_desc, CUDA_R_16BF, K, N, ldb_rm) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&plan.b_desc, CUDA_R_16BF, K, M, lda_rm) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&plan.c_desc, out_type, N, M, ldc_rm) != CUBLAS_STATUS_SUCCESS) {
            if (plan.op_desc) cublasLtMatmulDescDestroy(plan.op_desc);
            if (plan.a_desc) cublasLtMatrixLayoutDestroy(plan.a_desc);
            if (plan.b_desc) cublasLtMatrixLayoutDestroy(plan.b_desc);
            if (plan.c_desc) cublasLtMatrixLayoutDestroy(plan.c_desc);
            plan_cache.emplace(key, CachedLtPlan{});
            return nullptr;
        }

        cublasLtMatmulPreference_t pref = nullptr;
        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size, sizeof(workspace_size)));

        // Never let split-K accumulate partial sums in the BF16 output type (INPLACE / OUTPUT_TYPE
        // schemes): sm_86/sm_89 heuristics otherwise pick them and lose ~2-4x BF16 accuracy.
        {
            const uint32_t red_mask = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
            CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
                pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask, sizeof(red_mask)));
        }

        constexpr int kMaxAlgos = 64;
        cublasLtMatmulHeuristicResult_t results[kMaxAlgos];
        int returned = 0;
        cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
            lt_handle, plan.op_desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc,
            pref, kMaxAlgos, results, &returned);
        cublasLtMatmulPreferenceDestroy(pref);

        if (hs != CUBLAS_STATUS_SUCCESS || returned == 0) {
            cublasLtMatmulDescDestroy(plan.op_desc);
            cublasLtMatrixLayoutDestroy(plan.a_desc);
            cublasLtMatrixLayoutDestroy(plan.b_desc);
            cublasLtMatrixLayoutDestroy(plan.c_desc);
            plan_cache.emplace(key, CachedLtPlan{});
            return nullptr;
        }

        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &cap);

        plan.algo = results[0].algo;
        plan.valid = true;

        // Autotune hot A=8 decode/tree M shapes (including K=5 M=40) + explicit split-K variants
        const bool hot_m = enable_autotune && allow_tune && (M == 4096 || M == 2048 || M == 1024 || M == 512 || M == 256 || M == 176 || M == 128 || M == 64 || M == 32 || M == 24 || M == 16 || M == 8);
        if (cap == cudaStreamCaptureStatusNone && beta == 0.0f && hot_m) {
            std::vector<cublasLtMatmulAlgo_t> candidates;
            candidates.reserve(returned + 12);
            for (int i = 0; i < returned; ++i) {
                if (results[i].state == CUBLAS_STATUS_SUCCESS && results[i].workspaceSize <= workspace_size) {
                    candidates.push_back(results[i].algo);
                }
            }
            // Add explicit split-K variants for top heuristics that support split-K
            const int split_vals[7] = {2, 3, 4, 6, 8, 12, 16};
            int n_base = std::min(returned, 12);
            for (int i = 0; i < n_base; ++i) {
                int split_sup = 0;
                size_t sz = 0;
                if (cublasLtMatmulAlgoCapGetAttribute(&results[i].algo, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT,
                                                      &split_sup, sizeof(split_sup), &sz) == CUBLAS_STATUS_SUCCESS &&
                    split_sup != 0) {
                    for (int sk : split_vals) {
                        cublasLtMatmulAlgo_t a_sk = results[i].algo;
                        if (cublasLtMatmulAlgoConfigSetAttribute(&a_sk, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                                                                 &sk, sizeof(sk)) == CUBLAS_STATUS_SUCCESS) {
                            int red = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
                            cublasLtMatmulAlgoConfigSetAttribute(&a_sk, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                                                                 &red, sizeof(red));
                            cublasLtMatmulHeuristicResult_t chk{};
                            if (cublasLtMatmulAlgoCheck(lt_handle, plan.op_desc, plan.a_desc, plan.b_desc,
                                                        plan.c_desc, plan.c_desc, &a_sk, &chk) == CUBLAS_STATUS_SUCCESS &&
                                chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= workspace_size) {
                                candidates.push_back(a_sk);
                            }
                        }
                    }
                }
            }

            float best_ms = 1e30f;
            const float one = 1.0f, zero = 0.0f;
            for (const auto& cand : candidates) {
                // 1 warmup + 8 timed calls
                cublasStatus_t st = cublasLtMatmul(
                    lt_handle, plan.op_desc, &one, B, plan.a_desc, A, plan.b_desc,
                    &zero, C, plan.c_desc, C, plan.c_desc, &cand, workspace, workspace_size, stream);
                if (st != CUBLAS_STATUS_SUCCESS) continue;
                CUDA_CHECK(cudaEventRecord(ev0, stream));
                for (int r = 0; r < 8; ++r) {
                    st = cublasLtMatmul(
                        lt_handle, plan.op_desc, &one, B, plan.a_desc, A, plan.b_desc,
                        &zero, C, plan.c_desc, C, plan.c_desc, &cand, workspace, workspace_size, stream);
                    if (st != CUBLAS_STATUS_SUCCESS) break;
                }
                if (st != CUBLAS_STATUS_SUCCESS) continue;
                CUDA_CHECK(cudaEventRecord(ev1, stream));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 1e30f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                if (ms < best_ms) {
                    best_ms = ms;
                    plan.algo = cand;
                }
            }
        }

        auto [ins_it, _] = plan_cache.emplace(key, plan);
        return &ins_it->second;
    }

    void gemm_nvfp4_nt(int M, int N, int K,
                       const uint8_t* x_fp4, const uint8_t* x_sf,
                       const uint8_t* w_fp4, const uint8_t* w_sf,
                       const float* d_alpha, const float* d_beta,
                       __nv_bfloat16* y_bf16, cudaStream_t s) {
        const Nvfp4LtKey key{M, N, K};
        auto it = nvfp4_plan_cache.find(key);
        if (it == nvfp4_plan_cache.end()) {
            CachedNvfp4LtPlan plan{};
            const int m = N, n = M, k = K;
            const cublasOperation_t op_a = CUBLAS_OP_T, op_b = CUBLAS_OP_N;
            const cublasLtMatmulMatrixScale_t scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
            const cublasLtPointerMode_t pointer_mode = CUBLASLT_POINTER_MODE_DEVICE;
            CUBLAS_CHECK(cublasLtMatmulDescCreate(&plan.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
            CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
                plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a)));
            CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
                plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b)));
            CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
                plan.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scale_mode, sizeof(scale_mode)));
            CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
                plan.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scale_mode, sizeof(scale_mode)));
            CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
                plan.op_desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pointer_mode, sizeof(pointer_mode)));
            CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
                plan.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_sf, sizeof(w_sf)));
            CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
                plan.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &x_sf, sizeof(x_sf)));
            CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.a_desc, CUDA_R_4F_E2M1, k, m, k));
            CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.b_desc, CUDA_R_4F_E2M1, k, n, k));
            CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.c_desc, CUDA_R_16BF, m, n, m));

            cublasLtMatmulPreference_t pref = nullptr;
            CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
            CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
                pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size, sizeof(workspace_size)));
            cublasLtMatmulHeuristicResult_t results[8];
            int returned = 0;
            const cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
                lt_handle, plan.op_desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc,
                pref, 8, results, &returned);
            CUBLAS_CHECK(cublasLtMatmulPreferenceDestroy(pref));
            if (hs != CUBLAS_STATUS_SUCCESS || returned == 0) {
                cublasLtMatmulDescDestroy(plan.op_desc);
                cublasLtMatrixLayoutDestroy(plan.a_desc);
                cublasLtMatrixLayoutDestroy(plan.b_desc);
                cublasLtMatrixLayoutDestroy(plan.c_desc);
                nvfp4_plan_cache.emplace(key, CachedNvfp4LtPlan{});
                throw std::runtime_error("cuBLASLt NVFP4: no matmul heuristic");
            }

            plan.algo = results[0].algo;
            plan.valid = true;
            static const bool nvfp4_autotune_disabled = []() {
                const char* v = std::getenv("NVBLINK_DISABLE_NVFP4_AUTOTUNE");
                return v != nullptr && v[0] == '1';
            }();
            cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
            CUDA_CHECK(cudaStreamIsCapturing(s, &cap_status));
            const int bucket_m = (M <= 256) ? ((M + 63) & ~63)
                               : (M <= 512) ? ((M + 127) & ~127)
                                            : ((M + 255) & ~255);
            const Nvfp4LtKey algo_key{bucket_m, N, K};
            auto algo_it = nvfp4_algo_cache.find(algo_key);
            // Skip online single-matrix timing for small (<96 MB L2-resident) weights at M <= 128 where
            // L2-hot timing mis-selects split-K algos over cold-optimal results[0], and avoid poisoning
            // canonical 128/192/256 buckets from odd remainders.
            const bool cold_tune_eligible =
                !nvfp4_autotune_disabled && M >= 128 &&
                (M >= 192 || size_t(N) * size_t(K) >= 200000000ULL) &&
                (M >= 256 || (M & 63) == 0);
            if (!nvfp4_autotune_disabled && algo_it != nvfp4_algo_cache.end()) {
                cublasLtMatmulHeuristicResult_t chk{};
                if (cublasLtMatmulAlgoCheck(lt_handle, plan.op_desc, plan.a_desc, plan.b_desc,
                                            plan.c_desc, plan.c_desc, &algo_it->second, &chk) == CUBLAS_STATUS_SUCCESS &&
                    chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= workspace_size) {
                    plan.algo = algo_it->second;
                }
            } else if (cold_tune_eligible && cap_status == cudaStreamCaptureStatusNone && returned > 1) {
                const double t_tune0 = now_ms();
                ++nvfp4_tune_calls;
                float best_ms = 1e30f;
                const int candidates = std::min(returned, 4);
                for (int i = 0; i < candidates; ++i) {
                    if (results[i].state != CUBLAS_STATUS_SUCCESS || results[i].workspaceSize > workspace_size) continue;
                    cublasStatus_t st = cublasLtMatmul(
                        lt_handle, plan.op_desc, d_alpha, w_fp4, plan.a_desc, x_fp4, plan.b_desc,
                        d_beta, y_bf16, plan.c_desc, y_bf16, plan.c_desc,
                        &results[i].algo, workspace, workspace_size, s);
                    if (st != CUBLAS_STATUS_SUCCESS) continue;
                    CUDA_CHECK(cudaEventRecord(ev0, s));
                    for (int iter = 0; iter < 2; ++iter) {
                        st = cublasLtMatmul(
                            lt_handle, plan.op_desc, d_alpha, w_fp4, plan.a_desc, x_fp4, plan.b_desc,
                            d_beta, y_bf16, plan.c_desc, y_bf16, plan.c_desc,
                            &results[i].algo, workspace, workspace_size, s);
                        if (st != CUBLAS_STATUS_SUCCESS) break;
                    }
                    if (st != CUBLAS_STATUS_SUCCESS) continue;
                    CUDA_CHECK(cudaEventRecord(ev1, s));
                    CUDA_CHECK(cudaEventSynchronize(ev1));
                    float ms = 1e30f;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                    if (ms < best_ms) {
                        best_ms = ms;
                        plan.algo = results[i].algo;
                    }
                }
                nvfp4_algo_cache.emplace(algo_key, plan.algo);
                nvfp4_tune_s += (now_ms() - t_tune0) * 1e-3;
            }
            auto [inserted, unused] = nvfp4_plan_cache.emplace(key, plan);
            (void)unused;
            it = inserted;
        }
        CachedNvfp4LtPlan& plan = it->second;
        if (!plan.valid) throw std::runtime_error("cuBLASLt NVFP4: invalid cached matmul plan");
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
            plan.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_sf, sizeof(w_sf)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
            plan.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &x_sf, sizeof(x_sf)));
        CUBLAS_CHECK(cublasLtMatmul(
            lt_handle, plan.op_desc, d_alpha, w_fp4, plan.a_desc, x_fp4, plan.b_desc,
            d_beta, y_bf16, plan.c_desc, y_bf16, plan.c_desc,
            &plan.algo, workspace, workspace_size, s));
    }

    // Row-major C[M, N] = alpha * A[M, K] * B[N, K]^T + beta * C[M, N]
    void gemm_bf16_nt(int M, int N, int K,
                      const __nv_bfloat16* A, int lda_rm,
                      const __nv_bfloat16* B, int ldb_rm,
                      __nv_bfloat16* C, int ldc_rm,
                      float alpha = 1.0f, float beta = 0.0f, bool allow_tune = true) const {
        const CachedLtPlan* plan = get_or_tune_plan(M, N, K, lda_rm, ldb_rm, ldc_rm, false, A, B, C, beta, allow_tune);
        if (plan) {
            CUBLAS_CHECK(cublasLtMatmul(
                lt_handle, plan->op_desc, &alpha,
                B, plan->a_desc, A, plan->b_desc,
                &beta, C, plan->c_desc, C, plan->c_desc,
                &plan->algo, workspace, workspace_size, stream));
            return;
        }
        CUBLAS_CHECK(cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K, &alpha,
            B, CUDA_R_16BF, ldb_rm,
            A, CUDA_R_16BF, lda_rm,
            &beta, C, CUDA_R_16BF, ldc_rm,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // Row-major C[M, N] (FP32) = alpha * A[M, K] (BF16) * B[N, K]^T (BF16) + beta * C[M, N] (FP32)
    void gemm_bf16_nt_f32out(int M, int N, int K,
                             const __nv_bfloat16* A, int lda_rm,
                             const __nv_bfloat16* B, int ldb_rm,
                             float* C, int ldc_rm,
                             float alpha = 1.0f, float beta = 0.0f) const {
        const CachedLtPlan* plan = get_or_tune_plan(M, N, K, lda_rm, ldb_rm, ldc_rm, true, A, B, C, beta);
        if (plan) {
            CUBLAS_CHECK(cublasLtMatmul(
                lt_handle, plan->op_desc, &alpha,
                B, plan->a_desc, A, plan->b_desc,
                &beta, C, plan->c_desc, C, plan->c_desc,
                &plan->algo, workspace, workspace_size, stream));
            return;
        }
        CUBLAS_CHECK(cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K, &alpha,
            B, CUDA_R_16BF, ldb_rm,
            A, CUDA_R_16BF, lda_rm,
            &beta, C, CUDA_R_32F, ldc_rm,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
};

using CublasCtx = CublasLtRunner;

} // namespace nvb
