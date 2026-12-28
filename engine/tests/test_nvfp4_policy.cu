#include "kernels_nvfp4.cuh"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

using namespace nvb;

template<class F> void rejects(F fn) {
    try { fn(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("Expected invalid_argument");
}

void cpu_tests() {
    const char* names[] = {"baseline", "w4a16_lm_head", "w4a16_kv", "w4a16_kv_lm_head",
        "w4a16_kv_o_lm_head", "w4a16_qkvg_lm_head", "w4a16_attn_lm_head", "w4a16_all"};
    // QG, KV, O, FFN, LM head, FC
    const char* masks[] = {"111111","111101","101111","101101","100101","001101","000101","000000"};
    for (int i = 0; i < 8; ++i) {
        auto policy = static_cast<Nvfp4Policy>(i);
        assert(parse_nvfp4_policy(names[i]) == policy);
        assert(std::string(nvfp4_policy_name(policy)) == names[i]);
        if (i < 2 || i >= 6) assert(parse_nvfp4_policy(names[i], true) == policy);
        else rejects([&]{ parse_nvfp4_policy(names[i], true); });
        auto m = nvfp4_policy_mask(policy);
        std::string bits;
        for (bool b : {m.qg_w4a4, m.kv_w4a4, m.o_w4a4, m.ffn_w4a4, m.lm_head_w4a4, m.fc_w4a4})
            bits += b ? '1' : '0';
        assert(bits == masks[i]);
    }
    const char* env = "NVBLINK_TEST_POLICY";
    unsetenv(env);
    assert(resolve_nvfp4_policy("", env) == Nvfp4Policy::Baseline);
    setenv(env, "w4a16_kv", 1);
    assert(resolve_nvfp4_policy("", env) == Nvfp4Policy::W4A16Kv);
    assert(resolve_nvfp4_policy("baseline", env) == Nvfp4Policy::Baseline);
    rejects([&]{ resolve_nvfp4_policy("", env, true); });
    rejects([&]{ resolve_nvfp4_policy("unknown", env); });
    setenv(env, "unknown", 1);
    rejects([&]{ resolve_nvfp4_policy("baseline", env); });
    unsetenv(env);
}

template<class T> T* alloc(size_t n) {
    T* p;
    CUDA_CHECK(cudaMalloc(&p, sizeof(T) * n));
    return p;
}

void check_bf16_paths(CublasLtRunner& blas, int N) {
    using BF = __nv_bfloat16;
    constexpr int K = 256, max_m = 512;
    const int kd = N == 512 ? 128 : 256;
    const int qd = N / 2 - kd;
    Nvfp4Matrix w;
    w.N = N;
    w.K = K;
    w.num_segments = 4;
    w.weight = alloc<uint8_t>(N*K/2);
    w.scale = alloc<uint8_t>(N*K/16);
    w.seg_ends[0] = qd;
    w.seg_ends[1] = qd + kd;
    w.seg_ends[2] = qd + 2*kd;
    w.seg_ends[3] = N;
    for (int i = 0, start = 0; i < 4; ++i) {
        w.seg_scale2[i] = 0.25f;
        CUDA_CHECK(cudaMemset(w.weight + start*K/2, 0x11*(i+1), (w.seg_ends[i]-start)*K/2));
        start = w.seg_ends[i];
    }
    CUDA_CHECK(cudaMemset(w.scale, 0x38, N*K/16));
    auto x = alloc<BF>(max_m*K), cache = alloc<BF>(N*K), scratch = alloc<BF>(N*K);
    auto y = alloc<BF>(max_m*N), ref = alloc<BF>(max_m*N);
    std::vector<BF> input(max_m*K), result(max_m*N), expected(max_m*N);
    for (int i = 0; i < max_m*K; ++i) input[i] = __float2bfloat16(float(1 + (i/K)%5));
    CUDA_CHECK(cudaMemcpy(x, input.data(), input.size()*sizeof(BF), cudaMemcpyHostToDevice));
    launch_nvfp4_dequant_rows_bf16_unscaled(w, 0, N, cache, nullptr);
    auto compare = [&](int M, int ld) {
        CUDA_CHECK(cudaMemcpy(result.data(), y, M*ld*sizeof(BF), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(expected.data(), ref, M*ld*sizeof(BF), cudaMemcpyDeviceToHost));
        for (int i = 0; i < M*ld; ++i)
            assert(std::abs(__bfloat162float(result[i]) - __bfloat162float(expected[i])) <= 1e-3f);
    };
    auto check_cache = [&](Nvfp4Matrix a, int M, int ld, int offset) {
        CUDA_CHECK(cudaMemset(y, 0, M*ld*sizeof(BF)));
        CUDA_CHECK(cudaMemset(ref, 0, M*ld*sizeof(BF)));
        launch_nvfp4_linear(a, x, y + offset, M, nullptr, 0, blas, nullptr, false, ld);
        a.bf16_cache = nullptr;
        launch_nvfp4_linear(a, x, ref + offset, M, scratch, N*K, blas, nullptr, false, ld);
        compare(M, ld);
    };
    auto cached = w;
    cached.bf16_cache = cache;
    for (int M : {128, 192}) {
        check_cache(cached, M, N, 0);
        auto kv = slice_qkvg_to_kv(cached, qd, kd);
        assert(kv.bf16_cache == cache + qd*K);
        check_cache(kv, M, N, qd);
        auto o = cached;
        o.num_segments = 1;
        o.N = o.seg_ends[0] = qd;
        check_cache(o, M, qd, 0);
    }

    launch_nvfp4_linear(w, x, y, max_m, scratch, N*K, blas, nullptr, false);
    for (int i = 0, start = 0; i < 4; ++i) {
        auto segment = w;
        segment.num_segments = 1;
        segment.N = segment.seg_ends[0] = w.seg_ends[i] - start;
        segment.weight += start*K/2;
        segment.scale += start*K/16;
        launch_nvfp4_linear(segment, x, ref + start, max_m, scratch, N*K, blas, nullptr, false, N);
        start = w.seg_ends[i];
    }
    compare(max_m, N);
    for (auto p : {x,cache,scratch,y,ref}) CUDA_CHECK(cudaFree(p));
    CUDA_CHECK(cudaFree(w.weight));
    CUDA_CHECK(cudaFree(w.scale));
}

void gpu_tests() {
    using BF = __nv_bfloat16;
    constexpr int D = 128, K = 256, N = 4 * D, Mmax = 192, scratch_n = 1 << 20;
    CublasLtRunner blas;
    blas.init(0, nullptr);
    int major;
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0));
    Nvfp4Matrix w;
    w.N = N;
    w.K = K;
    w.num_segments = 4;
    w.weight = alloc<uint8_t>(N*K/2);
    w.scale = alloc<uint8_t>(N*K/16);
    w.scale_swizzled = alloc<uint8_t>(nvfp4_swizzled_scale_bytes(N, K));
    // Dyadic scales and small integer inputs make the accumulation exact in either kernel.
    for (int i = 0; i < 4; ++i) {
        w.seg_ends[i] = (i + 1)*D;
        w.seg_scale2[i] = float(1 << i);
    }
    for (int n = 0; n < N; ++n)
        CUDA_CHECK(cudaMemset(w.weight + n*K/2, 0x11 * (1 + n%4), K/2));
    CUDA_CHECK(cudaMemset(w.scale, 0x38, N*K/16));
    launch_nvfp4_swizzle_scales(w.scale, w.scale_swizzled, N, K, nullptr);
    auto kv = slice_qkvg_to_kv(w, D, D);
    auto x = alloc<BF>(Mmax*K), y = alloc<BF>(Mmax*N), ref = alloc<BF>(Mmax*2*D);
    auto scratch = alloc<BF>(scratch_n);
    std::vector<BF> input(Mmax*K), result(Mmax*N), expected(Mmax*2*D);
    for (int i = 0; i < Mmax*K; ++i) input[i] = __float2bfloat16(float(1 + (i/K)%5));
    CUDA_CHECK(cudaMemcpy(x, input.data(), input.size()*sizeof(BF), cudaMemcpyHostToDevice));
    auto uniform = w;
    uniform.num_segments = 1;
    uniform.seg_ends[0] = N;
    assert(!nvfp4_can_cublaslt_preamax(uniform, Mmax, scratch_n, false));
    for (int M : {64,65,72,73,80,81,96,97,128,192}) {
        bool used = launch_nvfp4_linear(w, x, y, M, scratch, scratch_n, blas, nullptr);
        assert(used == (major == 12 && M > 64));
        CUDA_CHECK(cudaMemset(y, 0, M*N*sizeof(BF)));
        assert(!launch_nvfp4_linear(kv, x, ref, M, scratch, scratch_n, blas, nullptr, false));
        assert(!launch_nvfp4_linear(kv, x, y+D, M, scratch, scratch_n, blas, nullptr, false, N));
        CUDA_CHECK(cudaMemcpy(result.data(), y, M*N*sizeof(BF), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(expected.data(), ref, M*2*D*sizeof(BF), cudaMemcpyDeviceToHost));
        for (int i = 0; i < M; ++i) {
            for (int j = 0; j < N; ++j) {
                bool inside = j >= D && j < 3*D;
                float value = inside ? __bfloat162float(expected[i*2*D+j-D]) : 0.f;
                assert(!inside || value > 0.f);
                assert(__bfloat162float(result[i*N+j]) == value);
            }
        }
    }
    for (auto p : {x,y,ref,scratch}) CUDA_CHECK(cudaFree(p));
    for (auto p : {w.weight,w.scale,w.scale_swizzled}) CUDA_CHECK(cudaFree(p));
    for (int width : {512, 8704}) check_bf16_paths(blas, width);
    {
        auto a = alloc<BF>(128 * 256), b = alloc<BF>(256 * 256), c = alloc<BF>(128 * 256);
        CUDA_CHECK(cudaMemset(a, 0, 128 * 256 * sizeof(BF)));
        CUDA_CHECK(cudaMemset(b, 0, 256 * 256 * sizeof(BF)));
        blas.plan_cache.clear();
        const uint64_t tunes0 = blas.nvfp4_tune_calls;
        blas.enable_autotune = true;
        blas.gemm_bf16_nt(128, 256, 256, a, 256, b, 256, c, 256);
        assert(blas.nvfp4_tune_calls == tunes0 + 1);
        assert(blas.plan_cache.size() == 1);
        blas.enable_autotune = false;
        blas.gemm_bf16_nt(128, 256, 256, a, 256, b, 256, c, 256);
        assert(blas.nvfp4_tune_calls == tunes0 + 1);
        assert(blas.plan_cache.size() == 2);
        for (auto p : {a, b, c}) CUDA_CHECK(cudaFree(p));
    }
    blas.destroy(0);
}

int main(int argc, char** argv) {
    cpu_tests();
    if (argc == 2 && std::string(argv[1]) == "--gpu") gpu_tests();
    else {
        if (argc > 1 && (argc != 2 || std::string(argv[1]) != "--cpu-only")) return 2;
        // Exercise the global veto before any CUDA device query. This flag is cached.
        setenv("NVBLINK_DISABLE_W4A4", "1", 1);
        uint8_t dummy = 0;
        Nvfp4Matrix w;
        w.N = w.K = 128;
        w.scale_swizzled = &dummy;
        assert(!nvfp4_can_cublaslt_preamax(w, 128, 1 << 20));
    }
    std::puts("NVFP4 policy checks passed");
}
