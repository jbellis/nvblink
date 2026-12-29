#include "kernels_nvfp4.cuh"
#include "kernels_core.cuh"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

using namespace nvb;

template<class F> void rejects(F fn) {
    try { fn(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("Expected invalid_argument");
}

void cpu_tests() {
    unsetenv("NVBLINK_NVFP4_RESIDUAL");
    assert(resolve_nvfp4_residual_mode("") == Nvfp4ResidualMode::None);
    setenv("NVBLINK_NVFP4_RESIDUAL", "attn", 1);
    assert(resolve_nvfp4_residual_mode("") == Nvfp4ResidualMode::Attn);
    assert(resolve_nvfp4_residual_mode("o") == Nvfp4ResidualMode::OProj);
    rejects([] { parse_nvfp4_residual_mode("all"); });
    unsetenv("NVBLINK_NVFP4_RESIDUAL");
    for (auto key : {"NVBLINK_PREFILL_NVFP4_POLICY", "NVBLINK_VERIFY_NVFP4_POLICY"}) {
        unsetenv(key);
        auto fallback = Nvfp4Policy::W4A16All;
        assert(resolve_phase_policy("", key, fallback) == fallback);
        setenv(key, "w4a16_kv", 1);
        assert(resolve_phase_policy("", key, fallback) == Nvfp4Policy::W4A16Kv);
        assert(resolve_phase_policy("baseline", key, fallback) == Nvfp4Policy::Baseline);
        setenv(key, "bogus", 1);
        rejects([&] { resolve_phase_policy("", key, fallback); });
        unsetenv(key);
    }
    const char* names[] = {"baseline", "w4a16_lm_head", "w4a16_kv", "w4a16_kv_lm_head",
        "w4a16_kv_o_lm_head", "w4a16_qkvg_lm_head", "w4a16_attn_lm_head", "w4a16_all",
        "w4a16_o", "w4a16_o_lm_head"};
    // QG, KV, O, FFN, LM head, FC
    const char* masks[] = {"111111","111101","101111","101101","100101","001101","000101","000000","110111","110101"};
    for (int i = 0; i < 10; ++i) {
        auto policy = static_cast<Nvfp4Policy>(i);
        assert(parse_nvfp4_policy(names[i]) == policy);
        assert(std::string(nvfp4_policy_name(policy)) == names[i]);
        if (i < 2 || i == 6 || i == 7) assert(parse_nvfp4_policy(names[i], true) == policy);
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

    // Scale validation rejects non-positive, non-finite, subnormal, and reciprocal-overflow/subnormal values.
    assert(validate_nvfp4_scale(0.001, "test") == 0.001f);
    assert(validate_nvfp4_scale(4.0, "test") == 4.0f);
    for (double bad : {0.0, -1.0, double(NAN), double(INFINITY), 1e-40, 1e-38, 1e38, 1e40})
        rejects([&]{ validate_nvfp4_scale(bad, "test"); });

    // Static scale provenance: fused-only checkpoint FFN scales stay off generic paths; slice propagates both fields.
    Nvfp4Matrix qkvg{};
    qkvg.K = 256;
    qkvg.N = 512;
    qkvg.num_segments = 4;
    qkvg.input_scale = 0.01f;
    qkvg.input_scale_fused_only = false;
    assert(nvfp4_static_scale(qkvg));
    auto kv_cal = slice_qkvg_to_kv(qkvg, 128, 128);
    assert(kv_cal.input_scale == 0.01f && !kv_cal.input_scale_fused_only && nvfp4_static_scale(kv_cal));
    qkvg.input_scale_fused_only = true;
    assert(!nvfp4_static_scale(qkvg));
    auto kv_ffn = slice_qkvg_to_kv(qkvg, 128, 128);
    assert(kv_ffn.input_scale == 0.01f && kv_ffn.input_scale_fused_only && !nvfp4_static_scale(kv_ffn));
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

// An identity projection makes the exact reference independent of GEMM rounding.
void check_residual(CublasLtRunner& blas) {
    using BF = __nv_bfloat16;
    constexpr int M = 192, K = 256, kd = 128, count = M*K, elems = 1<<20;
    Nvfp4Matrix w;
    w.N = w.K = w.seg_ends[0] = K;
    w.num_segments = 1;
    w.seg_scale2[0] = 1.f;
    w.weight = alloc<uint8_t>(K*K/2);
    w.scale = alloc<uint8_t>(K*K/16);
    w.scale_swizzled = alloc<uint8_t>(nvfp4_swizzled_scale_bytes(K,K));
    std::vector<uint8_t> eye(K*K/2);
    for (int i = 0; i < K; ++i) eye[(i*K+i)/2] = 2 << (4*(i%2));
    CUDA_CHECK(cudaMemcpy(w.weight, eye.data(), eye.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(w.scale, 0x38, K*K/16));
    launch_nvfp4_swizzle_scales(w.scale, w.scale_swizzled, K, K, nullptr);
    auto x = alloc<BF>(count), y = alloc<BF>(count), stack = alloc<BF>(2*count);
    auto scratch = alloc<BF>(elems), gated = alloc<BF>(count), qkvg = alloc<BF>(M*(2*K+2*kd));
    std::vector<BF> input(count);
    for (int i = 0; i < count; ++i)
        input[i] = __float2bfloat16(std::sin(i*.173f) + .31f*std::cos(i*.019f));
    auto upload = [&] {
        CUDA_CHECK(cudaMemcpy(x, input.data(), count*sizeof(BF), cudaMemcpyHostToDevice));
    };
    auto read = [&] {
        std::vector<BF> out(count);
        CUDA_CHECK(cudaMemcpy(out.data(), y, count*sizeof(BF), cudaMemcpyDeviceToHost));
        return out;
    };
    auto run = [&](bool residual, bool two = false) {
        if (residual) {
            assert(nvfp4_can_cublaslt_residual(w, M, elems, true, two));
            launch_cublaslt_nvfp4_residual(w, x, y, M, scratch, elems, blas, nullptr,
                                          stack, {4.f, two, false}, false);
        } else {
            assert(launch_nvfp4_linear(w, x, y, M, scratch, elems, blas, nullptr));
        }
        return read();
    };
    auto rmse = [&](const auto& a, const auto& b) {
        double sum = 0;
        for (int i = 0; i < count; ++i) {
            double d = __bfloat162float(a[i]) - __bfloat162float(b[i]);
            sum += d*d;
        }
        return std::sqrt(sum/count);
    };
    upload();
    auto one = run(false), two = run(true), separate = run(true, true);
    assert(rmse(input, two)*3 < rmse(input, one));
    assert(rmse(two, separate) <= .01*rmse(two, std::vector<BF>(count, __float2bfloat16(0.f))));
    w.input_scale = .001f;
    // Zero gate logits make the sigmoid exactly 1/2, so BF16 staging is exact.
    CUDA_CHECK(cudaMemset(qkvg, 0, M*(2*K+2*kd)*sizeof(BF)));
    launch_attention_gate(qkvg, x, gated, M, K, kd, nullptr);
    launch_cublaslt_nvfp4_residual(w, gated, y, M, scratch, elems, blas, nullptr, stack, {}, false);
    auto unfused = read();
    launch_attention_gate_nvfp4_linear(w, qkvg, x, y, M, kd, scratch, elems, blas, nullptr, stack, {}, true);
    assert(rmse(unfused, read()) == 0);
    one = run(false);
    two = run(true);
    for (int i = count/2; i < count; ++i)
        input[i] = __float2bfloat16(100.f*__bfloat162float(input[i]));
    upload();
    assert(!std::memcmp(one.data(), run(false).data(), count/2*sizeof(BF)));
    assert(!std::memcmp(two.data(), run(true).data(), count/2*sizeof(BF)));
    for (auto p : {x,y,stack,scratch,gated,qkvg}) CUDA_CHECK(cudaFree(p));
    for (auto p : {w.weight,w.scale,w.scale_swizzled}) CUDA_CHECK(cudaFree(p));
}

void check_native_static_scale(CublasLtRunner& blas) {
    using BF = __nv_bfloat16;
    constexpr int M = 128, K = 256, D = 128, N = 4 * D, elems = 1 << 20;
    Nvfp4Matrix w{};
    w.N = N;
    w.K = K;
    w.num_segments = 4;
    w.weight = alloc<uint8_t>(N * K / 2);
    w.scale = alloc<uint8_t>(N * K / 16);
    w.scale_swizzled = alloc<uint8_t>(nvfp4_swizzled_scale_bytes(N, K));
    for (int i = 0; i < 4; ++i) {
        w.seg_ends[i] = (i + 1) * D;
        w.seg_scale2[i] = float(1 << i); // non-uniform -> forces launch_sm120_w4a4
    }
    CUDA_CHECK(cudaMemset(w.weight, 0x22, N * K / 2)); // +1.0 nibbles
    CUDA_CHECK(cudaMemset(w.scale, 0x38, N * K / 16)); // 1.0 FP8 scales
    launch_nvfp4_swizzle_scales(w.scale, w.scale_swizzled, N, K, nullptr);

    auto x = alloc<BF>(M * K), y = alloc<BF>(M * N), scratch = alloc<BF>(elems);
    std::vector<BF> hx(M * K), y_dyn(M * N), y_fused(M * N), y_clip(M * N), y_noclip(M * N);
    for (int m = 0; m < M; ++m) {
        const float amp = (m < M / 2) ? 0.5f : 12.0f;
        for (int k = 0; k < K; ++k) hx[m * K + k] = __float2bfloat16(amp);
    }
    CUDA_CHECK(cudaMemcpy(x, hx.data(), hx.size() * sizeof(BF), cudaMemcpyHostToDevice));

    auto align256 = [](size_t b) { return (b + 255) & ~size_t(255); };
    const size_t row_s2_off = align256(align256(size_t(M) * (K >> 1)) + size_t(M) * (K >> 4));
    auto read_row_scales = [&] {
        std::vector<float> rs(M);
        CUDA_CHECK(cudaMemcpy(rs.data(), reinterpret_cast<const uint8_t*>(scratch) + row_s2_off,
                              M * sizeof(float), cudaMemcpyDeviceToHost));
        return rs;
    };
    auto run_copy = [&](const Nvfp4Matrix& m, std::vector<BF>& out) {
        assert(launch_nvfp4_linear(m, x, y, M, scratch, elems, blas, nullptr));
        CUDA_CHECK(cudaMemcpy(out.data(), y, out.size() * sizeof(BF), cudaMemcpyDeviceToHost));
    };

    // 1. Dynamic baseline: per-row scales differ between low-amp and high-amp halves.
    run_copy(w, y_dyn);
    auto rs_dyn = read_row_scales();
    assert(rs_dyn[0] < rs_dyn[M / 2]);

    // 2. Fused-only checkpoint FFN provenance stays dynamic on both native SM120 and generic cuBLASLt.
    auto w_ffn = w;
    w_ffn.input_scale = 1e-4f;
    w_ffn.input_scale_fused_only = true;
    run_copy(w_ffn, y_fused);
    assert(read_row_scales() == rs_dyn);
    assert(std::memcmp(y_dyn.data(), y_fused.data(), y_dyn.size() * sizeof(BF)) == 0);

    auto w_unif = w;
    w_unif.num_segments = 1;
    w_unif.seg_ends[0] = N;
    w_unif.seg_scale2[0] = 1.0f;
    std::vector<BF> y_lt_dyn(M * N), y_lt_ffn(M * N);
    run_copy(w_unif, y_lt_dyn);
    auto w_unif_ffn = w_unif;
    w_unif_ffn.input_scale = 1e-4f;
    w_unif_ffn.input_scale_fused_only = true;
    run_copy(w_unif_ffn, y_lt_ffn);
    assert(std::memcmp(y_lt_dyn.data(), y_lt_ffn.data(), y_lt_dyn.size() * sizeof(BF)) == 0);

    // 3. Calibrated static scales on native SM120 override every row scale and affect clipped output.
    auto w_clip = w;
    w_clip.input_scale = 1e-4f; // max representable = 2688 * 1e-4 = 0.2688 -> clips both halves
    run_copy(w_clip, y_clip);
    auto rs_clip = read_row_scales();
    for (float s : rs_clip) assert(s == 1e-4f);

    auto w_noclip = w;
    w_noclip.input_scale = 0.05f; // max representable = 134.4 -> exact for 0.5 and 12.0
    run_copy(w_noclip, y_noclip);
    auto rs_noclip = read_row_scales();
    for (float s : rs_noclip) assert(s == 0.05f);

    // Unclipped high-amp row segment 0 output ~= 256 * 12 = 3072; clipped <= 256 * 0.27 ~= 69.
    assert(__bfloat162float(y_noclip[(M / 2) * N]) > 2500.0f);
    assert(__bfloat162float(y_clip[(M / 2) * N]) < 100.0f);
    // Segment 1 has seg_scale2 = 2x segment 0.
    assert(std::abs(__bfloat162float(y_noclip[D]) - 2.0f * __bfloat162float(y_noclip[0])) < 1.0f);

    for (auto p : {x, y, scratch}) CUDA_CHECK(cudaFree(p));
    for (auto p : {w.weight, w.scale, w.scale_swizzled}) CUDA_CHECK(cudaFree(p));
}

void gpu_tests() {
    using BF = __nv_bfloat16;
    constexpr int D = 128, K = 256, N = 4 * D, Mmax = 192, scratch_n = 1 << 20;
    CublasLtRunner blas;
    blas.init(0, nullptr);
    int major;
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0));
    if (major == 12) {
        check_residual(blas);
        check_native_static_scale(blas);
    }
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
    blas.destroy(0);

    // Test CUDA graph capture reuse of tuned plans, cold capture miss retuning, and init_shared isolation.
    {
        cudaStream_t cap_stream = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking));
        CublasLtRunner target_blas, draft_blas;
        target_blas.init(0, cap_stream);
        target_blas.enable_autotune = true;
        draft_blas.init_shared(target_blas);
        draft_blas.enable_autotune = false;

        constexpr int M1 = 192, M2 = 128, N1 = 256, K1 = 256;
        auto a = alloc<BF>(M1 * K1), b = alloc<BF>(N1 * K1), c = alloc<BF>(M1 * N1), c_ref = alloc<BF>(M1 * N1);
        std::vector<BF> ha(M1 * K1), hb(N1 * K1), hc(M1 * N1), href(M1 * N1);
        for (int i = 0; i < M1 * K1; ++i) ha[i] = __float2bfloat16(0.25f * float((i % 7) - 3));
        for (int i = 0; i < N1 * K1; ++i) hb[i] = __float2bfloat16(0.25f * float((i % 5) - 2));
        CUDA_CHECK(cudaMemcpyAsync(a, ha.data(), ha.size() * sizeof(BF), cudaMemcpyHostToDevice, cap_stream));
        CUDA_CHECK(cudaMemcpyAsync(b, hb.data(), hb.size() * sizeof(BF), cudaMemcpyHostToDevice, cap_stream));
        CUDA_CHECK(cudaMemsetAsync(c, 0, M1 * N1 * sizeof(BF), cap_stream));
        CUDA_CHECK(cudaMemsetAsync(c_ref, 0, M1 * N1 * sizeof(BF), cap_stream));

        // 1. Warm M1=192 uncaptured, then capture and replay: must reuse exact tuned plan without retuning.
        target_blas.gemm_bf16_nt(M1, N1, K1, a, K1, b, K1, c_ref, N1);
        assert(target_blas.nvfp4_tune_calls == 1);
        assert(target_blas.plan_cache.size() == 1);
        const CachedLtPlan* warmed = target_blas.get_or_tune_plan(M1, N1, K1, K1, K1, N1, false, a, b, c_ref, 0.0f);
        assert(warmed && warmed->valid && warmed->tuned);
        const cublasLtMatmulAlgo_t warmed_algo = warmed->algo;

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeThreadLocal));
        const CachedLtPlan* cap_plan = target_blas.get_or_tune_plan(M1, N1, K1, K1, K1, N1, false, a, b, c, 0.0f);
        target_blas.gemm_bf16_nt(M1, N1, K1, a, K1, b, K1, c, N1);
        CUDA_CHECK(cudaStreamEndCapture(cap_stream, &graph));
        assert(cap_plan == warmed);
        assert(std::memcmp(&cap_plan->algo, &warmed_algo, sizeof(warmed_algo)) == 0);
        assert(target_blas.nvfp4_tune_calls == 1);
        assert(target_blas.plan_cache.size() == 1);
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(graph));
        CUDA_CHECK(cudaGraphLaunch(exec, cap_stream));
        CUDA_CHECK(cudaStreamSynchronize(cap_stream));
        CUDA_CHECK(cudaMemcpy(hc.data(), c, hc.size() * sizeof(BF), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(href.data(), c_ref, href.size() * sizeof(BF), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < hc.size(); ++i)
            assert(__bfloat162float(hc[i]) == __bfloat162float(href[i]));
        CUDA_CHECK(cudaGraphExecDestroy(exec));

        // 2. Cold capture miss on hot M2=128 must not tune during capture, then retune on next uncaptured call.
        CUDA_CHECK(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeThreadLocal));
        const CachedLtPlan* cold_plan = target_blas.get_or_tune_plan(M2, N1, K1, K1, K1, N1, false, a, b, c, 0.0f);
        target_blas.gemm_bf16_nt(M2, N1, K1, a, K1, b, K1, c, N1);
        CUDA_CHECK(cudaStreamEndCapture(cap_stream, &graph));
        CUDA_CHECK(cudaGraphDestroy(graph));
        assert(cold_plan && cold_plan->valid && !cold_plan->tuned);
        assert(target_blas.nvfp4_tune_calls == 1);
        target_blas.gemm_bf16_nt(M2, N1, K1, a, K1, b, K1, c, N1);
        assert(target_blas.nvfp4_tune_calls == 2);
        const CachedLtPlan* retuned = target_blas.get_or_tune_plan(M2, N1, K1, K1, K1, N1, false, a, b, c, 0.0f);
        assert(retuned && retuned->valid && retuned->tuned);

        // 3. Draft init_shared view stays isolated from target's tuned plans and counters.
        draft_blas.gemm_bf16_nt(M1, N1, K1, a, K1, b, K1, c, N1);
        assert(draft_blas.nvfp4_tune_calls == 0);
        assert(draft_blas.plan_cache.size() == 1);
        assert(target_blas.plan_cache.size() == 2);
        const CachedLtPlan* draft_plan = draft_blas.get_or_tune_plan(M1, N1, K1, K1, K1, N1, false, a, b, c, 0.0f);
        assert(draft_plan && draft_plan->valid && !draft_plan->tuned && draft_plan != warmed);
        CUDA_CHECK(cudaStreamSynchronize(cap_stream));

        draft_blas.destroy(0);
        // Parent runner remains usable after destroying non-owning view.
        target_blas.gemm_bf16_nt(M1, N1, K1, a, K1, b, K1, c, N1);
        CUDA_CHECK(cudaStreamSynchronize(cap_stream));
        target_blas.destroy(0);
        for (auto p : {a, b, c, c_ref}) CUDA_CHECK(cudaFree(p));
        CUDA_CHECK(cudaStreamDestroy(cap_stream));
    }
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
