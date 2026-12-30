#include "verify_plan.hpp"

#include <cassert>
#include <cstdio>

using namespace nvb;

static void check_invariants() {
    const int budgets[] = {1, 2, 3, 4, 5, 7, 8, 12, 15, 16, 17, 20, 24, 32, 63, 64, 127, 128, 129, 192, 256, 384};
    const int overrides[] = {-1, 0, 1, 2, 3, 4, 7, 8, 15, 16, 20, 24, 64, 128, 192, 256, 512};
    size_t checked = 0;

    for (bool sm120 : {false, true}) {
        for (int rb : budgets) {
            for (int ov : overrides) {
                const bool has_ov = ov >= 0;
                const VerifyBudget b = resolve_verify_budget(rb, sm120, has_ov, has_ov ? ov : 0);
                if (has_ov && ov > 0) assert(b.row_budget == std::min(rb, ov));
                else assert(b.row_budget == rb);

                for (int max_nd = 1; max_nd <= 15; ++max_nd) {
                    for (int N = 1; N <= 48; ++N) {
                        for (bool standalone : {false, true}) {
                            const VerifyShape s = plan_verify_shape(N, max_nd, b.row_budget, b.mix_target, standalone);
                            ++checked;
                            if (b.row_budget < 2) {
                                assert(s.lanes == 0);
                                assert(s.max_rows() == 0);
                                continue;
                            }
                            assert(s.lanes >= 1 && s.lanes <= N);
                            assert(s.step_nd >= 1 && s.step_nd <= max_nd);
                            assert(s.max_rows() <= b.row_budget);
                            if (has_ov && ov > 0) assert(s.max_rows() <= ov);
                            if (s.mix_rows > 0) {
                                assert(s.step_nd == 15);
                                assert(s.lanes == N);
                                assert(s.mix_rows % 8 == 0);
                                assert(s.lanes * 8 < s.mix_rows && s.mix_rows < s.lanes * 16);
                            }
                        }
                    }
                }
            }
        }
    }
    std::printf("verify_plan invariants passed (%zu cases)\n", checked);
}

static void check_golden_shapes() {
    // 1. Default SM120 (row_budget=256, unset mix override -> mix_target=128)
    const VerifyBudget sm120 = resolve_verify_budget(256, true, false, 0);
    assert(sm120.row_budget == 256 && sm120.mix_target == 128);
    auto s = plan_verify_shape(8, 15, sm120.row_budget, sm120.mix_target, true);
    assert(s.step_nd == 15 && s.lanes == 8 && s.mix_rows == 0 && s.max_rows() == 128);
    s = plan_verify_shape(9, 15, sm120.row_budget, sm120.mix_target, true);
    assert(s.step_nd == 15 && s.lanes == 9 && s.mix_rows == 128 && s.max_rows() == 128);
    s = plan_verify_shape(15, 15, sm120.row_budget, sm120.mix_target, true);
    assert(s.step_nd == 15 && s.lanes == 15 && s.mix_rows == 128 && s.max_rows() == 128);
    s = plan_verify_shape(16, 15, sm120.row_budget, sm120.mix_target, true);
    assert(s.step_nd == 7 && s.lanes == 16 && s.mix_rows == 0 && s.max_rows() == 128);
    // Standalone 17..19 stay on T=128 (16x8); mixed 17..19 expand up to row_budget.
    s = plan_verify_shape(17, 15, sm120.row_budget, sm120.mix_target, true);
    assert(s.step_nd == 7 && s.lanes == 16 && s.mix_rows == 0 && s.max_rows() == 128);
    s = plan_verify_shape(19, 15, sm120.row_budget, sm120.mix_target, true);
    assert(s.step_nd == 7 && s.lanes == 16 && s.mix_rows == 0 && s.max_rows() == 128);
    s = plan_verify_shape(17, 15, sm120.row_budget, sm120.mix_target, false);
    assert(s.step_nd == 7 && s.lanes == 17 && s.mix_rows == 0 && s.max_rows() == 136);
    s = plan_verify_shape(20, 15, sm120.row_budget, sm120.mix_target, true);
    assert(s.step_nd == 7 && s.lanes == 20 && s.mix_rows == 0 && s.max_rows() == 160);
    s = plan_verify_shape(32, 15, sm120.row_budget, sm120.mix_target, true);
    assert(s.step_nd == 7 && s.lanes == 32 && s.mix_rows == 0 && s.max_rows() == 256);
    s = plan_verify_shape(48, 15, sm120.row_budget, sm120.mix_target, true);
    assert(s.step_nd == 7 && s.lanes == 32 && s.mix_rows == 0 && s.max_rows() == 256);

    // 2. Explicit NVBLINK_DFLASH_MIXED_WIDTH_CAP=128 caps standalone and mixed at 128
    const VerifyBudget cap128 = resolve_verify_budget(256, true, true, 128);
    assert(cap128.row_budget == 128 && cap128.mix_target == 128);
    for (bool standalone : {false, true}) {
        s = plan_verify_shape(20, 15, cap128.row_budget, cap128.mix_target, standalone);
        assert(s.step_nd == 7 && s.lanes == 16 && s.max_rows() == 128);
    }

    // 3. Explicit NVBLINK_DFLASH_MIXED_WIDTH_CAP=0 disables 16/8 shaping, keeps row_budget=256
    const VerifyBudget off = resolve_verify_budget(256, true, true, 0);
    assert(off.row_budget == 256 && off.mix_target == 0);
    s = plan_verify_shape(12, 15, off.row_budget, off.mix_target, true);
    assert(s.step_nd == 15 && s.lanes == 12 && s.mix_rows == 0 && s.max_rows() == 192);

    // 4. Tiny explicit caps (1, 2, 3) never exceed budget
    for (int cap : {1, 2, 3}) {
        const VerifyBudget tiny = resolve_verify_budget(256, true, true, cap);
        for (bool standalone : {false, true}) {
            s = plan_verify_shape(8, 15, tiny.row_budget, tiny.mix_target, standalone);
            if (cap == 1) {
                assert(s.lanes == 0 && s.max_rows() == 0);
            } else {
                assert(s.lanes == 1 && s.step_nd == cap - 1 && s.max_rows() == cap);
            }
        }
    }

    // 5. Default INT4 (row_budget=64, all_sm120=false)
    const VerifyBudget int4 = resolve_verify_budget(64, false, false, 0);
    assert(int4.row_budget == 64 && int4.mix_target == 0);
    s = plan_verify_shape(4, 15, int4.row_budget, int4.mix_target, true);
    assert(s.step_nd == 15 && s.lanes == 4 && s.max_rows() == 64);
    s = plan_verify_shape(8, 15, int4.row_budget, int4.mix_target, true);
    assert(s.step_nd == 7 && s.lanes == 8 && s.max_rows() == 64);
    s = plan_verify_shape(16, 15, int4.row_budget, int4.mix_target, true);
    assert(s.step_nd == 3 && s.lanes == 16 && s.max_rows() == 64);
    s = plan_verify_shape(24, 15, int4.row_budget, int4.mix_target, true);
    assert(s.step_nd == 3 && s.lanes == 16 && s.max_rows() == 64);

    std::printf("verify_plan golden shapes passed\n");
}

int main() {
    check_invariants();
    check_golden_shapes();
    return 0;
}
