#pragma once

#include <algorithm>

namespace nvb {

struct VerifyBudget {
    int row_budget = 0; // Hard cap on target verify rows per speculative step (<2 disables speculation).
    int mix_target = 0; // Target row count for 16/8 width shaping (0 disables shaping).
};

struct VerifyShape {
    int step_nd = 0;   // Draft length passed to DFlash-2 (1..max_nd) when lanes > 0.
    int lanes = 0;     // Number of lanes to verify (0 when row_budget < 2 or N <= 0).
    int mix_rows = 0;  // Non-zero only for 16/8 mixed-width batches (equals mix_target).

    constexpr int max_rows() const {
        return lanes <= 0 ? 0 : (mix_rows > 0 ? mix_rows : lanes * (step_nd + 1));
    }
};

// Resolves the single hard verify-row budget and optional 16/8 shaping target:
// - Unset override: keeps row_budget, sets mix_target = all_sm120 ? min(128, row_budget) : 0.
// - Explicit 0: disables 16/8 shaping and standalone cliff avoidance, keeping row_budget.
// - Explicit positive v: narrows the hard row_budget = min(row_budget, v) and sets mix_target = row_budget
//   (shaping activates only when mix_target >= 16 and divisible by 8; smaller/unaligned limits still bind uniform verify).
constexpr VerifyBudget resolve_verify_budget(int row_budget, bool all_sm120,
                                             bool has_mix_override, int mix_override) {
    if (!has_mix_override) {
        return {row_budget, all_sm120 ? std::min(128, row_budget) : 0};
    }
    if (mix_override <= 0) {
        return {row_budget, 0};
    }
    const int eff = std::min(row_budget, mix_override);
    return {eff, eff};
}

// Pure verify batch-shape planner.
// Guarantees: when row_budget >= 2 and N >= 1 and max_nd >= 1,
//   1 <= lanes <= N, 1 <= step_nd <= max_nd, max_rows() <= row_budget,
//   and when mix_rows > 0: lanes * 8 < mix_rows < lanes * 16 and mix_rows % 8 == 0.
constexpr VerifyShape plan_verify_shape(int N, int max_nd, int row_budget,
                                        int mix_target, bool standalone) {
    if (N <= 0 || max_nd < 1 || row_budget < 2) return {};
    const int clamped_mix = std::min(mix_target, row_budget);
    const bool shaped = clamped_mix >= 16 && (clamped_mix % 8 == 0) && max_nd >= 7;
    // Standalone SM120 verify avoids crossing the T=128 M-tile cliff for 1..3 overflow lanes (17..19).
    const int budget = (standalone && shaped && clamped_mix == 128 && N >= 17 && N <= 19)
                       ? 128 : row_budget;
    if (shaped && max_nd >= 15 && N > clamped_mix / 16 && N < clamped_mix / 8) {
        return {15, N, clamped_mix};
    }
    int width = std::min({4, max_nd + 1, budget});
    if (max_nd >= 15 && N <= (shaped ? clamped_mix : budget) / 16) {
        width = 16;
    } else if (max_nd >= 7 && (shaped || budget >= 128 || N <= budget / 8)) {
        width = 8;
    }
    return {width - 1, std::min(N, budget / width), 0};
}

} // namespace nvb
