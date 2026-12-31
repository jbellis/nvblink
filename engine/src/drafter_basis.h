// Derived from QEngine v2.7.3 (f5d940a), src/models/glimmer/drafter_basis.h.
// Copyright (c) 2026 Krzysztof Jagus. MIT License: see third_party/QENGINE_LICENSE.
// Modified for nvblink: namespace `nvb`.
//
// The space the rows of the drafter lie in: SCREEN_RANK orthonormal vectors of HID values, the most frequent
// directions of the drafter's last-layer rows over texts of many kinds (made by QEngine's tools/glimmer/draft_basis.py).
// The screened draft head projects each hidden row into it (INT4 `lm_head` slice x basis^T = screen matrix at load).
// The data is part of the program as base64 text (drafter_basis.inc, decoded in drafter_basis.cpp). It belongs to
// ONE drafter checkpoint: compare `DraftBasis::drafter` with the checkpoint mark (`mark_add`); on any mismatch the
// whole head is used.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace nvb {

struct DraftBasis {                                           // 64-byte head, then an INT4-g256 module: codes [rank][width / 2], scales and offsets (FP16)
    char magic[8];                                            // "GLBASIS1"
    int32_t rank, width;
    uint64_t drafter;                                         // mark of its checkpoint (`mark_add` below)
    char rest[40];
    const char* codes() const { return reinterpret_cast<const char*>(this + 1); }
    const char* scales() const { return codes() + static_cast<size_t>(rank) * width / 2; }
    const char* offsets() const { return scales() + static_cast<size_t>(rank) * (width / 256) * 2; }
};
static_assert(sizeof(DraftBasis) == 64, "as the tool writes it");
constexpr int kScreenRank = 768;

// Decoded once (thread-safe). The pointer stays valid for the life of the process.
const DraftBasis* draft_basis();

// Which checkpoint: two of its tensors (norm.weight, the scales of the last layer's down_proj) as words of
// 32 bits, word i times 2 i + 1.
inline uint64_t mark_add(uint64_t h, uint64_t& at, const void* p, size_t bytes) {
    for (size_t i = 0; i < bytes / 4; i++, at++) {
        uint32_t w;
        std::memcpy(&w, static_cast<const char*>(p) + i * 4, 4);
        h += w * (2 * at + 1);
    }
    return h;
}
constexpr const char* kMarkTensors[2] = {"norm.weight", "layers.4.mlp.down_proj.weight_scale"};

}  // namespace nvb
