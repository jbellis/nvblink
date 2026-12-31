// CPU unit test for the SM86+ INT4/INT8 KV layout and scalar codec (kv_int8_layout.hpp).
#include "kv_int8_layout.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace nvb;

static_assert(global_block_bytes_int8(1) == 66560);
static_assert(global_block_bytes_int8(2) == 133120);
static_assert(local_slot_bytes_int8(1) == 21415680);
static_assert(local_slot_bytes_int8(2) == 42831360);
static_assert(local_tail_bytes_int8(2048, 1) == 21086208);
static_assert(local_tail_bytes_int8(100000, 1) == 21086208);
static_assert(local_tail_bytes_int8(2048, 2) == 42172416);
static_assert(local_tail_bytes_int8(0, 1) == 0);
static_assert(kv_i8_plane_bytes(2080, 1) == 274560);
static_assert(tree_plane_bytes_int8(128, 1) == 52ull * 132 * 128);
static_assert(global_block_bytes_int8(1) * 100 < 212992ull * 100 / 3);  // > 3.2x smaller than FP16

static void check(bool ok, const char* what, int line) {
    if (!ok) { std::fprintf(stderr, "FAIL line %d: %s\n", line, what); std::exit(1); }
}
#define CHECK(c) check((c), #c, __LINE__)

// Packed two-halfword widening exactly as the device does it (bias keeps every half unsigned).
static void widen_packed(uint32_t nib4, uint32_t word, uint32_t out[2]) {
    const uint32_t m = word & 0x1fffu;
    const uint32_t cb = uint32_t(int32_t(word) >> 16) + 32768u;
    const uint32_t bias = (cb & 0xffffu) * 0x10001u;
    const uint32_t p0 = (nib4 & 0x000f000fu) * m + bias;        // bytes 0, 2
    const uint32_t p1 = ((nib4 >> 8) & 0x000f000fu) * m + bias; // bytes 1, 3
    // high byte of each half is (v+32768)>>8 = int8 + 128
    auto perm = [](uint32_t x, uint32_t y) {
        return (((x >> 8) & 0xffu)) | (((y >> 8) & 0xffu) << 8) | (((x >> 24) & 0xffu) << 16) | (((y >> 24) & 0xffu) << 24);
    };
    out[0] = perm(p0, p1) ^ 0x80808080u;
    (void)out[1];
}

static void test_codec_case(const std::vector<float>& x, bool is_v, const char* name) {
    uint8_t rec[80];
    int8_t q[128];
    kv_g4_encode(x.data(), is_v, rec);
    const float S = kv_g4_widen(rec, q);
    CHECK(kv_finite(S) && S > 0.0f);
    if (is_v) CHECK(S >= kKvVFloor);
    float amax = 0;
    for (float v : x) amax = std::max(amax, std::fabs(v));
    for (int e = 0; e < 128; ++e) {
        const int g = e >> 5, j = e & 15, hi = (e >> 4) & 1, byte = rec[16 * g + j];
        const int raw = kv_g4_widen_one(kv_g4_load_word(rec, g), hi ? (byte >> 4) : (byte & 15));
        CHECK(raw >= -127 && raw <= 127 && raw == q[e]);
    }
    // reconstruction error: half a group step plus row-scale rounding
    for (int g = 0; g < 4; ++g) {
        float lo = x[32 * g], hi = x[32 * g];
        for (int j = 1; j < 32; ++j) { lo = std::min(lo, x[32 * g + j]); hi = std::max(hi, x[32 * g + j]); }
        float d, o;
        kv_g4_group_params(lo, hi, &d, &o);
        for (int j = 0; j < 32; ++j) {
            const float xr = S * float(q[32 * g + j]);
            const float tol = 0.5f * d * 1.01f + 1.6f * S + 1e-6f + 2.0f * std::fabs(o * d) * (1.0f / 2048.0f);
            if (std::fabs(xr - x[32 * g + j]) > tol + std::fabs(x[32 * g + j]) * 2e-3f) {
                std::fprintf(stderr, "%s: g=%d j=%d x=%g rec=%g S=%g d=%g o=%g\n", name, g, j, x[32 * g + j], xr, S, d, o);
                CHECK(false);
            }
        }
    }
    // packed widening parity incl. signed carry
    uint32_t w[4];
    for (int g = 0; g < 4; ++g) w[g] = kv_g4_load_word(rec, g);
    for (int g = 0; g < 4; ++g)
        for (int jq = 0; jq < 4; ++jq) {
            uint32_t nib;
            std::memcpy(&nib, rec + 16 * g + 4 * jq, 4);
            uint32_t lo[2], hi[2];
            widen_packed(nib & 0x0f0f0f0fu, w[g], lo);
            widen_packed((nib >> 4) & 0x0f0f0f0fu, w[g], hi);
            for (int e = 0; e < 4; ++e) {
                CHECK(int8_t((lo[0] >> (8 * e)) & 0xff) == q[32 * g + 4 * jq + e]);
                CHECK(int8_t((hi[0] >> (8 * e)) & 0xff) == q[32 * g + 16 + 4 * jq + e]);
            }
        }
    // INT8 encode/decode
    int8_t q8[128];
    const float s8 = kv_i8_encode(x.data(), is_v, q8);
    for (int e = 0; e < 128; ++e) CHECK(std::fabs(s8 * q8[e] - x[e]) <= 0.5f * s8 * 1.001f + 1e-30f || std::abs(q8[e]) == 127);
    CHECK(s8 >= amax / 127.0f * 0.999f);
    if (is_v) CHECK(s8 >= kKvVFloor);
    int8_t qq[128];
    const float sq = kv_q_encode(x.data(), qq);
    for (int e = 0; e < 128; ++e) CHECK(std::fabs(sq * qq[e] - x[e]) <= 0.5f * sq * 1.001f + 1e-30f);
}

static void test_codec() {
    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(128);
    for (int v = 0; v < 2; ++v) {
        std::fill(x.begin(), x.end(), 0.0f);
        test_codec_case(x, v, "zeros");
        std::fill(x.begin(), x.end(), -3.25f);
        test_codec_case(x, v, "neg-const");
        std::fill(x.begin(), x.end(), 7.5f);
        test_codec_case(x, v, "pos-const");
        std::fill(x.begin(), x.end(), 30000.0f);  // near-constant huge group
        x[5] = 30000.5f;
        test_codec_case(x, v, "huge-const");
        for (int g = 0; g < 4; ++g) for (int j = 0; j < 32; ++j) x[32 * g + j] = (g == 1 ? 1000.0f : 0.0f) + 1e-3f * (j & 1);
        test_codec_case(x, v, "const+tiny");
        for (int i = 0; i < 128; ++i) x[i] = nd(rng);
        x[17] = 5000.0f;
        x[99] = -4000.0f;
        test_codec_case(x, v, "outliers");
        for (int i = 0; i < 128; ++i) x[i] = float((i % 16) - 8) * 0.5f;  // exact grid, near ties
        test_codec_case(x, v, "grid");
        for (int i = 0; i < 128; ++i) x[i] = (float(i % 16) + 0.5f) / 15.0f;  // x/d exactly at .5 ties
        test_codec_case(x, v, "ties");
        for (int i = 0; i < 128; ++i) x[i] = 1e-12f * nd(rng);
        test_codec_case(x, v, "tiny");
        for (int i = 0; i < 128; ++i) x[i] = 60000.0f * nd(rng);
        test_codec_case(x, v, "huge-random");
        for (int trial = 0; trial < 4000; ++trial) {
            const float amp = std::pow(10.0f, float(int(rng() % 9)) - 4.0f);
            for (int i = 0; i < 128; ++i) x[i] = amp * (nd(rng) + (trial % 3 == 0 ? 3.0f : 0.0f));
            if (trial % 5 == 0) for (int i = 0; i < 32; ++i) x[32 * (trial % 4) + i] = amp * 2.0f;
            test_codec_case(x, v, "random");
        }
    }
    // Exhaustive widening: every nibble x scaled word of a plausible range matches the scalar rule.
    for (int m = 1; m < 4400; m += 7)
        for (int c = -32500; c <= 32500; c += 97) {
            const uint32_t word = uint32_t(m) | (uint32_t(c + 128) << 16);
            const int cs = int32_t(word) >> 16;
            for (int a = 0; a < 16; ++a) {
                const int want = (m * a + cs) >> 8;
                if (want < -128 || want > 127) continue;
                uint32_t out[2];
                widen_packed(uint32_t(a) | (uint32_t((a + 3) & 15) << 16), word, out);
                CHECK(int8_t(out[0] & 0xff) == int8_t(want));
            }
        }
}

static void test_offsets() {
    for (int H = 1; H <= 2; ++H) {
        // Global block: records tile [0, 66560 H) exactly once.
        std::vector<uint8_t> cover(global_block_bytes_int8(H) * 2, 0);
        for (int layer = 0; layer < 13; ++layer)
            for (int kv = 0; kv < 2; ++kv)
                for (int tok = 0; tok < 32; ++tok)
                    for (int h = 0; h < H; ++h) {
                        const size_t off = global_record_off_int8(1, layer, kv, tok, h, H);
                        CHECK(off >= global_block_bytes_int8(H));
                        CHECK(off + 80 <= 2 * global_block_bytes_int8(H));
                        for (int b = 0; b < 80; ++b) { CHECK(cover[off + b] == 0); cover[off + b] = 1; }
                    }
        for (size_t b = 0; b < global_block_bytes_int8(H); ++b) CHECK(cover[global_block_bytes_int8(H) + b] == 1);
        // Ring slot planes: data + scale regions tile every byte once.
        std::vector<uint8_t> rc(local_plane_bytes_int8(H), 0);
        for (int r = 0; r < kKvLocalRingStride; ++r)
            for (int h = 0; h < H; ++h) {
                const size_t i = plane_row_index(r, h, H);
                for (int b = 0; b < 128; ++b) { CHECK(rc[kv_i8_data_off(i) + b] == 0); rc[kv_i8_data_off(i) + b] = 1; }
                for (int b = 0; b < 4; ++b) { CHECK(rc[kv_i8_scale_off(kKvLocalRingStride, H, i) + b] == 0); rc[kv_i8_scale_off(kKvLocalRingStride, H, i) + b] = 1; }
            }
        for (uint8_t v : rc) CHECK(v == 1);
        CHECK(ring_plane_off_int8(3, 38, 1, H) + local_plane_bytes_int8(H) == local_slot_bytes_int8(H) * 4);
        CHECK(global_plane_off_int8(7, 12, 1, H) + global_plane_bytes_int8(H) == global_block_bytes_int8(H) * 8);
        CHECK(tail_plane_off_int8(38, 1, 2048, H) + kv_i8_plane_bytes(2048, H) == local_tail_bytes_int8(2048, H));
    }
    CHECK(ring_row_of_pos(2079) == 2079 && ring_row_of_pos(2080) == 0 && ring_row_of_pos(2080 * 3 + 5) == 5);
}

static void test_partial() {
    const int ns[] = {0, 1, 15, 16, 17, 31, 32};
    for (int H = 1; H <= 2; ++H)
        for (int n : ns) {
            const size_t bb = global_block_bytes_int8(H);
            std::vector<uint8_t> src(bb), dst(bb, 0xee);
            for (size_t i = 0; i < bb; ++i) src[i] = uint8_t((i * 131 + 7) & 0xff);
            const KvPartialCopy c = global_partial_copy_int8(n, H);
            CHECK(c.pitch == 2560u * H && c.height == 26 && c.width == size_t(n) * 80 * H);
            if (n == 0) CHECK(c.width == 0);
            for (int row = 0; row < c.height; ++row) std::memcpy(dst.data() + row * c.pitch, src.data() + row * c.pitch, c.width);
            std::vector<uint8_t> expect(bb, 0xee);
            for (int layer = 0; layer < 13; ++layer)
                for (int kv = 0; kv < 2; ++kv)
                    for (int tok = 0; tok < n; ++tok)
                        for (int h = 0; h < H; ++h) {
                            const size_t off = global_record_off_int8(0, layer, kv, tok, h, H);
                            std::memcpy(&expect[off], &src[off], 80);
                        }
            CHECK(dst == expect);
        }
}

static void fill_ring_rows(std::vector<uint8_t>& ring, int slot, int H, int len, int stamp) {
    for (int layer = 0; layer < 39; ++layer)
        for (int kv = 0; kv < 2; ++kv) {
            uint8_t* p = ring.data() + size_t(slot) * local_slot_bytes_int8(H) + ring_plane_off_int8(0, layer, kv, H);
            for (int pos = 0; pos < len; ++pos)
                for (int h = 0; h < H; ++h) {
                    const size_t i = plane_row_index(ring_row_of_pos(pos), h, H);
                    for (int b = 0; b < 128; ++b) p[kv_i8_data_off(i) + b] = uint8_t(pos * 7 + h * 3 + layer + kv + b + stamp);
                    const float s = float(pos) + 0.25f * h + float(layer) + stamp;
                    std::memcpy(p + kv_i8_scale_off(kKvLocalRingStride, H, i), &s, 4);
                }
        }
}

static void test_ring_tail() {
    const int lens[] = {1, 2, 15, 31, 32, 33, 2047, 2048, 2049, 2079, 2080, 2081, 2111, 4160, 4161 + 31, 5000, 7 * 2080 + 2079};
    for (int H = 1; H <= 2; ++H) {
        std::vector<uint8_t> ring(local_slot_bytes_int8(H) * 2, 0);
        std::vector<uint8_t> stage(local_tail_bytes_int8(100000, H));
        for (int len : lens) {
            std::fill(ring.begin(), ring.end(), 0);
            fill_ring_rows(ring, 0, H, len, 3);  // slot 0 holds positions 0..len-1 (older rows overwritten by wrap)
            const int n = int(local_tail_rows_int8(len));
            std::fill(stage.begin(), stage.end(), 0xab);
            copy_local_tail_int8_host(ring.data(), stage.data(), 0, len, H, false);
            // stage rows chronological
            for (int layer : {0, 17, 38})
                for (int kv = 0; kv < 2; ++kv) {
                    const uint8_t* sp = stage.data() + tail_plane_off_int8(layer, kv, n, H);
                    for (int i = 0; i < n; ++i)
                        for (int h = 0; h < H; ++h) {
                            const int pos = len - n + i;
                            const size_t si = plane_row_index(i, h, H);
                            float s;
                            std::memcpy(&s, sp + kv_i8_scale_off(size_t(n), H, si), 4);
                            CHECK(s == float(pos) + 0.25f * h + float(layer) + 3);
                            CHECK(sp[kv_i8_data_off(si)] == uint8_t(pos * 7 + h * 3 + layer + kv + 0 + 3));
                            CHECK(sp[kv_i8_data_off(si) + 127] == uint8_t(pos * 7 + h * 3 + layer + kv + 127 + 3));
                        }
                }
            // restore into slot 1 and compare the covered rows; untouched rows stay zero
            copy_local_tail_int8_host(ring.data(), stage.data(), 1, len, H, true);
            for (int layer = 0; layer < 39; ++layer)
                for (int kv = 0; kv < 2; ++kv) {
                    const uint8_t* a = ring.data() + ring_plane_off_int8(0, layer, kv, H);
                    const uint8_t* b = ring.data() + local_slot_bytes_int8(H) + ring_plane_off_int8(0, layer, kv, H);
                    std::vector<char> covered(kKvLocalRingStride, 0);
                    for (int i = 0; i < n; ++i) covered[ring_row_of_pos(len - n + i)] = 1;
                    for (int r = 0; r < kKvLocalRingStride; ++r)
                        for (int h = 0; h < H; ++h) {
                            const size_t i = plane_row_index(r, h, H);
                            if (covered[r]) {
                                CHECK(std::memcmp(a + kv_i8_data_off(i), b + kv_i8_data_off(i), 128) == 0);
                                CHECK(std::memcmp(a + kv_i8_scale_off(kKvLocalRingStride, H, i), b + kv_i8_scale_off(kKvLocalRingStride, H, i), 4) == 0);
                            } else {
                                for (int bb = 0; bb < 128; ++bb) CHECK(b[kv_i8_data_off(i) + bb] == 0);
                                for (int bb = 0; bb < 4; ++bb) CHECK(b[kv_i8_scale_off(kKvLocalRingStride, H, i) + bb] == 0);
                            }
                        }
                }
        }
    }
}

static_assert(!kv_int8_device_ok(7, 5) && !kv_int8_device_ok(8, 0) &&
              kv_int8_device_ok(8, 6) && kv_int8_device_ok(8, 7) && kv_int8_device_ok(8, 9) &&
              !kv_int8_device_ok(9, 0) && !kv_int8_device_ok(10, 0) && !kv_int8_device_ok(12, 0),
              "kv_int8_device_ok must enable only compute capability 8.6/8.7/8.9");

int main() {
    test_codec();
    test_offsets();
    test_partial();
    test_ring_tail();
    std::puts("test_kv_int8: OK");
    return 0;
}
