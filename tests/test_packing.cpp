// SPDX-License-Identifier: Apache-2.0
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "penzai/packing.hpp"
#include "penzai/types.hpp"
#include "test_harness.hpp"

using namespace penzai;

namespace {

TEST(fp16_roundtrip) {
    const float samples[] = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 3.25f, -12.75f, 65504.0f, 1e-4f};
    for (float f : samples) {
        const uint16_t h = f32_to_f16_bits(f);
        const float back = f16_bits_to_f32(h);
        if (f == 0.0f) {
            CHECK(back == 0.0f);
        } else {
            const float rel = std::fabs(back - f) / std::fabs(f);
            CHECK(rel < 1e-3f);
        }
    }
}

TEST(weight_tile_roundtrip_all_formats) {
    const WeightFormat fmts[] = {
        WeightFormat::Q1_0,
        WeightFormat::Q2_0,
        WeightFormat::Sherry34,
        WeightFormat::Q4_0,
        WeightFormat::Q8_0,
    };

    for (WeightFormat fmt : fmts) {
        for (uint16_t k = 32; k <= 64; k = static_cast<uint16_t>(k + 32)) {
            constexpr uint8_t n = 16;
            std::vector<int8_t> w(static_cast<size_t>(k) * n);
            for (uint16_t r = 0; r < k; ++r) {
                for (uint8_t c = 0; c < n; ++c) {
                    const size_t i = static_cast<size_t>(r) * n + c;
                    const int v = static_cast<int>((i * 13 + 7) % 17) - 8;
                    switch (fmt) {
                        case WeightFormat::Q1_0: w[i] = (v >= 0) ? 1 : -1; break;
                        case WeightFormat::Sherry34: {
                            const uint32_t zpos = (static_cast<uint32_t>(r / 4) + c) % 4u;
                            w[i] = ((r % 4u) == zpos) ? int8_t{0} : (((r + c) % 2u) ? int8_t{1} : int8_t{-1});
                            break;
                        }
                        case WeightFormat::Q2_0: w[i] = static_cast<int8_t>((static_cast<int>(i) % 3) - 1); break;
                        case WeightFormat::Q4_0: w[i] = static_cast<int8_t>((static_cast<int>(i) % 16) - 8); break;
                        case WeightFormat::Q8_0: w[i] = static_cast<int8_t>((static_cast<int>(i) * 7) % 255 - 127); break;
                    }
                }
            }
            const auto packed = pack_weights_tile(w, n, k, fmt);
            CHECK(packed.ok());
            if (!packed) continue;

            const auto unpacked = unpack_weights_tile(*packed, n, k, fmt);
            CHECK(unpacked.ok());
            if (!unpacked) continue;
            CHECK(*unpacked == w);
        }
    }
}

TEST(gguf_zero_intermediate_repack) {
    constexpr uint32_t n_out = 16;
    constexpr uint32_t k = 64;

    // 1. Q8_0: each block of 32 is [fp16 scale (2B), 32x int8 (32B)] = 34 bytes.
    std::vector<uint8_t> q8_raw(n_out * (k / 32) * 34);
    for (uint32_t row = 0; row < n_out; ++row) {
        for (uint32_t b = 0; b < k / 32; ++b) {
            const size_t off = (row * (k / 32) + b) * 34;
            const uint16_t d = f32_to_f16_bits(0.25f * static_cast<float>(row + 1));
            q8_raw[off] = static_cast<uint8_t>(d & 0xFFU);
            q8_raw[off + 1] = static_cast<uint8_t>(d >> 8);
            for (uint32_t i = 0; i < 32; ++i) {
                q8_raw[off + 2 + i] = static_cast<uint8_t>(static_cast<int8_t>((row + b + i) % 21 - 10));
            }
        }
    }
    const auto q8_proj = repack_gguf_tensor(q8_raw, n_out, k, WeightFormat::Q8_0);
    CHECK(q8_proj.ok());
    if (q8_proj) {
        CHECK(q8_proj->tiles.size() == 1);
        const auto unpacked = unpack_weights_tile(q8_proj->tiles[0].w_bytes, n_out, 64, WeightFormat::Q8_0);
        CHECK(unpacked.ok());
        if (unpacked) {
            const int8_t expected = static_cast<int8_t>(q8_raw[(3 * 2 + 1) * 34 + 2 + 5]);
            CHECK((*unpacked)[37 * n_out + 3] == expected);
        }
    }

    // 2. Q4_0: each block of 32 is [fp16 scale (2B), 16x packed nibbles (lo=0..15, hi=16..31)] = 18 bytes.
    std::vector<uint8_t> q4_raw(n_out * (k / 32) * 18);
    for (uint32_t row = 0; row < n_out; ++row) {
        for (uint32_t b = 0; b < k / 32; ++b) {
            const size_t off = (row * (k / 32) + b) * 18;
            const uint16_t d = f32_to_f16_bits(0.125f);
            q4_raw[off] = static_cast<uint8_t>(d & 0xFFU);
            q4_raw[off + 1] = static_cast<uint8_t>(d >> 8);
            for (uint32_t i = 0; i < 16; ++i) {
                const uint8_t lo = static_cast<uint8_t>((row + i) & 0xFU);
                const uint8_t hi = static_cast<uint8_t>((row + i + 3) & 0xFU);
                q4_raw[off + 2 + i] = static_cast<uint8_t>(lo | (hi << 4));
            }
        }
    }
    const auto q4_proj = repack_gguf_tensor(q4_raw, n_out, k, WeightFormat::Q4_0);
    CHECK(q4_proj.ok());
    if (q4_proj) {
        const auto unpacked = unpack_weights_tile(q4_proj->tiles[0].w_bytes, n_out, 64, WeightFormat::Q4_0);
        CHECK(unpacked.ok());
        if (unpacked) {
            const int8_t exp_lo = static_cast<int8_t>(static_cast<int>((5 + 4) & 0xFU) - 8);
            const int8_t exp_hi = static_cast<int8_t>(static_cast<int>((5 + 4 + 3) & 0xFU) - 8);
            CHECK((*unpacked)[4 * n_out + 5] == exp_lo);
            CHECK((*unpacked)[20 * n_out + 5] == exp_hi);
        }
    }

    // 3. Q2_0 (GGUF type 42, group 64): [fp16 scale (2B), 16B packed 2-bit ternary {-1, 0, +1}] = 18 bytes.
    std::vector<uint8_t> q2_raw(n_out * 18);
    for (uint32_t row = 0; row < n_out; ++row) {
        const size_t off = row * 18;
        const uint16_t d = f32_to_f16_bits(0.5f);
        q2_raw[off] = static_cast<uint8_t>(d & 0xFFU);
        q2_raw[off + 1] = static_cast<uint8_t>(d >> 8);
        for (uint32_t b = 0; b < 16; ++b) {
            q2_raw[off + 2 + b] = 0x64U;  // codes 0, 1, 2, 1 -> weights -1, 0, +1, 0
        }
    }
    const auto q2_proj = repack_gguf_tensor(q2_raw, n_out, 64, WeightFormat::Q2_0);
    CHECK(q2_proj.ok());
    if (q2_proj) {
        const auto unpacked = unpack_weights_tile(q2_proj->tiles[0].w_bytes, n_out, 64, WeightFormat::Q2_0);
        CHECK(unpacked.ok());
        if (unpacked) {
            CHECK((*unpacked)[0 * n_out + 0] == -1);
            CHECK((*unpacked)[1 * n_out + 0] == 0);
            CHECK((*unpacked)[2 * n_out + 0] == 1);
            CHECK((*unpacked)[3 * n_out + 0] == 0);
        }
    }

    // 4. Q1_0 (group 128): [fp16 scale (2B), 16B bit-packed] = 18 bytes.
    std::vector<uint8_t> q1_raw(n_out * 18);
    for (uint32_t row = 0; row < n_out; ++row) {
        const size_t off = row * 18;
        const uint16_t d = f32_to_f16_bits(1.0f);
        q1_raw[off] = static_cast<uint8_t>(d & 0xFFU);
        q1_raw[off + 1] = static_cast<uint8_t>(d >> 8);
        for (uint32_t b = 0; b < 16; ++b) q1_raw[off + 2 + b] = 0xAAU;  // alternating -1, +1
    }
    const auto q1_proj = repack_gguf_tensor(q1_raw, n_out, 128, WeightFormat::Q1_0);
    CHECK(q1_proj.ok());
    if (q1_proj) {
        const auto unpacked = unpack_weights_tile(q1_proj->tiles[0].w_bytes, n_out, 128, WeightFormat::Q1_0);
        CHECK(unpacked.ok());
        if (unpacked) {
            CHECK((*unpacked)[0 * n_out + 0] == -1);
            CHECK((*unpacked)[1 * n_out + 0] == 1);
        }
    }
}

TEST(dense_projection_and_activation_quant) {
    constexpr uint32_t m = 2;
    constexpr uint32_t n = 40;
    constexpr uint32_t k = 128;
    std::vector<int8_t> weights(n * k);
    std::vector<uint16_t> scales(n * (k / 32), f32_to_f16_bits(0.125f));
    std::vector<float> acts(m * k);
    for (size_t i = 0; i < weights.size(); ++i) {
        weights[i] = static_cast<int8_t>((static_cast<int>(i) * 7) % 21 - 10);
    }
    for (size_t i = 0; i < acts.size(); ++i) {
        acts[i] = std::cos(static_cast<float>(i) * 0.07f);
    }
    const auto proj = pack_dense_projection(weights, scales, n, k, WeightFormat::Q8_0, ScaleGroup::K32);
    CHECK(proj.ok());
    const auto qacts = quantize_activations_k32(acts, m, k);
    CHECK(qacts.ok());
    if (proj && qacts) {
        CHECK(proj->tiles.size() == 2);  // Q8_0 at K=128 uses tile_n=32 -> ceil(40/32) = 2 tiles
        CHECK(qacts->k == 128);
    }
}

TEST(scale_and_fadd_exact) {
    uint32_t p = 0;
    CHECK(scale_dot_to_fp32_bits(100, f32_to_f16_bits(0.5f), f32_to_f16_bits(0.25f), p));
    CHECK_EQ(bits_to_f32(p), 12.5f);
    const uint32_t s = penzai_fadd_bits(p, f32_to_bits(3.5f));
    CHECK_EQ(bits_to_f32(s), 16.0f);
}

TEST(q1_k128_tile_k_alignment_against_golden) {
    // Regression test: max_tile_k=192 with K128 scale groups must align tile_k to 128
    // so multi-tile k0 boundaries never straddle a 128-element scale group.
    constexpr uint32_t n = 16;
    constexpr uint32_t k = 384;
    std::vector<int8_t> weights(n * k);
    std::vector<uint16_t> scales(n * (k / 128u));
    for (uint32_t col = 0; col < n; ++col) {
        // Distinct per-group scales so any scale shift produces large errors.
        scales[col * 3u + 0u] = f32_to_f16_bits(0.25f);
        scales[col * 3u + 1u] = f32_to_f16_bits(1.50f);
        scales[col * 3u + 2u] = f32_to_f16_bits(3.00f);
        for (uint32_t r = 0; r < k; ++r) {
            weights[col * k + r] = (((col + r) % 3u) == 0u) ? int8_t{-1} : int8_t{1};
        }
    }
    const auto proj = pack_dense_projection(weights, scales, n, k, WeightFormat::Q1_0, ScaleGroup::K128, 192u);
    CHECK(proj.ok());
    if (!proj) return;
    CHECK_EQ(proj->tile_k, 128u);
    CHECK_EQ(proj->tiles.size(), 3u);
    for (size_t t = 0; t < proj->tiles.size(); ++t) {
        CHECK_EQ(proj->tiles[t].k0, static_cast<uint32_t>(t * 128u));
        CHECK_EQ(proj->tiles[t].k, 128u);
        for (uint32_t col = 0; col < n; ++col) {
            const uint16_t packed_s = static_cast<uint16_t>(
                static_cast<uint16_t>(proj->tiles[t].sw_bytes[col * 2u]) |
                (static_cast<uint16_t>(proj->tiles[t].sw_bytes[col * 2u + 1u]) << 8));
            CHECK_EQ(packed_s, scales[col * 3u + t]);
        }
    }
    // Reject max_tile_k smaller than the scale group size.
    const auto bad = pack_dense_projection(weights, scales, n, k, WeightFormat::Q1_0, ScaleGroup::K128, 64u);
    CHECK(!bad.ok());
}

}  // namespace

PENZAI_TEST_MAIN("test_packing")
