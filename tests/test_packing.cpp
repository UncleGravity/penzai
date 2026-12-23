// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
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

TEST(projection_depth_depends_on_weights_and_device) {
    DeviceInfo device{.capabilities = kProfile2Rev3Capabilities, .max_dims = kProfile2Rev3MaxDims};
    const auto depth = [&](uint32_t n, uint32_t k) {
        return projection_tile_k(device, n, k, WeightFormat::Q2_0, ScaleGroup::K64);
    };
    CHECK_EQ(depth(704, 192), 192u);
    CHECK_EQ(depth(176, 704), 192u);
    CHECK_EQ(depth(512, 2048), 256u);
    CHECK_EQ(depth(64, 128), 128u);
    CHECK_EQ(depth(16, 256), 256u);  // One slice, reusable across row batches.
    CHECK_EQ(depth(16, 320), 128u);
    CHECK_EQ(projection_tile_k(device, 64, 704, WeightFormat::Sherry34, ScaleGroup::K64), 192u);
    CHECK_EQ(projection_tile_k(device, 64, 704, WeightFormat::Sherry34, ScaleGroup::K32), 128u);
    CHECK_EQ(projection_tile_k(device, 64, 704, WeightFormat::Q2_0, ScaleGroup::K32), 128u);

    const std::vector<uint8_t> raw(64u * 11u * 18u);
    const auto cached = repack_gguf_tensor(raw, 64, 704, WeightFormat::Q2_0, device);
    const auto legacy = repack_gguf_tensor(raw, 64, 704, WeightFormat::Q2_0);
    CHECK(cached && cached->tile_k == 192 && cached->tiles.size() == 4 && cached->tiles.back().k == 128);
    CHECK(legacy && legacy->tile_k == 128 && legacy->tiles.size() == 6);
    device.max_dims = kProfile2MaxDims;
    CHECK_EQ(depth(64, 704), 128u);
    device.max_dims = kProfile2Rev3MaxDims;
    device.capabilities = kProfile2Capabilities;
    CHECK_EQ(depth(64, 704), 128u);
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

TEST(reuse_k32_scratch_across_projections) {
    QuantizedActivations q;
    std::vector<float> dense(2 * 704, 1.0f);
    CHECK(quantize_activations_k32_into(dense, 2, 704, 704, q));
    const auto* codes = q.q8.data();
    const auto* scales = q.sx.data();

    // Reuse a dirty allocation for a partial K32, an underflowed scale,
    // a silent second row and a complete padding block.
    std::vector<float> rows(2 * 35);
    rows[0] = 127.0f * 0x1p-25f;
    rows[34] = -127.0f;
    CHECK(quantize_activations_k32_into(rows, 2, 35, 96, q));
    CHECK(q.q8.data() == codes && q.sx.data() == scales);
    CHECK(q.m == 2 && q.k == 96);
    std::vector<int8_t> expected(2 * 96);
    expected[34] = -127;
    CHECK(q.q8 == expected);
    CHECK(q.sx == std::vector<uint16_t>({0, 0x3c00, 0, 0, 0, 0}));

    CHECK(!quantize_activations_k32_into(rows, 2, 35, 32, q));
    CHECK(!quantize_activations_k32_into(rows, 2, 35, 63, q));
    CHECK(!quantize_activations_k32_into(rows, 1, 35, 64, q));
    rows[69] = std::numeric_limits<float>::quiet_NaN();
    CHECK(!quantize_activations_k32_into(rows, 2, 35, 64, q));
    CHECK(quantize_activations_k32_into(dense, 2, 704, 704, q));
    CHECK(q.q8.data() == codes && q.sx.data() == scales);
    CHECK(q.q8 == std::vector<int8_t>(dense.size(), 127));
}

TEST(activation_scale_underflow) {
    // Exactly halfway rounds to zero. Just above rounds to the smallest subnormal.
    constexpr float half = 0x1p-25f;
    CHECK_EQ(f32_to_f16_bits(half), 0u);
    CHECK_EQ(f32_to_f16_bits(std::nextafter(half, 1.0f)), 1u);
    CHECK_EQ(f32_to_f16_bits(-1.5f * half), 0x8001u);

    float x[64] = {127.0f * half, -127.0f * half};
    x[32] = 128.0f * half;
    const auto q = quantize_activations_k32(x, 1, 64);
    CHECK(q.ok());
    if (!q) return;
    CHECK_EQ(q->sx[0], 0u);
    for (size_t j = 0; j < 32; ++j) CHECK_EQ(q->q8[j], 0);
    CHECK_EQ(q->sx[1], 1u);
    CHECK_EQ(q->q8[32], 64);
}

TEST(activation_nonfinite_and_scale_overflow) {
    float x[32] = {1.0f};
    using Limits = std::numeric_limits<float>;
    for (float bad : {Limits::quiet_NaN(), Limits::infinity(), -Limits::infinity()}) {
        x[31] = bad;
        const auto q = quantize_activations_k32(x, 1, 32);
        CHECK(!q && q.error().code == ErrorCode::InvalidArgument);
    }
    x[31] = 65504.0f * 127.0f;
    const auto good = quantize_activations_k32(x, 1, 32);
    CHECK(good && good->sx[0] == 0x7bffu && good->q8[31] == 127);
    x[31] = 65520.0f * 127.0f;
    const auto bad = quantize_activations_k32(x, 1, 32);
    CHECK(!bad && bad.error().code == ErrorCode::OutOfRange);
}

TEST(activation_scale_midpoints_round_to_even) {
    // Each midpoint and its two FP32 neighbors, from zero through overflow.
    // The virtual successor of the largest finite half is 65536.
    for (uint16_t lo = 0; lo < 0x7c00u; ++lo) {
        const auto hi = static_cast<uint16_t>(lo + 1u);
        const float next = hi == 0x7c00u ? 65536.0f : f16_bits_to_f32(hi);
        const float peak = (f16_bits_to_f32(lo) + next) * 0.5f * 127.0f;
        for (float v : {std::nextafter(peak, 0.0f), peak, std::nextafter(peak, std::numeric_limits<float>::infinity())}) {
            const auto expected = v < peak || (v == peak && !(lo & 1u)) ? lo : hi;
            float block[32] = {-v};
            const auto q = quantize_activations_k32(block, 1, 32);
            if (expected == 0x7c00u) {
                CHECK(!q && q.error().code == ErrorCode::OutOfRange);
            } else {
                CHECK(q && q->sx[0] == expected);
            }
        }
    }
}

TEST(activation_half_steps_round_away_from_zero) {
    // Probe both neighbors of every positive INT8 half-step at each finite
    // positive FP16 scale. The first value in each K32 block fixes its scale.
    // A rounded reciprocal can turn a tie into a value just below the tie.
    for (uint16_t bits = 1; bits <= 0x7bffu; ++bits) {
        const float scale = f16_bits_to_f32(bits);
        constexpr size_t blocks = (127 * 3 + 30) / 31;
        std::array<float, blocks * 32> x{};
        std::array<int8_t, blocks * 32> expected{};
        size_t i = 0;
        for (int j = 0; j < 127; ++j) {
            const float tie = (static_cast<float>(j) + 0.5f) * scale;
            for (float v : {std::nextafter(tie, 0.0f), tie, std::nextafter(tie, 128.0f * scale)}) {
                if (i % 32 == 0) {
                    x[i] = 127.0f * scale;
                    expected[i++] = 127;
                }
                const int sign = j % 2 ? -1 : 1;
                x[i] = static_cast<float>(sign) * v;
                expected[i++] = static_cast<int8_t>(sign * (j + (v >= tie)));
            }
        }
        const auto q = quantize_activations_k32(x, blocks, 32);
        CHECK(q.ok());
        if (!q) return;
        for (auto stored : q->sx) CHECK_EQ(stored, bits);
        for (size_t t = 0; t < x.size(); ++t) {
            if (q->q8[t] != expected[t]) {
                CHECK_EQ(q->q8[t], expected[t]);
                return;
            }
        }
    }
}

TEST(on_chip_requantization_has_a_distinct_scale_and_cutoff) {
    uint32_t values[32] = {f32_to_bits(1.0f), f32_to_bits(3.0f / 512.0f)};
    uint16_t sx = 0;
    int8_t q[32]{};
    requant_k32_block(values, sx, q);
    CHECK_EQ(sx, 0x2049u);
    CHECK_EQ(q[0], 119);
    CHECK_EQ(q[1], 0);  // Exponent gap of eight.
}

TEST(activation_codes_use_the_stored_scale) {
    // 8.5 / (17 / 127) rounds to 64. The actual FP16 scale gives 63.
    const float block[32] = {17.0f, 8.5f, -8.5f};
    const auto q = quantize_activations_k32(block, 1, 32);
    CHECK(q.ok());
    if (q) {
        CHECK_EQ(q->sx[0], 0x3049u);
        CHECK_EQ(q->q8[0], 127);
        CHECK_EQ(q->q8[1], 63);
        CHECK_EQ(q->q8[2], -63);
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
