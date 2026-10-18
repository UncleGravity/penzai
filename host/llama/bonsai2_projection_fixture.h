#pragma once

#include "../engine/experimental/bonsai2_block.h"

#include <array>
#include <cstdint>
#include <cstring>

// Fixture-only issue packing for the experimental K2048/6144 M16 projection service.
// It selects16 consecutive raw GGML Q2_0 rows, then emits K/128 groups. Each
// group has one512-bit dual-scale beat followed by two code beats for each of
// its four Q8 blocks. Every output row occupies one32-bit slot in every beat.
// Bytes are little-endian: a hex readmemh line reverses each entire64-byte beat.
// This is the same four-port zip layout as host/engine/packing.zig; no fused
// QKV row permutation is applied. Packing performs no arithmetic, loading or
// allocation; the independent scalar arithmetic oracle follows it below.
namespace bonsai2_projection_fixture {

constexpr uint32_t input_width = 2048;
constexpr uint32_t output_rows = 16;
constexpr uint32_t beat_count = 144;
using Beat = std::array<uint8_t, 64>;
using Weights = std::array<Beat, beat_count>;
using WideWeights = std::array<Beat, 432>;

template<size_t N>
inline bool pack(const penzai::experimental::bonsai2::Matrix & matrix,
                 uint32_t first_row, std::array<Beat,N> & output) noexcept {
    namespace b2 = penzai::experimental::bonsai2;
    const size_t row_bytes = matrix.input_width / 64 * 18;
    if (matrix.format != b2::Format::q2_0_g64 || (matrix.input_width!=2048 && matrix.input_width!=6144) ||
        N!=matrix.input_width/128*9 ||
        matrix.output_width < output_rows || first_row > matrix.output_width - output_rows ||
        !matrix.data || matrix.bytes != size_t(matrix.output_width) * row_bytes) return false;
    const auto * source = static_cast<const uint8_t *>(matrix.data);
    std::array<Beat,N> result{};
    for (uint32_t group = 0; group < matrix.input_width/128; ++group)
        for (uint32_t row = 0; row < output_rows; ++row) {
            const uint8_t * blocks = source + size_t(first_row + row) * row_bytes + group * 36;
            for (uint32_t half = 0; half < 2; ++half) {
                const uint8_t * block = blocks + half * 18;
                const uint16_t scale = uint16_t(block[0]) | (uint16_t(block[1]) << 8);
                if ((scale & 0x7c00) == 0x7c00) return false;
                for (uint32_t byte = 0; byte < 16; ++byte)
                    for (uint32_t shift = 0; shift < 8; shift += 2)
                        if (((block[2 + byte] >> shift) & 3) == 3) return false;
                std::memcpy(result[group * 9].data() + row * 4 + half * 2, block, 2);
            }
            for (uint32_t sub = 0; sub < 4; ++sub)
                for (uint32_t part = 0; part < 2; ++part)
                    std::memcpy(result[group * 9 + 1 + sub * 2 + part].data() + row * 4,
                                blocks + (sub / 2) * 18 + 2 + (sub % 2) * 8 + part * 4, 4);
        }
    output = result;
    return true;
}

// Independent scalar oracle reads the original GGUF row and canonical Q8
// records, not the issued/zip-packed weights. Every finite half is an integer
// multiple of2^-24, so the complete2048-column dot is exact in signed128 bits
// at2^-48 units (also valid for6144 columns). One final truncation matches the documented RTL emitter;
// this is deliberately separate from the Prism CPU floating-point oracle.
inline int64_t halfUnits(uint16_t bits) noexcept {
    const unsigned exponent = (bits >> 10) & 31;
    const uint64_t magnitude = exponent ? uint64_t(1024 + (bits & 1023)) << (exponent - 1) : bits & 1023;
    return bits & 0x8000 ? -int64_t(magnitude) : int64_t(magnitude);
}
inline uint32_t truncatedF32(__int128 units) noexcept {
    if (!units) return 0;
    const uint32_t sign = units < 0 ? 0x80000000u : 0;
    const unsigned __int128 magnitude = units < 0 ? -units : units;
    unsigned leading = 0;
    for (auto n = magnitude; n >>= 1;) ++leading;
    // The scale unit is2^-48, so even the smallest nonzero result is normal.
    const unsigned exponent = leading + 127 - 48;
    const auto significand = leading >= 23 ? magnitude >> (leading - 23) : magnitude << (23 - leading);
    return sign | (exponent << 23) | (uint32_t(significand) & 0x7fffff);
}
inline bool integerProjection(const penzai::experimental::bonsai2::Matrix & matrix,
                              uint32_t row, const uint8_t * canonical_q8,
                              uint32_t & output) noexcept {
    namespace b2 = penzai::experimental::bonsai2;
    const size_t row_bytes = matrix.input_width / 64 * 18;
    if (!canonical_q8 || !matrix.data || matrix.format != b2::Format::q2_0_g64 ||
        (matrix.input_width!=2048 && matrix.input_width!=6144) || row >= matrix.output_width ||
        matrix.bytes != size_t(matrix.output_width) * row_bytes) return false;
    const auto * weights = static_cast<const uint8_t *>(matrix.data) + size_t(row) * row_bytes;
    __int128 sum = 0;
    for (unsigned block = 0; block < matrix.input_width/32; ++block) {
        const auto * w = weights + (block / 2) * 18;
        const auto * a = canonical_q8 + block * 34;
        const uint16_t ws = uint16_t(w[0]) | uint16_t(w[1]) << 8;
        const uint16_t as = uint16_t(a[0]) | uint16_t(a[1]) << 8;
        if ((ws & 0x7c00) == 0x7c00 || (as & 0x7c00) == 0x7c00) return false;
        int dot = 0;
        for (unsigned k = 0; k < 32; ++k) {
            const unsigned index = (block % 2) * 32 + k;
            const unsigned code = (w[2 + index / 4] >> ((index % 4) * 2)) & 3;
            if (code == 3) return false;
            const int quant = a[2 + k] < 128 ? a[2 + k] : int(a[2 + k]) - 256;
            dot += (int(code) - 1) * quant;
        }
        sum += __int128(halfUnits(ws)) * halfUnits(as) * dot;
    }
    if (sum <= -(__int128(1) << 103) || sum >= (__int128(1) << 103)) return false;
    output = truncatedF32(sum);
    return true;
}

} // namespace bonsai2_projection_fixture
