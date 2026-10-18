// Storage-rounding checks independent of the model fixture.
#include "../engine/experimental/bonsai2_precision.h"
#include "../engine/experimental/bonsai2_packed.h"
#include "ggml.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace b2 = penzai::experimental::bonsai2;
using Row = std::array<float, b2::head_width>;
static size_t comparisons = 0;
static void check(bool ok, const char * message) {
    if (!ok) { std::fprintf(stderr, "%s\n", message); std::exit(1); }
}
static uint32_t bits(float value) {
    uint32_t result; std::memcpy(&result, &value, sizeof(result)); return result;
}
static float fromBits(uint32_t value) {
    float result; std::memcpy(&result, &value, sizeof(result)); return result;
}
static uint16_t load16(const unsigned char * p) {
    return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
}
static void store32(unsigned char * p, uint32_t value) {
    for (size_t i = 0; i < 4; ++i) p[i] = static_cast<unsigned char>(value >> (8 * i));
}
static void packedHalf(const Row & input) {
    // Unaligned byte payload with guards tests the declared LE layout, not a
    // host uint16_t cast. Runtime transfer buffers have stricter alignment.
    std::array<unsigned char, 258> storage;
    storage.fill(0xa5);
    Row decoded{};
    uint32_t zeroed = 0, expected_zeroed = 0;
    check(b2::encodePackedRow(input.data(), storage.data() + 1, b2::StatePrecision::f16, &zeroed) &&
          b2::decodePackedRow(storage.data() + 1, decoded.data(), b2::StatePrecision::f16), "packed half conversion failed");
    check(storage.front() == 0xa5 && storage.back() == 0xa5, "packed half overwrote guards");
    for (size_t i = 0; i < input.size(); ++i) {
        const auto expected_code = ggml_fp32_to_fp16(input[i]);
        const float expected = ggml_fp16_to_fp32(expected_code);
        check(load16(storage.data() + 1 + i * 2) == expected_code, "packed half bytes disagree with GGML");
        check(bits(decoded[i]) == bits(expected), "packed half decode disagrees with GGML");
        expected_zeroed += input[i] != 0 && expected == 0;
        ++comparisons;
    }
    check(zeroed == expected_zeroed, "packed half zero counter mismatch");
}
static float oracle(float value, b2::StatePrecision precision) {
    if (precision == b2::StatePrecision::f16 || precision == b2::StatePrecision::f16_ftz) {
        float result = ggml_fp16_to_fp32(ggml_fp32_to_fp16(value));
        if (precision == b2::StatePrecision::f16_ftz && std::abs(result) < 0x1p-14f)
            result = std::copysign(0.0f, result);
        return result;
    }
    if (precision == b2::StatePrecision::bf16)
        return ggml_bf16_to_fp32(ggml_fp32_to_bf16(value));
    if (precision == b2::StatePrecision::bf16_trunc)
        return fromBits(bits(value) & 0xffff0000u);
    return value;
}
static void compare(const std::vector<float> & values, b2::StatePrecision precision) {
    for (size_t offset = 0; offset < values.size(); offset += b2::head_width) {
        Row row{};
        const size_t count = std::min(size_t(b2::head_width), values.size() - offset);
        std::copy_n(values.data() + offset, count, row.data());
        if (precision == b2::StatePrecision::f16) packedHalf(row);
        uint32_t zeroed = 0, expected_zeroed = 0;
        check(b2::roundStateRow(row.data(), precision, &zeroed), "finite float conversion failed");
        for (size_t i = 0; i < count; ++i) {
            const float expected = oracle(values[offset + i], precision);
            if (bits(row[i]) != bits(expected)) {
                std::fprintf(stderr, "%s: input=%08x actual=%08x expected=%08x\n",
                    b2::precisionName(precision), bits(values[offset + i]), bits(row[i]), bits(expected));
                std::exit(1);
            }
            expected_zeroed += values[offset + i] != 0 && expected == 0;
            ++comparisons;
        }
        check(zeroed == expected_zeroed, "incorrect nonzero-to-zero counter");
    }
}
static void floatChecks(bool half) {
    std::vector<float> values;
    // Every finite code, preserving signed zero and all subnormals.
    for (uint32_t code = 0; code <= 65535; ++code) {
        const float value = half ? ggml_fp16_to_fp32(uint16_t(code)) : ggml_bf16_to_fp32({uint16_t(code)});
        if (std::isfinite(value)) values.push_back(value);
    }
    // Every positive adjacent-code midpoint and its two neighboring F32 values,
    // mirrored negative: tests ties-to-even and exponent/subnormal boundaries.
    const uint32_t last = half ? 0x7bff : 0x7f7f;
    for (uint32_t code = 0; code < last; ++code) {
        const float low = half ? ggml_fp16_to_fp32(uint16_t(code)) : ggml_bf16_to_fp32({uint16_t(code)});
        const float high = half ? ggml_fp16_to_fp32(uint16_t(code + 1)) : ggml_bf16_to_fp32({uint16_t(code + 1)});
        const float middle = float((double(low) + double(high)) * 0.5);
        for (float value : {std::nextafter(middle, -INFINITY), middle, std::nextafter(middle, INFINITY)}) {
            values.push_back(value); values.push_back(-value);
        }
    }
    compare(values, half ? b2::StatePrecision::f16 : b2::StatePrecision::bf16);
    compare(values, half ? b2::StatePrecision::f16_ftz : b2::StatePrecision::bf16_trunc);
}
static void integerChecks(b2::StatePrecision precision) {
    const float limit = precision == b2::StatePrecision::q16_row ? 32767.0f : 127.0f;
    Row row{};
    row[0] = limit; row[1] = -limit;
    const float ties[] = {0.5f, 1.5f, 2.5f, 3.5f, -0.5f, -1.5f, -2.5f, -3.5f};
    const float expected[] = {0, 2, 2, 4, 0, -2, -2, -4};
    std::copy(std::begin(ties), std::end(ties), row.begin() + 2);
    uint32_t zeroed = 0;
    check(b2::roundStateRow(row.data(), precision, &zeroed), "integer ties failed");
    check(row[0] == limit && row[1] == -limit && zeroed == 2, "integer extrema/count failed");
    for (size_t i = 0; i < 8; ++i) check(bits(row[i + 2]) == bits(expected[i]), "integer rounding is not nearest-even");
    for (float maximum : {1.0f, 0.001f, 10000.0f, 1.0e-30f}) {
        Row original{};
        for (size_t i = 0; i < row.size(); ++i)
            original[i] = maximum * (float(i) / 127.0f * 2.0f - 1.0f);
        row = original;
        check(b2::roundStateRow(row.data(), precision), "integer scaled row failed");
        const float bound = maximum / limit * 0.5001f + maximum * 2 * std::numeric_limits<float>::epsilon();
        for (size_t i = 0; i < row.size(); ++i) {
            check(std::abs(row[i] - original[i]) <= bound, "integer reconstruction exceeds rounding bound");
            ++comparisons;
        }
    }
    row.fill(std::numeric_limits<float>::denorm_min());
    check(b2::roundStateRow(row.data(), precision, &zeroed) && zeroed == b2::head_width &&
          std::all_of(row.begin(), row.end(), [](float x) { return x == 0; }), "integer scale underflow failed");
    row.fill(0);
    check(b2::roundStateRow(row.data(), precision, &zeroed) && zeroed == 0, "integer zero row failed");
}
static void packedIntegerChecks() {
    constexpr auto precision = b2::StatePrecision::q16_row;
    std::array<unsigned char, 262> storage;
    Row input{}, decoded{};
    auto compare_row = [&] {
        storage.fill(0xa5);
        uint32_t zeroed = 0, simulation_zeroed = 0;
        Row simulation = input;
        check(b2::encodePackedRow(input.data(), storage.data() + 1, precision, &zeroed) &&
              b2::decodePackedRow(storage.data() + 1, decoded.data(), precision), "packed Q16 conversion failed");
        check(b2::roundStateRow(simulation.data(), precision, &simulation_zeroed), "Q16 simulation failed");
        check(storage.front() == 0xa5 && storage.back() == 0xa5, "packed Q16 overwrote guards");
        check(zeroed == simulation_zeroed, "packed Q16 zero counter disagrees with simulation");
        for (size_t i = 0; i < input.size(); ++i) {
            check(bits(decoded[i]) == bits(simulation[i]), "packed Q16 disagrees with simulation");
            ++comparisons;
        }
    };
    input[0] = 32767; input[1] = -32767;
    const float ties[] = {0.5f, 1.5f, 2.5f, 3.5f, -0.5f, -1.5f, -2.5f, -3.5f, -0.0f};
    std::copy(std::begin(ties), std::end(ties), input.begin() + 2);
    compare_row();
    const std::array<unsigned char, 4> scale_one{{0, 0, 0x80, 0x3f}};
    check(std::equal(scale_one.begin(), scale_one.end(), storage.begin() + 1), "Q16 scale is not LE F32");
    const uint16_t codes[] = {32767, 32769, 0, 2, 2, 4, 0, 65534, 65534, 65532, 0};
    for (size_t i = 0; i < std::size(codes); ++i)
        check(load16(storage.data() + 5 + i * 2) == codes[i], "Q16 codes or byte order incorrect");
    // Sweep across the finite exponent range with a deterministic mixed-sign
    // row. This catches scale underflow and codec/oracle normalization drift.
    for (int exponent = -149; exponent <= 127; ++exponent) {
        const float maximum = std::ldexp(1.0f, exponent);
        for (size_t i = 0; i < input.size(); ++i)
            input[i] = maximum * (float(i) / 127.0f * 2 - 1);
        compare_row();
    }
    input.fill(-0.0f); compare_row();
    check(std::all_of(storage.begin() + 1, storage.end() - 1, [](unsigned char x) { return x == 0; }),
          "Q16 zero row is not canonical");

    // Valid externally supplied rows need not use the encoder's maximal scale.
    // Decode preserves their bytes. Re-normalizing this row would change the
    // payload, so tile flushes must copy the last encoded bytes directly.
    std::array<unsigned char, 260> external{}, reencoded{};
    store32(external.data(), bits(0.25f)); external[4] = 7; external[6] = 0xfd; external[7] = 0xff;
    const auto original = external;
    check(b2::decodePackedRow(external.data(), decoded.data(), precision) &&
          decoded[0] == 1.75f && decoded[1] == -0.75f && external == original, "external Q16 decode failed");
    check(b2::encodePackedRow(decoded.data(), reencoded.data(), precision) && reencoded != external,
          "noncanonical Q16 preservation fixture is ineffective");

    for (uint32_t scale : {0x80000000u, 0xbf800000u, 0x7f800000u, 0xff800000u, 0x7fc00000u}) {
        external.fill(0); store32(external.data(), scale);
        check(!b2::decodePackedRow(external.data(), decoded.data(), precision), "invalid Q16 scale accepted");
    }
    external.fill(0); external[4] = 1;
    check(!b2::decodePackedRow(external.data(), decoded.data(), precision), "nonzero Q16 code with zero scale accepted");
    store32(external.data(), bits(1.0f)); external[4] = 0; external[5] = 0x80;
    check(!b2::decodePackedRow(external.data(), decoded.data(), precision), "reserved Q16 code accepted");
    store32(external.data(), bits(std::numeric_limits<float>::max())); external[4] = 2; external[5] = 0;
    check(!b2::decodePackedRow(external.data(), decoded.data(), precision), "overflowing Q16 decode accepted");
}
static void packedInvalidChecks() {
    Row row{};
    std::array<unsigned char, 260> encoded{};
    for (auto precision : {b2::StatePrecision::f16, b2::StatePrecision::q16_row}) {
        for (float invalid : {INFINITY, -INFINITY, std::numeric_limits<float>::quiet_NaN()}) {
            row.fill(0); row[127] = invalid;
            check(!b2::encodePackedRow(row.data(), encoded.data(), precision), "nonfinite packed input accepted");
        }
        check(!b2::encodePackedRow(nullptr, encoded.data(), precision) &&
              !b2::encodePackedRow(row.data(), nullptr, precision) &&
              !b2::decodePackedRow(nullptr, row.data(), precision) &&
              !b2::decodePackedRow(encoded.data(), nullptr, precision), "null packed arguments accepted");
    }
    for (auto precision : {b2::StatePrecision::f32, b2::StatePrecision::bf16, b2::StatePrecision::q8_row,
                           b2::StatePrecision::f16_ftz, b2::StatePrecision::bf16_trunc, static_cast<b2::StatePrecision>(99)}) {
        check(!b2::encodePackedRow(row.data(), encoded.data(), precision) &&
              !b2::decodePackedRow(encoded.data(), row.data(), precision) &&
              b2::packedStateSize(precision) == 0 && b2::packedStagingSize(precision, 16) == 0,
              "unsupported packed precision accepted");
    }
    row.fill(0); row[0] = 65520.0f;
    check(!b2::encodePackedRow(row.data(), encoded.data(), b2::StatePrecision::f16), "packed half overflow accepted");
    for (uint16_t invalid : {0x7c00, 0xfc00, 0x7c01, 0x7fff}) {
        encoded.fill(0); encoded[254] = uint8_t(invalid); encoded[255] = uint8_t(invalid >> 8);
        check(!b2::decodePackedRow(encoded.data(), row.data(), b2::StatePrecision::f16), "nonfinite packed half accepted");
    }
    check(b2::packedStateSize(b2::StatePrecision::f16) == 524288 &&
          b2::packedStateSize(b2::StatePrecision::q16_row) == 532480 &&
          b2::packedStagingSize(b2::StatePrecision::f16, 16) == 4096 &&
          b2::packedStagingSize(b2::StatePrecision::q16_row, 16) == 4160, "packed storage sizing incorrect");
    for (uint32_t invalid : {0, 3, 129, 256})
        check(b2::packedStagingSize(b2::StatePrecision::f16, invalid) == 0, "invalid packed tile size accepted");
    for (uint32_t invalid : {0, 1, 2, 3, 129, 256})
        check(b2::packedStagingSize(b2::StatePrecision::q16_row, invalid) == 0, "unaligned Q16 tile accepted");
}
int main() {
    auto * ctx = ggml_init({1024, nullptr, true});
    check(ctx != nullptr, "GGML initialization failed");
    floatChecks(true); floatChecks(false);
    integerChecks(b2::StatePrecision::q16_row); integerChecks(b2::StatePrecision::q8_row);
    packedIntegerChecks(); packedInvalidChecks();
    for (auto precision : {b2::StatePrecision::f32, b2::StatePrecision::f16, b2::StatePrecision::bf16,
                           b2::StatePrecision::q16_row, b2::StatePrecision::q8_row,
                           b2::StatePrecision::f16_ftz, b2::StatePrecision::bf16_trunc}) {
        for (float invalid : {INFINITY, -INFINITY, std::numeric_limits<float>::quiet_NaN()}) {
            Row row{}; row[17] = invalid;
            check(!b2::roundStateRow(row.data(), precision), "nonfinite row accepted");
        }
    }
    Row row{}; row[0] = 65520.0f;
    check(!b2::roundStateRow(row.data(), b2::StatePrecision::f16), "half overflow accepted");
    row.fill(0); row[0] = std::numeric_limits<float>::max();
    check(!b2::roundStateRow(row.data(), b2::StatePrecision::bf16), "bfloat overflow accepted");
    check(!b2::roundStateRow(nullptr, b2::StatePrecision::f32) &&
          !b2::roundStateRow(row.data(), static_cast<b2::StatePrecision>(99)), "invalid codec arguments accepted");
    check(b2::stateRowStorageBytes(b2::StatePrecision::f32) == 512 &&
          b2::stateRowStorageBytes(b2::StatePrecision::f16) == 256 &&
          b2::stateRowStorageBytes(b2::StatePrecision::q16_row) == 260 &&
          b2::stateRowStorageBytes(b2::StatePrecision::q8_row) == 132, "packed row byte accounting mismatch");
    ggml_free(ctx);
    std::printf("{\"passed\":true,\"codec_value_comparisons\":%zu,\"finite_code_and_midpoint_sweeps\":4}\n", comparisons);
}
