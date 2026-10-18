#include "bonsai2_precision.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace penzai::experimental::bonsai2 {
namespace {

uint32_t bits(float value) noexcept {
    uint32_t result;
    std::memcpy(&result, &value, sizeof(result));
    return result;
}
float fromBits(uint32_t value) noexcept {
    float result;
    std::memcpy(&result, &value, sizeof(result));
    return result;
}
uint32_t roundShift(uint32_t value, uint32_t shift) noexcept {
    const uint32_t upper = value >> shift;
    const uint32_t remainder = value & ((uint32_t(1) << shift) - 1);
    const uint32_t halfway = uint32_t(1) << (shift - 1);
    return upper + (remainder > halfway || (remainder == halfway && (upper & 1)));
}
float roundHalf(float value) noexcept {
    const uint32_t raw = bits(value), sign = raw & 0x80000000u;
    const int exponent = int((raw >> 23) & 255) - 127;
    const uint32_t mantissa = raw & 0x7fffffu;
    if (exponent > 15) return fromBits(sign | 0x7f800000u);
    if (exponent < -25) return fromBits(sign);
    uint32_t half;
    if (exponent < -14) {
        half = roundShift(mantissa | 0x800000u, uint32_t(-exponent - 1));
    } else {
        half = (uint32_t(exponent + 15) << 10) + roundShift(mantissa, 13);
    }
    const uint32_t half_exponent = half >> 10, half_mantissa = half & 1023;
    if (half_exponent == 31) return fromBits(sign | 0x7f800000u);
    if (half_exponent == 0) {
        const float magnitude = std::ldexp(float(half_mantissa), -24);
        return sign ? -magnitude : magnitude;
    }
    return fromBits(sign | ((half_exponent + 112) << 23) | (half_mantissa << 13));
}
float roundBfloat(float value) noexcept {
    const uint32_t raw = bits(value);
    return fromBits((raw + 0x7fffu + ((raw >> 16) & 1)) & 0xffff0000u);
}
float integerNearestEven(float magnitude) noexcept {
    const float lower = std::floor(magnitude), remainder = magnitude - lower;
    const auto code = static_cast<uint32_t>(lower);
    return lower + float(remainder > 0.5f || (remainder == 0.5f && (code & 1)));
}

} // namespace

const char * precisionName(StatePrecision precision) noexcept {
    switch (precision) {
        case StatePrecision::f32: return "f32";
        case StatePrecision::f16: return "f16";
        case StatePrecision::bf16: return "bf16";
        case StatePrecision::q16_row: return "q16_row";
        case StatePrecision::q8_row: return "q8_row";
        case StatePrecision::f16_ftz: return "f16_ftz";
        case StatePrecision::bf16_trunc: return "bf16_trunc";
    }
    return "unknown_precision";
}
size_t stateRowStorageBytes(StatePrecision precision) noexcept {
    switch (precision) {
        case StatePrecision::f32: return head_width * 4;
        case StatePrecision::f16:
        case StatePrecision::bf16:
        case StatePrecision::f16_ftz:
        case StatePrecision::bf16_trunc: return head_width * 2;
        case StatePrecision::q16_row: return head_width * 2 + 4;
        case StatePrecision::q8_row: return head_width + 4;
    }
    return 0;
}
bool roundStateRow(float * row, StatePrecision precision, uint32_t * nonzero_to_zero) noexcept {
    if (!row || stateRowStorageBytes(precision) == 0) return false;
    float maximum = 0;
    uint32_t nonzero_before = 0, nonzero_after = 0;
    for (size_t i = 0; i < head_width; ++i) {
        if (!std::isfinite(row[i])) return false;
        maximum = std::max(maximum, std::abs(row[i]));
        nonzero_before += row[i] != 0;
    }
    if (precision == StatePrecision::f32) {
        if (nonzero_to_zero) *nonzero_to_zero = 0;
        return true;
    }
    if (precision == StatePrecision::q16_row || precision == StatePrecision::q8_row) {
        const float limit = precision == StatePrecision::q16_row ? 32767.0f : 127.0f;
        const float scale = maximum / limit;
        if (scale == 0) {
            std::fill_n(row, head_width, 0.0f);
            if (nonzero_to_zero) *nonzero_to_zero = nonzero_before;
            return true;
        }
        for (size_t i = 0; i < head_width; ++i) {
            const float magnitude = std::min(std::abs(row[i]) / scale, limit);
            const float code = integerNearestEven(magnitude);
            // Integer storage has one zero representation. Match actual packed
            // Q rows instead of retaining a simulated negative zero.
            row[i] = code == 0 ? 0.0f : std::copysign(code, row[i]) * scale;
            if (!std::isfinite(row[i])) return false;
            nonzero_after += row[i] != 0;
        }
        if (nonzero_to_zero) *nonzero_to_zero = nonzero_before - nonzero_after;
        return true;
    }
    for (size_t i = 0; i < head_width; ++i) {
        if (precision == StatePrecision::f16 || precision == StatePrecision::f16_ftz) {
            row[i] = roundHalf(row[i]);
            if (precision == StatePrecision::f16_ftz && std::abs(row[i]) < 0x1p-14f)
                row[i] = std::copysign(0.0f, row[i]);
        } else {
            row[i] = precision == StatePrecision::bf16 ? roundBfloat(row[i]) :
                fromBits(bits(row[i]) & 0xffff0000u);
        }
        if (!std::isfinite(row[i])) return false;
        nonzero_after += row[i] != 0;
    }
    if (nonzero_to_zero) *nonzero_to_zero = nonzero_before - nonzero_after;
    return true;
}

} // namespace penzai::experimental::bonsai2
