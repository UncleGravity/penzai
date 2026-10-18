#include "bonsai2_packed.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace penzai::experimental::bonsai2 {
namespace {

uint32_t floatBits(float value) noexcept {
    uint32_t result;
    std::memcpy(&result, &value, sizeof(result));
    return result;
}
float fromBits(uint32_t value) noexcept {
    float result;
    std::memcpy(&result, &value, sizeof(result));
    return result;
}
uint16_t load16(const unsigned char * source) noexcept {
    return uint16_t(source[0]) | (uint16_t(source[1]) << 8);
}
void store16(unsigned char * destination, uint16_t value) noexcept {
    destination[0] = static_cast<unsigned char>(value);
    destination[1] = static_cast<unsigned char>(value >> 8);
}
uint32_t load32(const unsigned char * source) noexcept {
    return uint32_t(load16(source)) | (uint32_t(load16(source + 2)) << 16);
}
void store32(unsigned char * destination, uint32_t value) noexcept {
    store16(destination, uint16_t(value));
    store16(destination + 2, uint16_t(value >> 16));
}
uint32_t nearestShift(uint32_t value, uint32_t shift) noexcept {
    const uint32_t whole = value >> shift;
    const uint32_t remainder = value & ((uint32_t(1) << shift) - 1);
    const uint32_t half = uint32_t(1) << (shift - 1);
    return whole + (remainder > half || (remainder == half && (whole & 1)));
}
uint16_t halfBits(float value) noexcept {
    const uint32_t raw = floatBits(value), sign = (raw >> 16) & 0x8000;
    const int exponent = int((raw >> 23) & 255) - 127;
    const uint32_t mantissa = raw & 0x7fffff;
    if (exponent > 15) return uint16_t(sign | 0x7c00);
    if (exponent < -25) return uint16_t(sign);
    if (exponent < -14)
        return uint16_t(sign | nearestShift(mantissa | 0x800000, uint32_t(-exponent - 1)));
    return uint16_t(sign | ((uint32_t(exponent + 15) << 10) + nearestShift(mantissa, 13)));
}
float halfValue(uint16_t encoded) noexcept {
    const uint32_t sign = uint32_t(encoded & 0x8000) << 16;
    const uint32_t exponent = (encoded >> 10) & 31, mantissa = encoded & 1023;
    if (exponent == 0) {
        const float value = std::ldexp(float(mantissa), -24);
        return sign ? -value : value;
    }
    return fromBits(sign | ((exponent + 112) << 23) | (mantissa << 13));
}
uint32_t nearestInteger(float magnitude) noexcept {
    const float lower = std::floor(magnitude), remainder = magnitude - lower;
    const auto whole = static_cast<uint32_t>(lower);
    return whole + (remainder > 0.5f || (remainder == 0.5f && (whole & 1)));
}
size_t rowBytes(StatePrecision precision) noexcept {
    return precision == StatePrecision::f16 ? head_width * 2 :
        precision == StatePrecision::q16_row ? head_width * 2 + 4 : 0;
}

} // namespace

size_t packedStateSize(StatePrecision precision) noexcept {
    return heads * head_width * rowBytes(precision);
}
size_t packedStagingSize(StatePrecision precision, uint32_t value_rows) noexcept {
    if (value_rows == 0 || value_rows > head_width || (value_rows & (value_rows - 1)) != 0 ||
        (precision == StatePrecision::q16_row && value_rows < 4)) return 0;
    return value_rows * rowBytes(precision);
}
bool encodePackedRow(const float * row, void * encoded, StatePrecision precision,
                     uint32_t * nonzero_to_zero) noexcept {
    if (!row || !encoded || rowBytes(precision) == 0) return false;
    auto * destination = static_cast<unsigned char *>(encoded);
    uint32_t zeroed = 0;
    if (precision == StatePrecision::f16) {
        for (size_t i = 0; i < head_width; ++i) {
            if (!std::isfinite(row[i])) return false;
            const uint16_t code = halfBits(row[i]);
            if ((code & 0x7c00) == 0x7c00) return false;
            store16(destination + i * 2, code);
            zeroed += row[i] != 0 && (code & 0x7fff) == 0;
        }
    } else {
        float maximum = 0;
        for (size_t i = 0; i < head_width; ++i) {
            if (!std::isfinite(row[i])) return false;
            maximum = std::max(maximum, std::abs(row[i]));
        }
        const float scale = maximum / 32767.0f;
        store32(destination, floatBits(scale));
        for (size_t i = 0; i < head_width; ++i) {
            const uint32_t magnitude = scale == 0 ? 0 :
                nearestInteger(std::min(std::abs(row[i]) / scale, 32767.0f));
            const int32_t code = std::signbit(row[i]) ? -int32_t(magnitude) : int32_t(magnitude);
            const float decoded = code == 0 ? 0.0f : float(code) * scale;
            if (!std::isfinite(decoded)) return false;
            store16(destination + 4 + i * 2, uint16_t(code));
            zeroed += row[i] != 0 && decoded == 0;
        }
    }
    if (nonzero_to_zero) *nonzero_to_zero = zeroed;
    return true;
}
bool decodePackedRow(const void * encoded, float * row, StatePrecision precision) noexcept {
    if (!encoded || !row || rowBytes(precision) == 0) return false;
    const auto * source = static_cast<const unsigned char *>(encoded);
    if (precision == StatePrecision::f16) {
        for (size_t i = 0; i < head_width; ++i) {
            const uint16_t code = load16(source + i * 2);
            if ((code & 0x7c00) == 0x7c00) return false;
            row[i] = halfValue(code);
        }
    } else {
        const float scale = fromBits(load32(source));
        if (!std::isfinite(scale) || std::signbit(scale)) return false;
        for (size_t i = 0; i < head_width; ++i) {
            const uint16_t raw = load16(source + 4 + i * 2);
            if (raw == 0x8000 || (scale == 0 && raw != 0)) return false;
            const int32_t code = raw > 0x7fff ? int32_t(raw) - 65536 : int32_t(raw);
            row[i] = code == 0 ? 0.0f : float(code) * scale;
            if (!std::isfinite(row[i])) return false;
        }
    }
    return true;
}
size_t memoryTransfer(void *, const TransferDescriptor & transfer) noexcept {
    if (!transfer.source || !transfer.destination) return 0;
    std::memcpy(transfer.destination, transfer.source, transfer.byte_count);
    return transfer.byte_count;
}

} // namespace penzai::experimental::bonsai2
