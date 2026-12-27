// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>

namespace penzai {

[[nodiscard]] constexpr uint32_t read_u32_le(std::span<const uint8_t> b, size_t off) noexcept {
    return static_cast<uint32_t>(b[off]) |
           (static_cast<uint32_t>(b[off + 1]) << 8u) |
           (static_cast<uint32_t>(b[off + 2]) << 16u) |
           (static_cast<uint32_t>(b[off + 3]) << 24u);
}

constexpr void write_u32_le(std::span<uint8_t> b, size_t off, uint32_t v) noexcept {
    b[off] = static_cast<uint8_t>(v & 0xFFu);
    b[off + 1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    b[off + 2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    b[off + 3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

[[nodiscard]] constexpr uint32_t f32_to_bits(float f) noexcept {
    return std::bit_cast<uint32_t>(f);
}

[[nodiscard]] constexpr float bits_to_f32(uint32_t u) noexcept {
    return std::bit_cast<float>(u);
}

}  // namespace penzai
