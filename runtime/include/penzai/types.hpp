// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>

namespace penzai {

// ==================== Profile-2 Rev 2 ASIC Constants ====================

inline constexpr uint8_t kProtoMagic = 0x4Du;
inline constexpr uint8_t kProtoVersion = 3u;

inline constexpr uint8_t kOpInfo = 0u;
inline constexpr uint8_t kOpRead = 1u;
inline constexpr uint8_t kOpWrite = 2u;
inline constexpr uint8_t kOpRun = 3u;
inline constexpr uint8_t kOpStats = 4u;
inline constexpr uint8_t kOpWait = 5u;

inline constexpr uint8_t kStatusAccept = 0x00u;
inline constexpr uint8_t kStatusDone = 0x01u;
inline constexpr uint8_t kStatusBadHeader = 0x80u;
inline constexpr uint8_t kStatusBadArgument = 0x81u;
inline constexpr uint8_t kStatusOutOfRange = 0x82u;
inline constexpr uint8_t kStatusBadCrc = 0x83u;
inline constexpr uint8_t kStatusComputeFault = 0x84u;
inline constexpr uint8_t kStatusBusy = 0x85u;

inline constexpr uint8_t kMatmulOpBlockScaleFp32 = 4u;

inline constexpr uint32_t kCapSherry34 = 0x008u;
inline constexpr uint32_t kCapBlockScaleFp32 = 0x010u;
inline constexpr uint32_t kCapQ1_0 = 0x020u;
inline constexpr uint32_t kCapQ4_0 = 0x040u;
inline constexpr uint32_t kCapQ8_0 = 0x080u;
inline constexpr uint32_t kCapPingPongOverlap = 0x100u;
inline constexpr uint32_t kCapTelemetryStats = 0x200u;
inline constexpr uint32_t kCapKExt256 = 0x400u;
inline constexpr uint32_t kCapEpilogueActRequant = 0x800u;
inline constexpr uint32_t kProfile2Capabilities =
    kCapSherry34 | kCapBlockScaleFp32 | kCapQ1_0 | kCapQ4_0 | kCapQ8_0 |
    kCapPingPongOverlap | kCapTelemetryStats;
inline constexpr uint32_t kProfile2Rev3Capabilities =
    kProfile2Capabilities | kCapKExt256 | kCapEpilogueActRequant;

inline constexpr uint32_t kProfile2Capacity = 16384u;
inline constexpr uint32_t kProfile2MaxTransfer = 4096u;
inline constexpr uint32_t kProfile2Layout = 2u;
inline constexpr uint32_t kProfile2Rev = 2u;
inline constexpr uint32_t kProfile2Rev3 = 3u;
inline constexpr uint32_t kProfile2Lanes = 16u;
inline constexpr uint32_t kProfile2MaxDims = 16u | (64u << 8u) | (128u << 16u);
inline constexpr uint32_t kProfile2Rev3MaxDims = 16u | (64u << 8u) | (256u << 16u);

inline constexpr uint32_t kBank0Base = 0x0000u;
inline constexpr uint32_t kBank1Base = 0x1000u;
inline constexpr uint32_t kXBase = 0x2000u;
inline constexpr uint32_t kSwBase = 0x2800u;
inline constexpr uint32_t kSxBase = 0x2A00u;
inline constexpr uint32_t kYBase = 0x3000u;

enum class WeightFormat : uint8_t {
    Q1_0 = 0,
    Q2_0 = 1,
    Sherry34 = 2,
    Q4_0 = 3,
    Q8_0 = 4,
};

enum class ScaleGroup : uint8_t {
    K64 = 0,
    K128 = 1,
    K32 = 2,
};

enum class ActMode : uint8_t {
    None = 0,
    Relu = 1,
    Silu = 2,
};

struct TileDesc {
    uint8_t m = 1;
    uint8_t n = 1;
    uint16_t k = 32;
    bool first = true;
    WeightFormat wformat = WeightFormat::Q2_0;
    ScaleGroup wscale_group = ScaleGroup::K64;
    uint8_t wbank = 0;
    ActMode act_mode = ActMode::None;
    bool requant_to_bank2 = false;

    [[nodiscard]] bool valid() const noexcept {
        if (m < 1 || m > 16 || n < 1 || n > 64) return false;
        if (k < 32 || k > 256 || (k % 32u) != 0u) return false;
        if (static_cast<uint8_t>(wformat) > 4u) return false;
        if (static_cast<uint8_t>(wscale_group) > 2u) return false;
        if (wbank > 1u) return false;
        if (static_cast<uint8_t>(act_mode) > 2u) return false;
        const uint32_t panels = (static_cast<uint32_t>(n) + 15u) / 16u;
        const uint32_t blocks = static_cast<uint32_t>(k) / 32u;
        if (wformat == WeightFormat::Q4_0 && panels * blocks > 16u) return false;
        if (wformat == WeightFormat::Q8_0 && panels * blocks > 8u) return false;
        if (static_cast<uint32_t>(m) * blocks > 64u) return false;
        if (wscale_group == ScaleGroup::K32 && blocks * static_cast<uint32_t>(n) > 256u) return false;
        if (requant_to_bank2 && (n % 32u) != 0u) return false;
        return true;
    }

    [[nodiscard]] std::array<uint32_t, 8> encode_words() const noexcept {
        const uint32_t control =
            static_cast<uint32_t>(kMatmulOpBlockScaleFp32) |
            (first ? (1u << 8u) : 0u) |
            ((static_cast<uint32_t>(wformat) & 7u) << 9u) |
            ((static_cast<uint32_t>(wscale_group) & 3u) << 12u) |
            ((static_cast<uint32_t>(wbank) & 1u) << 14u) |
            ((static_cast<uint32_t>(act_mode) & 3u) << 15u) |
            (requant_to_bank2 ? (1u << 17u) : 0u);
        const uint32_t dims =
            static_cast<uint32_t>(m) |
            (static_cast<uint32_t>(n) << 8u) |
            (static_cast<uint32_t>(k) << 16u);
        return {control, dims, 0u, 0u, 0u, 0u, 0u, 0u};
    }
};

struct DeviceInfo {
    uint32_t capacity_bytes = 0;
    uint32_t max_transfer_bytes = 0;
    uint32_t capabilities = 0;
    uint32_t descriptor_words = 0;
    uint32_t layout_profile = 0;
    uint32_t max_dims = 0;
    uint32_t lanes = 0;
    uint32_t revision = 0;
};

struct AsicStats {
    bool busy = false;
    bool last_valid = false;
    uint8_t active_wbank = 0;
    uint8_t last_done_status = kStatusDone;
    uint32_t cycles_total = 0;
    uint32_t cycles_compute = 0;
    uint32_t cycles_wait = 0;
    uint32_t sram_ops = 0;
};

struct ProjectionMetrics {
    uint64_t tiles_executed = 0;
    uint64_t engine_cycles_total = 0;
    uint64_t engine_cycles_compute = 0;
    uint64_t engine_cycles_wait = 0;
    uint64_t sram_ops = 0;
    uint64_t bytes_written = 0;
    uint64_t bytes_read = 0;
};

// ==================== Zero-UB Binary & CRC-32C Helpers ====================

[[nodiscard]] constexpr uint16_t read_u16_le(std::span<const uint8_t> b, size_t off) noexcept {
    return static_cast<uint16_t>(b[off]) |
           static_cast<uint16_t>(static_cast<uint16_t>(b[off + 1]) << 8u);
}

[[nodiscard]] constexpr uint32_t read_u32_le(std::span<const uint8_t> b, size_t off) noexcept {
    return static_cast<uint32_t>(b[off]) |
           (static_cast<uint32_t>(b[off + 1]) << 8u) |
           (static_cast<uint32_t>(b[off + 2]) << 16u) |
           (static_cast<uint32_t>(b[off + 3]) << 24u);
}

constexpr void write_u16_le(std::span<uint8_t> b, size_t off, uint16_t v) noexcept {
    b[off] = static_cast<uint8_t>(v & 0xFFu);
    b[off + 1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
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

[[nodiscard]] constexpr std::array<uint32_t, 256> make_crc32c_table() noexcept {
    std::array<uint32_t, 256> table{};
    for (uint32_t i = 0; i < 256u; ++i) {
        uint32_t c = i;
        for (int b = 0; b < 8; ++b) {
            c = (c >> 1u) ^ ((c & 1u) ? 0x82F63B78u : 0u);
        }
        table[i] = c;
    }
    return table;
}

inline constexpr auto kCrc32cTable = make_crc32c_table();

[[nodiscard]] inline uint32_t crc32c_update(uint32_t state, std::span<const uint8_t> data) noexcept {
    uint32_t crc = state;
    for (uint8_t byte : data) {
        crc = kCrc32cTable[(crc ^ byte) & 0xFFu] ^ (crc >> 8u);
    }
    return crc;
}

[[nodiscard]] inline uint32_t crc32c(std::span<const uint8_t> data) noexcept {
    return ~crc32c_update(0xFFFFFFFFu, data);
}

[[nodiscard]] inline uint32_t crc32c_words(std::span<const uint32_t> words) noexcept {
    uint32_t crc = 0xFFFFFFFFu;
    for (uint32_t w : words) {
        const std::array<uint8_t, 4> bytes = {
            static_cast<uint8_t>(w & 0xFFu),
            static_cast<uint8_t>((w >> 8u) & 0xFFu),
            static_cast<uint8_t>((w >> 16u) & 0xFFu),
            static_cast<uint8_t>((w >> 24u) & 0xFFu),
        };
        crc = crc32c_update(crc, bytes);
    }
    return ~crc;
}

// IEEE-754 binary16 conversions (bit-exact round-to-nearest-even)
[[nodiscard]] uint16_t f32_to_f16_bits(float value) noexcept;
[[nodiscard]] float f16_bits_to_f32(uint16_t bits) noexcept;

// Exact Profile-2 Rev 2/3 deterministic FP32 arithmetic (matches fp32_block_scaler.sv & fp32_epilogue.sv)
[[nodiscard]] bool scale_dot_to_fp32_bits(int32_t dot, uint16_t sx_bits, uint16_t sw_bits, uint32_t& out_bits) noexcept;
[[nodiscard]] uint32_t penzai_fadd_bits(uint32_t a_bits, uint32_t b_bits) noexcept;
[[nodiscard]] uint32_t apply_act_bits(uint32_t x_bits, ActMode act) noexcept;
void requant_k32_block(std::span<const uint32_t, 32> y_bits, uint16_t& out_sx, std::span<int8_t, 32> out_q8) noexcept;

[[nodiscard]] constexpr uint32_t wscale_rows(uint16_t k, ScaleGroup grp) noexcept {
    switch (grp) {
        case ScaleGroup::K32: return static_cast<uint32_t>(k) / 32u;
        case ScaleGroup::K64: return (static_cast<uint32_t>(k) + 63u) / 64u;
        case ScaleGroup::K128: return (static_cast<uint32_t>(k) + 127u) / 128u;
    }
    return 1u;
}

}  // namespace penzai
