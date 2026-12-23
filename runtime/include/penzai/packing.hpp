// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "penzai/result.hpp"
#include "penzai/types.hpp"

namespace penzai {

// Pack row-major W[K, N] (index = r * n + col) into 16-lane panel-major bytes for Profile-2 Rev 2.
[[nodiscard]] Result<std::vector<uint8_t>> pack_weights_tile(
    std::span<const int8_t> weights_kn,
    uint8_t n,
    uint16_t k,
    WeightFormat wformat);

// Unpack 16-lane panel-major bytes back into row-major W[K, N].
[[nodiscard]] Result<std::vector<int8_t>> unpack_weights_tile(
    std::span<const uint8_t> packed,
    uint8_t n,
    uint16_t k,
    WeightFormat wformat);

// Quantize FP32 activations X[M, K] row-major into K32 signed INT8 blocks + FP16 Sx[M, K/32].
struct QuantizedActivations {
    uint32_t m = 0;
    uint32_t k = 0;
    std::vector<int8_t> q8;    // [M * K]
    std::vector<uint16_t> sx;  // [M * (K / 32)] FP16 bits
};

[[nodiscard]] Result<QuantizedActivations> quantize_activations_k32(
    std::span<const float> x_mk,
    uint32_t m,
    uint32_t k);

// Reuse caller-owned storage. Each row has width real values followed by
// implicit zeros through padded_k. On failure the result must be discarded.
[[nodiscard]] Status quantize_activations_k32_into(
    std::span<const float> x, uint32_t m, uint32_t width, uint32_t padded_k,
    QuantizedActivations& out);

// Pre-packed whole linear projection matrix W[N_out, K_in] stored as ready-to-stream
// Profile-2 tiles. The same projection works for any input row count.
struct PackedProjection {
    uint32_t n_out = 0;
    uint32_t k_in = 0;
    uint8_t tile_n = 64;   // 64 for Q1/Q2/Sherry/Q4; 32 for Q8_0 at K=128
    uint16_t tile_k = 128; // Maximum K per tile, aligned to the weight scale group.
    WeightFormat wformat = WeightFormat::Q2_0;
    ScaleGroup wscale_group = ScaleGroup::K64;

    struct Tile {
        uint32_t n0 = 0;
        uint32_t k0 = 0;
        uint8_t n = 0;
        uint16_t k = 0;
        std::vector<uint8_t> w_bytes;  // <= 4096 B, 4-byte aligned
        std::vector<uint8_t> sw_bytes; // FP16 Sw[Gw, n], 4-byte aligned
    };

    // Ordered by n-tile outer, k-tile inner so Bank-3 FP32 accumulators stay resident across K!
    std::vector<Tile> tiles;
};

// Choose once from the device and weight shape. M varies across calls to the same projection.
[[nodiscard]] uint16_t projection_tile_k(
    const DeviceInfo& device, uint32_t n_out, uint32_t k_in,
    WeightFormat wformat, ScaleGroup wscale_group) noexcept;

// Repack full dense W[N_out, K_in] + FP16 scales Sw[N_out, K_in / group] into Profile-2 tiles.
// The low-level packer keeps the Rev 2 default. Pass projection_tile_k(...) to use device capabilities.
[[nodiscard]] Result<PackedProjection> pack_dense_projection(
    std::span<const int8_t> weights_nk,   // [N_out * K_in], row-major by output channel
    std::span<const uint16_t> scales_ng,  // [N_out * groups_per_row] FP16 bits
    uint32_t n_out,
    uint32_t k_in,
    WeightFormat wformat,
    ScaleGroup wscale_group,
    uint16_t max_tile_k = 128u);

// Repack raw GGUF tensor bytes. Omitting device information preserves the K128 limit.
//   - Q1_0 (GGUF type: 128 weights = 2B FP16 + 16B bits = 18 B / 128)
//   - Q2_0 (GGUF type 42: 64 weights = 2B FP16 + 16B 2-bit codes = 18 B / 64)
//   - Q4_0 (GGUF type 2:  32 weights = 2B FP16 + 16B nibbles = 18 B / 32)
//   - Q8_0 (GGUF type 8:  32 weights = 2B FP16 + 32B int8 = 34 B / 32)
[[nodiscard]] Result<PackedProjection> repack_gguf_tensor(
    std::span<const uint8_t> raw_gguf,
    uint32_t n_out,
    uint32_t k_in,
    WeightFormat wformat,
    const DeviceInfo& device = {});

}  // namespace penzai
