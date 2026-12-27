// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "penzai/model.hpp"

namespace penzai {

// Four-port issue-order weight packers matching the KR260 engine RTL contract.
[[nodiscard]] size_t packed_bytes(EngineWeightFormat fmt, uint32_t rows, uint32_t k) noexcept;

[[nodiscard]] Result<std::vector<uint8_t>> pack_matrix(
    EngineWeightFormat fmt,
    uint32_t rows,
    uint32_t k,
    std::span<const uint8_t> gguf_bytes);

[[nodiscard]] Result<std::vector<uint8_t>> pack_fused_qkv(
    EngineWeightFormat fmt,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t k,
    std::span<const uint8_t> q_bytes,
    std::span<const uint8_t> k_bytes,
    std::span<const uint8_t> v_bytes);

[[nodiscard]] Result<std::vector<uint8_t>> pack_fused_gate_up(
    EngineWeightFormat fmt,
    uint32_t ffn_dim,
    uint32_t k,
    std::span<const uint8_t> gate_bytes,
    std::span<const uint8_t> up_bytes);

[[nodiscard]] std::vector<uint8_t> generate_rope_table(const EngineModelSpec& spec);

[[nodiscard]] std::vector<uint32_t> build_qwen3_program(const EngineModelSpec& spec);

}  // namespace penzai
