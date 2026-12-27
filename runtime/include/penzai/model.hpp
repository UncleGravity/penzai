// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "penzai/result.hpp"

namespace penzai {

// Supported resident FPGA engine weight formats (matches MODEL_SPEC_WEIGHT_FMT).
enum class EngineWeightFormat : uint8_t {
    Q1_0 = 1,
    Q2_0 = 2,
};

struct EngineModelSpec {
    uint16_t spec_id = 1;       // 1 = Bonsai-1.7B, 2 = Bonsai-4B
    uint16_t layers = 28;
    uint32_t context_length = 32768;
    uint32_t model_dim = 2048;
    uint32_t ffn_dim = 6144;
    uint16_t query_heads = 16;
    uint16_t kv_heads = 8;
    uint16_t head_dim = 128;
    uint32_t vocab_size = 151669;
    bool tied_embeddings = true;
    uint32_t rope_original_context = 8192;
    float rope_scaling_factor = 4.0f;
    float rope_freq_base = 1000000.0f;

    [[nodiscard]] static EngineModelSpec bonsai_1_7b() noexcept { return EngineModelSpec{}; }
    [[nodiscard]] static EngineModelSpec bonsai_4b() noexcept {
        EngineModelSpec s{};
        s.spec_id = 2;
        s.layers = 36;
        s.model_dim = 2560;
        s.ffn_dim = 9728;
        s.query_heads = 32;
        s.kv_heads = 8;
        s.rope_freq_base = 5000000.0f;
        return s;
    }

    [[nodiscard]] uint32_t query_width() const noexcept {
        return static_cast<uint32_t>(query_heads) * head_dim;
    }
    [[nodiscard]] uint32_t kv_width() const noexcept {
        return static_cast<uint32_t>(kv_heads) * head_dim;
    }
    [[nodiscard]] uint32_t qkv_bundle_rows() const noexcept {
        return query_width() + 2u * kv_width();
    }
    [[nodiscard]] uint32_t gate_up_bundle_rows() const noexcept { return 2u * ffn_dim; }
    [[nodiscard]] uint64_t kv_cache_bytes(uint32_t cap_tokens) const noexcept {
        return static_cast<uint64_t>(layers) * cap_tokens * (2ULL * kv_width()) * 2ULL;
    }
    [[nodiscard]] uint64_t rope_table_bytes() const noexcept {
        return static_cast<uint64_t>(context_length) * head_dim * 4ULL;
    }
};

// Raw un-repacked GGUF tensor views for one transformer layer.
struct EngineLayerTensors {
    std::span<const uint8_t> wq;
    std::span<const uint8_t> wk;
    std::span<const uint8_t> wv;
    std::span<const uint8_t> wo;
    std::span<const uint8_t> wgate;
    std::span<const uint8_t> wup;
    std::span<const uint8_t> wdown;
    std::span<const uint8_t> attn_norm;    // FP32 [model_dim]
    std::span<const uint8_t> attn_q_norm;  // FP32 [head_dim]
    std::span<const uint8_t> attn_k_norm;  // FP32 [head_dim]
    std::span<const uint8_t> ffn_norm;     // FP32 [model_dim]
};

struct EngineModelTensors {
    EngineModelSpec spec;
    EngineWeightFormat format = EngineWeightFormat::Q1_0;
    std::span<const uint8_t> embedding;
    std::span<const uint8_t> lm_head;      // May equal embedding when tied_embeddings=true
    std::span<const uint8_t> output_norm;  // FP32 [model_dim]
    std::vector<EngineLayerTensors> layers;
};

// Both ggml and the file reader supply contiguous tensors in GGUF dimension order.
// A vector has ne1 = 1. The caller owns the storage through load_and_seal().
struct TensorView {
    const void* data = nullptr;
    size_t nbytes = 0;
    uint32_t type = 0;
    int64_t ne0 = 0;
    int64_t ne1 = 0;
};

using TensorMap = std::unordered_map<std::string, TensorView>;
[[nodiscard]] Result<EngineModelTensors> bind_bonsai_model(const TensorMap& tensors);

// Returned tensors borrow the read-only mapping. Keep the file alive through load_and_seal().
class GgufFile {
public:
    [[nodiscard]] static Result<GgufFile> load(const std::string& path);
    [[nodiscard]] size_t tensor_count() const noexcept { return tensors_.size(); }
    [[nodiscard]] Result<std::span<const uint8_t>> tensor_bytes(const std::string& name) const;
    [[nodiscard]] Result<EngineModelTensors> bind_bonsai_model() const;

private:
    std::shared_ptr<const uint8_t> mapping_;
    TensorMap tensors_;
    std::unordered_map<std::string, uint32_t> parameters_;
};

}  // namespace penzai
