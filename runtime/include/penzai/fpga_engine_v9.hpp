// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "penzai/result.hpp"
#include "penzai/xrt_mmio.hpp"

namespace penzai {

// Supported resident FPGA engine v9 weight formats (matches MODEL_SPEC_WEIGHT_FMT).
enum class EngineWeightFormat : uint8_t {
    Q1_0 = 1,
    Q2_0 = 2,
};

struct EngineModelSpec {
    uint16_t spec_id = 1;       // 1 = Bonsai-1.7B, 2 = Bonsai-4B, 3 = Bonsai-8B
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

struct EngineMetricsSnapshot {
    static constexpr size_t kMetricCount = 40;
    bool valid = false;
    uint32_t status = 0;
    uint32_t tag = 0;
    uint64_t overflow_mask = 0;
    std::array<uint64_t, kMetricCount> counters{};

    [[nodiscard]] uint64_t total_cycles() const noexcept { return counters[0]; }
    [[nodiscard]] uint64_t idle_cycles() const noexcept { return counters[1]; }
    [[nodiscard]] uint64_t embed_cycles() const noexcept { return counters[2]; }
    [[nodiscard]] uint64_t attn_norm_cycles() const noexcept { return counters[3]; }
    [[nodiscard]] uint64_t qkv_rope_cycles() const noexcept { return counters[4]; }
    [[nodiscard]] uint64_t kv_append_cycles() const noexcept { return counters[5]; }
    [[nodiscard]] uint64_t attention_cycles() const noexcept { return counters[6]; }
    [[nodiscard]] uint64_t o_resid_cycles() const noexcept { return counters[7]; }
    [[nodiscard]] uint64_t ffn_norm_cycles() const noexcept { return counters[8]; }
    [[nodiscard]] uint64_t gate_up_cycles() const noexcept { return counters[9]; }
    [[nodiscard]] uint64_t down_cycles() const noexcept { return counters[10]; }
    [[nodiscard]] uint64_t final_norm_cycles() const noexcept { return counters[11]; }
    [[nodiscard]] uint64_t lm_head_cycles() const noexcept { return counters[12]; }

    [[nodiscard]] uint64_t proj_weight_beats() const noexcept { return counters[24]; }
    [[nodiscard]] uint64_t proj_weight_src_empty() const noexcept { return counters[25]; }
    [[nodiscard]] uint64_t proj_weight_consumer_blocked() const noexcept { return counters[26]; }
    [[nodiscard]] uint64_t proj_selector_full() const noexcept { return counters[27]; }
    [[nodiscard]] uint64_t proj_selector_high_water() const noexcept { return counters[28]; }
    [[nodiscard]] uint64_t proj_q8_req() const noexcept { return counters[29]; }
    [[nodiscard]] uint64_t proj_q8_rsp() const noexcept { return counters[30]; }
    [[nodiscard]] uint64_t proj_q8_req_wait() const noexcept { return counters[31]; }
    [[nodiscard]] uint64_t proj_q8_rsp_wait() const noexcept { return counters[32]; }
    [[nodiscard]] uint64_t proj_drain() const noexcept { return counters[33]; }
    [[nodiscard]] uint64_t proj_bank_wait() const noexcept { return counters[34]; }
    [[nodiscard]] uint64_t weight_axi_r_beats() const noexcept { return counters[35]; }
    [[nodiscard]] uint64_t weight_axi_r_gap_ports() const noexcept { return counters[36]; }
    [[nodiscard]] uint64_t weight_zip_skew() const noexcept { return counters[37]; }
    [[nodiscard]] uint64_t history_axi_r_beats() const noexcept { return counters[38]; }
    [[nodiscard]] uint64_t kv_axi_w_beats() const noexcept { return counters[39]; }
};

struct EngineStepResult {
    uint32_t token = 0;
    float logit = 0.0f;
    uint64_t cycles = 0;
    uint32_t clk_hz = 0;
    uint32_t committed_kv_len = 0;
    EngineMetricsSnapshot metrics{};
};

// Four-port issue-order weight packers matching the KR260 engine v9 RTL contract.
[[nodiscard]] size_t engine_v9_packed_bytes(EngineWeightFormat fmt, uint32_t rows, uint32_t k) noexcept;

[[nodiscard]] Result<std::vector<uint8_t>> engine_v9_pack_matrix(
    EngineWeightFormat fmt,
    uint32_t rows,
    uint32_t k,
    std::span<const uint8_t> gguf_bytes);

[[nodiscard]] Result<std::vector<uint8_t>> engine_v9_pack_fused_qkv(
    EngineWeightFormat fmt,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t k,
    std::span<const uint8_t> q_bytes,
    std::span<const uint8_t> k_bytes,
    std::span<const uint8_t> v_bytes);

[[nodiscard]] Result<std::vector<uint8_t>> engine_v9_pack_fused_gate_up(
    EngineWeightFormat fmt,
    uint32_t ffn_dim,
    uint32_t k,
    std::span<const uint8_t> gate_bytes,
    std::span<const uint8_t> up_bytes);

[[nodiscard]] std::vector<uint8_t> engine_v9_generate_rope_table(const EngineModelSpec& spec);

[[nodiscard]] std::vector<uint32_t> engine_v9_build_qwen3_program(const EngineModelSpec& spec);

// Complete resident KR260 engine v9 controller: packs & uploads a GGUF model to XRT DDR,
// seals the hardware model spec & program, and executes 1..8 token tiles per MMIO kick.
class FpgaEngineV9 {
public:
    FpgaEngineV9(std::unique_ptr<RegWindow> win, std::unique_ptr<DdrHeap> heap);
    ~FpgaEngineV9();

    FpgaEngineV9(const FpgaEngineV9&) = delete;
    FpgaEngineV9& operator=(const FpgaEngineV9&) = delete;

    [[nodiscard]] static Result<std::unique_ptr<FpgaEngineV9>> open_kr260(
        uint64_t mmio_base = 0xA0000000ULL,
        size_t ddr_heap_bytes = 1500ULL * 1024ULL * 1024ULL);

    [[nodiscard]] Status check_identity();
    [[nodiscard]] Status clear_run();

    // Packs all model weights into XRT DDR, programs MODEL_SPEC + layer words + Qwen3 program,
    // seals hardware, and allocates a KV cache arena of `kv_capacity_tokens`.
    [[nodiscard]] Status load_and_seal(
        const EngineModelTensors& tensors,
        uint32_t kv_capacity_tokens = 4096);

    // Executes a 1..8 token step starting at `first_position` with a single MMIO doorbell kick.
    // When running on engine v10+ (`has_logits_dma() == true`) and `out_logits` is non-empty,
    // streams all `vocab_size` FP32 logits directly to DDR and copies them into `out_logits`.
    [[nodiscard]] Result<EngineStepResult> execute_tokens(
        uint32_t first_position,
        std::span<const uint32_t> token_ids,
        bool emit_logits = true,
        bool capture_metrics = false,
        std::span<float> out_logits = {});

    [[nodiscard]] uint32_t clk_hz() const noexcept { return clk_hz_; }
    [[nodiscard]] uint32_t hw_version() const noexcept { return hw_version_; }
    [[nodiscard]] bool has_logits_dma() const noexcept { return has_logits_dma_; }
    [[nodiscard]] bool is_sealed() const noexcept { return sealed_; }
    [[nodiscard]] const EngineModelSpec& spec() const noexcept { return spec_; }
    [[nodiscard]] uint64_t ddr_bytes_used() const noexcept { return ddr_bytes_used_; }

private:
    [[nodiscard]] Status drain_mailboxes();
    [[nodiscard]] Status wait_mailboxes_empty();
    [[nodiscard]] Status issue_model_op(uint32_t ctrl_bit, uint32_t ready_bit, uint32_t expected_mask, uint32_t expected_val);
    [[nodiscard]] Result<uint64_t> alloc_and_upload(std::span<const uint8_t> data, size_t align = 64);
    void release_allocations();

    std::unique_ptr<RegWindow> win_;
    std::unique_ptr<DdrHeap> heap_;
    uint32_t clk_hz_ = 0;
    uint32_t hw_version_ = 0;
    bool has_logits_dma_ = false;
    bool sealed_ = false;
    EngineModelSpec spec_{};
    uint64_t model_hash_ = 0;
    uint64_t kv_base_ = 0;
    uint32_t kv_capacity_ = 0;
    uint64_t logits_base_ = 0;
    size_t logits_alloc_bytes_ = 0;
    uint32_t next_tag_ = 1;
    uint64_t ddr_bytes_used_ = 0;
    std::vector<uint64_t> owned_allocs_;
};

// Minimal zero-dependency GGUF v3 file reader (for standalone penzai_bench --backend fpga --model).
struct GgufFile {
    struct TensorInfo {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t type = 0;
        uint64_t offset = 0;
        uint64_t nbytes = 0;
    };

    std::vector<uint8_t> raw_file;
    uint64_t data_offset = 0;
    std::vector<TensorInfo> tensors;

    [[nodiscard]] static Result<GgufFile> load(const std::string& path);
    [[nodiscard]] Result<std::span<const uint8_t>> tensor_bytes(const std::string& name) const;
    [[nodiscard]] const TensorInfo* find_tensor(const std::string& name) const noexcept;
    [[nodiscard]] Result<EngineModelTensors> bind_bonsai_model(EngineModelSpec spec, EngineWeightFormat fmt) const;
};

}  // namespace penzai
