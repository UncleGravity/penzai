// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "penzai/model.hpp"
#include "penzai/device.hpp"

namespace penzai {

inline constexpr size_t kDefaultHeapBytes = 1500ULL * 1024ULL * 1024ULL;

[[nodiscard]] uint64_t required_ddr_bytes(
    const EngineModelSpec& spec, EngineWeightFormat fmt, uint32_t kv_capacity, bool logits_dma = true) noexcept;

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

// Complete resident KR260 engine controller: packs & uploads a GGUF model to XRT DDR,
// seals the hardware model spec & program, and executes 1..8 token tiles per MMIO kick.
class FpgaEngine {
public:
    FpgaEngine(std::unique_ptr<RegWindow> win, std::unique_ptr<DdrHeap> heap);
    ~FpgaEngine();

    FpgaEngine(const FpgaEngine&) = delete;
    FpgaEngine& operator=(const FpgaEngine&) = delete;

    [[nodiscard]] static Result<std::unique_ptr<FpgaEngine>> open_kr260(
        uint64_t mmio_base = engine_regs::kKernelBaseAddr,
        size_t ddr_heap_bytes = kDefaultHeapBytes);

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
    uint32_t next_tag_ = 1;
    uint64_t ddr_bytes_used_ = 0;
    std::vector<uint64_t> owned_allocs_;
};

}  // namespace penzai
