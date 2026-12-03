// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "penzai/device.hpp"
#include "penzai/result.hpp"

namespace penzai {

// Normalized representation of a ggml_cgraph node inspected by the FPGA lowerer.
// Kept decoupled from ggml.h so libpenzai_runtime has zero llama.cpp dependency.
struct GraphNodeDesc {
    uint32_t op_code = 0;         // ggml_op integer enum value
    std::string op_name;          // Human-readable op name for fail-closed diagnostics
    std::string tensor_name;      // Tensor name
    uint64_t dst_ddr_addr = 0;    // Physical DDR address (0 if not resident in FPGA DDR)
    uint64_t src0_ddr_addr = 0;
    uint64_t src1_ddr_addr = 0;
    uint32_t ne0 = 0;
    uint32_t ne1 = 0;
    uint32_t ne2 = 0;
    uint32_t ne3 = 0;
    uint32_t dtype = 0;           // ggml_type integer enum value
    bool resident_on_fpga = false;
};

// Resident 128-byte (32x u32) command record matching the KR260 plan-mailbox ABI.
struct alignas(64) FpgaPlanRecord {
    std::array<uint32_t, 32> words{};
};
static_assert(sizeof(FpgaPlanRecord) == 128);

struct CompiledFpgaPlan {
    uint64_t graph_hash = 0;
    uint64_t ddr_addr = 0;        // Uploaded plan address in FPGA DDR (128B aligned)
    uint32_t record_count = 0;
    uint64_t logits_ddr_addr = 0;
    uint32_t vocab_size = 0;
    std::vector<FpgaPlanRecord> records;
};

// Lowers a whole decode/prefill graph into a resident KR260 command plan, caches
// compiled plans in DDR by structural graph hash, and enforces fail-closed
// execution (no silent CPU/FPGA graph splitting).
class FpgaGraphLowerer {
public:
    explicit FpgaGraphLowerer(FpgaPlanDevice& device, bool fail_closed_on_split = true);
    ~FpgaGraphLowerer();

    FpgaGraphLowerer(const FpgaGraphLowerer&) = delete;
    FpgaGraphLowerer& operator=(const FpgaGraphLowerer&) = delete;

    // Validates that all compute nodes are FPGA-supported & resident (fail-closed)
    // and compiles or fetches a cached DDR-resident command plan.
    [[nodiscard]] Result<const CompiledFpgaPlan*> compile_or_get(
        std::span<const GraphNodeDesc> nodes);

    // Executes a compiled plan with a single MMIO doorbell kick.
    [[nodiscard]] Result<FpgaPlanCompletion> run(
        const CompiledFpgaPlan& plan,
        uint32_t position,
        std::span<const uint32_t> token_ids);

    void clear_cache();

    [[nodiscard]] size_t cached_plan_count() const noexcept { return cache_.size(); }
    [[nodiscard]] uint64_t cache_hits() const noexcept { return cache_hits_; }
    [[nodiscard]] uint64_t cache_misses() const noexcept { return cache_misses_; }

private:
    [[nodiscard]] static uint64_t hash_graph(std::span<const GraphNodeDesc> nodes) noexcept;
    [[nodiscard]] static bool is_supported_fpga_op(std::string_view op_name) noexcept;

    FpgaPlanDevice& device_;
    bool fail_closed_on_split_ = true;
    std::unordered_map<uint64_t, CompiledFpgaPlan> cache_;
    uint64_t cache_hits_ = 0;
    uint64_t cache_misses_ = 0;
    uint32_t next_tag_ = 1;
};

}  // namespace penzai
