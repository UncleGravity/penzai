// SPDX-License-Identifier: Apache-2.0
#include "penzai/fpga_lower.hpp"

#include <cstring>
#include <string_view>

namespace penzai {

namespace {

constexpr uint64_t kFnvOffset = 0xcbf29ce484222325ULL;
constexpr uint64_t kFnvPrime = 0x100000001b3ULL;

inline void fnv_mix_u64(uint64_t& h, uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) {
        h ^= (v >> (i * 8)) & 0xFFU;
        h *= kFnvPrime;
    }
}

inline void fnv_mix_str(uint64_t& h, std::string_view s) noexcept {
    for (char c : s) {
        h ^= static_cast<uint8_t>(c);
        h *= kFnvPrime;
    }
    h ^= 0xFFU;
    h *= kFnvPrime;
}

// Encodes op name to the KR260 command record opcode slot.
uint32_t encode_plan_opcode(std::string_view op_name) noexcept {
    if (op_name == "GET_ROWS") return 1U;
    if (op_name == "RMS_NORM") return 2U;
    if (op_name == "MUL_MAT") return 3U;
    if (op_name == "ROPE") return 4U;
    if (op_name == "FLASH_ATTN_EXT" || op_name == "SOFT_MAX") return 5U;
    if (op_name == "SILU" || op_name == "GLU" || op_name == "MUL") return 6U;
    if (op_name == "ADD") return 7U;
    if (op_name == "CPY" || op_name == "SET_ROWS" || op_name == "CONT") return 8U;
    if (op_name == "VIEW" || op_name == "RESHAPE" || op_name == "PERMUTE" || op_name == "TRANSPOSE") return 9U;
    return 0U;
}

}  // namespace

FpgaGraphLowerer::FpgaGraphLowerer(FpgaPlanDevice& device, bool fail_closed_on_split)
    : device_(device), fail_closed_on_split_(fail_closed_on_split) {}

FpgaGraphLowerer::~FpgaGraphLowerer() {
    clear_cache();
}

void FpgaGraphLowerer::clear_cache() {
    for (auto& [hash, plan] : cache_) {
        (void)hash;
        if (plan.ddr_addr != 0ULL) {
            device_.ddr_free(plan.ddr_addr);
            plan.ddr_addr = 0ULL;
        }
    }
    cache_.clear();
}

bool FpgaGraphLowerer::is_supported_fpga_op(std::string_view op_name) noexcept {
    return encode_plan_opcode(op_name) != 0U || op_name == "NONE" || op_name == "DUP";
}

uint64_t FpgaGraphLowerer::hash_graph(std::span<const GraphNodeDesc> nodes) noexcept {
    uint64_t h = kFnvOffset;
    fnv_mix_u64(h, nodes.size());
    for (const auto& n : nodes) {
        fnv_mix_u64(h, n.op_code);
        fnv_mix_str(h, n.op_name);
        fnv_mix_u64(h, n.dst_ddr_addr);
        fnv_mix_u64(h, n.src0_ddr_addr);
        fnv_mix_u64(h, n.src1_ddr_addr);
        fnv_mix_u64(h, (static_cast<uint64_t>(n.ne0) << 32) | n.ne1);
        fnv_mix_u64(h, (static_cast<uint64_t>(n.ne2) << 32) | n.ne3);
        fnv_mix_u64(h, n.dtype);
    }
    return h;
}

Result<const CompiledFpgaPlan*> FpgaGraphLowerer::compile_or_get(
    std::span<const GraphNodeDesc> nodes) {
    if (nodes.empty()) {
        return Error{ErrorCode::InvalidArgument, "cannot lower empty graph to FPGA plan"};
    }

    // Fail-closed split guard: verify every non-noop compute node is FPGA-supported
    // and backed by FPGA DDR so ggml_backend_sched never silently bounces to CPU.
    for (const auto& n : nodes) {
        if (n.op_name == "NONE") continue;
        if (!is_supported_fpga_op(n.op_name)) {
            if (fail_closed_on_split_) {
                return Error{
                    ErrorCode::GraphSplitRejected,
                    "fail-closed FPGA graph split rejected: unsupported op '" + n.op_name +
                        "' on tensor '" + n.tensor_name + "'"};
            }
        }
        if (fail_closed_on_split_ && !n.resident_on_fpga &&
            n.op_name != "VIEW" && n.op_name != "RESHAPE" &&
            n.op_name != "PERMUTE" && n.op_name != "TRANSPOSE") {
            return Error{
                ErrorCode::GraphSplitRejected,
                "fail-closed FPGA graph split rejected: tensor '" + n.tensor_name +
                    "' (" + n.op_name + ") is not resident in FPGA DDR"};
        }
    }

    const uint64_t h = hash_graph(nodes);
    if (auto it = cache_.find(h); it != cache_.end()) {
        ++cache_hits_;
        return &it->second;
    }
    ++cache_misses_;

    CompiledFpgaPlan plan{};
    plan.graph_hash = h;
    plan.records.reserve(nodes.size());

    uint32_t seq = 0;
    for (const auto& n : nodes) {
        const uint32_t opc = encode_plan_opcode(n.op_name);
        if (opc == 0U || opc == 9U) continue;  // Skip metadata-only view/reshape ops

        FpgaPlanRecord rec{};
        rec.words[0] = (1U << 16) | opc;  // Version 1 | opcode
        rec.words[1] = ++seq;
        rec.words[2] = n.ne0;
        rec.words[3] = n.ne1;
        rec.words[4] = n.ne2;
        rec.words[5] = n.ne3;
        rec.words[6] = n.dtype;
        rec.words[18] = static_cast<uint32_t>(n.dst_ddr_addr & 0xFFFFFFFFULL);
        rec.words[19] = static_cast<uint32_t>(n.dst_ddr_addr >> 32);
        rec.words[20] = static_cast<uint32_t>(n.src0_ddr_addr & 0xFFFFFFFFULL);
        rec.words[21] = static_cast<uint32_t>(n.src0_ddr_addr >> 32);
        rec.words[22] = static_cast<uint32_t>(n.src1_ddr_addr & 0xFFFFFFFFULL);
        rec.words[23] = static_cast<uint32_t>(n.src1_ddr_addr >> 32);
        plan.records.push_back(rec);

        // Track the final output tensor as the logits buffer.
        if (n.dst_ddr_addr != 0ULL) {
            plan.logits_ddr_addr = n.dst_ddr_addr;
            plan.vocab_size = n.ne0;
        }
    }

    if (plan.records.empty()) {
        return Error{ErrorCode::InvalidArgument, "graph contained no executable FPGA compute records"};
    }

    plan.record_count = static_cast<uint32_t>(plan.records.size());
    const size_t plan_bytes = plan.records.size() * sizeof(FpgaPlanRecord);
    const uint64_t ddr_addr = device_.ddr_alloc(plan_bytes, 128);
    if (ddr_addr == 0ULL) {
        return Error{ErrorCode::OutOfMemory, "failed to allocate FPGA DDR buffer for compiled plan"};
    }

    std::vector<uint8_t> raw(plan_bytes);
    std::memcpy(raw.data(), plan.records.data(), plan_bytes);
    auto wr = device_.ddr_write(ddr_addr, raw);
    if (!wr) {
        device_.ddr_free(ddr_addr);
        return wr.error();
    }
    plan.ddr_addr = ddr_addr;

    auto [it, inserted] = cache_.emplace(h, std::move(plan));
    (void)inserted;
    return &it->second;
}

Result<FpgaPlanCompletion> FpgaGraphLowerer::run(
    const CompiledFpgaPlan& plan,
    uint32_t position,
    std::span<const uint32_t> token_ids) {
    if (token_ids.empty() || token_ids.size() > 8) {
        return Error{ErrorCode::InvalidArgument, "FPGA plan execution requires 1..8 token IDs"};
    }
    FpgaPlanRequest req{};
    req.plan_ddr_addr = plan.ddr_addr;
    req.record_count = plan.record_count;
    req.tag = next_tag_++;
    if (next_tag_ == 0U) next_tag_ = 1U;
    req.position = position;
    req.token_count = static_cast<uint32_t>(token_ids.size());
    for (size_t i = 0; i < token_ids.size(); ++i) {
        req.token_ids[i] = token_ids[i];
    }
    req.logits_ddr_addr = plan.logits_ddr_addr;
    req.vocab_size = plan.vocab_size;
    return device_.execute_plan(req);
}

}  // namespace penzai
