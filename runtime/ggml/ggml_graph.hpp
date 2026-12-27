// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>

#include "ggml.h"
#include "penzai/model.hpp"

namespace penzai::ggml_plugin {

[[nodiscard]] Result<EngineModelTensors> bind_graph_model(ggml_cgraph* graph);

// Views into the current scheduled graph. No references to ggml storage survive a compute call.
struct Batch {
    std::span<const int32_t> tokens;
    std::span<const int32_t> positions;
    std::span<const int32_t> output_ids;
    std::span<float> logits;
    uint32_t vocab;
};

[[nodiscard]] Result<Batch> read_batch(
    ggml_cgraph* graph, const EngineModelSpec& spec, uint32_t kv_capacity, uint32_t kv_length);

// The FPGA returns logits for the final token of a tile. End a tile at every
// requested output, including sparse selections and prefill with zero outputs.
template <typename Engine>
Status execute_batch(Engine& engine, const Batch& batch, uint32_t& kv_length) {
    const auto base = static_cast<uint32_t>(batch.positions.front());
    // A failed run may have overwritten an earlier prefix. Require a fresh
    // position-zero batch before using the hardware history again.
    kv_length = 0;
    if (base == 0) {
        if (auto status = engine.clear_run(); !status) return status;
    }

    const bool dma = engine.has_logits_dma();
    std::array<uint32_t, 8> tile{};
    size_t row = 0;
    for (size_t offset = 0; offset < batch.tokens.size();) {
        const bool pending = row < batch.output_ids.size();
        const size_t end = pending ? static_cast<size_t>(batch.output_ids[row]) + 1 : batch.tokens.size();
        const size_t count = std::min(tile.size(), end - offset);
        const bool emit = pending && offset + count == end;
        std::span<float> dst;
        if (emit) dst = batch.logits.subspan(row * batch.vocab, batch.vocab);
        for (size_t i = 0; i < count; ++i) tile[i] = static_cast<uint32_t>(batch.tokens[offset + i]);

        const uint32_t position = base + static_cast<uint32_t>(offset);
        auto step = engine.execute_tokens(position, std::span(tile).first(count), emit,
                                          /*capture_metrics=*/false, dma ? dst : std::span<float>{});
        if (!step) return step.error();
        if (emit && !dma) {
            if (step->token >= batch.vocab || !std::isfinite(step->logit)) {
                return Error{ErrorCode::HardwareFault, "invalid top-1 result from FPGA"};
            }
            std::fill(dst.begin(), dst.end(), -std::numeric_limits<float>::infinity());
            dst[step->token] = step->logit;
        }
        if (emit) ++row;
        offset += count;
    }

    kv_length = base + static_cast<uint32_t>(batch.tokens.size());
    return ok_status();
}

}  // namespace penzai::ggml_plugin
