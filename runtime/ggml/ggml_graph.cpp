// SPDX-License-Identifier: Apache-2.0
#include "ggml_graph.hpp"

#include <string>
#include <string_view>

#include "ggml-backend.h"

namespace penzai::ggml_plugin {
namespace {

bool host_tensor(const ggml_tensor& tensor) {
    return (tensor.data || ggml_is_empty(&tensor)) &&
           (!tensor.buffer || ggml_backend_buffer_is_host(tensor.buffer)) &&
           ggml_is_contiguous(&tensor);
}

bool input_vector(const ggml_tensor* tensor) {
    return tensor && tensor->type == GGML_TYPE_I32 && ggml_is_vector(tensor) &&
           (tensor->flags & GGML_TENSOR_FLAG_INPUT) && host_tensor(*tensor);
}

std::span<const int32_t> integers(const ggml_tensor& tensor) {
    return {static_cast<const int32_t*>(tensor.data), static_cast<size_t>(tensor.ne[0])};
}

}  // namespace

Result<EngineModelTensors> bind_graph_model(ggml_cgraph* graph) {
    // Scheduler views omit the leaf array. Walk the live operands, including
    // mmap-backed weights that never passed through a buffer upload callback.
    TensorMap tensors;
    const int nodes = ggml_graph_n_nodes(graph);
    for (int i = 0; i < nodes; ++i) {
        for (const auto* src : ggml_graph_node(graph, i)->src) {
            if (!src || src->op != GGML_OP_NONE) continue;
            const std::string_view name(src->name);
            if (!name.ends_with(".weight") && !name.ends_with(".bias")) continue;
            if (!ggml_is_matrix(src) || !host_tensor(*src)) {
                return Error{ErrorCode::InvalidArgument, "expected a contiguous host weight: " + std::string(name)};
            }
            const TensorView view{src->data, ggml_nbytes(src), static_cast<uint32_t>(src->type),
                                  src->ne[0], src->ne[1]};
            const auto [it, inserted] = tensors.try_emplace(std::string(name), view);
            // llama.cpp may place a second copy of the tied embedding on the output device.
            const auto& prev = it->second;
            if (!inserted && (prev.type != view.type || prev.ne0 != view.ne0 || prev.ne1 != view.ne1 ||
                              (name != "token_embd.weight" && prev.data != view.data))) {
                return Error{ErrorCode::InvalidArgument, "conflicting model weights: " + std::string(name)};
            }
        }
    }
    return bind_bonsai_model(tensors);
}

Result<Batch> read_batch(ggml_cgraph* graph, const EngineModelSpec& spec, uint32_t capacity, uint32_t kv_length) {
    const ggml_tensor* tokens = nullptr;
    const ggml_tensor* positions = nullptr;
    const ggml_tensor* ids = nullptr;
    uint32_t ropes = 0;
    const int nodes = ggml_graph_n_nodes(graph);
    for (int i = 0; i < nodes; ++i) {
        const auto* node = ggml_graph_node(graph, i);
        if (!(node->flags & GGML_TENSOR_FLAG_COMPUTE)) continue;
        if (node->op == GGML_OP_ROPE) {
            const auto* pos = node->src[1];
            if (!pos || std::string_view(pos->name) != "inp_pos" || (positions && positions != pos)) {
                return Error{ErrorCode::InvalidArgument, "expected a single inp_pos shared by all RoPE operations"};
            }
            positions = pos;
            ++ropes;
        } else if (node->op == GGML_OP_GET_ROWS) {
            const auto* index = node->src[1];
            const std::string_view name(index ? index->name : "");
            if (name == "inp_tokens" && !tokens && node->src[0] &&
                std::string_view(node->src[0]->name) == "token_embd.weight") {
                tokens = index;
            } else if (name == "out_ids" && (!ids || ids == index)) {
                ids = index;
            } else {
                return Error{ErrorCode::Unsupported, "unsupported row selection in Bonsai graph"};
            }
        }
    }

    if (!tokens || !positions || !ids || ropes != 2u * spec.layers) {
        return Error{ErrorCode::InvalidArgument,
                     "expected a full Bonsai graph with inp_tokens, inp_pos and out_ids (use -ngl 999)"};
    }
    if (!input_vector(tokens) || !input_vector(positions) || tokens->ne[0] <= 0 ||
        tokens->ne[0] > capacity || positions->ne[0] != tokens->ne[0]) {
        return Error{ErrorCode::InvalidArgument, "expected equal contiguous I32 token and position vectors within KV capacity"};
    }
    if (!input_vector(ids) || ids->ne[0] < 0 || ids->ne[0] > tokens->ne[0]) {
        return Error{ErrorCode::InvalidArgument, "expected a contiguous I32 out_ids vector"};
    }

    const auto* output = ggml_graph_node(graph, nodes - 1);
    if (std::string_view(output->name) != "result_output" || output->op != GGML_OP_MUL_MAT ||
        output->type != GGML_TYPE_F32 || !ggml_is_matrix(output) || output->ne[0] != spec.vocab_size ||
        output->ne[1] != ids->ne[0] || !host_tensor(*output)) {
        return Error{ErrorCode::InvalidArgument, "expected final result_output as contiguous F32 [vocabulary, outputs]"};
    }
    const auto n_logits = static_cast<size_t>(ids->ne[0]) * spec.vocab_size;
    Batch batch{integers(*tokens), integers(*positions), integers(*ids),
                {static_cast<float*>(output->data), n_logits}, spec.vocab_size};
    const int32_t base = batch.positions.front();
    if (base < 0 || static_cast<size_t>(base) + batch.tokens.size() > capacity) {
        return Error{ErrorCode::OutOfRange, "positions outside FPGA KV capacity"};
    }
    if (static_cast<uint32_t>(base) > kv_length) {
        return Error{ErrorCode::InvalidArgument, "KV gap: use --parallel 1 --no-context-shift --cache-ram 0"};
    }
    for (size_t i = 0; i < batch.tokens.size(); ++i) {
        if (batch.tokens[i] < 0 || static_cast<uint32_t>(batch.tokens[i]) >= spec.vocab_size) {
            return Error{ErrorCode::OutOfRange, "token ID outside the model vocabulary"};
        }
        if (batch.positions[i] < 0 || static_cast<size_t>(batch.positions[i]) != static_cast<size_t>(base) + i) {
            return Error{ErrorCode::InvalidArgument, "FPGA requires consecutive positions for a single sequence"};
        }
    }
    int32_t prev = -1;
    for (const int32_t id : batch.output_ids) {
        if (id <= prev || id >= tokens->ne[0]) {
            return Error{ErrorCode::InvalidArgument, "out_ids must be strictly increasing token indices"};
        }
        prev = id;
    }
    return batch;
}

}  // namespace penzai::ggml_plugin
