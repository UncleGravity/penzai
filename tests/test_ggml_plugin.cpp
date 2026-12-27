// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <array>
#include <cstdint>
#include <initializer_list>
#include <numeric>
#include <string_view>
#include <vector>

#include "ggml-backend.h"
#include "ggml_graph.hpp"
#include "penzai/engine.hpp"
#include "test_harness.hpp"

namespace {
using namespace penzai;
using namespace penzai::ggml_plugin;

TEST(load_fpga_plugin_and_use_host_buffers_without_hardware) {
    auto* reg = ggml_backend_load(PENZAI_PLUGIN_PATH);
    CHECK(reg);
    if (!reg) return;
    CHECK_EQ(std::string_view(ggml_backend_reg_name(reg)), "Penzai");
    CHECK_EQ(ggml_backend_reg_dev_count(reg), 1u);
    auto* dev = ggml_backend_reg_dev_get(reg, 0);
    CHECK(dev);
    if (!dev) return;

    ggml_backend_dev_props props{};
    ggml_backend_dev_get_props(dev, &props);
    CHECK_EQ(std::string_view(props.name), "PenzaiFPGA0");
    CHECK_EQ(props.type, GGML_BACKEND_DEVICE_TYPE_GPU);
    CHECK_EQ(props.memory_total, kDefaultHeapBytes);
    CHECK(!props.caps.async);
    auto* type = ggml_backend_dev_buffer_type(dev);
    CHECK_EQ(ggml_backend_buft_get_device(type), dev);
    CHECK_EQ(std::string_view(ggml_backend_buft_name(type)), "Penzai_FPGA");
    CHECK(ggml_backend_dev_supports_buft(dev, type));
    CHECK(ggml_backend_dev_supports_buft(dev, ggml_backend_cpu_buffer_type()));

    auto* ctx = ggml_init({1u << 20, nullptr, true});
    auto* weight = ggml_new_tensor_2d(ctx, GGML_TYPE_Q1_0, 128, 4);
    auto* input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 128);
    auto* projection = ggml_mul_mat(ctx, weight, input);
    CHECK(ggml_backend_dev_supports_op(dev, projection));
    CHECK(ggml_backend_dev_supports_op(dev, ggml_dup(ctx, input)));
    CHECK(!ggml_backend_dev_supports_op(dev, ggml_argmax(ctx, projection)));

    auto* buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, type);
    CHECK(buffer && ggml_backend_buffer_is_host(buffer));
    if (buffer) {
        CHECK_EQ(ggml_backend_buffer_get_type(buffer), type);
        std::array<uint8_t, 4> bytes{1, 2, 3, 4};
        std::array<uint8_t, 4> actual{};
        ggml_backend_tensor_set(weight, bytes.data(), 1, bytes.size());
        ggml_backend_tensor_get(weight, actual.data(), 1, actual.size());
        CHECK_EQ(actual, bytes);
        ggml_backend_buffer_clear(buffer, 0);
        ggml_backend_tensor_get(weight, actual.data(), 1, actual.size());
        CHECK(std::all_of(actual.begin(), actual.end(), [](uint8_t b) { return b == 0; }));
        ggml_backend_buffer_free(buffer);
    }
    ggml_free(ctx);
    ggml_backend_unload(reg);
}

// Use real ggml graph nodes to exercise the scheduler-facing input contract.
// The mock below records only the board calls, without emulating a model.
struct Graph {
    ggml_context* ctx = ggml_init({1u << 20, nullptr, false});
    ggml_cgraph* graph = ggml_new_graph(ctx);
    EngineModelSpec spec;
    ggml_tensor* tokens;
    ggml_tensor* positions;
    ggml_tensor* ids;
    ggml_tensor* output;

    ggml_tensor* input(const char* name, int64_t length) {
        auto* t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, length);
        ggml_set_name(t, name);
        ggml_set_input(t);
        return t;
    }

    Graph(int32_t base, int32_t count, std::initializer_list<int32_t> selection) {
        spec.layers = 1;
        spec.vocab_size = 32;
        spec.model_dim = 8;
        tokens = input("inp_tokens", count);
        positions = input("inp_pos", count);
        ids = input("out_ids", static_cast<int64_t>(selection.size()));
        std::iota(static_cast<int32_t*>(tokens->data), static_cast<int32_t*>(tokens->data) + count, 1);
        std::iota(static_cast<int32_t*>(positions->data), static_cast<int32_t*>(positions->data) + count, base);
        std::copy(selection.begin(), selection.end(), static_cast<int32_t*>(ids->data));

        auto* emb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, spec.model_dim, spec.vocab_size);
        ggml_set_name(emb, "token_embd.weight");
        auto* x = ggml_reshape_3d(ctx, ggml_get_rows(ctx, emb, tokens), spec.model_dim, 1, count);
        auto* q = ggml_rope(ctx, x, positions, 8, 0);
        auto* k = ggml_rope(ctx, x, positions, 8, 0);
        auto* rows = ggml_reshape_2d(ctx, ggml_add(ctx, q, k), spec.model_dim, count);
        output = ggml_mul_mat(ctx, emb, ggml_get_rows(ctx, rows, ids));
        ggml_set_name(output, "result_output");
        ggml_set_output(output);
        ggml_build_forward_expand(graph, output);
    }
    ~Graph() { ggml_free(ctx); }

    Result<Batch> read(uint32_t length = 0) const { return read_batch(graph, spec, 64, length); }
};

struct Recorder {
    bool dma;
    int clears = 0;
    bool fail = false;
    struct Tile {
        uint32_t position;
        size_t count;
        bool emit;
        float* destination;
    };
    std::vector<Tile> calls{};

    Status clear_run() { ++clears; return ok_status(); }
    bool has_logits_dma() const { return dma; }
    Result<EngineStepResult> execute_tokens(uint32_t pos, std::span<const uint32_t> tokens,
                                            bool emit, bool metrics, std::span<float> logits) {
        calls.push_back({pos, tokens.size(), emit, logits.data()});
        CHECK(!metrics);
        CHECK_EQ(logits.size(), dma && emit ? 32u : 0u);
        if (fail) return Error{ErrorCode::HardwareFault, "injected failure"};
        const auto token = tokens.back();
        std::iota(logits.begin(), logits.end(), static_cast<float>(token));
        EngineStepResult result{};
        result.token = token;
        result.logit = 4.25f;
        return result;
    }
};

TEST(v9_top1_tiles_and_prefix_reuse) {
    Graph prompt(0, 10, {9});
    auto batch = prompt.read();
    CHECK(batch);
    if (!batch) return;
    Recorder engine{false};
    uint32_t length = 0;
    CHECK(execute_batch(engine, *batch, length));
    CHECK_EQ(length, 10u);
    CHECK_EQ(engine.clears, 1);
    CHECK_EQ(engine.calls.size(), 2u);
    if (engine.calls.size() != 2) return;
    CHECK_EQ(engine.calls[0].count, 8u);
    CHECK(!engine.calls[0].emit);
    CHECK_EQ(engine.calls[1].position, 8u);
    CHECK_EQ(engine.calls[1].count, 2u);
    CHECK(engine.calls[1].emit);
    for (size_t i = 0; i < batch->logits.size(); ++i) {
        CHECK_EQ(batch->logits[i], i == 10 ? 4.25f : -std::numeric_limits<float>::infinity());
    }

    Graph rewind(4, 1, {0});
    auto reuse = rewind.read(length);
    CHECK(reuse);
    if (!reuse) return;
    CHECK(execute_batch(engine, *reuse, length));
    CHECK_EQ(engine.clears, 1);
    CHECK_EQ(length, 5u);
    CHECK_EQ(engine.calls.back().position, 4u);
    CHECK(!Graph(6, 1, {0}).read(length));
    engine.fail = true;
    CHECK(!execute_batch(engine, *reuse, length));
    CHECK_EQ(length, 0u);
    CHECK(!rewind.read(length));
}

TEST(v10_dma_respects_sparse_output_rows_and_prefill_without_logits) {
    Recorder engine{true};
    uint32_t length = 0;
    Graph prefix(0, 3, {});
    auto prefill = prefix.read();
    CHECK(prefill);
    if (!prefill) return;
    CHECK(execute_batch(engine, *prefill, length));
    CHECK_EQ(length, 3u);
    CHECK(!engine.calls.back().emit);

    Graph graph(3, 12, {1, 10});
    auto batch = graph.read(length);
    CHECK(batch);
    if (!batch) return;
    CHECK(execute_batch(engine, *batch, length));
    CHECK_EQ(length, 15u);
    CHECK_EQ(engine.calls.size(), 5u);
    if (engine.calls.size() != 5) return;
    CHECK_EQ(engine.calls[1].destination, batch->logits.data());
    CHECK(!engine.calls[2].emit);
    CHECK_EQ(engine.calls[3].destination, batch->logits.data() + 32);
    CHECK(!engine.calls[4].emit);
    for (size_t i = 0; i < 32; ++i) {
        CHECK_EQ(batch->logits[i], static_cast<float>(2 + i));
        CHECK_EQ(batch->logits[32 + i], static_cast<float>(11 + i));
    }
}

TEST(reject_invalid_inputs_before_touching_hardware) {
    CHECK(!Graph(-1, 1, {0}).read());
    CHECK(!Graph(63, 2, {1}).read(63));
    CHECK(!Graph(0, 2, {-1}).read());
    CHECK(!Graph(0, 2, {2}).read());
    CHECK(!Graph(0, 2, {0, 0}).read());
    CHECK(!Graph(0, 2, {1, 0}).read());

    Graph g(0, 2, {1});
    CHECK(!bind_graph_model(g.graph)); // incomplete F32 model
    CHECK(g.read());
    auto* token = static_cast<int32_t*>(g.tokens->data);
    token[1] = -1;
    CHECK(!g.read());
    token[1] = 32;
    CHECK(!g.read());
    token[1] = 2;
    auto* pos = static_cast<int32_t*>(g.positions->data);
    pos[1] = 0;
    CHECK(!g.read());
    pos[1] = 2;
    CHECK(!g.read());
    pos[1] = 1;
    g.positions->ne[0] = 1;
    CHECK(!g.read());
    g.positions->ne[0] = 2;
    g.tokens->type = GGML_TYPE_F32;
    CHECK(!g.read());
    g.tokens->type = GGML_TYPE_I32;
    CHECK(g.read());
    ggml_set_name(g.output, "other_logits");
    CHECK(!g.read());
    ggml_set_name(g.output, "result_output");
    g.output->ne[0] = 31;
    CHECK(!g.read());
    g.output->ne[0] = 32;
    g.output->nb[0] *= 2;
    CHECK(!g.read());
}

}  // namespace

PENZAI_TEST_MAIN("test_ggml_plugin")
