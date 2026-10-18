// Standalone integration regression test against the patched llama library.
// Usage: graph-executor-test /path/to/Bonsai-1.7B-Q1_0.gguf
#include "penzai-graph-executor.h"
#include "ggml.h"

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <utility>

#define CHECK(condition) do { if (!(condition)) { \
    std::fprintf(stderr, "graph executor check failed at %s:%d: %s\n", __FILE__, __LINE__, #condition); \
    std::exit(1); } } while (0)

struct execution {
    uint32_t calls = 0;
    uint32_t cpu_nodes = 0;
    uint32_t committed = 0;
    uint64_t generation = 0;
    ggml_cgraph * graph = nullptr;
    bool fail = false;
    bool invalid_result = false;
    std::vector<std::pair<ggml_tensor *, void *>> nodes;
};

static bool cpu_eval(ggml_tensor *, bool ask, void * user_data) {
    if (ask) ++static_cast<execution *>(user_data)->cpu_nodes;
    return false;
}

static int32_t execute(void * user_data, const penzai_graph_request * request, penzai_graph_result * result) {
    auto & state = *static_cast<execution *>(user_data);
    ++state.calls;
    CHECK(request->struct_size == sizeof(*request));
    CHECK(request->graph != nullptr && ggml_graph_n_nodes(request->graph) > 0);
    CHECK(request->token_count >= 1 && request->token_count <= 8);
    CHECK(request->first_position == state.committed);
    CHECK(request->capacity_tokens == 128);
    CHECK(request->reserved == 0);
    for (uint32_t i = 0; i < request->token_count; ++i) {
        CHECK(request->positions[i] == static_cast<llama_pos>(state.committed + i));
    }
    const int count = ggml_graph_n_nodes(request->graph);
    if (request->generation == state.generation) {
        CHECK(request->graph == state.graph);
        CHECK(static_cast<size_t>(count) == state.nodes.size());
        for (int i = 0; i < count; ++i) {
            auto * node = ggml_graph_node(request->graph, i);
            CHECK(node == state.nodes[i].first && node->data == state.nodes[i].second);
        }
    } else {
        CHECK(request->generation > state.generation);
        state.nodes.clear();
        for (int i = 0; i < count; ++i) {
            auto * node = ggml_graph_node(request->graph, i);
            state.nodes.emplace_back(node, node->data);
        }
    }
    state.graph = request->graph;
    state.generation = request->generation;
    if (state.fail) return -1;
    state.committed += request->token_count;
    result->struct_size = sizeof(*result);
    result->committed_tokens = state.committed + (state.invalid_result ? 1 : 0);
    result->flags = request->output_index == UINT32_MAX ? 0 : PENZAI_GRAPH_RESULT_HAS_WINNER;
    if (result->flags) CHECK(request->output_index == request->token_count - 1);
    result->token = result->flags ? 42 : LLAMA_TOKEN_NULL;
    result->winning_logit = 1.25f;
    return 0;
}

static void quiet_log(ggml_log_level, const char *, void *) {}

static llama_context * make_context(llama_model * model, execution & state) {
    auto params = llama_context_default_params();
    params.n_ctx = 128;
    params.n_batch = 8;
    params.n_ubatch = 8;
    params.n_seq_max = 1;
    params.n_threads = 1;
    params.n_threads_batch = 1;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    params.op_offload = false;
    params.cb_eval = cpu_eval;
    params.cb_eval_user_data = &state;
    auto * ctx = llama_init_from_model(model, params);
    CHECK(ctx != nullptr);
    return ctx;
}

static llama_batch make_batch(uint32_t count, uint32_t position, bool emit) {
    auto batch = llama_batch_init(count, 0, 1);
    batch.n_tokens = count;
    for (uint32_t i = 0; i < count; ++i) {
        batch.token[i] = 123 + i;
        batch.pos[i] = position + i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = emit && i + 1 == count;
    }
    return batch;
}

static int decode(llama_context * ctx, uint32_t count, uint32_t position, bool emit) {
    auto batch = make_batch(count, position, emit);
    const int status = llama_decode(ctx, batch);
    llama_batch_free(batch);
    return status;
}

static void expect_poisoned(llama_context * ctx, execution & state) {
    const auto calls = state.calls;
    CHECK(decode(ctx, 1, state.committed, true) != 0);
    CHECK(state.calls == calls && state.cpu_nodes == 0);
    penzai_graph_result result = {};
    result.struct_size = sizeof(result);
    CHECK(!penzai_llama_get_graph_result(ctx, &result));
    CHECK(llama_get_logits(ctx) == nullptr);
    CHECK(llama_get_sampled_token_ith(ctx, -1) == LLAMA_TOKEN_NULL);
}

int main(int argc, char ** argv) {
    CHECK(argc == 2);
    llama_log_set(quiet_log, nullptr);
    llama_backend_init();
    auto params = llama_model_default_params();
    ggml_backend_dev_t devices[] = {nullptr};
    params.devices = devices;
    params.n_gpu_layers = 0;
    params.use_extra_bufts = false;
    auto * model = llama_model_load_from_file(argv[1], params);
    CHECK(model != nullptr);

    // Actual populated GGML graphs, no numerical CPU execution. Input shape
    // changes invalidate plans; repeated single-token requests reuse safely.
    {
        execution state;
        auto * ctx = make_context(model, state);
        CHECK(penzai_llama_set_graph_executor(ctx, 128, execute, &state));
        CHECK(!penzai_llama_set_graph_executor(ctx, 128, nullptr, nullptr));
        CHECK(!penzai_llama_set_graph_executor(ctx, 128, execute, &state));
        CHECK(decode(ctx, 3, 0, false) == 0);
        penzai_graph_result result = {};
        result.struct_size = sizeof(result);
        CHECK(!penzai_llama_get_graph_result(ctx, &result));
        CHECK(llama_get_sampled_token_ith(ctx, -1) == LLAMA_TOKEN_NULL);
        const auto prefill_generation = state.generation;
        CHECK(decode(ctx, 1, 3, true) == 0);
        CHECK(state.generation > prefill_generation);
        const auto decode_generation = state.generation;
        CHECK(decode(ctx, 1, 4, true) == 0);
        CHECK(state.generation == decode_generation);
        CHECK(penzai_llama_get_graph_result(ctx, &result));
        CHECK(result.flags == PENZAI_GRAPH_RESULT_HAS_WINNER && result.committed_tokens == 5);
        CHECK(result.token == 42 && result.winning_logit == 1.25f);
        CHECK(llama_get_sampled_token_ith(ctx, -1) == 42);
        CHECK(llama_get_sampled_token_ith(ctx, 0) == 42);
        CHECK(llama_get_logits(ctx) == nullptr && llama_get_logits_ith(ctx, -1) == nullptr);
        CHECK(llama_get_sampled_logits_ith(ctx, -1) == nullptr);
        CHECK(llama_get_sampled_logits_count_ith(ctx, -1) == 0);
        auto * sampler = llama_sampler_init_greedy();
        CHECK(llama_sampler_sample(sampler, ctx, -1) == 42);
        llama_sampler_free(sampler);
        CHECK(decode(ctx, 2, 5, true) == 0 && state.generation > decode_generation);
        CHECK(state.cpu_nodes == 0 && state.calls == 4);
        llama_free(ctx);
    }
    // A failure after committed device work invalidates the previous winner
    // and permanently prevents both another device call and CPU fallback.
    {
        execution state;
        auto * ctx = make_context(model, state);
        CHECK(penzai_llama_set_graph_executor(ctx, 128, execute, &state));
        CHECK(decode(ctx, 3, 0, true) == 0);
        penzai_graph_result result = {};
        result.struct_size = sizeof(result);
        CHECK(penzai_llama_get_graph_result(ctx, &result));
        CHECK(result.committed_tokens == 3 && result.token == 42);
        CHECK(state.calls == 1 && state.committed == 3);
        state.fail = true;
        CHECK(decode(ctx, 1, 3, true) != 0);
        CHECK(state.calls == 2 && state.committed == 3);
        state.fail = false;
        expect_poisoned(ctx, state);
        CHECK(decode(ctx, 1, 0, true) != 0);
        CHECK(state.calls == 2 && state.cpu_nodes == 0);
        llama_free(ctx);
    }
    // Recovery requires a new context AND fresh executor state. Its first
    // request starts at zero and succeeds despite the previous session failure.
    {
        execution recovered;
        auto * ctx = make_context(model, recovered);
        CHECK(penzai_llama_set_graph_executor(ctx, 128, execute, &recovered));
        CHECK(decode(ctx, 2, 0, true) == 0);
        penzai_graph_result result = {};
        result.struct_size = sizeof(result);
        CHECK(penzai_llama_get_graph_result(ctx, &result));
        CHECK(result.committed_tokens == 2 && result.token == 42);
        CHECK(result.winning_logit == 1.25f);
        CHECK(recovered.calls == 1 && recovered.committed == 2 && recovered.cpu_nodes == 0);
        llama_free(ctx);
    }
    // Externally retained memory handles and pre-existing CPU evaluation make
    // attach unsafe. Both are rejected before executor ownership begins.
    {
        execution state;
        auto * ctx = make_context(model, state);
        CHECK(llama_get_memory(ctx) != nullptr);
        CHECK(!penzai_llama_set_graph_executor(ctx, 128, execute, &state));
        llama_free(ctx);
    }
    {
        execution state;
        auto * ctx = make_context(model, state);
        CHECK(decode(ctx, 1, 0, true) == 0 && state.cpu_nodes > 0);
        CHECK(!penzai_llama_set_graph_executor(ctx, 128, execute, &state));
        llama_free(ctx);
    }
    // Rejections cannot fall back to the CPU cache or retry the device call.
    for (int reason = 0; reason < 8; ++reason) {
        execution state;
        auto * ctx = make_context(model, state);
        CHECK(penzai_llama_set_graph_executor(ctx, 128, execute, &state));
        if (reason == 0 || reason == 1) {
            state.fail = reason == 0;
            state.invalid_result = reason == 1;
            CHECK(decode(ctx, 1, 0, true) != 0);
        } else if (reason == 2) {
            CHECK(decode(ctx, 1, 1, true) != 0);
        } else if (reason == 3) {
            auto batch = make_batch(2, 0, true);
            batch.logits[0] = 1;
            CHECK(llama_decode(ctx, batch) != 0);
            llama_batch_free(batch);
        } else if (reason == 4) {
            CHECK(llama_get_memory(ctx) == nullptr);
        } else if (reason == 5) {
            CHECK(llama_state_get_size(ctx) == 0);
        } else if (reason == 6) {
            llama_set_causal_attn(ctx, false);
        } else {
            CHECK(llama_set_adapters_lora(ctx, nullptr, 0, nullptr) != 0);
        }
        expect_poisoned(ctx, state);
        llama_free(ctx);
    }
    // Context sharing must not expose an authoritative device-only KV cache.
    {
        execution state;
        auto * ctx = make_context(model, state);
        CHECK(penzai_llama_set_graph_executor(ctx, 128, execute, &state));
        auto shared = llama_context_default_params();
        shared.n_ctx = 128;
        shared.ctx_other = ctx;
        CHECK(llama_init_from_model(model, shared) == nullptr);
        llama_free(ctx);
    }
    llama_model_free(model);
    llama_backend_free();
    std::puts("graph_executor_test=ok cpu_graph_execution=0 generation_reuse=ok lifecycle_rejections=ok post_commit_failure=ok recreate_recovery=ok");
}
