#pragma once
// Shared test-only canonical model sequence and continuous precision oracle.
#include "../engine/experimental/bonsai2_precision.h"
#include "bonsai2_test_fixture.h"

namespace bonsai2_sequence_fixture {
using namespace bonsai2_fixture;

constexpr uint32_t sequence_tokens = 256;
constexpr size_t stage_count = size_t(b2::Stage::residual) + 1;
constexpr size_t windows = sequence_tokens / 8;
static void append(Vec &to, const Vec &from) { to.insert(to.end(), from.begin(), from.end()); }
struct Reference {
    uint32_t layer;
    Vec input, convolution, recurrent;
    std::array<Vec, stage_count> stages;
    explicit Reference(uint32_t layer) : layer(layer) {}
    void appendCapture(const Capture &capture, const b2::Weights &weights) {
        append(input, capture.at("input"));
        append(convolution, capture.at("conv_after"));
        append(recurrent, capture.at("state_after"));
        const char *roles[] = {"input_norm",      "input_rotation", "qkv",       "z",
                               "alpha",           "beta",           "conv_raw",  "conv_silu",
                               nullptr,           nullptr,          "attention", "gated_norm",
                               "output_rotation", "branch",         "residual"};
        for (size_t s = 0; s < stage_count; ++s)
            if (roles[s])
                append(stages[s], capture.at(roles[s]));
        auto &qkv = stages[size_t(b2::Stage::qk_l2)];
        for (size_t token = 0; token < 8; ++token)
            for (const char *role : {"q", "k", "v"}) {
                const auto &v = capture.at(role);
                qkv.insert(qkv.end(), v.data() + token * 2048, v.data() + (token + 1) * 2048);
            }
        Vec gates = capture.at("alpha");
        for (size_t i = 0; i < gates.size(); ++i) {
            const float x = gates[i] + weights.dt_bias.data[i % 16];
            gates[i] = weights.decay_a.data[i % 16] * (x > 20 ? x : std::log(1.0f + std::exp(x)));
        }
        append(stages[size_t(b2::Stage::gate_activation)], gates);
    }
    const Vec &output() const { return stages[size_t(b2::Stage::residual)]; }
    const Vec &branch() const { return stages[size_t(b2::Stage::output_projection)]; }
    const Vec &attention() const { return stages[size_t(b2::Stage::recurrent)]; }
};
struct Captures {
    Capture early{0}, late{22};
    static bool eval(ggml_tensor *tensor, bool ask, void *user) {
        auto &self = *static_cast<Captures *>(user);
        const bool early = self.early.wanted(tensor), late = self.late.wanted(tensor);
        if (ask)
            return early || late;
        if (early)
            Capture::eval(tensor, false, &self.early);
        if (late)
            Capture::eval(tensor, false, &self.late);
        return true;
    }
};
static std::vector<llama_token> varied_tokens(const llama_vocab *vocab) {
    const std::string seed = "A small observatory records the sky each night. On Tuesday, Mira "
                             "counted 17 meteors, "
                             "then checked the temperature: -3.25 degrees. The next morning the "
                             "result was surprising.\n"
                             "def checksum(values):\n    total = 0\n    for i, value in "
                             "enumerate(values):\n"
                             "        total += (i + 1) * value\n    return total % 65521\n"
                             "Question: why does water expand when it freezes? Answer: its molecules "
                             "form an open crystal.\n"
                             "The train leaves at 09:42, crosses three bridges, and arrives after 128 "
                             "minutes. "
                             "Compare 0.001, 1.0, 1000, and 3.141592653589793. Apples, rivers, brass "
                             "instruments, "
                             "quiet libraries, astronomy, and efficient memory transfers all appear "
                             "in this test.\n"
                             "Translate a short greeting: Bonjour. Hola. Guten Tag. The sequence "
                             "contains varied text, "
                             "numbers and code so that state persists across changing inputs.\n";
    std::string text;
    for (int i = 0; i < 4; ++i)
        text += seed;
    const int32_t required =
        -llama_tokenize(vocab, text.data(), int32_t(text.size()), nullptr, 0, true, false);
    check(required >= int32_t(sequence_tokens), "token fixture too short");
    std::vector<llama_token> tokens(required);
    check(llama_tokenize(vocab, text.data(), int32_t(text.size()), tokens.data(), required, true, false) ==
              required,
          "tokenization failed");
    tokens.resize(sequence_tokens);
    return tokens;
}
[[maybe_unused]] static void capture_reference(const char *path, ModelWeights &early, ModelWeights &late, Reference &first,
                              Reference &second, const std::filesystem::path &evidence) {
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false;
    auto *model = llama_model_load_from_file(path, mp);
    check(model, "cannot load official model");
    const auto tokens = varied_tokens(llama_model_get_vocab(model));
    std::ofstream token_file(evidence / "tokens.json");
    token_file << '[';
    for (size_t i = 0; i < tokens.size(); ++i)
        token_file << (i ? "," : "") << tokens[i];
    token_file << "]\n";
    check(bool(token_file), "cannot save token fixture");
    Captures capture;
    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = cp.n_ubatch = 8;
    cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.op_offload = false;
    cp.cb_eval = Captures::eval;
    cp.cb_eval_user_data = &capture;
    auto *ctx = llama_init_from_model(model, cp);
    check(ctx, "cannot create reference context");
    const auto ew = early.bindings(), lw = late.bindings();
    for (uint32_t position = 0; position < sequence_tokens; position += 8) {
        capture.early.clear();
        capture.late.clear();
        auto batch = llama_batch_init(8, 0, 1);
        batch.n_tokens = 8;
        for (int i = 0; i < 8; ++i) {
            batch.token[i] = tokens[position + i];
            batch.pos[i] = position + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = 0;
        }
        check(llama_decode(ctx, batch) == 0 && capture.early.raw_gdn && capture.late.raw_gdn,
              "reference decode or actual raw-gate capture failed");
        llama_batch_free(batch);
        first.appendCapture(capture.early, ew);
        second.appendCapture(capture.late, lw);
    }
    llama_free(ctx);
    llama_model_free(model);
    for (const auto *reference : {&first, &second}) {
        const auto prefix = evidence / ("layer" + std::to_string(reference->layer));
        save(prefix.string() + "-input.f32", reference->input);
        save(prefix.string() + "-output.f32", reference->output());
        save(prefix.string() + "-branch.f32", reference->branch());
        save(prefix.string() + "-gdn.f32", reference->attention());
        save(prefix.string() + "-state-checkpoints.f32", reference->recurrent);
    }
    std::printf("{\"reference_captured\":true,\"tokens\":256,\"layers\":[0,22],"
                "\"requests\":32,"
                "\"fused_raw_gdn_verified_each_request\":true,\"upstream_"
                "inputs\":\"canonical official CPU, shared by all variants\"}\n");
    std::fflush(stdout);
}
struct Result {
    Vec output, branch, attention, rotation, convolution, recurrent;
    std::array<Error, stage_count> stages;
    b2::Traffic traffic;
    size_t calls = 0;
};
struct Observer {
    Result &result;
    const Reference &reference;
    uint32_t position;
    static void after(void *user, b2::Stage stage, b2::ConstFloats first, b2::ConstFloats) noexcept {
        auto &self = *static_cast<Observer *>(user);
        const auto &expected = self.reference.stages[size_t(stage)];
        const size_t width = expected.size() / sequence_tokens;
        check(expected.size() % sequence_tokens == 0 && width > 0 &&
                  size_t(self.position) * width + first.count <= expected.size(),
              "observer geometry mismatch");
        self.result.stages[size_t(stage)].add(first.data, expected.data() + self.position * width,
                                              first.count);
        Vec *destination = stage == b2::Stage::recurrent           ? &self.result.attention
                           : stage == b2::Stage::output_projection ? &self.result.branch
                           : stage == b2::Stage::output_rotation   ? &self.result.rotation
                                                                   : nullptr;
        if (destination)
            destination->insert(destination->end(), first.data, first.data + first.count);
    }
};
[[maybe_unused]] static Result replay(const Reference &reference, ModelWeights &loaded, Matmuls &matmuls,
                     b2::StatePrecision precision, uint32_t batch_size, uint32_t token_tile) {
    const b2::ExecutionOptions options{precision, token_tile, 16};
    const auto weights = loaded.bindings();
    Vec conv(b2::conv_state_elements), state(b2::recurrent_state_elements);
    Vec scratch((b2::scratchSize(8, options) + 3) / 4), output(8 * b2::hidden);
    b2::State live;
    check(b2::reset(live, {conv.data(), conv.size()}, {state.data(), state.size()}) == b2::Status::ok,
          "replay reset failed");
    Result result;
    result.output.reserve(reference.output().size());
    result.branch.reserve(reference.branch().size());
    result.attention.reserve(reference.attention().size());
    result.rotation.reserve(reference.output().size());
    result.convolution.reserve(reference.convolution.size());
    result.recurrent.reserve(reference.recurrent.size());
    const auto calls_before = matmuls.calls;
    for (uint32_t position = 0; position < sequence_tokens; position += batch_size) {
        const size_t elements = size_t(batch_size) * b2::hidden;
        const b2::Request request{{reference.input.data() + position * b2::hidden, elements},
                                  {output.data(), elements},
                                  batch_size,
                                  position,
                                  {scratch.data(), scratch.size() * sizeof(float)}};
        Observer observe{result, reference, position};
        const auto status = b2::execute(request, weights, live, {&matmuls, Matmuls::compute},
                                        {&observe, Observer::after}, options);
        check(status == b2::Status::ok, b2::statusName(status));
        result.output.insert(result.output.end(), output.data(), output.data() + elements);
        const auto &t = live.last_traffic;
        result.traffic.represented_state_bytes = t.represented_state_bytes;
        result.traffic.tile_workspace_bytes =
            std::max(result.traffic.tile_workspace_bytes, t.tile_workspace_bytes);
        result.traffic.read_bytes += t.read_bytes;
        result.traffic.write_bytes += t.write_bytes;
        result.traffic.tile_loads += t.tile_loads;
        result.traffic.tile_stores += t.tile_stores;
        result.traffic.rounded_rows += t.rounded_rows;
        result.traffic.rounded_nonzero_to_zero += t.rounded_nonzero_to_zero;
        if ((position + batch_size) % 8 == 0) {
            append(result.convolution, conv);
            append(result.recurrent, state);
        }
    }
    check(live.next_position == sequence_tokens && !live.poisoned, "replay did not commit all tokens");
    result.calls = matmuls.calls - calls_before;
    return result;
}
struct Comparison {
    Error aggregate;
    double worst_window_relative = 0;
    uint32_t worst_window = 0;
    size_t reference_nonzero_sim_zero = 0;
};
static Comparison compare(const Vec &actual, const Vec &expected) {
    check(actual.size() == expected.size() && actual.size() % windows == 0, "comparison size mismatch");
    Comparison result;
    const size_t width = expected.size() / windows;
    for (size_t window = 0; window < windows; ++window) {
        Error error;
        error.add(actual.data() + window * width, expected.data() + window * width, width);
        if (error.relative() > result.worst_window_relative) {
            result.worst_window_relative = error.relative();
            result.worst_window = uint32_t(window);
        }
    }
    result.aggregate.add(actual.data(), expected);
    for (size_t i = 0; i < actual.size(); ++i)
        result.reference_nonzero_sim_zero += expected[i] != 0.0f && actual[i] == 0.0f;
    return result;
}
static void print_comparison(const Vec &actual, const Vec &expected) {
    const auto value = compare(actual, expected);
    std::printf("{\"aggregate\":");
    print_metric(value.aggregate);
    std::printf(",\"worst_8token_window_relative_l2\":%.9g,\"worst_window_start\":%u,"
                "\"reference_nonzero_sim_zero_elements\":%zu}",
                value.worst_window_relative, value.worst_window * 8, value.reference_nonzero_sim_zero);
}
static inline void print_errors(const Result &actual, const Vec &output, const Vec &branch, const Vec &attention,
                         const Vec &conv, const Vec &state) {
    std::printf("{\"residual\":");
    print_comparison(actual.output, output);
    std::printf(",\"branch\":");
    print_comparison(actual.branch, branch);
    std::printf(",\"gdn\":");
    print_comparison(actual.attention, attention);
    std::printf(",\"conv_checkpoints\":");
    print_comparison(actual.convolution, conv);
    std::printf(",\"state_checkpoints\":");
    print_comparison(actual.recurrent, state);
    Error final_state;
    final_state.add(actual.recurrent.data() + actual.recurrent.size() - b2::recurrent_state_elements,
                    state.data() + state.size() - b2::recurrent_state_elements, b2::recurrent_state_elements);
    std::printf(",\"final_state\":");
    print_metric(final_state);
    std::printf("}");
}
static inline double continuity(const Result &actual, const Result &expected) {
    Error error;
    error.add(actual.output.data(), expected.output);
    error.add(actual.branch.data(), expected.branch);
    error.add(actual.attention.data(), expected.attention);
    error.add(actual.convolution.data(), expected.convolution);
    error.add(actual.recurrent.data(), expected.recurrent);
    return error.maximum;
}

} // namespace bonsai2_sequence_fixture
