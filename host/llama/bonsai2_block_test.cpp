// Diagnostic reference for one real Bonsai2 recurrent-attention block.
// The oracle is the original official llama model graph, observed after
// compute.
#include "bonsai2_test_fixture.h"
using namespace bonsai2_fixture;

constexpr size_t StageCount = static_cast<size_t>(b2::Stage::residual) + 1;
struct Observe {
    std::array<const Vec *, StageCount> expected{};
    std::array<Error, StageCount> errors{};
    Error beta_error;
    Vec qkv, alpha, beta;
    explicit Observe(const Capture &capture, const b2::Weights &weights, uint32_t tokens) {
        auto bind = [&](b2::Stage stage, const char *name) { expected[size_t(stage)] = &capture.at(name); };
        bind(b2::Stage::input_norm, "input_norm");
        bind(b2::Stage::input_rotation, "input_rotation");
        bind(b2::Stage::qkv_projection, "qkv");
        bind(b2::Stage::z_projection, "z");
        bind(b2::Stage::alpha_projection, "alpha");
        bind(b2::Stage::beta_projection, "beta");
        bind(b2::Stage::convolution, "conv_raw");
        bind(b2::Stage::silu, "conv_silu");
        bind(b2::Stage::recurrent, "attention");
        bind(b2::Stage::gated_norm, "gated_norm");
        bind(b2::Stage::output_rotation, "output_rotation");
        bind(b2::Stage::output_projection, "branch");
        bind(b2::Stage::residual, "residual");
        qkv.resize(tokens * 6144);
        for (uint32_t t = 0; t < tokens; ++t)
            for (size_t part = 0; part < 3; ++part) {
                const auto &source = capture.at(part == 0 ? "q" : part == 1 ? "k" : "v");
                std::copy_n(source.data() + t * 2048, 2048, qkv.data() + t * 6144 + part * 2048);
            }
        expected[size_t(b2::Stage::qk_l2)] = &qkv;
        alpha = capture.at("alpha");
        beta = capture.at("beta");
        for (size_t i = 0; i < alpha.size(); ++i) {
            const float x = alpha[i] + weights.dt_bias.data[i % 16];
            alpha[i] = weights.decay_a.data[i % 16] * (x > 20 ? x : std::log(1.0f + std::exp(x)));
            beta[i] = 1.0f / (1.0f + std::exp(-beta[i]));
        }
        expected[size_t(b2::Stage::gate_activation)] = &alpha;
    }
    static void after(void *user, b2::Stage stage, b2::ConstFloats first, b2::ConstFloats second) noexcept {
        auto &self = *static_cast<Observe *>(user);
        const auto *reference = self.expected[size_t(stage)];
        check(reference && reference->size() == first.count, "observer shape mismatch");
        self.errors[size_t(stage)].add(first.data, *reference);
        if (stage == b2::Stage::gate_activation) {
            check(second.count == self.beta.size(), "beta observer shape mismatch");
            self.beta_error.add(second.data, self.beta);
        }
    }
};
struct RunResult {
    Vec output, conv, recurrent;
};
struct Guarded {
    static constexpr size_t padding = 8;
    static constexpr float canary = -12345.25f;
    Vec storage;
    explicit Guarded(size_t count) : storage(count + 2 * padding, canary) {
        std::fill_n(data(), count, 0.0f);
    }
    float *data() { return storage.data() + padding; }
    const float *data() const { return storage.data() + padding; }
    size_t size() const { return storage.size() - 2 * padding; }
    Vec values() const { return Vec(data(), data() + size()); }
    void verify() const {
        for (size_t i = 0; i < padding; ++i)
            check(storage[i] == canary && storage[storage.size() - 1 - i] == canary,
                  "buffer canary corrupted");
    }
};
struct Software {
    Guarded conv{b2::conv_state_elements}, recurrent{b2::recurrent_state_elements};
    Guarded scratch{(b2::scratchSize(8, {b2::StatePrecision::f32, 8, 128}) + 3) / 4};
    b2::State state;
    explicit Software() { reset(); }
    void verify() const {
        conv.verify();
        recurrent.verify();
        scratch.verify();
    }
    void reset() {
        check(b2::reset(state, {conv.data(), conv.size()}, {recurrent.data(), recurrent.size()}) ==
                  b2::Status::ok,
              "software reset failed");
    }
    b2::Request request(const Vec &input, Guarded &output, uint32_t tokens, uint32_t position) {
        return {{input.data(), input.size()},
                {output.data(), output.size()},
                tokens,
                position,
                {scratch.data(), scratch.size() * sizeof(float)}};
    }
};

static size_t negative_tests(Software &software, Matmuls &matmuls, const b2::Weights &weights,
                             const Capture &first) {
    const auto &input = first.at("input");
    Guarded output(input.size());
    std::fill_n(output.data(), output.size(), -123.0f);
    auto request = software.request(input, output, 8, software.state.next_position);
    const Vec conv = software.conv.storage, recurrent = software.recurrent.storage,
              untouched_output = output.storage;
    const Vec untouched_input = input, untouched_scratch = software.scratch.storage;
    const auto bookkeeping = software.state;
    const size_t initial_calls = matmuls.calls;
    size_t checks = 0;
    auto unchanged = [&]() {
        check(matmuls.calls == initial_calls && software.conv.storage == conv &&
                  software.recurrent.storage == recurrent && output.storage == untouched_output &&
                  input == untouched_input && software.scratch.storage == untouched_scratch &&
                  same_state_metadata(software.state, bookkeeping),
              "validation failure changed state, output, input or scratch");
        software.verify();
        output.verify();
    };
    auto reject = [&](b2::Request candidate, const b2::Weights &binding, b2::Status expected,
                      b2::ExecutionOptions options = {}) {
        const auto status =
            b2::execute(candidate, binding, software.state, {&matmuls, Matmuls::compute}, {}, options);
        check(status == expected, b2::statusName(status));
        unchanged();
        ++checks;
    };
    reject(request, weights, b2::Status::invalid_options, {static_cast<b2::StatePrecision>(255), 1, 16});
    for (uint32_t tile : {0u, 9u})
        reject(request, weights, b2::Status::invalid_options, {b2::StatePrecision::f32, tile, 16});
    for (uint32_t rows : {0u, 3u, 129u})
        reject(request, weights, b2::Status::invalid_options, {b2::StatePrecision::f32, 1, rows});
    reject(request, weights, b2::Status::changed_precision, {b2::StatePrecision::f16, 1, 16});
    auto bad = request;
    ++bad.first_position;
    reject(bad, weights, b2::Status::invalid_position);
    bad = request;
    bad.tokens = 0;
    reject(bad, weights, b2::Status::invalid_count);
    bad = request;
    bad.tokens = 9;
    reject(bad, weights, b2::Status::invalid_count);
    bad = request;
    --bad.input.count;
    reject(bad, weights, b2::Status::invalid_buffer);
    bad = request;
    --bad.output.count;
    reject(bad, weights, b2::Status::invalid_buffer);
    bad = request;
    bad.scratch.size = b2::scratchSize(8) - 1;
    reject(bad, weights, b2::Status::invalid_buffer);
    bad = request;
    bad.output.data = const_cast<float *>(input.data());
    reject(bad, weights, b2::Status::overlapping_buffers);
    Vec partial_overlap(input.size() + 1, 1.0f);
    bad = request;
    bad.input.data = partial_overlap.data();
    bad.output.data = partial_overlap.data() + 1;
    reject(bad, weights, b2::Status::overlapping_buffers);
    check(std::all_of(partial_overlap.begin(), partial_overlap.end(), [](float x) { return x == 1.0f; }),
          "partial overlap rejection changed input");
    auto changed = weights;
    changed.epsilon = 2e-6f;
    reject(request, changed, b2::Status::invalid_weights);
    Vec rebound_norm(weights.input_norm.data, weights.input_norm.data + weights.input_norm.count);
    changed = weights;
    changed.input_norm.data = rebound_norm.data();
    reject(request, changed, b2::Status::changed_binding);
    Vec nan_input = input;
    nan_input[0] = std::numeric_limits<float>::quiet_NaN();
    bad = request;
    bad.input.data = nan_input.data();
    reject(bad, weights, b2::Status::nonfinite_value);
    Guarded replacement(b2::conv_state_elements);
    auto rebound_state = software.state;
    rebound_state.convolution.data = replacement.data();
    const auto rebound_snapshot = rebound_state;
    check(b2::execute(request, weights, rebound_state, {&matmuls, Matmuls::compute}) ==
                  b2::Status::changed_binding &&
              same_state_metadata(rebound_state, rebound_snapshot),
          "state descriptor rebinding accepted");
    unchanged();
    ++checks;
    b2::State empty;
    check(b2::execute(request, weights, empty, {&matmuls, Matmuls::compute}) ==
              b2::Status::uninitialized_state,
          "uninitialized state accepted");
    unchanged();
    ++checks;
    check(b2::reset(software.state, {software.conv.data(), software.conv.size() - 1},
                    {software.recurrent.data(), software.recurrent.size()}) == b2::Status::invalid_buffer,
          "short reset accepted");
    unchanged();
    ++checks;
    Vec overlap(b2::recurrent_state_elements + b2::conv_state_elements, 1.0f);
    check(b2::reset(software.state, {overlap.data(), b2::conv_state_elements},
                    {overlap.data() + 1, b2::recurrent_state_elements}) == b2::Status::overlapping_buffers &&
              std::all_of(overlap.begin(), overlap.end(), [](float x) { return x == 1.0f; }),
          "overlapping reset wrote memory");
    unchanged();
    ++checks;
    auto recover = [&]() {
        software.reset();
        request = software.request(input, output, 8, 0);
        check(b2::execute(request, weights, software.state, {&matmuls, Matmuls::compute}) == b2::Status::ok,
              "reset recovery failed");
        Error out, conv_error, state_error;
        out.add(output.data(), first.at("residual"));
        conv_error.add(software.conv.data(), first.at("conv_after"));
        state_error.add(software.recurrent.data(), first.at("state_after"));
        check(out.maximum < 1e-5 && out.relative() < 1e-5 && conv_error.maximum < 2e-6 &&
                  state_error.maximum < 2e-6,
              "reset recovery differs from reference");
        software.verify();
        output.verify();
        ++checks;
    };
    for (bool nonfinite : {false, true}) {
        request = software.request(input, output, 8, software.state.next_position);
        const auto position = software.state.next_position;
        const size_t calls_before = matmuls.calls;
        if (nonfinite)
            matmuls.nan_weight = weights.output.data;
        else
            matmuls.fail_weight = weights.output.data;
        check(b2::execute(request, weights, software.state, {&matmuls, Matmuls::compute}) ==
                      (nonfinite ? b2::Status::nonfinite_value : b2::Status::matmul_failed) &&
                  software.state.poisoned && software.state.next_position == position &&
                  matmuls.calls == calls_before + 5,
              "late output failure did not poison without committing");
        ++checks;
        const size_t failed_calls = matmuls.calls;
        check(b2::execute(request, weights, software.state, {&matmuls, Matmuls::compute}) ==
                      b2::Status::poisoned_state &&
                  matmuls.calls == failed_calls,
              "poisoned state executed again");
        ++checks;
        software.verify();
        output.verify();
        matmuls.fail_weight = nullptr;
        matmuls.nan_weight = nullptr;
        recover();
    }
    return checks;
}

int main(int argc, char **argv) {
    check(argc == 2 || argc == 3, "usage: bonsai2-block-test MODEL.gguf [EVIDENCE_DIR]");
    const std::filesystem::path evidence = argc == 3 ? argv[2] : ".zig-cache/bonsai2-block";
    std::filesystem::create_directories(evidence);
    llama_log_set(log_ignore, nullptr);
    llama_backend_init();
    ModelWeights loaded(argv[1]);
    const auto weights = loaded.bindings();
    Matmuls matmuls(loaded);
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false;
    auto *model = llama_model_load_from_file(argv[1], mp);
    check(model, "cannot load official model");
    const std::array<std::vector<int>, 6> partitions = {
        {{8}, {1, 1, 1, 1, 1, 1, 1, 1}, {3, 5}, {2, 6}, {4, 4}, {7, 1}}};
    const char *labels[] = {"batch8", "single8", "split3_5", "split2_6", "split4_4", "split7_1"};
    std::array<RunResult, 6> results;
    Capture first_reference;
    Error all_output, all_conv, all_state;
    size_t negatives = 0, requests = 0;
    double stage_maximum = 0, beta_maximum = 0, prior_maximum = 0;
    for (size_t schedule = 0; schedule < partitions.size(); ++schedule) {
        Capture capture;
        auto cp = llama_context_default_params();
        cp.n_ctx = 128;
        cp.n_batch = 8;
        cp.n_ubatch = 8;
        cp.n_seq_max = 1;
        cp.n_threads = 1;
        cp.n_threads_batch = 1;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.op_offload = false;
        cp.cb_eval = Capture::eval;
        cp.cb_eval_user_data = &capture;
        auto *ctx = llama_init_from_model(model, cp);
        check(ctx, "cannot create reference context");
        Software software;
        uint32_t position = 0;
        for (int count : partitions[schedule]) {
            capture.values.clear();
            capture.raw_gdn = false;
            auto batch = llama_batch_init(count, 0, 1);
            batch.n_tokens = count;
            for (int i = 0; i < count; ++i) {
                batch.token[i] = 123 + position + i;
                batch.pos[i] = position + i;
                batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i] = 0;
            }
            check(llama_decode(ctx, batch) == 0 && capture.raw_gdn,
                  "reference decode or fused raw-gate capture failed");
            llama_batch_free(batch);
            const auto &input = capture.at("input");
            check(input.size() == size_t(count) * 2048, "reference input geometry mismatch");
            Error previous_conv, previous_state;
            previous_conv.add(software.conv.data(), capture.at("conv_before"));
            previous_state.add(software.recurrent.data(), capture.at("state_before"));
            Guarded output(input.size());
            Observe observe(capture, weights, count);
            auto request = software.request(input, output, count, position);
            // Scheduling may change on a live state; precision remains F32.
            const b2::ExecutionOptions options = schedule == 4 && position != 0
                                                     ? b2::ExecutionOptions{b2::StatePrecision::f32, 4, 128}
                                                     : b2::ExecutionOptions{};
            const auto status = b2::execute(request, weights, software.state, {&matmuls, Matmuls::compute},
                                            {&observe, Observe::after}, options);
            check(status == b2::Status::ok, b2::statusName(status));
            software.verify();
            output.verify();
            prior_maximum = std::max({prior_maximum, previous_conv.maximum, previous_state.maximum});
            beta_maximum = std::max(beta_maximum, observe.beta_error.maximum);
            for (const auto &error : observe.errors)
                stage_maximum = std::max(stage_maximum, error.maximum);
            Error out, conv, state;
            out.add(output.data(), capture.at("residual"));
            conv.add(software.conv.data(), capture.at("conv_after"));
            state.add(software.recurrent.data(), capture.at("state_after"));
            all_output.add(output.data(), capture.at("residual"));
            all_conv.add(software.conv.data(), capture.at("conv_after"));
            all_state.add(software.recurrent.data(), capture.at("state_after"));
            std::printf("{\"schedule\":\"%s\",\"position\":%u,\"tokens\":%d,\"output_"
                        "max\":%.9g,\"output_"
                        "relative_l2\":%.9g,\"conv_max\":%.9g,\"state_max\":%.9g,"
                        "\"prior_conv_max\":%.9g,"
                        "\"prior_state_max\":%.9g,\"stages\":{",
                        labels[schedule], position, count, out.maximum, out.relative(), conv.maximum,
                        state.maximum, previous_conv.maximum, previous_state.maximum);
            for (size_t s = 0; s < StageCount; ++s) {
                std::printf("%s\"%s\":", s ? "," : "", b2::stageName(b2::Stage(s)));
                print_metric(observe.errors[s]);
            }
            std::printf("},\"gate_beta\":");
            print_metric(observe.beta_error);
            std::printf("}\n");
            std::fflush(stdout);
            const auto prefix = evidence / (std::string(labels[schedule]) + "-" + std::to_string(position));
            save(prefix.string() + "-input.f32", input);
            save(prefix.string() + "-output.f32", capture.at("residual"));
            save(prefix.string() + "-conv.f32", capture.at("conv_after"));
            save(prefix.string() + "-state.f32", capture.at("state_after"));
            results[schedule].output.insert(results[schedule].output.end(), output.data(),
                                            output.data() + output.size());
            position += count;
            ++requests;
            if (schedule == 0)
                first_reference = capture;
        }
        results[schedule].conv = software.conv.values();
        results[schedule].recurrent = software.recurrent.values();
        if (schedule == 0)
            negatives = negative_tests(software, matmuls, weights, first_reference);
        llama_free(ctx);
    }
    Error continuity;
    for (size_t i = 1; i < results.size(); ++i) {
        continuity.add(results[i].output.data(), results[0].output);
        continuity.add(results[i].conv.data(), results[0].conv);
        continuity.add(results[i].recurrent.data(), results[0].recurrent);
    }
    llama_model_free(model);
    llama_backend_free();
    const bool passed = all_output.maximum < 1e-5 && all_output.relative() < 1e-5 &&
                        all_conv.maximum < 2e-6 && all_state.maximum < 2e-6 && continuity.maximum < 1e-5 &&
                        stage_maximum < 2e-6 && beta_maximum < 2e-6 && prior_maximum < 2e-6;
    std::printf("{\"passed\":%s,\"requests\":%zu,\"lifecycle_checks\":%zu,\"output\":",
                passed ? "true" : "false", requests, negatives);
    print_metric(all_output);
    std::printf(",\"conv_state\":");
    print_metric(all_conv);
    std::printf(",\"recurrent_state\":");
    print_metric(all_state);
    std::printf(",\"partition_continuity\":");
    print_metric(continuity);
    std::printf(",\"stage_max_abs_error\":%.9g,\"gate_beta_max_abs_error\":%.9g,"
                "\"prior_state_max_abs_"
                "error\":%.9g,\"matmul_calls\":%zu,\"preallocated_matmul_plans\":"
                "%zu,\"scratch_bytes_t8\":%"
                "zu,\"canaries_intact\":true,\"stage_state_tolerance\":2e-6,"
                "\"final_tolerance\":1e-5}\n",
                stage_maximum, beta_maximum, prior_maximum, matmuls.calls, matmuls.plans.size(),
                b2::scratchSize(8));
    return passed ? 0 : 1;
}
