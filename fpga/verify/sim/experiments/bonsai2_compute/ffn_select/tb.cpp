#include "../recipe_fixture.h"

struct Reference {
    std::vector<float> input, output;
    static bool capture(ggml_tensor *tensor, bool ask, void *user) {
        auto &self = *static_cast<Reference *>(user);
        const std::string name = ggml_get_name(tensor);
        const bool wanted = name == "attn_residual-23" || name == "l_out-23";
        if (ask) return wanted;
        if (!wanted) return true;
        require(tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor), "CPU FFN capture layout");
        auto &values = name == "attn_residual-23" ? self.input : self.output;
        values.resize(ggml_nelements(tensor));
        ggml_backend_tensor_get(tensor, values.data(), 0, values.size() * 4);
        return true;
    }
};
static void quiet(ggml_log_level, const char *, void *) {}
static Reference capture(const char *path) {
    auto mp = llama_model_default_params();
    ggml_backend_dev_t devices[] = {nullptr};
    mp.devices = devices; mp.n_gpu_layers = 0; mp.use_extra_bufts = false;
    auto *model = llama_model_load_from_file(path, mp);
    require(model, "CPU model load");
    Reference reference;
    auto cp = llama_context_default_params();
    cp.n_ctx = 128; cp.n_batch = cp.n_ubatch = 8; cp.n_seq_max = 1; cp.n_rs_seq = 0;
    cp.n_threads = cp.n_threads_batch = 4; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.op_offload = false; cp.cb_eval = Reference::capture; cp.cb_eval_user_data = &reference;
    auto *ctx = llama_init_from_model(model, cp);
    require(ctx, "CPU reference context");
    auto batch = llama_batch_init(8, 0, 1); batch.n_tokens = 8;
    for (unsigned i = 0; i < 8; ++i) {
        batch.token[i] = 123 + i * 17; batch.pos[i] = i; batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0; batch.logits[i] = true;
    }
    require(llama_decode(ctx, batch) == 0, "CPU all-token reference decode");
    llama_batch_free(batch); llama_free(ctx); llama_model_free(model);
    require(reference.input.size() == 8 * 2048 && reference.output.size() == 8 * 2048, "full final-layer CPU capture");
    return reference;
}
static recipe::FeedForward install(Pool &pool, bf::ModelWeights &reader) {
    auto norm = reader.floats("blk.23.post_attention_norm.weight");
    auto signs = gguf_find_key(reader.meta, "prism.hadamard.sign_values");
    require(signs >= 0, "model signs");
    const auto *values = static_cast<const int32_t *>(gguf_get_arr_data(reader.meta, signs));
    std::vector<float> wide(values + 2048, values + 8192);
    return {pool.add("final-ffn-norm", norm.data, norm.count * 4),
            pool.matrix<144>("final-ffn-gate", reader.matrix("blk.23.ffn_gate.weight")),
            pool.matrix<144>("final-ffn-up", reader.matrix("blk.23.ffn_up.weight")),
            pool.matrix<432>("final-ffn-down", reader.matrix("blk.23.ffn_down.weight")),
            pool.add("signs2048", reader.signs.data(), 8192),
            pool.add("signs6144", wide.data(), wide.size() * 4)};
}
static void unchangedScratch(Device &device, unsigned tokens) {
    // FFN coefficients end at byte81920; no FFN command can write this tail.
    for (unsigned offset = 81920; offset < 98304; offset += 16) {
        auto value = device.host(false, 0, offset, 0, 0);
        require(std::equal(value.begin(), value.begin() + 16, device.raw[0].begin() + offset), "FFN Query tail canary");
    }
    for (unsigned view = 0; view < 2; ++view)
        for (unsigned token = 0; token < 8; ++token)
            for (unsigned block = 0; block < 256; ++block)
                if (token >= tokens || block >= (view ? 192u : 64u))
                    require(device.host(false, view + 2, 0, token, block) == device.q8[view][token][block], "FFN local Q8 bounds/canary");
}
int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    require(argc == 2, "usage: ffn-select MODEL");
    llama_log_set(quiet, nullptr); llama_backend_init();
    const auto reference = capture(argv[1]);
    bf::ModelWeights reader(argv[1]); // Absolute final-layer tensor names below.
    Pool pool; const auto weights = install(pool, reader); Device device;
    device.stalls = false; device.input(reference.input.data(), 8);
    const auto full = recipe::feedForward(weights, 8);
    auto start = device.cycle; device.execute(full, pool); const auto full_cycles = device.cycle - start;
    const auto expected = device.output(8);
    bf::Error error; error.add(expected.data(), reference.output);
    require(error.relative() < .02, "full FFN local CPU numerical regression");
    std::printf("{\"baseline_tokens\":8,\"commands\":%zu,\"cycles\":%llu,\"cpu_relative_l2\":%.9g}\n", full.commands.size(), (unsigned long long)full_cycles, error.relative()); std::fflush(stdout);
    unsigned cases = 0; uint64_t exact_values = 0, untouched_values = 0;
    for (const auto selection : std::array<std::array<unsigned, 2>, 4>{{{{0, 1}}, {{2, 1}}, {{7, 1}}, {{5, 3}}}}) {
        const unsigned first = selection[0], tokens = selection[1];
        device.stalls = cases % 2 != 0; device.seed(); device.input(reference.input.data(), 8);
        const auto selected = recipe::feedForward(weights, tokens, first);
        start = device.cycle; device.execute(selected, pool); const auto cycles = device.cycle - start;
        const auto actual = device.output(8);
        for (unsigned token = 0; token < 8; ++token) {
            const bool used = token >= first && token < first + tokens;
            const auto &source = used ? expected : reference.input;
            require(std::memcmp(actual.data() + token * 2048, source.data() + token * 2048, 8192) == 0, used ? "selected FFN output differs bitwise" : "unselected residual token changed");
            (used ? exact_values : untouched_values) += 2048;
        }
        unchangedScratch(device, tokens);
        std::printf("{\"first_token\":%u,\"tokens\":%u,\"stalls\":%s,\"commands\":%zu,\"cycles\":%llu,\"bitwise_equal\":true,\"unselected_residual_unchanged\":true}\n", first, tokens, device.stalls ? "true" : "false", selected.commands.size(), (unsigned long long)cycles); std::fflush(stdout); ++cases;
    }
    llama_backend_free();
    std::printf("PASS selected final FFN actual_layer=23 cases=%u exact_output_values=%llu untouched_residual_values=%llu commands=%llu cycles=%llu\n", cases, (unsigned long long)exact_values, (unsigned long long)untouched_values, (unsigned long long)device.recipe_commands, (unsigned long long)device.cycle);
}
