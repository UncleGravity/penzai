#pragma once
// Shared test-only official-model capture and prepared CPU matmul fixtures.
#include "../engine/experimental/bonsai2_block.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace bonsai2_fixture {
namespace b2 = penzai::experimental::bonsai2;
using Vec = std::vector<float>;
static void check(bool ok, const char *message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}
struct Error {
    double maximum = 0, squared = 0, reference_squared = 0, reference_maximum = 0;
    size_t count = 0;
    void add(const float *actual, const float *reference, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            check(std::isfinite(actual[i]) && std::isfinite(reference[i]), "nonfinite comparison");
            const double delta = double(actual[i]) - reference[i];
            maximum = std::max(maximum, std::abs(delta));
            squared += delta * delta;
            reference_squared += double(reference[i]) * reference[i];
            reference_maximum = std::max(reference_maximum, std::abs(double(reference[i])));
        }
        count += n;
    }
    void add(const float *actual, const Vec &reference) { add(actual, reference.data(), reference.size()); }
    double relative() const { return std::sqrt(squared / std::max(reference_squared, 1e-30)); }
    double referenceRms() const { return std::sqrt(reference_squared / std::max(size_t(1), count)); }
};
static void print_metric(const Error &e) {
    std::printf("{\"max_abs\":%.9g,\"relative_l2\":%.9g,\"reference_max\":%.9g,"
                "\"reference_rms\":%.9g}",
                e.maximum, e.relative(), e.reference_maximum, e.referenceRms());
}
struct Tensor {
    std::vector<uint8_t> data;
    Vec f32;
    ggml_tensor *tensor = nullptr;
};
struct ModelWeights {
    gguf_context *meta;
    ggml_context *ctx;
    FILE *file;
    std::map<std::string, Tensor> tensors;
    Vec signs;
    uint32_t layer;
    std::string prefix;
    explicit ModelWeights(const char *path, uint32_t selected_layer = 0)
        : layer(selected_layer), prefix("blk." + std::to_string(layer) + ".") {
        check(layer < 24 && layer % 4 != 3, "expected recurrent layer");
        meta = gguf_init_from_file(path, {true, nullptr});
        check(meta, "cannot read model metadata");
        ctx = ggml_init({32 * ggml_tensor_overhead(), nullptr, true});
        file = std::fopen(path, "rb");
        check(ctx && file, "cannot initialize weight reader");
        auto key = [&](const char *name) {
            auto k = gguf_find_key(meta, name);
            check(k >= 0, name);
            return k;
        };
        check(std::strcmp(gguf_get_val_str(meta, key("general.architecture")), "qwen35") == 0 &&
                  gguf_get_val_u32(meta, key("qwen35.embedding_length")) == 2048 &&
                  gguf_get_val_u32(meta, key("prism.hadamard.version")) == 2 &&
                  gguf_get_val_u32(meta, key("prism.hadamard.block_size")) == 512,
              "unsupported model geometry or transform");
        const auto sw = key("prism.hadamard.sign_widths"), sv = key("prism.hadamard.sign_values");
        check(gguf_get_arr_type(meta, sw) == GGUF_TYPE_INT32 &&
                  gguf_get_arr_type(meta, sv) == GGUF_TYPE_INT32,
              "unexpected sign types");
        const auto *widths = static_cast<const int32_t *>(gguf_get_arr_data(meta, sw));
        const auto *values = static_cast<const int32_t *>(gguf_get_arr_data(meta, sv));
        check(gguf_get_arr_n(meta, sw) == 2 && widths[0] == 2048 && widths[1] == 6144 &&
                  gguf_get_arr_n(meta, sv) == 8192,
              "unexpected sign geometry");
        signs.assign(values, values + 2048);
    }
    ~ModelWeights() {
        std::fclose(file);
        ggml_free(ctx);
        gguf_free(meta);
    }
    Tensor &load(const char *name) {
        const auto found = tensors.find(name);
        if (found != tensors.end())
            return found->second;
        const auto id = gguf_find_tensor(meta, name);
        check(id >= 0, name);
        const auto *ne = gguf_get_tensor_ne(meta, id);
        auto &value = tensors[name];
        const auto bytes = gguf_get_tensor_size(meta, id);
        void *destination;
        if (gguf_get_tensor_type(meta, id) == GGML_TYPE_F32) {
            value.f32.resize(bytes / sizeof(float));
            destination = value.f32.data();
        } else {
            value.data.resize(bytes);
            destination = value.data.data();
        }
        check(std::fseek(file, gguf_get_data_offset(meta) + gguf_get_tensor_offset(meta, id), SEEK_SET) ==
                      0 &&
                  std::fread(destination, 1, bytes, file) == bytes,
              "weight read failed");
        value.tensor = ggml_new_tensor_4d(ctx, gguf_get_tensor_type(meta, id), ne[0], ne[1], ne[2], ne[3]);
        value.tensor->data = destination;
        ggml_set_name(value.tensor, name);
        return value;
    }
    b2::ConstFloats floats(const char *name) {
        auto &value = load(name);
        check(value.tensor->type == GGML_TYPE_F32, "expected F32 weight");
        return {value.f32.data(), value.f32.size()};
    }
    std::string role(const char *suffix) const { return prefix + suffix; }
    Tensor &loadRole(const char *suffix) { return load(role(suffix).c_str()); }
    b2::ConstFloats floatsRole(const char *suffix) { return floats(role(suffix).c_str()); }
    b2::Matrix matrixRole(const char *suffix) { return matrix(role(suffix).c_str()); }
    b2::Matrix matrix(const char *name);
    b2::Weights bindings();
};
inline b2::Matrix ModelWeights::matrix(const char *name) {
    auto &value = load(name);
    check(value.tensor->type == GGML_TYPE_Q2_0 || value.tensor->type == GGML_TYPE_F32,
          "unsupported matrix format");
    return {value.tensor->type == GGML_TYPE_Q2_0 ? b2::Format::q2_0_g64 : b2::Format::f32, value.tensor->data,
            ggml_nbytes(value.tensor), uint32_t(value.tensor->ne[0]), uint32_t(value.tensor->ne[1])};
}
inline b2::Weights ModelWeights::bindings() {
    return {floatsRole("attn_norm.weight"),
            floatsRole("ssm_norm.weight"),
            floatsRole("ssm_conv1d.weight"),
            floatsRole("ssm_dt.bias"),
            floatsRole("ssm_a"),
            {signs.data(), signs.size()},
            matrixRole("attn_qkv.weight"),
            matrixRole("attn_gate.weight"),
            matrixRole("ssm_alpha.weight"),
            matrixRole("ssm_beta.weight"),
            matrixRole("ssm_out.weight"),
            gguf_get_val_f32(meta, gguf_find_key(meta, "qwen35.attention.layer_norm_rms_epsilon"))};
}

// Plans, work buffers and the threadpool are constructed before any execute
// call.
struct MatmulPlan {
    ggml_context *ctx = nullptr;
    ggml_tensor *input = nullptr, *output = nullptr;
    ggml_cgraph *graph = nullptr;
    ggml_cplan plan = {};
    std::vector<uint8_t> work;
    const void *weight = nullptr;
    uint32_t tokens = 0;
    ~MatmulPlan() {
        if (ctx)
            ggml_free(ctx);
    }
};
struct Matmuls {
    ggml_threadpool *pool;
    std::vector<std::unique_ptr<MatmulPlan>> plans;
    size_t calls = 0;
    const void *fail_weight = nullptr;
    const void *nan_weight = nullptr;
    Matmuls(ModelWeights &weights) {
        auto params = ggml_threadpool_params_default(1);
        pool = ggml_threadpool_new(&params);
        check(pool, "cannot create matmul threadpool");
        for (const char *name : {"attn_qkv.weight", "attn_gate.weight", "ssm_alpha.weight", "ssm_beta.weight",
                                 "ssm_out.weight"}) {
            auto &weight = weights.loadRole(name);
            for (uint32_t tokens = 1; tokens <= 8; ++tokens) {
                auto p = std::make_unique<MatmulPlan>();
                p->ctx = ggml_init({2 * 1024 * 1024, nullptr, false});
                check(p->ctx, "cannot allocate matmul fixture");
                p->weight = weight.tensor->data;
                p->tokens = tokens;
                p->input = ggml_new_tensor_2d(p->ctx, GGML_TYPE_F32, weight.tensor->ne[0], tokens);
                p->output = ggml_mul_mat(p->ctx, weight.tensor, p->input);
                p->graph = ggml_new_graph(p->ctx);
                ggml_build_forward_expand(p->graph, p->output);
                p->plan = ggml_graph_plan(p->graph, 1, pool);
                p->work.resize(p->plan.work_size);
                p->plan.work_data = p->work.data();
                plans.push_back(std::move(p));
            }
        }
    }
    ~Matmuls() {
        plans.clear();
        ggml_threadpool_free(pool);
    }
    static bool compute(void *user, const b2::Matrix &weight, const float *input, uint32_t tokens,
                        float *output) noexcept {
        auto &self = *static_cast<Matmuls *>(user);
        ++self.calls;
        if (self.fail_weight == weight.data)
            return false;
        for (auto &p : self.plans)
            if (p->weight == weight.data && p->tokens == tokens) {
                std::memcpy(p->input->data, input, ggml_nbytes(p->input));
                if (ggml_graph_compute(p->graph, &p->plan) != GGML_STATUS_SUCCESS)
                    return false;
                std::memcpy(output, p->output->data, ggml_nbytes(p->output));
                if (self.nan_weight == weight.data)
                    std::fill_n(output, size_t(weight.output_width) * tokens,
                                std::numeric_limits<float>::quiet_NaN());
                return true;
            }
        return false;
    }
};

static Vec copy_tensor(const ggml_tensor *tensor) {
    check(tensor->type == GGML_TYPE_F32 && tensor->data &&
              (!tensor->buffer || ggml_backend_buffer_is_host(tensor->buffer)),
          "reference tensor is not host F32");
    Vec values;
    values.reserve(ggml_nelements(tensor));
    for (int64_t i3 = 0; i3 < tensor->ne[3]; ++i3)
        for (int64_t i2 = 0; i2 < tensor->ne[2]; ++i2)
            for (int64_t i1 = 0; i1 < tensor->ne[1]; ++i1)
                for (int64_t i0 = 0; i0 < tensor->ne[0]; ++i0) {
                    float value;
                    std::memcpy(&value,
                                static_cast<const uint8_t *>(tensor->data) + i0 * tensor->nb[0] +
                                    i1 * tensor->nb[1] + i2 * tensor->nb[2] + i3 * tensor->nb[3],
                                sizeof(float));
                    values.push_back(value);
                }
    return values;
}
struct Capture {
    std::map<std::string, Vec> values;
    std::map<std::string, std::string, std::less<>> names;
    std::string query_name, norm_name, final_name;
    bool raw_gdn = false;
    explicit Capture(uint32_t layer = 0) {
        const auto suffix = "-" + std::to_string(layer);
        names.emplace(layer == 0 ? "model.input_embed" : "l_out-" + std::to_string(layer - 1), "input");
        const std::pair<const char *, const char *> stages[] = {{"attn_norm", "input_norm"},
                                                                {"linear_attn_qkv_mixed", "qkv"},
                                                                {"conv_states_reshaped", "conv_before"},
                                                                {"state_predelta", "state_before"},
                                                                {"conv_output_raw", "conv_raw"},
                                                                {"conv_output_silu", "conv_silu"},
                                                                {"qk_conv_l2", "qk_l2"},
                                                                {"q_conv_predelta", "q"},
                                                                {"k_conv_predelta", "k"},
                                                                {"v_conv_predelta", "v"},
                                                                {"alpha", "alpha"},
                                                                {"beta", "beta"},
                                                                {"z", "z"},
                                                                {"attn_output", "attention"},
                                                                {"final_output", "gated_norm"},
                                                                {"linear_attn_out", "branch"},
                                                                {"attn_residual", "residual"}};
        for (auto item : stages)
            names.emplace(item.first + suffix, item.second);
        names.emplace("conv_state_update" + suffix + " (copy of conv_state_last" + suffix + ")",
                      "conv_after");
        names.emplace("cache_s_l" + std::to_string(layer) + " (view) (copy of new_state" + suffix + ")",
                      "state_after");
        query_name = "q_conv_predelta" + suffix;
        norm_name = "attn_norm" + suffix;
        final_name = "final_output" + suffix;
    }
    void clear() {
        values.clear();
        raw_gdn = false;
    }
    bool is_gdn(const ggml_tensor *t) const {
        return t->op == GGML_OP_GATED_DELTA_NET && t->src[0] && query_name == t->src[0]->name;
    }
    const char *rotation(const ggml_tensor *t) const {
        if (t->op != GGML_OP_MUL_MAT || !t->src[0] || !t->src[1] ||
            std::strcmp(t->src[0]->name, "prism.hadamard.512") != 0)
            return nullptr;
        const auto *mul = t->src[1]->src[0];
        if (!mul || mul->op != GGML_OP_MUL || !mul->src[0])
            return nullptr;
        if (norm_name == mul->src[0]->name)
            return "input_rotation";
        if (final_name == mul->src[0]->name)
            return "output_rotation";
        return nullptr;
    }
    bool wanted(const ggml_tensor *t) const {
        return names.find(t->name) != names.end() || rotation(t) || is_gdn(t);
    }
    static bool eval(ggml_tensor *tensor, bool ask, void *user) {
        auto &self = *static_cast<Capture *>(user);
        if (ask)
            return self.wanted(tensor);
        if (self.is_gdn(tensor)) {
            check(!self.raw_gdn && tensor->op_params[0] == 1 && tensor->op_params[1] == 1 &&
                      tensor->src[6] == nullptr && tensor->src[7] && tensor->src[8],
                  "unexpected reference GDN mode");
            self.raw_gdn = true;
            return true;
        }
        const char *rotation_name = self.rotation(tensor);
        auto found = self.names.find(tensor->name);
        check(rotation_name || found != self.names.end(), "unexpected reference stage");
        const std::string &name = rotation_name ? std::string(rotation_name) : found->second;
        check(self.values.emplace(name, copy_tensor(tensor)).second, "duplicate reference stage");
        return true;
    }
    const Vec &at(const char *name) const {
        auto it = values.find(name);
        check(it != values.end(), name);
        return it->second;
    }
};
static void log_ignore(ggml_log_level, const char *, void *) {}
static void save(const std::filesystem::path &path, const Vec &values) {
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(float));
    check(bool(file), "cannot write reference evidence");
}

static inline bool same_state_metadata(const b2::State &a, const b2::State &b) {
    if (a.packed_recurrent.data != b.packed_recurrent.data ||
        a.packed_recurrent.size != b.packed_recurrent.size || a.packed_address != b.packed_address ||
        a.packed_address_binding != b.packed_address_binding || a.storage != b.storage ||
        a.storage_binding != b.storage_binding ||
        a.last_transfers.read_bytes != b.last_transfers.read_bytes ||
        a.last_transfers.write_bytes != b.last_transfers.write_bytes ||
        a.last_transfers.attempted_descriptors != b.last_transfers.attempted_descriptors ||
        a.last_transfers.completed_descriptors != b.last_transfers.completed_descriptors)
        return false;
    auto same = [](b2::Binding x, b2::Binding y) { return x.data == y.data && x.bytes == y.bytes; };
    if (a.next_position != b.next_position || a.initialized != b.initialized || a.poisoned != b.poisoned ||
        a.weights_bound != b.weights_bound || a.precision != b.precision ||
        a.convolution.data != b.convolution.data || a.convolution.count != b.convolution.count ||
        a.recurrent.data != b.recurrent.data || a.recurrent.count != b.recurrent.count ||
        !same(a.conv_binding, b.conv_binding) || !same(a.recurrent_binding, b.recurrent_binding))
        return false;
    const auto &x = a.last_traffic, &y = b.last_traffic;
    if (x.represented_state_bytes != y.represented_state_bytes || x.read_bytes != y.read_bytes ||
        x.write_bytes != y.write_bytes || x.tile_loads != y.tile_loads || x.tile_stores != y.tile_stores ||
        x.rounded_rows != y.rounded_rows || x.rounded_nonzero_to_zero != y.rounded_nonzero_to_zero ||
        x.tile_workspace_bytes != y.tile_workspace_bytes)
        return false;
    for (size_t i = 0; i < a.weight_bindings.size(); ++i)
        if (!same(a.weight_bindings[i], b.weight_bindings[i]))
            return false;
    return true;
}
} // namespace bonsai2_fixture
