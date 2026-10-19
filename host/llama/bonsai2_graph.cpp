#include "bonsai2_graph.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <type_traits>

namespace penzai::experimental::bonsai2_graph {
namespace {
using Tensor = ggml_tensor;
using Shape = std::array<int64_t, 4>;
struct Spec { ggml_type type; Shape shape; };
void require(bool ok, const std::string & message) {
    if (!ok) throw std::runtime_error("Bonsai2 graph: " + message);
}
void validateRequest(const penzai_graph_request &request) {
    require(request.struct_size == sizeof request && request.reserved == 0 && request.graph != nullptr && request.generation != 0,
            "request ABI");
    require(request.token_count >= 1 && request.token_count <= 8 && request.capacity_tokens >= 1 && request.capacity_tokens <= 512 &&
            uint64_t(request.first_position) + request.token_count <= request.capacity_tokens && request.tokens && request.positions,
            "request range");
    require(request.output_index == UINT32_MAX || request.output_index == request.token_count - 1, "output policy");
    for (uint32_t i = 0; i < request.token_count; ++i)
        require(request.tokens[i] >= 0 && request.tokens[i] < 248320 && request.positions[i] == int32_t(request.first_position + i),
                "tokens/positions");
}
std::string layerName(uint32_t layer, const char * role) {
    return "blk." + std::to_string(layer) + "." + role;
}
struct GgufDeleter { void operator()(gguf_context * p) const { gguf_free(p); } };
struct ContextDeleter { void operator()(ggml_context * p) const { ggml_free(p); } };
}

struct Profile::Impl {
    std::map<std::string, Spec> weights;
    std::vector<float> signs;

    explicit Impl(const char * path) {
        std::unique_ptr<gguf_context, GgufDeleter> file(gguf_init_from_file(path, {true, nullptr}));
        require(bool(file), "cannot read GGUF metadata");
        auto key = [&](const char * name, gguf_type type) {
            const auto id = gguf_find_key(file.get(), name);
            require(id >= 0 && gguf_get_kv_type(file.get(), id) == type, name);
            return id;
        };
        auto str = [&](const char * name, const char * value) {
            require(std::strcmp(gguf_get_val_str(file.get(), key(name, GGUF_TYPE_STRING)), value) == 0, name);
        };
        auto u32 = [&](const char * name, uint32_t value) {
            require(gguf_get_val_u32(file.get(), key(name, GGUF_TYPE_UINT32)) == value, name);
        };
        str("general.architecture", "qwen35");
        for (const auto & item : std::initializer_list<std::pair<const char *, uint32_t>>{
                 {"qwen35.block_count", 24}, {"qwen35.embedding_length", 2048},
                 {"qwen35.feed_forward_length", 6144}, {"qwen35.context_length", 262144},
                 {"qwen35.attention.head_count", 8}, {"qwen35.attention.head_count_kv", 2},
                 {"qwen35.attention.key_length", 256}, {"qwen35.attention.value_length", 256},
                 {"qwen35.full_attention_interval", 4}, {"qwen35.rope.dimension_count", 64},
                 {"qwen35.ssm.conv_kernel", 4}, {"qwen35.ssm.state_size", 128},
                 {"qwen35.ssm.group_count", 16}, {"qwen35.ssm.time_step_rank", 16},
                 {"qwen35.ssm.inner_size", 2048}, {"prism.hadamard.version", 2},
                 {"prism.hadamard.block_size", 512}}) u32(item.first, item.second);
        require(gguf_get_val_f32(file.get(), key("qwen35.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32)) == 1e-6f,
                "RMS epsilon");
        require(gguf_get_val_f32(file.get(), key("qwen35.rope.freq_base", GGUF_TYPE_FLOAT32)) == 1e7f, "RoPE base");
        str("prism.hadamard.transform", "normalized-sylvester-walsh-hadamard");
        str("prism.hadamard.axis", "input-last-dimension");
        str("prism.hadamard.sign_mode", "explicit");
        require(gguf_get_val_bool(file.get(), key("prism.hadamard.tied_output", GGUF_TYPE_BOOL)), "tied output");
        auto integers = [&](const char * name, gguf_type type, size_t n) {
            const auto id = key(name, GGUF_TYPE_ARRAY);
            require(gguf_get_arr_type(file.get(), id) == type && gguf_get_arr_n(file.get(), id) == n, name);
            return static_cast<const int32_t *>(gguf_get_arr_data(file.get(), id));
        };
        const auto * sections = integers("qwen35.rope.dimension_sections", GGUF_TYPE_INT32, 4);
        require(sections[0] == 11 && sections[1] == 11 && sections[2] == 10 && sections[3] == 0, "RoPE sections");
        const auto * widths = integers("prism.hadamard.sign_widths", GGUF_TYPE_INT32, 2);
        require(widths[0] == 2048 && widths[1] == 6144, "sign widths");
        const auto * values = integers("prism.hadamard.sign_values", GGUF_TYPE_INT32, 8192);
        for (size_t i = 0; i < 8192; ++i) {
            require(values[i] == -1 || values[i] == 1, "invalid Hadamard sign");
            signs.push_back(float(values[i]));
        }
        auto add = [&](std::string name, ggml_type type, int64_t n0, int64_t n1 = 1) {
            weights.emplace(std::move(name), Spec{type, {n0, n1, 1, 1}});
        };
        add("token_embd.weight", GGML_TYPE_Q2_0, 2048, 248320);
        add("output_norm.weight", GGML_TYPE_F32, 2048);
        for (uint32_t layer = 0; layer < 24; ++layer) {
            auto w = [&](const char * role, ggml_type type, int64_t a, int64_t b = 1) {
                add(layerName(layer, role), type, a, b);
            };
            w("attn_norm.weight", GGML_TYPE_F32, 2048);
            w("post_attention_norm.weight", GGML_TYPE_F32, 2048);
            w("ffn_gate.weight", GGML_TYPE_Q2_0, 2048, 6144);
            w("ffn_up.weight", GGML_TYPE_Q2_0, 2048, 6144);
            w("ffn_down.weight", GGML_TYPE_Q2_0, 6144, 2048);
            if (layer % 4 == 3) {
                w("attn_q.weight", GGML_TYPE_Q2_0, 2048, 4096);
                w("attn_k.weight", GGML_TYPE_Q2_0, 2048, 512);
                w("attn_v.weight", GGML_TYPE_Q2_0, 2048, 512);
                w("attn_output.weight", GGML_TYPE_Q2_0, 2048, 2048);
                w("attn_q_norm.weight", GGML_TYPE_F32, 256);
                w("attn_k_norm.weight", GGML_TYPE_F32, 256);
            } else {
                w("attn_qkv.weight", GGML_TYPE_Q2_0, 2048, 6144);
                w("attn_gate.weight", GGML_TYPE_Q2_0, 2048, 2048);
                w("ssm_out.weight", GGML_TYPE_Q2_0, 2048, 2048);
                w("ssm_conv1d.weight", GGML_TYPE_F32, 4, 6144);
                w("ssm_alpha.weight", GGML_TYPE_F32, 2048, 16);
                w("ssm_beta.weight", GGML_TYPE_F32, 2048, 16);
                w("ssm_dt.bias", GGML_TYPE_F32, 16);
                w("ssm_a", GGML_TYPE_F32, 16);
                w("ssm_norm.weight", GGML_TYPE_F32, 128);
            }
        }
        require(gguf_get_n_tensors(file.get()) == int64_t(weights.size()), "unexpected model tensors");
        for (const auto & entry : weights) {
            const auto id = gguf_find_tensor(file.get(), entry.first.c_str());
            require(id >= 0 && gguf_get_tensor_type(file.get(), id) == entry.second.type, entry.first);
            require(std::equal(entry.second.shape.begin(), entry.second.shape.end(), gguf_get_tensor_ne(file.get(), id)), entry.first);
        }
        const auto names = key("prism.hadamard.weight_names", GGUF_TYPE_ARRAY);
        require(gguf_get_arr_type(file.get(), names) == GGUF_TYPE_STRING && gguf_get_arr_n(file.get(), names) == 150,
                "Hadamard weight names");
        std::set<std::string> expected, found;
        for (const auto & w : weights) if (w.second.type == GGML_TYPE_Q2_0 && w.first != "token_embd.weight") expected.insert(w.first);
        for (size_t i = 0; i < 150; ++i) found.insert(gguf_get_arr_str(file.get(), names, i));
        require(found == expected, "Hadamard transform coverage");
    }
};

namespace {
// Deliberately explicit profile topology. No llama internal model builder is
// called here: the constructors only allocate GGML metadata. Checking the whole
// scheduled graph also proves side effects that are not logits ancestors.
struct Template {
    std::unique_ptr<ggml_context, ContextDeleter> storage;
    ggml_context * c;
    ggml_cgraph * graph;
    std::map<std::string, Tensor *> weights;
    std::vector<Tensor *> states;
    std::map<Tensor *, Tensor *> rotations;
    std::map<Tensor *, std::vector<uint8_t>> inputs;
    Tensor * hadamard;
    Tensor * signs2048;
    Tensor * signs6144;
    Tensor * tokens;
    Tensor * copy;
    Tensor * copy_main;
    Tensor * copy_extra;
    Tensor * positions;
    Tensor * k_indices;
    Tensor * v_indices;
    Tensor * mask;
    Tensor * out_ids;
    const penzai_graph_request & request;
    int64_t t, capacity, kv;

    Tensor * leaf(const char * name, ggml_type type, Shape shape) {
        auto * x = ggml_new_tensor_4d(c, type, shape[0], shape[1], shape[2], shape[3]);
        ggml_set_name(x, name);
        return x;
    }
    Tensor * input(const char * name, ggml_type type, Shape shape) {
        auto * x = leaf(name, type, shape);
        ggml_set_input(x);
        inputs[x].resize(ggml_nbytes(x));
        return x;
    }
    template<typename T> void put(Tensor * x, size_t at, T value) {
        std::memcpy(inputs.at(x).data() + at * sizeof(T), &value, sizeof value);
    }
    void expand(Tensor * x) { ggml_build_forward_expand(graph, x); }
    Tensor * weight(uint32_t layer, const char * role) { return weights.at(layerName(layer, role)); }
    Tensor * norm(Tensor * x, Tensor * w) { return ggml_mul(c, ggml_rms_norm(c, x, 1e-6f), w); }
    Tensor * rotate(Tensor * x) {
        auto * shape = ggml_reshape_4d(c, x, 512, x->ne[0] / 512, x->ne[1], x->ne[2] * x->ne[3]);
        auto * y = ggml_mul_mat(c, hadamard, shape);
        ggml_mul_mat_set_hint(y, GGML_HINT_SRC0_IS_HADAMARD);
        return ggml_reshape_4d(c, y, x->ne[0], x->ne[1], x->ne[2], x->ne[3]);
    }
    Tensor * mm(Tensor * w, Tensor * x) {
        if (w->type == GGML_TYPE_Q2_0) {
            auto & transformed = rotations[x];
            if (!transformed) transformed = rotate(ggml_mul(c, x, x->ne[0] == 2048 ? signs2048 : signs6144));
            x = transformed;
        }
        return ggml_mul_mat(c, w, x);
    }
    Tensor * state(const char * role, uint32_t layer, ggml_type type, Shape shape) {
        const std::string name = std::string("cache_") + role + "_l" + std::to_string(layer);
        auto * x = leaf(name.c_str(), type, shape);
        states.push_back(x);
        return x;
    }
    Tensor * gatherState(Tensor * backing) {
        const auto width = backing->ne[0];
        auto * rows = ggml_reshape_2d(c, backing, width, 1);
        auto * zero = ggml_view_1d(c, rows, request.first_position == 0 ? width : 0, 0);
        expand(ggml_scale_inplace(c, zero, 0.0f));
        auto * current = ggml_get_rows(c, rows, copy_main);
        expand(current);
        auto * extra = ggml_get_rows(c, rows, copy_extra);
        expand(ggml_cpy(c, extra, ggml_view_2d(c, backing, width, 0, backing->nb[1], backing->nb[1])));
        return current;
    }
    Tensor * recurrent(Tensor * x, uint32_t layer) {
        auto * qkv = ggml_reshape_3d(c, mm(weight(layer, "attn_qkv.weight"), x), 6144, t, 1);
        auto * z = mm(weight(layer, "attn_gate.weight"), x);
        auto * alpha = ggml_reshape_3d(c, mm(weight(layer, "ssm_alpha.weight"), x), 16, t, 1);
        alpha = ggml_reshape_4d(c, alpha, 1, 16, t, 1);
        auto * beta = ggml_reshape_4d(c, mm(weight(layer, "ssm_beta.weight"), x), 1, 16, t, 1);
        auto * history = state("r", layer, GGML_TYPE_F32, {18432, 1, 1, 1});
        auto * delta = state("s", layer, GGML_TYPE_F32, {262144, 1, 1, 1});
        auto * prior = ggml_reshape_3d(c, gatherState(history), 3, 6144, 1);
        auto * conv_input = ggml_concat(c, prior, ggml_transpose(c, qkv), 0);
        auto * history_tail = ggml_view_3d(c, conv_input, 3, 6144, 1, conv_input->nb[1], conv_input->nb[2], 4 * t);
        expand(ggml_cpy(c, history_tail, ggml_view_2d(c, history, 18432, 1, history->nb[1], 0)));
        auto * prior_delta = ggml_reshape_4d(c, gatherState(delta), 128, 128, 16, 1);
        auto * convolved = ggml_silu(c, ggml_ssm_conv(c, conv_input, weight(layer, "ssm_conv1d.weight")));
        auto * qk = ggml_view_4d(c, convolved, 128, 32, t, 1, 512, 24576, 24576 * t, 0);
        qk = ggml_l2_norm(c, qk, 1e-6f);
        auto * q = ggml_view_4d(c, qk, 128, 16, t, 1, qk->nb[1], qk->nb[2], qk->nb[3], 0);
        auto * k = ggml_view_4d(c, qk, 128, 16, t, 1, qk->nb[1], qk->nb[2], qk->nb[3], 8192);
        auto * v = ggml_view_4d(c, convolved, 128, 16, t, 1, 512, 24576, 24576 * t, 16384);
        auto * gdn = ggml_gated_delta_net(c, q, k, v, alpha, beta, prior_delta, 1);
        ggml_gated_delta_net_set_raw_gates(gdn, weight(layer, "ssm_dt.bias"), weight(layer, "ssm_a"));
        auto * updated = ggml_view_4d(c, gdn, 128, 128, 16, 1, 512, 65536, 1048576, 8192 * t);
        expand(ggml_cpy(c, updated, ggml_view_2d(c, delta, 262144, 1, delta->nb[1], 0)));
        auto * output = ggml_view_4d(c, gdn, 128, 16, t, 1, 512, 8192, 8192 * t, 0);
        z = ggml_reshape_4d(c, z, 128, 16, t, 1);
        output = ggml_swiglu_split(c, z, norm(output, weight(layer, "ssm_norm.weight")));
        output = ggml_reshape_3d(c, output, 2048, t, 1);
        return ggml_reshape_2d(c, mm(weight(layer, "ssm_out.weight"), output), 2048, t);
    }
    Tensor * attention(Tensor * x, uint32_t layer) {
        auto * qg = mm(weight(layer, "attn_q.weight"), x);
        auto * q = norm(ggml_view_3d(c, qg, 256, 8, t, 2048, 16384, 0), weight(layer, "attn_q_norm.weight"));
        auto * k = mm(weight(layer, "attn_k.weight"), x);
        auto * v = ggml_reshape_3d(c, mm(weight(layer, "attn_v.weight"), x), 256, 2, t);
        k = norm(ggml_reshape_3d(c, k, 256, 2, t), weight(layer, "attn_k_norm.weight"));
        int sections[] = {11, 11, 10, 0};
        q = ggml_rope_multi(c, q, positions, nullptr, 64, sections, 40, 262144, 1e7f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        k = ggml_rope_multi(c, k, positions, nullptr, 64, sections, 40, 262144, 1e7f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        expand(q); expand(v); expand(k);
        auto * keys = state("k", layer, GGML_TYPE_F16, {512, capacity, 1, 1});
        auto * values = state("v", layer, GGML_TYPE_F16, {512, capacity, 1, 1});
        expand(ggml_set_rows(c, keys, ggml_view_2d(c, k, 512, t, 2048, 0), k_indices));
        expand(ggml_set_rows(c, values, ggml_view_2d(c, v, 512, t, 2048, 0), v_indices));
        q = ggml_view_4d(c, q, 256, 8, t, 1, q->nb[1], q->nb[2], q->nb[3], 0);
        k = ggml_view_4d(c, keys, 256, 2, kv, 1, 512, 1024, 1024 * capacity, 0);
        v = ggml_view_4d(c, values, 256, 2, kv, 1, 512, 1024, 1024 * capacity, 0);
        auto * output = ggml_flash_attn_ext(c, ggml_permute(c, q, 0, 2, 1, 3),
                ggml_permute(c, k, 0, 2, 1, 3), ggml_permute(c, v, 0, 2, 1, 3), mask, 0.0625f, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(output, GGML_PREC_F32);
        output = ggml_reshape_2d(c, output, 2048, t);
        auto * gate = ggml_cont_2d(c, ggml_view_3d(c, qg, 256, 8, t, 2048, 16384, 1024), 2048, t);
        return mm(weight(layer, "attn_output.weight"), ggml_mul(c, output, ggml_sigmoid(c, gate)));
    }
    Template(const std::map<std::string, Spec> & specs, const penzai_graph_request & req)
        : storage(ggml_init({4 * 1024 * 1024, nullptr, true})), c(storage.get()), request(req), t(req.token_count),
          capacity((req.capacity_tokens + 255) / 256 * 256), kv((req.first_position + req.token_count + 255) / 256 * 256) {
        require(c != nullptr, "template allocation");
        graph = ggml_new_graph_custom(c, 4096, false);
        for (const auto & spec : specs) weights[spec.first] = leaf(spec.first.c_str(), spec.second.type, spec.second.shape);
        hadamard = leaf("prism.hadamard.512", GGML_TYPE_F32, {512, 512, 1, 1});
        signs2048 = leaf("prism.hadamard.signs.2048", GGML_TYPE_F32, {2048, 1, 1, 1});
        signs6144 = leaf("prism.hadamard.signs.6144", GGML_TYPE_F32, {6144, 1, 1, 1});
        tokens = input("tokens", GGML_TYPE_I32, {t, 1, 1, 1});
        copy = input("recurrent copy index", GGML_TYPE_I32, {1, 1, 1, 1});
        copy_main = ggml_view_1d(c, copy, 1, 0);
        copy_extra = ggml_view_1d(c, copy, 0, 4);
        positions = input("positions", GGML_TYPE_I32, {4 * t, 1, 1, 1});
        k_indices = input("K indices", GGML_TYPE_I64, {t, 1, 1, 1});
        v_indices = input("V indices", GGML_TYPE_I64, {t, 1, 1, 1});
        mask = input("causal mask", GGML_TYPE_F16, {kv, t, 1, 1});
        const bool emit = req.output_index != UINT32_MAX;
        out_ids = input("output IDs", GGML_TYPE_I32, {emit ? 1 : 0, 1, 1, 1});
        for (uint32_t i = 0; i < req.token_count; ++i) {
            put(tokens, i, req.tokens[i]);
            for (int axis = 0; axis < 3; ++axis) put(positions, axis * t + i, int32_t(req.first_position + i));
            put(k_indices, i, int64_t(req.first_position + i));
            put(v_indices, i, int64_t(req.first_position + i));
            for (int64_t k = 0; k < kv; ++k) put(mask, i * kv + k, uint16_t(k <= req.first_position + i ? 0 : 0xfc00));
        }
        if (emit) put(out_ids, 0, int32_t(t - 1));
        auto * x = ggml_mul(c, rotate(ggml_get_rows(c, weights.at("token_embd.weight"), tokens)), signs2048);
        for (uint32_t layer = 0; layer < 24; ++layer) {
            auto * residual = x;
            auto * normalized = norm(x, weight(layer, "attn_norm.weight"));
            expand(normalized);
            x = layer % 4 == 3 ? attention(normalized, layer) : recurrent(normalized, layer);
            if (layer == 23) {
                x = ggml_get_rows(c, x, out_ids);
                residual = ggml_get_rows(c, residual, out_ids);
            }
            residual = ggml_add(c, x, residual);
            x = norm(residual, weight(layer, "post_attention_norm.weight"));
            auto * gate = mm(weight(layer, "ffn_gate.weight"), x);
            auto * up = mm(weight(layer, "ffn_up.weight"), x);
            x = ggml_add(c, mm(weight(layer, "ffn_down.weight"), ggml_swiglu_split(c, gate, up)), residual);
        }
        x = norm(x, weights.at("output_norm.weight"));
        ggml_set_output(x);
        x = mm(weights.at("token_embd.weight"), x);
        ggml_set_output(x);
        expand(x);
    }
};

struct Matcher {
    const penzai_graph_tensor * nodes;
    size_t count;
    const penzai_graph_capture & capture;
    std::unordered_map<const Tensor *, uint32_t> matched;
    std::vector<const Tensor *> owners;
    const Template & expected;

    uint32_t node(const Tensor * e, uint32_t id) {
        if (!e) { require(id == PENZAI_GRAPH_NO_TENSOR, "unexpected source"); return id; }
        require(id < count, "missing source");
        const auto found = matched.find(e);
        if (found != matched.end()) { require(found->second == id, "changed shared edge"); return id; }
        require(owners[id] == nullptr, "distinct tensors aliased in topology");
        const auto & a = nodes[id];
        const std::string label = "tensor " + std::to_string(id) + " (" + a.name + ")";
        require(a.type == e->type && a.op == e->op, label + " op/type");
        require(std::equal(a.ne, a.ne + 4, e->ne) && std::equal(a.nb, a.nb + 4, e->nb), label + " shape/stride");
        require(a.flags == e->flags && a.view_offset == e->view_offs &&
                    std::memcmp(a.op_params, e->op_params, sizeof a.op_params) == 0, label + " flags/view/parameters");
        require(a.data_size == ggml_nbytes(e), label + " size");
        require(a.identity != 0 && a.buffer_is_host && (a.data_size == 0 || a.data != nullptr), label + " host allocation");
        matched.emplace(e, id);
        owners[id] = e;
        for (size_t i = 0; i < GGML_MAX_SRC; ++i) node(e->src[i], a.src[i]);
        node(e->view_src, a.view_src);
        if (e->view_src) {
            const auto & backing = nodes[a.view_src];
            const auto base = reinterpret_cast<uintptr_t>(backing.data);
            require(a.view_offset <= backing.data_size && a.data_size <= backing.data_size - a.view_offset &&
                        base <= UINTPTR_MAX - a.view_offset &&
                        reinterpret_cast<uintptr_t>(a.data) == base + a.view_offset,
                    label + " view backing");
        }
        if (e->op == GGML_OP_NONE && !(e->flags & GGML_TENSOR_FLAG_INPUT)) {
            require(std::strcmp(e->name, a.name) == 0, label + " leaf identity");
            require(a.buffer_is_host && a.data != nullptr, label + " host backing");
        }
        const auto input = expected.inputs.find(const_cast<Tensor *>(e));
        if (input != expected.inputs.end()) {
            const auto & bytes = input->second;
            const auto total = penzai_graph_capture_input_count(&capture);
            require(a.input_size == bytes.size() && a.input_offset <= total && bytes.size() <= total - a.input_offset,
                    std::string(e->name) + " input span");
            require(bytes.empty() || std::memcmp(bytes.data(), penzai_graph_capture_inputs(&capture) + a.input_offset, bytes.size()) == 0,
                    std::string(e->name) + " input values");
        }
        return id;
    }
};
} // namespace

Profile::Profile(const char * path) : impl(std::make_unique<Impl>(path)) {}
Profile::~Profile() = default;

Recognized Profile::recognize(const penzai_graph_request & request, const penzai_graph_capture & capture) const {
    validateRequest(request);
    require(penzai_graph_capture_ok(&capture), penzai_graph_capture_error(&capture));
    Template expected(impl->weights, request);
    const auto count = penzai_graph_capture_tensor_count(&capture);
    const auto scheduled = penzai_graph_capture_schedule_count(&capture);
    require(count <= 4096, "tensor count");
    require(scheduled == size_t(ggml_graph_n_nodes(expected.graph)), "schedule count");
    Matcher matcher{penzai_graph_capture_tensors(&capture), count, capture, {}, std::vector<const Tensor *>(count), expected};
    const auto * schedule = penzai_graph_capture_schedule(&capture);
    for (size_t i = 0; i < scheduled; ++i) matcher.node(ggml_graph_node(expected.graph, int(i)), schedule[i]);
    require(matcher.matched.size() == count, "unrecognized source closure");
    Recognized result;
    result.tokens = request.token_count;
    result.tensors = uint32_t(count);
    result.scheduled = uint32_t(scheduled);
    result.kv_length = uint32_t(expected.kv);
    auto binding = [&](Tensor * e, int usage) {
        const auto & a = matcher.nodes[matcher.matched.at(e)];
        require(a.buffer_usage == usage, std::string(e->name) + " buffer usage");
        return Binding{e->name, a.identity, a.data, a.data_size};
    };
    for (const auto & entry : expected.weights) result.weights.push_back(binding(entry.second, GGML_BACKEND_BUFFER_USAGE_WEIGHTS));
    for (auto * s : expected.states) result.states.push_back(binding(s, GGML_BACKEND_BUFFER_USAGE_ANY));
    size_t input_index=0;
    for(auto *s:{expected.tokens,expected.copy,expected.positions,expected.k_indices,expected.v_indices,expected.mask,expected.out_ids}){
        // Populated input storage may have no backend buffer. Its host span,
        // flags and shape were already proved by the complete matcher above.
        const auto&a=matcher.nodes[matcher.matched.at(s)];
        result.inputs[input_index++]={s->name,a.identity,a.data,a.data_size};
    }
    // The transforms are generated constants, not GGUF weight tensors. Verify
    // their values as well as their topology: a matching hint is insufficient.
    for (auto * s : {expected.signs2048, expected.signs6144}) {
        const auto b = binding(s, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        const size_t offset = s == expected.signs2048 ? 0 : 2048;
        require(std::memcmp(b.data, impl->signs.data() + offset, b.bytes) == 0, "generated signs differ from GGUF");
    }
    const auto h = binding(expected.hadamard, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    result.transforms = {h, binding(expected.signs2048, GGML_BACKEND_BUFFER_USAGE_WEIGHTS),
        binding(expected.signs6144, GGML_BACKEND_BUFFER_USAGE_WEIGHTS)};
    const auto * values = static_cast<const float *>(h.data);
    const float scale = 1.0f / std::sqrt(512.0f);
    for (uint32_t row = 0; row < 512; ++row) for (uint32_t col = 0; col < 512; ++col) {
        const float value = (__builtin_popcount(row & col) & 1) ? -scale : scale;
        require(values[row * 512 + col] == value, "generated Hadamard basis");
    }
    // A private context owns disjoint persistent regions. Their identities and
    // backing addresses are returned so a caller can bind them across requests.
    for (size_t i = 0; i < result.states.size(); ++i) for (size_t j = 0; j < i; ++j) {
        const auto & a = result.states[i]; const auto & b = result.states[j];
        const uintptr_t ap = reinterpret_cast<uintptr_t>(a.data), bp = reinterpret_cast<uintptr_t>(b.data);
        require(ap <= UINTPTR_MAX - a.bytes && bp <= UINTPTR_MAX - b.bytes &&
                    (ap + a.bytes <= bp || bp + b.bytes <= ap), "overlapping persistent state");
    }
    for (const auto & a : result.states) for (const auto & b : result.weights) {
        const uintptr_t ap = reinterpret_cast<uintptr_t>(a.data), bp = reinterpret_cast<uintptr_t>(b.data);
        require(ap <= UINTPTR_MAX - a.bytes && bp <= UINTPTR_MAX - b.bytes &&
                    (ap + a.bytes <= bp || bp + b.bytes <= ap), "state overlaps model weights");
    }
    return result;
}

void Profile::validateLiveInputs(const penzai_graph_request &request,const Recognized &recognized) {
    validateRequest(request);
    const uint32_t n=request.token_count,extent=(request.first_position+n+255)/256*256;
    require(recognized.tokens==n && recognized.kv_length==extent,"cached input shape");
    const std::array<uint64_t,7> sizes{{n*4u,4,n*16u,n*8u,n*8u,uint64_t(extent)*n*2,
        request.output_index==UINT32_MAX?0u:4u}};
    for(size_t i=0;i<sizes.size();++i)
        require(recognized.inputs[i].bytes==sizes[i] && recognized.inputs[i].tensor_identity &&
            (!sizes[i]||recognized.inputs[i].data),"cached input span");
    auto check=[&](size_t input,size_t index,const auto &expected) {
        using T=std::decay_t<decltype(expected)>;T actual;
        std::memcpy(&actual,static_cast<const uint8_t*>(recognized.inputs[input].data)+index*sizeof(T),sizeof(T));
        require(actual==expected,"cached live input values");
    };
    check(1,0,int32_t(0));
    for(uint32_t i=0;i<n;++i){
        check(0,i,int32_t(request.tokens[i]));
        for(uint32_t axis=0;axis<4;++axis)check(2,axis*n+i,axis<3?int32_t(request.first_position+i):int32_t(0));
        check(3,i,int64_t(request.first_position+i));check(4,i,int64_t(request.first_position+i));
        for(uint32_t k=0;k<extent;++k)check(5,i*extent+k,uint16_t(k<=request.first_position+i?0:0xfc00));
    }
    if(request.output_index!=UINT32_MAX)check(6,0,int32_t(n-1));
}

const Recognized *Cache::probe(const penzai_graph_request &request,bool reuse) {
    validateRequest(request);
    const auto identity=reinterpret_cast<uintptr_t>(request.graph);
    require(request.generation>=latest_generation,"stale graph generation");
    if(request.generation==latest_generation)require(identity==latest_graph,"changed graph within generation");
    latest_generation=request.generation;latest_graph=identity;
    if(!valid||generation!=request.generation)return nullptr;
    require(graph==identity && tokens==request.token_count && capacity==request.capacity_tokens &&
        kv==(request.first_position+request.token_count+255)/256*256 &&
        emit==(request.output_index!=UINT32_MAX) && initial==(request.first_position==0),"changed cached graph shape");
    if(!reuse)return nullptr;
    Profile::validateLiveInputs(request,recognized);
    return &recognized;
}
void Cache::install(const penzai_graph_request &request,Recognized candidate) {
    validateRequest(request);
    require(latest_generation==request.generation && latest_graph==reinterpret_cast<uintptr_t>(request.graph),"unobserved cache installation");
    Profile::validateLiveInputs(request,candidate);
    if(valid){
        auto same=[](const auto&a,const auto&b){
            require(a.size()==b.size(),"cached binding count changed");
            for(size_t i=0;i<a.size();++i)require(a[i].name==b[i].name && a[i].tensor_identity==b[i].tensor_identity &&
                a[i].data==b[i].data && a[i].bytes==b[i].bytes,"cached binding changed");
        };
        same(recognized.weights,candidate.weights);same(recognized.states,candidate.states);same(recognized.transforms,candidate.transforms);
    }
    recognized=std::move(candidate);generation=request.generation;graph=latest_graph;
    tokens=request.token_count;capacity=request.capacity_tokens;kv=recognized.kv_length;
    emit=request.output_index!=UINT32_MAX;initial=request.first_position==0;valid=true;
}
} // namespace penzai::experimental::bonsai2_graph
