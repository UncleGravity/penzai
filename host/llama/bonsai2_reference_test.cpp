// Optional software experiment. Requires the Hadamard-aware Prism GGML API;
// this does not change the production dependency or claim FPGA equivalence.
#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using Vec = std::vector<float>;
constexpr int Block = 512, D = 128, H = 16, Tokens = 8;
static void check(bool ok, const char *message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}
static float error(const Vec &a, const Vec &b) {
    check(a.size() == b.size(), "result size mismatch");
    float result = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        check(std::isfinite(a[i]) && std::isfinite(b[i]), "nonfinite result");
        result = std::max(result, std::abs(a[i] - b[i]));
    }
    return result;
}
struct Arena {
    ggml_context *ctx = ggml_init({32 * 1024 * 1024, nullptr, false});
    Arena() { check(ctx, "ggml allocation failed"); }
    ~Arena() { ggml_free(ctx); }
    ggml_tensor *tensor(const Vec &data, int64_t a, int64_t b = 1, int64_t c = 1) {
        check(data.size() == size_t(a * b * c), "input size mismatch");
        auto *t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, a, b, c, 1);
        std::memcpy(t->data, data.data(), data.size() * sizeof(float));
        return t;
    }
    Vec compute(ggml_tensor *out) {
        auto *graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        check(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS, "ggml computation failed");
        auto *p = static_cast<float *>(out->data);
        return Vec(p, p + ggml_nelements(out));
    }
};

// A signed normalized Walsh-Hadamard butterfly, without a dense matrix.
static Vec butterfly(Vec x, const Vec &signs, bool inverse) {
    if (!inverse)
        for (size_t i = 0; i < x.size(); ++i)
            x[i] *= signs[i % signs.size()];
    for (size_t base = 0; base < x.size(); base += Block) {
        for (int span = 1; span < Block; span *= 2)
            for (int j = 0; j < Block; j += 2 * span)
                for (int k = 0; k < span; ++k) {
                    const float a = x[base + j + k], b = x[base + j + k + span];
                    x[base + j + k] = a + b;
                    x[base + j + k + span] = a - b;
                }
        for (int j = 0; j < Block; ++j)
            x[base + j] *= 1.0f / std::sqrt(float(Block));
    }
    if (inverse)
        for (size_t i = 0; i < x.size(); ++i)
            x[i] *= signs[i % signs.size()];
    return x;
}
static Vec dense_transform(const Vec &x, const Vec &signs, bool inverse) {
    Arena a;
    Vec matrix(Block * Block);
    for (int row = 0; row < Block; ++row)
        for (int col = 0; col < Block; ++col)
            matrix[row * Block + col] =
                (__builtin_parity(unsigned(row & col)) ? -1.0f : 1.0f) / std::sqrt(float(Block));
    auto *input = a.tensor(x, signs.size(), x.size() / signs.size());
    auto *s = a.tensor(signs, signs.size());
    if (!inverse)
        input = ggml_mul(a.ctx, input, s);
    auto *blocks = ggml_reshape_2d(a.ctx, input, Block, x.size() / Block);
    // Deliberately no Hadamard hint: test against ordinary dense GGML matmul.
    auto *product = ggml_mul_mat(a.ctx, a.tensor(matrix, Block, Block), blocks);
    ggml_mul_mat_set_prec(product, GGML_PREC_F32);
    auto *out = ggml_reshape_2d(a.ctx, product, signs.size(), x.size() / signs.size());
    if (inverse)
        out = ggml_mul(a.ctx, out, s);
    return a.compute(out);
}
static Vec read_weight(gguf_context *gguf, const char *path, const char *name) {
    const auto id = gguf_find_tensor(gguf, name);
    check(id >= 0 && gguf_get_tensor_type(gguf, id) == GGML_TYPE_F32 &&
              gguf_get_tensor_size(gguf, id) == H * sizeof(float),
          "unexpected gate tensor");
    FILE *file = std::fopen(path, "rb");
    check(file, "cannot open model weights");
    check(std::fseek(file, gguf_get_data_offset(gguf) + gguf_get_tensor_offset(gguf, id), SEEK_SET) == 0,
          "cannot seek model weights");
    Vec values(H);
    check(std::fread(values.data(), sizeof(float), H, file) == H, "cannot read model weights");
    std::fclose(file);
    return values;
}
static Vec gdn(const Vec &q, const Vec &k, const Vec &v, Vec alpha, Vec beta, const Vec &state,
               const Vec &bias, const Vec &a, bool raw) {
    const int tokens = int(beta.size()) / H;
    if (!raw)
        for (int i = 0; i < tokens * H; ++i) {
            beta[i] = 1.0f / (1.0f + std::exp(-beta[i]));
            const float x = alpha[i] + bias[i % H];
            alpha[i] = a[i % H] * (x > 20.0f ? x : std::log(1.0f + std::exp(x)));
        }
    Arena arena;
    auto *out = ggml_gated_delta_net(arena.ctx, arena.tensor(q, D, H, tokens), arena.tensor(k, D, H, tokens),
                                     arena.tensor(v, D, H, tokens), arena.tensor(alpha, 1, H, tokens),
                                     arena.tensor(beta, 1, H, tokens), arena.tensor(state, D, D, H), 1);
    if (raw)
        ggml_gated_delta_net_set_raw_gates(out, arena.tensor(bias, H), arena.tensor(a, H));
    return arena.compute(out);
}
static Vec slice(const Vec &x, int token, int width) {
    return Vec(x.begin() + token * width, x.begin() + (token + 1) * width);
}
int main(int argc, char **argv) {
    check(argc == 2, "usage: bonsai2-reference-test MODEL.gguf");
    ggml_cpu_init();
    auto *meta = gguf_init_from_file(argv[1], {true, nullptr});
    check(meta, "cannot read model metadata");
    auto key = [&](const char *name) {
        auto id = gguf_find_key(meta, name);
        check(id >= 0, name);
        return id;
    };
    check(gguf_get_val_u32(meta, key("prism.hadamard.version")) == 2 &&
              gguf_get_val_u32(meta, key("prism.hadamard.block_size")) == Block &&
              gguf_get_val_bool(meta, key("prism.hadamard.tied_output")),
          "unexpected Hadamard version/size/head");
    check(std::strcmp(gguf_get_val_str(meta, key("prism.hadamard.transform")),
                      "normalized-sylvester-walsh-hadamard") == 0 &&
              std::strcmp(gguf_get_val_str(meta, key("prism.hadamard.sign_mode")), "explicit") == 0 &&
              std::strcmp(gguf_get_val_str(meta, key("prism.hadamard.axis")), "input-last-dimension") == 0,
          "unexpected Hadamard transform/sign mode");
    const auto inverse_key = key("prism.hadamard.inverse_weight_names");
    check(gguf_get_arr_n(meta, inverse_key) == 1 &&
              std::strcmp(gguf_get_arr_str(meta, inverse_key, 0), "token_embd.weight") == 0 &&
              gguf_find_tensor(meta, "output.weight") < 0,
          "unexpected inverse embedding/tied head");
    check(gguf_get_val_u32(meta, key("qwen35.ssm.state_size")) == D &&
              gguf_get_val_u32(meta, key("qwen35.ssm.group_count")) == H &&
              gguf_get_val_u32(meta, key("qwen35.ssm.time_step_rank")) == H,
          "unexpected recurrent dimensions");
    const auto widths_key = key("prism.hadamard.sign_widths"), signs_key = key("prism.hadamard.sign_values");
    check(gguf_get_arr_type(meta, widths_key) == GGUF_TYPE_INT32 &&
              gguf_get_arr_type(meta, signs_key) == GGUF_TYPE_INT32,
          "unexpected sign array type");
    const auto *widths = static_cast<const int32_t *>(gguf_get_arr_data(meta, widths_key));
    const auto *values = static_cast<const int32_t *>(gguf_get_arr_data(meta, signs_key));
    check(gguf_get_arr_n(meta, widths_key) == 2 && widths[0] == 2048 && widths[1] == 6144 &&
              gguf_get_arr_n(meta, signs_key) == 8192,
          "unexpected Bonsai2 2B sign widths");
    float forward_error = 0, inverse_error = 0, roundtrip_error = 0;
    size_t offset = 0;
    for (int width : {widths[0], widths[1]}) {
        Vec signs(width), x(width * 3);
        for (int i = 0; i < width; ++i) {
            check(values[offset + i] == -1 || values[offset + i] == 1, "invalid sign");
            signs[i] = values[offset + i];
        }
        offset += width;
        for (int i = 0; i < width * 3; ++i)
            x[i] = std::sin(float(i) * .031f) * .3f;
        std::fill(x.begin() + width, x.begin() + 2 * width, 0.0f);
        x[width + 513] = 1.0f; // basis vector crossing the first 512-value block
        const auto fwd = butterfly(x, signs, false), inv = butterfly(x, signs, true);
        forward_error = std::max(forward_error, error(fwd, dense_transform(x, signs, false)));
        inverse_error = std::max(inverse_error, error(inv, dense_transform(x, signs, true)));
        roundtrip_error = std::max(roundtrip_error, error(x, butterfly(fwd, signs, true)));
    }
    const Vec bias = read_weight(meta, argv[1], "blk.0.ssm_dt.bias"),
              a = read_weight(meta, argv[1], "blk.0.ssm_a");
    gguf_free(meta);
    Vec q(D * H * Tokens), k(q.size()), v(q.size()), alpha(H * Tokens), beta(alpha.size()), state(D * D * H);
    for (size_t i = 0; i < q.size(); ++i) {
        q[i] = std::sin(float(i) * .17f) / std::sqrt(float(D));
        k[i] = std::cos(float(i) * .11f) / std::sqrt(float(D));
        v[i] = std::sin(float(i) * .013f) * .2f;
    }
    const float gate_cases[] = {-40, -2, 0, 4, 25};
    for (int i = 0; i < H * Tokens; ++i) {
        alpha[i] = gate_cases[i % 5] - bias[i % H];
        beta[i] = gate_cases[(i + 2) % 5];
    }
    for (size_t i = 0; i < state.size(); ++i)
        state[i] = std::sin(float(i) * .037f) * .01f;
    const auto raw = gdn(q, k, v, alpha, beta, state, bias, a, true);
    const float raw_error = error(raw, gdn(q, k, v, alpha, beta, state, bias, a, false));
    Vec outputs, carry = state;
    for (int t = 0; t < Tokens; ++t) {
        const auto step = gdn(slice(q, t, D * H), slice(k, t, D * H), slice(v, t, D * H), slice(alpha, t, H),
                              slice(beta, t, H), carry, bias, a, true);
        outputs.insert(outputs.end(), step.begin(), step.begin() + D * H);
        carry.assign(step.begin() + D * H, step.end());
    }
    outputs.insert(outputs.end(), carry.begin(), carry.end());
    const float continuity_error = error(raw, outputs);
    check(forward_error < 2e-5f && inverse_error < 2e-5f && roundtrip_error < 2e-5f && raw_error < 1e-6f &&
              continuity_error < 1e-6f,
          "Bonsai2 semantic comparison failed");
    std::printf("{\"passed\":true,\"hadamard_block\":512,\"sign_widths\":[2048,6144],\"forward_max_abs_"
                "error\":%.9g,\"inverse_max_abs_error\":%.9g,\"roundtrip_max_abs_error\":%.9g,\"raw_gate_max_"
                "abs_error\":%.9g,\"raw_gate_single_step_max_abs_error\":%.9g,\"gate_tensor_layer\":0,"
                "\"synthetic_activations\":true}\n",
                forward_error, inverse_error, roundtrip_error, raw_error, continuity_error);
}
