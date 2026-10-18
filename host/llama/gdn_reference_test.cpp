#include "ggml-cpu.h"
#include "ggml.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// Independent, deliberately simple streaming recurrence. Actual Bonsai2 2B
// dimensions: 128 state lanes, 16 heads, one sequence, scalar decay, K=1.
constexpr int D = 128, H = 16, T = 8;
using Vec = std::vector<float>;
static void require(bool ok) {
    if (!ok) {
        std::fputs("Gated Delta Net reference check failed\n", stderr);
        std::abort();
    }
}
struct Result {
    Vec output, state;
};
Result reference(const Vec &q, const Vec &k, const Vec &v, const Vec &g, const Vec &beta, Vec state, int n) {
    Vec output(D * H * n);
    for (int t = 0; t < n; ++t)
        for (int h = 0; h < H; ++h) {
            const int a = (t * H + h) * D, s = h * D * D;
            const float decay = std::exp(g[t * H + h]);
            for (int j = 0; j < D; ++j) {
                float prediction = 0;
                for (int i = 0; i < D; ++i) {
                    state[s + j * D + i] *= decay;
                    prediction += state[s + j * D + i] * k[a + i];
                }
                const float delta = (v[a + j] - prediction) * beta[t * H + h];
                float value = 0;
                for (int i = 0; i < D; ++i) {
                    state[s + j * D + i] += delta * k[a + i];
                    value += state[s + j * D + i] * q[a + i];
                }
                output[a + j] = value / std::sqrt(float(D));
            }
        }
    return {output, state};
}
Result ggml_run(const Vec &q, const Vec &k, const Vec &v, const Vec &g, const Vec &beta, const Vec &state,
                int n) {
    ggml_init_params params = {16 * 1024 * 1024, nullptr, false};
    auto *ctx = ggml_init(params);
    require(ctx);
    auto tensor = [&](const Vec &x, int d, int heads, int tokens) {
        auto *t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, heads, tokens, 1);
        std::memcpy(t->data, x.data(), x.size() * 4);
        return t;
    };
    auto *qt = tensor(q, D, H, n);
    auto *kt = tensor(k, D, H, n);
    auto *vt = tensor(v, D, H, n);
    auto *gt = tensor(g, 1, H, n);
    auto *bt = tensor(beta, 1, H, n);
    auto *st = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, D, H, 1);
    std::memcpy(st->data, state.data(), state.size() * 4);
    auto *out = ggml_gated_delta_net(ctx, qt, kt, vt, gt, bt, st, 1);
    auto *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    require(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS);
    auto *p = static_cast<float *>(out->data);
    Result r{Vec(p, p + D * H * n), Vec(p + D * H * n, p + D * H * n + D * D * H)};
    ggml_free(ctx);
    return r;
}
float error(const Vec &a, const Vec &b) {
    require(a.size() == b.size());
    float e = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        require(std::isfinite(a[i]) && std::isfinite(b[i]));
        e = std::max(e, std::abs(a[i] - b[i]));
    }
    return e;
}
Vec slice(const Vec &v, int offset, int count, int width) {
    return Vec(v.begin() + offset * width, v.begin() + (offset + count) * width);
}
int main() {
    ggml_cpu_init();
    Vec q(D * H * T), k(q.size()), v(q.size()), g(H * T), beta(g.size()), initial(D * D * H);
    for (size_t i = 0; i < q.size(); ++i) {
        q[i] = std::sin(float(i) * .17f) / std::sqrt(float(D));
        k[i] = std::cos(float(i) * .11f) / std::sqrt(float(D));
        v[i] = std::sin(float(i) * .013f) * .2f;
    }
    for (size_t i = 0; i < g.size(); ++i) {
        g[i] = -.01f - float(i % 7) * .03f;
        beta[i] = .2f + float(i % 5) * .1f;
    }
    for (size_t i = 0; i < initial.size(); ++i)
        initial[i] = std::sin(float(i) * .037f) * .01f;
    const auto ref = reference(q, k, v, g, beta, initial, T), full = ggml_run(q, k, v, g, beta, initial, T);
    Vec step_outputs, step_state = initial;
    for (int t = 0; t < T; ++t) {
        auto r = ggml_run(slice(q, t, 1, D * H), slice(k, t, 1, D * H), slice(v, t, 1, D * H),
                          slice(g, t, 1, H), slice(beta, t, 1, H), step_state, 1);
        step_state = r.state;
        step_outputs.insert(step_outputs.end(), r.output.begin(), r.output.end());
    }
    auto first = ggml_run(slice(q, 0, 3, D * H), slice(k, 0, 3, D * H), slice(v, 0, 3, D * H),
                          slice(g, 0, 3, H), slice(beta, 0, 3, H), initial, 3);
    auto last = ggml_run(slice(q, 3, 5, D * H), slice(k, 3, 5, D * H), slice(v, 3, 5, D * H),
                         slice(g, 3, 5, H), slice(beta, 3, 5, H), first.state, 5);
    Vec chunk_outputs = first.output;
    chunk_outputs.insert(chunk_outputs.end(), last.output.begin(), last.output.end());
    const float output_error = error(ref.output, full.output), state_error = error(ref.state, full.state);
    const float step_error = std::max(error(step_outputs, full.output), error(step_state, full.state));
    const float chunk_error = std::max(error(chunk_outputs, full.output), error(last.state, full.state));
    require(output_error < 1e-6f && state_error < 1e-6f && step_error < 1e-6f && chunk_error < 1e-6f);
    std::printf(
        "{\"primitive\":\"GATED_DELTA_NET\",\"dimensions\":[128,16,8,1],\"initial_state\":\"nonzero\","
        "\"output_max_abs_error\":%.9g,\"state_max_abs_error\":%.9g,\"eight_single_steps_max_abs_error\":%."
        "9g,\"split_3_plus_5_max_abs_error\":%.9g,\"tolerance\":1e-6,\"passed\":true}\n",
        output_error, state_error, step_error, chunk_error);
}
