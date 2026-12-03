// SPDX-License-Identifier: Apache-2.0
// Loads libggml-penzai via ggml_backend_load() against stock upstream llama.cpp v1.1.0
// and executes GGML_OP_MUL_MAT graphs across Q1_0, Q2_0, Q4_0, and Q8_0 on live Verilator RTL!
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "ggml-backend.h"
#include "ggml.h"
#include "penzai/types.hpp"

using namespace penzai;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                        \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);           \
            ++g_failures;                                                                  \
        }                                                                                  \
    } while (0)

void fill_gguf_weights(ggml_type type, std::vector<uint8_t>& raw, std::vector<float>& fp32_ref,
                       uint32_t n_out, uint32_t k_in) {
    fp32_ref.assign(static_cast<size_t>(n_out) * k_in, 0.0f);
    if (type == GGML_TYPE_Q8_0) {
        const uint32_t nb = k_in / 32u;
        raw.assign(static_cast<size_t>(n_out) * nb * 34u, 0u);
        for (uint32_t r = 0; r < n_out; ++r) {
            for (uint32_t b = 0; b < nb; ++b) {
                const size_t off = (static_cast<size_t>(r) * nb + b) * 34u;
                const uint16_t d_bits = f32_to_f16_bits(0.0625f + 0.01f * static_cast<float>(r % 4));
                const float d = f16_bits_to_f32(d_bits);
                raw[off] = static_cast<uint8_t>(d_bits & 0xFFu);
                raw[off + 1] = static_cast<uint8_t>(d_bits >> 8u);
                for (uint32_t i = 0; i < 32u; ++i) {
                    const int8_t q = static_cast<int8_t>(((r * 13 + b * 7 + i * 5) % 41) - 20);
                    raw[off + 2 + i] = static_cast<uint8_t>(q);
                    fp32_ref[r * k_in + b * 32u + i] = static_cast<float>(q) * d;
                }
            }
        }
    } else if (type == GGML_TYPE_Q4_0) {
        const uint32_t nb = k_in / 32u;
        raw.assign(static_cast<size_t>(n_out) * nb * 18u, 0u);
        for (uint32_t r = 0; r < n_out; ++r) {
            for (uint32_t b = 0; b < nb; ++b) {
                const size_t off = (static_cast<size_t>(r) * nb + b) * 18u;
                const uint16_t d_bits = f32_to_f16_bits(0.125f);
                const float d = f16_bits_to_f32(d_bits);
                raw[off] = static_cast<uint8_t>(d_bits & 0xFFu);
                raw[off + 1] = static_cast<uint8_t>(d_bits >> 8u);
                for (uint32_t i = 0; i < 16u; ++i) {
                    const uint8_t lo = static_cast<uint8_t>((r + b + i * 3) & 0xFu);
                    const uint8_t hi = static_cast<uint8_t>((r + b + i * 5 + 1) & 0xFu);
                    raw[off + 2 + i] = static_cast<uint8_t>(lo | (hi << 4u));
                    fp32_ref[r * k_in + b * 32u + i] = static_cast<float>(static_cast<int>(lo) - 8) * d;
                    fp32_ref[r * k_in + b * 32u + 16u + i] = static_cast<float>(static_cast<int>(hi) - 8) * d;
                }
            }
        }
    } else if (type == GGML_TYPE_Q2_0) {
        const uint32_t nb = k_in / 64u;
        raw.assign(static_cast<size_t>(n_out) * nb * 18u, 0u);
        for (uint32_t r = 0; r < n_out; ++r) {
            for (uint32_t b = 0; b < nb; ++b) {
                const size_t off = (static_cast<size_t>(r) * nb + b) * 18u;
                const uint16_t d_bits = f32_to_f16_bits(0.25f);
                const float d = f16_bits_to_f32(d_bits);
                raw[off] = static_cast<uint8_t>(d_bits & 0xFFu);
                raw[off + 1] = static_cast<uint8_t>(d_bits >> 8u);
                for (uint32_t j = 0; j < 16u; ++j) {
                    uint8_t packed = 0u;
                    for (uint32_t s = 0; s < 4u; ++s) {
                        const uint32_t k = b * 64u + j * 4u + s;
                        const uint8_t code = static_cast<uint8_t>((r + k) % 3u);  // 0=-1, 1=0, 2=+1
                        packed |= static_cast<uint8_t>(code << (2u * s));
                        fp32_ref[r * k_in + k] = static_cast<float>(static_cast<int>(code) - 1) * d;
                    }
                    raw[off + 2 + j] = packed;
                }
            }
        }
    } else if (type == GGML_TYPE_Q1_0) {
        const uint32_t nb = k_in / 128u;
        raw.assign(static_cast<size_t>(n_out) * nb * 18u, 0u);
        for (uint32_t r = 0; r < n_out; ++r) {
            for (uint32_t b = 0; b < nb; ++b) {
                const size_t off = (static_cast<size_t>(r) * nb + b) * 18u;
                const uint16_t d_bits = f32_to_f16_bits(0.5f);
                const float d = f16_bits_to_f32(d_bits);
                raw[off] = static_cast<uint8_t>(d_bits & 0xFFu);
                raw[off + 1] = static_cast<uint8_t>(d_bits >> 8u);
                for (uint32_t j = 0; j < 16u; ++j) {
                    uint8_t packed = 0u;
                    for (uint32_t s = 0; s < 8u; ++s) {
                        const uint32_t k = b * 128u + j * 8u + s;
                        const bool pos = (((r * 17u + k * 31u + 7u) ^ (k >> 2u)) & 1u) != 0u;
                        if (pos) packed |= static_cast<uint8_t>(1u << s);
                        fp32_ref[r * k_in + k] = (pos ? 1.0f : -1.0f) * d;
                    }
                    raw[off + 2 + j] = packed;
                }
            }
        }
    }
}

void run_mul_mat_case(ggml_backend_dev_t dev, ggml_backend_t backend, ggml_type wtype,
                      uint32_t m, uint32_t n_out, uint32_t k_in, const char* label) {
    ggml_init_params params{};
    params.mem_size = 4ULL * 1024ULL * 1024ULL;
    params.mem_buffer = nullptr;
    params.no_alloc = true;
    ggml_context* ctx = ggml_init(params);
    CHECK(ctx != nullptr);

    ggml_tensor* w = ggml_new_tensor_2d(ctx, wtype, k_in, n_out);
    ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k_in, m);
    ggml_tensor* y = ggml_mul_mat(ctx, w, x);
    CHECK(ggml_backend_dev_supports_op(dev, y));

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    CHECK(buf != nullptr);

    std::vector<uint8_t> w_raw;
    std::vector<float> w_ref;
    fill_gguf_weights(wtype, w_raw, w_ref, n_out, k_in);
    CHECK(w_raw.size() == ggml_nbytes(w));
    ggml_backend_tensor_set(w, w_raw.data(), 0, w_raw.size());

    std::vector<float> x_data(static_cast<size_t>(m) * k_in);
    for (size_t i = 0; i < x_data.size(); ++i) {
        x_data[i] = std::cos(static_cast<float>(i) * 0.053f);
    }
    ggml_backend_tensor_set(x, x_data.data(), 0, x_data.size() * sizeof(float));

    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

    std::vector<float> y_out(static_cast<size_t>(m) * n_out, 0.0f);
    ggml_backend_tensor_get(y, y_out.data(), 0, y_out.size() * sizeof(float));

    double dot = 0.0, hw_sq = 0.0, gold_sq = 0.0;
    for (uint32_t row = 0; row < m; ++row) {
        for (uint32_t col = 0; col < n_out; ++col) {
            double acc = 0.0;
            for (uint32_t k = 0; k < k_in; ++k) {
                acc += static_cast<double>(x_data[row * k_in + k]) *
                       static_cast<double>(w_ref[col * k_in + k]);
            }
            const double h = static_cast<double>(y_out[row * n_out + col]);
            dot += h * acc;
            hw_sq += h * h;
            gold_sq += acc * acc;
        }
    }
    const double cosine = dot / (std::sqrt(hw_sq * gold_sq) + 1e-12);
    CHECK(cosine > 0.999);
    std::printf("  [ggml %s] (%ux%ux%u) cosine=%.6f OK\n", label, m, n_out, k_in, cosine);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

}  // namespace

int main() {
    ggml_backend_reg_t reg = ggml_backend_load(PENZAI_PLUGIN_PATH);
    CHECK(reg != nullptr);
    if (reg == nullptr) {
        std::fprintf(stderr, "ERROR: ggml_backend_load(%s) failed\n", PENZAI_PLUGIN_PATH);
        return 1;
    }

    CHECK(ggml_backend_reg_dev_count(reg) == 1);
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
    CHECK(dev != nullptr);
    std::printf("Loaded zero-patch ggml plugin: %s (%s)\n",
                ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));

    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    CHECK(backend != nullptr);
    if (backend != nullptr) {
        run_mul_mat_case(dev, backend, GGML_TYPE_Q1_0, 2, 32, 128, "Q1_0");
        run_mul_mat_case(dev, backend, GGML_TYPE_Q2_0, 2, 32, 128, "Q2_0");
        run_mul_mat_case(dev, backend, GGML_TYPE_Q4_0, 2, 32, 128, "Q4_0");
        run_mul_mat_case(dev, backend, GGML_TYPE_Q8_0, 2, 32, 128, "Q8_0");
        ggml_backend_free(backend);
    }

    if (g_failures == 0) {
        std::printf("PASS test_ggml_plugin (zero-patch llama.cpp v1.1.0 dlopen + Q1/Q2/Q4/Q8 RTL)\n");
        return 0;
    }
    std::fprintf(stderr, "FAIL test_ggml_plugin: %d failures\n", g_failures);
    return 1;
}
