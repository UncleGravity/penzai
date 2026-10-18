#pragma once
// Test-only adapter to the same Prism CPU kernels used by GGML MUL_MAT.
// No graphs, tensors, heap allocations, or dimension-sized private workspaces.
// GGML kernels retain their fixed arithmetic/SIMD locals and ABI stack; these
// are separate from the runner's modeled memory arenas.
#include "../engine/experimental/bonsai2_bounded.h"
#include "bonsai2_test_fixture.h"

namespace bonsai2_grouped_fixture {
using namespace bonsai2_fixture;
namespace bounded = b2::bounded;

struct GroupedMatmuls {
    // Counters and function pointers only; private activation workspace is zero
    // (excluding the called kernels' fixed arithmetic locals and ABI stack).
    static constexpr size_t private_workspace_bytes = 0;
    const ggml_type_traits_cpu * q8 = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    const ggml_type_traits_cpu * q2 = ggml_get_type_traits_cpu(GGML_TYPE_Q2_0);
    const ggml_type_traits_cpu * fp32 = ggml_get_type_traits_cpu(GGML_TYPE_F32);
    uint64_t calls = 0, q2_calls = 0, f32_calls = 0, quantize_calls = 0;
    uint64_t q2_rows = 0, f32_rows = 0, quantized_elements = 0;
    size_t max_input_bytes = 0, max_output_bytes = 0;
    uint64_t fail_call = 0, nan_call = 0, fail_quantize_call = 0;

    GroupedMatmuls() {
        check(q8 && q8->from_float && q2 && q2->vec_dot && fp32 && fp32->vec_dot &&
              q2->vec_dot_type == GGML_TYPE_Q8_0 && q2->nrows == 1 &&
              fp32->vec_dot_type == GGML_TYPE_F32 && fp32->nrows == 1 &&
              ggml_row_size(GGML_TYPE_Q8_0, 2048) == bounded::q8_row_bytes,
              "unsupported official CPU projection kernel contract");
    }
    bounded::Projections callbacks() { return {this, quantize, projectQ2, projectF32}; }

    static bool quantize(void * user, const float * input, uint32_t elements, void * output) noexcept {
        auto & self = *static_cast<GroupedMatmuls *>(user);
        ++self.quantize_calls;
        if (self.quantize_calls == self.fail_quantize_call) return false;
        if (!input || !output || elements != bounded::group_width) return false;
        for (size_t i = 0; i < elements; ++i)
            if (!std::isfinite(input[i])) return false;
        self.q8->from_float(input, output, elements);
        self.quantized_elements += elements;
        self.max_input_bytes = std::max(self.max_input_bytes, size_t(elements) * sizeof(float));
        self.max_output_bytes = std::max(self.max_output_bytes,
            size_t(elements) / bounded::q8_block_elements * bounded::q8_block_bytes);
        return ggml_validate_row_data(GGML_TYPE_Q8_0, output,
            size_t(elements) / bounded::q8_block_elements * bounded::q8_block_bytes);
    }
    static bool projectQ2(void * user, const b2::Matrix & matrix, const void * input,
                         size_t input_stride_bytes, uint32_t tokens, uint32_t first_row,
                         uint32_t row_count, float * output, size_t output_stride) noexcept {
        auto & self = *static_cast<GroupedMatmuls *>(user);
        ++self.calls; ++self.q2_calls;
        if (self.calls == self.fail_call) return false;
        constexpr size_t weight_row_bytes = 2048 / 64 * 18;
        if (!input || !output || !matrix.data || matrix.format != b2::Format::q2_0_g64 ||
            matrix.input_width != 2048 || tokens == 0 || tokens > 8 ||
            row_count == 0 || first_row > matrix.output_width ||
            row_count > matrix.output_width - first_row ||
            matrix.bytes != size_t(matrix.output_width) * weight_row_bytes ||
            input_stride_bytes < bounded::q8_row_bytes || output_stride < row_count) return false;
        self.q2_rows += row_count;
        self.max_input_bytes = std::max(self.max_input_bytes,
            size_t(tokens - 1) * input_stride_bytes + bounded::q8_row_bytes);
        self.max_output_bytes = std::max(self.max_output_bytes,
            (size_t(tokens - 1) * output_stride + row_count) * sizeof(float));
        // Select output rows, but never split the full2048-column reduction.
        // Each weight row is selected once and applied to all retained tokens.
        for (uint32_t row = 0; row < row_count; ++row)
            for (uint32_t token = 0; token < tokens; ++token) {
                float * destination = output + size_t(token) * output_stride + row;
                self.q2->vec_dot(2048, destination, 0,
                    static_cast<const uint8_t *>(matrix.data) + size_t(first_row + row) * weight_row_bytes, 0,
                    static_cast<const uint8_t *>(input) + size_t(token) * input_stride_bytes, 0, 1);
                if (self.calls == self.nan_call) *destination = std::numeric_limits<float>::quiet_NaN();
            }
        return true;
    }
    static bool projectF32(void * user, const b2::Matrix & matrix, const float * input,
                          size_t input_stride, uint32_t tokens, float * output,
                          size_t output_stride) noexcept {
        auto & self = *static_cast<GroupedMatmuls *>(user);
        ++self.calls; ++self.f32_calls;
        if (self.calls == self.fail_call) return false;
        if (!input || !output || !matrix.data || matrix.format != b2::Format::f32 ||
            matrix.input_width != 2048 || matrix.output_width != 16 ||
            matrix.bytes != size_t(2048 * 16) * sizeof(float) ||
            tokens == 0 || tokens > 8 || input_stride < 2048 || output_stride < 16) return false;
        self.f32_rows += 16;
        self.max_input_bytes = std::max(self.max_input_bytes,
            (size_t(tokens - 1) * input_stride + 2048) * sizeof(float));
        self.max_output_bytes = std::max(self.max_output_bytes,
            (size_t(tokens - 1) * output_stride + 16) * sizeof(float));
        for (uint32_t row = 0; row < 16; ++row)
            for (uint32_t token = 0; token < tokens; ++token) {
                float * destination = output + size_t(token) * output_stride + row;
                self.fp32->vec_dot(2048, destination, 0,
                    static_cast<const float *>(matrix.data) + size_t(row) * 2048, 0,
                    input + size_t(token) * input_stride, 0, 1);
                if (self.calls == self.nan_call) *destination = std::numeric_limits<float>::quiet_NaN();
            }
        return true;
    }
};

// Independent callback qualification; its large oracle buffers exist only in
// test setup, outside bounded execution. Both formats use full GGML graphs as
// the reference, while the runner callbacks above have no private workspace.
static inline void verify_grouped_matmuls(ModelWeights & loaded, Matmuls & reference) {
    const auto weights = loaded.bindings();
    GroupedMatmuls grouped;
    uint64_t checked = 0;
    for (uint32_t tokens : {1u, 8u}) {
        Vec input(size_t(tokens) * 2048);
        for (size_t i = 0; i < input.size(); ++i)
            input[i] = std::sin(float(i) * 0.091f) * 0.37f;
        std::vector<uint8_t> packed(size_t(tokens) * bounded::q8_row_bytes), full(packed.size());
        for (size_t token = 0; token < tokens; ++token) {
            grouped.q8->from_float(input.data() + token * 2048,
                full.data() + token * bounded::q8_row_bytes, 2048);
            for (size_t group = 0; group < 4; ++group)
                check(GroupedMatmuls::quantize(&grouped, input.data() + token * 2048 + group * 512,
                    512, packed.data() + token * bounded::q8_row_bytes + group * 544), "group Q8 packing failed");
        }
        check(packed == full, "grouped Q8 conversion differs from full GGML row");
        for (const auto matrix : {weights.qkv, weights.z, weights.alpha, weights.beta, weights.output}) {
            Vec expected(size_t(tokens) * matrix.output_width);
            const size_t output_stride = matrix.output_width + 16;
            Vec actual(size_t(tokens) * output_stride, -12345.25f);
            check(Matmuls::compute(&reference, matrix, input.data(), tokens, expected.data()),
                  "whole-row GGML projection reference failed");
            if (matrix.format == b2::Format::f32) {
                check(GroupedMatmuls::projectF32(&grouped, matrix, input.data(), 2048, tokens,
                    actual.data(), output_stride), "grouped F32 projection failed");
            } else {
                for (uint32_t first = 0; first < matrix.output_width; first += 512)
                    check(GroupedMatmuls::projectQ2(&grouped, matrix, packed.data(), bounded::q8_row_bytes,
                        tokens, first, 512, actual.data() + first, output_stride), "grouped Q2 projection failed");
            }
            for (size_t token = 0; token < tokens; ++token) {
                check(std::memcmp(actual.data() + token * output_stride,
                    expected.data() + token * matrix.output_width, size_t(matrix.output_width) * sizeof(float)) == 0,
                    "grouped projection differs from whole GGML matmul");
                for (size_t i = matrix.output_width; i < output_stride; ++i)
                    check(actual[token * output_stride + i] == -12345.25f, "grouped projection wrote stride padding");
            }
            checked += expected.size();
        }
    }
    std::printf("{\"layer\":%u,\"grouped_projection_values\":%llu,\"whole_ggml_bit_exact\":true,"
                "\"grouped_q8_bytes_exact\":true,\"callback_private_workspace_bytes\":0}\n",
                loaded.layer, (unsigned long long)checked);
}
} // namespace bonsai2_grouped_fixture
