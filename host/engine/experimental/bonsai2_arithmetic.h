#pragma once

#include "bonsai2_block.h"

#include <algorithm>
#include <cmath>

// Shared scalar arithmetic for the full-workspace oracle and bounded schedule.
// No hidden arrays or allocation; rounding order matches the pinned CPU graph.
namespace penzai::experimental::bonsai2::arithmetic {

inline void rms(const float * input, const float * weights, float * output,
                size_t width, float epsilon) noexcept {
    double sum = 0;
    for (size_t i = 0; i < width; ++i) sum += double(input[i] * input[i]);
    const float mean = float(sum / double(width));
    const float scale = 1.0f / std::sqrt(mean + epsilon);
    for (size_t i = 0; i < width; ++i) output[i] = (input[i] * scale) * weights[i];
}
inline void rotateBlock(const float * input, float * output, const float * signs) noexcept {
    const float scale = 1.0f / std::sqrt(float(hadamard_block));
    for (size_t i = 0; i < hadamard_block; ++i) output[i] = (input[i] * signs[i]) * scale;
    for (size_t stride = 1; stride < hadamard_block; stride *= 2)
        for (size_t block = 0; block < hadamard_block; block += 2 * stride)
            for (size_t i = 0; i < stride; ++i) {
                const size_t a = block + i, b = a + stride;
                const float x = output[a], y = output[b];
                output[a] = x + y;
                output[b] = x - y;
            }
}
inline float silu(float value) noexcept { return value / (1.0f + std::exp(-value)); }
inline float convolve(float current, float * history, const float * weight) noexcept {
    float sum = 0;
    for (size_t j = 0; j < 3; ++j) sum += history[j] * weight[j];
    sum += current * weight[3];
    history[0] = history[1]; history[1] = history[2]; history[2] = current;
    return sum;
}
inline void l2(float * row, float epsilon) noexcept {
    double sum = 0;
    for (size_t i = 0; i < head_width; ++i) sum += double(row[i] * row[i]);
    const float scale = 1.0f / std::max(std::sqrt(float(sum)), epsilon);
    for (size_t i = 0; i < head_width; ++i) row[i] *= scale;
}
inline float alpha(float value, float bias, float a) noexcept {
    const float x = value + bias;
    return a * (x > 20.0f ? x : std::log(1.0f + std::exp(x)));
}
inline float beta(float value) noexcept { return 1.0f / (1.0f + std::exp(-value)); }
inline float recurrentRow(float * row, const float * q, const float * k,
                          float value, float decay, float update, float scale) noexcept {
    float prediction = 0;
    for (size_t key = 0; key < head_width; ++key) {
        row[key] *= decay;
        prediction += row[key] * k[key];
    }
    const float delta = (value - prediction) * update;
    float answer = 0;
    for (size_t key = 0; key < head_width; ++key) {
        row[key] += delta * k[key];
        answer += row[key] * q[key];
    }
    return answer * scale;
}

} // namespace penzai::experimental::bonsai2::arithmetic
