#include "bonsai2_bounded.h"
#include "bonsai2_arithmetic.h"
#include "bonsai2_packed.h"
#include "bonsai2_precision.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace penzai::experimental::bonsai2::bounded {
namespace {

constexpr WorkspaceLayout layout{
    {0, 65536}, {65536, 8192},
    {0, 49152}, {49152, 16384}, {65536, 16384}, {81920, 8192}, {90112, 4160},
    {94272, 512}, {94784, 512}, {95296, 512}, {95808, 2048}, {97856, 128},
    {65536, 18432}, {97984, 16},
};
static_assert(layout.convolution_kernel.offset + layout.convolution_kernel.bytes <= query_bytes);
static_assert(group_width == hadamard_block);
static_assert(q8_buffer_bytes == 17408);

struct Range { uintptr_t first = 0, last = 0; };
bool range(const void * data, size_t bytes, size_t alignment, Range & output) noexcept {
    const auto first = reinterpret_cast<uintptr_t>(data);
    if (!data || bytes == 0 || first % alignment || bytes > UINTPTR_MAX - first) return false;
    output = {first, first + bytes};
    return true;
}
bool overlap(Range a, Range b) noexcept { return a.first < b.last && b.first < a.last; }
bool external(uint64_t base, size_t bytes) noexcept {
    constexpr uint64_t limit = uint64_t(1) << 40;
    return !(base & 15) && base < limit && bytes > 0 && bytes <= limit - base;
}
bool externalOverlap(uint64_t a, size_t an, uint64_t b, size_t bn) noexcept {
    return a < b + bn && b < a + an;
}
bool finite(const float * data, size_t count) noexcept {
    for (size_t i = 0; i < count; ++i) if (!std::isfinite(data[i])) return false;
    return true;
}
bool same(Binding a, Binding b) noexcept { return a.data == b.data && a.bytes == b.bytes; }
Binding binding(ConstFloats value) noexcept { return {value.data, value.count * sizeof(float)}; }
std::array<Binding, 11> weightBindings(const Weights & w) noexcept {
    return {{binding(w.input_norm), binding(w.output_norm), binding(w.conv_kernel), binding(w.dt_bias),
        binding(w.decay_a), binding(w.signs2048), {w.qkv.data, w.qkv.bytes}, {w.z.data, w.z.bytes},
        {w.alpha.data, w.alpha.bytes}, {w.beta.data, w.beta.bytes}, {w.output.data, w.output.bytes}}};
}
float * floats(const Request & request, Slice view) noexcept {
    return reinterpret_cast<float *>(static_cast<unsigned char *>(request.query.data) + view.offset);
}
unsigned char * bytes(const Request & request, Slice view) noexcept {
    return static_cast<unsigned char *>(request.query.data) + view.offset;
}

Status validate(const Request & request, const Weights & weights, const Context & context,
                Projections projections, Transfers transfers) noexcept {
    const State & state = context.state;
    if (request.tokens == 0 || request.tokens > max_tokens) return Status::invalid_count;
    if (request.token_tile != 1 && request.token_tile != 4 && request.token_tile != 8)
        return Status::invalid_options;
    if (!state.initialized) return Status::uninitialized_state;
    if (state.poisoned) return Status::poisoned_state;
    if (state.storage != StateStorage::packed || state.storage_binding != StateStorage::packed)
        return Status::changed_binding;
    if (state.precision != context.precision_binding) return Status::changed_precision;
    const size_t required = packedStateSize(state.precision);
    if (required == 0) return Status::invalid_options;
    if (request.first_position != state.next_position || request.tokens > UINT32_MAX - request.first_position)
        return Status::invalid_position;
    if (!projections.quantize || !projections.q2 || !projections.f32 || !transfers.copy)
        return Status::invalid_options;
    if (weights.epsilon != 1.0e-6f) return Status::invalid_weights;

    // Entire capacities participate, including inactive token slots and unused
    // packed backing capacity. History itself is read only through transfers.
    std::array<Range, 7> mutable_ranges;
    if (request.residual.count != residual_elements ||
        !range(request.residual.data, residual_elements * sizeof(float), 16, mutable_ranges[0]) ||
        request.query.size != query_bytes || !range(request.query.data, query_bytes, 16, mutable_ranges[1]) ||
        request.packed_input.size != q8_buffer_bytes ||
        !range(request.packed_input.data, q8_buffer_bytes, 16, mutable_ranges[2]) ||
        request.packed_output.size != q8_buffer_bytes ||
        !range(request.packed_output.data, q8_buffer_bytes, 16, mutable_ranges[3]) ||
        state.convolution.count != conv_state_elements ||
        !range(state.convolution.data, conv_state_elements * sizeof(float), 16, mutable_ranges[4]) ||
        state.packed_recurrent.size < required ||
        !range(state.packed_recurrent.data, state.packed_recurrent.size, 16, mutable_ranges[5]) ||
        state.recurrent.data || state.recurrent.count ||
        !range(&context, sizeof(context), alignof(Context), mutable_ranges[6])) return Status::invalid_buffer;
    if (!same(state.conv_binding, {state.convolution.data, conv_state_elements * sizeof(float)}) ||
        !same(state.recurrent_binding, {state.packed_recurrent.data, state.packed_recurrent.size}) ||
        state.packed_address != state.packed_address_binding ||
        context.convolution_address != context.convolution_address_binding) return Status::changed_binding;
    if (!external(context.convolution_address, conv_state_elements * sizeof(float)) ||
        !external(state.packed_address, state.packed_recurrent.size) ||
        externalOverlap(context.convolution_address, conv_state_elements * sizeof(float),
                        state.packed_address, state.packed_recurrent.size)) return Status::invalid_buffer;
    for (size_t i = 0; i < mutable_ranges.size(); ++i)
        for (size_t j = 0; j < i; ++j)
            if (overlap(mutable_ranges[i], mutable_ranges[j])) return Status::overlapping_buffers;

    std::array<Range, 13> immutable;
    const ConstFloats vectors[] = {weights.input_norm, weights.output_norm, weights.conv_kernel,
        weights.dt_bias, weights.decay_a, weights.signs2048};
    constexpr size_t counts[] = {hidden, head_width, conv_channels * conv_kernel_size, heads, heads, hidden};
    for (size_t i = 0; i < 6; ++i)
        if (vectors[i].count != counts[i] ||
            !range(vectors[i].data, counts[i] * sizeof(float), alignof(float), immutable[i]))
            return Status::invalid_weights;
    const Matrix * matrices[] = {&weights.qkv, &weights.z, &weights.alpha, &weights.beta, &weights.output};
    constexpr uint32_t widths[] = {conv_channels, hidden, heads, heads, hidden};
    for (size_t i = 0; i < 5; ++i) {
        const Matrix & m = *matrices[i];
        const bool f32 = i == 2 || i == 3;
        const size_t expected = size_t(widths[i]) * hidden * (f32 ? 4 : 18) / (f32 ? 1 : 64);
        if (m.format != (f32 ? Format::f32 : Format::q2_0_g64) || m.input_width != hidden ||
            m.output_width != widths[i] || m.bytes != expected ||
            !range(m.data, m.bytes, f32 ? alignof(float) : alignof(uint16_t), immutable[6 + i]))
            return Status::invalid_weights;
    }
    if (!range(&weights, sizeof(weights), alignof(Weights), immutable[11]) ||
        !range(&request, sizeof(request), alignof(Request), immutable[12])) return Status::invalid_buffer;
    for (Range source : immutable)
        for (Range destination : mutable_ranges)
            if (overlap(source, destination)) return Status::overlapping_buffers;
    if (state.weights_bound) {
        const auto bindings = weightBindings(weights);
        for (size_t i = 0; i < bindings.size(); ++i)
            if (!same(state.weight_bindings[i], bindings[i])) return Status::changed_binding;
    }
    for (ConstFloats vector : vectors)
        if (!finite(vector.data, vector.count)) return Status::invalid_weights;
    for (size_t i = 0; i < hidden; ++i)
        if (weights.signs2048.data[i] != -1.0f && weights.signs2048.data[i] != 1.0f)
            return Status::invalid_weights;
    if (!finite(request.residual.data, size_t(request.tokens) * hidden)) return Status::nonfinite_value;
    return Status::ok;
}

bool observe(Observer observer, Stage stage, uint32_t operand, const float * data,
             uint32_t tokens, uint32_t first_channel, uint32_t channels, size_t stride) noexcept {
    for (uint32_t t = 0; t < tokens; ++t)
        if (!finite(data + size_t(t) * stride, channels)) return false;
    if (observer.after)
        observer.after(observer.user, {stage, operand, data, tokens, first_channel, channels, stride});
    return true;
}
bool observePlanes(Observer observer, Stage stage, const float * data, uint32_t tokens,
                   uint32_t first_channel) noexcept {
    for (uint32_t plane = 0; plane < 3; ++plane)
        if (!observe(observer, stage, 0, data + plane * group_width, tokens,
                     plane * hidden + first_channel, group_width, 3 * group_width)) return false;
    return true;
}
Status transfer(Context & context, Transfers transfers, Region region, TransferDirection direction,
                size_t state_offset, unsigned char * staging, size_t tile_offset, size_t count) noexcept {
    State & state = context.state;
    const bool convolution = region == Region::convolution;
    auto * backing = convolution ? reinterpret_cast<unsigned char *>(state.convolution.data) :
        static_cast<unsigned char *>(state.packed_recurrent.data);
    const uint64_t base = convolution ? context.convolution_address : state.packed_address;
    TransferTraffic & traffic = convolution ? context.last.convolution : context.last.recurrent;
    for (size_t offset = 0; offset < count;) {
        const uint64_t address = base + state_offset + offset;
        const size_t length = std::min({count - offset, size_t(4096), size_t(4096 - (address & 4095))});
        const bool load = direction == TransferDirection::load;
        const TransferDescriptor descriptor{direction, address, state_offset + offset, tile_offset + offset, length,
            load ? backing + state_offset + offset : staging + tile_offset + offset,
            load ? staging + tile_offset + offset : backing + state_offset + offset};
        ++traffic.attempted_descriptors;
        if (!convolution) state.last_transfers = traffic;
        const size_t copied = transfers.copy(transfers.user, region, descriptor);
        if (copied > length) return Status::transfer_failed;
        if (load) traffic.read_bytes += copied;
        else traffic.write_bytes += copied;
        if (copied == length) ++traffic.completed_descriptors;
        if (!convolution) state.last_transfers = traffic;
        if (copied != length) return Status::transfer_failed;
        offset += length;
    }
    return Status::ok;
}

Status convolution(const Request & request, const Weights & weights, Context & context,
                   Transfers transfers, Observer observer, uint32_t first_channel) noexcept {
    float * qkv = floats(request, layout.qkv);
    float * history = floats(request, layout.convolution_history);
    float * kernel = floats(request, layout.convolution_kernel);
    constexpr size_t plane_history_bytes = group_width * 3 * sizeof(float);
    for (uint32_t plane = 0; plane < 3; ++plane) {
        const size_t global_channel = plane * hidden + first_channel;
        const Status status = transfer(context, transfers, Region::convolution, TransferDirection::load,
            global_channel * 3 * sizeof(float), reinterpret_cast<unsigned char *>(history),
            plane * plane_history_bytes, plane_history_bytes);
        if (status != Status::ok) return status;
    }
    if (!finite(history, 3 * group_width * 3)) return Status::nonfinite_value;
    for (uint32_t plane = 0; plane < 3; ++plane)
        for (uint32_t channel = 0; channel < group_width; ++channel) {
            const size_t global_channel = plane * hidden + first_channel + channel;
            std::copy_n(weights.conv_kernel.data + global_channel * 4, 4, kernel);
            float * previous = history + (plane * group_width + channel) * 3;
            for (uint32_t t = 0; t < request.tokens; ++t) {
                float & value = qkv[size_t(t) * 3 * group_width + plane * group_width + channel];
                value = arithmetic::convolve(value, previous, kernel);
            }
        }
    if (!observePlanes(observer, Stage::convolution, qkv, request.tokens, first_channel))
        return Status::nonfinite_value;
    for (uint32_t plane = 0; plane < 3; ++plane) {
        const size_t global_channel = plane * hidden + first_channel;
        if (!observe(observer, Stage::convolution, 1, history + plane * group_width * 3, 1,
                     uint32_t(global_channel * 3), group_width * 3, group_width * 3))
            return Status::nonfinite_value;
        const Status status = transfer(context, transfers, Region::convolution, TransferDirection::store,
            global_channel * 3 * sizeof(float), reinterpret_cast<unsigned char *>(history),
            plane * plane_history_bytes, plane_history_bytes);
        if (status != Status::ok) return status;
    }
    return Status::ok;
}

Status recurrent(const Request & request, Context & context, Transfers transfers,
                 Observer observer, uint32_t first_head) noexcept {
    const StatePrecision precision = context.state.precision;
    const size_t row_bytes = stateRowStorageBytes(precision), tile_bytes = value_rows * row_bytes;
    const float scale = 1.0f / std::sqrt(float(head_width));
    const float * qkv = floats(request, layout.qkv);
    const float * alpha = floats(request, layout.alpha), * beta = floats(request, layout.beta);
    float * attention = floats(request, layout.attention), * tile = floats(request, layout.state_tile);
    unsigned char * staging = bytes(request, layout.packed_staging);
    for (uint32_t first = 0; first < request.tokens; first += request.token_tile) {
        const uint32_t end = std::min(request.tokens, first + request.token_tile);
        for (uint32_t h = 0; h < group_heads; ++h)
            for (uint32_t first_value = 0; first_value < head_width; first_value += value_rows) {
                const size_t state_offset = ((first_head + h) * head_width + first_value) * row_bytes;
                Status status = transfer(context, transfers, Region::recurrent, TransferDirection::load,
                    state_offset, staging, 0, tile_bytes);
                if (status != Status::ok) return status;
                for (uint32_t value = 0; value < value_rows; ++value)
                    if (!decodePackedRow(staging + value * row_bytes, tile + value * head_width, precision))
                        return Status::invalid_packed_data;
                for (uint32_t t = first; t < end; ++t) {
                    const float * q = qkv + size_t(t) * 3 * group_width + h * head_width;
                    const float * k = q + group_width, * v = k + group_width;
                    const float decay = std::exp(alpha[size_t(t) * heads + first_head + h]);
                    const float update = beta[size_t(t) * heads + first_head + h];
                    for (uint32_t value = 0; value < value_rows; ++value) {
                        float * row = tile + value * head_width;
                        attention[size_t(t) * group_width + h * head_width + first_value + value] =
                            arithmetic::recurrentRow(row, q, k, v[first_value + value], decay, update, scale);
                        uint32_t zeroed = 0;
                        void * encoded = staging + value * row_bytes;
                        if (!encodePackedRow(row, encoded, precision, &zeroed)) return Status::nonfinite_value;
                        if (!decodePackedRow(encoded, row, precision)) return Status::invalid_packed_data;
                        ++context.last.rounded_rows;
                        context.last.rounded_nonzero_to_zero += zeroed;
                    }
                }
                // Preserve the last token's encoded scale/codes at tile flush.
                status = transfer(context, transfers, Region::recurrent, TransferDirection::store,
                    state_offset, staging, 0, tile_bytes);
                if (status != Status::ok) return status;
            }
    }
    if (!observe(observer, Stage::recurrent, 0, attention, request.tokens,
                 first_head * head_width, group_width, group_width)) return Status::nonfinite_value;
    return Status::ok;
}

} // namespace

WorkspaceLayout workspaceLayout() noexcept { return layout; }

Status reset(Context & context, Floats convolution_buffer, Bytes recurrent_buffer,
             StatePrecision precision, uint64_t convolution_base, uint64_t recurrent_base) noexcept {
    const size_t required = packedStateSize(precision);
    if (required == 0) return Status::invalid_options;
    Range conv, recurrent_range, metadata;
    if (convolution_buffer.count != conv_state_elements ||
        !range(convolution_buffer.data, conv_state_elements * sizeof(float), 16, conv) ||
        recurrent_buffer.size < required || !range(recurrent_buffer.data, recurrent_buffer.size, 16, recurrent_range) ||
        !range(&context, sizeof(context), alignof(Context), metadata) ||
        !external(convolution_base, conv_state_elements * sizeof(float)) ||
        !external(recurrent_base, recurrent_buffer.size) ||
        externalOverlap(convolution_base, conv_state_elements * sizeof(float), recurrent_base, recurrent_buffer.size))
        return Status::invalid_buffer;
    if (overlap(conv, recurrent_range) || overlap(conv, metadata) || overlap(recurrent_range, metadata))
        return Status::overlapping_buffers;
    const Status status = resetPacked(context.state, convolution_buffer, recurrent_buffer, precision, recurrent_base);
    if (status != Status::ok) return status;
    context.precision_binding = precision;
    context.convolution_address = convolution_base;
    context.convolution_address_binding = convolution_base;
    context.last = {};
    return Status::ok;
}

Status execute(const Request & request, const Weights & weights, Context & context,
               Projections projections, Transfers transfers, Observer observer) noexcept {
    const Status valid = validate(request, weights, context, projections, transfers);
    if (valid != Status::ok) return valid;
    State & state = context.state;
    state.poisoned = true;
    state.weights_bound = true;
    state.weight_bindings = weightBindings(weights);
    context.last = {};
    state.last_transfers = {};
    float * normalized = floats(request, layout.normalized);
    float * input_gamma = floats(request, layout.input_norm_weights);
    float * alpha = floats(request, layout.alpha), * beta = floats(request, layout.beta);
    float * output_gamma = floats(request, layout.output_norm);
    float * signs = floats(request, layout.signs), * gate_weights = floats(request, layout.gate_weights);
    std::copy_n(weights.input_norm.data, hidden, input_gamma);
    std::copy_n(weights.output_norm.data, head_width, output_gamma);
    std::copy_n(weights.dt_bias.data, heads, gate_weights);
    std::copy_n(weights.decay_a.data, heads, gate_weights + heads);
    for (uint32_t t = 0; t < request.tokens; ++t)
        arithmetic::rms(request.residual.data + size_t(t) * hidden, input_gamma,
                        normalized + size_t(t) * hidden, hidden, weights.epsilon);
    if (!observe(observer, Stage::input_norm, 0, normalized, request.tokens, 0, hidden, hidden))
        return Status::nonfinite_value;
    ++context.last.f32_calls;
    if (!projections.f32(projections.user, weights.alpha, normalized, hidden, request.tokens, alpha, heads))
        return Status::matmul_failed;
    if (!observe(observer, Stage::alpha_projection, 0, alpha, request.tokens, 0, heads, heads))
        return Status::nonfinite_value;
    ++context.last.f32_calls;
    if (!projections.f32(projections.user, weights.beta, normalized, hidden, request.tokens, beta, heads))
        return Status::matmul_failed;
    if (!observe(observer, Stage::beta_projection, 0, beta, request.tokens, 0, heads, heads))
        return Status::nonfinite_value;
    for (uint32_t t = 0; t < request.tokens; ++t)
        for (uint32_t h = 0; h < heads; ++h) {
            const size_t i = size_t(t) * heads + h;
            alpha[i] = arithmetic::alpha(alpha[i], gate_weights[h], gate_weights[heads + h]);
            beta[i] = arithmetic::beta(beta[i]);
        }
    if (!observe(observer, Stage::gate_activation, 0, alpha, request.tokens, 0, heads, heads) ||
        !observe(observer, Stage::gate_activation, 1, beta, request.tokens, 0, heads, heads))
        return Status::nonfinite_value;
    for (uint32_t first_channel = 0; first_channel < hidden; first_channel += group_width) {
        std::copy_n(weights.signs2048.data + first_channel, group_width, signs);
        for (uint32_t t = 0; t < request.tokens; ++t) {
            float * row = normalized + size_t(t) * hidden + first_channel;
            arithmetic::rotateBlock(row, row, signs);
        }
        if (!observe(observer, Stage::input_rotation, 0, normalized + first_channel,
                     request.tokens, first_channel, group_width, hidden)) return Status::nonfinite_value;
        for (uint32_t t = 0; t < request.tokens; ++t) {
            ++context.last.quantize_calls;
            if (!projections.quantize(projections.user, normalized + size_t(t) * hidden + first_channel,
                    group_width, static_cast<unsigned char *>(request.packed_input.data) +
                    size_t(t) * q8_row_bytes + first_channel / q8_block_elements * q8_block_bytes))
                return Status::matmul_failed;
        }
    }

    // Normalized input is now dead; its 64 KiB becomes the grouped QKV/Z views.
    float * qkv = floats(request, layout.qkv), * z = floats(request, layout.z);
    float * attention = floats(request, layout.attention);
    for (uint32_t first_channel = 0; first_channel < hidden; first_channel += group_width) {
        for (uint32_t plane = 0; plane < 3; ++plane) {
            ++context.last.q2_calls;
            if (!projections.q2(projections.user, weights.qkv, request.packed_input.data, q8_row_bytes,
                    request.tokens, plane * hidden + first_channel, group_width,
                    qkv + plane * group_width, 3 * group_width)) return Status::matmul_failed;
        }
        if (!observePlanes(observer, Stage::qkv_projection, qkv, request.tokens, first_channel))
            return Status::nonfinite_value;
        ++context.last.q2_calls;
        if (!projections.q2(projections.user, weights.z, request.packed_input.data, q8_row_bytes,
                request.tokens, first_channel, group_width, z, group_width)) return Status::matmul_failed;
        if (!observe(observer, Stage::z_projection, 0, z, request.tokens, first_channel, group_width, group_width))
            return Status::nonfinite_value;
        Status status = convolution(request, weights, context, transfers, observer, first_channel);
        if (status != Status::ok) return status;
        for (size_t i = 0; i < size_t(request.tokens) * 3 * group_width; ++i) qkv[i] = arithmetic::silu(qkv[i]);
        if (!observePlanes(observer, Stage::silu, qkv, request.tokens, first_channel)) return Status::nonfinite_value;
        for (uint32_t t = 0; t < request.tokens; ++t)
            for (uint32_t h = 0; h < 2 * group_heads; ++h)
                arithmetic::l2(qkv + size_t(t) * 3 * group_width + h * head_width, weights.epsilon);
        if (!observePlanes(observer, Stage::qk_l2, qkv, request.tokens, first_channel)) return Status::nonfinite_value;
        // History is dead: its arena can now hold attention and the F32 state tile.
        status = recurrent(request, context, transfers, observer, first_channel / head_width);
        if (status != Status::ok) return status;
        for (size_t base = 0; base < size_t(request.tokens) * group_width; base += head_width) {
            arithmetic::rms(attention + base, output_gamma, attention + base, head_width, weights.epsilon);
            for (size_t i = 0; i < head_width; ++i) attention[base + i] *= arithmetic::silu(z[base + i]);
        }
        if (!observe(observer, Stage::gated_norm, 0, attention, request.tokens, first_channel, group_width, group_width))
            return Status::nonfinite_value;
        std::copy_n(weights.signs2048.data + first_channel, group_width, signs);
        for (uint32_t t = 0; t < request.tokens; ++t)
            arithmetic::rotateBlock(attention + size_t(t) * group_width,
                                    attention + size_t(t) * group_width, signs);
        if (!observe(observer, Stage::output_rotation, 0, attention, request.tokens,
                     first_channel, group_width, group_width)) return Status::nonfinite_value;
        for (uint32_t t = 0; t < request.tokens; ++t) {
            ++context.last.quantize_calls;
            if (!projections.quantize(projections.user, attention + size_t(t) * group_width,
                    group_width, static_cast<unsigned char *>(request.packed_output.data) +
                    size_t(t) * q8_row_bytes + first_channel / q8_block_elements * q8_block_bytes))
                return Status::matmul_failed;
        }
    }
    for (uint32_t first_channel = 0; first_channel < hidden; first_channel += group_width) {
        ++context.last.q2_calls;
        if (!projections.q2(projections.user, weights.output, request.packed_output.data, q8_row_bytes,
                request.tokens, first_channel, group_width, attention, group_width)) return Status::matmul_failed;
        if (!observe(observer, Stage::output_projection, 0, attention, request.tokens,
                     first_channel, group_width, group_width)) return Status::nonfinite_value;
        for (uint32_t t = 0; t < request.tokens; ++t)
            for (uint32_t channel = 0; channel < group_width; ++channel)
                request.residual.data[size_t(t) * hidden + first_channel + channel] +=
                    attention[size_t(t) * group_width + channel];
    }
    if (!observe(observer, Stage::residual, 0, request.residual.data, request.tokens, 0, hidden, hidden))
        return Status::nonfinite_value;
    state.next_position += request.tokens;
    state.last_transfers = context.last.recurrent;
    state.last_traffic = {};
    state.last_traffic.represented_state_bytes = packedStateSize(state.precision);
    state.last_traffic.read_bytes = context.last.recurrent.read_bytes;
    state.last_traffic.write_bytes = context.last.recurrent.write_bytes;
    const uint64_t visits = (request.tokens + request.token_tile - 1) / request.token_tile;
    state.last_traffic.tile_loads = heads * (head_width / value_rows) * visits;
    state.last_traffic.tile_stores = state.last_traffic.tile_loads;
    state.last_traffic.rounded_rows = context.last.rounded_rows;
    state.last_traffic.rounded_nonzero_to_zero = context.last.rounded_nonzero_to_zero;
    state.last_traffic.tile_workspace_bytes = layout.state_tile.bytes;
    state.poisoned = false;
    return Status::ok;
}

} // namespace penzai::experimental::bonsai2::bounded
