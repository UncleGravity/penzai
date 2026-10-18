#include "bonsai2_block.h"
#include "bonsai2_precision.h"
#include "bonsai2_packed.h"
#include "bonsai2_arithmetic.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace penzai::experimental::bonsai2 {
namespace {

constexpr size_t index(Buffer buffer) { return static_cast<size_t>(buffer); }
constexpr Operation operations[] = {
    {Stage::input_norm, {Buffer::input}, {Buffer::normalized}},
    {Stage::input_rotation, {Buffer::normalized}, {Buffer::rotated}},
    {Stage::qkv_projection, {Buffer::rotated}, {Buffer::qkv}},
    {Stage::z_projection, {Buffer::rotated}, {Buffer::z}},
    {Stage::alpha_projection, {Buffer::normalized}, {Buffer::alpha}},
    {Stage::beta_projection, {Buffer::normalized}, {Buffer::beta}},
    {Stage::convolution, {Buffer::qkv, Buffer::conv_state}, {Buffer::convolved, Buffer::conv_state}},
    {Stage::silu, {Buffer::convolved}, {Buffer::convolved}},
    {Stage::qk_l2, {Buffer::convolved}, {Buffer::convolved}},
    {Stage::gate_activation, {Buffer::alpha, Buffer::beta}, {Buffer::alpha, Buffer::beta}},
    {Stage::recurrent, {Buffer::convolved, Buffer::alpha, Buffer::beta, Buffer::recurrent_state},
        {Buffer::attention, Buffer::recurrent_state, Buffer::state_tile}},
    {Stage::gated_norm, {Buffer::attention, Buffer::z}, {Buffer::attention}},
    {Stage::output_rotation, {Buffer::attention}, {Buffer::rotated}},
    {Stage::output_projection, {Buffer::rotated}, {Buffer::projected}},
    {Stage::residual, {Buffer::projected, Buffer::input}, {Buffer::output}},
};

struct Range { uintptr_t first = 0, last = 0; };
bool range(const void * data, size_t bytes, size_t alignment, Range & out) noexcept {
    const auto first = reinterpret_cast<uintptr_t>(data);
    if (!data || bytes == 0 || first % alignment != 0 ||
        bytes > std::numeric_limits<uintptr_t>::max() - first) return false;
    out = {first, first + bytes};
    return true;
}
bool overlaps(Range a, Range b) noexcept { return a.first < b.last && b.first < a.last; }
bool finite(ConstFloats values) noexcept {
    for (size_t i = 0; i < values.count; ++i)
        if (!std::isfinite(values.data[i])) return false;
    return true;
}
ConstFloats read(Floats span) noexcept { return {span.data, span.count}; }
bool floatRange(ConstFloats span, size_t expected, Range & out) noexcept {
    return span.count == expected && expected <= SIZE_MAX / sizeof(float) &&
        range(span.data, expected * sizeof(float), alignof(float), out);
}
Binding binding(ConstFloats span) noexcept { return {span.data, span.count * sizeof(float)}; }
Binding byteBinding(Bytes span) noexcept { return {span.data, span.size}; }
bool same(Binding a, Binding b) noexcept { return a.data == b.data && a.bytes == b.bytes; }
bool externalRange(uint64_t address, size_t bytes) noexcept {
    constexpr uint64_t limit = uint64_t(1) << 40;
    return (address & 15) == 0 && address < limit && bytes > 0 && bytes <= limit - address;
}
bool validOptions(ExecutionOptions options) noexcept {
    return stateRowStorageBytes(options.precision) != 0 &&
        options.token_tile > 0 && options.token_tile <= max_tokens &&
        options.value_rows > 0 && options.value_rows <= head_width &&
        (options.value_rows & (options.value_rows - 1)) == 0;
}

std::array<Binding, 11> bindings(const Weights & w) noexcept {
    return {{binding(w.input_norm), binding(w.output_norm), binding(w.conv_kernel),
        binding(w.dt_bias), binding(w.decay_a), binding(w.signs2048),
        {w.qkv.data, w.qkv.bytes}, {w.z.data, w.z.bytes}, {w.alpha.data, w.alpha.bytes},
        {w.beta.data, w.beta.bytes}, {w.output.data, w.output.bytes}}};
}

Status validate(const Request & request, const Weights & weights, const State & state,
                Matmul matmul, const ScratchLayout & layout, ExecutionOptions options,
                const PackedExecution & packed) noexcept {
    if (request.tokens == 0 || request.tokens > max_tokens) return Status::invalid_count;
    if (!validOptions(options)) return Status::invalid_options;
    if (!state.initialized) return Status::uninitialized_state;
    if (state.poisoned) return Status::poisoned_state;
    if (state.storage != state.storage_binding) return Status::changed_binding;
    const bool is_packed = state.storage == StateStorage::packed;
    if (state.storage != StateStorage::f32_simulation && !is_packed) return Status::invalid_buffer;
    if ((state.weights_bound || is_packed) && state.precision != options.precision)
        return Status::changed_precision;
    if (request.first_position != state.next_position ||
        request.tokens > UINT32_MAX - request.first_position) return Status::invalid_position;
    if (!matmul.run || weights.epsilon != 1.0e-6f) return Status::invalid_weights;

    // Include the state metadata itself: an output/state arena cannot overwrite
    // the descriptors or bookkeeping that execution still needs.
    std::array<Range, 6> mutable_ranges{};
    Range input;
    if (!floatRange(request.input, size_t(request.tokens) * hidden, input) ||
        !floatRange(read(request.output), size_t(request.tokens) * hidden, mutable_ranges[0]) ||
        request.scratch.size < layout.bytes ||
        !range(request.scratch.data, request.scratch.size, alignof(float), mutable_ranges[1]) ||
        !floatRange(read(state.convolution), conv_state_elements, mutable_ranges[2]) ||
        !range(&state, sizeof(state), alignof(State), mutable_ranges[4])) return Status::invalid_buffer;
    Binding recurrent_binding;
    if (is_packed) {
        const size_t staging_bytes = packedStagingSize(options.precision, options.value_rows);
        if (staging_bytes == 0 || !packed.transfer.run) return Status::invalid_options;
        if (state.recurrent.data || state.recurrent.count != 0 ||
            state.packed_recurrent.size < packedStateSize(options.precision) ||
            !range(state.packed_recurrent.data, state.packed_recurrent.size, 16, mutable_ranges[3]) ||
            !externalRange(state.packed_address, state.packed_recurrent.size) ||
            packed.staging.size < staging_bytes ||
            !range(packed.staging.data, packed.staging.size, 16, mutable_ranges[5]))
            return Status::invalid_buffer;
        if (state.packed_address != state.packed_address_binding) return Status::changed_binding;
        recurrent_binding = byteBinding(state.packed_recurrent);
    } else {
        if (state.packed_recurrent.data || state.packed_recurrent.size ||
            state.packed_address || state.packed_address_binding ||
            !floatRange(read(state.recurrent), recurrent_state_elements, mutable_ranges[3]))
            return Status::invalid_buffer;
        if (packed.staging.data || packed.staging.size || packed.transfer.run || packed.transfer.user)
            return Status::invalid_options;
        recurrent_binding = binding(read(state.recurrent));
    }
    if (!same(state.conv_binding, binding(read(state.convolution))) ||
        !same(state.recurrent_binding, recurrent_binding)) return Status::changed_binding;
    for (size_t i = 0; i < mutable_ranges.size(); ++i) {
        if (overlaps(mutable_ranges[i], input)) return Status::overlapping_buffers;
        for (size_t j = 0; j < i; ++j)
            if (overlaps(mutable_ranges[i], mutable_ranges[j])) return Status::overlapping_buffers;
    }

    std::array<Range, 14> immutable_ranges;
    const ConstFloats vectors[] = {weights.input_norm, weights.output_norm, weights.conv_kernel,
        weights.dt_bias, weights.decay_a, weights.signs2048};
    constexpr size_t vector_counts[] = {hidden, head_width, conv_channels * conv_kernel_size,
        heads, heads, hidden};
    for (size_t i = 0; i < 6; ++i) {
        if (!floatRange(vectors[i], vector_counts[i], immutable_ranges[i])) return Status::invalid_weights;
    }
    const Matrix * matrices[] = {&weights.qkv, &weights.z, &weights.alpha, &weights.beta, &weights.output};
    constexpr uint32_t widths[] = {conv_channels, hidden, heads, heads, hidden};
    for (size_t i = 0; i < 5; ++i) {
        const Matrix & matrix = *matrices[i];
        const Format expected = i == 2 || i == 3 ? Format::f32 : Format::q2_0_g64;
        const size_t expected_bytes = size_t(widths[i]) * hidden * (expected == Format::f32 ? 4 : 18) /
            (expected == Format::f32 ? 1 : 64);
        if (matrix.format != expected || matrix.input_width != hidden || matrix.output_width != widths[i] ||
            matrix.bytes != expected_bytes || !range(matrix.data, matrix.bytes,
                expected == Format::f32 ? alignof(float) : alignof(uint16_t), immutable_ranges[6 + i]))
            return Status::invalid_weights;
    }
    if (!range(&weights, sizeof(weights), alignof(Weights), immutable_ranges[11]) ||
        !range(&request, sizeof(request), alignof(Request), immutable_ranges[12]) ||
        !range(&packed, sizeof(packed), alignof(PackedExecution), immutable_ranges[13]))
        return Status::invalid_buffer;
    for (Range immutable : immutable_ranges)
        for (Range mutable_range : mutable_ranges)
            if (overlaps(immutable, mutable_range)) return Status::overlapping_buffers;
    if (state.weights_bound) {
        const auto current = bindings(weights);
        for (size_t i = 0; i < current.size(); ++i)
            if (!same(state.weight_bindings[i], current[i])) return Status::changed_binding;
    }
    for (ConstFloats vector : vectors)
        if (!finite(vector)) return Status::invalid_weights;
    for (size_t i = 0; i < hidden; ++i)
        if (weights.signs2048.data[i] != 1.0f && weights.signs2048.data[i] != -1.0f)
            return Status::invalid_weights;
    if (!finite(request.input) || !finite(read(state.convolution)) || !finite(read(state.recurrent)))
        return Status::nonfinite_value;
    return Status::ok;
}

using arithmetic::rms;
using arithmetic::silu;
void rotate(ConstFloats input, Floats output, ConstFloats signs) noexcept {
    for (size_t base = 0; base < input.count; base += hadamard_block)
        arithmetic::rotateBlock(input.data + base, output.data + base, signs.data + base % hidden);
}

void convolve(ConstFloats input, Floats output, Floats history, ConstFloats kernel, uint32_t tokens) noexcept {
    for (uint32_t t = 0; t < tokens; ++t)
        for (size_t channel = 0; channel < conv_channels; ++channel) {
            float * previous = history.data + channel * 3;
            const float current = input.data[size_t(t) * conv_channels + channel];
            const float * weight = kernel.data + channel * 4;
            output.data[size_t(t) * conv_channels + channel] = arithmetic::convolve(current, previous, weight);
        }
}
void normalizeQk(Floats convolved, uint32_t tokens, float epsilon) noexcept {
    for (uint32_t t = 0; t < tokens; ++t)
        for (size_t h = 0; h < 2 * heads; ++h) {
            float * row = convolved.data + size_t(t) * conv_channels + h * head_width;
            arithmetic::l2(row, epsilon);
        }
}
void activateGates(Floats alpha, Floats beta, const Weights & weights) noexcept {
    for (size_t i = 0; i < alpha.count; ++i) {
        alpha.data[i] = arithmetic::alpha(alpha.data[i], weights.dt_bias.data[i % heads],
                                         weights.decay_a.data[i % heads]);
        beta.data[i] = arithmetic::beta(beta.data[i]);
    }
}
Status transferTile(State & state, const PackedExecution & packed, TransferDirection direction,
                    size_t state_offset, size_t bytes) noexcept {
    auto * backing = static_cast<unsigned char *>(state.packed_recurrent.data);
    auto * staging = static_cast<unsigned char *>(packed.staging.data);
    for (size_t offset = 0; offset < bytes;) {
        const uint64_t address = state.packed_address + state_offset + offset;
        const size_t until_boundary = size_t(4096 - (address & 4095));
        const size_t count = std::min({bytes - offset, size_t(256 * 16), until_boundary});
        const bool load = direction == TransferDirection::load;
        const TransferDescriptor descriptor{direction, address, state_offset + offset, offset, count,
            load ? backing + state_offset + offset : staging + offset,
            load ? staging + offset : backing + state_offset + offset};
        ++state.last_transfers.attempted_descriptors;
        const size_t copied = packed.transfer.run(packed.transfer.user, descriptor);
        // An over-report violates the callback contract; it cannot be counted
        // as known copied data. State is poisoned just as for a short transfer.
        if (copied > count) return Status::transfer_failed;
        if (load) state.last_transfers.read_bytes += copied;
        else state.last_transfers.write_bytes += copied;
        if (copied != count) return Status::transfer_failed;
        ++state.last_transfers.completed_descriptors;
        offset += count;
    }
    return Status::ok;
}

Status recurrent(ConstFloats convolved, ConstFloats alpha, ConstFloats beta,
               Floats state, Floats output, Floats tile, uint32_t tokens,
               ExecutionOptions options, Traffic & traffic, State & owner,
               const PackedExecution & packed) noexcept {
    const float scale = 1.0f / std::sqrt(float(head_width));
    const size_t row_bytes = stateRowStorageBytes(options.precision);
    const bool is_packed = owner.storage == StateStorage::packed;
    auto * staging = static_cast<unsigned char *>(packed.staging.data);
    traffic.represented_state_bytes = heads * head_width * row_bytes;
    traffic.tile_workspace_bytes = tile.count * sizeof(float);
    for (uint32_t first = 0; first < tokens; first += options.token_tile) {
        const uint32_t end = std::min(tokens, first + options.token_tile);
        for (size_t h = 0; h < heads; ++h) {
            for (size_t first_value = 0; first_value < head_width; first_value += options.value_rows) {
                const size_t first_row = h * head_width + first_value;
                const size_t state_offset = first_row * row_bytes;
                const size_t tile_bytes = options.value_rows * row_bytes;
                float * backing = is_packed ? nullptr : state.data + first_row * head_width;
                if (is_packed) {
                    const Status transferred = transferTile(owner, packed, TransferDirection::load,
                        state_offset, tile_bytes);
                    if (transferred != Status::ok) return transferred;
                    for (size_t value = 0; value < options.value_rows; ++value)
                        if (!decodePackedRow(staging + value * row_bytes, tile.data + value * head_width,
                                             options.precision)) return Status::invalid_packed_data;
                } else {
                    std::copy_n(backing, tile.count, tile.data);
                }
                ++traffic.tile_loads;
                traffic.read_bytes += options.value_rows * row_bytes;
                // The row tile stays resident across tokens, but each token's
                // storage round trip still occurs at the same logical point.
                for (uint32_t t = first; t < end; ++t) {
                    const float * q = convolved.data + size_t(t) * conv_channels + h * head_width;
                    const float * k = q + hidden;
                    const float * v = k + hidden;
                    float * result = output.data + size_t(t) * hidden + h * head_width;
                    const float decay = std::exp(alpha.data[size_t(t) * heads + h]);
                    const float update = beta.data[size_t(t) * heads + h];
                    for (size_t value = 0; value < options.value_rows; ++value) {
                        float * row = tile.data + value * head_width;
                        result[first_value + value] = arithmetic::recurrentRow(row, q, k,
                            v[first_value + value], decay, update, scale);
                        // Output uses the updated F32 row; only persistence
                        // (and thus the next token) sees the rounded row.
                        if (options.precision != StatePrecision::f32) {
                            uint32_t zeroed = 0;
                            if (is_packed) {
                                // Keep this exact encoding through the final
                                // transfer. Re-encoding a decoded Q16 row could
                                // choose a different scale at the store boundary.
                                void * encoded = staging + value * row_bytes;
                                if (!encodePackedRow(row, encoded, options.precision, &zeroed))
                                    return Status::nonfinite_value;
                                if (!decodePackedRow(encoded, row, options.precision))
                                    return Status::invalid_packed_data;
                            } else if (!roundStateRow(row, options.precision, &zeroed)) {
                                return Status::nonfinite_value;
                            }
                            ++traffic.rounded_rows;
                            traffic.rounded_nonzero_to_zero += zeroed;
                        }
                    }
                }
                if (is_packed) {
                    const Status transferred = transferTile(owner, packed, TransferDirection::store,
                        state_offset, tile_bytes);
                    if (transferred != Status::ok) return transferred;
                } else {
                    std::copy_n(tile.data, tile.count, backing);
                }
                ++traffic.tile_stores;
                traffic.write_bytes += options.value_rows * row_bytes;
            }
        }
    }
    return Status::ok;
}

} // namespace

const Operation * recipe(size_t & count) noexcept {
    count = sizeof(operations) / sizeof(operations[0]);
    return operations;
}
ScratchLayout scratchLayout(uint32_t tokens, ExecutionOptions options) noexcept {
    ScratchLayout layout;
    if (tokens == 0 || tokens > max_tokens || !validOptions(options)) return layout;
    auto add = [&](Buffer buffer, size_t width, Stage first, Stage last) {
        auto & view = layout.views[index(buffer)];
        view = {layout.bytes, width * tokens, first, last};
        layout.bytes += view.elements * sizeof(float);
    };
    add(Buffer::normalized, hidden, Stage::input_norm, Stage::beta_projection);
    add(Buffer::rotated, hidden, Stage::input_rotation, Stage::output_projection);
    add(Buffer::qkv, conv_channels, Stage::qkv_projection, Stage::convolution);
    add(Buffer::z, hidden, Stage::z_projection, Stage::gated_norm);
    add(Buffer::alpha, heads, Stage::alpha_projection, Stage::recurrent);
    add(Buffer::beta, heads, Stage::beta_projection, Stage::recurrent);
    add(Buffer::convolved, conv_channels, Stage::convolution, Stage::recurrent);
    add(Buffer::attention, hidden, Stage::recurrent, Stage::output_rotation);
    layout.views[index(Buffer::projected)] = {layout.views[index(Buffer::normalized)].offset_bytes,
        size_t(hidden) * tokens, Stage::output_projection, Stage::residual};
    layout.views[index(Buffer::state_tile)] = {layout.bytes, size_t(options.value_rows) * head_width,
        Stage::recurrent, Stage::recurrent};
    layout.bytes += size_t(options.value_rows) * head_width * sizeof(float);
    return layout;
}
size_t scratchSize(uint32_t tokens, ExecutionOptions options) noexcept {
    return scratchLayout(tokens, options).bytes;
}

Status reset(State & state, Floats convolution, Floats recurrent_buffer) noexcept {
    Range conv_range, recurrent_range, metadata;
    if (!floatRange(read(convolution), conv_state_elements, conv_range) ||
        !floatRange(read(recurrent_buffer), recurrent_state_elements, recurrent_range) ||
        !range(&state, sizeof(state), alignof(State), metadata)) return Status::invalid_buffer;
    if (overlaps(conv_range, recurrent_range) || overlaps(conv_range, metadata) ||
        overlaps(recurrent_range, metadata)) return Status::overlapping_buffers;
    std::fill_n(convolution.data, convolution.count, 0.0f);
    std::fill_n(recurrent_buffer.data, recurrent_buffer.count, 0.0f);
    state = {};
    state.convolution = convolution;
    state.recurrent = recurrent_buffer;
    state.conv_binding = binding(read(convolution));
    state.recurrent_binding = binding(read(recurrent_buffer));
    state.initialized = true;
    return Status::ok;
}

Status resetPacked(State & state, Floats convolution, Bytes recurrent_buffer,
                   StatePrecision precision, uint64_t external_base) noexcept {
    const size_t required = packedStateSize(precision);
    if (required == 0) return Status::invalid_options;
    Range conv_range, recurrent_range, metadata;
    if (!floatRange(read(convolution), conv_state_elements, conv_range) ||
        recurrent_buffer.size < required ||
        !range(recurrent_buffer.data, recurrent_buffer.size, 16, recurrent_range) ||
        !externalRange(external_base, recurrent_buffer.size) ||
        !range(&state, sizeof(state), alignof(State), metadata)) return Status::invalid_buffer;
    if (overlaps(conv_range, recurrent_range) || overlaps(conv_range, metadata) ||
        overlaps(recurrent_range, metadata)) return Status::overlapping_buffers;
    std::fill_n(convolution.data, convolution.count, 0.0f);
    std::memset(recurrent_buffer.data, 0, recurrent_buffer.size);
    state = {};
    state.convolution = convolution;
    state.packed_recurrent = recurrent_buffer;
    state.packed_address = external_base;
    state.packed_address_binding = external_base;
    state.storage = StateStorage::packed;
    state.storage_binding = StateStorage::packed;
    state.precision = precision;
    state.conv_binding = binding(read(convolution));
    state.recurrent_binding = byteBinding(recurrent_buffer);
    state.initialized = true;
    return Status::ok;
}

Status execute(const Request & request, const Weights & weights, State & state,
               Matmul matmul, Observer observer, ExecutionOptions options, PackedExecution packed) noexcept {
    const ScratchLayout layout = scratchLayout(request.tokens, options);
    const Status valid = validate(request, weights, state, matmul, layout, options, packed);
    if (valid != Status::ok) return valid;
    std::array<Floats, index(Buffer::count)> buffers{};
    // Only the recipe's read operands ever access the const caller input.
    buffers[index(Buffer::input)] = {const_cast<float *>(request.input.data), request.input.count};
    buffers[index(Buffer::output)] = request.output;
    buffers[index(Buffer::conv_state)] = state.convolution;
    buffers[index(Buffer::recurrent_state)] = state.recurrent;
    for (size_t i = index(Buffer::normalized); i < index(Buffer::count); ++i) {
        const auto & view = layout.views[i];
        buffers[i] = {reinterpret_cast<float *>(static_cast<unsigned char *>(request.scratch.data) + view.offset_bytes),
            view.elements};
    }
    state.poisoned = true;
    state.weight_bindings = bindings(weights);
    state.weights_bound = true;
    state.precision = options.precision;
    state.last_transfers = {};
    Traffic traffic;
    for (const Operation & operation : operations) {
        const auto src = [&](size_t operand) { return read(buffers[index(operation.reads[operand])]); };
        const auto dst = [&](size_t operand) { return buffers[index(operation.writes[operand])]; };
        const ConstFloats input = src(0);
        const Floats output = dst(0);
        switch (operation.stage) {
            case Stage::input_norm:
                for (uint32_t t = 0; t < request.tokens; ++t)
                    rms(input.data + size_t(t) * hidden, weights.input_norm.data,
                        output.data + size_t(t) * hidden, hidden, weights.epsilon);
                break;
            case Stage::input_rotation:
            case Stage::output_rotation:
                rotate(input, output, weights.signs2048);
                break;
            case Stage::qkv_projection:
            case Stage::z_projection:
            case Stage::alpha_projection:
            case Stage::beta_projection:
            case Stage::output_projection: {
                const Matrix & matrix = operation.stage == Stage::qkv_projection ? weights.qkv :
                    operation.stage == Stage::z_projection ? weights.z :
                    operation.stage == Stage::alpha_projection ? weights.alpha :
                    operation.stage == Stage::beta_projection ? weights.beta : weights.output;
                if (!matmul.run(matmul.user, matrix, input.data, request.tokens, output.data))
                    return Status::matmul_failed;
                break;
            }
            case Stage::convolution:
                convolve(input, output, dst(1), weights.conv_kernel, request.tokens);
                break;
            case Stage::silu:
                for (size_t i = 0; i < input.count; ++i) output.data[i] = silu(input.data[i]);
                break;
            case Stage::qk_l2:
                normalizeQk(output, request.tokens, weights.epsilon);
                break;
            case Stage::gate_activation:
                activateGates(output, dst(1), weights);
                break;
            case Stage::recurrent: {
                const Status result = recurrent(input, src(1), src(2), dst(1), output, dst(2),
                    request.tokens, options, traffic, state, packed);
                if (result != Status::ok) return result;
                break;
            }
            case Stage::gated_norm: {
                const ConstFloats gate = src(1);
                for (size_t base = 0; base < input.count; base += head_width) {
                    rms(input.data + base, weights.output_norm.data, output.data + base, head_width, weights.epsilon);
                    for (size_t i = 0; i < head_width; ++i) output.data[base + i] *= silu(gate.data[base + i]);
                }
                break;
            }
            case Stage::residual: {
                const ConstFloats residual = src(1);
                for (size_t i = 0; i < input.count; ++i) output.data[i] = input.data[i] + residual.data[i];
                break;
            }
        }
        if (!finite(read(output)) || !finite(read(dst(1)))) return Status::nonfinite_value;
        if (observer.after) observer.after(observer.user, operation.stage, read(output), read(dst(1)));
    }
    state.next_position += request.tokens;
    state.last_traffic = traffic;
    state.poisoned = false;
    return Status::ok;
}

const char * statusName(Status status) noexcept {
    switch (status) {
        case Status::ok: return "ok";
        case Status::invalid_count: return "invalid_count";
        case Status::invalid_position: return "invalid_position";
        case Status::invalid_buffer: return "invalid_buffer";
        case Status::overlapping_buffers: return "overlapping_buffers";
        case Status::invalid_weights: return "invalid_weights";
        case Status::uninitialized_state: return "uninitialized_state";
        case Status::poisoned_state: return "poisoned_state";
        case Status::changed_binding: return "changed_binding";
        case Status::matmul_failed: return "matmul_failed";
        case Status::nonfinite_value: return "nonfinite_value";
        case Status::invalid_options: return "invalid_options";
        case Status::changed_precision: return "changed_precision";
        case Status::invalid_packed_data: return "invalid_packed_data";
        case Status::transfer_failed: return "transfer_failed";
    }
    return "unknown_status";
}
const char * stageName(Stage stage) noexcept {
    switch (stage) {
        case Stage::input_norm: return "input_norm";
        case Stage::input_rotation: return "input_rotation";
        case Stage::qkv_projection: return "qkv_projection";
        case Stage::z_projection: return "z_projection";
        case Stage::alpha_projection: return "alpha_projection";
        case Stage::beta_projection: return "beta_projection";
        case Stage::convolution: return "convolution";
        case Stage::silu: return "silu";
        case Stage::qk_l2: return "qk_l2";
        case Stage::gate_activation: return "gate_activation";
        case Stage::recurrent: return "recurrent";
        case Stage::gated_norm: return "gated_norm";
        case Stage::output_rotation: return "output_rotation";
        case Stage::output_projection: return "output_projection";
        case Stage::residual: return "residual";
    }
    return "unknown_stage";
}

} // namespace penzai::experimental::bonsai2
