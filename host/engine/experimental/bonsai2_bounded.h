#pragma once

#include "bonsai2_block.h"

namespace penzai::experimental::bonsai2::bounded {

constexpr uint32_t group_heads = 4;
constexpr uint32_t group_width = group_heads * head_width;
constexpr uint32_t value_rows = 16;
constexpr size_t query_bytes = 96 * 1024;
constexpr size_t residual_elements = max_tokens * hidden;
constexpr size_t q8_block_elements = 32;
constexpr size_t q8_block_bytes = 34; // Prism Q8_0: LE half scale + 32 signed bytes.
constexpr size_t q8_row_bytes = hidden / q8_block_elements * q8_block_bytes;
constexpr size_t q8_buffer_bytes = max_tokens * q8_row_bytes;

struct Slice { size_t offset = 0, bytes = 0; };
struct WorkspaceLayout {
    Slice normalized, input_norm_weights;
    Slice qkv, z, attention, state_tile, packed_staging;
    Slice alpha, beta, output_norm, signs, gate_weights;
    Slice convolution_history, convolution_kernel;
};
// Fixed maximum-token layout. Aliases are intentional: normalized input shares
// QKV/Z storage; input norm weights and convolution history die before attention
// and the F32 state tile. Model-sized activation/history/state arrays live in
// caller arenas; fixed arithmetic registers, ABI stack and metadata are separate.
WorkspaceLayout workspaceLayout() noexcept;

struct Projections {
    void * user = nullptr;
    // Synchronous, no allocation, retention or hidden activation tensors or
    // dimension-dependent workspaces; fixed kernel registers/ABI stack are allowed.
    // Pack exactly `elements` contiguous floats into canonical Prism Q8_0 bytes.
    // The runner requests 512 elements (544 bytes) per call.
    bool (* quantize)(void * user, const float * input, uint32_t elements,
                      void * output) noexcept = nullptr;
    // Q2 full 2048-column dot products, selecting only output rows. Packed input
    // rows use input_stride_bytes; output token stride is measured in floats.
    bool (* q2)(void * user, const Matrix & matrix, const void * input,
                size_t input_stride_bytes, uint32_t tokens, uint32_t first_row,
                uint32_t row_count, float * output, size_t output_stride) noexcept = nullptr;
    // F32 alpha/beta: full 2048 input columns and all 16 output rows. Both input
    // and output token strides are measured in floats.
    bool (* f32)(void * user, const Matrix & matrix, const float * input,
                 size_t input_stride, uint32_t tokens, float * output,
                 size_t output_stride) noexcept = nullptr;
};

enum class Region { convolution, recurrent };
struct Transfers {
    void * user = nullptr;
    // Same synchronous contract as TransferCallback. External addresses are
    // modeled 40-bit addresses bound by reset, never inferred from host pointers.
    size_t (* copy)(void * user, Region region,
                    const TransferDescriptor & descriptor) noexcept = nullptr;
};
struct Statistics {
    TransferTraffic convolution, recurrent;
    uint64_t q2_calls = 0, f32_calls = 0, quantize_calls = 0;
    uint64_t rounded_rows = 0, rounded_nonzero_to_zero = 0;
};
struct Context {
    // Persistent state only. Bookkeeping/descriptors must not be changed by the
    // caller; reset binds/rebinds them. No F32 recurrent-state shadow is used.
    State state;
    StatePrecision precision_binding = StatePrecision::f32;
    uint64_t convolution_address = 0, convolution_address_binding = 0;
    Statistics last; // Latest started execution, including partial failure.
};
Status reset(Context & context, Floats convolution, Bytes recurrent,
             StatePrecision precision, uint64_t convolution_base,
             uint64_t recurrent_base) noexcept;

struct Request {
    // Fixed capacities: residual contains token-major input in its active
    // prefix and is replaced there by output. The caller loads it before execute.
    Floats residual; // Exactly residual_elements live floats (64 KiB).
    Bytes query; // Exactly 96 KiB, 16-byte aligned live float storage.
    Bytes packed_input, packed_output; // Each exactly 17408 B, 16-byte aligned.
    uint32_t tokens = 0, first_position = 0;
    uint32_t token_tile = 8; // 1,4,8; per-token persistence rounding is unchanged.
};
struct Observation {
    Stage stage;
    uint32_t operand; // For two-output stages:0=first,1=second.
    const float * data;
    uint32_t tokens, first_channel, channels;
    size_t token_stride; // Floats; the borrowed view may be strided.
};
struct Observer {
    void * user = nullptr;
    // Optional diagnostic borrowed views; no retention, mutation or reentry.
    // No full recurrent-state view is materialized for observation.
    void (* after)(void * user, const Observation & observation) noexcept = nullptr;
};
// Entire attention sub-block, FFN excluded. Fixed four-head groups preserve
// full-width matrix reductions and 512-element signed Hadamard/Q8 boundaries.
// Validation failures make no writes; any later failure poisons context.state
// without advancing its position. Callback private memory is a trust boundary.
Status execute(const Request & request, const Weights & weights, Context & context,
               Projections projections, Transfers transfers, Observer observer = {}) noexcept;

} // namespace penzai::experimental::bonsai2::bounded
