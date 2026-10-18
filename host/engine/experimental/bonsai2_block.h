#pragma once

// Isolated software experiment: one Bonsai 2 2B recurrent attention sub-block,
// from input RMSNorm through its residual addition. The FFN is not included.
// Nothing in this interface is a production device or bitstream ABI.
#include <array>
#include <cstddef>
#include <cstdint>

namespace penzai::experimental::bonsai2 {

constexpr uint32_t hidden = 2048;
constexpr uint32_t heads = 16;
constexpr uint32_t head_width = 128;
constexpr uint32_t conv_channels = 6144;
constexpr uint32_t conv_kernel_size = 4;
constexpr uint32_t max_tokens = 8;
constexpr uint32_t hadamard_block = 512;
constexpr size_t conv_state_elements = conv_channels * (conv_kernel_size - 1);
constexpr size_t recurrent_state_elements = heads * head_width * head_width;

struct ConstFloats { const float * data = nullptr; size_t count = 0; };
struct Floats { float * data = nullptr; size_t count = 0; };
struct Bytes { void * data = nullptr; size_t size = 0; };

enum class Format { q2_0_g64, f32 };
struct Matrix {
    Format format = Format::q2_0_g64;
    const void * data = nullptr;
    size_t bytes = 0;
    uint32_t input_width = 0;
    uint32_t output_width = 0;
};

struct Weights {
    ConstFloats input_norm;  // [2048], stored multiplier (no implicit +1).
    ConstFloats output_norm; // [128], shared across recurrent heads.
    ConstFloats conv_kernel; // [6144][4], oldest history coefficient first.
    ConstFloats dt_bias;     // [16]
    ConstFloats decay_a;     // [16], already -exp(A_log).
    ConstFloats signs2048;   // [2048], exactly -1 or +1.
    Matrix qkv;             // Q2: [6144 output][2048 input]
    Matrix z;               // Q2: [2048][2048]
    Matrix alpha;           // F32: [16][2048]
    Matrix beta;            // F32: [16][2048]
    Matrix output;          // Q2: [2048][2048]
    float epsilon = 1.0e-6f;
};

enum class Status {
    ok, invalid_count, invalid_position, invalid_buffer, overlapping_buffers,
    invalid_weights, uninitialized_state, poisoned_state, changed_binding,
    matmul_failed, nonfinite_value, invalid_options, changed_precision,
    invalid_packed_data, transfer_failed,
};
const char * statusName(Status status) noexcept;

enum class StatePrecision { f32, f16, bf16, q16_row, q8_row, f16_ftz, bf16_trunc };
struct ExecutionOptions {
    StatePrecision precision = StatePrecision::f32;
    uint32_t token_tile = 1;  // 1..8 tokens retained per state-tile load/store.
    uint32_t value_rows = 16; // Power of two, 1..128 rows from one head.
};
struct Traffic {
    // Analytic packed recurrent-state payload only: no AXI padding, validation
    // scans, activation/weight traffic, or F32 convolution history. Simulation
    // backing remains F32. Packed execution also reports concrete callback copy
    // counts separately in last_transfers; neither is measured hardware DDR.
    uint64_t represented_state_bytes = 0;
    uint64_t read_bytes = 0;
    uint64_t write_bytes = 0;
    uint64_t tile_loads = 0;
    uint64_t tile_stores = 0;
    uint64_t rounded_rows = 0; // Zero for F32; one per row/token otherwise.
    uint64_t rounded_nonzero_to_zero = 0; // Events at every token's store boundary.
    size_t tile_workspace_bytes = 0;
};

enum class StateStorage { f32_simulation, packed };
enum class TransferDirection { load, store };
struct TransferDescriptor {
    TransferDirection direction;
    uint64_t external_address; // Explicit modeled bus address, not a host pointer.
    size_t state_offset;
    size_t tile_offset;
    size_t byte_count; // 16-byte multiple, at most 256 beats; never crosses 4KiB.
    const void * source;
    void * destination;
};
struct TransferCallback {
    void * user = nullptr;
    // Synchronous, allocation-free, no retention/reentry or writes outside the
    // destination span. Return bytes actually copied, at most byte_count. A
    // short copy fails and poisons state; partial writes are permitted on failure.
    size_t (* run)(void * user, const TransferDescriptor & transfer) noexcept = nullptr;
};
struct PackedExecution {
    // Caller-owned, 16-byte aligned byte storage; capacity may exceed the tile.
    // Separate from the F32 tile published by scratchLayout.
    Bytes staging;
    TransferCallback transfer;
};
struct TransferTraffic {
    // Actual callback-reported bytes for the latest started execution, including
    // failed/short transfers. Preflight rejection preserves previous counters.
    uint64_t read_bytes = 0;
    uint64_t write_bytes = 0;
    uint64_t attempted_descriptors = 0;
    uint64_t completed_descriptors = 0;
};

enum class Stage : uint8_t {
    input_norm, input_rotation, qkv_projection, z_projection,
    alpha_projection, beta_projection, convolution, silu, qk_l2,
    gate_activation, recurrent, gated_norm, output_rotation,
    output_projection, residual,
};
const char * stageName(Stage stage) noexcept;

enum class Buffer : uint8_t {
    none, input, output, conv_state, recurrent_state,
    normalized, rotated, qkv, z, alpha, beta, convolved, attention, projected, state_tile,
    count,
};
struct Operation {
    Stage stage;
    std::array<Buffer, 4> reads;
    std::array<Buffer, 3> writes;
};
// The returned immutable finite recipe drives execution, not just tracing.
const Operation * recipe(size_t & count) noexcept;

struct ScratchView {
    size_t offset_bytes = 0;
    size_t elements = 0;
    Stage first_use = Stage::input_norm;
    Stage last_use = Stage::residual;
};
struct ScratchLayout {
    size_t bytes = 0;
    std::array<ScratchView, static_cast<size_t>(Buffer::count)> views{};
};
// Zero bytes means an unsupported token count or invalid options. The projected view reuses the
// normalized view only after alpha/beta projections finish reading it.
ScratchLayout scratchLayout(uint32_t tokens, ExecutionOptions options = {}) noexcept;
size_t scratchSize(uint32_t tokens, ExecutionOptions options = {}) noexcept;

struct Binding { const void * data = nullptr; size_t bytes = 0; };
struct State {
    // These spans and bookkeeping belong to this block instance. Call reset to
    // bind/rebind them; do not modify descriptors or bookkeeping directly.
    // Convolution: channel*3 + history, oldest history first.
    Floats convolution;
    // Recurrent: head*128*128 + value_lane*128 + key_lane.
    Floats recurrent;
    // Packed v1 storage is mutually exclusive with recurrent. Its modeled
    // external address is bound by resetPacked and must remain below 2^40.
    Bytes packed_recurrent;
    uint64_t packed_address = 0;
    uint64_t packed_address_binding = 0;
    StateStorage storage = StateStorage::f32_simulation;
    StateStorage storage_binding = StateStorage::f32_simulation;
    uint32_t next_position = 0;
    bool initialized = false;
    bool poisoned = false;
    bool weights_bound = false;
    Binding conv_binding;
    Binding recurrent_binding;
    std::array<Binding, 11> weight_bindings{};
    // Simulated precision binds at first execution; packed precision binds at
    // resetPacked. Tile dimensions may change between requests in either mode.
    StatePrecision precision = StatePrecision::f32;
    Traffic last_traffic; // Published only after a successful whole execution.
    TransferTraffic last_transfers;
};

// Reset zeroes both buffers, forgets model bindings and starts at position zero.
// Invalid reset arguments leave the prior state and all buffers untouched.
Status reset(State & state, Floats convolution, Floats recurrent) noexcept;
// Only F16 and symmetric row-Q16 are supported. Required byte sizes and the
// versioned LE row layout are declared in bonsai2_packed.h. Reset writes zeros
// directly to the supplied host backing; execution transfers use the callback.
Status resetPacked(State & state, Floats convolution, Bytes recurrent,
                   StatePrecision precision, uint64_t external_base = 0) noexcept;

struct Request {
    ConstFloats input; // token-major [tokens][2048]
    Floats output;     // token-major [tokens][2048], disjoint from input
    uint32_t tokens = 0;
    uint32_t first_position = 0;
    // Capacity is in bytes, but storage must contain live float objects and be
    // aligned for float (for example, a caller-owned std::vector<float> arena).
    Bytes scratch;
};

struct Matmul {
    void * user = nullptr;
    // Synchronous, no retention, allocation or mutation outside output. Input
    // and output are contiguous token-major matrices. The callback implements
    // stored-weight matrix multiplication only; rotation happens in the recipe.
    // The caller can prepare GGML CPU graphs/workspaces before execute.
    bool (* run)(void * user, const Matrix & matrix, const float * input,
                 uint32_t tokens, float * output) noexcept = nullptr;
};
struct Observer {
    void * user = nullptr;
    // Synchronous borrowed views of the operation's first/second outputs.
    // Read-only, no retention or reentry; absent second output is {nullptr,0}.
    // Packed recurrent execution supplies no second F32 state view.
    void (* after)(void * user, Stage stage, ConstFloats first,
                  ConstFloats second) noexcept = nullptr;
};

// No internal allocation. Immutable weight bytes must remain unchanged while state is
// live; role-specific pointer/size bindings are checked across requests.
// Validation errors make no writes. Once execution starts, any failure poisons
// state; scratch/output/state may then be partial and reset is required.
// In simulation, rounded state is stored in F32 backing. Packed execution uses
// actual LE encoded bytes and caller-owned F32/byte tiles, without a full F32
// state shadow. For every token, attention uses the updated F32 row, then that
// row is encoded/rounded before the next token, even while resident. Convolution
// history remains F32. Callback user memory is trusted and cannot be validated
// here; callbacks must obey their write, lifetime and non-reentry contracts.
Status execute(const Request & request, const Weights & weights, State & state,
               Matmul matmul, Observer observer = {}, ExecutionOptions options = {},
               PackedExecution packed = {}) noexcept;

} // namespace penzai::experimental::bonsai2
