#include "bonsai2_device.h"

#include <algorithm>

namespace penzai::experimental::bonsai2::device {
namespace {

bool raw(Region region) noexcept { return region == Region::query || region == Region::residual; }
uint32_t capacity(Region region) noexcept {
    return region == Region::query ? query_capacity : region == Region::residual ? residual_capacity : 0;
}
bool zero(const uint8_t * bytes, size_t count) noexcept {
    for (size_t i = 0; i < count; ++i) if (bytes[i]) return false;
    return true;
}
uint64_t read64(const uint8_t * source) noexcept {
    uint64_t value = 0;
    for (size_t i = 0; i < 8; ++i) value |= uint64_t(source[i]) << (8 * i);
    return value;
}
void write64(uint8_t * destination, uint64_t value) noexcept {
    for (size_t i = 0; i < 8; ++i) destination[i] = uint8_t(value >> (8 * i));
}
constexpr CapabilityMask memory = bit(Capability::raw_scratch128);
constexpr CapabilityMask external = bit(Capability::ddr128);
constexpr CapabilityMask q8 = bit(Capability::q8_records);
constexpr CapabilityInfo capability_info[] = {
    {Capability::raw_scratch128, "raw128 scratch read/write", HardwarePath::experimental_memory_adapter,
        "Exclusive experimental adapter; production fused services use a different lane interpretation."},
    {Capability::q8_records, "canonical Q8 record read/write", HardwarePath::experimental_memory_adapter,
        "Whole272-bit records, disjoint input/output block ranges; no arbitrary-byte Q8 interface."},
    {Capability::ddr128, "aligned128-bit external transfers", HardwarePath::existing_transport_needs_attachment,
        "Host descriptors split4KiB/256-beat bursts; attachment, error propagation and fencing are not implemented here."},
    {Capability::rms_f32, "Prism F32 RMS normalization", HardwarePath::arithmetic_contract_not_qualified,
        "Experimental D2048 service preserves apply order; reused reducer/rsqrt and truncation differ from Prism. Model-slice error is characterized, not full-model qualified."},
    {Capability::projection_f32, "full2048-column F32 alpha/beta projections", HardwarePath::arithmetic_contract_not_qualified,
        "No independently callable F32 matrix service with explicit source/destination views."},
    {Capability::signed_fwht512, "signed normalized512-point Hadamard", HardwarePath::arithmetic_contract_not_qualified,
        "Experimental scratch-resident512 service preserves transform order but uses truncating arithmetic. Model-slice error is characterized; hardware timing is unqualified."},
    {Capability::prism_q8_pack, "Prism Q8_0 packing", HardwarePath::arithmetic_contract_not_qualified,
        "Experimental explicit-view packer reuses exact-ratio Q8 arithmetic, which differs from Prism's rounded F32 divisions even when sampled records match."},
    {Capability::projection_q2, "full2048-column Q2 projection with row slices", HardwarePath::arithmetic_contract_not_qualified,
        "Experimental K2048/M16 service and issue-packing helper reject code3. Fixed accumulation/truncating output differs from Prism; full grouped scheduling and DDR attachment remain."},
    {Capability::causal_conv4, "causal four-tap depthwise convolution", HardwarePath::arithmetic_contract_not_qualified,
        "No service for explicit channel history and sequential F32 four-tap accumulation."},
    {Capability::silu_f32, "Prism F32 SiLU", HardwarePath::arithmetic_contract_not_qualified,
        "Existing SwiGLU approximation does not establish the scalar exp/division numerical contract."},
    {Capability::l2_128, "128-value Q/K L2 normalization", HardwarePath::arithmetic_contract_not_qualified,
        "Needs1/max(sqrt(sum),epsilon); it is not RMS normalization with epsilon added."},
    {Capability::raw_gates, "alpha softplus/decay and beta sigmoid", HardwarePath::arithmetic_contract_not_qualified,
        "No raw-gate service; preserve stored A, bias, >20 branch and exp/log rounding."},
    {Capability::gdn128, "128-key gated-delta row update", HardwarePath::arithmetic_contract_not_qualified,
        "No recurrent engine; output uses updated F32 row before each token's persistence rounding."},
    {Capability::state_f16_rne, "packed IEEE F16 recurrent state", HardwarePath::arithmetic_contract_not_qualified,
        "Existing F16 widening flushes subnormals; canonical state codec must preserve them and reject nonfinite payloads."},
    {Capability::state_q16_row, "packed symmetric row-Q16 recurrent state", HardwarePath::arithmetic_contract_not_qualified,
        "No row-scale codec; preserve final encoded scale/codes at flush and canonical positive integer zero."},
    {Capability::gated_rms128, "128-value gated RMS normalization", HardwarePath::arithmetic_contract_not_qualified,
        "Needs complete128-value rows, stored norm multipliers and SiLU gate before512-wide output rotation."},
    {Capability::residual_add, "F32 residual addition", HardwarePath::arithmetic_contract_not_qualified,
        "Arithmetic leaves exist, but no qualified standalone explicit-view service is attached to this interface."},
};
static_assert(sizeof(capability_info) / sizeof(capability_info[0]) == size_t(Capability::count));

} // namespace

Status validate(const Request & request, Protocol protocol) noexcept {
    if (protocol != Protocol::legacy_v1 && protocol != Protocol::extended_q8_v2) return Status::operands;
    if (uint8_t(request.region) > uint8_t(Region::q8_output)) return Status::operands;
    const bool is_raw = raw(request.region);
    if ((!request.write && !zero(request.data.data(), request.data.size())) ||
        (is_raw && (request.token != 0 || request.block != 0 ||
                    !zero(request.data.data() + 16, payload_bytes - 16))) ||
        (!is_raw && request.byte_offset != 0)) return Status::operands;
    if (is_raw) {
        if (request.byte_offset & 15) return Status::alignment;
        if (request.byte_offset >= capacity(request.region)) return Status::bounds;
    } else if (request.token >= max_tokens || request.block >=
               (protocol == Protocol::extended_q8_v2 ? extended_q8_blocks_per_view : q8_blocks_per_view)) {
        return Status::bounds;
    }
    return Status::ok;
}
Status map(const Request & request, NativeAddress & output, Protocol protocol) noexcept {
    const Status status = validate(request, protocol);
    if (status != Status::ok) return status;
    NativeAddress result;
    if (raw(request.region)) {
        const uint32_t beat = request.byte_offset / 16;
        result.wave = (beat & 1) != 0;
        result.address = uint16_t(beat / 2);
        result.lane_mask = 15;
    } else {
        result.q8 = true;
        result.wave = request.token >= 4;
        const uint32_t output_base = protocol == Protocol::extended_q8_v2 ? extended_q8_output_base : q8_output_base;
        result.address = uint16_t((request.region == Region::q8_input ? q8_input_base : output_base) + request.block);
        result.lane_mask = uint8_t(1u << (request.token & 3));
    }
    output = result;
    return Status::ok;
}
uint64_t control(const Request & request, Protocol protocol) noexcept {
    return uint64_t(request.tag) | (uint64_t(request.byte_offset) << 32) |
        (uint64_t(request.block & 63) << 49) | (uint64_t(request.token) << 55) |
        (uint64_t(request.region) << 58) | (uint64_t(request.write) << 60) |
        (protocol == Protocol::extended_q8_v2 ? uint64_t(request.block >> 6) << 61 : 0);
}
Status encode(const Request & request, std::array<uint8_t, encoded_bytes> & output, Protocol protocol) noexcept {
    const Status status = validate(request, protocol);
    if (status != Status::ok) return status;
    std::array<uint8_t, encoded_bytes> result{};
    write64(result.data(), control(request, protocol));
    std::copy(request.data.begin(), request.data.end(), result.begin() + 8);
    output = result;
    return Status::ok;
}
Status decode(const uint8_t * bytes, size_t length, Request & output, Protocol protocol) noexcept {
    if (!bytes || length != encoded_bytes || !zero(bytes + 8 + payload_bytes, encoded_bytes - 8 - payload_bytes))
        return Status::operands;
    const uint64_t word = read64(bytes);
    if ((word >> 63) ||
        ((protocol != Protocol::extended_q8_v2 || !(word & (uint64_t(1) << 59))) && (word >> 61)))
        return Status::operands;
    Request result;
    result.tag = uint32_t(word);
    result.byte_offset = uint32_t((word >> 32) & 0x1ffff);
    result.block = uint16_t(((word >> 49) & 63) | ((word >> 61) & 3) * 64);
    result.token = uint8_t((word >> 55) & 7);
    result.region = Region((word >> 58) & 3);
    result.write = ((word >> 60) & 1) != 0;
    std::copy_n(bytes + 8, payload_bytes, result.data.data());
    const Status status = validate(result, protocol);
    if (status != Status::ok) return status;
    output = result;
    return Status::ok;
}
const char * statusName(Status status) noexcept {
    switch (status) {
        case Status::ok: return "ok";
        case Status::alignment: return "alignment";
        case Status::bounds: return "bounds";
        case Status::operands: return "operands";
    }
    return "unknown_status";
}

DdrError validate(const DdrTransfer & transfer) noexcept {
    if (!raw(transfer.region)) return DdrError::region;
    if (transfer.direction != Direction::load && transfer.direction != Direction::store)
        return DdrError::direction;
    if ((transfer.external_address & 15) || (transfer.scratch_offset & 15) || (transfer.byte_count & 15))
        return DdrError::alignment;
    if (transfer.byte_count == 0) return DdrError::zero_length;
    if (uint64_t(transfer.scratch_offset) + transfer.byte_count > capacity(transfer.region))
        return DdrError::scratch_bounds;
    constexpr uint64_t limit = uint64_t(1) << 40;
    if (transfer.external_address >= limit || transfer.byte_count > limit - transfer.external_address)
        return DdrError::external_bounds;
    return DdrError::ok;
}
DdrError Segments::reset(const DdrTransfer & transfer) noexcept {
    const DdrError error = validate(transfer);
    if (error != DdrError::ok) return error;
    transfer_ = transfer;
    offset_ = 0;
    initialized_ = true;
    return DdrError::ok;
}
bool Segments::next(DdrSegment & output) noexcept {
    if (!initialized_ || offset_ == transfer_.byte_count) return false;
    const uint64_t address = transfer_.external_address + offset_;
    const uint32_t bytes = std::min({transfer_.byte_count - offset_, uint32_t(4096), uint32_t(4096 - (address & 4095))});
    output = {transfer_.direction, transfer_.region, address, transfer_.scratch_offset + offset_, bytes,
              uint8_t(bytes / 16 - 1)};
    offset_ += bytes;
    return true;
}
DdrError beatRequest(const DdrSegment & segment, uint16_t beat, uint32_t tag,
                     const std::array<uint8_t, 16> & payload, Request & output) noexcept {
    const DdrTransfer transfer{segment.direction, segment.region, segment.external_address,
                               segment.scratch_offset, segment.byte_count};
    const DdrError error = validate(transfer);
    if (error != DdrError::ok) return error;
    if (segment.byte_count > 4096 || segment.byte_count > 4096 - (segment.external_address & 4095) ||
        uint32_t(segment.beats_minus_one) != segment.byte_count / 16 - 1 || beat >= segment.byte_count / 16)
        return DdrError::segment;
    Request result;
    result.tag = tag;
    result.region = segment.region;
    result.write = segment.direction == Direction::load;
    result.byte_offset = segment.scratch_offset + uint32_t(beat) * 16;
    if (result.write) std::copy(payload.begin(), payload.end(), result.data.begin());
    output = result;
    return DdrError::ok;
}

const CapabilityInfo * capabilities(size_t & count) noexcept {
    count = sizeof(capability_info) / sizeof(capability_info[0]);
    return capability_info;
}
CapabilityMask ioRequirements() noexcept { return memory | external; }
CapabilityMask requirements(Stage stage, StatePrecision precision) noexcept {
    if (precision != StatePrecision::f16 && precision != StatePrecision::q16_row) return 0;
    switch (stage) {
        case Stage::input_norm: return memory | external | bit(Capability::rms_f32);
        case Stage::input_rotation:
        case Stage::output_rotation:
            return memory | external | q8 | bit(Capability::signed_fwht512) | bit(Capability::prism_q8_pack);
        case Stage::qkv_projection:
        case Stage::z_projection:
        case Stage::output_projection:
            return memory | external | q8 | bit(Capability::projection_q2);
        case Stage::alpha_projection:
        case Stage::beta_projection: return memory | external | bit(Capability::projection_f32);
        case Stage::convolution: return memory | external | bit(Capability::causal_conv4);
        case Stage::silu: return memory | bit(Capability::silu_f32);
        case Stage::qk_l2: return memory | bit(Capability::l2_128);
        case Stage::gate_activation: return memory | external | bit(Capability::raw_gates);
        case Stage::recurrent:
            return memory | external | bit(Capability::gdn128) |
                bit(precision == StatePrecision::f16 ? Capability::state_f16_rne : Capability::state_q16_row);
        case Stage::gated_norm: return memory | external | bit(Capability::gated_rms128) | bit(Capability::silu_f32);
        case Stage::residual: return memory | bit(Capability::residual_add);
    }
    return 0;
}
const char * shapeContract(Stage stage) noexcept {
    switch (stage) {
        case Stage::input_norm: return "T<=8, width2048; residual->query, stored gamma2048";
        case Stage::input_rotation: return "512-wide signed FWHT groups; pack each32 values to Q8_0 input records";
        case Stage::qkv_projection: return "Full2048 input columns; Q/K/V each select512 rows at plane*2048+group*512";
        case Stage::z_projection: return "Full2048 input columns; select512 output rows for the current four heads";
        case Stage::alpha_projection:
        case Stage::beta_projection: return "Unrotated normalized2048 input, all16 F32 output rows, before input reuse";
        case Stage::convolution: return "1536 channels/group, four taps, three history samples; load/store three separate planes";
        case Stage::silu: return "Pointwise F32 SiLU over grouped Q/K/V, in place";
        case Stage::qk_l2: return "128-key rows for four Q and four K heads; V unchanged";
        case Stage::gate_activation: return "16 heads/token; stored A and dt bias; alpha/beta kept across groups";
        case Stage::recurrent: return "One head,16 value rows x128 keys; token tile1/4/8; round each token, retain final encoded bytes";
        case Stage::gated_norm: return "128-value RMS rows with stored shared gamma and corresponding SiLU Z gate";
        case Stage::output_rotation: return "Four complete heads form512-wide FWHT; assemble all64 Q8 blocks/token before projection";
        case Stage::output_projection: return "Full2048 packed input columns;512 output rows/group, no split dot accumulation";
        case Stage::residual: return "In-place2048-wide residual addition after all input uses finish";
    }
    return "unsupported stage";
}

} // namespace penzai::experimental::bonsai2::device
