#pragma once

#include "bonsai2_bounded.h"

#include <array>

// Experimental simulation contract, separate from installed Program/EXEC_TILE.
// It exposes memory access only. Arithmetic requirements below are deliberately
// not executable device opcodes or a claim of complete Bonsai2 hardware support.
namespace penzai::experimental::bonsai2::device {

constexpr uint32_t protocol_version = 1;
constexpr size_t encoded_bytes = 64;
constexpr size_t payload_bytes = 34;
constexpr uint32_t query_capacity = 96 * 1024;
constexpr uint32_t residual_capacity = 64 * 1024;
constexpr uint32_t q8_blocks_per_view = 64;
constexpr uint32_t q8_input_base = 0, q8_output_base = 64;
// Version is negotiated out of band; a v1 output request is not layout
// compatible with v2 despite having the same low-block control bits.
enum class Protocol : uint8_t { legacy_v1 = 1, extended_q8_v2 = 2 };
constexpr uint32_t extended_q8_protocol_version = 2;
constexpr uint32_t extended_q8_blocks_per_view = 256;
constexpr uint32_t extended_q8_output_base = 256;

enum class Region : uint8_t { query = 0, residual = 1, q8_input = 2, q8_output = 3 };
enum class Status : uint8_t { ok = 0, alignment = 1, bounds = 2, operands = 3 };
struct Request {
    uint32_t tag = 0;
    Region region = Region::query;
    bool write = false;
    uint32_t byte_offset = 0;
    uint8_t token = 0;
    uint16_t block = 0; // Wide enough to reject one-past-v2 before encoding.
    std::array<uint8_t, payload_bytes> data{};
};
struct NativeAddress {
    bool q8 = false;
    bool wave = false;
    uint16_t address = 0;
    uint8_t lane_mask = 0;
};
// Raw128: beat=offset/16, wave=beat&1, native_address=beat/2, lanes=1111.
// Q8: complete272-bit records only; wave=token/4, lane=token%4, native block
// base=0(input) or64(output). No arbitrary byte access or read/modify/write.
// Exclusive adapter ownership is required: this flat raw layout must not be
// mixed with the production services' token-lane interpretation.
Status validate(const Request & request, Protocol protocol = Protocol::legacy_v1) noexcept;
Status map(const Request & request, NativeAddress & output, Protocol protocol = Protocol::legacy_v1) noexcept;

// Canonical little-endian64B record: control8 + payload34 + zero padding22.
// control: tag[31:0], offset[48:32], block[54:49], token[57:55],
// region[59:58], write[60]. V1 reserves[63:61]; v2 Q8 uses[62:61] for
// block[7:6] and reserves bit63. Raw commands reserve[63:61] in both versions.
// V2 Q8 views have256 blocks at native bases0/256. Payload byte0 is RTL bits[7:0].
// Reads have zero payload. Raw writes use first16 bytes, with high18 zero.
// Raw token/block and Q8 byte_offset must be zero. Error priority matches RTL:
// bad operands first, then alignment, then bounds. Failure leaves output alone.
Status encode(const Request & request, std::array<uint8_t, encoded_bytes> & output,
              Protocol protocol = Protocol::legacy_v1) noexcept;
Status decode(const uint8_t * bytes, size_t length, Request & output,
              Protocol protocol = Protocol::legacy_v1) noexcept;
uint64_t control(const Request & validated_request, Protocol protocol = Protocol::legacy_v1) noexcept;
const char * statusName(Status status) noexcept;

enum class Direction : uint8_t { load = 0, store = 1 };
enum class DdrError : uint8_t {
    ok, region, direction, alignment, zero_length, scratch_bounds, external_bounds, segment,
};
struct DdrTransfer {
    Direction direction = Direction::load;
    Region region = Region::query; // Raw query/residual only; Q8 stays record-addressed.
    uint64_t external_address = 0; // Explicit modeled40-bit address, not a host pointer.
    uint32_t scratch_offset = 0, byte_count = 0;
};
struct DdrSegment {
    Direction direction = Direction::load;
    Region region = Region::query;
    uint64_t external_address = 0;
    uint32_t scratch_offset = 0, byte_count = 0;
    uint8_t beats_minus_one = 0;
};
DdrError validate(const DdrTransfer & transfer) noexcept;
// Bounded, allocation-free plan for existing128-bit DDR transport. The plan is
// not connected to production AXI in this milestone. It splits at4KiB and
//256-beat limits and never pads data or crosses scratch bounds.
class Segments {
public:
    DdrError reset(const DdrTransfer & transfer) noexcept;
    bool next(DdrSegment & output) noexcept;
private:
    DdrTransfer transfer_{};
    uint32_t offset_ = 0;
    bool initialized_ = false;
};
// Convert one segment beat into a scratch request. A DDR load writes its16B
// payload; a DDR store issues a scratch read and ignores payload. Host simulation
// may replay these requests; real DMA completion/fencing remains separate.
DdrError beatRequest(const DdrSegment & segment, uint16_t beat, uint32_t tag,
                     const std::array<uint8_t, 16> & payload, Request & output) noexcept;

enum class Capability : uint8_t {
    raw_scratch128, q8_records, ddr128,
    rms_f32, projection_f32, signed_fwht512, prism_q8_pack, projection_q2,
    causal_conv4, silu_f32, l2_128, raw_gates, gdn128,
    state_f16_rne, state_q16_row, gated_rms128, residual_add, count,
};
enum class HardwarePath : uint8_t {
    experimental_memory_adapter,
    existing_transport_needs_attachment,
    arithmetic_contract_not_qualified,
};
struct CapabilityInfo {
    Capability capability;
    const char * name;
    HardwarePath path;
    const char * gap;
};
using CapabilityMask = uint64_t;
constexpr CapabilityMask bit(Capability capability) noexcept {
    return static_cast<uint8_t>(capability) < static_cast<uint8_t>(Capability::count) ?
        CapabilityMask(1) << static_cast<uint8_t>(capability) : 0;
}
const CapabilityInfo * capabilities(size_t & count) noexcept;
// Covers every Stage of the bounded attention block (FFN excluded), including
// the Q8 packing following input/output rotation and packed-state persistence.
// Unsupported precision/stage returns zero. Model IO/coefficient/history/state
// transfers additionally require ioRequirements(). This is a finite capability
// audit, not an instruction scheduler or a generic graph compiler.
CapabilityMask requirements(Stage stage, StatePrecision precision) noexcept;
CapabilityMask ioRequirements() noexcept;
const char * shapeContract(Stage stage) noexcept;

} // namespace penzai::experimental::bonsai2::device
