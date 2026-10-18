#pragma once
// Shared test-only packed storage, guarded buffers and transfer audit.
#include "../engine/experimental/bonsai2_packed.h"
#include "bonsai2_sequence_fixture.h"

namespace bonsai2_packed_fixture {
using namespace bonsai2_sequence_fixture;

// Host payloads are 16B-aligned and guarded. The modeled external DDR address
// separately ends in 0xff0 to force 4KiB splitting; local staging virtual pages
// have no bearing on the modeled external bus.
struct GuardedBytes {
    std::vector<uint8_t> backing;
    uint8_t *payload;
    size_t bytes;
    explicit GuardedBytes(size_t size) : backing(size + 8192, 0xa5), bytes(size) {
        const uintptr_t aligned = (reinterpret_cast<uintptr_t>(backing.data()) + 4095) & ~uintptr_t(4095);
        payload = reinterpret_cast<uint8_t *>(aligned + 16);
        std::fill_n(payload, bytes, uint8_t(0));
    }
    void verify() const {
        for (const auto *p = backing.data(); p < payload; ++p)
            check(*p == 0xa5, "leading byte canary changed");
        for (const auto *p = payload + bytes; p < backing.data() + backing.size(); ++p)
            check(*p == 0xa5, "trailing byte canary changed");
    }
};
struct GuardedFloats {
    Vec backing;
    size_t count;
    explicit GuardedFloats(size_t count) : backing(count + 32, -12345.25f), count(count) {
        std::fill_n(data(), count, 0.0f);
    }
    float *data() { return backing.data() + 16; }
    void verify() const {
        for (size_t i = 0; i < 16; ++i)
            check(backing[i] == -12345.25f && backing[backing.size() - 1 - i] == -12345.25f,
                  "float canary changed");
    }
};
static void exact(const float *actual, const float *expected, size_t count, const char *message) {
    check(std::memcmp(actual, expected, count * sizeof(float)) == 0, message);
}
struct TransferAudit {
    GuardedBytes &state, &staging;
    uint64_t external_base;
    std::vector<uint32_t> reads, writes;
    uint64_t read_bytes = 0, write_bytes = 0, calls = 0, page_ends = 0;
    uint32_t reads_seen = 0, writes_seen = 0, fail_read = 0, fail_write = 0;
    bool failed = false;
    uint32_t failure_mode = 0; // 0=partial copy, 1=zero return, 2=invalid over-report
    TransferAudit(GuardedBytes &state, GuardedBytes &staging, uint64_t external_base)
        : state(state), staging(staging), external_base(external_base), reads(state.bytes / 16),
          writes(state.bytes / 16) {}
    void begin() {
        std::fill(reads.begin(), reads.end(), 0);
        std::fill(writes.begin(), writes.end(), 0);
        read_bytes = write_bytes = calls = page_ends = 0;
        reads_seen = writes_seen = 0;
        failed = false;
    }
    size_t copy(bool write, const void *source, void *destination, uint64_t external_address,
                size_t state_offset, size_t staging_offset, size_t bytes) {
        check(!failed, "transfer called after partial failure");
        check(bytes && bytes <= 4096 && bytes % 16 == 0 && state_offset <= state.bytes &&
                  bytes <= state.bytes - state_offset && staging_offset <= staging.bytes &&
                  bytes <= staging.bytes - staging_offset,
              "transfer descriptor out of bounds");
        check(source == (write ? staging.payload + staging_offset : state.payload + state_offset) &&
                  destination == (write ? state.payload + state_offset : staging.payload + staging_offset),
              "transfer pointers disagree with offsets");
        const auto src = reinterpret_cast<uintptr_t>(source), dst = reinterpret_cast<uintptr_t>(destination);
        check(src % 16 == 0 && dst % 16 == 0 && external_address == external_base + state_offset &&
                  external_address % 16 == 0 && external_address < (uint64_t(1) << 40) &&
                  external_address / 4096 == (external_address + bytes - 1) / 4096,
              "transfer alignment or 4KiB boundary violation");
        ++calls;
        page_ends += (external_address + bytes) % 4096 == 0;
        const bool inject = write ? (++writes_seen == fail_write) : (++reads_seen == fail_read);
        if (inject && failure_mode != 0) {
            failed = true;
            return failure_mode == 1 ? 0 : bytes + 1;
        }
        const size_t copied = inject ? bytes / 2 : bytes;
        std::memcpy(destination, source, copied);
        (write ? write_bytes : read_bytes) += copied;
        if (inject) {
            failed = true;
            return copied;
        }
        auto &coverage = write ? writes : reads;
        for (size_t beat = state_offset / 16; beat < (state_offset + bytes) / 16; ++beat)
            ++coverage[beat];
        return copied;
    }
    void verify(uint32_t groups) const {
        check(!failed && read_bytes == uint64_t(groups) * state.bytes && write_bytes == read_bytes,
              "transfer copied byte count mismatch");
        check(std::all_of(reads.begin(), reads.end(), [=](uint32_t count) { return count == groups; }) &&
                  std::all_of(writes.begin(), writes.end(), [=](uint32_t count) { return count == groups; }),
              "transfer coverage has a gap or duplicate");
        state.verify();
        staging.verify();
    }
};
struct Packed {
    static constexpr uint64_t external_base = 0x1fff0;
    b2::StatePrecision precision;
    GuardedBytes encoded, staging;
    GuardedFloats conv{b2::conv_state_elements};
    GuardedFloats scratch;
    GuardedFloats output{8 * b2::hidden};
    b2::State state;
    TransferAudit audit;
    explicit Packed(b2::StatePrecision precision)
        : precision(precision), encoded(b2::packedStateSize(precision)),
          staging(b2::packedStagingSize(precision, 128)),
          scratch((b2::scratchSize(8, {precision, 8, 128}) + 3) / 4), audit(encoded, staging, external_base) {
        check(encoded.bytes == (precision == b2::StatePrecision::f16 ? 524288 : 532480),
              "packed state size disagrees with row layout");
        reset();
    }
    static size_t transfer(void *user, const b2::TransferDescriptor &t) noexcept {
        check(t.direction == b2::TransferDirection::load || t.direction == b2::TransferDirection::store,
              "unknown transfer direction");
        return static_cast<TransferAudit *>(user)->copy(t.direction == b2::TransferDirection::store, t.source,
                                                        t.destination, t.external_address, t.state_offset,
                                                        t.tile_offset, t.byte_count);
    }
    b2::PackedExecution execution() { return {{staging.payload, staging.bytes}, {&audit, transfer}}; }
    void reset() {
        check(b2::resetPacked(state, {conv.data(), conv.count}, {encoded.payload, encoded.bytes}, precision,
                              external_base) == b2::Status::ok,
              "packed reset failed");
        check(state.storage == b2::StateStorage::packed && !state.recurrent.data &&
                  state.recurrent.count == 0,
              "packed state retained full F32 backing");
        audit.fail_read = audit.fail_write = audit.failure_mode = 0;
        audit.begin();
        check(
            std::all_of(encoded.payload, encoded.payload + encoded.bytes, [](uint8_t x) { return x == 0; }) &&
                std::all_of(conv.data(), conv.data() + conv.count, [](float x) { return x == 0; }),
            "reset did not zero both states");
    }
    void verify() const {
        encoded.verify();
        staging.verify();
        conv.verify();
        scratch.verify();
        output.verify();
    }
    b2::Request request(const Reference &reference, uint32_t position, uint32_t tokens) {
        return {{reference.input.data() + position * b2::hidden, size_t(tokens) * b2::hidden},
                {output.data(), size_t(tokens) * b2::hidden},
                tokens,
                position,
                {scratch.data(), scratch.count * sizeof(float)}};
    }
    void decode(Vec &decoded) const {
        check(decoded.size() == b2::recurrent_state_elements, "decode fixture wrong size");
        const size_t bytes = b2::stateRowStorageBytes(precision);
        for (size_t row = 0; row < b2::heads * b2::head_width; ++row)
            check(b2::decodePackedRow(encoded.payload + row * bytes, decoded.data() + row * b2::head_width,
                                      precision),
                  "packed state decode failed");
    }
    void verifyCounters() const {
        const auto &t = state.last_transfers;
        check(t.read_bytes == audit.read_bytes && t.write_bytes == audit.write_bytes &&
                  t.attempted_descriptors == audit.calls &&
                  t.completed_descriptors == audit.calls - (audit.failed ? 1 : 0),
              "published transfer counters disagree with copied bytes");
    }
};

} // namespace bonsai2_packed_fixture
