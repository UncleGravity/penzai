#pragma once
// Shared simulation transport/profiling; the existing selected-row benchmark
// and the full four-head group exercise exactly the same RTL composition.
#include <functional>
// Real RTL arithmetic and RAMs. CPU work below supplies weights and independent
// stage-local/end-to-end references; it never supplies a computed RTL result.
#include "Vbonsai2_compute_sim.h"
#include "verilated.h"
#include "bonsai2_grouped_matmul_fixture.h"
#include "bonsai2_projection_fixture.h"
#include "../engine/experimental/bonsai2_arithmetic.h"
#include "../engine/experimental/bonsai2_device.h"

using namespace bonsai2_fixture;
namespace bd = b2::device;
namespace bp = bonsai2_projection_fixture;
using bonsai2_grouped_fixture::GroupedMatmuls;

static uint32_t bits(float value) { uint32_t b; std::memcpy(&b, &value, 4); return b; }
struct Metric {
    double squared = 0, reference_squared = 0, maximum = 0, reference_maximum = 0;
    uint64_t count = 0, different_bits = 0;
    void add(const float *actual, const float *reference, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            check(std::isfinite(actual[i]) && std::isfinite(reference[i]), "nonfinite comparison");
            const double delta = double(actual[i]) - reference[i];
            squared += delta * delta; reference_squared += double(reference[i]) * reference[i];
            maximum = std::max(maximum, std::abs(delta));
            reference_maximum = std::max(reference_maximum, std::abs(double(reference[i])));
            different_bits += bits(actual[i]) != bits(reference[i]); ++count;
        }
    }
    double relative() const { return std::sqrt(squared / std::max(reference_squared, 1e-30)); }
    void print(const char *name) const {
        std::printf("\"%s\":{\"values\":%llu,\"different_bits\":%llu,\"max_abs\":%.9g,\"relative_l2\":%.9g}",
            name, (unsigned long long)count, (unsigned long long)different_bits, maximum, relative());
    }
};
struct Descriptor {
    uint8_t op = 0, tokens = 1, source_region = 1, destination_region = 0, aux_region = 0;
    uint32_t source = 0, destination = 0, aux = 70000, stride = 128;
    uint8_t first_token = 0;
    uint8_t first_block = 0;
    uint16_t columns = 2048;
    bool l2 = false;
};
struct Profile {
    uint64_t active = 0, request = 0, outstanding = 0, internal = 0;
    uint64_t blocked_request = 0, blocked_response = 0, blocked_native = 0;
    uint64_t reads = 0, writes = 0, native_reads = 0, native_writes = 0;
    void print(const char *name) const {
        check(active == request + outstanding + internal, "profile cycle partition");
        check(reads == native_reads && writes == native_writes, "profile native transaction conservation");
        std::printf("\"%s\":{\"active_cycles\":%llu,\"request_cycles\":%llu,"
            "\"outstanding_cycles\":%llu,\"internal_cycles\":%llu,"
            "\"request_blocked_cycles\":%llu,\"response_blocked_cycles\":%llu,\"native_blocked_cycles\":%llu,"
            "\"reads\":%llu,\"writes\":%llu,\"native_reads\":%llu,\"native_writes\":%llu}",
            (name), (unsigned long long)active, (unsigned long long)request,
            (unsigned long long)outstanding, (unsigned long long)internal,
            (unsigned long long)blocked_request, (unsigned long long)blocked_response,
            (unsigned long long)blocked_native, (unsigned long long)reads, (unsigned long long)writes,
            (unsigned long long)native_reads, (unsigned long long)native_writes);
    }
};
struct Simulation {
    Vbonsai2_compute_sim rtl;
    uint64_t cycles = 0, reads = 0, writes = 0, operations = 0;
    uint64_t weight_beats = 0, weight_blocked = 0, weight_empty = 0;
    std::function<void(uint64_t)> access_observer;
    uint32_t next_tag = 1;
    bool stalls = true;
    bool computing = false;
    Descriptor active;
    uint32_t active_tag = 0;
    unsigned inflight = 0;
    std::array<Profile, 4> profile{};
    std::array<std::vector<uint8_t>, 4> expected;
    bd::Protocol protocol;
    size_t q8_row_bytes;
    explicit Simulation(bd::Protocol selected = bd::Protocol::legacy_v1)
        : protocol(selected), q8_row_bytes((selected==bd::Protocol::extended_q8_v2?256:64)*34) {
        if (const char *setting = std::getenv("BONSAI2_STALLS")) {
            check(std::strcmp(setting, "0") == 0 || std::strcmp(setting, "1") == 0, "BONSAI2_STALLS must be0 or1");
            stalls = std::strcmp(setting, "0") != 0;
        }
        expected[0].resize(98304, 0xa5); expected[1].resize(65536, 0xa5);
        expected[2].resize(8*q8_row_bytes, 0xa5); expected[3].resize(8*q8_row_bytes, 0xa5);
        rtl.rst_n = 0; prepare(); for (int i = 0; i < 4; ++i) tick();
        rtl.rst_n = 1; prepare(); tick();
    }
    void prepare() {
        rtl.allow_request = !stalls || cycles % 7 >= 2;
        rtl.allow_response = !stalls || cycles % 11 >= 3;
        rtl.clk = 0; rtl.eval();
    }
    void tick() {
        if (computing) {
            auto &p = profile[active.op];
            if (active.op == 3 && !rtl.done_valid) {
                weight_beats += rtl.weight_valid && rtl.weight_ready;
                weight_blocked += rtl.weight_valid && !rtl.weight_ready;
                weight_empty += !rtl.weight_valid && rtl.weight_ready;
            }
            if (!rtl.done_valid) {
                ++p.active;
                // Exclusive buckets at the start of the cycle. Outstanding
                // includes both native latency and deliberately held replies.
                if (inflight) ++p.outstanding;
                else if (rtl.trace_pending) ++p.request;
                else ++p.internal;
                p.blocked_request += rtl.trace_request_blocked;
                p.blocked_response += rtl.trace_response_blocked;
                p.blocked_native += rtl.trace_native_blocked;
                p.native_reads += rtl.trace_native_read;
                p.native_writes += rtl.trace_native_write;
            }
            if (rtl.trace_request) {
                if ((rtl.trace_control >> 60) & 1) ++p.writes; else ++p.reads;
                ++inflight;
            }
            if (rtl.trace_response) {
                check(inflight != 0, "unsolicited scratch response");
                --inflight;
            }
            check(inflight <= 1, "serial service issued multiple outstanding requests");
        }
        if (rtl.trace_request) {
            if (computing) {
                checkAccess(rtl.trace_control);
                if (access_observer) access_observer(rtl.trace_control);
            }
            if ((rtl.trace_control >> 60) & 1) ++writes; else ++reads;
        }
        rtl.clk = 1; rtl.eval(); rtl.clk = 0; rtl.eval();
        ++cycles; prepare();
    }
    void checkAccess(uint64_t control) const {
        const uint8_t region = uint8_t(control >> 58) & 3;
        const bool writing = (control >> 60) & 1;
        const uint32_t offset = uint32_t(control >> 32) & 0x1ffff;
        const uint8_t token = uint8_t(control >> 55) & 7;
        const unsigned block = unsigned((control >> 49) & 63) | unsigned((control >> 61) & 3)*64;
        check(uint32_t(control) == active_tag, "scratch command tag not bound to operation");
        auto span = [&](uint8_t r, uint32_t first, uint32_t bytes) {
            return region == r && region < 2 && offset >= first && offset + 16 <= first + bytes;
        };
        bool allowed = false;
        switch (active.op) {
            case 0:
                allowed = writing ? span(active.destination_region, active.destination, active.tokens * active.columns * 4) :
                    span(active.source_region, active.source, active.tokens * active.columns * 4) ||
                    (!active.l2 && span(active.aux_region, active.aux, active.columns * 4));
                break;
            case 1:
                allowed = span(active.destination_region, active.destination, 2048) ||
                    (!writing && (span(active.source_region, active.source, 2048) || span(active.aux_region, active.aux, 2048)));
                break;
            case 2:
                allowed = writing ? region == active.destination_region && region >= 2 && offset == 0 &&
                    token >= active.first_token && token < active.first_token + active.tokens && block >= active.first_block && block < active.first_block + active.columns/32 :
                    span(active.source_region, active.source, active.tokens * active.columns * 4);
                break;
            case 3:
                if (writing) {
                    for (uint8_t t = 0; t < active.tokens; ++t)
                        allowed |= span(0, active.destination + t * active.stride, 64);
                } else allowed = region == active.source_region && region >= 2 && offset == 0 && token < active.tokens && block < active.columns/32;
                break;
        }
        check(allowed, "compute scratch access escaped descriptor footprint");
    }
    template<class T> static void put(T &target, const uint8_t *data, size_t n) {
        std::fill_n(target.data(), (n + 3) / 4, 0u);
        for (size_t i = 0; i < n; ++i) target[i / 4] |= uint32_t(data[i]) << (8 * (i % 4));
    }
    template<class T> static void get(const T &source, uint8_t *data, size_t n) {
        for (size_t i = 0; i < n; ++i) data[i] = uint8_t(source[i / 4] >> (8 * (i % 4)));
    }
    std::array<uint8_t, 34> transaction(bd::Request request) {
        check(!rtl.busy, "host transfer while computation owns scratch");
        request.tag = next_tag++;
        check(bd::validate(request,protocol) == bd::Status::ok, "invalid test scratch request");
        rtl.host_req_control = bd::control(request,protocol);
        put(rtl.host_req_data, request.data.data(), 34);
        rtl.host_req_valid = 1; rtl.host_rsp_ready = 0; prepare();
        unsigned timeout = 0;
        while (!rtl.host_req_ready) { check(++timeout < 200, "host request timeout"); tick(); }
        tick(); rtl.host_req_valid = 0; prepare();
        while (!rtl.host_rsp_valid) { check(++timeout < 200, "host response timeout"); tick(); }
        check(rtl.host_rsp_tag == request.tag && rtl.host_rsp_status == 0, "host response identity/status");
        std::array<uint8_t, 34> result{};
        get(rtl.host_rsp_data, result.data(), 34);
        rtl.host_rsp_ready = 1; prepare(); tick(); rtl.host_rsp_ready = 0; prepare();
        return result;
    }
    static size_t unit(uint8_t region) { return region < 2 ? 16 : 34; }
    bd::Request address(uint8_t region, size_t offset) const {
        bd::Request request; request.region = bd::Region(region);
        if (region < 2) request.byte_offset = uint32_t(offset);
        else { request.token = uint8_t(offset / q8_row_bytes); request.block = uint16_t(offset % q8_row_bytes / 34); }
        return request;
    }
    void write(uint8_t region, size_t offset, const void *data, size_t bytes) {
        check(offset % unit(region) == 0 && bytes % unit(region) == 0 &&
            offset + bytes <= expected[region].size(), "write test span");
        const auto *source = static_cast<const uint8_t *>(data);
        for (size_t i = 0; i < bytes; i += unit(region)) {
            auto request = address(region, offset + i); request.write = true;
            std::copy_n(source + i, unit(region), request.data.data());
            const auto result = transaction(request);
            check(std::all_of(result.begin(), result.end(), [](uint8_t b) { return b == 0; }), "write acknowledgment data");
        }
        std::memmove(expected[region].data() + offset, data, bytes);
    }
    std::vector<uint8_t> read(uint8_t region, size_t offset, size_t bytes, bool adopt = false) {
        check(offset % unit(region) == 0 && bytes % unit(region) == 0 &&
            offset + bytes <= expected[region].size(), "read test span");
        std::vector<uint8_t> result(bytes);
        for (size_t i = 0; i < bytes; i += unit(region)) {
            const auto data = transaction(address(region, offset + i));
            std::copy_n(data.begin(), unit(region), result.begin() + i);
            if (region < 2) check(std::all_of(data.begin() + 16, data.end(), [](uint8_t b) { return b == 0; }),
                                   "raw response high bytes");
        }
        if (adopt) std::copy(result.begin(), result.end(), expected[region].begin() + offset);
        return result;
    }
    Vec floats(uint8_t region, size_t offset, size_t count, bool adopt = true) {
        auto data = read(region, offset, count * 4, adopt);
        Vec result(count); std::memcpy(result.data(), data.data(), data.size()); return result;
    }
    void initialize() {
        for (uint8_t region = 0; region < 4; ++region) {
            std::fill(expected[region].begin(), expected[region].end(), 0xa5);
            write(region, 0, expected[region].data(), expected[region].size());
        }
    }
    void verifyUntouched() {
        for (uint8_t region = 0; region < 4; ++region)
            check(read(region, 0, expected[region].size()) == expected[region], "scratch canary/readonly data corrupted");
    }
    void configure(const Descriptor &d, uint32_t tag) {
        rtl.cfg_op = d.op; rtl.cfg_tag = tag; rtl.cfg_tokens = d.tokens;
        rtl.cfg_columns = d.columns;
        rtl.cfg_first_block = d.first_block;
        rtl.cfg_l2 = d.l2;rtl.cfg_epsilon = bits(d.l2?1e-12f:1e-6f);
        rtl.cfg_source_region = d.source_region; rtl.cfg_source_offset = d.source;
        rtl.cfg_destination_region = d.destination_region; rtl.cfg_destination_offset = d.destination;
        rtl.cfg_aux_region = d.aux_region; rtl.cfg_aux_offset = d.aux;
        rtl.cfg_output_stride = d.stride; rtl.cfg_first_token = d.first_token;
    }
    uint64_t run(const Descriptor &d, const bp::Weights *weights = nullptr, uint8_t expected_status = 0) {
        return runStream(d,weights?weights->data():nullptr,weights?weights->size():0,expected_status);
    }
    uint64_t runStream(const Descriptor &d,const bp::Beat *weights,size_t weight_count,uint8_t expected_status=0) {
        check(!rtl.busy, "overlapping arithmetic operations");
        const auto begin = cycles, before_io = reads + writes;
        const uint32_t tag = next_tag++;
        configure(d, tag); rtl.cfg_valid = 1; rtl.done_ready = 0; prepare();
        unsigned timeout = 0;
        while (!rtl.cfg_ready) { check(++timeout < 100, "compute command timeout"); tick(); }
        check(inflight == 0, "previous command left a scratch request pending");
        active = d; active_tag = tag; computing = true;
        tick(); rtl.cfg_valid = 0;
        // Prove that a command owns a captured descriptor, not mutable cfg wires.
        configure({}, 0xdeadbeef); prepare();
        size_t sent = 0;
        while (!rtl.done_valid) {
            check(cycles - begin < 3000000, "compute completion timeout");
            if (weights && !rtl.weight_valid && sent < weight_count && (!stalls || cycles % 5 != 2)) {
                put(rtl.weight_data, weights[sent].data(), 64);
                rtl.weight_valid = 1; rtl.weight_last = sent + 1 == weight_count; prepare();
            }
            check(!rtl.host_req_ready && !rtl.cfg_ready, "compute lost exclusive scratch ownership");
            const bool accepted = rtl.weight_valid && rtl.weight_ready;
            tick();
            if (accepted) { ++sent; rtl.weight_valid = 0; prepare(); }
        }
        if(rtl.done_tag!=tag || rtl.done_status!=expected_status)
            std::fprintf(stderr,"compute op%u cols%u tokens%u got tag%u status%u expected tag%u status%u\n",d.op,d.columns,d.tokens,rtl.done_tag,rtl.done_status,tag,expected_status);
        check(rtl.done_tag == tag && rtl.done_status == expected_status, "compute status/tag mismatch");
        check(inflight == 0, "compute completed before scratch acknowledgment");
        if (weights && expected_status == 0) check(sent == weight_count, "projection weight stream incomplete");
        const auto held_io = reads + writes;
        for (int i = 0; i < 7; ++i) {
            tick();
            check(rtl.done_valid && rtl.done_tag == tag && rtl.done_status == expected_status &&
                !rtl.cfg_ready && !rtl.host_req_ready && reads + writes == held_io,
                "held completion changed or released ownership");
        }
        rtl.done_ready = 1; prepare(); tick(); rtl.done_ready = 0;
        computing = false;
        rtl.weight_valid = 0; rtl.weight_last = 0; prepare();
        if (expected_status == 0) {
            const uint64_t expected_io = d.op == 0 ? (d.columns/4)*(d.l2?4:5)*d.tokens : d.op == 1 ? (rtl.variant_tile ? 384 : 2688) :
                d.op == 2 ? (d.columns/32)*9*d.tokens : (d.columns/32+4)*d.tokens;
            check(reads + writes - before_io == expected_io, "compute scratch access count changed");
        }
        ++operations;
        return cycles - begin;
    }
};

static void saveOutput(const std::string &name, const void *data, size_t bytes) {
    if (const char *directory = std::getenv("BONSAI2_OUTPUT_DIR")) {
        std::filesystem::create_directories(directory);
        std::ofstream output(std::filesystem::path(directory) / name, std::ios::binary);
        check(bool(output.write(static_cast<const char *>(data), bytes)), "cannot save measured RTL output");
    }
}

static std::vector<uint8_t> quantize(const Vec &input, GroupedMatmuls &matmuls) {
    std::vector<uint8_t> output(input.size() / 32 * 34);
    for (size_t i = 0; i < input.size(); i += 512)
        check(GroupedMatmuls::quantize(&matmuls, input.data() + i, 512, output.data() + i / 32 * 34), "CPU Q8 packing failed");
    return output;
}
static Vec dequantize(const std::vector<uint8_t> &input) {
    Vec output(input.size() / 34 * 32);
    const auto *traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
    check(traits && traits->to_float, "missing Q8 decoder");
    traits->to_float(input.data(), output.data(), int64_t(output.size()));
    return output;
}
static void rotate(Vec &values, const b2::Weights &weights) {
    for (size_t i = 0; i < values.size(); i += 512)
        b2::arithmetic::rotateBlock(values.data() + i, values.data() + i, weights.signs2048.data + i % 2048);
}
