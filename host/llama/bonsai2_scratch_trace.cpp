// Replay real bounded-runner scratch checkpoints in RTL. Arithmetic remains CPU
// reference work; these commands do not implement arithmetic or an AXI master.
#include "bonsai2_grouped_matmul_fixture.h"
#include "bonsai2_packed_fixture.h"
#include "../engine/experimental/bonsai2_device.h"

using namespace bonsai2_packed_fixture;
namespace bb = b2::bounded;
namespace bd = b2::device;
using bonsai2_grouped_fixture::GroupedMatmuls;

struct ScratchTrace {
    struct View {
        bd::Region region;
        uint8_t *data;
        size_t bytes, unit;
        std::vector<uint8_t> shadow;
    };
    GuardedFloats query{bb::query_bytes / 4}, residual{bb::residual_elements};
    GuardedBytes input{bb::q8_buffer_bytes}, output{bb::q8_buffer_bytes};
    std::array<View, 4> views;
    GroupedMatmuls grouped;
    FILE *file;
    uint64_t commands = 0, reads = 0, writes = 0, raw = 0, q8 = 0, checkpoints = 0;
    uint64_t transfer_calls[2]{}, transfer_bytes[2][2]{};
    std::array<uint64_t, stage_count> stages{};

    explicit ScratchTrace(const std::filesystem::path &path)
        : views{{{bd::Region::query, reinterpret_cast<uint8_t *>(query.data()), bb::query_bytes, 16, {}},
                 {bd::Region::residual, reinterpret_cast<uint8_t *>(residual.data()),
                  bb::residual_elements * 4, 16, {}},
                 {bd::Region::q8_input, input.payload, input.bytes, 34, {}},
                 {bd::Region::q8_output, output.payload, output.bytes, 34, {}}}},
          file(std::fopen(path.c_str(), "wb")) {
        check(file, "cannot open RTL trace");
        std::fill_n(query.data(), query.count, -12345.25f);
        std::fill_n(residual.data(), residual.count, -12345.25f);
        std::fill_n(input.payload, input.bytes, uint8_t(0xa5));
        std::fill_n(output.payload, output.bytes, uint8_t(0xa5));
        for (auto &view : views) {
            view.shadow.assign(view.data, view.data + view.bytes);
            for (size_t offset = 0; offset < view.bytes; offset += view.unit)
                write(view, offset);
        }
    }
    ~ScratchTrace() { if (file) std::fclose(file); }
    static void hex(char *out, const uint8_t *bytes, size_t n) {
        constexpr char digits[] = "0123456789abcdef";
        for (size_t i = 0; i < n; ++i) {
            const uint8_t value = bytes[n - i - 1];
            out[2 * i] = digits[value >> 4];
            out[2 * i + 1] = digits[value & 15];
        }
    }
    void emit(bd::Request request, const uint8_t *expected = nullptr, size_t bytes = 0) {
        check(commands < UINT32_MAX, "RTL trace tag overflow");
        request.tag = uint32_t(++commands);
        std::array<uint8_t, bd::encoded_bytes> encoded{};
        check(bd::encode(request, encoded) == bd::Status::ok, "trace emitted invalid command");
        std::array<uint8_t, bd::payload_bytes> response{};
        if (expected) std::copy_n(expected, bytes, response.data());
        // control16 payload68 expected_status2 expected_data68, MSB-first hex.
        char line[159];
        hex(line, encoded.data(), 8); line[16] = ' ';
        hex(line + 17, request.data.data(), 34); line[85] = ' ';
        line[86] = line[87] = '0'; line[88] = ' ';
        hex(line + 89, response.data(), 34); line[157] = '\n';
        check(std::fwrite(line, 1, 158, file) == 158, "cannot write RTL trace");
        (request.write ? writes : reads)++;
        (request.region == bd::Region::query || request.region == bd::Region::residual ? raw : q8)++;
    }
    bd::Request address(const View &view, size_t offset) {
        check(offset % view.unit == 0 && offset < view.bytes, "invalid trace native address");
        bd::Request request;
        request.region = view.region;
        if (view.unit == 16) request.byte_offset = uint32_t(offset);
        else {
            request.token = uint8_t(offset / bb::q8_row_bytes);
            request.block = uint8_t(offset % bb::q8_row_bytes / 34);
        }
        return request;
    }
    void read(View &view, size_t offset) { emit(address(view, offset), view.data + offset, view.unit); }
    void write(View &view, size_t offset) {
        auto request = address(view, offset);
        request.write = true;
        std::copy_n(view.data + offset, view.unit, request.data.data());
        emit(request);
        read(view, offset);
    }
    // Publish CPU-produced changes only at observed/callback boundaries. This is
    // deliberately not a trace of every scalar arithmetic operand access.
    void sync() {
        ++checkpoints;
        for (auto &view : views)
            for (size_t offset = 0; offset < view.bytes; offset += view.unit)
                if (std::memcmp(view.data + offset, view.shadow.data() + offset, view.unit)) {
                    write(view, offset);
                    std::memcpy(view.shadow.data() + offset, view.data + offset, view.unit);
                }
    }
    View &locate(const void *pointer, size_t bytes, size_t &offset) {
        const auto p = reinterpret_cast<uintptr_t>(pointer);
        for (auto &view : views) {
            const auto base = reinterpret_cast<uintptr_t>(view.data);
            if (p >= base && p - base <= view.bytes && bytes <= view.bytes - (p - base)) {
                offset = p - base;
                check(offset % view.unit == 0 && bytes % view.unit == 0, "partial native trace access");
                return view;
            }
        }
        check(false, "trace access outside declared scratch");
        return views[0];
    }
    void inspect(const void *pointer, size_t bytes) {
        size_t offset = 0;
        auto &view = locate(pointer, bytes, offset);
        for (size_t i = 0; i < bytes; i += view.unit) read(view, offset + i);
    }
    static bool quantize(void *user, const float *src, uint32_t n, void *dst) noexcept {
        auto &self = *static_cast<ScratchTrace *>(user);
        self.sync(); self.inspect(src, n * 4);
        const bool ok = GroupedMatmuls::quantize(&self.grouped, src, n, dst);
        self.sync();
        return ok;
    }
    static bool q2Project(void *user, const b2::Matrix &matrix, const void *src, size_t src_stride,
                          uint32_t tokens, uint32_t first, uint32_t count, float *dst,
                          size_t dst_stride) noexcept {
        auto &self = *static_cast<ScratchTrace *>(user);
        self.sync();
        for (uint32_t t = 0; t < tokens; ++t)
            self.inspect(static_cast<const uint8_t *>(src) + t * src_stride, bb::q8_row_bytes);
        const bool ok = GroupedMatmuls::projectQ2(&self.grouped, matrix, src, src_stride, tokens,
                                                 first, count, dst, dst_stride);
        self.sync();
        return ok;
    }
    static bool f32Project(void *user, const b2::Matrix &matrix, const float *src, size_t src_stride,
                           uint32_t tokens, float *dst, size_t dst_stride) noexcept {
        auto &self = *static_cast<ScratchTrace *>(user);
        self.sync();
        for (uint32_t t = 0; t < tokens; ++t) self.inspect(src + t * src_stride, b2::hidden * 4);
        const bool ok = GroupedMatmuls::projectF32(&self.grouped, matrix, src, src_stride,
                                                  tokens, dst, dst_stride);
        self.sync();
        return ok;
    }
    static void observe(void *user, const bb::Observation &observation) noexcept {
        auto &self = *static_cast<ScratchTrace *>(user);
        self.sync();
        ++self.stages[size_t(observation.stage)];
        for (uint32_t t = 0; t < observation.tokens; ++t)
            self.inspect(observation.data + t * observation.token_stride, observation.channels * 4);
    }
    static size_t transfer(void *user, bb::Region region, const b2::TransferDescriptor &descriptor) noexcept {
        auto &self = *static_cast<ScratchTrace *>(user);
        self.sync();
        const bool load = descriptor.direction == b2::TransferDirection::load;
        const void *scratch = load ? descriptor.destination : descriptor.source;
        size_t offset = 0;
        auto &view = self.locate(scratch, descriptor.byte_count, offset);
        bd::Segments segments;
        check(segments.reset({load ? bd::Direction::load : bd::Direction::store, view.region,
                               descriptor.external_address, uint32_t(offset),
                               uint32_t(descriptor.byte_count)}) == bd::DdrError::ok,
              "bounded transfer rejected by device planner");
        if (load) std::memcpy(descriptor.destination, descriptor.source, descriptor.byte_count);
        bd::DdrSegment segment;
        size_t planned = 0;
        while (segments.next(segment)) {
            for (uint16_t beat = 0; beat <= segment.beats_minus_one; ++beat) {
                const size_t at = segment.scratch_offset + size_t(beat) * 16;
                std::array<uint8_t, 16> payload{};
                std::copy_n(view.data + at, 16, payload.data());
                bd::Request request;
                check(bd::beatRequest(segment, beat, 0, payload, request) == bd::DdrError::ok,
                      "device transfer beat rejected");
                self.emit(request, load ? nullptr : payload.data(), load ? 0 : 16);
                if (load) self.read(view, at);
                std::memcpy(view.shadow.data() + at, view.data + at, 16);
                planned += 16;
            }
        }
        check(planned == descriptor.byte_count, "device transfer omitted bytes");
        if (!load) std::memcpy(descriptor.destination, descriptor.source, descriptor.byte_count);
        const size_t r = region == bb::Region::convolution ? 0 : 1;
        ++self.transfer_calls[r];
        self.transfer_bytes[r][load ? 0 : 1] += planned;
        return planned;
    }
    void finish() {
        sync();
        for (auto &view : views)
            for (size_t offset = 0; offset < view.bytes; offset += view.unit) read(view, offset);
        query.verify(); residual.verify(); input.verify(); output.verify();
        check(std::fclose(file) == 0, "cannot close RTL trace");
        file = nullptr;
    }
};

static void run(const char *model, uint32_t layer, b2::StatePrecision precision,
                const std::filesystem::path &captures, const std::filesystem::path &evidence) {
    ModelWeights loaded(model, layer);
    const auto weights = loaded.bindings();
    Reference reference(layer);
    reference.input.resize(9 * b2::hidden);
    std::ifstream source(captures / ("layer" + std::to_string(layer) + "-input.f32"), std::ios::binary);
    check(bool(source.read(reinterpret_cast<char *>(reference.input.data()),
                           reference.input.size() * sizeof(float))),
          "missing canonical input: run test-bonsai2-bounded first, or pass its capture directory");
    const auto stem = "layer" + std::to_string(layer) + "-" + b2::precisionName(precision);
    ScratchTrace trace(evidence / (stem + ".trace"));
    GuardedFloats convolution{b2::conv_state_elements};
    GuardedBytes recurrent{b2::packedStateSize(precision)};
    bb::Context context;
    check(bb::reset(context, {convolution.data(), convolution.count},
                    {recurrent.payload, recurrent.bytes}, precision, 0x200fff0, 0x100fff0) == b2::Status::ok,
          "trace state reset failed");
    Matmuls matmuls(loaded);
    Packed oracle(precision);
    uint32_t position = 0;
    for (uint32_t tokens : {8u, 1u}) {
        std::fill_n(trace.residual.data(), trace.residual.count, -12345.25f);
        std::copy_n(reference.input.data() + position * b2::hidden, tokens * b2::hidden, trace.residual.data());
        trace.sync();
        const bb::Request request{{trace.residual.data(), trace.residual.count},
            {trace.query.data(), bb::query_bytes}, {trace.input.payload, trace.input.bytes},
            {trace.output.payload, trace.output.bytes}, tokens, position, tokens};
        check(bb::execute(request, weights, context,
                          {&trace, ScratchTrace::quantize, ScratchTrace::q2Project, ScratchTrace::f32Project},
                          {&trace, ScratchTrace::transfer}, {&trace, ScratchTrace::observe}) == b2::Status::ok,
              "traced bounded execution failed");
        check(b2::execute(oracle.request(reference, position, tokens), weights, oracle.state,
                          {&matmuls, Matmuls::compute}, {}, {precision, tokens, 16},
                          oracle.execution()) == b2::Status::ok, "trace oracle failed");
        exact(trace.residual.data(), oracle.output.data(), tokens * b2::hidden, "traced output changed");
        exact(convolution.data(), oracle.conv.data(), convolution.count, "traced history changed");
        check(std::memcmp(recurrent.payload, oracle.encoded.payload, recurrent.bytes) == 0,
              "traced packed state changed");
        for (size_t i = tokens * b2::hidden; i < trace.residual.count; ++i)
            check(trace.residual.data()[i] == -12345.25f, "inactive residual changed");
        for (size_t i = 98000 / 4; i < trace.query.count; ++i)
            check(trace.query.data()[i] == -12345.25f, "unused query tail changed");
        position += tokens;
    }
    check(context.state.next_position == 9 && trace.grouped.q2_calls == 40 &&
              trace.grouped.f32_calls == 4 && trace.grouped.quantize_calls == 72,
          "trace schedule omitted operations");
    for (auto count : trace.stages) check(count > 0, "trace omitted a bounded stage");
    trace.finish(); convolution.verify(); recurrent.verify();
    std::printf("{\"layer\":%u,\"precision\":\"%s\",\"tokens\":9,\"requests\":2,"
                "\"commands\":%llu,\"reads\":%llu,\"writes\":%llu,\"raw_commands\":%llu,"
                "\"q8_commands\":%llu,\"checkpoints\":%llu,\"convolution_descriptors\":%llu,"
                "\"recurrent_descriptors\":%llu,\"convolution_bytes_each_direction\":%llu,"
                "\"recurrent_bytes_each_direction\":%llu,\"all_15_stages_observed\":true,"
                "\"cpu_oracle_bit_exact\":true,\"rtl_arithmetic\":false,\"rtl_axi\":false}\n",
                layer, b2::precisionName(precision), (unsigned long long)trace.commands,
                (unsigned long long)trace.reads, (unsigned long long)trace.writes,
                (unsigned long long)trace.raw, (unsigned long long)trace.q8,
                (unsigned long long)trace.checkpoints, (unsigned long long)trace.transfer_calls[0],
                (unsigned long long)trace.transfer_calls[1], (unsigned long long)trace.transfer_bytes[0][0],
                (unsigned long long)trace.transfer_bytes[1][0]);
    check(trace.transfer_bytes[0][0] == trace.transfer_bytes[0][1] &&
              trace.transfer_bytes[1][0] == trace.transfer_bytes[1][1], "transfer directions disagree");
    std::fflush(stdout);
}
int main(int argc, char **argv) {
    check(argc >= 2 && argc <= 4, "usage: bonsai2-scratch-trace MODEL.gguf [CAPTURE_DIR] [OUTPUT_DIR]");
    const std::filesystem::path captures = argc >= 3 ? argv[2] : ".zig-cache/bonsai2-bounded";
    const std::filesystem::path evidence = argc >= 4 ? argv[3] : ".zig-cache/bonsai2-rtl-map";
    std::filesystem::create_directories(evidence);
    llama_log_set(log_ignore, nullptr);
    llama_backend_init();
    for (uint32_t layer : {0u, 22u})
        for (const auto precision : {b2::StatePrecision::f16, b2::StatePrecision::q16_row})
            run(argv[1], layer, precision, captures, evidence);
    llama_backend_free();
}
