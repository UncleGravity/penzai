// Complete bounded activation schedule, checked against the prior packed runner.
// Large oracle snapshots are test data, outside bounded execution and callbacks.
#include "bonsai2_grouped_matmul_fixture.h"
#include "bonsai2_packed_fixture.h"
using namespace bonsai2_packed_fixture;
namespace bb = b2::bounded;
using bonsai2_grouped_fixture::GroupedMatmuls;

static uint64_t fingerprint(const void *data, size_t bytes, uint64_t hash = 1469598103934665603ull) {
    const auto *p = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < bytes; ++i)
        hash = (hash ^ p[i]) * 1099511628211ull;
    return hash;
}
static bool contains(const void *base, size_t bytes, const void *pointer, size_t length) {
    const auto b = reinterpret_cast<uintptr_t>(base), p = reinterpret_cast<uintptr_t>(pointer);
    return p >= b && p - b <= bytes && length <= bytes - (p - b);
}
struct Stages {
    std::array<std::array<Vec, 2>, stage_count> values;
    static void after(void *user, b2::Stage stage, b2::ConstFloats first, b2::ConstFloats second) noexcept {
        auto &self = *static_cast<Stages *>(user);
        self.values[size_t(stage)][0].assign(first.data, first.data + first.count);
        if (second.count)
            self.values[size_t(stage)][1].assign(second.data, second.data + second.count);
    }
};
struct Arena {
    GuardedFloats residual{bb::residual_elements}, query{bb::query_bytes / sizeof(float)};
    GuardedBytes input{bb::q8_buffer_bytes}, output{bb::q8_buffer_bytes};
    bb::Request request(const Reference &reference, uint32_t position, uint32_t tokens, uint32_t tile) {
        std::fill_n(residual.data(), residual.count, -12345.25f);
        std::fill_n(query.data(), query.count, -12345.25f);
        std::copy_n(reference.input.data() + position * b2::hidden, tokens * b2::hidden, residual.data());
        std::fill_n(input.payload, input.bytes, uint8_t(0xa5));
        std::fill_n(output.payload, output.bytes, uint8_t(0xa5));
        return {{residual.data(), residual.count},
                {query.data(), bb::query_bytes},
                {input.payload, input.bytes},
                {output.payload, output.bytes},
                tokens,
                position,
                tile};
    }
    bool floats(const float *data, size_t count) const {
        return contains(query.backing.data() + 16, bb::query_bytes, data, count * sizeof(float)) ||
               contains(residual.backing.data() + 16, residual.count * sizeof(float), data,
                        count * sizeof(float));
    }
    void verify(uint32_t tokens) const {
        residual.verify();
        query.verify();
        const auto layout = bb::workspaceLayout();
        const size_t end = layout.convolution_kernel.offset + layout.convolution_kernel.bytes;
        check(end == 98000 && end % sizeof(float) == 0, "unexpected bounded query high-water");
        for (size_t i = end / sizeof(float); i < query.count; ++i)
            check(query.backing[i + 16] == -12345.25f, "unused bounded query tail changed");
        input.verify();
        output.verify();
        for (size_t i = tokens * b2::hidden; i < residual.count; ++i)
            check(residual.backing[i + 16] == -12345.25f, "inactive residual token changed");
        for (size_t i = tokens * bb::q8_row_bytes; i < input.bytes; ++i)
            check(input.payload[i] == 0xa5 && output.payload[i] == 0xa5, "inactive Q8 token changed");
    }
};
struct ObservationAudit {
    const Stages &oracle;
    const Arena &arena;
    uint32_t tokens;
    std::array<std::array<std::vector<uint8_t>, 2>, stage_count> coverage;
    uint64_t slices = 0;
    ObservationAudit(const Stages &oracle, const Arena &arena, uint32_t tokens)
        : oracle(oracle), arena(arena), tokens(tokens) {
        for (size_t stage = 0; stage < stage_count; ++stage)
            for (size_t operand = 0; operand < 2; ++operand)
                coverage[stage][operand].resize(oracle.values[stage][operand].size());
    }
    static void after(void *user, const bb::Observation &view) noexcept {
        auto &self = *static_cast<ObservationAudit *>(user);
        check(size_t(view.stage) < stage_count && view.operand < 2, "unknown bounded observation");
        const auto &expected = self.oracle.values[size_t(view.stage)][view.operand];
        auto &seen = self.coverage[size_t(view.stage)][view.operand];
        const uint32_t rows = view.stage == b2::Stage::convolution && view.operand == 1 ? 1 : self.tokens;
        check(!expected.empty() && expected.size() % rows == 0 && view.tokens == rows && view.channels > 0 &&
                  view.token_stride >= view.channels,
              "bounded observation shape mismatch");
        const size_t width = expected.size() / rows;
        check(view.first_channel <= width && view.channels <= width - view.first_channel &&
                  self.arena.floats(view.data, (rows - 1) * view.token_stride + view.channels),
              "bounded observation outside declared arena or channel range");
        for (size_t token = 0; token < rows; ++token) {
            exact(view.data + token * view.token_stride, expected.data() + token * width + view.first_channel,
                  view.channels, b2::stageName(view.stage));
            for (size_t channel = 0; channel < view.channels; ++channel)
                check(++seen[token * width + view.first_channel + channel] == 1,
                      "bounded observation overlaps an earlier slice");
        }
        ++self.slices;
    }
    void verify() const {
        for (const auto &stage : coverage)
            for (const auto &operand : stage)
                check(std::all_of(operand.begin(), operand.end(), [](uint8_t count) { return count == 1; }),
                      "bounded observations omitted a stage slice");
    }
};
struct ProjectionAudit {
    Arena &arena;
    b2::Weights weights;
    GroupedMatmuls grouped;
    std::array<std::vector<uint8_t>, 5> rows;
    std::vector<uint8_t> packed_input, packed_output;
    uint32_t tokens = 0;
    bool fail_output = false, nan_output = false, fail_output_pack = false;
    uint64_t gap_checks = 0;
    ProjectionAudit(Arena &arena, b2::Weights weights)
        : arena(arena), weights(weights), packed_input(bb::q8_buffer_bytes),
          packed_output(bb::q8_buffer_bytes) {
        const b2::Matrix matrices[] = {weights.qkv, weights.z, weights.alpha, weights.beta, weights.output};
        for (size_t i = 0; i < 5; ++i)
            rows[i].resize(matrices[i].output_width * 8);
    }
    void begin(uint32_t count) {
        tokens = count;
        for (auto &coverage : rows)
            std::fill(coverage.begin(), coverage.end(), 0);
        std::fill(packed_input.begin(), packed_input.end(), 0);
        std::fill(packed_output.begin(), packed_output.end(), 0);
    }
    size_t role(const b2::Matrix &matrix) const {
        const b2::Matrix matrices[] = {weights.qkv, weights.z, weights.alpha, weights.beta, weights.output};
        for (size_t i = 0; i < 5; ++i)
            if (matrix.data == matrices[i].data) {
                check(matrix.bytes == matrices[i].bytes && matrix.input_width == 2048 &&
                          matrix.output_width == matrices[i].output_width &&
                          matrix.format == matrices[i].format,
                      "projection changed matrix descriptor");
                return i;
            }
        check(false, "projection used unknown weights");
        return 0;
    }
    uint64_t gaps(const float *output, size_t stride, uint32_t width) const {
        uint64_t hash = 1469598103934665603ull;
        for (uint32_t token = 0; token + 1 < tokens; ++token)
            hash = fingerprint(output + token * stride + width, (stride - width) * sizeof(float), hash);
        return hash;
    }
    void mark(const b2::Matrix &matrix, uint32_t first, uint32_t count) {
        auto &coverage = rows[role(matrix)];
        for (uint32_t token = 0; token < tokens; ++token)
            for (uint32_t row = first; row < first + count; ++row)
                check(++coverage[token * matrix.output_width + row] == 1, "projection row computed twice");
    }
    static bool quantize(void *user, const float *input, uint32_t elements, void *output) noexcept {
        auto &self = *static_cast<ProjectionAudit *>(user);
        constexpr size_t bytes = 544;
        check(elements == 512 && self.arena.floats(input, elements), "Q8 packing input outside arena");
        const bool to_input =
            contains(self.arena.input.payload, self.tokens * bb::q8_row_bytes, output, bytes);
        const bool to_output =
            contains(self.arena.output.payload, self.tokens * bb::q8_row_bytes, output, bytes);
        check(to_input != to_output, "Q8 packing output outside active packed arena");
        auto &coverage = to_input ? self.packed_input : self.packed_output;
        const auto offset = static_cast<uint8_t *>(output) -
                            (to_input ? self.arena.input.payload : self.arena.output.payload);
        check(offset % bytes == 0, "Q8 packed group misaligned");
        for (size_t i = 0; i < bytes; ++i)
            check(++coverage[offset + i] == 1, "Q8 group packed twice");
        const auto before = fingerprint(input, elements * sizeof(float));
        if (self.fail_output_pack && to_output)
            self.grouped.fail_quantize_call = self.grouped.quantize_calls + 1;
        const bool ok = GroupedMatmuls::quantize(&self.grouped, input, elements, output);
        check(before == fingerprint(input, elements * sizeof(float)), "quantizer changed input");
        return ok;
    }
    static bool q2(void *user, const b2::Matrix &matrix, const void *input, size_t input_stride,
                   uint32_t tokens, uint32_t first, uint32_t count, float *output, size_t stride) noexcept {
        auto &self = *static_cast<ProjectionAudit *>(user);
        const size_t role = self.role(matrix);
        check(tokens == self.tokens && count == 512 && first % 512 == 0 &&
                  first + count <= matrix.output_width && input_stride == bb::q8_row_bytes &&
                  stride >= count &&
                  input == (role == 4 ? self.arena.output.payload : self.arena.input.payload) &&
                  self.arena.floats(output, (tokens - 1) * stride + count),
              "Q2 projection span mismatch");
        self.mark(matrix, first, count);
        const auto input_hash = fingerprint(input, tokens * input_stride),
                   gap_hash = self.gaps(output, stride, count);
        if (role == 4 && first == 512 && self.fail_output)
            self.grouped.fail_call = self.grouped.calls + 1;
        if (role == 4 && first == 512 && self.nan_output)
            self.grouped.nan_call = self.grouped.calls + 1;
        const bool ok = GroupedMatmuls::projectQ2(&self.grouped, matrix, input, input_stride, tokens, first,
                                                  count, output, stride);
        check(input_hash == fingerprint(input, tokens * input_stride) &&
                  gap_hash == self.gaps(output, stride, count),
              "Q2 projection wrote input or stride gaps");
        ++self.gap_checks;
        return ok;
    }
    static bool f32(void *user, const b2::Matrix &matrix, const float *input, size_t input_stride,
                    uint32_t tokens, float *output, size_t stride) noexcept {
        auto &self = *static_cast<ProjectionAudit *>(user);
        check(tokens == self.tokens && input_stride == 2048 && stride >= 16 &&
                  self.arena.floats(input, (tokens - 1) * input_stride + 2048) &&
                  self.arena.floats(output, (tokens - 1) * stride + 16),
              "F32 projection span mismatch");
        self.mark(matrix, 0, 16);
        const auto input_hash = fingerprint(input, ((tokens - 1) * input_stride + 2048) * sizeof(float));
        const auto gap_hash = self.gaps(output, stride, 16);
        const bool ok =
            GroupedMatmuls::projectF32(&self.grouped, matrix, input, input_stride, tokens, output, stride);
        check(input_hash == fingerprint(input, ((tokens - 1) * input_stride + 2048) * sizeof(float)) &&
                  gap_hash == self.gaps(output, stride, 16),
              "F32 projection wrote input or stride gaps");
        ++self.gap_checks;
        return ok;
    }
    bb::Projections callbacks() { return {this, quantize, q2, f32}; }
    void verify() const {
        const size_t widths[] = {6144, 2048, 16, 16, 2048};
        for (size_t role = 0; role < 5; ++role)
            for (size_t i = 0; i < widths[role] * tokens; ++i)
                check(rows[role][i] == 1, "projection row omitted");
        for (size_t i = 0; i < tokens * bb::q8_row_bytes; ++i)
            check(packed_input[i] == 1 && packed_output[i] == 1, "Q8 input/output packing incomplete");
    }
};
struct RegionAudit {
    uint8_t *state, *staging;
    size_t state_bytes, staging_bytes;
    uint64_t base;
    std::vector<uint32_t> reads, writes;
    uint64_t read_bytes = 0, write_bytes = 0, calls = 0;
    uint32_t load_count = 0, store_count = 0, fail_load = 0, fail_store = 0;
    bool failed = false;
    uint32_t failure_mode = 0; // 0=short copy,1=zero return,2=invalid over-report
    RegionAudit(void *state, size_t state_bytes, void *staging, size_t staging_bytes, uint64_t base)
        : state(static_cast<uint8_t *>(state)), staging(static_cast<uint8_t *>(staging)),
          state_bytes(state_bytes), staging_bytes(staging_bytes), base(base), reads(state_bytes / 16),
          writes(state_bytes / 16) {}
    void begin() {
        std::fill(reads.begin(), reads.end(), 0);
        std::fill(writes.begin(), writes.end(), 0);
        read_bytes = write_bytes = calls = 0;
        load_count = store_count = 0;
        failed = false;
    }
    size_t copy(const b2::TransferDescriptor &t) {
        const bool store = t.direction == b2::TransferDirection::store;
        check(!failed && (store || t.direction == b2::TransferDirection::load),
              "invalid transfer after failure");
        check(t.byte_count && t.byte_count % 16 == 0 && t.byte_count <= 4096 &&
                  t.state_offset <= state_bytes && t.byte_count <= state_bytes - t.state_offset &&
                  t.tile_offset <= staging_bytes && t.byte_count <= staging_bytes - t.tile_offset &&
                  t.external_address == base + t.state_offset && t.external_address % 16 == 0 &&
                  t.external_address / 4096 == (t.external_address + t.byte_count - 1) / 4096,
              "bounded transfer descriptor outside region or bus limits");
        check(t.source == (store ? staging + t.tile_offset : state + t.state_offset) &&
                  t.destination == (store ? state + t.state_offset : staging + t.tile_offset),
              "bounded transfer pointers disagree with declared staging");
        const bool inject = store ? (++store_count == fail_store) : (++load_count == fail_load);
        ++calls;
        if (inject && failure_mode != 0) {
            failed = true;
            return failure_mode == 1 ? 0 : t.byte_count + 1;
        }
        const size_t copied = inject ? t.byte_count / 2 : t.byte_count;
        std::memcpy(t.destination, t.source, copied);
        (store ? write_bytes : read_bytes) += copied;
        if (inject) {
            failed = true;
            return copied;
        }
        auto &coverage = store ? writes : reads;
        for (size_t beat = t.state_offset / 16; beat < (t.state_offset + t.byte_count) / 16; ++beat)
            ++coverage[beat];
        return copied;
    }
    void verifyCounters(const b2::TransferTraffic &t) const {
        check(t.read_bytes == read_bytes && t.write_bytes == write_bytes &&
                  t.attempted_descriptors == calls && t.completed_descriptors == calls - (failed ? 1 : 0),
              "bounded actual transfer counters mismatch");
    }
    void verify(const b2::TransferTraffic &t, uint32_t copies) const {
        verifyCounters(t);
        check(!failed && read_bytes == uint64_t(copies) * state_bytes && write_bytes == read_bytes,
              "bounded transfer payload byte count mismatch");
        check(std::all_of(reads.begin(), reads.end(), [=](uint32_t x) { return x == copies; }) &&
                  std::all_of(writes.begin(), writes.end(), [=](uint32_t x) { return x == copies; }),
              "bounded transfer coverage omitted or duplicated bytes");
    }
};
struct Bounded {
    static constexpr uint64_t conv_base = 0x200fff0, recurrent_base = 0x100fff0;
    Arena arena;
    GuardedFloats conv{b2::conv_state_elements};
    GuardedBytes encoded;
    bb::Context context;
    b2::StatePrecision precision;
    ProjectionAudit projections;
    RegionAudit history, recurrent;
    Bounded(const b2::Weights &weights, b2::StatePrecision precision)
        : encoded(b2::packedStateSize(precision)), precision(precision), projections(arena, weights),
          history(conv.data(), conv.count * sizeof(float),
                  reinterpret_cast<uint8_t *>(arena.query.data()) +
                      bb::workspaceLayout().convolution_history.offset,
                  bb::workspaceLayout().convolution_history.bytes, conv_base),
          recurrent(encoded.payload, encoded.bytes,
                    reinterpret_cast<uint8_t *>(arena.query.data()) +
                        bb::workspaceLayout().packed_staging.offset,
                    bb::workspaceLayout().packed_staging.bytes, recurrent_base) {
        const auto l = bb::workspaceLayout();
        const bb::Slice slices[] = {l.normalized,
                                    l.input_norm_weights,
                                    l.qkv,
                                    l.z,
                                    l.attention,
                                    l.state_tile,
                                    l.packed_staging,
                                    l.alpha,
                                    l.beta,
                                    l.output_norm,
                                    l.signs,
                                    l.gate_weights,
                                    l.convolution_history,
                                    l.convolution_kernel};
        for (const auto view : slices)
            check(view.offset % 4 == 0 && view.bytes > 0 && view.offset <= bb::query_bytes &&
                      view.bytes <= bb::query_bytes - view.offset,
                  "bounded workspace layout out of bounds");
        reset();
    }
    void reset() {
        check(bb::reset(context, {conv.data(), conv.count}, {encoded.payload, encoded.bytes}, precision,
                        conv_base, recurrent_base) == b2::Status::ok,
              "bounded reset failed");
        history.fail_load = history.fail_store = recurrent.fail_load = recurrent.fail_store = 0;
        history.failure_mode = recurrent.failure_mode = 0;
        history.begin();
        recurrent.begin();
        projections.fail_output = projections.nan_output = projections.fail_output_pack = false;
        projections.grouped.fail_call = projections.grouped.nan_call =
            projections.grouped.fail_quantize_call = 0;
        check(!context.state.recurrent.data && context.state.recurrent.count == 0,
              "bounded reset retained full F32 recurrent backing");
    }
    static size_t transfer(void *user, bb::Region region, const b2::TransferDescriptor &t) noexcept {
        auto &self = *static_cast<Bounded *>(user);
        check(region == bb::Region::convolution || region == bb::Region::recurrent, "unknown bounded region");
        return (region == bb::Region::convolution ? self.history : self.recurrent).copy(t);
    }
    bb::Transfers transfers() { return {this, transfer}; }
    void begin(uint32_t tokens) {
        projections.begin(tokens);
        history.begin();
        recurrent.begin();
    }
    void verifyCounters() const {
        history.verifyCounters(context.last.convolution);
        recurrent.verifyCounters(context.last.recurrent);
        recurrent.verifyCounters(context.state.last_transfers);
    }
    void verify(uint32_t tokens, uint32_t tile) const {
        verifyCounters();
        check(context.state.storage == b2::StateStorage::packed && !context.state.recurrent.data &&
                  context.state.recurrent.count == 0,
              "bounded state has full F32 shadow");
        projections.verify();
        history.verify(context.last.convolution, 1);
        recurrent.verify(context.last.recurrent, (tokens + tile - 1) / tile);
        check(context.last.q2_calls == 20 && context.last.f32_calls == 2 &&
                  context.last.quantize_calls == 8 * tokens,
              "bounded projection/pack call count mismatch");
        arena.verify(tokens);
        conv.verify();
        encoded.verify();
    }
};
struct Totals {
    uint64_t reads = 0, writes = 0, descriptors = 0;
};
static void add(Totals &sum, const RegionAudit &region) {
    sum.reads += region.read_bytes;
    sum.writes += region.write_bytes;
    sum.descriptors += region.calls;
}
static void compare_state(const Bounded &actual, const Packed &oracle) {
    exact(actual.conv.backing.data() + 16, oracle.conv.backing.data() + 16, b2::conv_state_elements,
          "bounded convolution history differs from packed oracle");
    check(actual.encoded.bytes == oracle.encoded.bytes &&
              std::memcmp(actual.encoded.payload, oracle.encoded.payload, actual.encoded.bytes) == 0,
          "bounded encoded state differs from packed oracle");
}
static void run_case(const Reference &reference, ModelWeights &loaded, Matmuls &matmuls,
                     b2::StatePrecision precision, uint32_t batch, uint32_t tile, bool varied = false) {
    const auto weights = loaded.bindings();
    Packed oracle(precision);
    Bounded actual(weights, precision);
    Totals history, recurrent;
    uint64_t observations = 0, requests = 0;
    uint32_t position = 0;
    while (position < sequence_tokens) {
        const uint32_t tokens =
            std::min(sequence_tokens - position, varied ? uint32_t(requests % 8) + 1 : batch);
        const uint32_t choices[] = {1, 4, 8};
        const uint32_t current_tile = varied ? choices[requests % 3] : tile;
        Stages stages;
        oracle.audit.begin();
        check(b2::execute(oracle.request(reference, position, tokens), weights, oracle.state,
                          {&matmuls, Matmuls::compute}, {&stages, Stages::after},
                          {precision, current_tile, 16}, oracle.execution()) == b2::Status::ok,
              "packed oracle execution failed");
        const auto request = actual.arena.request(reference, position, tokens, current_tile);
        actual.begin(tokens);
        ObservationAudit observation(stages, actual.arena, tokens);
        const auto status = bb::execute(request, weights, actual.context, actual.projections.callbacks(),
                                        actual.transfers(), {&observation, ObservationAudit::after});
        check(status == b2::Status::ok, b2::statusName(status));
        exact(actual.arena.residual.data(), oracle.output.data(), tokens * b2::hidden,
              "bounded output differs from packed oracle");
        compare_state(actual, oracle);
        observation.verify();
        actual.verify(tokens, current_tile);
        oracle.verify();
        check(actual.context.state.next_position == position + tokens && !actual.context.state.poisoned,
              "bounded request did not commit");
        observations += observation.slices;
        add(history, actual.history);
        add(recurrent, actual.recurrent);
        position += tokens;
        ++requests;
    }
    std::printf(
        "{\"layer\":%u,\"precision\":\"%s\",\"batch\":%u,\"token_tile\":%u,\"varied\":%s,"
        "\"tokens\":256,\"requests\":%llu,\"query_bytes\":98304,\"query_high_water_bytes\":98000,"
        "\"unused_query_tail_bytes\":304,\"residual_bytes\":65536,"
        "\"q8_input_bytes\":17408,\"q8_output_bytes\":17408,\"total_live_arena_bytes\":198656,"
        "\"callback_private_workspace_bytes\":0,\"convolution_read_bytes\":%llu,\"convolution_write_bytes\":%"
        "llu,"
        "\"convolution_descriptors\":%llu,\"recurrent_read_bytes\":%llu,\"recurrent_write_bytes\":%llu,"
        "\"recurrent_descriptors\":%llu,\"observation_slices\":%llu,\"stride_gap_checks\":%llu,"
        "\"output_stages_conv_and_packed_state_bit_exact\":true,\"all_bounds_and_canaries_intact\":true}\n",
        reference.layer, b2::precisionName(precision), batch, tile, varied ? "true" : "false",
        (unsigned long long)requests, (unsigned long long)history.reads, (unsigned long long)history.writes,
        (unsigned long long)history.descriptors, (unsigned long long)recurrent.reads,
        (unsigned long long)recurrent.writes, (unsigned long long)recurrent.descriptors,
        (unsigned long long)observations, (unsigned long long)actual.projections.gap_checks);
    std::fflush(stdout);
}
static bool same_context(const bb::Context &a, const bb::Context &b) {
    auto transfer = [](const b2::TransferTraffic &x, const b2::TransferTraffic &y) {
        return x.read_bytes == y.read_bytes && x.write_bytes == y.write_bytes &&
               x.attempted_descriptors == y.attempted_descriptors &&
               x.completed_descriptors == y.completed_descriptors;
    };
    return same_state_metadata(a.state, b.state) && a.convolution_address == b.convolution_address &&
           a.convolution_address_binding == b.convolution_address_binding &&
           a.precision_binding == b.precision_binding && transfer(a.last.convolution, b.last.convolution) &&
           transfer(a.last.recurrent, b.last.recurrent) && a.last.q2_calls == b.last.q2_calls &&
           a.last.f32_calls == b.last.f32_calls && a.last.quantize_calls == b.last.quantize_calls &&
           a.last.rounded_rows == b.last.rounded_rows &&
           a.last.rounded_nonzero_to_zero == b.last.rounded_nonzero_to_zero;
}
template <class T> static bool same_vector(const std::vector<T> &a, const std::vector<T> &b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}
struct Snapshot {
    bb::Context context;
    Vec residual, query, conv;
    std::vector<uint8_t> input, output, encoded;
    uint64_t project_calls, pack_calls, conv_calls, state_calls;
    explicit Snapshot(const Bounded &live)
        : context(live.context), residual(live.arena.residual.backing), query(live.arena.query.backing),
          conv(live.conv.backing), input(live.arena.input.backing), output(live.arena.output.backing),
          encoded(live.encoded.backing), project_calls(live.projections.grouped.calls),
          pack_calls(live.projections.grouped.quantize_calls), conv_calls(live.history.calls),
          state_calls(live.recurrent.calls) {}
    void verify(const Bounded &live) const {
        check(same_context(context, live.context) && same_vector(residual, live.arena.residual.backing) &&
                  same_vector(query, live.arena.query.backing) && same_vector(conv, live.conv.backing) &&
                  input == live.arena.input.backing && output == live.arena.output.backing &&
                  encoded == live.encoded.backing && project_calls == live.projections.grouped.calls &&
                  pack_calls == live.projections.grouped.quantize_calls && conv_calls == live.history.calls &&
                  state_calls == live.recurrent.calls,
              "bounded preflight rejection mutated buffers, metadata or callbacks");
    }
};
static size_t lifecycle(const Reference &reference, ModelWeights &loaded, Matmuls &matmuls,
                        b2::StatePrecision precision) {
    const auto weights = loaded.bindings();
    Bounded live(weights, precision);
    Packed oracle(precision);
    size_t checks = 0;
    auto recovery = [&]() {
        live.reset();
        oracle.reset();
        oracle.audit.begin();
        check(b2::execute(oracle.request(reference, 0, 8), weights, oracle.state,
                          {&matmuls, Matmuls::compute}, {}, {precision, 8, 16},
                          oracle.execution()) == b2::Status::ok,
              "recovery oracle failed");
        const auto request = live.arena.request(reference, 0, 8, 8);
        live.begin(8);
        check(bb::execute(request, weights, live.context, live.projections.callbacks(), live.transfers()) ==
                  b2::Status::ok,
              "bounded recovery execution failed");
        exact(live.arena.residual.data(), oracle.output.data(), 8 * b2::hidden,
              "bounded recovery output changed");
        compare_state(live, oracle);
        live.verify(8, 8);
    };
    recovery();
    const auto request = live.arena.request(reference, 8, 8, 8);
    live.begin(8);
    auto reject = [&](bb::Request candidate, b2::Weights binding, bb::Projections projections,
                      bb::Transfers transfers) {
        const Snapshot before(live);
        check(bb::execute(candidate, binding, live.context, projections, transfers) != b2::Status::ok,
              "invalid bounded request accepted");
        before.verify(live);
        ++checks;
    };
    auto bad = request;
    ++bad.first_position;
    reject(bad, weights, live.projections.callbacks(), live.transfers());
    for (uint32_t count : {0u, 9u}) {
        bad = request;
        bad.tokens = count;
        reject(bad, weights, live.projections.callbacks(), live.transfers());
    }
    bad = request;
    bad.token_tile = 2;
    reject(bad, weights, live.projections.callbacks(), live.transfers());
    bad = request;
    --bad.residual.count;
    reject(bad, weights, live.projections.callbacks(), live.transfers());
    bad = request;
    --bad.query.size;
    reject(bad, weights, live.projections.callbacks(), live.transfers());
    bad = request;
    bad.query.size += 4;
    reject(bad, weights, live.projections.callbacks(), live.transfers());
    bad = request;
    bad.query.data = reinterpret_cast<uint8_t *>(bad.query.data) + 1;
    reject(bad, weights, live.projections.callbacks(), live.transfers());
    bad = request;
    --bad.packed_input.size;
    reject(bad, weights, live.projections.callbacks(), live.transfers());
    bad = request;
    bad.packed_output = bad.packed_input;
    reject(bad, weights, live.projections.callbacks(), live.transfers());
    bad = request;
    bad.packed_input.data = bad.query.data;
    reject(bad, weights, live.projections.callbacks(), live.transfers());
    auto projections = live.projections.callbacks();
    projections.q2 = nullptr;
    reject(request, weights, projections, live.transfers());
    projections = live.projections.callbacks();
    projections.quantize = nullptr;
    reject(request, weights, projections, live.transfers());
    auto transfers = live.transfers();
    transfers.copy = nullptr;
    reject(request, weights, live.projections.callbacks(), transfers);
    auto changed = weights;
    changed.epsilon = 2e-6f;
    reject(request, changed, live.projections.callbacks(), live.transfers());
    Vec rebound(weights.input_norm.data, weights.input_norm.data + weights.input_norm.count);
    changed = weights;
    changed.input_norm.data = rebound.data();
    reject(request, changed, live.projections.callbacks(), live.transfers());
    live.arena.residual.data()[0] = std::numeric_limits<float>::quiet_NaN();
    reject(request, weights, live.projections.callbacks(), live.transfers());
    live.arena.residual.data()[0] = reference.input[8 * b2::hidden];
    for (uint32_t change = 0; change < 4; ++change) {
        auto candidate = live.context;
        if (change == 0)
            candidate.convolution_address += 16;
        if (change == 1)
            candidate.state.packed_address += 16;
        if (change == 2)
            candidate.state.storage = b2::StateStorage::f32_simulation;
        if (change == 3)
            candidate.state.precision =
                precision == b2::StatePrecision::f16 ? b2::StatePrecision::q16_row : b2::StatePrecision::f16;
        const auto before = candidate;
        const Snapshot untouched(live);
        check(bb::execute(request, weights, candidate, live.projections.callbacks(), live.transfers()) !=
                      b2::Status::ok &&
                  same_context(candidate, before),
              "bounded state rebinding accepted");
        untouched.verify(live);
        ++checks;
    }
    for (uint32_t change = 0; change < 4; ++change) {
        const Snapshot before(live);
        check(bb::reset(live.context, {live.conv.data(), live.conv.count},
                        {live.encoded.payload, live.encoded.bytes - (change == 0)}, precision,
                        Bounded::conv_base + (change == 1),
                        change == 2   ? (uint64_t(1) << 40) - 16
                        : change == 3 ? Bounded::conv_base + 16
                                      : Bounded::recurrent_base) != b2::Status::ok,
              "invalid bounded reset accepted");
        before.verify(live);
        ++checks;
    }
    for (uint32_t failure = 0; failure < 11; ++failure) {
        const auto attempt = live.arena.request(reference, 8, 8, 8);
        live.begin(8);
        if (failure == 0)
            live.projections.fail_output = true;
        if (failure == 1)
            live.projections.nan_output = true;
        if (failure == 2)
            live.projections.fail_output_pack = true;
        if (failure == 3)
            live.history.fail_load = 5;
        if (failure == 4)
            live.history.fail_store = 5;
        if (failure == 5)
            live.recurrent.fail_load = 5;
        if (failure == 6)
            live.recurrent.fail_store = 5;
        if (failure >= 7) {
            auto &region = failure < 9 ? live.history : live.recurrent;
            const bool over_report = failure % 2 == 0;
            (over_report ? region.fail_store : region.fail_load) = 1;
            region.failure_mode = over_report ? 2 : 1;
        }
        const auto status =
            bb::execute(attempt, weights, live.context, live.projections.callbacks(), live.transfers());
        const auto expected = failure == 1  ? b2::Status::nonfinite_value
                              : failure < 3 ? b2::Status::matmul_failed
                                            : b2::Status::transfer_failed;
        check(status == expected && live.context.state.poisoned && live.context.state.next_position == 8,
              "bounded execution failure did not poison without committing");
        if (failure < 3)
            check(live.recurrent.write_bytes > 0, "projection failure did not follow persistent writes");
        live.verifyCounters();
        live.arena.verify(8);
        live.conv.verify();
        live.encoded.verify();
        ++checks;
        const Snapshot before(live);
        check(bb::execute(attempt, weights, live.context, live.projections.callbacks(), live.transfers()) ==
                  b2::Status::poisoned_state,
              "poisoned bounded state accepted");
        before.verify(live);
        ++checks;
        recovery();
        ++checks;
    }
    live.reset();
    auto *row = live.encoded.payload + 16 * b2::stateRowStorageBytes(precision);
    if (precision == b2::StatePrecision::f16) {
        row[0] = 0;
        row[1] = 0x7c;
    } else {
        row[0] = 0;
        row[1] = 0;
        row[2] = 0xc0;
        row[3] = 0x7f;
    }
    const auto malformed = live.arena.request(reference, 0, 8, 8);
    live.begin(8);
    check(bb::execute(malformed, weights, live.context, live.projections.callbacks(), live.transfers()) ==
                  b2::Status::invalid_packed_data &&
              live.context.state.poisoned && live.context.state.next_position == 0 &&
              live.recurrent.write_bytes > 0,
          "late malformed packed state accepted");
    live.verifyCounters();
    live.arena.verify(8);
    live.conv.verify();
    live.encoded.verify();
    ++checks;
    recovery();
    ++checks;
    std::printf("{\"layer\":%u,\"precision\":\"%s\",\"lifecycle_checks\":%zu,\"late_failure_and_reset_"
                "exact\":true}\n",
                reference.layer, b2::precisionName(precision), checks);
    return checks;
}
int main(int argc, char **argv) {
    check(argc == 2 || argc == 3, "usage: bonsai2-bounded-test MODEL.gguf [EVIDENCE_DIR]");
    const std::filesystem::path evidence = argc == 3 ? argv[2] : ".zig-cache/bonsai2-bounded";
    std::filesystem::create_directories(evidence);
    llama_log_set(log_ignore, nullptr);
    llama_backend_init();
    ModelWeights early(argv[1], 0), late(argv[1], 22);
    Reference first(0), second(22);
    capture_reference(argv[1], early, late, first, second, evidence);
    size_t variants = 0, checks = 0;
    for (size_t layer = 0; layer < 2; ++layer) {
        auto &loaded = layer == 0 ? early : late;
        const auto &reference = layer == 0 ? first : second;
        Matmuls oracle(loaded);
        bonsai2_grouped_fixture::verify_grouped_matmuls(loaded, oracle);
        for (const auto precision : {b2::StatePrecision::f16, b2::StatePrecision::q16_row}) {
            run_case(reference, loaded, oracle, precision, 1, 1);
            ++variants;
            for (uint32_t tile : {1u, 4u, 8u}) {
                run_case(reference, loaded, oracle, precision, 8, tile);
                ++variants;
            }
            run_case(reference, loaded, oracle, precision, 8, 8, true);
            ++variants;
            checks += lifecycle(reference, loaded, oracle, precision);
        }
    }
    llama_backend_free();
    std::printf("{\"passed\":true,\"tokens\":256,\"layers\":[0,22],\"variants\":%zu,\"lifecycle_checks\":%zu,"
                "\"total_live_arena_bytes\":198656,\"callback_private_workspace_bytes\":0,"
                "\"oracle_allocations_included_in_budget\":false,\"hardware_timing_or_dma_tested\":false}\n",
                variants, checks);
    return 0;
}
