// Actual packed recurrent-state transfer experiment. The independent storage
// oracle is the existing F32-backed per-token precision simulation.
#include "bonsai2_packed_fixture.h"
using namespace bonsai2_packed_fixture;

struct Schedule {
    const char *name;
    uint32_t batch, tile, rows;
    bool varying = false;
};
static void replay_packed(const Reference &reference, const Result &oracle, ModelWeights &loaded,
                          Matmuls &matmuls, b2::StatePrecision precision, Schedule schedule) {
    Packed live(precision);
    const auto weights = loaded.bindings();
    Vec decoded(b2::recurrent_state_elements);
    Result result;
    result.branch.reserve(oracle.branch.size());
    result.attention.reserve(oracle.attention.size());
    result.rotation.reserve(oracle.rotation.size());
    uint64_t descriptors = 0, read_bytes = 0, write_bytes = 0, page_ends = 0;
    for (uint32_t position = 0; position < sequence_tokens; position += schedule.batch) {
        const uint32_t row_options[] = {4, 16, 32, 128};
        const uint32_t tile_options[] = {1, 4, 8};
        const uint32_t rows = schedule.varying ? row_options[(position / 8) % 4] : schedule.rows;
        const uint32_t tile = schedule.varying ? tile_options[(position / 8) % 3] : schedule.tile;
        const b2::ExecutionOptions options{precision, tile, rows};
        live.audit.begin();
        Observer observe{result, reference, position};
        const auto status =
            b2::execute(live.request(reference, position, schedule.batch), weights, live.state,
                        {&matmuls, Matmuls::compute}, {&observe, Observer::after}, options, live.execution());
        check(status == b2::Status::ok, b2::statusName(status));
        check(live.state.next_position == position + schedule.batch && !live.state.poisoned &&
                  !live.state.recurrent.data && live.state.recurrent.count == 0,
              "packed execution state invalid");
        live.audit.verify((schedule.batch + tile - 1) / tile);
        live.verifyCounters();
        live.verify();
        check(live.state.last_traffic.read_bytes == live.audit.read_bytes &&
                  live.state.last_traffic.write_bytes == live.audit.write_bytes,
              "analytic and actual packed payload differ");
        exact(live.output.data(), oracle.output.data() + position * b2::hidden, schedule.batch * b2::hidden,
              "packed output differs from per-token simulation");
        descriptors += live.audit.calls;
        read_bytes += live.audit.read_bytes;
        write_bytes += live.audit.write_bytes;
        page_ends += live.audit.page_ends;
        if ((position + schedule.batch) % 8 == 0) {
            const size_t checkpoint = (position + schedule.batch) / 8 - 1;
            live.decode(decoded);
            exact(decoded.data(), oracle.recurrent.data() + checkpoint * b2::recurrent_state_elements,
                  decoded.size(), "packed decoded state differs from simulation");
            exact(live.conv.data(), oracle.convolution.data() + checkpoint * b2::conv_state_elements,
                  live.conv.count, "packed convolution history differs from simulation");
        }
    }
    check(result.branch.size() == oracle.branch.size() && result.attention.size() == oracle.attention.size(),
          "packed observer result length mismatch");
    exact(result.branch.data(), oracle.branch.data(), oracle.branch.size(),
          "packed branch differs from simulation");
    exact(result.attention.data(), oracle.attention.data(), oracle.attention.size(),
          "packed GDN differs from simulation");
    check(page_ends > 0, "boundary split case was not exercised");
    std::printf("{\"layer\":%u,\"precision\":\"%s\",\"schedule\":\"%s\",\"tokens\":256,"
                "\"packed_state_bytes\":%zu,\"max_staging_bytes\":%zu,\"transfer_descriptors\":%llu,"
                "\"read_bytes\":%llu,\"write_bytes\":%llu,\"page_boundary_ends\":%llu,"
                "\"outputs_and_decoded_checkpoints_bit_exact\":true,\"descriptor_coverage_exact\":true,"
                "\"canaries_intact\":true}\n",
                reference.layer, b2::precisionName(precision), schedule.name, live.encoded.bytes,
                live.staging.bytes, (unsigned long long)descriptors, (unsigned long long)read_bytes,
                (unsigned long long)write_bytes, (unsigned long long)page_ends);
    std::fflush(stdout);
}
static size_t lifecycle(const Reference &reference, const Result &oracle, ModelWeights &loaded,
                        Matmuls &matmuls, b2::StatePrecision precision) {
    Packed live(precision);
    const auto weights = loaded.bindings();
    const b2::ExecutionOptions options{precision, 8, 16};
    size_t tests = 0;
    auto success = [&](uint32_t position) {
        live.audit.begin();
        const auto status = b2::execute(live.request(reference, position, 8), weights, live.state,
                                        {&matmuls, Matmuls::compute}, {}, options, live.execution());
        check(status == b2::Status::ok, b2::statusName(status));
        exact(live.output.data(), oracle.output.data() + position * b2::hidden, 8 * b2::hidden,
              "packed lifecycle replay output differs");
        Vec decoded(b2::recurrent_state_elements);
        live.decode(decoded);
        exact(decoded.data(), oracle.recurrent.data() + (position / 8) * decoded.size(), decoded.size(),
              "packed lifecycle decoded state differs");
        live.audit.verify(1);
        live.verifyCounters();
        live.verify();
    };
    {
        const auto metadata = live.state;
        const auto packed_before = live.encoded.backing, staging_before = live.staging.backing;
        const auto conv_before = live.conv.backing, scratch_before = live.scratch.backing,
                   output_before = live.output.backing;
        const auto calls = matmuls.calls;
        auto mismatch = options;
        mismatch.precision =
            precision == b2::StatePrecision::f16 ? b2::StatePrecision::q16_row : b2::StatePrecision::f16;
        check(b2::execute(live.request(reference, 0, 8), weights, live.state, {&matmuls, Matmuls::compute},
                          {}, mismatch, live.execution()) == b2::Status::changed_precision &&
                  same_state_metadata(live.state, metadata) && matmuls.calls == calls &&
                  live.audit.calls == 0 && live.encoded.backing == packed_before &&
                  live.staging.backing == staging_before && live.conv.backing == conv_before &&
                  live.scratch.backing == scratch_before && live.output.backing == output_before,
              "reset-bound precision mismatch mutated state");
        ++tests;
    }
    success(0);
    const auto metadata = live.state;
    const auto encoded = live.encoded.backing, staging = live.staging.backing;
    const auto conv = live.conv.backing, scratch = live.scratch.backing, output = live.output.backing;
    const Vec original_input(reference.input.data() + 8 * b2::hidden,
                             reference.input.data() + 16 * b2::hidden);
    const auto initial_calls = matmuls.calls;
    const auto transfers = live.audit.calls;
    auto unchanged = [&]() {
        check(same_state_metadata(live.state, metadata) && live.encoded.backing == encoded &&
                  live.staging.backing == staging && live.conv.backing == conv &&
                  live.scratch.backing == scratch && live.output.backing == output &&
                  matmuls.calls == initial_calls && live.audit.calls == transfers,
              "packed preflight rejection mutated buffers, state or counters");
        exact(reference.input.data() + 8 * b2::hidden, original_input.data(), original_input.size(),
              "packed rejection changed input");
        live.verify();
    };
    auto reject = [&](b2::Request request, b2::ExecutionOptions choice, b2::PackedExecution execution) {
        check(b2::execute(request, weights, live.state, {&matmuls, Matmuls::compute}, {}, choice,
                          execution) != b2::Status::ok,
              "invalid packed request accepted");
        unchanged();
        ++tests;
    };
    const auto request = live.request(reference, 8, 8);
    auto bad = request;
    ++bad.first_position;
    reject(bad, options, live.execution());
    bad = request;
    bad.tokens = 0;
    reject(bad, options, live.execution());
    bad = request;
    --bad.output.count;
    reject(bad, options, live.execution());
    bad = request;
    bad.scratch.size = b2::scratchSize(8, options) - 1;
    reject(bad, options, live.execution());
    bad = request;
    bad.output.data = const_cast<float *>(bad.input.data);
    reject(bad, options, live.execution());
    auto config = live.execution();
    --config.staging.size;
    config.staging.size = b2::packedStagingSize(precision, 16) - 1;
    reject(request, options, config);
    config = live.execution();
    config.staging.data = live.staging.payload + 1;
    --config.staging.size;
    reject(request, options, config);
    config = live.execution();
    config.transfer.run = nullptr;
    reject(request, options, config);
    config = live.execution();
    config.staging = {live.encoded.payload, live.encoded.bytes};
    reject(request, options, config);
    auto choice = options;
    choice.precision =
        precision == b2::StatePrecision::f16 ? b2::StatePrecision::q16_row : b2::StatePrecision::f16;
    reject(request, choice, live.execution());
    choice = options;
    choice.token_tile = 0;
    reject(request, choice, live.execution());
    choice = options;
    choice.value_rows = 3;
    reject(request, choice, live.execution());
    if (precision == b2::StatePrecision::q16_row) {
        choice = options;
        choice.value_rows = 2;
        reject(request, choice, live.execution());
    }
    GuardedBytes rebound(live.encoded.bytes);
    for (uint32_t change = 0; change < 4; ++change) {
        auto candidate = live.state;
        if (change == 0)
            candidate.packed_recurrent.data = rebound.payload;
        if (change == 1)
            candidate.packed_address += 16;
        if (change == 2)
            candidate.storage = b2::StateStorage::f32_simulation;
        if (change == 3)
            --candidate.packed_recurrent.size;
        const auto before = candidate;
        check(b2::execute(request, weights, candidate, {&matmuls, Matmuls::compute}, {}, options,
                          live.execution()) != b2::Status::ok &&
                  same_state_metadata(candidate, before),
              "packed state descriptor mutation accepted");
        unchanged();
        rebound.verify();
        ++tests;
    }
    auto reset_reject = [&](b2::Bytes bytes, uint64_t address) {
        check(b2::resetPacked(live.state, {live.conv.data(), live.conv.count}, bytes, precision, address) !=
                  b2::Status::ok,
              "invalid packed reset accepted");
        unchanged();
        ++tests;
    };
    reset_reject({live.encoded.payload, live.encoded.bytes - 1}, Packed::external_base);
    reset_reject({live.encoded.payload + 1, live.encoded.bytes}, Packed::external_base);
    reset_reject({live.encoded.payload, live.encoded.bytes}, Packed::external_base + 1);
    reset_reject({live.encoded.payload, live.encoded.bytes}, (uint64_t(1) << 40) - 16);
    for (uint32_t failure = 0; failure < 4; ++failure) {
        live.audit.begin();
        if (failure == 1)
            live.audit.fail_write = 5;
        else
            live.audit.fail_read = failure < 2 ? 5 : 1;
        live.audit.failure_mode = failure < 2 ? 0 : failure - 1;
        const auto committed = live.state.next_position;
        const auto status = b2::execute(request, weights, live.state, {&matmuls, Matmuls::compute}, {},
                                        options, live.execution());
        check(status == b2::Status::transfer_failed && live.audit.failed && live.state.poisoned &&
                  live.state.next_position == committed,
              "partial transfer failed to poison without committing");
        live.verifyCounters();
        live.verify();
        ++tests;
        const auto calls = matmuls.calls;
        const auto copied = live.audit.calls;
        check(b2::execute(request, weights, live.state, {&matmuls, Matmuls::compute}, {}, options,
                          live.execution()) == b2::Status::poisoned_state &&
                  matmuls.calls == calls && live.audit.calls == copied,
              "poisoned packed state executed again");
        ++tests;
        live.reset();
        success(0);
        ++tests;
    }
    // A malformed row is tested both before any tile store and in the second
    // tile, after an earlier tile has already been written back.
    for (size_t row : {size_t(0), size_t(16)}) {
        live.reset();
        auto *encoded_row = live.encoded.payload + row * b2::stateRowStorageBytes(precision);
        if (precision == b2::StatePrecision::f16) {
            encoded_row[0] = 0;
            encoded_row[1] = 0x7c;
        } else {
            encoded_row[0] = 0;
            encoded_row[1] = 0;
            encoded_row[2] = 0xc0;
            encoded_row[3] = 0x7f;
        }
        live.audit.begin();
        check(b2::execute(live.request(reference, 0, 8), weights, live.state, {&matmuls, Matmuls::compute},
                          {}, options, live.execution()) == b2::Status::invalid_packed_data &&
                  live.state.poisoned && live.state.next_position == 0 &&
                  (row == 0 || live.audit.write_bytes > 0),
              "malformed packed state accepted or late case did not follow a store");
        live.verifyCounters();
        live.verify();
        ++tests;
        live.reset();
        success(0);
        ++tests;
    }
    std::printf("{\"layer\":%u,\"precision\":\"%s\",\"lifecycle_checks\":%zu,"
                "\"partial_read_and_write_failures_poison\":true,\"reset_recovery_bit_exact\":true}\n",
                reference.layer, b2::precisionName(precision), tests);
    return tests;
}
int main(int argc, char **argv) {
    check(argc == 2 || argc == 3, "usage: bonsai2-packed-test MODEL.gguf [EVIDENCE_DIR]");
    const std::filesystem::path evidence = argc == 3 ? argv[2] : ".zig-cache/bonsai2-packed";
    std::filesystem::create_directories(evidence);
    llama_log_set(log_ignore, nullptr);
    llama_backend_init();
    ModelWeights early(argv[1], 0), late(argv[1], 22);
    Reference first(0), second(22);
    capture_reference(argv[1], early, late, first, second, evidence);
    size_t variants = 0, tests = 0;
    for (size_t layer = 0; layer < 2; ++layer) {
        auto &loaded = layer == 0 ? early : late;
        const auto &reference = layer == 0 ? first : second;
        Matmuls matmuls(loaded);
        for (const auto precision : {b2::StatePrecision::f16, b2::StatePrecision::q16_row}) {
            const auto oracle = replay(reference, loaded, matmuls, precision, 1, 1);
            const Schedule schedules[] = {{"single_t1", 1, 1, 16}, {"single_t4", 1, 4, 16},
                                          {"single_t8", 1, 8, 16}, {"batch8_t1", 8, 1, 16},
                                          {"batch8_t4", 8, 4, 16}, {"batch8_t8", 8, 8, 16},
                                          {"rows128", 8, 8, 128},  {"live_schedule_changes", 8, 1, 16, true}};
            for (auto schedule : schedules) {
                replay_packed(reference, oracle, loaded, matmuls, precision, schedule);
                ++variants;
            }
            if (precision == b2::StatePrecision::f16) {
                replay_packed(reference, oracle, loaded, matmuls, precision, {"rows1", 8, 8, 1});
                ++variants;
            }
            tests += lifecycle(reference, oracle, loaded, matmuls, precision);
        }
    }
    llama_backend_free();
    std::printf("{\"passed\":true,\"tokens\":256,\"layers\":[0,22],\"variants\":%zu,"
                "\"lifecycle_checks\":%zu,\"packed_state_version\":%u,\"oracle\":\"continuous per-token "
                "precision simulation\","
                "\"actual_packed_buffers_and_copies\":true,\"hardware_dma_tested\":false}\n",
                variants, tests, b2::packed_state_version);
    return 0;
}
