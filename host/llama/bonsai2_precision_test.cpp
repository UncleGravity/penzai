// Numerical screening of stored recurrent-state precision, using identical real
// model upstream inputs. This isolates two blocks; it is not model-quality
// evaluation.
#include "bonsai2_sequence_fixture.h"
using namespace bonsai2_sequence_fixture;

static void report(const Reference &reference, const Result &result, const Result &f32,
                   b2::StatePrecision precision, uint32_t batch, uint32_t tile, double partition_error) {
    std::printf("{\"layer\":%u,\"precision\":\"%s\",\"batch_tokens\":%u,\"token_"
                "tile\":%u,"
                "\"value_rows\":16,\"official_cpu_error\":",
                reference.layer, b2::precisionName(precision), batch, tile);
    print_errors(result, reference.output(), reference.branch(), reference.attention(), reference.convolution,
                 reference.recurrent);
    std::printf(",\"matched_f32_error\":");
    print_errors(result, f32.output, f32.branch, f32.attention, f32.convolution, f32.recurrent);
    const auto &t = result.traffic;
    std::printf(",\"partition_max_abs\":%.9g,\"matmul_calls\":%zu,\"logical_packed_"
                "recurrent_traffic\":{"
                "\"represented_bytes\":%llu,\"read_bytes\":%llu,\"write_bytes\":%llu,"
                "\"tile_loads\":%llu,"
                "\"tile_stores\":%llu,\"rounded_rows\":%llu,\"nonzero_to_zero_round_"
                "events\":%llu,\"tile_workspace_bytes\":%zu}",
                partition_error, result.calls, (unsigned long long)t.represented_state_bytes,
                (unsigned long long)t.read_bytes, (unsigned long long)t.write_bytes,
                (unsigned long long)t.tile_loads, (unsigned long long)t.tile_stores,
                (unsigned long long)t.rounded_rows, (unsigned long long)t.rounded_nonzero_to_zero,
                t.tile_workspace_bytes);
    if (precision == b2::StatePrecision::f32) {
        std::printf(",\"official_cpu_stages\":{");
        for (size_t stage = 0; stage < stage_count; ++stage) {
            std::printf("%s\"%s\":", stage ? "," : "", b2::stageName(b2::Stage(stage)));
            print_metric(result.stages[stage]);
        }
        std::printf("}");
    }
    std::printf("}\n");
    std::fflush(stdout);
}
// Use the same optimized conversion selected by the actual Q2 CPU matmul.
// Replaying the captured input separately distinguishes accumulated scalar/SIMD
// differences from the much larger discontinuity of an activation code change.
static bool diagnose_f32(const Reference &reference, const Result &f32, ModelWeights &loaded,
                         Matmuls &matmuls) {
    const auto &official_rotation = reference.stages[size_t(b2::Stage::output_rotation)];
    const auto weights = loaded.bindings();
    const auto *weight_traits = ggml_get_type_traits_cpu(GGML_TYPE_Q2_0);
    check(weight_traits->vec_dot_type == GGML_TYPE_Q8_0 && ggml_blck_size(GGML_TYPE_Q8_0) == 32 &&
              ggml_type_size(GGML_TYPE_Q8_0) == 34,
          "unexpected activation quantization layout");
    const auto quantize = ggml_get_type_traits_cpu(weight_traits->vec_dot_type)->from_float;
    check(quantize && f32.rotation.size() == official_rotation.size(),
          "missing optimized Q8 converter or rotation");
    const size_t row_bytes = ggml_row_size(GGML_TYPE_Q8_0, b2::hidden);
    std::vector<uint8_t> actual(row_bytes), expected(row_bytes);
    size_t changed_code_bytes = 0, changed_scale_blocks = 0, changed_rows = 0;
    for (size_t token = 0; token < sequence_tokens; ++token) {
        quantize(f32.rotation.data() + token * b2::hidden, actual.data(), b2::hidden);
        quantize(official_rotation.data() + token * b2::hidden, expected.data(), b2::hidden);
        changed_rows += actual != expected;
        for (size_t block = 0; block < row_bytes; block += 34) {
            changed_scale_blocks += std::memcmp(actual.data() + block, expected.data() + block, 2) != 0;
            for (size_t code = 2; code < 34; ++code)
                changed_code_bytes += actual[block + code] != expected[block + code];
        }
    }
    Error replay_error;
    Vec output(8 * b2::hidden);
    for (size_t token = 0; token < sequence_tokens; token += 8) {
        check(Matmuls::compute(&matmuls, weights.output, official_rotation.data() + token * b2::hidden, 8,
                               output.data()),
              "official output projection replay failed");
        replay_error.add(output.data(), reference.branch().data() + token * b2::hidden, output.size());
    }
    bool passed = replay_error.maximum == 0;
    // Preprojection arithmetic is compared relative to its measured magnitude;
    // the separate quantized projection bounds allow only the diagnosed code
    // discontinuity. These fixture regression limits do not qualify precision modes.
    for (size_t stage = 0; stage < size_t(b2::Stage::output_projection); ++stage) {
        const auto &e = f32.stages[stage];
        passed &= e.relative() < 2e-6 && e.maximum / std::max(e.reference_maximum, 1e-30) < 2e-6;
    }
    for (const auto pair : {std::make_pair(&f32.output, &reference.output()),
                            std::make_pair(&f32.branch, &reference.branch())}) {
        const auto error = compare(*pair.first, *pair.second);
        passed &= error.aggregate.relative() < 1e-4 && error.worst_window_relative < 3e-4 &&
                  error.aggregate.maximum / std::max(error.aggregate.reference_maximum, 1e-30) < 1e-4;
        if (error.aggregate.maximum != 0)
            passed &= changed_code_bytes != 0 || changed_scale_blocks != 0;
    }
    const auto state = compare(f32.recurrent, reference.recurrent);
    passed &= state.aggregate.relative() < 2e-6 && state.worst_window_relative < 2e-6 &&
              state.aggregate.maximum / std::max(state.aggregate.reference_maximum, 1e-30) < 2e-6;
    passed &= compare(f32.convolution, reference.convolution).aggregate.maximum == 0;
    std::printf("{\"layer\":%u,\"f32_reference_bounds_passed\":%s,\"official_rotation_projection_replay\":",
                reference.layer, passed ? "true" : "false");
    print_metric(replay_error);
    std::printf(",\"optimized_q8_input_difference\":{\"rows\":%zu,\"code_bytes\":%zu,\"scale_blocks\":%zu},"
                "\"preprojection_and_state_relative_tolerance\":2e-6,"
                "\"quantized_projection_relative_tolerance\":1e-4,"
                "\"quantized_projection_worst_window_relative_tolerance\":3e-4}\n",
                changed_rows, changed_code_bytes, changed_scale_blocks);
    std::fflush(stdout);
    return passed;
}
int main(int argc, char **argv) {
    check(argc == 2 || argc == 3, "usage: bonsai2-precision-test MODEL.gguf [EVIDENCE_DIR]");
    const std::filesystem::path evidence = argc == 3 ? argv[2] : ".zig-cache/bonsai2-precision";
    std::filesystem::create_directories(evidence);
    llama_log_set(log_ignore, nullptr);
    llama_backend_init();
    ModelWeights early(argv[1], 0), late(argv[1], 22);
    Reference first(0), second(22);
    capture_reference(argv[1], early, late, first, second, evidence);
    bool exact_partitions = true, baseline_passed = true;
    size_t variants = 0;
    for (size_t layer = 0; layer < 2; ++layer) {
        const auto &reference = layer == 0 ? first : second;
        auto &weights = layer == 0 ? early : late;
        Matmuls matmuls(weights);
        const auto f32 = replay(reference, weights, matmuls, b2::StatePrecision::f32, 1, 1);
        baseline_passed &= diagnose_f32(reference, f32, weights, matmuls);
        for (const auto precision :
             {b2::StatePrecision::f32, b2::StatePrecision::f16, b2::StatePrecision::bf16,
              b2::StatePrecision::q16_row, b2::StatePrecision::q8_row, b2::StatePrecision::f16_ftz,
              b2::StatePrecision::bf16_trunc}) {
            Result rounded;
            if (precision != b2::StatePrecision::f32)
                rounded = replay(reference, weights, matmuls, precision, 1, 1);
            const auto &single = precision == b2::StatePrecision::f32 ? f32 : rounded;
            report(reference, single, f32, precision, 1, 1, 0);
            ++variants;
            for (uint32_t tile : {8u, 4u}) {
                const auto chunk = replay(reference, weights, matmuls, precision, 8, tile);
                const double error = continuity(chunk, single);
                exact_partitions &= error == 0;
                report(reference, chunk, f32, precision, 8, tile, error);
                ++variants;
            }
        }
    }
    llama_backend_free();
    std::printf("{\"passed\":%s,\"tokens\":256,\"layers\":[0,22],\"variants\":%zu,"
                "\"f32_reference_bounds_passed\":%s,\"all_partition_results_exact\":%s,\"state_rounding\":"
                "\"after every "
                "token output\","
                "\"precision_quality_threshold\":null,\"scope\":\"two isolated blocks, "
                "canonical upstream inputs, F32 arithmetic and backing; logical traffic "
                "only\"}\n",
                exact_partitions && baseline_passed ? "true" : "false", variants,
                baseline_passed ? "true" : "false", exact_partitions ? "true" : "false");
    return exact_partitions && baseline_passed ? 0 : 1;
}
