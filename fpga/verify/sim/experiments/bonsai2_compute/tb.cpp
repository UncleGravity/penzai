#include "fixture.h"

static void runCase(Simulation &sim, ModelWeights &loaded, const Vec &inputs,
                    uint32_t position, uint8_t tokens, bool relocated) {
    sim.profile = {};
    const std::string output_prefix = "layer" + std::to_string(loaded.layer) + "-position" + std::to_string(position);
    const auto weights = loaded.bindings();
    const size_t n = size_t(tokens) * 2048;
    const uint32_t source = tokens == 1 ? 4096 : 0;
    const uint32_t destination = relocated ? 256 : 0;
    constexpr uint32_t gamma = 70000, signs = 81920, output = 94000;
    const uint8_t q8_region = relocated ? 3 : 2;
    sim.initialize();
    sim.write(1, source, inputs.data() + position * 2048, n * 4);
    sim.write(0, gamma, weights.input_norm.data, 8192);
    sim.write(0, signs, weights.signs2048.data, 8192);
    Vec reference(n);
    for (uint8_t t = 0; t < tokens; ++t)
        b2::arithmetic::rms(inputs.data() + (position + t) * 2048, weights.input_norm.data,
                            reference.data() + t * 2048, 2048, weights.epsilon);
    Descriptor d; d.tokens = tokens; d.source = source; d.destination = destination; d.aux = gamma;
    const auto norm_cycles = sim.run(d);
    auto normalized = sim.floats(0, destination, n);
    saveOutput(output_prefix + "-norm.f32", normalized.data(), normalized.size() * sizeof(float));
    Metric norm; norm.add(normalized.data(), reference.data(), n);
    check(norm.relative() < 1e-3, "RMS characterization guard exceeded");
    Vec local_rotation = normalized; rotate(local_rotation, weights); rotate(reference, weights);
    d.op = 1; d.tokens = 1; d.source_region = d.destination_region = d.aux_region = 0;
    uint64_t rotation_cycles = 0;
    for (size_t i = 0; i < n; i += 512) {
        d.source = d.destination = destination + uint32_t(i * 4);
        d.aux = signs + uint32_t(i % 2048 * 4);
        rotation_cycles += sim.run(d);
    }
    auto rotated = sim.floats(0, destination, n);
    saveOutput(output_prefix + "-rotation.f32", rotated.data(), rotated.size() * sizeof(float));
    Metric rotation, rotation_chain;
    rotation.add(rotated.data(), local_rotation.data(), n);
    rotation_chain.add(rotated.data(), reference.data(), n);
    check(rotation.relative() < 1e-4 && rotation_chain.relative() < 2e-3, "FWHT characterization guard exceeded");
    d.op = 2; d.tokens = tokens; d.source = destination; d.destination = 0; d.destination_region = q8_region;
    const auto pack_cycles = sim.run(d);
    auto packed = sim.read(q8_region, 0, size_t(tokens) * 2176, true);
    saveOutput(output_prefix + "-pack.q8", packed.data(), packed.size());
    GroupedMatmuls matmuls;
    const auto local_packed = quantize(rotated, matmuls), reference_packed = quantize(reference, matmuls);
    const auto unpacked = dequantize(packed), local_unpacked = dequantize(local_packed),
        reference_unpacked = dequantize(reference_packed);
    Metric packing, packing_chain;
    packing.add(unpacked.data(), local_unpacked.data(), n);
    packing_chain.add(unpacked.data(), reference_unpacked.data(), n);
    check(packing.relative() < 1e-3, "Q8 characterization guard exceeded");
    size_t changed_scales = 0, changed_codes = 0, chain_scales = 0, chain_codes = 0;
    for (size_t i = 0; i < packed.size(); i += 34) {
        changed_scales += std::memcmp(packed.data() + i, local_packed.data() + i, 2) != 0;
        chain_scales += std::memcmp(packed.data() + i, reference_packed.data() + i, 2) != 0;
        for (size_t j = 2; j < 34; ++j) {
            changed_codes += packed[i+j] != local_packed[i+j];
            chain_codes += packed[i+j] != reference_packed[i+j];
        }
    }
    Metric projection, chain;
    uint64_t projection_cycles = 0;
    // Three distinct weight roles, preserving all2048 columns for every dot.
    // The O matrix is exercised as a kernel here on this path's activation;
    // this is not the full model's attention-to-O topology.
    const b2::Matrix matrices[] = {weights.qkv, weights.z, weights.output};
    const uint32_t first_rows[] = {4096 + 512, 1024, 1536};
    for (size_t role = 0; role < 3; ++role) {
        bp::Weights stream;
        check(bp::pack(matrices[role], first_rows[role], stream), "Bonsai Q2 weight packing rejected");
        d.op = 3; d.source_region = q8_region; d.source = 0;
        d.destination_region = 0; d.destination = output;
        projection_cycles += sim.run(d, &stream);
        Vec actual(tokens * 16), local(tokens * 16), expected(tokens * 16);
        for (uint8_t t = 0; t < tokens; ++t) {
            const auto row = sim.floats(0, output + t * d.stride, 16);
            std::copy(row.begin(), row.end(), actual.begin() + t * 16);
        }
        saveOutput(output_prefix + "-projection" + std::to_string(role) + ".f32", actual.data(), actual.size() * sizeof(float));
        check(GroupedMatmuls::projectQ2(&matmuls, matrices[role], packed.data(), 2176, tokens,
            first_rows[role], 16, local.data(), 16), "CPU local dot failed");
        check(GroupedMatmuls::projectQ2(&matmuls, matrices[role], reference_packed.data(), 2176, tokens,
            first_rows[role], 16, expected.data(), 16), "CPU chain dot failed");
        projection.add(actual.data(), local.data(), actual.size());
        chain.add(actual.data(), expected.data(), actual.size());
    }
    // Characterization guards detect wiring/numerical regressions; these are
    // not a full-model quality acceptance policy or a claim of bit equivalence.
    check(projection.relative() < 1e-4 && chain.relative() < 1e-2, "projection characterization guard exceeded");
    sim.verifyUntouched();
    std::printf("{\"layer\":%u,\"position\":%u,\"tokens\":%u,\"relocated\":%s,",
        loaded.layer, position, tokens, relocated ? "true" : "false");
    norm.print("norm"); std::printf(","); rotation.print("rotation_local"); std::printf(",");
    rotation_chain.print("rotation_chain"); std::printf(","); packing.print("packing_local"); std::printf(",");
    packing_chain.print("packing_chain"); std::printf(",");
    projection.print("projection_local"); std::printf(","); chain.print("projection_chain");
    std::printf(",\"changed_q8_scales\":%zu,\"changed_q8_codes\":%zu,"
        "\"chain_changed_q8_scales\":%zu,\"chain_changed_q8_codes\":%zu,"
        "\"cycles\":{\"norm\":%llu,\"rotation\":%llu,\"pack\":%llu,\"projection\":%llu},"
        "\"canaries\":true,\"real_rtl_arithmetic\":true,\"hardware_throughput_qualified\":false,",
        changed_scales, changed_codes, chain_scales, chain_codes, (unsigned long long)norm_cycles, (unsigned long long)rotation_cycles,
        (unsigned long long)pack_cycles, (unsigned long long)projection_cycles);
    std::printf("\"fwht_tile\":%s,\"scratch_fast\":%s,\"injected_stalls\":%s,\"profile\":{",
        sim.rtl.variant_tile ? "true" : "false", sim.rtl.variant_fast ? "true" : "false", sim.stalls ? "true" : "false");
    const char *names[] = {"norm", "rotation", "pack", "projection"};
    for (size_t i = 0; i < sim.profile.size(); ++i) {
        if (i) std::printf(",");
        sim.profile[i].print(names[i]);
    }
    std::printf("}}\n");
    std::fflush(stdout);
}
static void negativeCases(Simulation &sim) {
    const auto begin = sim.reads + sim.writes;
    Descriptor d; d.source = 1; sim.run(d, nullptr, 1);
    d = {}; d.tokens = 0; sim.run(d, nullptr, 3);
    d = {}; d.destination = 70000; sim.run(d, nullptr, 3);
    d = {}; d.op = 1; d.tokens = 8; sim.run(d, nullptr, 3);
    d = {}; d.op = 2; d.destination_region = 0; sim.run(d, nullptr, 3);
    d = {}; d.op = 2; d.destination_region = 2; d.first_token = 7; d.tokens = 8; sim.run(d, nullptr, 3);
    d = {}; d.op = 3; d.source_region = 2; d.destination_region = 1; sim.run(d, nullptr, 3);
    d = {}; d.op = 3; d.source_region = 2; d.stride = 16; sim.run(d, nullptr, 1);
    check(sim.reads + sim.writes == begin, "invalid descriptor touched scratch");
    std::printf("{\"aggregate_invalid_descriptors\":8,\"no_scratch_io\":true}\n");
}
int main(int argc, char **argv) {
    check(argc == 3, "usage: Vbonsai2_compute_sim MODEL.gguf CANONICAL_CAPTURE_DIR");
    Verilated::commandArgs(argc, argv);
    llama_log_set(log_ignore, nullptr); llama_backend_init();
    Simulation simulation;
    negativeCases(simulation);
    for (uint32_t layer : {0u, 22u}) {
        ModelWeights weights(argv[1], layer);
        Vec inputs(256 * 2048);
        std::ifstream input(std::filesystem::path(argv[2]) / ("layer" + std::to_string(layer) + "-input.f32"), std::ios::binary);
        check(bool(input.read(reinterpret_cast<char *>(inputs.data()), inputs.size() * 4)), "missing bounded canonical input capture");
        runCase(simulation, weights, inputs, 0, 1, false);
        runCase(simulation, weights, inputs, 8, 8, false);
        runCase(simulation, weights, inputs, 248, 8, true);
    }
    llama_backend_free();
    std::printf("{\"status\":\"pass\",\"model_cases\":6,\"model_tokens\":34,\"operations\":%llu,"
        "\"scratch_reads\":%llu,\"scratch_writes\":%llu,\"simulated_cycles\":%llu}\n",
        (unsigned long long)simulation.operations, (unsigned long long)simulation.reads,
        (unsigned long long)simulation.writes, (unsigned long long)simulation.cycles);
}
