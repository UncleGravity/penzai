// Exercise the exact registered OOC composition through its sampled boundary.
// Golden files are measured RTL outputs from the independently CPU-checked
// arithmetic benchmark. They are only read for comparison, never fed to RTL.
#include "Vbonsai2_compute_integrated.h"
#include "verilated.h"
#include "bonsai2_test_fixture.h"
#include "bonsai2_projection_fixture.h"
#include "../engine/experimental/bonsai2_device.h"

using namespace bonsai2_fixture;
namespace bd = b2::device;
namespace bp = bonsai2_projection_fixture;

struct Descriptor {
    uint8_t op = 0, tokens = 1, source_region = 1, destination_region = 0, aux_region = 0;
    uint32_t source = 0, destination = 0, aux = 70000, stride = 128;
    uint8_t first_token = 0;
};

struct Simulation {
    Vbonsai2_compute_integrated rtl;
    uint64_t cycles = 0, transfers = 0, operations = 0, checked_bytes = 0, checked_files = 0;
    uint32_t tag = 1;
    std::array<std::vector<uint8_t>, 4> expected;

    Simulation() {
        expected[0].resize(98304); expected[1].resize(65536);
        expected[2].resize(17408); expected[3].resize(17408);
        rtl.rst_n = 0;
        for (unsigned i = 0; i < 4; ++i) tick();
        rtl.rst_n = 1;
        for (unsigned i = 0; i < 4; ++i) tick();
    }
    void tick() {
        rtl.clk = 0; rtl.eval(); rtl.clk = 1; rtl.eval();
        rtl.clk = 0; rtl.eval(); ++cycles;
    }
    // Every drive signal crosses one input register. At the second edge the
    // core consumes it and the observation registers record that same event.
    template<class T> void pulse(T &drive) {
        drive = 1; tick(); drive = 0; tick();
    }
    template<class T> static void put(T &target, const uint8_t *bytes, size_t n) {
        std::fill_n(target.data(), (n + 3) / 4, 0u);
        for (size_t i = 0; i < n; ++i) target[i / 4] |= uint32_t(bytes[i]) << (8 * (i % 4));
    }
    template<class T> static std::vector<uint8_t> get(const T &source, size_t n) {
        std::vector<uint8_t> bytes(n);
        for (size_t i = 0; i < n; ++i) bytes[i] = uint8_t(source[i / 4] >> (8 * (i % 4)));
        return bytes;
    }
    static size_t unit(uint8_t region) { return region < 2 ? 16 : 34; }
    static bd::Request address(uint8_t region, size_t offset) {
        bd::Request request; request.region = bd::Region(region);
        if (region < 2) request.byte_offset = uint32_t(offset);
        else { request.token = uint8_t(offset / 2176); request.block = uint8_t(offset % 2176 / 34); }
        return request;
    }
    std::vector<uint8_t> transaction(bd::Request request) {
        request.tag = tag++;
        check(bd::validate(request) == bd::Status::ok, "invalid harness scratch request");
        rtl.drive_host_req_control = bd::control(request);
        put(rtl.drive_host_req_data, request.data.data(), 34);
        unsigned timeout = 0;
        do {
            check(++timeout < 100, "registered host request timeout");
            pulse(rtl.drive_host_req_valid);
        } while (!rtl.observe_host_req_accepted);
        while (!rtl.observe_host_rsp_valid) {
            check(++timeout < 200, "registered host response timeout"); tick();
        }
        check(rtl.observe_host_rsp_tag == request.tag && rtl.observe_host_rsp_status == 0,
              "registered scratch tag/status");
        const auto bytes = get(rtl.observe_host_rsp_data, 34);
        // Exercise response hold on changing boundary data and on both regions
        // of native RAM. The response must remain stable until consumed.
        rtl.drive_host_req_control ^= 0xaaaa555500000000ull;
        if (transfers % 127 == 0) {
            for (unsigned i = 0; i < 4; ++i) {
                tick();
                check(rtl.observe_host_rsp_valid && rtl.observe_host_rsp_tag == request.tag &&
                      get(rtl.observe_host_rsp_data, 34) == bytes, "held registered scratch response");
            }
        }
        pulse(rtl.drive_host_rsp_ready);
        check(rtl.observe_host_rsp_accepted, "registered scratch response acknowledgment");
        tick(); ++transfers;
        return bytes;
    }
    void write(uint8_t region, size_t offset, const void *data, size_t bytes) {
        check(offset % unit(region) == 0 && bytes % unit(region) == 0 &&
              offset + bytes <= expected[region].size(), "write fixture span");
        const auto *source = static_cast<const uint8_t *>(data);
        for (size_t i = 0; i < bytes; i += unit(region)) {
            auto request = address(region, offset + i); request.write = true;
            std::copy_n(source + i, unit(region), request.data.data());
            auto reply = transaction(request);
            check(std::all_of(reply.begin(), reply.end(), [](uint8_t b) { return b == 0; }), "write reply payload");
        }
        std::memmove(expected[region].data() + offset, data, bytes);
    }
    std::vector<uint8_t> read(uint8_t region, size_t offset, size_t bytes, bool adopt = false) {
        check(offset % unit(region) == 0 && bytes % unit(region) == 0 &&
              offset + bytes <= expected[region].size(), "read fixture span");
        std::vector<uint8_t> result(bytes);
        for (size_t i = 0; i < bytes; i += unit(region)) {
            const auto reply = transaction(address(region, offset + i));
            std::copy_n(reply.begin(), unit(region), result.begin() + i);
            if (region < 2) check(std::all_of(reply.begin() + 16, reply.end(), [](uint8_t b) { return b == 0; }),
                                  "raw response high bits");
        }
        if (adopt) std::copy(result.begin(), result.end(), expected[region].begin() + offset);
        return result;
    }
    void initialize() {
        for (uint8_t region = 0; region < 4; ++region) {
            std::fill(expected[region].begin(), expected[region].end(), 0xa5);
            write(region, 0, expected[region].data(), expected[region].size());
        }
    }
    void verifyUntouched() {
        for (uint8_t region = 0; region < 4; ++region)
            check(read(region, 0, expected[region].size()) == expected[region], "integrated arena canary");
    }
    void configure(const Descriptor &d, uint32_t id) {
        rtl.drive_cfg_op = d.op; rtl.drive_cfg_tag = id; rtl.drive_cfg_tokens = d.tokens;
        float epsilon = 1e-6f; std::memcpy(&rtl.drive_cfg_epsilon, &epsilon, 4);
        rtl.drive_cfg_source_region = d.source_region; rtl.drive_cfg_source_offset = d.source;
        rtl.drive_cfg_destination_region = d.destination_region; rtl.drive_cfg_destination_offset = d.destination;
        rtl.drive_cfg_aux_region = d.aux_region; rtl.drive_cfg_aux_offset = d.aux;
        rtl.drive_cfg_output_stride = d.stride; rtl.drive_cfg_first_token = d.first_token;
    }
    void run(const Descriptor &d, const bp::Weights *weights = nullptr, uint8_t status = 0) {
        const auto begin = cycles;
        const uint32_t id = tag++;
        configure(d, id);
        unsigned timeout = 0;
        do {
            check(++timeout < 100, "registered descriptor timeout");
            pulse(rtl.drive_cfg_valid);
        } while (!rtl.observe_cfg_accepted);
        configure({}, 0xdeadbeef);
        size_t sent = 0;
        while (!rtl.observe_done_valid) {
            check(cycles - begin < 3000000, "registered arithmetic timeout");
            if (weights && sent < weights->size() && cycles % 5 != 2) {
                put(rtl.drive_weight_data, (*weights)[sent].data(), 64);
                rtl.drive_weight_last = sent + 1 == weights->size();
                pulse(rtl.drive_weight_valid);
                if (rtl.observe_weight_accepted) ++sent;
            } else tick();
        }
        check(rtl.observe_done_tag == id && rtl.observe_done_status == status, "registered completion identity/status");
        if (weights && status == 0) check(sent == weights->size(), "registered weight stream count");
        for (unsigned i = 0; i < 7; ++i) {
            tick();
            check(rtl.observe_done_valid && rtl.observe_done_tag == id && rtl.observe_done_status == status &&
                  rtl.observe_busy && !rtl.observe_cfg_ready && !rtl.observe_host_req_ready,
                  "held registered completion/ownership");
        }
        pulse(rtl.drive_done_ready);
        check(rtl.observe_done_accepted, "registered done acknowledgment");
        rtl.drive_weight_last = 0; tick(); ++operations;
    }
    void compare(const std::filesystem::path &path, const std::vector<uint8_t> &actual) {
        std::ifstream input(path, std::ios::binary | std::ios::ate);
        check(bool(input) && size_t(input.tellg()) == actual.size(), "missing/wrong-sized RTL golden file");
        std::vector<uint8_t> golden(actual.size()); input.seekg(0);
        check(bool(input.read(reinterpret_cast<char *>(golden.data()), golden.size())), "golden read failed");
        if (golden != actual) {
            std::fprintf(stderr, "registered composition differs: %s\n", path.c_str());
            std::exit(1);
        }
        checked_bytes += actual.size(); ++checked_files;
    }
    void clearAndRetry(const std::filesystem::path &golden) {
        // Clear a captured command while its arithmetic is active. Core and
        // scratch memory share the same registered clear; no stale completion.
        Descriptor d; d.tokens = 8;
        configure(d, tag++); pulse(rtl.drive_cfg_valid);
        check(rtl.observe_cfg_accepted, "clear test command not accepted");
        for (unsigned i = 0; i < 32; ++i) tick();
        check(rtl.observe_busy, "clear test did not enter arithmetic");
        pulse(rtl.clear);
        for (unsigned i = 0; i < 12; ++i) {
            tick(); check(!rtl.observe_busy && !rtl.observe_done_valid && !rtl.observe_host_rsp_valid,
                          "clear left stale registered completion");
        }
        // The last canonical case left these Query inputs and gamma intact.
        // A real retry must read RAM and finish arithmetic, so stale native
        // replies cannot hide behind descriptor-only recovery.
        run(d);
        compare(golden / "layer22-position248-norm.f32", read(0, 0, 8 * 8192, true));
        d.tokens = 0; run(d, nullptr, 3);
    }
};

static void runCase(Simulation &sim, ModelWeights &loaded, const Vec &inputs,
                    const std::filesystem::path &golden, uint32_t position, uint8_t tokens, bool relocated) {
    const auto weights = loaded.bindings();
    const size_t n = size_t(tokens) * 2048;
    const uint32_t source = tokens == 1 ? 4096 : 0, destination = relocated ? 256 : 0;
    constexpr uint32_t gamma = 70000, signs = 81920, output = 94000;
    const uint8_t q8_region = relocated ? 3 : 2;
    const std::string prefix = "layer" + std::to_string(loaded.layer) + "-position" + std::to_string(position);
    sim.initialize();
    sim.write(1, source, inputs.data() + position * 2048, n * 4);
    sim.write(0, gamma, weights.input_norm.data, 8192);
    sim.write(0, signs, weights.signs2048.data, 8192);
    Descriptor d; d.tokens = tokens; d.source = source; d.destination = destination; d.aux = gamma;
    sim.run(d);
    sim.compare(golden / (prefix + "-norm.f32"), sim.read(0, destination, n * 4, true));
    d.op = 1; d.tokens = 1; d.source_region = d.destination_region = d.aux_region = 0;
    for (size_t i = 0; i < n; i += 512) {
        d.source = d.destination = destination + uint32_t(i * 4);
        d.aux = signs + uint32_t(i % 2048 * 4); sim.run(d);
    }
    sim.compare(golden / (prefix + "-rotation.f32"), sim.read(0, destination, n * 4, true));
    d.op = 2; d.tokens = tokens; d.source = destination; d.destination = 0; d.destination_region = q8_region;
    sim.run(d);
    sim.compare(golden / (prefix + "-pack.q8"), sim.read(q8_region, 0, size_t(tokens) * 2176, true));
    const b2::Matrix matrices[] = {weights.qkv, weights.z, weights.output};
    const uint32_t first_rows[] = {4096 + 512, 1024, 1536};
    for (size_t role = 0; role < 3; ++role) {
        bp::Weights stream; check(bp::pack(matrices[role], first_rows[role], stream), "Q2 fixture packing failed");
        d.op = 3; d.source_region = q8_region; d.source = 0;
        d.destination_region = 0; d.destination = output; sim.run(d, &stream);
        std::vector<uint8_t> actual;
        for (uint8_t t = 0; t < tokens; ++t) {
            const auto row = sim.read(0, output + t * d.stride, 64, true);
            actual.insert(actual.end(), row.begin(), row.end());
        }
        sim.compare(golden / (prefix + "-projection" + std::to_string(role) + ".f32"), actual);
    }
    sim.verifyUntouched();
    std::printf("{\"layer\":%u,\"position\":%u,\"tokens\":%u,\"outputs_bit_identical\":true,\"canaries\":true}\n",
                loaded.layer, position, tokens); std::fflush(stdout);
}

int main(int argc, char **argv) {
    check(argc == 4, "usage: Vbonsai2_compute_integrated MODEL.gguf CAPTURES GOLDEN_OUTPUTS");
    Verilated::commandArgs(argc, argv);
    llama_log_set(log_ignore, nullptr); llama_backend_init();
    Simulation sim;
    for (uint32_t layer : {0u, 22u}) {
        ModelWeights weights(argv[1], layer); Vec inputs(256 * 2048);
        std::ifstream input(std::filesystem::path(argv[2]) / ("layer" + std::to_string(layer) + "-input.f32"), std::ios::binary);
        check(bool(input.read(reinterpret_cast<char *>(inputs.data()), inputs.size() * 4)), "missing canonical input capture");
        runCase(sim, weights, inputs, argv[3], 0, 1, false);
        runCase(sim, weights, inputs, argv[3], 8, 8, false);
        runCase(sim, weights, inputs, argv[3], 248, 8, true);
    }
    sim.clearAndRetry(argv[3]);
    llama_backend_free();
    std::printf("{\"status\":\"pass\",\"model_cases\":6,\"model_tokens\":34,\"checked_files\":%llu,"
                "\"checked_bytes\":%llu,\"operations\":%llu,\"host_transfers\":%llu,\"cycles\":%llu,"
                "\"sampled_boundary\":true,\"clear_retry\":true,\"performance_measurement\":false}\n",
                (unsigned long long)sim.checked_files, (unsigned long long)sim.checked_bytes,
                (unsigned long long)sim.operations, (unsigned long long)sim.transfers, (unsigned long long)sim.cycles);
}
