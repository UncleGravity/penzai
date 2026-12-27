// SPDX-License-Identifier: Apache-2.0
// Private little-endian pipe for apps/cli/device.py. One reset per session.
#include "record.hpp"

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <string_view>

namespace {
using namespace penzai;
using Clock = std::chrono::steady_clock;

uint64_t nanos(Clock::time_point start) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count());
}

Status serve(AsicClient& client, RecordingTransport& tap) {
    PENZAI_TRY_ASSIGN(const auto info, client.info());
    if (info.layout_profile != kProfile2Layout || info.revision != kProfile2Rev3 ||
        info.capacity_bytes != kProfile2Capacity || info.lanes != kProfile2Lanes ||
        (info.capabilities & kCapBlockScaleFp32) == 0) {
        return Error{ErrorCode::HardwareIdentity, "expected a Shohin Profile 2 Rev 3 endpoint"};
    }
    AsicTiler tiler(client, /*overlap_weights=*/false, /*collect_stats=*/false);
    if (std::puts("PZ1") < 0 || std::fflush(stdout)) return Error{ErrorCode::IoFailure, "pipe closed"};

    while (true) {
        std::array<uint32_t, 3> shape{};
        const size_t got = std::fread(shape.data(), 1, sizeof(shape), stdin);
        if (!got && std::feof(stdin)) return Ok{};
        if (got != sizeof(shape)) return Error{ErrorCode::IoFailure, "short projection header"};
        const auto [m, n, k] = shape;
        // Bound allocations before reading operands. K*128 <= 2^24 keeps all partial sums exact.
        if (!m || !n || !k || k % 64 || k > 131072 || m > 65536 || n > 65536 ||
            uint64_t{m} * n * k > (1ULL << 30) || uint64_t{m + n} * k > (1ULL << 26)) {
            return Error{ErrorCode::OutOfRange, "invalid or oversized Q2 projection"};
        }
        std::vector<int8_t> x(m * k), w(n * k);
        if (std::fread(x.data(), 1, x.size(), stdin) != x.size() ||
            std::fread(w.data(), 1, w.size(), stdin) != w.size()) {
            return Error{ErrorCode::IoFailure, "short projection operands"};
        }
        if (!std::ranges::all_of(w, [](int v) { return -1 <= v && v <= 1; })) {
            return Error{ErrorCode::InvalidArgument, "non-ternary Q2 operand"};
        }

        const auto packing = Clock::now();
        constexpr uint16_t one = 0x3c00;  // host graph applies real scales after readback
        const auto depth = projection_tile_k(info, n, k, WeightFormat::Q2_0, ScaleGroup::K64);
        PENZAI_TRY_ASSIGN(const auto packed, pack_dense_projection(
            w, std::vector<uint16_t>(n * k / 64, one), n, k, WeightFormat::Q2_0, ScaleGroup::K64, depth));
        const QuantizedActivations acts{m, k, std::move(x), std::vector<uint16_t>(m * k / 32, one)};
        const auto pack_ns = nanos(packing);

        std::vector<float> out(m * n);
        tap.clear();
        const auto start = tap.total_cycles();
        const auto execution = Clock::now();
        PENZAI_TRY_ASSIGN(const auto stats, tiler.execute_projection(packed, acts, out));
        const auto execute_ns = nanos(execution);
        const std::array<uint64_t, 8> header{
            tap.total_cycles() - start, tap.sent, tap.received, packed.tile_k, packed.tile_n,
            stats.tiles_executed, pack_ns, execute_ns};
        std::vector<int32_t> sums;
        sums.reserve(out.size());
        for (const float v : out) {
            if (!(v >= -16777216.f && v <= 16777216.f) ||
                static_cast<float>(static_cast<int32_t>(v)) != v) {
                return Error{ErrorCode::ComputeFault, "invalid integer sum in Q2 readback"};
            }
            sums.push_back(static_cast<int32_t>(v));
        }
        if (std::fwrite(header.data(), sizeof(header), 1, stdout) != 1 ||
            std::fwrite(sums.data(), sizeof(int32_t), sums.size(), stdout) != sums.size() ||
            (!tap.tx.empty() && std::fwrite(tap.tx.data(), 1, tap.tx.size(), stdout) != tap.tx.size()) ||
            (!tap.rx.empty() && std::fwrite(tap.rx.data(), 1, tap.rx.size(), stdout) != tap.rx.size()) ||
            std::fflush(stdout)) {
            return Error{ErrorCode::IoFailure, "short projection response"};
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--backends") {
        std::puts("cpu-ref");
#ifdef PENZAI_WITH_VERILATOR
        std::puts("asic-sim");
#endif
#if defined(__linux__) && defined(__aarch64__)
        std::puts("asic");
#endif
        return 0;
    }
    if (argc != 2 && !(argc == 3 && std::string_view(argv[2]) == "--capture")) return 2;
    std::signal(SIGPIPE, SIG_IGN);  // still finish and disarm on a disconnected caller
    auto transport = open_transport(argv[1]);
    if (!transport) {
        std::fprintf(stderr, "%s\n", transport.error().message.c_str());
        return 1;
    }
    auto tap = std::make_unique<RecordingTransport>(std::move(*transport), argc == 3);
    auto& observer = *tap;
    AsicClient client(std::move(tap));
    Status status = client.reset();
    if (status) status = serve(client, observer);
    if (!status) std::fprintf(stderr, "%s\n", status.error().message.c_str());
    const auto finish = observer.finish();
    if (!finish) std::fprintf(stderr, "%s\n", finish.error().message.c_str());
    return status && finish ? 0 : 1;
}
