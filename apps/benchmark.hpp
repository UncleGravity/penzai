// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "record.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <string_view>

namespace bench {

// Reject malformed dimensions before allocating tensors or touching a board.
inline bool number(std::string_view text, uint32_t& value, bool allow_zero = false) {
    const char* end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    return result.ec == std::errc{} && result.ptr == end && (value || allow_zero);
}

inline bool valid_shape(uint32_t m, uint32_t n, uint32_t k) {
    // Bound all three tensor allocations and the work of a synthetic run.
    if (m && n && k && std::max({m, n, k}) <= 131072 &&
        uint64_t{m} * n * k <= (1ULL << 30) &&
        std::max({uint64_t{m} * n, uint64_t{m} * k, uint64_t{n} * k}) <= (1U << 26)) return true;
    std::fprintf(stderr, "Oversized or empty benchmark shape\n");
    return false;
}

struct Options {
    uint32_t repeat = 1;
    uint32_t warmup = 0;
    bool json = false;
    bool capture = false;

    bool parse(int& i, int argc, char** argv) {
        const std::string_view arg(argv[i]);
        if (arg == "--json") json = true;
        else if (arg == "--capture") capture = json = true;
        else if (arg == "--repeat" && i + 1 < argc) return number(argv[++i], repeat);
        else if (arg == "--warmup" && i + 1 < argc) return number(argv[++i], warmup, true);
        else return false;
        return true;
    }
};

struct Sample {
    double wall_ms = 0;
    uint64_t cycles = 0, sent = 0, received = 0;

    // Warmups and samples use the same runtime, device and packed weights.
    template<typename Run>
    bool measure(penzai::RecordingTransport& tap, const Options& opts, Run run) {
        std::vector<double> times;
        for (uint64_t i = 0; i < uint64_t{opts.warmup} + opts.repeat; ++i) {
            tap.clear();
            const auto before = tap.total_cycles();
            const auto start = std::chrono::steady_clock::now();
            const auto st = run();
            const auto end = std::chrono::steady_clock::now();
            if (!st) {
                std::fprintf(stderr, "Execution failed: %s\n", st.error().message.c_str());
                return false;
            }
            if (i < opts.warmup) continue;
            times.push_back(std::chrono::duration<double, std::milli>(end - start).count());
            cycles = tap.total_cycles() - before;
            sent = tap.sent;
            received = tap.received;
        }
        std::sort(times.begin(), times.end());
        wall_ms = (times[(times.size() - 1) / 2] + times[times.size() / 2]) / 2;
        return true;
    }

    void fields(bool rtl) const {
        std::printf("\"wall_ms\":%.9g,\"sent\":%" PRIu64 ",\"received\":%" PRIu64 ",\"rtl_cycles\":",
                    wall_ms, sent, received);
        if (rtl) std::printf("%" PRIu64, cycles);
        else std::printf("null");
    }
};

// The CLI splits this record after the JSON line. TX contains the actual
// packed operands and commands. RX includes responses, CRCs and readbacks.
inline bool capture(const penzai::RecordingTransport& tap, std::span<const float> out) {
    return std::fwrite(tap.tx.data(), 1, tap.tx.size(), stdout) == tap.tx.size() &&
           std::fwrite(tap.rx.data(), 1, tap.rx.size(), stdout) == tap.rx.size() &&
           std::fwrite(out.data(), sizeof(float), out.size(), stdout) == out.size() &&
           std::fflush(stdout) == 0;
}

inline bool finish(penzai::RecordingTransport& tap) {
    if (auto st = tap.finish(); !st) {
        std::fprintf(stderr, "Completion failed: %s\n", st.error().message.c_str());
        return false;
    }
    return tap.max_active_banks() <= 1;
}

}  // namespace bench
