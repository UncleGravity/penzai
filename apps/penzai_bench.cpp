// SPDX-License-Identifier: Apache-2.0
// Standalone Penzai hardware bring-up and throughput benchmark (zero llama.cpp dependency).
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "penzai/device.hpp"
#include "penzai/packing.hpp"
#include "penzai/types.hpp"

using namespace penzai;

namespace {

void print_usage(const char* argv0) {
    std::fprintf(stderr,
                 "Usage: %s [--backend cpu-ref|asic-sim|asic] [--mmio 0xA0010000] "
                 "[--format q1|q2|sherry|q4|q8] [--m 4] [--n 128] [--k 512]\n",
                 argv0);
}

WeightFormat parse_format(std::string_view s, ScaleGroup& out_sg) {
    if (s == "q1" || s == "q1_0") {
        out_sg = ScaleGroup::K128;
        return WeightFormat::Q1_0;
    }
    if (s == "q2" || s == "q2_0") {
        out_sg = ScaleGroup::K64;
        return WeightFormat::Q2_0;
    }
    if (s == "sherry" || s == "sherry34" || s == "q1_58") {
        out_sg = ScaleGroup::K32;
        return WeightFormat::Sherry34;
    }
    if (s == "q8" || s == "q8_0") {
        out_sg = ScaleGroup::K32;
        return WeightFormat::Q8_0;
    }
    out_sg = ScaleGroup::K32;
    return WeightFormat::Q4_0;
}

const char* format_name(WeightFormat fmt) {
    switch (fmt) {
        case WeightFormat::Q1_0: return "Q1_0";
        case WeightFormat::Q2_0: return "Q2_0";
        case WeightFormat::Sherry34: return "SHERRY34";
        case WeightFormat::Q4_0: return "Q4_0";
        case WeightFormat::Q8_0: return "Q8_0";
    }
    return "UNKNOWN";
}

}  // namespace

int main(int argc, char** argv) {
    std::string backend = "asic-sim";
    std::string fmt_str = "q4";
    uint64_t mmio_base = 0xA0010000ULL;
    uint32_t m = 4;
    uint32_t n = 128;
    uint32_t k = 512;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--backend" && i + 1 < argc) {
            backend = argv[++i];
        } else if (arg == "--format" && i + 1 < argc) {
            fmt_str = argv[++i];
        } else if (arg == "--mmio" && i + 1 < argc) {
            mmio_base = std::strtoull(argv[++i], nullptr, 0);
        } else if (arg == "--m" && i + 1 < argc) {
            m = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 0));
        } else if (arg == "--n" && i + 1 < argc) {
            n = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 0));
        } else if (arg == "--k" && i + 1 < argc) {
            k = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 0));
        } else {
            print_usage(argv[0]);
            return 2;
        }
    }

    std::unique_ptr<WireTransport> tr;
    if (backend == "cpu-ref") {
        tr = make_cpu_ref_transport();
    } else if (backend == "asic-sim") {
        auto r = make_verilator_asic_transport();
        if (!r) {
            std::fprintf(stderr, "ERROR: asic-sim unavailable: %s\n", r.error().message.c_str());
            return 1;
        }
        tr = std::move(*r);
    } else if (backend == "asic") {
        auto r = make_kr260_asic_transport(mmio_base);
        if (!r) {
            std::fprintf(stderr, "ERROR: KR260 ASIC bridge open failed: %s\n", r.error().message.c_str());
            return 1;
        }
        tr = std::move(*r);
    } else {
        std::fprintf(stderr, "ERROR: unknown backend '%s'\n", backend.c_str());
        return 2;
    }

    AsicClient client(std::move(tr));
    if (auto r = client.reset(); !r) {
        std::fprintf(stderr, "ERROR: reset failed: %s\n", r.error().message.c_str());
        return 1;
    }
    auto info = client.info();
    if (!info) {
        std::fprintf(stderr, "ERROR: INFO failed: %s\n", info.error().message.c_str());
        return 1;
    }

    std::printf("Penzai Bench  backend=%s  layout=%u rev=%u  sram=%uB  burst=%uB  lanes=%u  caps=0x%03X\n",
                backend.c_str(), info->layout_profile, info->revision,
                info->capacity_bytes, info->max_transfer_bytes, info->lanes, info->capabilities);

    ScaleGroup sg = ScaleGroup::K32;
    const WeightFormat fmt = parse_format(fmt_str, sg);
    const uint32_t gsize = (sg == ScaleGroup::K32) ? 32U : (sg == ScaleGroup::K64 ? 64U : 128U);
    const uint32_t gpr = k / gsize;

    std::vector<int8_t> weights(static_cast<size_t>(n) * k);
    std::vector<uint16_t> scales(static_cast<size_t>(n) * gpr, f32_to_f16_bits(0.125f));
    std::vector<float> acts(static_cast<size_t>(m) * k);
    for (uint32_t r = 0; r < n; ++r) {
        for (uint32_t col = 0; col < k; ++col) {
            const size_t i = static_cast<size_t>(r) * k + col;
            const int v = static_cast<int>((i * 19 + 3) % 17) - 8;
            switch (fmt) {
                case WeightFormat::Q1_0: weights[i] = (v >= 0) ? 1 : -1; break;
                case WeightFormat::Q2_0: weights[i] = static_cast<int8_t>((static_cast<int>(i) % 3) - 1); break;
                case WeightFormat::Sherry34: {
                    const uint32_t zpos = (r + (col / 4u)) % 4u;
                    weights[i] = ((col % 4u) == zpos) ? int8_t{0} : (((r + col) % 2u) ? int8_t{1} : int8_t{-1});
                    break;
                }
                case WeightFormat::Q4_0: weights[i] = static_cast<int8_t>((static_cast<int>(i) % 16) - 8); break;
                case WeightFormat::Q8_0: weights[i] = static_cast<int8_t>(v * 11); break;
            }
        }
    }
    for (size_t i = 0; i < acts.size(); ++i) {
        acts[i] = std::cos(static_cast<float>(i) * 0.041f);
    }

    auto proj = pack_dense_projection(weights, scales, n, k, fmt, sg);
    auto qacts = quantize_activations_k32(acts, m, k);
    if (!proj || !qacts) {
        std::fprintf(stderr, "ERROR: packing/quantization failed\n");
        return 1;
    }

    std::vector<float> out_seq(static_cast<size_t>(m) * n, 0.0f);
    std::vector<float> out_pp(static_cast<size_t>(m) * n, 0.0f);

    // 1. Sequential mode
    const uint64_t cyc_seq_0 = client.transport().total_cycles();
    const auto t0 = std::chrono::steady_clock::now();
    auto m_seq = AsicTiler(client, /*enable_ping_pong=*/false).execute_projection(*proj, *qacts, out_seq);
    const auto t1 = std::chrono::steady_clock::now();
    const uint64_t cyc_seq = client.transport().total_cycles() - cyc_seq_0;
    if (!m_seq) {
        std::fprintf(stderr, "ERROR: sequential execute failed: %s\n", m_seq.error().message.c_str());
        return 1;
    }

    // 2. Concurrent ping-pong mode
    const uint64_t cyc_pp_0 = client.transport().total_cycles();
    const auto t2 = std::chrono::steady_clock::now();
    auto m_pp = AsicTiler(client, /*enable_ping_pong=*/true).execute_projection(*proj, *qacts, out_pp);
    const auto t3 = std::chrono::steady_clock::now();
    const uint64_t cyc_pp = client.transport().total_cycles() - cyc_pp_0;
    if (!m_pp) {
        std::fprintf(stderr, "ERROR: ping-pong execute failed: %s\n", m_pp.error().message.c_str());
        return 1;
    }

    size_t mismatches = 0;
    for (size_t i = 0; i < out_seq.size(); ++i) {
        if (f32_to_bits(out_seq[i]) != f32_to_bits(out_pp[i])) ++mismatches;
    }

    const double seq_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double pp_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    const double speedup_pct = (cyc_seq > 0)
        ? 100.0 * static_cast<double>(cyc_seq - cyc_pp) / static_cast<double>(cyc_seq)
        : 0.0;

    std::printf("Projection    fmt=%s  shape=(%u x %u x %u)  tiles=%zu  bit_exact=%s\n",
                format_name(fmt), m, n, k, proj->tiles.size(), (mismatches == 0 ? "YES" : "NO"));
    std::printf("Sequential    wall=%.2f ms  rtl_cycles=%llu  eng_compute=%llu  eng_wait=%llu  sram_ops=%llu\n",
                seq_ms, static_cast<unsigned long long>(cyc_seq),
                static_cast<unsigned long long>(m_seq->engine_cycles_compute),
                static_cast<unsigned long long>(m_seq->engine_cycles_wait),
                static_cast<unsigned long long>(m_seq->sram_ops));
    std::printf("Ping-Pong     wall=%.2f ms  rtl_cycles=%llu  speedup=-%.1f%%  max_active_banks=%u\n",
                pp_ms, static_cast<unsigned long long>(cyc_pp), speedup_pct,
                client.transport().max_active_banks());

    return (mismatches == 0 && client.transport().max_active_banks() <= 1) ? 0 : 1;
}
