// SPDX-License-Identifier: Apache-2.0
// Standalone Penzai hardware bring-up and throughput benchmark (zero llama.cpp dependency).
#include <bit>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <iostream>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "benchmark.hpp"
#include "penzai/fpga_engine_v9.hpp"
#include "penzai/packing.hpp"
#include "penzai/types.hpp"

using namespace penzai;

namespace {

void print_usage(const char* argv0) {
    std::fprintf(stderr,
                 "Usage: %s [--backend cpu-ref|asic-sim|asic|fpga] [--mmio 0xA0010000] "
                 "[--batch] [--format q1|q2|sherry|q4|q8] [--m 4] [--n 128] [--k 512] [--overlap] [--repeat 1] [--warmup 0] [--json] "
                 "[--model <path.gguf>] [--tokens 64] [--prefill 8] [--kv 4096] [--metrics]\n",
                 argv0);
}

std::optional<WeightFormat> parse_format(std::string_view s, ScaleGroup& out_sg) {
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
    if (s != "q4" && s != "q4_0") return std::nullopt;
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

void print_fpga_metrics(const char* label, const EngineMetricsSnapshot& m, uint32_t clk_hz) {
    if (!m.valid || m.total_cycles() == 0 || clk_hz == 0) return;
    const double tot = static_cast<double>(m.total_cycles());
    const double clk = static_cast<double>(clk_hz);
    const double sec = tot / clk;

    std::printf("\n--- Hardware Metrics [%s]  total=%llu cyc (%.2f ms)  overflow=0x%llx ---\n",
                label, static_cast<unsigned long long>(m.total_cycles()), sec * 1e3,
                static_cast<unsigned long long>(m.overflow_mask));

    struct StageRow {
        const char* name;
        size_t cyc_idx;
        size_t call_idx;
    };
    constexpr StageRow kStages[] = {
        {"embed", 2, 13},      {"attn_norm", 3, 14}, {"qkv_rope", 4, 15},
        {"kv_append", 5, 16},  {"attention", 6, 17}, {"o_resid", 7, 18},
        {"ffn_norm", 8, 19},   {"gate_up", 9, 20},   {"down", 10, 21},
        {"final_norm", 11, 22},{"lm_head", 12, 23},
    };
    for (const auto& s : kStages) {
        const uint64_t c = m.counters[s.cyc_idx];
        const uint64_t calls = m.counters[s.call_idx];
        std::printf("  %-11s %10llu cyc  %6.2f ms  (%5.1f%%)  calls=%llu\n",
                    s.name, static_cast<unsigned long long>(c),
                    (static_cast<double>(c) / clk) * 1e3,
                    100.0 * static_cast<double>(c) / tot,
                    static_cast<unsigned long long>(calls));
    }
    std::printf("  %-11s %10llu cyc  %6.2f ms  (%5.1f%%)\n",
                "idle/ovh", static_cast<unsigned long long>(m.idle_cycles()),
                (static_cast<double>(m.idle_cycles()) / clk) * 1e3,
                100.0 * static_cast<double>(m.idle_cycles()) / tot);

    const double w_bytes = static_cast<double>(m.weight_axi_r_beats()) * 16.0;
    const double h_bytes = static_cast<double>(m.history_axi_r_beats()) * 16.0;
    const double k_bytes = static_cast<double>(m.kv_axi_w_beats()) * 16.0;
    const double proj_cyc = static_cast<double>(
        m.qkv_rope_cycles() + m.o_resid_cycles() + m.gate_up_cycles() + m.down_cycles() + m.lm_head_cycles());
    const double proj_sec = (proj_cyc > 0.0) ? (proj_cyc / clk) : sec;

    std::printf("  DDR traffic : weight_rd=%.1f MiB (%.2f GB/s avg, %.2f GB/s during proj)  "
                "kv_rd=%.2f MiB (%.2f GB/s)  kv_wr=%.2f MiB\n",
                w_bytes / (1024.0 * 1024.0), (w_bytes / 1e9) / sec, (w_bytes / 1e9) / proj_sec,
                h_bytes / (1024.0 * 1024.0), (h_bytes / 1e9) / sec,
                k_bytes / (1024.0 * 1024.0));
    std::printf("  Proj stalls : beats=%llu  src_empty=%llu (%.1f%%)  cons_blk=%llu (%.1f%%)  "
                "drain=%llu  bank_wait=%llu  q8_wait=%llu/%llu  sel_full=%llu (hwm=%llu)\n",
                static_cast<unsigned long long>(m.proj_weight_beats()),
                static_cast<unsigned long long>(m.proj_weight_src_empty()),
                proj_cyc > 0.0 ? 100.0 * static_cast<double>(m.proj_weight_src_empty()) / proj_cyc : 0.0,
                static_cast<unsigned long long>(m.proj_weight_consumer_blocked()),
                proj_cyc > 0.0 ? 100.0 * static_cast<double>(m.proj_weight_consumer_blocked()) / proj_cyc : 0.0,
                static_cast<unsigned long long>(m.proj_drain()),
                static_cast<unsigned long long>(m.proj_bank_wait()),
                static_cast<unsigned long long>(m.proj_q8_req_wait()),
                static_cast<unsigned long long>(m.proj_q8_rsp_wait()),
                static_cast<unsigned long long>(m.proj_selector_full()),
                static_cast<unsigned long long>(m.proj_selector_high_water()));
    std::printf("  Weight AXI  : r_beats=%llu  gap_ports=%llu  zip_skew=%llu\n",
                static_cast<unsigned long long>(m.weight_axi_r_beats()),
                static_cast<unsigned long long>(m.weight_axi_r_gap_ports()),
                static_cast<unsigned long long>(m.weight_zip_skew()));
}

int run_fpga_bench(const std::string& model_path, uint64_t mmio_base, uint32_t decode_tokens,
                   uint32_t prefill_tokens, uint32_t kv_cap, std::string_view fmt_str,
                   bool show_metrics, bool json) {
    if (model_path.empty()) {
        std::fprintf(stderr, "ERROR: --backend fpga requires --model <path.gguf>\n");
        return 2;
    }
    const auto t_load0 = std::chrono::steady_clock::now();
    auto gguf = GgufFile::load(model_path);
    if (!gguf) {
        std::fprintf(stderr, "ERROR: GGUF load failed: %s\n", gguf.error().message.c_str());
        return 1;
    }
    const auto* emb = gguf->find_tensor("token_embd.weight");
    const EngineWeightFormat wfmt = (fmt_str == "q2" || fmt_str == "q2_0" || (emb != nullptr && emb->type == 42u))
                                        ? EngineWeightFormat::Q2_0
                                        : EngineWeightFormat::Q1_0;
    const auto spec = EngineModelSpec::bonsai_1_7b();
    auto model = gguf->bind_bonsai_model(spec, wfmt);
    if (!model) {
        std::fprintf(stderr, "ERROR: bind_bonsai_model failed: %s\n", model.error().message.c_str());
        return 1;
    }

    auto eng = FpgaEngineV9::open_kr260(mmio_base == 0xA0010000ULL ? 0xA0000000ULL : mmio_base);
    if (!eng) {
        std::fprintf(stderr, "ERROR: open_kr260 failed: %s\n", eng.error().message.c_str());
        return 1;
    }
    if (auto st = (*eng)->load_and_seal(*model, kv_cap); !st) {
        std::fprintf(stderr, "ERROR: load_and_seal failed: %s\n", st.error().message.c_str());
        return 1;
    }
    const auto t_load1 = std::chrono::steady_clock::now();
    const double load_s = std::chrono::duration<double>(t_load1 - t_load0).count();
    const double clk_mhz = static_cast<double>((*eng)->clk_hz()) / 1e6;
    if (!json) std::printf("Penzai FPGA v%u  clk=%.2f MHz  fmt=%s  ddr_used=%.1f MiB  load+seal=%.2f s\n",
                (*eng)->hw_version() & 0xFFFFu,
                clk_mhz, wfmt == EngineWeightFormat::Q1_0 ? "Q1_0" : "Q2_0",
                static_cast<double>((*eng)->ddr_bytes_used()) / (1024.0 * 1024.0), load_s);

    // 1. Prefill prompt tokens (up to 8 tokens per MMIO kick).
    // Default prompt tokens for Qwen3/Bonsai ("Hello"): [9707, ...]
    std::vector<uint32_t> prompt(std::max<uint32_t>(1u, prefill_tokens), 9707u);
    for (size_t i = 1; i < prompt.size(); ++i) prompt[i] = static_cast<uint32_t>(220u + i);

    uint32_t pos = 0;
    uint32_t next_tok = 9707u;
    uint64_t prefill_cycles = 0;
    EngineMetricsSnapshot last_prefill_metrics{};
    uint32_t last_prefill_chunk = 0;
    const auto tp0 = std::chrono::steady_clock::now();
    while (pos < prompt.size()) {
        const uint32_t chunk = static_cast<uint32_t>(std::min<size_t>(8u, prompt.size() - pos));
        const bool last = (pos + chunk == prompt.size());
        auto res = (*eng)->execute_tokens(
            pos, std::span<const uint32_t>(prompt.data() + pos, chunk), last, show_metrics && last);
        if (!res) {
            std::fprintf(stderr, "ERROR: prefill failed at pos=%u: %s\n", pos, res.error().message.c_str());
            return 1;
        }
        prefill_cycles += res->cycles;
        if (last) {
            next_tok = res->token;
            last_prefill_metrics = res->metrics;
            last_prefill_chunk = chunk;
        }
        pos += chunk;
    }
    const auto tp1 = std::chrono::steady_clock::now();
    const double prefill_s = std::chrono::duration<double>(tp1 - tp0).count();
    const double prefill_hw_s = static_cast<double>(prefill_cycles) / static_cast<double>((*eng)->clk_hz());
    if (!json) std::printf("Prefill (%u tok)  wall=%.2f ms (%.2f tok/s)  hw=%.2f ms (%.2f tok/s)  first_tok=%u\n",
                static_cast<uint32_t>(prompt.size()),
                prefill_s * 1e3, static_cast<double>(prompt.size()) / prefill_s,
                prefill_hw_s * 1e3, static_cast<double>(prompt.size()) / prefill_hw_s,
                next_tok);

    // 2. Autoregressive decode benchmark (1 token per MMIO doorbell kick).
    std::vector<uint32_t> generated;
    generated.reserve(decode_tokens);
    generated.push_back(next_tok);
    uint64_t decode_cycles = 0;
    EngineMetricsSnapshot first_decode_metrics{};
    EngineMetricsSnapshot last_decode_metrics{};
    uint32_t first_decode_pos = pos;
    uint32_t last_decode_pos = pos;
    const auto td0 = std::chrono::steady_clock::now();
    for (uint32_t step = 0; step < decode_tokens; ++step) {
        const uint32_t tok_arr[1] = {next_tok};
        const bool cap = show_metrics && (step == 0 || step + 1 == decode_tokens);
        auto res = (*eng)->execute_tokens(pos, tok_arr, /*emit_logits=*/true, cap);
        if (!res) {
            std::fprintf(stderr, "ERROR: decode failed at step=%u pos=%u: %s\n",
                         step, pos, res.error().message.c_str());
            return 1;
        }
        decode_cycles += res->cycles;
        if (step == 0) {
            first_decode_metrics = res->metrics;
            first_decode_pos = pos;
        }
        if (step + 1 == decode_tokens) {
            last_decode_metrics = res->metrics;
            last_decode_pos = pos;
        }
        next_tok = res->token;
        generated.push_back(next_tok);
        ++pos;
    }
    const auto td1 = std::chrono::steady_clock::now();
    const double decode_s = std::chrono::duration<double>(td1 - td0).count();
    const double decode_hw_s = static_cast<double>(decode_cycles) / static_cast<double>((*eng)->clk_hz());
    const double avg_cyc = static_cast<double>(decode_cycles) / static_cast<double>(decode_tokens);

    if (json) {
        std::printf("{\"clock_hz\":%u,\"ddr_bytes\":%" PRIu64 ",\"load_ms\":%.9g,"
                    "\"prefill_ms\":%.9g,\"prefill_cycles\":%" PRIu64 ",\"first_token\":%u,"
                    "\"decode_ms\":%.9g,\"decode_cycles\":%" PRIu64 ",\"tokens_per_s\":%.9g",
                    (*eng)->clk_hz(), static_cast<uint64_t>((*eng)->ddr_bytes_used()), load_s * 1e3,
                    prefill_s * 1e3, prefill_cycles, generated.front(), decode_s * 1e3, decode_cycles,
                    static_cast<double>(decode_tokens) / decode_s);
        if (show_metrics) {
            const auto counters = [](const char* name, const EngineMetricsSnapshot& metrics) {
                if (!metrics.valid) return;
                std::printf(",\"%s\":{\"overflow_mask\":%" PRIu64 ",\"counters\":[", name, metrics.overflow_mask);
                for (size_t i = 0; i < metrics.counters.size(); ++i)
                    std::printf("%s%" PRIu64, i ? "," : "", metrics.counters[i]);
                std::printf("]}");
            };
            counters("prefill_last", last_prefill_metrics);
            counters("decode_first", first_decode_metrics);
            counters("decode_last", last_decode_metrics);
        }
        std::puts("}");
        return 0;
    }
    std::printf("Decode  (%u tok)  wall=%.2f ms (%.2f tok/s)  hw=%.2f ms (%.2f tok/s)  avg=%.0f cyc/tok (%.2f ms/tok)\n",
                decode_tokens,
                decode_s * 1e3, static_cast<double>(decode_tokens) / decode_s,
                decode_hw_s * 1e3, static_cast<double>(decode_tokens) / decode_hw_s,
                avg_cyc, (decode_s * 1e3) / static_cast<double>(decode_tokens));
    std::printf("Generated token IDs:");
    for (size_t i = 0; i < std::min<size_t>(generated.size(), 24u); ++i) {
        std::printf(" %u", generated[i]);
    }
    std::printf("\n");

    if (show_metrics) {
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "prefill chunk=%u end_pos=%zu", last_prefill_chunk, prompt.size());
        print_fpga_metrics(lbl, last_prefill_metrics, (*eng)->clk_hz());
        std::snprintf(lbl, sizeof(lbl), "decode n=1 pos=%u", first_decode_pos);
        print_fpga_metrics(lbl, first_decode_metrics, (*eng)->clk_hz());
        if (last_decode_pos != first_decode_pos) {
            std::snprintf(lbl, sizeof(lbl), "decode n=1 pos=%u", last_decode_pos);
            print_fpga_metrics(lbl, last_decode_metrics, (*eng)->clk_hz());
        }
    }
    return 0;
}

namespace {

struct Matmul {
    uint32_t m = 4, n = 128, width = 512;
    uint32_t k = 0, gpr = 0;
    ScaleGroup sg = ScaleGroup::K32;
    WeightFormat fmt = WeightFormat::Q4_0;

    bool prepare(std::string_view name) {
        const auto format = parse_format(name, sg);
        if (!format) return false;
        fmt = *format;
        const uint32_t group = sg == ScaleGroup::K32 ? 32u : sg == ScaleGroup::K64 ? 64u : 128u;
        if (!width || width > UINT32_MAX - group + 1) return false;
        gpr = (width + group - 1) / group;
        k = gpr * group;
        return bench::valid_shape(m, n, k);
    }
};

int measure(const Matmul& job, AsicClient& client, RecordingTransport& tap, const DeviceInfo& info,
            const std::string& backend, const bench::Options& opts, bool compare_overlap, bool batch) {
    const auto [m, n, width, k, gpr, sg, fmt] = job;
    std::vector<int8_t> weights(static_cast<size_t>(n) * k);
    std::vector<uint16_t> scales(static_cast<size_t>(n) * gpr, f32_to_f16_bits(batch ? 1.f : 0.125f));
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
    const auto depth = projection_tile_k(info, n, k, fmt, sg);
    auto proj = pack_dense_projection(weights, scales, n, k, fmt, sg, depth);
    if (!proj) {
        std::fprintf(stderr, "Packing failed: %s\n", proj.error().message.c_str());
        return 1;
    }
    QuantizedActivations qacts;
    if (batch) {
        // Match the unit scales used by project.cpp. Repeated scale bytes
        // reduce SRAM uploads, which changes both traffic and cycle counts.
        qacts = {m, k, std::vector<int8_t>(m * k), std::vector<uint16_t>(m * k / 32, f32_to_f16_bits(1.f))};
        for (uint32_t r = 0; r < m; ++r)
            for (uint32_t c = 0; c < width; ++c)
                qacts.q8[r * k + c] = static_cast<int8_t>(static_cast<int>((r + c) % 255) - 127);
    } else {
        std::vector<float> acts(static_cast<size_t>(m) * width);
        for (size_t i = 0; i < acts.size(); ++i) acts[i] = std::cos(static_cast<float>(i) * 0.041f);
        if (!quantize_activations_k32_into(acts, m, width, k, qacts)) return 1;
    }

    std::vector<float> out(static_cast<size_t>(m) * n);
    bench::Sample seq, overlap;
    ProjectionMetrics metrics;
    auto sequential = [&]() -> Status {
        AsicTiler tiler(client, /*overlap_weights=*/false, /*collect_stats=*/!batch);
        PENZAI_TRY_ASSIGN(metrics, tiler.execute_projection(*proj, qacts, out));
        return Ok{};
    };
    if (!seq.measure(tap, opts, sequential)) return 1;
    if (compare_overlap) {
        std::vector<float> other(out.size());
        auto overlapped = [&]() -> Status {
            PENZAI_TRY_STATUS(AsicTiler(client, true).execute_projection(*proj, qacts, other));
            return Ok{};
        };
        if (!overlap.measure(tap, opts, overlapped)) return 1;
        if (std::memcmp(out.data(), other.data(), out.size() * sizeof(float)) != 0) {
            std::fprintf(stderr, "Overlapping uploads changed the output bits\n");
            return 1;
        }
    }

    if (opts.json) {
        std::printf("{\"m\":%u,\"n\":%u,\"k\":%u,\"padded_k\":%u,\"tile_k\":%u,\"tiles\":%" PRIu64 ",",
                    m, n, width, k, proj->tile_k, metrics.tiles_executed);
        seq.fields(backend == "asic-sim");
        if (batch)
            std::printf(",\"tile_n\":%u,\"layout_profile\":%u,\"revision\":%u",
                        proj->tile_n, info.layout_profile, info.revision);
        else if (backend != "cpu-ref")
            std::printf(",\"eng_compute\":%" PRIu64 ",\"eng_wait\":%" PRIu64 ",\"sram_ops\":%" PRIu64,
                        metrics.engine_cycles_compute, metrics.engine_cycles_wait, metrics.sram_ops);
        if (compare_overlap) {
            std::printf(",\"overlap\":{\"bit_exact\":true,");
            overlap.fields(backend == "asic-sim");
            std::printf("}");
        }
        std::puts("}");
        return !opts.capture || bench::capture(tap, out) ? 0 : 1;
    }
    std::printf("Penzai Bench  backend=%s  layout=%u rev=%u  sram=%uB  lanes=%u\n",
                backend.c_str(), info.layout_profile, info.revision, info.capacity_bytes, info.lanes);
    std::printf("Projection    fmt=%s  shape=(%u x %u x %u)  padded_k=%u  tile_k=%u  tiles=%" PRIu64 "\n",
                format_name(fmt), m, n, width, k, proj->tile_k, metrics.tiles_executed);
    std::printf("Sequential    wall=%.4f ms  rtl_cycles=%" PRIu64 "  eng_compute=%" PRIu64 "  eng_wait=%" PRIu64
                "  sram_ops=%" PRIu64 "\n", seq.wall_ms, seq.cycles, metrics.engine_cycles_compute,
                metrics.engine_cycles_wait, metrics.sram_ops);
    if (compare_overlap)
        std::printf("Ping-Pong     bit_exact=YES  wall=%.4f ms  rtl_cycles=%" PRIu64 "  max_active_banks=%u\n",
                    overlap.wall_ms, overlap.cycles, tap.max_active_banks());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    bench::Options opts;
    std::string backend = "asic-sim";
    std::string fmt_str;
    std::string model_path;
    uint64_t mmio_base = 0xA0010000ULL;
    Matmul job;
    uint32_t decode_tokens = 64;
    uint32_t prefill_tokens = 8;
    uint32_t kv_cap = 4096;
    bool batch = false;
    bool show_metrics = false;
    bool compare_overlap = false;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--overlap") {
            compare_overlap = true;
        } else if (arg == "--batch") {
            batch = opts.json = true;
        } else if (arg == "--metrics") {
            show_metrics = true;
        } else if (arg == "--backend" && i + 1 < argc) {
            backend = argv[++i];
        } else if (arg == "--format" && i + 1 < argc) {
            fmt_str = argv[++i];
        } else if (arg == "--mmio" && i + 1 < argc) {
            mmio_base = std::strtoull(argv[++i], nullptr, 0);
        } else if (arg == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (arg == "--tokens" && i + 1 < argc) {
            if (!bench::number(argv[++i], decode_tokens)) return 2;
        } else if (arg == "--prefill" && i + 1 < argc) {
            if (!bench::number(argv[++i], prefill_tokens)) return 2;
        } else if (arg == "--kv" && i + 1 < argc) {
            if (!bench::number(argv[++i], kv_cap)) return 2;
        } else if (arg == "--m" && i + 1 < argc) {
            if (!bench::number(argv[++i], job.m)) return 2;
        } else if (arg == "--n" && i + 1 < argc) {
            if (!bench::number(argv[++i], job.n)) return 2;
        } else if (arg == "--k" && i + 1 < argc) {
            if (!bench::number(argv[++i], job.width)) return 2;
        } else if (!opts.parse(i, argc, argv)) {
            print_usage(argv[0]);
            return 2;
        }
    }

    if (backend == "fpga") {
        if (batch || opts.capture || compare_overlap || opts.repeat != 1 || opts.warmup ||
            uint64_t{prefill_tokens} + decode_tokens > kv_cap) return 2;
        return run_fpga_bench(model_path, mmio_base, decode_tokens, prefill_tokens, kv_cap, fmt_str, show_metrics, opts.json);
    }
    if ((backend == "asic" && compare_overlap) ||
        (opts.capture && (compare_overlap || opts.warmup || opts.repeat != 1)) ||
        (batch && (opts.capture || compare_overlap || opts.warmup || opts.repeat != 1))) {
        std::fprintf(stderr, "Incompatible benchmark options\n");
        return 2;
    }

    // The CLI handles JSON and IDs. Only validated dimensions and format cross this pipe.
    auto next = [&]() {
        if (batch && !(std::cin >> job.m >> job.n >> job.width >> fmt_str)) return false;
        return job.prepare(fmt_str.empty() ? "q4" : fmt_str);
    };
    if (batch) {
        std::signal(SIGPIPE, SIG_IGN);
        if ((std::cin >> std::ws).eof()) return 0;
    }
    if (!next()) {
        std::fprintf(stderr, "Invalid format or benchmark shape\n");
        return 2;
    }

    auto transport = open_transport(backend, mmio_base);
    if (!transport) {
        std::fprintf(stderr, "Cannot open %s: %s\n", backend.c_str(), transport.error().message.c_str());
        return 1;
    }
    auto recorder = std::make_unique<RecordingTransport>(std::move(*transport), opts.capture);
    auto& tap = *recorder;
    AsicClient client(std::move(recorder));
    if (auto r = client.reset(); !r) {
        std::fprintf(stderr, "ERROR: reset failed: %s\n", r.error().message.c_str());
        return 1;
    }
    auto info = client.info();
    if (!info) {
        std::fprintf(stderr, "ERROR: INFO failed: %s\n", info.error().message.c_str());
        return 1;
    }

    int rc = 0;
    while (true) {
        rc = measure(job, client, tap, *info, backend, opts, compare_overlap, batch);
        if (rc || !batch) break;
        if (std::fflush(stdout)) { rc = 1; break; }
        if ((std::cin >> std::ws).eof()) break;
        if (!next()) { rc = 2; break; }
    }
    return bench::finish(tap) ? rc : 1;
}
