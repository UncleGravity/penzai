// SPDX-License-Identifier: Apache-2.0
#include "penzai/engine.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

using namespace penzai;

namespace {

int usage(int code) {
    std::fputs("Usage: penzai info [--json]\n"
               "       penzai bench MODEL.gguf [--prefill N] [--tokens N] [--kv N] [--profile] [--json]\n"
               "Defaults: 8 prefill tokens, 64 decode steps, 4096 KV slots.\n",
               code ? stderr : stdout);
    return code;
}

int info(bool json) {
    const auto hw = probe_kr260();
    if (!hw) {
        std::fprintf(stderr, "Cannot read the KR260 engine: %s\n", hw.error().message.c_str());
        return 1;
    }
    if (json) {
        std::printf("{\"id\":%u,\"hw_version\":%u,\"clock_hz\":%u,\"axi_masters\":%u,"
                    "\"layout_hash\":\"%016" PRIx64 "\",\"logits_dma\":%s}\n",
                    hw->id, hw->hw_version, hw->clk_hz, hw->axi_masters, hw->layout_hash,
                    hw->has_logits_dma ? "true" : "false");
    } else {
        std::printf("Penzai v%u   %.2f MHz   %u AXI masters   %s\n",
                    hw->hw_version & 0xffffu, hw->clk_hz / 1e6, hw->axi_masters,
                    hw->has_logits_dma ? "full logits" : "top token only");
    }
    return 0;
}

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

int benchmark(const std::string& model_path, uint32_t decode_tokens, uint32_t prefill_tokens,
              uint32_t kv_cap, bool show_metrics, bool json) {
    const auto t_load0 = std::chrono::steady_clock::now();
    auto gguf = GgufFile::load(model_path);
    if (!gguf) {
        std::fprintf(stderr, "GGUF load failed: %s\n", gguf.error().message.c_str());
        return 1;
    }
    auto model = gguf->bind_bonsai_model();
    if (!model) {
        std::fprintf(stderr, "Unsupported model: %s\n", model.error().message.c_str());
        return 1;
    }
    if (kv_cap > model->spec.context_length) {
        std::fprintf(stderr, "KV capacity exceeds model context (%u)\n", model->spec.context_length);
        return 2;
    }
    auto eng = FpgaEngine::open_kr260();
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
                clk_mhz, model->format == EngineWeightFormat::Q1_0 ? "Q1_0" : "Q2_0",
                static_cast<double>((*eng)->ddr_bytes_used()) / (1024.0 * 1024.0), load_s);

    // 1. Prefill prompt tokens (up to 8 tokens per MMIO kick).
    // Default prompt tokens for Qwen3/Bonsai ("Hello"): [9707, ...]
    std::vector<uint32_t> prompt(prefill_tokens, 9707u);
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
    generated.reserve(1u + decode_tokens);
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

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) return usage(2);
    const std::string_view cmd = argv[1];
    if (cmd == "--help" || cmd == "-h") return usage(0);
    if (cmd == "info") {
        if (argc == 2) return info(false);
        if (argc == 3 && std::string_view(argv[2]) == "--json") return info(true);
        return usage(2);
    }
    if (cmd != "bench" || argc < 3 || argv[2][0] == '-') return usage(2);
    uint32_t prefill = 8, tokens = 64, kv = 4096;
    bool profile = false, json = false;
    for (int i = 3; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--profile") profile = true;
        else if (arg == "--json") json = true;
        else {
            uint32_t* n;
            if (arg == "--prefill") n = &prefill;
            else if (arg == "--tokens") n = &tokens;
            else if (arg == "--kv") n = &kv;
            else return usage(2);
            if (++i == argc) return usage(2);
            const std::string_view text = argv[i];
            const auto end = text.data() + text.size();
            const auto parsed = std::from_chars(text.data(), end, *n);
            if (parsed.ec != std::errc{} || parsed.ptr != end || !*n) return usage(2);
        }
    }
    if (uint64_t{prefill} + tokens > kv) {
        std::fputs("Prefill and decode must fit in --kv.\n", stderr);
        return 2;
    }
    return benchmark(argv[2], tokens, prefill, kv, profile, json);
}
