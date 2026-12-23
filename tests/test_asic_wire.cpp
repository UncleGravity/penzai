// SPDX-License-Identifier: Apache-2.0
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "penzai/device.hpp"
#include "penzai/packing.hpp"
#include "penzai/types.hpp"
#include "test_harness.hpp"

using namespace penzai;

namespace {

void verify_info_and_4k_burst(AsicClient& client, const char* label) {
    CHECK(client.reset().ok());
    auto info = client.info();
    CHECK(info.ok());
    if (info) {
        CHECK(info->capacity_bytes == kProfile2Capacity);
        CHECK(info->max_transfer_bytes == kProfile2MaxTransfer);
        CHECK(info->lanes == kProfile2Lanes);
        CHECK(info->layout_profile == kProfile2Layout);
        CHECK(info->revision == kProfile2Rev || info->revision == kProfile2Rev3);
        CHECK((info->capabilities & kProfile2Capabilities) == kProfile2Capabilities);
        if (info->revision >= kProfile2Rev3) {
            CHECK((info->capabilities & kProfile2Rev3Capabilities) == kProfile2Rev3Capabilities);
            CHECK(info->max_dims == kProfile2Rev3MaxDims);
        }
    }

    // Full 4 KiB burst write + readback across Bank 0.
    std::vector<uint8_t> burst(kProfile2MaxTransfer);
    for (size_t i = 0; i < burst.size(); ++i) {
        burst[i] = static_cast<uint8_t>((i * 37 + 11) & 0xFFU);
    }
    CHECK(client.write_sram(kBank0Base, burst).ok());
    auto back = client.read_sram(kBank0Base, kProfile2MaxTransfer);
    CHECK(back.ok());
    if (back) {
        CHECK(*back == burst);
    }
    std::printf("  [%s] INFO + 4 KiB burst roundtrip OK\n", label);
}

struct QuantizedWeights {
    std::vector<int8_t> q;
    std::vector<uint16_t> sw;
    std::vector<float> fp32_dequant;
};

QuantizedWeights make_synthetic_weights(uint32_t n, uint32_t k, WeightFormat fmt, ScaleGroup sg) {
    const uint32_t gsize = (sg == ScaleGroup::K32) ? 32U : (sg == ScaleGroup::K64 ? 64U : 128U);
    const uint32_t gpr = k / gsize;
    QuantizedWeights out;
    out.q.resize(static_cast<size_t>(n) * k);
    out.sw.resize(static_cast<size_t>(n) * gpr);
    out.fp32_dequant.resize(static_cast<size_t>(n) * k);

    for (uint32_t r = 0; r < n; ++r) {
        for (uint32_t g = 0; g < gpr; ++g) {
            const uint16_t s_bits = f32_to_f16_bits(0.125f + 0.05f * static_cast<float>((r + g) % 5));
            const float s = f16_bits_to_f32(s_bits);
            out.sw[r * gpr + g] = s_bits;
            for (uint32_t i = 0; i < gsize; ++i) {
                const uint32_t col = g * gsize + i;
                const size_t idx = static_cast<size_t>(r) * k + col;
                const int raw = static_cast<int>((r * 31 + col * 17 + 5) % 29) - 14;
                int8_t qv = 0;
                switch (fmt) {
                    case WeightFormat::Q1_0: qv = (raw >= 0) ? 1 : -1; break;
                    case WeightFormat::Q2_0: qv = static_cast<int8_t>((static_cast<int>(idx) % 3) - 1); break;
                    case WeightFormat::Sherry34: {
                        const uint32_t zpos = (r + (col / 4u)) % 4u;
                        qv = ((col % 4u) == zpos) ? int8_t{0} : (((r + col) % 2u) ? int8_t{1} : int8_t{-1});
                        break;
                    }
                    case WeightFormat::Q4_0: qv = static_cast<int8_t>((static_cast<int>(idx) % 16) - 8); break;
                    case WeightFormat::Q8_0: qv = static_cast<int8_t>(raw * 5); break;
                }
                out.q[idx] = qv;
                out.fp32_dequant[idx] = static_cast<float>(qv) * s;
            }
        }
    }
    return out;
}

std::vector<float> run_projection_on(
    AsicClient& client,
    const PackedProjection& proj,
    const QuantizedActivations& acts,
    bool ping_pong,
    ProjectionMetrics* out_metrics) {
    AsicTiler tiler(client, ping_pong);
    std::vector<float> out(static_cast<size_t>(acts.m) * proj.n_out, 0.0f);
    auto m = tiler.execute_projection(proj, acts, out);
    CHECK(m.ok());
    if (m && out_metrics != nullptr) *out_metrics = *m;
    return out;
}

// Observe the actual V3 commands accepted by the reference device. A RUN
// descriptor selects bank A/B, 0/1 marks a weight upload, W marks WAIT.
class ScheduleTrace final : public WireTransport {
public:
    std::string events;
    Status reset() override { return cpu_->reset(); }
    Status recv_bytes(std::span<uint8_t> bytes) override { return cpu_->recv_bytes(bytes); }
    Status send_words(std::span<const uint32_t> words) override {
        PENZAI_TRY_STATUS(cpu_->send_words(words));
        if (payload_ == kOpRun) {
            events += (words[0] & (1u << 14u)) ? 'B' : 'A';
        } else if (payload_ != kOpWrite) {
            const auto op = static_cast<uint8_t>(words[0] >> 8u);
            if (op == kOpWait) events += 'W';
            if (op == kOpWrite && words[1] == kBank0Base) events += '0';
            if (op == kOpWrite && words[1] == kBank1Base) events += '1';
            payload_ = op;
            return Ok{};
        }
        payload_ = kOpInfo;
        return Ok{};
    }

private:
    std::unique_ptr<WireTransport> cpu_ = make_cpu_ref_transport();
    uint8_t payload_ = kOpInfo;
};

TEST(reject_malformed_activation_buffers_before_upload) {
    constexpr uint32_t n = 16, k = 64;
    const auto w = make_synthetic_weights(n, k, WeightFormat::Q2_0, ScaleGroup::K64);
    const auto proj = pack_dense_projection(w.q, w.sw, n, k, WeightFormat::Q2_0, ScaleGroup::K64, 64);
    CHECK(proj.ok());
    if (!proj) return;
    auto trace = std::make_unique<ScheduleTrace>();
    auto& events = trace->events;
    AsicClient client(std::move(trace));
    CHECK(client.reset().ok());
    std::vector<float> out(n);
    QuantizedActivations x{1, k, std::vector<int8_t>(k), std::vector<uint16_t>(2)};
    for (auto size : {k - 1, k + 1}) {
        x.q8.resize(size);
        const auto result = AsicTiler(client).execute_projection(*proj, x, out);
        CHECK(!result && result.error().code == ErrorCode::InvalidArgument);
    }
    x.q8.resize(k);
    x.sx.pop_back();
    const auto result = AsicTiler(client).execute_projection(*proj, x, out);
    CHECK(!result && result.error().code == ErrorCode::InvalidArgument);
    CHECK(events.empty());
}

TEST(default_schedule_never_overlaps_uploads_with_compute) {
    constexpr uint32_t n = 32, k = 256;
    const auto w = make_synthetic_weights(n, k, WeightFormat::Q8_0, ScaleGroup::K32);
    // One row accumulates two K128 tiles. Nine rows split each K256 tile into 8+1.
    for (const uint32_t m : {1u, 9u}) {
        const auto proj = pack_dense_projection(w.q, w.sw, n, k, WeightFormat::Q8_0,
                                                ScaleGroup::K32, m == 1u ? 128u : 256u);
        CHECK(proj.ok() && proj->tiles.size() == 2u);
        if (!proj) continue;
        const auto acts = quantize_activations_k32(std::vector<float>(m * k, 1.0f), m, k);
        CHECK(acts.ok());
        if (!acts) continue;
        auto trace = std::make_unique<ScheduleTrace>();
        auto& events = trace->events;
        AsicClient client(std::move(trace));
        CHECK(client.reset().ok());
        std::vector<float> seq(m * n), overlap(m * n);
        CHECK(AsicTiler(client).execute_projection(*proj, *acts, seq).ok());
        CHECK_EQ(events, (m == 1u ? "0AW1BW" : "01BWAWAWBW"));
        events.clear();
        CHECK(AsicTiler(client, true).execute_projection(*proj, *acts, overlap).ok());
        CHECK_EQ(events, (m == 1u ? "0A1WBW" : "0AWA1WBWBW"));
        CHECK(seq == overlap);
    }
}

TEST(tiler_reuses_only_matching_scale_bytes) {
    // Two 64-column panels with K128 + K64 each. The short second upload
    // changes its last scale. The third tile matches that prefix but needs
    // a different tail. Only the fourth can reuse the previous scale bytes.
    constexpr uint32_t n = 128, k = 192;
    constexpr uint16_t one = 0x3c00, two = 0x4000, three = 0x4200;
    std::vector<uint16_t> sw(n * 3u, one);
    sw[63u * 3u + 2u] = two;
    sw[127u * 3u] = sw[127u * 3u + 2u] = two;
    sw[127u * 3u + 1u] = three;
    const auto proj = pack_dense_projection(std::vector<int8_t>(n * k, 1), sw, n, k,
                                            WeightFormat::Q2_0, ScaleGroup::K64, 128);
    CHECK(proj.ok());
    if (!proj) return;
    const QuantizedActivations acts{1, k, std::vector<int8_t>(k, 1), std::vector<uint16_t>(k / 32u, one)};
    AsicClient client(make_cpu_ref_transport());
    CHECK(client.reset().ok());
    ProjectionMetrics metrics{};
    const auto y = run_projection_on(client, *proj, acts, false, &metrics);
    for (uint32_t j = 0; j < n; ++j) {
        CHECK_EQ(y[j], j == 63u ? 256.0f : j == 127u ? 448.0f : 192.0f);
    }
    // All weights and both input panels, one Sx write, and three Sw writes.
    CHECK_EQ(metrics.bytes_written, n * k / 4u + 2u * k + 8u + 256u + 128u + 256u);
}

// Compare schedules with identical quantized operands. Each case crosses
// the row capacity of its deeper tile, and K704 also has a partial last slice.
TEST(q2_extended_tiles_preserve_k128_output_bits) {
    AsicClient ref(make_cpu_ref_transport());
    CHECK(ref.reset().ok());
#if defined(PENZAI_WITH_VERILATOR)
    auto transport = make_verilator_asic_transport();
    CHECK(transport.ok());
    if (!transport) return;
    AsicClient target(std::move(*transport));
    CHECK(target.reset().ok());
#else
    auto& target = ref;
#endif
    const auto info = target.info();
    CHECK(info.ok());
    if (!info) return;
    constexpr auto fmt = WeightFormat::Q2_0;
    constexpr auto sg = ScaleGroup::K64;
    struct Case {
        uint32_t m, n, k, depth;
    };
    for (const auto& [m, n, k, expected_depth] :
         {Case{11, 65, 512, 256}, Case{11, 65, 704, 192}, Case{21, 257, 192, 192}}) {
        const auto w = make_synthetic_weights(n, k, fmt, sg);
        const auto depth = projection_tile_k(*info, n, k, fmt, sg);
        CHECK_EQ(depth, expected_depth);
        const auto baseline = pack_dense_projection(w.q, w.sw, n, k, fmt, sg, 128u);
        const auto selected = pack_dense_projection(w.q, w.sw, n, k, fmt, sg, depth);
        std::vector<float> x(m * k);
        for (size_t i = 0; i < x.size(); ++i) x[i] = std::cos(static_cast<float>(i) * 0.11f - 0.2f);
        const auto acts = quantize_activations_k32(x, m, k);
        CHECK(baseline && selected && acts);
        if (!baseline || !selected || !acts) continue;
        const auto expected = run_projection_on(ref, *baseline, *acts, false, nullptr);
        ProjectionMetrics metrics{};
        const auto actual = run_projection_on(target, *selected, *acts, false, &metrics);
        for (size_t i = 0; i < expected.size(); ++i) {
            CHECK_EQ(f32_to_bits(actual[i]), f32_to_bits(expected[i]));
        }
        if (k == 192) {
            // Five panels and 10+10+1 rows. The turns reuse one short and one
            // full batch. Each pair writes Sw four times, the last panel once.
            size_t bytes = (3u * m - 1u - 10u) * (k + k / 16u);
            for (const auto& t : selected->tiles) bytes += t.w_bytes.size();
            bytes += 8u * selected->tiles.front().sw_bytes.size() + selected->tiles.back().sw_bytes.size();
            CHECK_EQ(metrics.bytes_written, bytes);
            CHECK_EQ(metrics.tiles_executed, 15u);
        }
    }
}

TEST(all_formats_cpu_ref_vs_verilator) {
    AsicClient ref_client(make_cpu_ref_transport());
    verify_info_and_4k_burst(ref_client, "cpu-ref");

#if defined(PENZAI_WITH_VERILATOR)
    auto rtl_tr = make_verilator_asic_transport();
    CHECK(rtl_tr.ok());
    if (!rtl_tr) return;
    AsicClient rtl_client(std::move(*rtl_tr));
    verify_info_and_4k_burst(rtl_client, "verilator-rtl");
#endif

    struct Case {
        WeightFormat fmt;
        ScaleGroup sg;
        uint32_t m;
        uint32_t n;
        uint32_t k;
        const char* name;
    };
    const Case cases[] = {
        {WeightFormat::Q1_0, ScaleGroup::K128, 2, 32, 256, "Q1_0/K128"},
        {WeightFormat::Sherry34, ScaleGroup::K32, 2, 32, 128, "Sherry/K32"},
        {WeightFormat::Q2_0, ScaleGroup::K64, 2, 32, 256, "Q2_0/K64"},
        {WeightFormat::Q4_0, ScaleGroup::K32, 2, 32, 128, "Q4_0/K32"},
        {WeightFormat::Q8_0, ScaleGroup::K32, 2, 32, 128, "Q8_0/K32"},
    };

    for (const Case& c : cases) {
        const auto w = make_synthetic_weights(c.n, c.k, c.fmt, c.sg);
        std::vector<float> acts(static_cast<size_t>(c.m) * c.k);
        for (size_t i = 0; i < acts.size(); ++i) {
            acts[i] = std::cos(static_cast<float>(i) * 0.11f - 0.2f);
        }

        auto proj = pack_dense_projection(w.q, w.sw, c.n, c.k, c.fmt, c.sg);
        auto qacts = quantize_activations_k32(acts, c.m, c.k);
        CHECK(proj.ok() && qacts.ok());
        if (!proj || !qacts) continue;

        ProjectionMetrics ref_m{};
        const auto ref_out = run_projection_on(ref_client, *proj, *qacts, false, &ref_m);

        // Verify numerical agreement against FP32 golden matmul.
        double dot_sum = 0.0, ref_sq = 0.0, gold_sq = 0.0;
        for (uint32_t row = 0; row < c.m; ++row) {
            for (uint32_t col = 0; col < c.n; ++col) {
                double acc = 0.0;
                for (uint32_t kk = 0; kk < c.k; ++kk) {
                    acc += static_cast<double>(acts[row * c.k + kk]) *
                           static_cast<double>(w.fp32_dequant[col * c.k + kk]);
                }
                const double r = static_cast<double>(ref_out[row * c.n + col]);
                dot_sum += r * acc;
                ref_sq += r * r;
                gold_sq += acc * acc;
            }
        }
        const double cosine = dot_sum / (std::sqrt(ref_sq * gold_sq) + 1e-12);
        CHECK(cosine > 0.999);

#if defined(PENZAI_WITH_VERILATOR)
        const uint64_t cyc_before = rtl_client.transport().total_cycles();
        ProjectionMetrics rtl_m{};
        const auto rtl_out = run_projection_on(rtl_client, *proj, *qacts, false, &rtl_m);
        const uint64_t wall_cyc = rtl_client.transport().total_cycles() - cyc_before;
        CHECK(rtl_out.size() == ref_out.size());
        size_t bit_mismatches = 0;
        for (size_t i = 0; i < ref_out.size(); ++i) {
            if (f32_to_bits(rtl_out[i]) != f32_to_bits(ref_out[i])) {
                ++bit_mismatches;
            }
        }
        CHECK(bit_mismatches == 0);
        CHECK(rtl_client.transport().max_active_banks() <= 1);
        std::printf("  [%-10s] cosine=%.6f  RTL==CpuRef BIT-EXACT (%zu vals)  wall_cyc=%llu  eng_cyc=%llu  max_banks=%u\n",
                    c.name, cosine, rtl_out.size(),
                    static_cast<unsigned long long>(wall_cyc),
                    static_cast<unsigned long long>(rtl_m.engine_cycles_total),
                    rtl_client.transport().max_active_banks());
#else
        std::printf("  [%-10s] cosine=%.6f  CpuRef OK\n", c.name, cosine);
#endif
    }

#if defined(PENZAI_WITH_VERILATOR)
    // Verify real ping-pong overlap speedup on an 8-tile Q4_0 projection in live Verilator RTL!
    {
        constexpr uint32_t m = 2, n = 128, k = 512;
        const auto w = make_synthetic_weights(n, k, WeightFormat::Q4_0, ScaleGroup::K32);
        std::vector<float> acts(m * k);
        for (size_t i = 0; i < acts.size(); ++i) acts[i] = std::cos(static_cast<float>(i) * 0.03f);
        auto proj = pack_dense_projection(w.q, w.sw, n, k, WeightFormat::Q4_0, ScaleGroup::K32);
        auto qacts = quantize_activations_k32(acts, m, k);
        CHECK(proj.ok() && qacts.ok());
        if (proj && qacts) {
            const uint64_t t0 = rtl_client.transport().total_cycles();
            const auto seq_out = run_projection_on(rtl_client, *proj, *qacts, false, nullptr);
            const uint64_t seq_cyc = rtl_client.transport().total_cycles() - t0;

            const uint64_t t1 = rtl_client.transport().total_cycles();
            const auto pp_out = run_projection_on(rtl_client, *proj, *qacts, true, nullptr);
            const uint64_t pp_cyc = rtl_client.transport().total_cycles() - t1;

            CHECK(seq_out.size() == pp_out.size());
            for (size_t i = 0; i < seq_out.size(); ++i) {
                CHECK(f32_to_bits(seq_out[i]) == f32_to_bits(pp_out[i]));
            }
            CHECK(pp_cyc < seq_cyc);
            CHECK(rtl_client.transport().max_active_banks() <= 1);
            auto stats = rtl_client.stats();
            CHECK(stats.ok());
            if (stats) {
                CHECK(stats->cycles_compute > 0);
                CHECK(stats->sram_ops > 0);
            }
            const double pct = 100.0 * (static_cast<double>(seq_cyc) - static_cast<double>(pp_cyc)) /
                               static_cast<double>(seq_cyc);
            std::printf("  [ping-pong ] seq=%llu cyc  pp=%llu cyc  cycles_saved=%.1f%%  max_banks=%u  BIT-EXACT\n",
                        static_cast<unsigned long long>(seq_cyc),
                        static_cast<unsigned long long>(pp_cyc),
                        pct,
                        rtl_client.transport().max_active_banks());
        }
    }
#endif
}

}  // namespace

TEST(tiler_bank2_cache_weight_stationary_and_no_stats) {
    // Single-K multi-N projection with M=32 (2 M-chunks x 2 N-tiles):
    // exercises adaptive weight-stationary outer loop (loads weights ONCE instead of 2x)
    // and Bank-2 X/Sx caching, plus collect_stats=false fast path.
    constexpr uint32_t m = 32, n = 128, k = 128;
    const auto w = make_synthetic_weights(n, k, WeightFormat::Sherry34, ScaleGroup::K32);
    std::vector<float> acts(static_cast<size_t>(m) * k);
    for (size_t i = 0; i < acts.size(); ++i) {
        acts[i] = std::sin(static_cast<float>(i) * 0.041f);
    }
    auto proj = pack_dense_projection(w.q, w.sw, n, k, WeightFormat::Sherry34, ScaleGroup::K32);
    auto qacts = quantize_activations_k32(acts, m, k);
    CHECK(proj.ok() && qacts.ok());
    if (!proj || !qacts) return;
    CHECK(proj->tiles.size() >= 2u);

    AsicClient ref_client(make_cpu_ref_transport());
    CHECK(ref_client.reset().ok());
    std::vector<float> ref_out(static_cast<size_t>(m) * n, 0.0f);
    auto ref_m = AsicTiler(ref_client, true, true).execute_projection(*proj, *qacts, ref_out);
    CHECK(ref_m.ok());

    // Total weight bytes should be transferred only ONCE across both M-chunks (not 2x).
    size_t total_w_bytes = 0;
    for (const auto& t : proj->tiles) total_w_bytes += t.w_bytes.size();
    if (ref_m) {
        CHECK(ref_m->bytes_written < 2u * total_w_bytes + static_cast<size_t>(m) * k * proj->tiles.size() + 256u);
    }

#if defined(PENZAI_WITH_VERILATOR)
    auto rtl_tr = make_verilator_asic_transport();
    CHECK(rtl_tr.ok());
    if (!rtl_tr) return;
    AsicClient rtl_client(std::move(*rtl_tr));
    CHECK(rtl_client.reset().ok());

    std::vector<float> rtl_out_stats(static_cast<size_t>(m) * n, 0.0f);
    const uint64_t t0 = rtl_client.transport().total_cycles();
    auto m_stats = AsicTiler(rtl_client, true, true).execute_projection(*proj, *qacts, rtl_out_stats);
    const uint64_t cyc_stats = rtl_client.transport().total_cycles() - t0;
    CHECK(m_stats.ok());

    std::vector<float> rtl_out_fast(static_cast<size_t>(m) * n, 0.0f);
    const uint64_t t1 = rtl_client.transport().total_cycles();
    auto m_fast = AsicTiler(rtl_client, true, false).execute_projection(*proj, *qacts, rtl_out_fast);
    const uint64_t cyc_fast = rtl_client.transport().total_cycles() - t1;
    CHECK(m_fast.ok());

    size_t mismatches = 0;
    for (size_t i = 0; i < ref_out.size(); ++i) {
        if (f32_to_bits(rtl_out_stats[i]) != f32_to_bits(ref_out[i]) ||
            f32_to_bits(rtl_out_fast[i]) != f32_to_bits(ref_out[i])) {
            ++mismatches;
        }
    }
    CHECK_EQ(mismatches, 0u);
    CHECK(cyc_fast < cyc_stats);
    CHECK(rtl_client.transport().max_active_banks() <= 1u);
    std::printf("  [weight-stat M=32] BIT-EXACT (%zu vals)  bytes_wr=%llu  cyc_stats=%llu  cyc_nostats=%llu  max_banks=%u\n",
                ref_out.size(), static_cast<unsigned long long>(m_fast ? m_fast->bytes_written : 0ULL),
                static_cast<unsigned long long>(cyc_stats),
                static_cast<unsigned long long>(cyc_fast),
                rtl_client.transport().max_active_banks());
#endif
}

TEST(rev3_k192_silu_and_onchip_ffn_chain) {
    // End-to-end Profile-2 Rev 3 test:
    //   1. AsicTiler single-K-tile K=192 SHERRY34 + on-chip SiLU across M=16 (auto 10+6 M-split!)
    //   2. Chained 2-layer on-chip FFN (Layer 1: 6x64x192 SHERRY34 + SiLU + requant_to_bank2 ->
    //      Layer 2: 6x32x64 Q4_0 + ReLU reading Bank 2 X/Sx directly with ZERO host activation upload!)
    AsicClient ref_client(make_cpu_ref_transport());
    CHECK(ref_client.reset().ok());

    constexpr uint32_t m_big = 16, n_big = 64, k192 = 192;
    const auto w192 = make_synthetic_weights(n_big, k192, WeightFormat::Sherry34, ScaleGroup::K64);
    std::vector<float> x192(static_cast<size_t>(m_big) * k192);
    for (size_t i = 0; i < x192.size(); ++i) {
        x192[i] = std::sin(static_cast<float>(i) * 0.053f) * 2.0f;
    }
    auto proj192 = pack_dense_projection(w192.q, w192.sw, n_big, k192, WeightFormat::Sherry34, ScaleGroup::K64, 192u);
    auto qacts192 = quantize_activations_k32(x192, m_big, k192);
    CHECK(proj192.ok() && qacts192.ok());
    if (!proj192 || !qacts192) return;
    CHECK_EQ(proj192->tiles.size(), 1u);

    std::vector<float> ref_y192(static_cast<size_t>(m_big) * n_big, 0.0f);
    CHECK(AsicTiler(ref_client, true, false).execute_projection(*proj192, *qacts192, ref_y192, ActMode::Silu).ok());

    // Chained 2-layer FFN helper on any Rev 3 client
    constexpr uint8_t fm = 6, fn1 = 64, fn2 = 32;
    const auto w_l2 = make_synthetic_weights(fn2, fn1, WeightFormat::Q4_0, ScaleGroup::K32);
    auto proj_l2 = pack_dense_projection(w_l2.q, w_l2.sw, fn2, fn1, WeightFormat::Q4_0, ScaleGroup::K32, 64u);
    CHECK(proj_l2.ok());
    if (!proj_l2) return;

    auto run_ffn_chain = [&](AsicClient& cli, std::vector<uint8_t>& out_y2, std::vector<uint8_t>& out_b2_x) {
        std::vector<uint8_t> x_in(static_cast<size_t>(fm) * k192);
        for (size_t i = 0; i < x_in.size(); ++i) x_in[i] = static_cast<uint8_t>(qacts192->q8[i]);
        std::vector<uint8_t> sx_in(static_cast<size_t>(fm) * (k192 / 32u) * 2u);
        for (size_t i = 0; i < static_cast<size_t>(fm) * (k192 / 32u); ++i) {
            write_u16_le(sx_in, i * 2u, qacts192->sx[i]);
        }
        CHECK(cli.write_sram(kBank0Base, proj192->tiles[0].w_bytes).ok());
        CHECK(cli.write_sram(kSwBase, proj192->tiles[0].sw_bytes).ok());
        CHECK(cli.write_sram(kXBase, x_in).ok());
        CHECK(cli.write_sram(kSxBase, sx_in).ok());

        const TileDesc d1{
            .m = fm, .n = fn1, .k = k192, .first = true,
            .wformat = WeightFormat::Sherry34, .wscale_group = ScaleGroup::K64, .wbank = 0,
            .act_mode = ActMode::Silu, .requant_to_bank2 = true,
        };
        CHECK(cli.launch_tile(d1).ok());
        // Ping-pong overlap Layer 2 weights into Bank 1 while Layer 1 computes + SiLU + Requant!
        CHECK(cli.write_sram(kBank1Base, proj_l2->tiles[0].w_bytes).ok());
        CHECK(cli.wait_done().ok());

        auto b2_x = cli.read_sram(kXBase, static_cast<uint32_t>(fm) * fn1);
        CHECK(b2_x.ok());
        if (b2_x) out_b2_x = std::move(*b2_x);

        // Launch Layer 2 immediately using Bank 2 X/Sx written on-chip by Layer 1!
        CHECK(cli.write_sram(kSwBase, proj_l2->tiles[0].sw_bytes).ok());
        const TileDesc d2{
            .m = fm, .n = fn2, .k = fn1, .first = true,
            .wformat = WeightFormat::Q4_0, .wscale_group = ScaleGroup::K32, .wbank = 1,
            .act_mode = ActMode::Relu, .requant_to_bank2 = false,
        };
        CHECK(cli.launch_tile(d2).ok());
        CHECK(cli.wait_done().ok());

        auto y2 = cli.read_sram(kYBase, static_cast<uint32_t>(fm) * fn2 * 4u);
        CHECK(y2.ok());
        if (y2) out_y2 = std::move(*y2);
    };

    std::vector<uint8_t> ref_y2, ref_b2_x;
    run_ffn_chain(ref_client, ref_y2, ref_b2_x);

#if defined(PENZAI_WITH_VERILATOR)
    auto rtl_tr = make_verilator_asic_transport();
    CHECK(rtl_tr.ok());
    if (!rtl_tr) return;
    AsicClient rtl_client(std::move(*rtl_tr));
    CHECK(rtl_client.reset().ok());
    auto rtl_info = rtl_client.info();
    CHECK(rtl_info.ok());
    if (!rtl_info || rtl_info->revision < kProfile2Rev3) return;

    std::vector<float> rtl_y192(static_cast<size_t>(m_big) * n_big, 0.0f);
    CHECK(AsicTiler(rtl_client, true, false).execute_projection(*proj192, *qacts192, rtl_y192, ActMode::Silu).ok());
    size_t mis192 = 0;
    for (size_t i = 0; i < ref_y192.size(); ++i) {
        if (f32_to_bits(ref_y192[i]) != f32_to_bits(rtl_y192[i])) ++mis192;
    }
    CHECK_EQ(mis192, 0u);

    std::vector<uint8_t> rtl_y2, rtl_b2_x;
    run_ffn_chain(rtl_client, rtl_y2, rtl_b2_x);
    CHECK(rtl_b2_x == ref_b2_x);
    CHECK(rtl_y2 == ref_y2);
    CHECK(rtl_client.transport().max_active_banks() <= 1u);
    std::printf("  [rev3 K=192 + SiLU + on-chip FFN chain] BIT-EXACT (Y192=%zu, B2X=%zuB, Y2=%zuB)  max_banks=%u\n",
                rtl_y192.size(), rtl_b2_x.size(), rtl_y2.size(),
                rtl_client.transport().max_active_banks());
#endif
}

PENZAI_TEST_MAIN("test_asic_wire")
