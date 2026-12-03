// SPDX-License-Identifier: Apache-2.0
#include "penzai/device.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace penzai {

namespace {

struct ActivationCacheKey {
    bool valid = false;
    uint32_t m0 = 0;
    uint8_t tm = 0;
    uint32_t k0 = 0;
    uint16_t tk = 0;

    [[nodiscard]] bool matches(uint32_t m0_, uint8_t tm_, uint32_t k0_, uint16_t tk_) const noexcept {
        return valid && m0 == m0_ && tm == tm_ && k0 == k0_ && tk == tk_;
    }
};

}  // namespace

AsicTiler::AsicTiler(AsicClient& client, bool enable_ping_pong, bool collect_stats)
    : client_(client), enable_ping_pong_(enable_ping_pong), collect_stats_(collect_stats) {}

Result<ProjectionMetrics> AsicTiler::execute_projection(
    const PackedProjection& proj,
    const QuantizedActivations& acts,
    std::span<float> out_mn,
    ActMode act_mode) {
    if (acts.k != proj.k_in) {
        return make_error(ErrorCode::InvalidArgument, "Activation K does not match projection K");
    }
    if (out_mn.size() != static_cast<size_t>(acts.m) * proj.n_out) {
        return make_error(ErrorCode::InvalidArgument, "Output span size mismatch");
    }
    if (proj.tiles.empty()) {
        return ProjectionMetrics{};
    }

    ProjectionMetrics metrics{};
    const uint32_t total_k_blocks = acts.k / 32u;

    std::vector<uint8_t> x_buf;
    std::vector<uint8_t> sx_buf;
    ActivationCacheKey act_cache{};

    auto upload_activations_if_needed = [&](uint32_t m0, uint8_t tm, uint32_t k0, uint16_t tk) -> Status {
        if (act_cache.matches(m0, tm, k0, tk)) {
            return Ok{};
        }
        x_buf.resize(static_cast<size_t>(tm) * tk);
        for (uint32_t r = 0; r < tm; ++r) {
            const size_t src = static_cast<size_t>(m0 + r) * acts.k + k0;
            const size_t dst = static_cast<size_t>(r) * tk;
            for (uint32_t j = 0; j < tk; ++j) {
                x_buf[dst + j] = static_cast<uint8_t>(acts.q8[src + j]);
            }
        }
        const uint32_t k_blks = tk / 32u;
        const uint32_t b0 = k0 / 32u;
        const size_t sx_raw = static_cast<size_t>(tm) * k_blks * 2u;
        sx_buf.assign((sx_raw + 3u) & ~size_t{3u}, 0u);
        for (uint32_t r = 0; r < tm; ++r) {
            for (uint32_t b = 0; b < k_blks; ++b) {
                const uint16_t s = acts.sx[static_cast<size_t>(m0 + r) * total_k_blocks + (b0 + b)];
                write_u16_le(sx_buf, (static_cast<size_t>(r) * k_blks + b) * 2u, s);
            }
        }
        PENZAI_TRY_STATUS(client_.write_sram(kXBase, x_buf));
        PENZAI_TRY_STATUS(client_.write_sram(kSxBase, sx_buf));
        metrics.bytes_written += x_buf.size() + sx_buf.size();
        act_cache = {true, m0, tm, k0, tk};
        return Ok{};
    };

    auto finish_tile_and_maybe_read_y = [&](uint32_t m0, uint8_t tm, const PackedProjection::Tile& tile,
                                            bool read_y) -> Status {
        PENZAI_TRY_STATUS(client_.wait_done());
        metrics.tiles_executed += 1u;
        if (collect_stats_) {
            PENZAI_TRY_ASSIGN(const auto st, client_.stats());
            metrics.engine_cycles_total += st.cycles_total;
            metrics.engine_cycles_compute += st.cycles_compute;
            metrics.engine_cycles_wait += st.cycles_wait;
            metrics.sram_ops += st.sram_ops;
        }
        if (read_y) {
            const uint32_t y_bytes = static_cast<uint32_t>(tm) * tile.n * 4u;
            PENZAI_TRY_ASSIGN(const auto y_raw, client_.read_sram(kYBase, y_bytes));
            metrics.bytes_read += y_bytes;
            for (uint32_t r = 0; r < tm; ++r) {
                for (uint32_t c = 0; c < tile.n; ++c) {
                    const uint32_t bits = read_u32_le(y_raw, (static_cast<size_t>(r) * tile.n + c) * 4u);
                    out_mn[static_cast<size_t>(m0 + r) * proj.n_out + (tile.n0 + c)] = bits_to_f32(bits);
                }
            }
        }
        return Ok{};
    };

    // Detect single-K-tile projections where each weight tile spans the entire K dimension,
    // and compute the maximum M rows per tile that fit Bank 2's 2 KiB activation buffer (M * K <= 2048).
    bool single_k = true;
    uint16_t max_tile_k = 32u;
    for (const auto& t : proj.tiles) {
        if (t.k > max_tile_k) max_tile_k = t.k;
        if (t.k0 != 0u || t.k != proj.k_in) {
            single_k = false;
        }
    }
    const uint32_t max_m = std::max<uint32_t>(1u, std::min<uint32_t>(16u, 2048u / max_tile_k));

    if (single_k && acts.m > max_m) {
        if (enable_ping_pong_) {
            PENZAI_TRY_VOID(client_.write_sram(kBank0Base, proj.tiles[0].w_bytes));
            metrics.bytes_written += proj.tiles[0].w_bytes.size();
        }
        for (size_t ti = 0; ti < proj.tiles.size(); ++ti) {
            const auto& tile = proj.tiles[ti];
            const uint8_t wbank = enable_ping_pong_ ? static_cast<uint8_t>(ti & 1u) : 0u;
            const uint32_t wbase = (wbank != 0u) ? kBank1Base : kBank0Base;

            if (!enable_ping_pong_) {
                PENZAI_TRY_VOID(client_.write_sram(wbase, tile.w_bytes));
                metrics.bytes_written += tile.w_bytes.size();
            }
            // Upload Sw once per weight tile; Bank 2 retains it across all M chunks!
            PENZAI_TRY_VOID(client_.write_sram(kSwBase, tile.sw_bytes));
            metrics.bytes_written += tile.sw_bytes.size();

            for (uint32_t m0 = 0; m0 < acts.m; m0 += max_m) {
                const uint8_t tm = static_cast<uint8_t>(std::min<uint32_t>(max_m, acts.m - m0));
                const bool last_m = (m0 + tm >= acts.m);

                PENZAI_TRY_VOID(upload_activations_if_needed(m0, tm, tile.k0, tile.k));

                const TileDesc desc{
                    .m = tm,
                    .n = tile.n,
                    .k = tile.k,
                    .first = true,
                    .wformat = proj.wformat,
                    .wscale_group = proj.wscale_group,
                    .wbank = wbank,
                    .act_mode = act_mode,
                };
                PENZAI_TRY_VOID(client_.launch_tile(desc));

                // Overlap next weight tile upload into !wbank during the final M chunk of this tile.
                if (enable_ping_pong_ && last_m && (ti + 1u) < proj.tiles.size()) {
                    const uint32_t next_wbase = (wbank != 0u) ? kBank0Base : kBank1Base;
                    const auto& next_w = proj.tiles[ti + 1u].w_bytes;
                    PENZAI_TRY_VOID(client_.write_sram(next_wbase, next_w));
                    metrics.bytes_written += next_w.size();
                }

                PENZAI_TRY_VOID(finish_tile_and_maybe_read_y(m0, tm, tile, /*read_y=*/true));
            }
        }
        return metrics;
    }

    // Standard K-accumulation-stationary loop (keeps Bank-3 FP32 accumulators resident across K tiles,
    // caches Bank-2 X/Sx across N tiles with matching (m0, k0, tile.k), and ping-pongs !wbank).
    for (uint32_t m0 = 0; m0 < acts.m; m0 += max_m) {
        const uint8_t tm = static_cast<uint8_t>(std::min<uint32_t>(max_m, acts.m - m0));

        if (enable_ping_pong_) {
            PENZAI_TRY_VOID(client_.write_sram(kBank0Base, proj.tiles[0].w_bytes));
            metrics.bytes_written += proj.tiles[0].w_bytes.size();
        }

        for (size_t ti = 0; ti < proj.tiles.size(); ++ti) {
            const auto& tile = proj.tiles[ti];
            const uint8_t wbank = enable_ping_pong_ ? static_cast<uint8_t>(ti & 1u) : 0u;
            const uint32_t wbase = (wbank != 0u) ? kBank1Base : kBank0Base;

            if (!enable_ping_pong_) {
                PENZAI_TRY_VOID(client_.write_sram(wbase, tile.w_bytes));
                metrics.bytes_written += tile.w_bytes.size();
            }

            PENZAI_TRY_VOID(upload_activations_if_needed(m0, tm, tile.k0, tile.k));
            PENZAI_TRY_VOID(client_.write_sram(kSwBase, tile.sw_bytes));
            metrics.bytes_written += tile.sw_bytes.size();

            const bool last_k_in_panel = (tile.k0 + tile.k >= proj.k_in);
            const TileDesc desc{
                .m = tm,
                .n = tile.n,
                .k = tile.k,
                .first = (tile.k0 == 0u),
                .wformat = proj.wformat,
                .wscale_group = proj.wscale_group,
                .wbank = wbank,
                .act_mode = last_k_in_panel ? act_mode : ActMode::None,
            };
            PENZAI_TRY_VOID(client_.launch_tile(desc));

            // True concurrent ping-pong overlap: stream next tile's weights into !wbank
            // while current tile computes on {Bank 3, Bank 2, wbank}!
            if (enable_ping_pong_ && (ti + 1u) < proj.tiles.size()) {
                const uint32_t next_wbase = (wbank != 0u) ? kBank0Base : kBank1Base;
                const auto& next_w = proj.tiles[ti + 1u].w_bytes;
                PENZAI_TRY_VOID(client_.write_sram(next_wbase, next_w));
                metrics.bytes_written += next_w.size();
            }

            PENZAI_TRY_VOID(finish_tile_and_maybe_read_y(m0, tm, tile, last_k_in_panel));
        }
    }

    return metrics;
}

}  // namespace penzai
