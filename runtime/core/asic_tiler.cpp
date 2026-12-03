// SPDX-License-Identifier: Apache-2.0
#include "penzai/device.hpp"

#include <algorithm>
#include <vector>

namespace penzai {

AsicTiler::AsicTiler(AsicClient& client, bool enable_ping_pong)
    : client_(client), enable_ping_pong_(enable_ping_pong) {}

Result<ProjectionMetrics> AsicTiler::execute_projection(
    const PackedProjection& proj,
    const QuantizedActivations& acts,
    std::span<float> out_mn) {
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

    // Outer loop over M chunks (up to 16 rows per tile)
    for (uint32_t m0 = 0; m0 < acts.m; m0 += 16u) {
        const uint8_t tm = static_cast<uint8_t>(std::min<uint32_t>(16u, acts.m - m0));

        // Preload tile 0 weights into Bank 0 when ping-pong is enabled
        if (enable_ping_pong_) {
            PENZAI_TRY_VOID(client_.write_sram(kBank0Base, proj.tiles[0].w_bytes));
            metrics.bytes_written += proj.tiles[0].w_bytes.size();
        }

        std::vector<uint8_t> x_buf;
        std::vector<uint8_t> sx_buf;

        for (size_t ti = 0; ti < proj.tiles.size(); ++ti) {
            const auto& tile = proj.tiles[ti];
            const uint8_t wbank = enable_ping_pong_ ? static_cast<uint8_t>(ti & 1u) : 0u;
            const uint32_t wbase = (wbank != 0u) ? kBank1Base : kBank0Base;

            if (!enable_ping_pong_) {
                PENZAI_TRY_VOID(client_.write_sram(wbase, tile.w_bytes));
                metrics.bytes_written += tile.w_bytes.size();
            }

            // Pack X[tm, tile.k] and Sx[tm, tile.k/32] into Bank 2
            x_buf.resize(static_cast<size_t>(tm) * tile.k);
            for (uint32_t r = 0; r < tm; ++r) {
                const size_t src = static_cast<size_t>(m0 + r) * acts.k + tile.k0;
                const size_t dst = static_cast<size_t>(r) * tile.k;
                for (uint32_t j = 0; j < tile.k; ++j) {
                    x_buf[dst + j] = static_cast<uint8_t>(acts.q8[src + j]);
                }
            }
            const uint32_t k_blks = tile.k / 32u;
            const uint32_t b0 = tile.k0 / 32u;
            const size_t sx_raw = static_cast<size_t>(tm) * k_blks * 2u;
            sx_buf.assign((sx_raw + 3u) & ~size_t{3u}, 0u);
            for (uint32_t r = 0; r < tm; ++r) {
                for (uint32_t b = 0; b < k_blks; ++b) {
                    const uint16_t s = acts.sx[static_cast<size_t>(m0 + r) * total_k_blocks + (b0 + b)];
                    write_u16_le(sx_buf, (static_cast<size_t>(r) * k_blks + b) * 2u, s);
                }
            }

            PENZAI_TRY_VOID(client_.write_sram(kXBase, x_buf));
            PENZAI_TRY_VOID(client_.write_sram(kSwBase, tile.sw_bytes));
            PENZAI_TRY_VOID(client_.write_sram(kSxBase, sx_buf));
            metrics.bytes_written += x_buf.size() + tile.sw_bytes.size() + sx_buf.size();

            const TileDesc desc{
                .m = tm,
                .n = tile.n,
                .k = tile.k,
                .first = (tile.k0 == 0u),
                .wformat = proj.wformat,
                .wscale_group = proj.wscale_group,
                .wbank = wbank,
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

            PENZAI_TRY_VOID(client_.wait_done());
            PENZAI_TRY_ASSIGN(const auto st, client_.stats());
            metrics.tiles_executed += 1u;
            metrics.engine_cycles_total += st.cycles_total;
            metrics.engine_cycles_compute += st.cycles_compute;
            metrics.engine_cycles_wait += st.cycles_wait;
            metrics.sram_ops += st.sram_ops;

            // Read Bank-3 FP32 outputs only at the end of each K-chain (in-place accumulation!)
            const bool last_k_in_panel = (tile.k0 + tile.k >= proj.k_in);
            if (last_k_in_panel) {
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
        }
    }

    return metrics;
}

}  // namespace penzai
