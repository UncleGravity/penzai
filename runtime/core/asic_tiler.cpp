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

AsicTiler::AsicTiler(AsicClient& client, bool overlap_weights, bool collect_stats)
    : client_(client), overlap_weights_(overlap_weights), collect_stats_(collect_stats) {}

Result<ProjectionMetrics> AsicTiler::execute_projection(
    const PackedProjection& proj,
    const QuantizedActivations& acts,
    std::span<float> out_mn,
    ActMode act_mode) {
    if (acts.k != proj.k_in) {
        return make_error(ErrorCode::InvalidArgument, "Activation K does not match projection K");
    }
    // Callers can supply their own quantized bytes without using the K32 packer.
    if (acts.m == 0 || acts.k == 0 || acts.k % 32u != 0 ||
        acts.q8.size() != static_cast<size_t>(acts.m) * acts.k ||
        acts.sx.size() != static_cast<size_t>(acts.m) * (acts.k / 32u)) {
        return make_error(ErrorCode::InvalidArgument, "Invalid K32 activation or scale dimensions");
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

    // These jobs only read Sw and Sx. Reuse a matching prefix for a smaller
    // tile. After any write, trust only the bytes that were just written.
    std::vector<uint8_t> sw_resident, sx_resident;
    auto upload_scales = [&](uint32_t addr, const std::vector<uint8_t>& data) -> Status {
        auto& resident = addr == kSwBase ? sw_resident : sx_resident;
        if (!data.empty() && data.size() <= resident.size() &&
            std::equal(data.begin(), data.end(), resident.begin())) return Ok{};
        PENZAI_TRY_STATUS(client_.write_sram(addr, data));
        metrics.bytes_written += data.size();
        resident = data;
        return Ok{};
    };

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
        PENZAI_TRY_STATUS(upload_scales(kSxBase, sx_buf));
        metrics.bytes_written += x_buf.size();
        act_cache = {true, m0, tm, k0, tk};
        return Ok{};
    };

    auto upload_weights = [&](size_t ti) -> Status {
        const auto& weights = proj.tiles[ti].w_bytes;
        PENZAI_TRY_STATUS(client_.write_sram((ti & 1u) ? kBank1Base : kBank0Base, weights));
        metrics.bytes_written += weights.size();
        return Ok{};
    };

    // Only the overlap experiment uploads the next panel before WAIT.
    auto run_tile = [&](const TileDesc& desc, size_t ti, bool advance) -> Status {
        PENZAI_TRY_STATUS(upload_scales(kSwBase, proj.tiles[ti].sw_bytes));
        PENZAI_TRY_STATUS(client_.launch_tile(desc));
        if (!overlap_weights_) PENZAI_TRY_STATUS(client_.wait_done());
        if (advance && ti + 1u < proj.tiles.size()) {
            PENZAI_TRY_STATUS(upload_weights(ti + 1u));
        }
        if (overlap_weights_) PENZAI_TRY_STATUS(client_.wait_done());
        metrics.tiles_executed += 1u;
        if (collect_stats_) {
            PENZAI_TRY_ASSIGN(const auto st, client_.stats());
            metrics.engine_cycles_total += st.cycles_total;
            metrics.engine_cycles_compute += st.cycles_compute;
            metrics.engine_cycles_wait += st.cycles_wait;
            metrics.sram_ops += st.sram_ops;
        }
        return Ok{};
    };

    auto read_y = [&](uint32_t m0, uint8_t tm, const PackedProjection::Tile& tile) -> Status {
        const uint32_t y_bytes = static_cast<uint32_t>(tm) * tile.n * 4u;
        PENZAI_TRY_ASSIGN(const auto y_raw, client_.read_sram(kYBase, y_bytes));
        metrics.bytes_read += y_bytes;
        for (uint32_t r = 0; r < tm; ++r) {
            for (uint32_t c = 0; c < tile.n; ++c) {
                const uint32_t bits = read_u32_le(y_raw, (static_cast<size_t>(r) * tile.n + c) * 4u);
                out_mn[static_cast<size_t>(m0 + r) * proj.n_out + (tile.n0 + c)] = bits_to_f32(bits);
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
        // Two panels can stay resident during wait-first execution. Keep the
        // other bank free for prefetch when overlap was requested explicitly.
        const size_t step = overlap_weights_ ? 1u : 2u;
        const uint32_t last = (acts.m - 1u) / max_m * max_m;
        for (size_t first = 0; first < proj.tiles.size(); first += step) {
            const size_t count = std::min(step, proj.tiles.size() - first);
            if (!overlap_weights_ || first == 0) PENZAI_TRY_VOID(upload_weights(first));
            if (count == 2) PENZAI_TRY_VOID(upload_weights(first + 1));

            // Reverse alternate pairs to reuse X and Sx at each turn. Finish
            // going forward so the previous turn reuses a full batch.
            const bool reverse = !overlap_weights_ && ((proj.tiles.size() - first - 1) / step) % 2 != 0;
            for (uint32_t offset = 0; offset < acts.m; offset += max_m) {
                const uint32_t m0 = reverse ? last - offset : offset;
                const uint8_t tm = static_cast<uint8_t>(std::min<uint32_t>(max_m, acts.m - m0));
                PENZAI_TRY_VOID(upload_activations_if_needed(m0, tm, 0, max_tile_k));

                // Within a pair, end each row batch on the panel that starts the next one.
                // Start with the right panel. If a partial panel needs one extra
                // scale upload, it is cheaper than the full one.
                const bool flip = (offset / max_m) % 2 == 0;
                for (size_t i = 0; i < count; ++i) {
                    const size_t ti = first + (flip ? count - 1 - i : i);
                    const auto& tile = proj.tiles[ti];
                    const TileDesc desc{
                        .m = tm,
                        .n = tile.n,
                        .k = tile.k,
                        .first = true,
                        .wformat = proj.wformat,
                        .wscale_group = proj.wscale_group,
                        .wbank = static_cast<uint8_t>(ti & 1u),
                        .act_mode = act_mode,
                    };
                    PENZAI_TRY_VOID(run_tile(desc, ti, overlap_weights_ && offset == last));
                    PENZAI_TRY_VOID(read_y(m0, tm, tile));
                }
            }
        }
        return metrics;
    }

    // Standard K-accumulation-stationary loop (keeps Bank-3 FP32 accumulators resident across K tiles,
    // caches Bank-2 X/Sx across N tiles with matching (m0, k0, tile.k), and alternates weight banks).
    for (uint32_t m0 = 0; m0 < acts.m; m0 += max_m) {
        const uint8_t tm = static_cast<uint8_t>(std::min<uint32_t>(max_m, acts.m - m0));

        PENZAI_TRY_VOID(upload_weights(0));

        for (size_t ti = 0; ti < proj.tiles.size(); ++ti) {
            const auto& tile = proj.tiles[ti];
            const uint8_t wbank = static_cast<uint8_t>(ti & 1u);

            PENZAI_TRY_VOID(upload_activations_if_needed(m0, tm, tile.k0, tile.k));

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
            PENZAI_TRY_VOID(run_tile(desc, ti, /*advance=*/true));
            if (last_k_in_panel) PENZAI_TRY_VOID(read_y(m0, tm, tile));
        }
    }

    return metrics;
}

}  // namespace penzai
