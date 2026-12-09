// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "penzai/packing.hpp"
#include "penzai/result.hpp"
#include "penzai/types.hpp"
#include "penzai/xrt_mmio.hpp"

namespace penzai {

// ==================== Low-Level Profile-2 Rev 2 Wire Transport ====================

class WireTransport {
public:
    virtual ~WireTransport() = default;
    [[nodiscard]] virtual Status reset() = 0;
    // End a successful diagnostic session. Hardware verifies the link and disables it.
    [[nodiscard]] virtual Status finish() { return Ok{}; }
    [[nodiscard]] virtual Status send_words(std::span<const uint32_t> words) = 0;
    [[nodiscard]] virtual Status recv_bytes(std::span<uint8_t> out) = 0;
    [[nodiscard]] virtual uint64_t total_cycles() const noexcept { return 0; }
    [[nodiscard]] virtual uint32_t max_active_banks() const noexcept { return 1; }
};

// High-level CRC-32C V3 protocol client over any WireTransport (CPU ref, Verilator, KR260).
class AsicClient {
public:
    explicit AsicClient(std::unique_ptr<WireTransport> transport);

    [[nodiscard]] Status reset();
    [[nodiscard]] Result<DeviceInfo> info();
    [[nodiscard]] Result<AsicStats> stats();
    [[nodiscard]] Status write_sram(uint32_t addr, std::span<const uint8_t> data);
    [[nodiscard]] Result<std::vector<uint8_t>> read_sram(uint32_t addr, uint32_t length);
    [[nodiscard]] Status launch_tile(const TileDesc& desc);
    [[nodiscard]] Status wait_done();

    [[nodiscard]] const WireTransport& transport() const noexcept { return *transport_; }
    [[nodiscard]] WireTransport& transport() noexcept { return *transport_; }

private:
    [[nodiscard]] Status send_header(uint8_t opcode, uint32_t addr, uint32_t length);
    [[nodiscard]] Result<uint8_t> recv_status();
    [[nodiscard]] Result<std::vector<uint8_t>> recv_data_frame(uint32_t payload_bytes);

    std::unique_ptr<WireTransport> transport_;
};

// Tiled linear projection executor on Profile-2 Rev 2 with 4 KiB bursts, Bank-2 activation
// caching, adaptive weight-stationary M-tiling, and concurrent !WBANK ping-pong overlap.
class AsicTiler {
public:
    explicit AsicTiler(AsicClient& client, bool enable_ping_pong = true, bool collect_stats = true);

    [[nodiscard]] Result<ProjectionMetrics> execute_projection(
        const PackedProjection& proj,
        const QuantizedActivations& acts,
        std::span<float> out_mn,  // [M * N_out] row-major FP32
        ActMode act_mode = ActMode::None);

private:
    AsicClient& client_;
    bool enable_ping_pong_ = true;
    bool collect_stats_ = true;
};

// ==================== Built-in Transports & Drivers ====================

// 1. Bit-exact Profile-2 Rev 2 software ASIC emulator (full 16 KiB SRAM + V3 CRC + STATS).
[[nodiscard]] std::unique_ptr<WireTransport> make_cpu_ref_transport();

// 2. KR260 AXI-Lite FIFO bridge transport (talks to axi_asic_bridge.sv -> GF180 ASIC socket).
[[nodiscard]] Result<std::unique_ptr<WireTransport>> make_kr260_asic_transport(uint64_t mmio_base = 0xA0010000ULL);
[[nodiscard]] Result<std::unique_ptr<WireTransport>> make_kr260_asic_transport_with_window(std::unique_ptr<RegWindow> win);

// 3. In-process Verilator GF180 Profile-2 Rev 2 RTL transport (enabled when built with PENZAI_WITH_VERILATOR).
[[nodiscard]] Result<std::unique_ptr<WireTransport>> make_verilator_asic_transport();

}  // namespace penzai
