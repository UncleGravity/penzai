// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "penzai/packing.hpp"
#include "penzai/result.hpp"
#include "penzai/types.hpp"

namespace penzai {

// ==================== Low-Level Profile-2 Rev 2 Wire Transport ====================

class WireTransport {
public:
    virtual ~WireTransport() = default;
    [[nodiscard]] virtual Status reset() = 0;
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

// Tiled linear projection executor on Profile-2 Rev 2 with 4 KiB bursts & ping-pong overlap.
class AsicTiler {
public:
    explicit AsicTiler(AsicClient& client, bool enable_ping_pong = true);

    [[nodiscard]] Result<ProjectionMetrics> execute_projection(
        const PackedProjection& proj,
        const QuantizedActivations& acts,
        std::span<float> out_mn);  // [M * N_out] row-major FP32

private:
    AsicClient& client_;
    bool enable_ping_pong_ = true;
};

// ==================== Built-in Transports & Drivers ====================

// 1. Bit-exact Profile-2 Rev 2 software ASIC emulator (full 16 KiB SRAM + V3 CRC + STATS).
[[nodiscard]] std::unique_ptr<WireTransport> make_cpu_ref_transport();

// 2. KR260 AXI-Lite FIFO bridge transport (talks to stream_link_host.sv -> GF180 ASIC socket).
[[nodiscard]] Result<std::unique_ptr<WireTransport>> make_kr260_asic_transport(uint64_t mmio_base = 0xA0010000ULL);

// 3. In-process Verilator GF180 Profile-2 Rev 2 RTL transport (enabled when built with PENZAI_WITH_VERILATOR).
[[nodiscard]] Result<std::unique_ptr<WireTransport>> make_verilator_asic_transport();

// ==================== KR260 Resident Command-Plan FPGA Device ====================

struct FpgaPlanRequest {
    uint64_t plan_ddr_addr = 0;
    uint32_t record_count = 0;
    uint32_t tag = 0;
    uint32_t position = 0;
    uint32_t token_count = 1;
    std::array<uint32_t, 8> token_ids{};
    uint64_t logits_ddr_addr = 0;  // Non-zero when bitstream writes full FP32 logits to DDR
    uint32_t vocab_size = 0;
};

struct FpgaPlanCompletion {
    uint32_t status = 0;
    uint64_t cycles = 0;
    uint32_t completed_records = 0;
    uint32_t winning_token = 0;
    float winning_logit = 0.0f;
    bool has_full_logits = false;
};

class FpgaPlanDevice {
public:
    virtual ~FpgaPlanDevice() = default;
    [[nodiscard]] virtual Status check_identity() = 0;
    [[nodiscard]] virtual Result<FpgaPlanCompletion> execute_plan(const FpgaPlanRequest& req) = 0;
    [[nodiscard]] virtual uint64_t ddr_alloc(size_t bytes, size_t alignment = 128) = 0;
    virtual void ddr_free(uint64_t addr) = 0;
    [[nodiscard]] virtual Status ddr_write(uint64_t addr, std::span<const uint8_t> data) = 0;
    [[nodiscard]] virtual Status ddr_read(uint64_t addr, std::span<uint8_t> out) = 0;
};

[[nodiscard]] Result<std::unique_ptr<FpgaPlanDevice>> open_kr260_fpga_device(
    uint64_t mmio_base = 0xA0000000ULL,
    size_t ddr_heap_bytes = 2ULL * 1024ULL * 1024ULL * 1024ULL);

}  // namespace penzai
