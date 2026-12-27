// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

#include "penzai/engine_regs.hpp"
#include "penzai/result.hpp"

namespace penzai {

// Abstract 32-bit MMIO register window (real /dev/mem on KR260, or mock in unit tests).
class RegWindow {
public:
    virtual ~RegWindow() = default;
    [[nodiscard]] virtual uint32_t read32(uint32_t byte_offset) const noexcept = 0;
    virtual void write32(uint32_t byte_offset, uint32_t value) noexcept = 0;

    [[nodiscard]] uint64_t read64(uint32_t lo_offset, uint32_t hi_offset) const noexcept {
        const uint64_t lo = read32(lo_offset);
        const uint64_t hi = read32(hi_offset);
        return lo | (hi << 32);
    }

    void write64(uint32_t lo_offset, uint32_t hi_offset, uint64_t value) noexcept {
        write32(lo_offset, static_cast<uint32_t>(value & 0xFFFFFFFFULL));
        write32(hi_offset, static_cast<uint32_t>(value >> 32));
    }
};

struct EngineInfo {
    uint32_t id;
    uint32_t hw_version;
    uint32_t clk_hz;
    uint32_t axi_masters;
    uint64_t layout_hash;
    bool has_logits_dma;
};

// Identity checks only. No DDR allocation, register writes or reset.
[[nodiscard]] Result<EngineInfo> read_engine_info(const RegWindow& win);
[[nodiscard]] Result<EngineInfo> probe_kr260(uint64_t mmio_base = engine_regs::kKernelBaseAddr);

// Maps a 64 KiB physical AXI-Lite window via /dev/mem (Linux only).
[[nodiscard]] Result<std::unique_ptr<RegWindow>> open_devmem_window(
    uint64_t phys_base);

// Contiguous physically-addressable DDR heap backed by libxrt_coreutil.so.2 (dlopen)
// or a host-allocated mock heap for tests.
class DdrHeap {
public:
    virtual ~DdrHeap() = default;
    [[nodiscard]] virtual uint64_t alloc(size_t bytes, size_t alignment = 128) = 0;
    virtual void free(uint64_t phys_addr) = 0;
    [[nodiscard]] virtual Status write(uint64_t phys_addr, std::span<const uint8_t> data) = 0;
    [[nodiscard]] virtual Status read(uint64_t phys_addr, std::span<uint8_t> out) = 0;
    [[nodiscard]] virtual uint64_t base_phys_addr() const noexcept = 0;
    [[nodiscard]] virtual size_t total_bytes() const noexcept = 0;
};

// Opens a contiguous XRT DDR buffer object via runtime dlopen("libxrt_coreutil.so.2").
[[nodiscard]] Result<std::unique_ptr<DdrHeap>> open_xrt_ddr_heap(size_t total_bytes);

// In-memory mock DDR heap for macOS/Linux unit testing without FPGA hardware.
[[nodiscard]] std::unique_ptr<DdrHeap> make_mock_ddr_heap(
    size_t total_bytes,
    uint64_t base_phys_addr = 0x40000000ULL);

}  // namespace penzai
