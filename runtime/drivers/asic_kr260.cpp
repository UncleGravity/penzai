// SPDX-License-Identifier: Apache-2.0
#include "penzai/device.hpp"

#include <algorithm>
#include <memory>
#include <utility>

#include "penzai/xrt_mmio.hpp"

namespace penzai {

namespace {

// AXI-Lite register map for fpga/bridge/axi_asic_bridge.sv (wrapping stream_link_host.sv).
//   0x00: MAGIC       (ro, 0x504E5A42 = "PNZB")
//   0x04: CTRL        (wo, bit 0 = pulse soft reset / link resync)
//   0x08: STATUS      (ro, bit 0 = tx_ready, bit 1 = rx_valid, bit 2 = asic_irq, bit 3 = link_up,
//                          bit 4 = rx_word_ready, [15:8] = rx_count, [23:16] = tx_free)
//   0x0C: TX_WORD     (wo, push one 32-bit H2C word into TX FIFO)
//   0x10: RX_BYTE     (ro, pop one 8-bit C2H byte from RX FIFO in bits [7:0])
//   0x14: CYCLES_LO   (ro, bridge clock cycles low)
//   0x18: CYCLES_HI   (ro, bridge clock cycles high)
//   0x1C: RX_WORD     (ro, pop 4 little-endian C2H bytes as one 32-bit word)
constexpr uint32_t kBridgeMagic = 0x504E5A42U;
constexpr uint32_t kRegMagic = 0x00U;
constexpr uint32_t kRegCtrl = 0x04U;
constexpr uint32_t kRegStatus = 0x08U;
constexpr uint32_t kRegTxWord = 0x0CU;
constexpr uint32_t kRegRxByte = 0x10U;
constexpr uint32_t kRegCyclesLo = 0x14U;
constexpr uint32_t kRegCyclesHi = 0x18U;
constexpr uint32_t kRegRxWord = 0x1CU;

constexpr uint32_t kStatTxReady = 1U << 0;
constexpr uint32_t kStatRxValid = 1U << 1;
constexpr uint32_t kStatLinkUp = 1U << 3;
constexpr uint32_t kStatRxWordReady = 1U << 4;
constexpr uint32_t kStatResetActive = 1U << 5;
constexpr uint64_t kPollLimit = 100'000'000ULL;

class Kr260AsicTransport final : public WireTransport {
public:
    explicit Kr260AsicTransport(std::unique_ptr<RegWindow> win) : win_(std::move(win)) {}

    [[nodiscard]] Status check_magic() const {
        const uint32_t magic = win_->read32(kRegMagic);
        if (magic != kBridgeMagic) {
            return Error{ErrorCode::DeviceUnavailable, "KR260 ASIC bridge magic mismatch"};
        }
        return Ok{};
    }

    [[nodiscard]] Status reset() override {
        win_->write32(kRegCtrl, 1U);
        // Wait for the bridge soft-reset stretcher to deassert and the ASIC link to report ready.
        bool reset_done = false;
        for (uint64_t poll = 0; poll < kPollLimit; ++poll) {
            const uint32_t st = win_->read32(kRegStatus);
            if ((st & kStatResetActive) == 0U && (st & kStatTxReady) != 0U && (st & kStatLinkUp) != 0U) {
                reset_done = true;
                break;
            }
        }
        if (!reset_done) {
            return Error{ErrorCode::Timeout, "KR260 ASIC bridge soft-reset completion timeout"};
        }
        // Drain any stale RX bytes after soft reset.
        for (uint32_t i = 0; i < 4096; ++i) {
            if ((win_->read32(kRegStatus) & kStatRxValid) == 0U) break;
            (void)win_->read32(kRegRxByte);
        }
        return Ok{};
    }

    [[nodiscard]] Status send_words(std::span<const uint32_t> words) override {
        size_t idx = 0;
        while (idx < words.size()) {
            uint32_t free_slots = 0;
            for (uint64_t poll = 0; poll < kPollLimit; ++poll) {
                const uint32_t st = win_->read32(kRegStatus);
                if ((st & kStatTxReady) != 0U) {
                    free_slots = (st >> 16u) & 0xFFU;
                    if (free_slots == 0U) free_slots = 1U;
                    break;
                }
            }
            if (free_slots == 0U) {
                return Error{ErrorCode::Timeout, "KR260 ASIC bridge TX FIFO full timeout"};
            }
            const size_t burst = std::min<size_t>(words.size() - idx, free_slots);
            for (size_t j = 0; j < burst; ++j) {
                win_->write32(kRegTxWord, words[idx + j]);
            }
            idx += burst;
        }
        return Ok{};
    }

    [[nodiscard]] Status recv_bytes(std::span<uint8_t> out) override {
        size_t idx = 0;
        while (idx < out.size()) {
            const size_t rem = out.size() - idx;
            uint32_t st = 0;
            bool ready = false;
            for (uint64_t poll = 0; poll < kPollLimit; ++poll) {
                st = win_->read32(kRegStatus);
                if (rem >= 4u && (st & kStatRxWordReady) != 0U) {
                    ready = true;
                    break;
                }
                if ((st & kStatRxValid) != 0U) {
                    ready = true;
                    break;
                }
            }
            if (!ready) {
                return Error{ErrorCode::Timeout, "KR260 ASIC bridge RX FIFO empty timeout"};
            }
            const uint32_t rx_cnt = (st >> 8u) & 0xFFU;
            if (rem >= 4u && (st & kStatRxWordReady) != 0U) {
                const size_t nwords = std::max<size_t>(1u, std::min<size_t>(rem / 4u, rx_cnt / 4u));
                for (size_t j = 0; j < nwords; ++j) {
                    const uint32_t w = win_->read32(kRegRxWord);
                    out[idx + 0] = static_cast<uint8_t>(w & 0xFFU);
                    out[idx + 1] = static_cast<uint8_t>((w >> 8u) & 0xFFU);
                    out[idx + 2] = static_cast<uint8_t>((w >> 16u) & 0xFFU);
                    out[idx + 3] = static_cast<uint8_t>((w >> 24u) & 0xFFU);
                    idx += 4u;
                }
            } else {
                const size_t nbytes = std::max<size_t>(1u, std::min<size_t>(rem, rx_cnt));
                for (size_t j = 0; j < nbytes; ++j) {
                    out[idx++] = static_cast<uint8_t>(win_->read32(kRegRxByte) & 0xFFU);
                }
            }
        }
        return Ok{};
    }

    [[nodiscard]] uint64_t total_cycles() const noexcept override {
        return win_->read64(kRegCyclesLo, kRegCyclesHi);
    }

private:
    std::unique_ptr<RegWindow> win_;
};

}  // namespace

Result<std::unique_ptr<WireTransport>> make_kr260_asic_transport_with_window(std::unique_ptr<RegWindow> win) {
    if (win == nullptr) return Error{ErrorCode::InvalidArgument, "null RegWindow for KR260 ASIC bridge"};
    auto transport = std::make_unique<Kr260AsicTransport>(std::move(win));
    PENZAI_TRY_STATUS(transport->check_magic());
    return std::unique_ptr<WireTransport>(std::move(transport));
}

Result<std::unique_ptr<WireTransport>> make_kr260_asic_transport(uint64_t mmio_base) {
    auto win = open_devmem_window(mmio_base);
    if (!win) return win.error();
    return make_kr260_asic_transport_with_window(std::move(*win));
}

}  // namespace penzai
