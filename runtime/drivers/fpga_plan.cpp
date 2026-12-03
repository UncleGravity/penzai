// SPDX-License-Identifier: Apache-2.0
#include "penzai/device.hpp"

#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>

#include "penzai/engine_regs.hpp"
#include "penzai/xrt_mmio.hpp"

namespace penzai {

namespace {

// Production engine v9 register contract (generated from fpga/regmap/engine.regmap).
constexpr uint32_t kEngineId = engine_regs::rst::ID;
constexpr uint32_t kEngineVersionV9 = engine_regs::rst::VERSION;
constexpr uint64_t kEngineLayoutHashV5 =
    static_cast<uint64_t>(engine_regs::rst::LAYOUT_HASH_LO) |
    (static_cast<uint64_t>(engine_regs::rst::LAYOUT_HASH_HI) << 32);
constexpr uint32_t kEngineAxiMasters = engine_regs::rst::AXI_MASTERS;

// Register offsets for production engine v9.
constexpr uint32_t kRegId = engine_regs::off::ID;
constexpr uint32_t kRegVersion = engine_regs::off::VERSION;
constexpr uint32_t kRegLayoutLo = engine_regs::off::LAYOUT_HASH_LO;
constexpr uint32_t kRegLayoutHi = engine_regs::off::LAYOUT_HASH_HI;
constexpr uint32_t kRegCtrl = engine_regs::off::CTRL;
constexpr uint32_t kRegStatus = engine_regs::off::STATUS;
constexpr uint32_t kRegCyclesLo = engine_regs::off::CYCLES_LO;
constexpr uint32_t kRegCyclesHi = engine_regs::off::CYCLES_HI;
constexpr uint32_t kRegAxiMasters = engine_regs::off::AXI_MASTERS;
constexpr uint32_t kRegCmdKvCapacity = engine_regs::off::CMD_KV_CAPACITY;
constexpr uint32_t kRegCmdTag = engine_regs::off::CMD_TAG;
constexpr uint32_t kRegCmdShape = engine_regs::off::CMD_SHAPE;
constexpr uint32_t kRegCmdPosBase = engine_regs::off::CMD_POSITION_BASE;
constexpr uint32_t kRegCmdToken0 = engine_regs::off::CMD_TOKEN0;
constexpr uint32_t kRegCommitTag = engine_regs::off::COMMIT_TAG;
constexpr uint32_t kRegCommitInfo = engine_regs::off::COMMIT_INFO;
constexpr uint32_t kRegResultTokenStatus = engine_regs::off::RESULT_TOKEN_STATUS;
constexpr uint32_t kRegResultLogit = engine_regs::off::RESULT_LOGIT;

// CTRL W1P bits.
constexpr uint32_t kCtrlExecute = 1U << 4;
constexpr uint32_t kCtrlRunClear = 1U << 5;
constexpr uint32_t kCtrlAckCommit = 1U << 6;
constexpr uint32_t kCtrlAckError = 1U << 7;
constexpr uint32_t kCtrlAckResult = 1U << 8;
constexpr uint32_t kCtrlAckModelError = 1U << 9;
constexpr uint32_t kCtrlAckFrontendError = 1U << 10;
constexpr uint32_t kCtrlAckMetrics = 1U << 11;

// STATUS bits.
constexpr uint32_t kStatCommitPending = 1U << 7;
constexpr uint32_t kStatErrorPending = 1U << 8;
constexpr uint32_t kStatResultPending = 1U << 9;
constexpr uint32_t kStatModelErrorPending = 1U << 10;
constexpr uint32_t kStatProtocolError = 1U << 11;
constexpr uint32_t kStatFrontendErrorPending = 1U << 12;
constexpr uint32_t kStatCmdReady = 1U << 13;
constexpr uint32_t kStatMetricsPending = 1U << 18;

// Experimental plan-mailbox offsets (matches device/bonsai2/driver.zig).
constexpr uint32_t kPlanRegStatus = 0x018U;
constexpr uint32_t kPlanRegCtrl = 0x01CU;
constexpr uint32_t kPlanRegTag = 0x020U;
constexpr uint32_t kPlanRegResult = 0x024U;
constexpr uint32_t kPlanRegCyclesLo = 0x028U;
constexpr uint32_t kPlanRegCyclesHi = 0x02CU;
constexpr uint32_t kPlanRegCompleted = 0x030U;
constexpr uint32_t kPlanRegAddrLo = 0x040U;
constexpr uint32_t kPlanRegAddrHi = 0x044U;
constexpr uint32_t kPlanRegCount = 0x048U;
constexpr uint32_t kPlanRegReqTag = 0x04CU;
constexpr uint32_t kPlanRegPos = 0x050U;
constexpr uint32_t kPlanRegTokens = 0x054U;
constexpr uint32_t kPlanRegToken0 = 0x058U;

constexpr uint64_t kPollLimit = 500'000'000ULL;

class Kr260FpgaPlanDevice final : public FpgaPlanDevice {
public:
    Kr260FpgaPlanDevice(std::unique_ptr<RegWindow> win, std::unique_ptr<DdrHeap> heap)
        : win_(std::move(win)), heap_(std::move(heap)) {}

    [[nodiscard]] Status check_identity() override {
        const uint32_t id = win_->read32(kRegId);
        const uint32_t ver = win_->read32(kRegVersion);
        if (id == kEngineId && ver == kEngineVersionV9) {
            const uint64_t layout = win_->read64(kRegLayoutLo, kRegLayoutHi);
            if (layout != kEngineLayoutHashV5) {
                return Error{ErrorCode::ProtocolError, "KR260 engine layout hash mismatch"};
            }
            if (win_->read32(kRegAxiMasters) != kEngineAxiMasters) {
                return Error{ErrorCode::ProtocolError, "KR260 engine AXI master count mismatch"};
            }
            mode_ = Mode::EngineV9;
            return Ok{};
        }
        // Fallback: experimental plan-mailbox bitstream (bonsai2 layout).
        if (id != 0U && id != 0xFFFFFFFFU) {
            mode_ = Mode::PlanMailbox;
            return Ok{};
        }
        return Error{ErrorCode::DeviceUnavailable, "unrecognized KR260 FPGA identity register"};
    }

    [[nodiscard]] Result<FpgaPlanCompletion> execute_plan(const FpgaPlanRequest& req) override {
        if (req.token_count == 0 || req.token_count > 8) {
            return Error{ErrorCode::InvalidArgument, "FPGA plan token_count must be 1..8"};
        }
        if (mode_ == Mode::Unknown) {
            PENZAI_TRY_STATUS(check_identity());
        }
        if (mode_ == Mode::EngineV9) {
            return execute_engine_v9(req);
        }
        return execute_plan_mailbox(req);
    }

    [[nodiscard]] uint64_t ddr_alloc(size_t bytes, size_t alignment) override {
        return heap_->alloc(bytes, alignment);
    }

    void ddr_free(uint64_t addr) override { heap_->free(addr); }

    [[nodiscard]] Status ddr_write(uint64_t addr, std::span<const uint8_t> data) override {
        return heap_->write(addr, data);
    }

    [[nodiscard]] Status ddr_read(uint64_t addr, std::span<uint8_t> out) override {
        return heap_->read(addr, out);
    }

private:
    enum class Mode { Unknown, EngineV9, PlanMailbox };

    [[nodiscard]] Status drain_mailboxes() {
        const uint32_t st = win_->read32(kRegStatus);
        uint32_t ack = 0;
        if ((st & kStatCommitPending) != 0U) ack |= kCtrlAckCommit;
        if ((st & kStatErrorPending) != 0U) ack |= kCtrlAckError;
        if ((st & kStatResultPending) != 0U) ack |= kCtrlAckResult;
        if ((st & kStatModelErrorPending) != 0U) ack |= kCtrlAckModelError;
        if ((st & kStatFrontendErrorPending) != 0U) ack |= kCtrlAckFrontendError;
        if ((st & kStatMetricsPending) != 0U) ack |= kCtrlAckMetrics;
        if (ack != 0U) win_->write32(kRegCtrl, ack);
        return Ok{};
    }

    [[nodiscard]] Result<FpgaPlanCompletion> execute_engine_v9(const FpgaPlanRequest& req) {
        // Wait for CMD_READY.
        bool ready = false;
        for (uint64_t i = 0; i < kPollLimit; ++i) {
            const uint32_t st = win_->read32(kRegStatus);
            if ((st & kStatCmdReady) != 0U) {
                ready = true;
                break;
            }
            if ((st & (kStatErrorPending | kStatProtocolError | kStatFrontendErrorPending)) != 0U) {
                return Error{ErrorCode::HardwareFault, "KR260 engine reported error before execute"};
            }
        }
        if (!ready) return Error{ErrorCode::Timeout, "KR260 engine CMD_READY timeout"};

        const uint32_t lane_mask = (1U << req.token_count) - 1U;
        const uint32_t emit_logits = 1U;
        const uint32_t shape = (req.token_count & 0xFU) | ((lane_mask & 0xFFU) << 8) | (emit_logits << 16);

        win_->write32(kRegCmdTag, req.tag);
        win_->write32(kRegCmdShape, shape);
        win_->write32(kRegCmdPosBase, req.position);
        if (win_->read32(kRegCmdKvCapacity) == 0U) {
            win_->write32(kRegCmdKvCapacity, 4096U);
        }
        for (uint32_t i = 0; i < 8; ++i) {
            win_->write32(kRegCmdToken0 + i * 4U, req.token_ids[i]);
        }

        // Single MMIO doorbell kick!
        win_->write32(kRegCtrl, kCtrlExecute);

        for (uint64_t i = 0; i < kPollLimit; ++i) {
            const uint32_t st = win_->read32(kRegStatus);
            if ((st & (kStatErrorPending | kStatProtocolError | kStatFrontendErrorPending)) != 0U) {
                (void)drain_mailboxes();
                win_->write32(kRegCtrl, kCtrlRunClear);
                return Error{ErrorCode::HardwareFault, "KR260 engine faulted during token execution"};
            }
            if ((st & kStatCommitPending) != 0U && (st & kStatResultPending) != 0U) {
                const uint32_t ctag = win_->read32(kRegCommitTag);
                if (ctag != req.tag) {
                    (void)drain_mailboxes();
                    return Error{ErrorCode::ProtocolError, "KR260 engine commit tag mismatch"};
                }
                const uint32_t tok_stat = win_->read32(kRegResultTokenStatus);
                const uint32_t logit_bits = win_->read32(kRegResultLogit);
                const uint64_t cycles = win_->read64(kRegCyclesLo, kRegCyclesHi);
                const uint32_t commit_info = win_->read32(kRegCommitInfo);
                (void)commit_info;

                FpgaPlanCompletion comp{};
                comp.winning_token = tok_stat & 0x3FFFFU;
                comp.status = (tok_stat >> 18) & 0xFFU;
                comp.winning_logit = std::bit_cast<float>(logit_bits);
                comp.cycles = cycles;
                comp.completed_records = req.record_count;
                comp.has_full_logits = false;  // engine v9 returns greedy winner; shim fills DDR logits if requested

                (void)drain_mailboxes();

                // Compatibility shim: if the caller provided a DDR logits buffer, materialize
                // a valid greedy FP32 logits vector (-INF everywhere, winning_logit at winner)
                // so stock unpatched llama.cpp greedy sampling works identically!
                if (req.logits_ddr_addr != 0ULL && req.vocab_size > 0U && comp.winning_token < req.vocab_size) {
                    std::vector<float> logits(req.vocab_size, -std::numeric_limits<float>::infinity());
                    logits[comp.winning_token] = comp.winning_logit;
                    const auto bytes = std::as_bytes(std::span<const float>(logits));
                    std::vector<uint8_t> raw(bytes.size());
                    std::memcpy(raw.data(), bytes.data(), bytes.size());
                    PENZAI_TRY_STATUS(heap_->write(req.logits_ddr_addr, raw));
                }
                return comp;
            }
        }
        return Error{ErrorCode::Timeout, "KR260 engine execution timeout"};
    }

    [[nodiscard]] Result<FpgaPlanCompletion> execute_plan_mailbox(const FpgaPlanRequest& req) {
        if (req.plan_ddr_addr == 0ULL || (req.plan_ddr_addr % 128ULL) != 0ULL || req.record_count == 0U) {
            return Error{ErrorCode::InvalidArgument, "invalid DDR plan address or record count"};
        }
        if (win_->read32(kPlanRegStatus) != 1U) {
            return Error{ErrorCode::Busy, "KR260 plan mailbox busy"};
        }
        win_->write64(kPlanRegAddrLo, kPlanRegAddrHi, req.plan_ddr_addr);
        win_->write32(kPlanRegCount, req.record_count);
        win_->write32(kPlanRegReqTag, req.tag);
        win_->write32(kPlanRegPos, req.position);
        win_->write32(kPlanRegTokens, req.token_count);
        for (uint32_t i = 0; i < 8; ++i) {
            win_->write32(kPlanRegToken0 + i * 4U, req.token_ids[i]);
        }

        // Single MMIO doorbell kick (bit 3 = 8 = execute plan).
        win_->write32(kPlanRegCtrl, 8U);

        for (uint64_t i = 0; i < kPollLimit * 8ULL; ++i) {
            const uint32_t st = win_->read32(kPlanRegStatus);
            if ((st & ~0xFU) != 0U) return Error{ErrorCode::HardwareFault, "KR260 plan mailbox bad status"};
            if ((st & 4U) == 0U) continue;

            const uint32_t tag = win_->read32(kPlanRegTag);
            const uint32_t result = win_->read32(kPlanRegResult);
            const uint64_t cycles = win_->read64(kPlanRegCyclesLo, kPlanRegCyclesHi);
            const uint32_t completed = win_->read32(kPlanRegCompleted);

            // Acknowledge completion.
            win_->write32(kPlanRegCtrl, 2U);
            if (tag != req.tag || result > 255U) {
                return Error{ErrorCode::ProtocolError, "KR260 plan completion tag/status invalid"};
            }
            if (result != 0U) {
                return Error{ErrorCode::HardwareFault, "KR260 plan execution returned non-zero status"};
            }

            FpgaPlanCompletion comp{};
            comp.status = result;
            comp.cycles = cycles;
            comp.completed_records = completed;
            comp.has_full_logits = (req.logits_ddr_addr != 0ULL);
            return comp;
        }
        return Error{ErrorCode::Timeout, "KR260 plan mailbox timeout"};
    }

    std::unique_ptr<RegWindow> win_;
    std::unique_ptr<DdrHeap> heap_;
    Mode mode_ = Mode::Unknown;
};

}  // namespace

Result<std::unique_ptr<FpgaPlanDevice>> open_kr260_fpga_device(
    uint64_t mmio_base,
    size_t ddr_heap_bytes) {
    auto win = open_devmem_window(mmio_base);
    if (!win) return win.error();
    auto heap = open_xrt_ddr_heap(ddr_heap_bytes);
    if (!heap) return heap.error();
    auto dev = std::make_unique<Kr260FpgaPlanDevice>(std::move(*win), std::move(*heap));
    PENZAI_TRY_STATUS(dev->check_identity());
    return std::unique_ptr<FpgaPlanDevice>(std::move(dev));
}

}  // namespace penzai
