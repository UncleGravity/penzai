// SPDX-License-Identifier: Apache-2.0
#include "penzai/device.hpp"

#include <bit>
#include <cstdint>
#include <deque>
#include <memory>

#if defined(PENZAI_WITH_VERILATOR)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wshadow"
#pragma GCC diagnostic ignored "-Wpedantic"
#include "Vfp32_matmul_endpoint.h"
#include "Vfp32_matmul_endpoint___024root.h"
#include "verilated.h"
#pragma GCC diagnostic pop

double sc_time_stamp() { return 0.0; }
#endif

namespace penzai {

#if defined(PENZAI_WITH_VERILATOR)

namespace {

class VerilatorAsicTransport final : public WireTransport {
public:
    VerilatorAsicTransport() : context_(std::make_unique<VerilatedContext>()), dut_(std::make_unique<Vfp32_matmul_endpoint>(context_.get())) {
        dut_->clk = 0;
        dut_->rst_n = 0;
        dut_->h2c_data = 0;
        dut_->h2c_valid = 0;
        dut_->c2h_ready = 1;
    }

    ~VerilatorAsicTransport() override {
        dut_->final();
    }

    [[nodiscard]] Status reset() override {
        rx_queue_.clear();
        total_cycles_ = 0;
        max_active_banks_ = 0;
        dut_->rst_n = 0;
        dut_->h2c_data = 0;
        dut_->h2c_valid = 0;
        dut_->c2h_ready = 1;
        for (int i = 0; i < 6; ++i) tick();
        dut_->rst_n = 1;
        for (int i = 0; i < 4; ++i) tick();
        return Ok{};
    }

    [[nodiscard]] Status send_words(std::span<const uint32_t> words) override {
        constexpr uint64_t kMaxWaitCycles = 2'000'000ULL;
        for (uint32_t w : words) {
            dut_->h2c_data = w;
            dut_->h2c_valid = 1;
            dut_->eval();
            uint64_t wait = 0;
            while (!dut_->h2c_ready) {
                tick();
                if (++wait > kMaxWaitCycles) {
                    dut_->h2c_valid = 0;
                    return Error{ErrorCode::Timeout, "Verilator ASIC h2c_ready timeout"};
                }
            }
            tick();
            dut_->h2c_valid = 0;
        }
        return Ok{};
    }

    [[nodiscard]] Status recv_bytes(std::span<uint8_t> out) override {
        constexpr uint64_t kMaxWaitCycles = 10'000'000ULL;
        for (uint8_t& b : out) {
            uint64_t wait = 0;
            while (rx_queue_.empty()) {
                tick();
                if (++wait > kMaxWaitCycles) {
                    return Error{ErrorCode::Timeout, "Verilator ASIC c2h_valid timeout"};
                }
            }
            b = rx_queue_.front();
            rx_queue_.pop_front();
        }
        return Ok{};
    }

    [[nodiscard]] uint64_t total_cycles() const noexcept override { return total_cycles_; }
    [[nodiscard]] uint32_t max_active_banks() const noexcept override { return max_active_banks_; }

private:
    void tick() {
        dut_->c2h_ready = 1;
        dut_->clk = 0;
        dut_->eval();
        dut_->clk = 1;
        dut_->eval();
        ++total_cycles_;

        // Enforce GF180 1-bank-per-clock power/IR-drop invariant on every rising clock edge.
        const uint8_t grants = static_cast<uint8_t>(
            dut_->rootp->fp32_matmul_endpoint__DOT__mem_valid &
            dut_->rootp->fp32_matmul_endpoint__DOT__mem_ready);
        const uint32_t active = static_cast<uint32_t>(std::popcount(grants));
        if (active > max_active_banks_) max_active_banks_ = active;

        if (dut_->c2h_valid && dut_->c2h_ready) {
            rx_queue_.push_back(static_cast<uint8_t>(dut_->c2h_data));
        }

        dut_->clk = 0;
        dut_->eval();
    }

    std::unique_ptr<VerilatedContext> context_;
    std::unique_ptr<Vfp32_matmul_endpoint> dut_;
    std::deque<uint8_t> rx_queue_;
    uint64_t total_cycles_ = 0;
    uint32_t max_active_banks_ = 0;
};

}  // namespace

Result<std::unique_ptr<WireTransport>> make_verilator_asic_transport() {
    auto t = std::make_unique<VerilatorAsicTransport>();
    PENZAI_TRY_STATUS(t->reset());
    return std::unique_ptr<WireTransport>(std::move(t));
}

#else

Result<std::unique_ptr<WireTransport>> make_verilator_asic_transport() {
    return Error{ErrorCode::Unsupported, "built without PENZAI_WITH_VERILATOR"};
}

#endif  // defined(PENZAI_WITH_VERILATOR)

}  // namespace penzai
