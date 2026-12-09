// SPDX-License-Identifier: Apache-2.0
// Verilator co-sim of the software and FIFO interface, bypassing the physical link:
//   C++20 Kr260AsicTransport -> AXI4-Lite -> fpga/bridge/axi_asic_bridge.sv
//                            -> GF180 Profile-2 fp32_matmul_endpoint.sv
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

#include "penzai/device.hpp"
#include "penzai/packing.hpp"
#include "penzai/types.hpp"
#include "penzai/xrt_mmio.hpp"
#include "test_harness.hpp"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wshadow"
#pragma GCC diagnostic ignored "-Wpedantic"
#include "Vasic_bridge_cosim_top.h"
#include "Vasic_bridge_cosim_top___024root.h"
#include "verilated.h"
#pragma GCC diagnostic pop

using namespace penzai;

namespace {

// Drives genuine AXI4-Lite transactions into axi_asic_bridge.sv while checking
// MAX_ACTIVE_BANKS <= 1 inside the downstream GF180 Profile-2 Rev 2 ASIC on every clock.
class VerilatorAxiLiteWindow final : public RegWindow {
public:
    explicit VerilatorAxiLiteWindow(bool* final_request = nullptr)
        : ctx_(std::make_unique<VerilatedContext>()),
          dut_(std::make_unique<Vasic_bridge_cosim_top>(ctx_.get())),
          final_request_(final_request) {
        dut_->aclk = 0;
        dut_->aresetn = 0;
        dut_->link_available = 1;
        dut_->s_axi_awaddr = 0;
        dut_->s_axi_awvalid = 0;
        dut_->s_axi_wdata = 0;
        dut_->s_axi_wstrb = 0xF;
        dut_->s_axi_wvalid = 0;
        dut_->s_axi_bready = 1;
        dut_->s_axi_araddr = 0;
        dut_->s_axi_arvalid = 0;
        dut_->s_axi_rready = 1;
        for (int i = 0; i < 6; ++i) tick();
        dut_->aresetn = 1;
        for (int i = 0; i < 16; ++i) tick();
    }

    ~VerilatorAxiLiteWindow() override {
        if (final_request_ != nullptr) *final_request_ = dut_->if_enable_req != 0U;
        dut_->final();
    }

    void set_link(bool available) {
        dut_->link_available = available;
        for (int i = 0; i < 16; ++i) tick();
    }

    [[nodiscard]] uint32_t read32(uint32_t byte_offset) const noexcept override {
        auto* self = const_cast<VerilatorAxiLiteWindow*>(this);
        self->dut_->s_axi_araddr = static_cast<uint8_t>(byte_offset & 0xFFU);
        self->dut_->s_axi_arvalid = 1;
        self->dut_->s_axi_rready = 1;
        self->dut_->eval();
        while (!self->dut_->s_axi_arready) self->tick();
        self->tick();
        self->dut_->s_axi_arvalid = 0;
        while (!self->dut_->s_axi_rvalid) self->tick();
        const uint32_t val = self->dut_->s_axi_rdata;
        if (byte_offset == 0x08U) CHECK_EQ(val & (1U << 2), 0U);  // Polling-only STATUS.
        self->tick();
        return val;
    }

    void write32(uint32_t byte_offset, uint32_t value) noexcept override {
        CHECK_EQ(write_strobed(byte_offset, value, 0xFU), 0U);
    }

    uint8_t write_strobed(uint32_t byte_offset, uint32_t value, uint8_t strobes) noexcept {
        dut_->s_axi_awaddr = static_cast<uint8_t>(byte_offset & 0xFFU);
        dut_->s_axi_awvalid = 1;
        dut_->s_axi_wdata = value;
        dut_->s_axi_wstrb = strobes;
        dut_->s_axi_wvalid = 1;
        dut_->s_axi_bready = 1;
        dut_->eval();
        while (!dut_->s_axi_awready || !dut_->s_axi_wready) tick();
        tick();
        dut_->s_axi_awvalid = 0;
        dut_->s_axi_wvalid = 0;
        while (!dut_->s_axi_bvalid) tick();
        const uint8_t resp = dut_->s_axi_bresp;
        tick();
        return resp;
    }

    [[nodiscard]] uint32_t max_active_banks() const noexcept { return max_active_banks_; }

private:
    void tick() noexcept {
        dut_->aclk = 0;
        dut_->eval();
        dut_->aclk = 1;
        dut_->eval();

        const uint8_t grants = static_cast<uint8_t>(
            dut_->rootp->asic_bridge_cosim_top__DOT__u_asic__DOT__mem_valid &
            dut_->rootp->asic_bridge_cosim_top__DOT__u_asic__DOT__mem_ready);
        const uint32_t active = static_cast<uint32_t>(std::popcount(grants));
        if (active > max_active_banks_) max_active_banks_ = active;

        dut_->aclk = 0;
        dut_->eval();
    }

    std::unique_ptr<VerilatedContext> ctx_;
    std::unique_ptr<Vasic_bridge_cosim_top> dut_;
    bool* final_request_;
    uint32_t max_active_banks_ = 0;
};

TEST(bridge_starts_disarmed_and_latches_off_on_link_loss) {
    bool final_request = true;
    {
        auto owned = std::make_unique<VerilatorAxiLiteWindow>(&final_request);
        auto* win = owned.get();
        CHECK_EQ(win->read32(0x08U), 0x80U);
        CHECK_EQ(win->write_strobed(0x04U, 3U, 0xEU), 2U);  // low byte not selected
        CHECK_EQ(win->write_strobed(0x0CU, 0U, 0xFU), 2U);  // offline TX
        auto tr = make_kr260_asic_transport_with_window(std::move(owned));
        CHECK(tr.ok());
        if (!tr) return;
        AsicClient client(std::move(*tr));
        CHECK_EQ(win->read32(0x08U), 0x80U);  // probing leaves the socket off
        CHECK(client.reset().ok());
        CHECK_EQ(win->read32(0x08U), 0x004000C9U);
        CHECK_EQ(win->write_strobed(0x0CU, 0U, 0x7U), 2U);  // incomplete word
        CHECK(client.info().ok());

        // Leave a response queued and lose the link. Power returning alone
        // must not re-enable the socket or replay any stale data.
        const std::array<uint32_t, 4> bad_header{};
        CHECK(client.transport().send_words(bad_header).ok());
        for (int i = 0; i < 32; ++i) (void)win->read32(0x08U);
        CHECK((win->read32(0x08U) & 2U) != 0U);
        win->set_link(false);
        win->set_link(true);
        CHECK_EQ(win->read32(0x08U), 0x80U);
        CHECK(!client.info().ok());
        CHECK(client.reset().ok());
        CHECK_EQ(win->read32(0x08U), 0x004000C9U);
        CHECK(client.info().ok());
        CHECK(client.transport().finish().ok());
        CHECK_EQ(win->read32(0x08U), 0x80U);
        CHECK(client.reset().ok());
        CHECK(client.info().ok());
        win->set_link(false);
        win->set_link(true);
        CHECK(!client.transport().finish().ok());
        CHECK_EQ(win->read32(0x08U), 0x80U);
    }
    CHECK(!final_request);
}

TEST(kr260_axi_bridge_to_gf180_asic_end_to_end) {
    auto win_owned = std::make_unique<VerilatorAxiLiteWindow>();
    const auto* win_ptr = win_owned.get();

    auto tr = make_kr260_asic_transport_with_window(std::move(win_owned));
    CHECK(tr.ok());
    if (!tr) return;

    AsicClient bridge_client(std::move(*tr));
    // Verify immediate back-to-back reset() -> info() with zero artificial harness delay.
    for (int iter = 0; iter < 3; ++iter) {
        CHECK(bridge_client.reset().ok());
        auto info_check = bridge_client.info();
        CHECK(info_check.ok());
        if (info_check) {
            CHECK_EQ(info_check->capacity_bytes, kProfile2Capacity);
            CHECK_EQ(info_check->max_transfer_bytes, kProfile2MaxTransfer);
            CHECK_EQ(info_check->lanes, kProfile2Lanes);
            CHECK(info_check->revision == kProfile2Rev || info_check->revision == kProfile2Rev3);
        }
    }
    auto info = bridge_client.info();
    CHECK(info.ok());

    // 2. Full 4 KiB SRAM burst round-trip through TX/RX FIFOs
    std::vector<uint8_t> burst(kProfile2MaxTransfer);
    for (size_t i = 0; i < burst.size(); ++i) burst[i] = static_cast<uint8_t>((i * 53 + 17) & 0xFFU);
    CHECK(bridge_client.write_sram(kBank0Base, burst).ok());
    auto back = bridge_client.read_sram(kBank0Base, kProfile2MaxTransfer);
    CHECK(back.ok());
    if (back) CHECK(*back == burst);

    // 3. Multi-tile Q4_0 projection with ping-pong overlap: bit-exact parity vs CpuRef!
    constexpr uint32_t m = 2, n = 32, k = 128;
    std::vector<int8_t> w(n * k);
    std::vector<uint16_t> sw(n * (k / 32), f32_to_f16_bits(0.125f));
    std::vector<float> x(m * k);
    for (size_t i = 0; i < w.size(); ++i) w[i] = static_cast<int8_t>((static_cast<int>(i) % 16) - 8);
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::cos(static_cast<float>(i) * 0.09f);

    auto proj = pack_dense_projection(w, sw, n, k, WeightFormat::Q4_0, ScaleGroup::K32);
    auto qacts = quantize_activations_k32(x, m, k);
    CHECK(proj.ok() && qacts.ok());
    if (!proj || !qacts) return;

    AsicClient ref_client(make_cpu_ref_transport());
    CHECK(ref_client.reset().ok());
    std::vector<float> ref_out(m * n, 0.0f), hw_out(m * n, 0.0f);
    CHECK(AsicTiler(ref_client, true).execute_projection(*proj, *qacts, ref_out).ok());
    auto hw_m = AsicTiler(bridge_client, true).execute_projection(*proj, *qacts, hw_out);
    CHECK(hw_m.ok());

    size_t mismatches = 0;
    for (size_t i = 0; i < ref_out.size(); ++i) {
        if (f32_to_bits(ref_out[i]) != f32_to_bits(hw_out[i])) ++mismatches;
    }
    CHECK_EQ(mismatches, 0u);
    CHECK(win_ptr->max_active_banks() <= 1u);
    CHECK(bridge_client.transport().total_cycles() > 0ULL);

    // 4. If Rev 3 silicon is attached, verify K=192 + on-chip SiLU through the full AXI bridge!
    if (info && info->revision >= kProfile2Rev3) {
        constexpr uint32_t m3 = 4, n3 = 32, k3 = 192;
        std::vector<int8_t> w3(n3 * k3);
        for (size_t i = 0; i < w3.size(); ++i) w3[i] = ((i % 2u) == 0u) ? int8_t{1} : int8_t{-1};
        std::vector<uint16_t> sw3(n3 * (k3 / 64u), f32_to_f16_bits(0.25f));
        std::vector<float> x3(m3 * k3);
        for (size_t i = 0; i < x3.size(); ++i) x3[i] = std::sin(static_cast<float>(i) * 0.07f);

        auto proj3 = pack_dense_projection(w3, sw3, n3, k3, WeightFormat::Q2_0, ScaleGroup::K64, 192u);
        auto qacts3 = quantize_activations_k32(x3, m3, k3);
        CHECK(proj3.ok() && qacts3.ok());
        if (proj3 && qacts3) {
            std::vector<float> ref3(m3 * n3, 0.0f), hw3(m3 * n3, 0.0f);
            CHECK(AsicTiler(ref_client, true, false).execute_projection(*proj3, *qacts3, ref3, ActMode::Silu).ok());
            CHECK(AsicTiler(bridge_client, true, false).execute_projection(*proj3, *qacts3, hw3, ActMode::Silu).ok());
            size_t mis3 = 0;
            for (size_t i = 0; i < ref3.size(); ++i) {
                if (f32_to_bits(ref3[i]) != f32_to_bits(hw3[i])) ++mis3;
            }
            CHECK_EQ(mis3, 0u);
        }
        CHECK(win_ptr->max_active_banks() <= 1u);
    }

    std::printf("    [AXI4-Lite -> axi_asic_bridge.sv -> GF180 Rev %u RTL] 4 KiB burst + Q4_0 + Rev3 BIT-EXACT  cycles=%llu  max_banks=%u\n",
                info ? info->revision : 0u,
                static_cast<unsigned long long>(bridge_client.transport().total_cycles()),
                win_ptr->max_active_banks());
}

}  // namespace

PENZAI_TEST_MAIN("test_asic_bridge_cosim")
