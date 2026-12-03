// SPDX-License-Identifier: Apache-2.0
#include "penzai/device.hpp"

#include <array>
#include <deque>
#include <vector>

namespace penzai {

namespace {

// Bit-exact software emulation of the Profile-2 Rev 2 GF180 ASIC wire protocol & math.
class CpuRefTransport final : public WireTransport {
public:
    CpuRefTransport() { (void)reset(); }

    Status reset() override {
        sram_.fill(0u);
        rx_queue_.clear();
        state_ = State::Header;
        hdr_words_.clear();
        write_words_.clear();
        desc_words_.clear();
        fault_locked_ = false;
        compute_faulted_ = false;
        last_valid_ = false;
        active_wbank_ = 0u;
        last_done_status_ = kStatusDone;
        cycles_total_ = 0u;
        cycles_compute_ = 0u;
        cycles_wait_ = 0u;
        sram_ops_ = 0u;
        return Ok{};
    }

    Status send_words(std::span<const uint32_t> words) override {
        for (uint32_t w : words) {
            if (fault_locked_) continue;
            process_word(w);
        }
        return Ok{};
    }

    Status recv_bytes(std::span<uint8_t> out) override {
        if (rx_queue_.size() < out.size()) {
            return make_error(ErrorCode::Timeout, "CpuRefTransport: insufficient response bytes queued");
        }
        for (size_t i = 0; i < out.size(); ++i) {
            out[i] = rx_queue_.front();
            rx_queue_.pop_front();
        }
        return Ok{};
    }

private:
    enum class State { Header, WriteData, RunDesc };

    void push_status(uint8_t code) {
        const std::array<uint8_t, 1> b = {code};
        const uint32_t c = crc32c(b);
        rx_queue_.push_back(code);
        for (uint32_t i = 0; i < 4u; ++i) rx_queue_.push_back(static_cast<uint8_t>((c >> (8u * i)) & 0xFFu));
    }

    void push_data(std::span<const uint8_t> data) {
        for (uint8_t b : data) rx_queue_.push_back(b);
        const uint32_t c = crc32c(data);
        for (uint32_t i = 0; i < 4u; ++i) rx_queue_.push_back(static_cast<uint8_t>((c >> (8u * i)) & 0xFFu));
    }

    void process_word(uint32_t w) {
        if (state_ == State::Header) {
            hdr_words_.push_back(w);
            if (hdr_words_.size() < 4u) return;
            const std::array<uint32_t, 3> h = {hdr_words_[0], hdr_words_[1], hdr_words_[2]};
            const uint32_t got_crc = hdr_words_[3];
            hdr_words_.clear();
            if (got_crc != crc32c_words(h)) {
                push_status(kStatusBadCrc);
                fault_locked_ = true;
                return;
            }
            handle_header(h[0], h[1], h[2]);
            return;
        }
        if (state_ == State::WriteData) {
            write_words_.push_back(w);
            const size_t need = (cur_len_ / 4u) + 1u;
            if (write_words_.size() < need) return;
            const std::span<const uint32_t> body(write_words_.data(), cur_len_ / 4u);
            const uint32_t got_crc = write_words_.back();
            if (got_crc != crc32c_words(body)) {
                write_words_.clear();
                state_ = State::Header;
                push_status(kStatusBadCrc);
                fault_locked_ = true;
                return;
            }
            for (size_t i = 0; i < body.size(); ++i) {
                write_u32_le(sram_, cur_addr_ + i * 4u, body[i]);
            }
            write_words_.clear();
            state_ = State::Header;
            push_status(kStatusDone);
            return;
        }
        if (state_ == State::RunDesc) {
            desc_words_.push_back(w);
            if (desc_words_.size() < 9u) return;
            const std::span<const uint32_t> dw(desc_words_.data(), 8u);
            const uint32_t got_crc = desc_words_[8];
            if (got_crc != crc32c_words(dw)) {
                desc_words_.clear();
                state_ = State::Header;
                push_status(kStatusBadCrc);
                fault_locked_ = true;
                return;
            }
            handle_run_desc(dw);
            desc_words_.clear();
            state_ = State::Header;
        }
    }

    void handle_header(uint32_t cmd, uint32_t addr, uint32_t len) {
        const uint8_t magic = static_cast<uint8_t>((cmd >> 24u) & 0xFFu);
        const uint8_t ver = static_cast<uint8_t>((cmd >> 16u) & 0xFFu);
        const uint8_t op = static_cast<uint8_t>((cmd >> 8u) & 0xFFu);
        const uint8_t flags = static_cast<uint8_t>(cmd & 0xFFu);
        if (magic != kProtoMagic || ver != kProtoVersion || flags != 0u || op > kOpWait) {
            push_status(kStatusBadHeader);
            return;
        }
        if (op == kOpInfo) {
            if (addr != 0u || len != 0u) { push_status(kStatusBadArgument); return; }
            push_status(kStatusAccept);
            std::array<uint8_t, 32> info{};
            write_u32_le(info, 0u, kProfile2Capacity);
            write_u32_le(info, 4u, kProfile2MaxTransfer);
            write_u32_le(info, 8u, kProfile2Rev3Capabilities);
            write_u32_le(info, 12u, 8u);
            write_u32_le(info, 16u, kProfile2Layout);
            write_u32_le(info, 20u, kProfile2Rev3MaxDims);
            write_u32_le(info, 24u, kProfile2Lanes);
            write_u32_le(info, 28u, kProfile2Rev3);
            push_data(info);
            return;
        }
        if (op == kOpStats) {
            if (addr != 0u || len != 0u) { push_status(kStatusBadArgument); return; }
            push_status(kStatusAccept);
            std::array<uint8_t, 20> st{};
            const uint32_t w0 =
                (last_valid_ ? 2u : 0u) |
                (static_cast<uint32_t>(active_wbank_) << 2u) |
                (static_cast<uint32_t>(last_done_status_) << 3u);
            write_u32_le(st, 0u, w0);
            write_u32_le(st, 4u, cycles_total_);
            write_u32_le(st, 8u, cycles_compute_);
            write_u32_le(st, 12u, cycles_wait_);
            write_u32_le(st, 16u, sram_ops_);
            push_data(st);
            return;
        }
        if (op == kOpWait) {
            if (addr != 0u || len != 0u) { push_status(kStatusBadArgument); return; }
            push_status(kStatusAccept);
            push_status(last_done_status_);
            if (last_done_status_ == kStatusComputeFault) fault_locked_ = true;
            return;
        }
        if (op == kOpRun) {
            if (addr != 0u || len != 32u) { push_status(kStatusBadArgument); return; }
            if (compute_faulted_) { push_status(kStatusComputeFault); fault_locked_ = true; return; }
            push_status(kStatusAccept);
            state_ = State::RunDesc;
            return;
        }
        // READ / WRITE
        if ((addr % 4u) != 0u || (len % 4u) != 0u || len == 0u || len > kProfile2MaxTransfer) {
            push_status(kStatusBadArgument);
            return;
        }
        if (addr >= kProfile2Capacity || len > kProfile2Capacity - addr) {
            push_status(kStatusOutOfRange);
            return;
        }
        if (compute_faulted_) { push_status(kStatusComputeFault); fault_locked_ = true; return; }
        push_status(kStatusAccept);
        if (op == kOpRead) {
            push_data(std::span<const uint8_t>(sram_.data() + addr, len));
        } else {
            cur_addr_ = addr;
            cur_len_ = len;
            write_words_.clear();
            state_ = State::WriteData;
        }
    }

    void handle_run_desc(std::span<const uint32_t> dw) {
        for (size_t i = 2u; i < 8u; ++i) {
            if (dw[i] != 0u) { push_status(kStatusBadArgument); return; }
        }
        const uint32_t ctrl = dw[0];
        const uint32_t dims = dw[1];
        if ((ctrl & 0xFFu) != kMatmulOpBlockScaleFp32 || (ctrl & ~0x3FFFFu) != 0u) {
            push_status(kStatusBadArgument);
            return;
        }
        const TileDesc d{
            .m = static_cast<uint8_t>(dims & 0xFFu),
            .n = static_cast<uint8_t>((dims >> 8u) & 0xFFu),
            .k = static_cast<uint16_t>((dims >> 16u) & 0xFFFFu),
            .first = ((ctrl >> 8u) & 1u) != 0u,
            .wformat = static_cast<WeightFormat>((ctrl >> 9u) & 7u),
            .wscale_group = static_cast<ScaleGroup>((ctrl >> 12u) & 3u),
            .wbank = static_cast<uint8_t>((ctrl >> 14u) & 1u),
            .act_mode = static_cast<ActMode>((ctrl >> 15u) & 3u),
            .requant_to_bank2 = ((ctrl >> 17u) & 1u) != 0u,
        };
        if (!d.valid()) { push_status(kStatusBadArgument); return; }

        active_wbank_ = d.wbank;
        // Launch accepted immediately (non-blocking RUN semantics)
        push_status(kStatusDone);

        // Execute bit-exact tile math into Bank 3
        const uint32_t wbase = (d.wbank != 0u) ? kBank1Base : kBank0Base;
        auto w_res = unpack_weights_tile(
            std::span<const uint8_t>(sram_.data() + wbase, 4096u), d.n, d.k, d.wformat);
        if (!w_res.ok()) {
            last_done_status_ = kStatusComputeFault;
            compute_faulted_ = true;
            last_valid_ = true;
            return;
        }
        const auto& w = w_res.value();
        const uint32_t num_blocks = d.k / 32u;
        std::vector<uint32_t> results(static_cast<size_t>(d.m) * d.n, 0u);
        bool fault = false;

        for (uint32_t row = 0; row < d.m && !fault; ++row) {
            for (uint32_t col = 0; col < d.n && !fault; ++col) {
                uint32_t acc = 0u;
                if (!d.first) {
                    acc = read_u32_le(sram_, kYBase + (static_cast<size_t>(row) * d.n + col) * 4u);
                    if (((acc >> 23u) & 0xFFu) == 0xFFu) {
                        fault = true;
                        break;
                    }
                }
                for (uint32_t b = 0; b < num_blocks; ++b) {
                    int32_t dot = 0;
                    for (uint32_t j = 0; j < 32u; ++j) {
                        const uint32_t kk = b * 32u + j;
                        const int8_t xv = static_cast<int8_t>(sram_[kXBase + row * d.k + kk]);
                        const int8_t wv = w[static_cast<size_t>(kk) * d.n + col];
                        dot += static_cast<int32_t>(xv) * static_cast<int32_t>(wv);
                    }
                    const uint16_t sx = read_u16_le(sram_, kSxBase + (row * num_blocks + b) * 2u);
                    const uint32_t gw =
                        (d.wscale_group == ScaleGroup::K32) ? b :
                        (d.wscale_group == ScaleGroup::K64) ? (b >> 1u) : (b >> 2u);
                    const uint16_t sw = read_u16_le(sram_, kSwBase + (gw * d.n + col) * 2u);
                    uint32_t term = 0u;
                    if (!scale_dot_to_fp32_bits(dot, sx, sw, term)) {
                        fault = true;
                        break;
                    }
                    acc = penzai_fadd_bits(acc, term);
                }
                results[static_cast<size_t>(row) * d.n + col] = apply_act_bits(acc, d.act_mode);
            }
        }

        last_valid_ = true;
        if (fault) {
            last_done_status_ = kStatusComputeFault;
            compute_faulted_ = true;
            return;
        }
        for (size_t i = 0; i < results.size(); ++i) {
            write_u32_le(sram_, kYBase + i * 4u, results[i]);
        }
        if (d.requant_to_bank2) {
            const uint32_t out_blocks = static_cast<uint32_t>(d.n) / 32u;
            uint32_t sx_idx = 0u;
            for (uint32_t row = 0; row < d.m; ++row) {
                for (uint32_t b = 0; b < out_blocks; ++b) {
                    const size_t y_off = static_cast<size_t>(row) * d.n + static_cast<size_t>(b) * 32u;
                    uint16_t sx_bits = 0u;
                    std::array<int8_t, 32> q8{};
                    requant_k32_block(std::span<const uint32_t, 32>(results.data() + y_off, 32u), sx_bits, q8);
                    write_u16_le(sram_, kSxBase + static_cast<size_t>(sx_idx) * 2u, sx_bits);
                    const size_t x_off = kXBase + static_cast<size_t>(row) * d.n + static_cast<size_t>(b) * 32u;
                    for (size_t j = 0; j < 32u; ++j) {
                        sram_[x_off + j] = static_cast<uint8_t>(q8[j]);
                    }
                    ++sx_idx;
                }
            }
        }
        const uint32_t panels = (static_cast<uint32_t>(d.n) + 15u) / 16u;
        const uint32_t slices_per_k =
            (d.wformat == WeightFormat::Q4_0) ? 2u :
            (d.wformat == WeightFormat::Q8_0) ? 4u : 1u;
        cycles_compute_ = panels * d.m * num_blocks * (32u * slices_per_k + 16u);
        cycles_wait_ = panels * d.m * num_blocks * 40u;
        cycles_total_ = cycles_compute_ + cycles_wait_;
        sram_ops_ = panels * d.m * num_blocks * 32u;
        last_done_status_ = kStatusDone;
    }

    std::array<uint8_t, kProfile2Capacity> sram_{};
    std::deque<uint8_t> rx_queue_;
    State state_ = State::Header;
    std::vector<uint32_t> hdr_words_;
    std::vector<uint32_t> write_words_;
    std::vector<uint32_t> desc_words_;
    uint32_t cur_addr_ = 0u;
    uint32_t cur_len_ = 0u;
    bool fault_locked_ = false;
    bool compute_faulted_ = false;
    bool last_valid_ = false;
    uint8_t active_wbank_ = 0u;
    uint8_t last_done_status_ = kStatusDone;
    uint32_t cycles_total_ = 0u;
    uint32_t cycles_compute_ = 0u;
    uint32_t cycles_wait_ = 0u;
    uint32_t sram_ops_ = 0u;
};

}  // namespace

std::unique_ptr<WireTransport> make_cpu_ref_transport() {
    return std::make_unique<CpuRefTransport>();
}

}  // namespace penzai
