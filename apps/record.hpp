// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "penzai/device.hpp"

#include <bit>
#include <string_view>
#include <utility>

namespace penzai {

inline Result<std::unique_ptr<WireTransport>> open_transport(
        std::string_view backend, [[maybe_unused]] uint64_t mmio_base = 0xA0010000ULL) {
    if (backend == "cpu-ref") return make_cpu_ref_transport();
    if (backend == "asic-sim") return make_verilator_asic_transport();
#if defined(__linux__) && defined(__aarch64__)
    if (backend == "asic") return make_kr260_asic_transport(mmio_base);
#endif
    return Error{ErrorCode::DeviceUnavailable, "unsupported ASIC backend on this host"};
}

// Observe actual V3 traffic. Keep just the counts unless recording was requested.
class RecordingTransport final : public WireTransport {
public:
    RecordingTransport(std::unique_ptr<WireTransport> inner, bool capture)
        : inner_(std::move(inner)), capture_(capture) {}

    uint64_t sent = 0, received = 0;
    std::vector<uint8_t> tx, rx;

    void clear() {
        sent = received = 0;
        tx.clear();
        rx.clear();
    }

    Status send_words(std::span<const uint32_t> words) override {
        PENZAI_TRY_STATUS(inner_->send_words(words));
        sent += words.size_bytes();
        if (capture_) {
            static_assert(std::endian::native == std::endian::little);
            const auto* bytes = reinterpret_cast<const uint8_t*>(words.data());
            tx.insert(tx.end(), bytes, bytes + words.size_bytes());
        }
        return Ok{};
    }

    Status recv_bytes(std::span<uint8_t> out) override {
        PENZAI_TRY_STATUS(inner_->recv_bytes(out));
        received += out.size();
        if (capture_) rx.insert(rx.end(), out.begin(), out.end());
        return Ok{};
    }

    Status reset() override { return inner_->reset(); }
    Status finish() override { return inner_->finish(); }
    uint64_t total_cycles() const noexcept override { return inner_->total_cycles(); }
    uint32_t max_active_banks() const noexcept override { return inner_->max_active_banks(); }

private:
    std::unique_ptr<WireTransport> inner_;
    bool capture_;
};

}  // namespace penzai
