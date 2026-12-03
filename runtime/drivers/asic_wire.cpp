// SPDX-License-Identifier: Apache-2.0
#include "penzai/device.hpp"

#include <array>
#include <string>

namespace penzai {

namespace {

Error status_to_error(uint8_t code, const char* context) {
    switch (code) {
        case kStatusBadHeader: return make_error(ErrorCode::BadHeader, std::string(context) + ": BAD_HEADER");
        case kStatusBadArgument: return make_error(ErrorCode::InvalidArgument, std::string(context) + ": BAD_ARGUMENT");
        case kStatusOutOfRange: return make_error(ErrorCode::OutOfRange, std::string(context) + ": OUT_OF_RANGE");
        case kStatusBadCrc: return make_error(ErrorCode::BadCrc, std::string(context) + ": BAD_CRC");
        case kStatusComputeFault: return make_error(ErrorCode::ComputeFault, std::string(context) + ": COMPUTE_FAULT");
        case kStatusBusy: return make_error(ErrorCode::Busy, std::string(context) + ": BUSY");
        default: return make_error(ErrorCode::IoError, std::string(context) + ": unknown status");
    }
}

}  // namespace

AsicClient::AsicClient(std::unique_ptr<WireTransport> transport)
    : transport_(std::move(transport)) {}

Status AsicClient::reset() {
    return transport_->reset();
}

Status AsicClient::send_header(uint8_t opcode, uint32_t addr, uint32_t length) {
    const uint32_t cmd =
        (static_cast<uint32_t>(kProtoMagic) << 24u) |
        (static_cast<uint32_t>(kProtoVersion) << 16u) |
        (static_cast<uint32_t>(opcode) << 8u);
    const std::array<uint32_t, 3> body = {cmd, addr, length};
    const std::array<uint32_t, 4> hdr = {body[0], body[1], body[2], crc32c_words(body)};
    return transport_->send_words(hdr);
}

Result<uint8_t> AsicClient::recv_status() {
    std::array<uint8_t, 5> frame{};
    PENZAI_TRY_VOID(transport_->recv_bytes(frame));
    const uint32_t expected_crc = crc32c(std::span<const uint8_t>(frame.data(), 1u));
    const uint32_t got_crc = read_u32_le(frame, 1u);
    if (got_crc != expected_crc) {
        return make_error(ErrorCode::BadCrc, "Status frame CRC-32C mismatch");
    }
    return frame[0];
}

Result<std::vector<uint8_t>> AsicClient::recv_data_frame(uint32_t payload_bytes) {
    std::vector<uint8_t> frame(static_cast<size_t>(payload_bytes) + 4u);
    PENZAI_TRY_VOID(transport_->recv_bytes(frame));
    const std::span<const uint8_t> payload(frame.data(), payload_bytes);
    const uint32_t expected_crc = crc32c(payload);
    const uint32_t got_crc = read_u32_le(frame, payload_bytes);
    if (got_crc != expected_crc) {
        return make_error(ErrorCode::BadCrc, "Data frame CRC-32C mismatch");
    }
    frame.resize(payload_bytes);
    return frame;
}

Result<DeviceInfo> AsicClient::info() {
    PENZAI_TRY_VOID(send_header(kOpInfo, 0u, 0u));
    PENZAI_TRY_ASSIGN(const uint8_t st, recv_status());
    if (st != kStatusAccept) return status_to_error(st, "INFO");
    PENZAI_TRY_ASSIGN(const auto payload, recv_data_frame(32u));
    return DeviceInfo{
        .capacity_bytes = read_u32_le(payload, 0u),
        .max_transfer_bytes = read_u32_le(payload, 4u),
        .capabilities = read_u32_le(payload, 8u),
        .descriptor_words = read_u32_le(payload, 12u),
        .layout_profile = read_u32_le(payload, 16u),
        .max_dims = read_u32_le(payload, 20u),
        .lanes = read_u32_le(payload, 24u),
        .revision = read_u32_le(payload, 28u),
    };
}

Result<AsicStats> AsicClient::stats() {
    PENZAI_TRY_VOID(send_header(kOpStats, 0u, 0u));
    PENZAI_TRY_ASSIGN(const uint8_t st, recv_status());
    if (st != kStatusAccept) return status_to_error(st, "STATS");
    PENZAI_TRY_ASSIGN(const auto payload, recv_data_frame(20u));
    const uint32_t w0 = read_u32_le(payload, 0u);
    return AsicStats{
        .busy = (w0 & 1u) != 0u,
        .last_valid = ((w0 >> 1u) & 1u) != 0u,
        .active_wbank = static_cast<uint8_t>((w0 >> 2u) & 1u),
        .last_done_status = static_cast<uint8_t>((w0 >> 3u) & 0xFFu),
        .cycles_total = read_u32_le(payload, 4u),
        .cycles_compute = read_u32_le(payload, 8u),
        .cycles_wait = read_u32_le(payload, 12u),
        .sram_ops = read_u32_le(payload, 16u),
    };
}

Status AsicClient::write_sram(uint32_t addr, std::span<const uint8_t> data) {
    if ((addr % 4u) != 0u || data.empty()) {
        return make_error(ErrorCode::InvalidArgument, "write_sram requires 4B-aligned addr and non-empty data");
    }
    const size_t padded_len = (data.size() + 3u) & ~size_t{3u};
    if (addr + padded_len > kProfile2Capacity) {
        return make_error(ErrorCode::OutOfRange, "write_sram exceeds 16 KiB scratchpad");
    }

    size_t off = 0u;
    std::vector<uint32_t> words;
    while (off < padded_len) {
        const uint32_t chunk = static_cast<uint32_t>(
            std::min<size_t>(kProfile2MaxTransfer, padded_len - off));
        PENZAI_TRY_VOID(send_header(kOpWrite, addr + static_cast<uint32_t>(off), chunk));
        PENZAI_TRY_ASSIGN(const uint8_t st_acc, recv_status());
        if (st_acc != kStatusAccept) return status_to_error(st_acc, "WRITE header");

        const size_t nwords = chunk / 4u;
        words.resize(nwords + 1u);
        for (size_t i = 0; i < nwords; ++i) {
            uint32_t w = 0u;
            for (size_t b = 0; b < 4u; ++b) {
                const size_t idx = off + i * 4u + b;
                const uint8_t v = (idx < data.size()) ? data[idx] : 0u;
                w |= static_cast<uint32_t>(v) << (8u * b);
            }
            words[i] = w;
        }
        words[nwords] = crc32c_words(std::span<const uint32_t>(words.data(), nwords));
        PENZAI_TRY_VOID(transport_->send_words(words));

        PENZAI_TRY_ASSIGN(const uint8_t st_done, recv_status());
        if (st_done != kStatusDone) return status_to_error(st_done, "WRITE commit");
        off += chunk;
    }
    return Ok{};
}

Result<std::vector<uint8_t>> AsicClient::read_sram(uint32_t addr, uint32_t length) {
    if ((addr % 4u) != 0u || length == 0u || (length % 4u) != 0u) {
        return make_error(ErrorCode::InvalidArgument, "read_sram requires 4B-aligned addr and length");
    }
    if (addr + length > kProfile2Capacity) {
        return make_error(ErrorCode::OutOfRange, "read_sram exceeds 16 KiB scratchpad");
    }

    std::vector<uint8_t> out;
    out.reserve(length);
    uint32_t off = 0u;
    while (off < length) {
        const uint32_t chunk = std::min<uint32_t>(kProfile2MaxTransfer, length - off);
        PENZAI_TRY_VOID(send_header(kOpRead, addr + off, chunk));
        PENZAI_TRY_ASSIGN(const uint8_t st_acc, recv_status());
        if (st_acc != kStatusAccept) return status_to_error(st_acc, "READ header");
        PENZAI_TRY_ASSIGN(const auto bytes, recv_data_frame(chunk));
        out.insert(out.end(), bytes.begin(), bytes.end());
        off += chunk;
    }
    return out;
}

Status AsicClient::launch_tile(const TileDesc& desc) {
    if (!desc.valid()) {
        return make_error(ErrorCode::InvalidArgument, "Invalid Profile-2 Rev 2 TileDesc");
    }
    PENZAI_TRY_VOID(send_header(kOpRun, 0u, 32u));
    PENZAI_TRY_ASSIGN(const uint8_t st_acc, recv_status());
    if (st_acc != kStatusAccept) return status_to_error(st_acc, "RUN header");

    const auto dwords = desc.encode_words();
    std::array<uint32_t, 9> body{};
    for (size_t i = 0; i < 8u; ++i) body[i] = dwords[i];
    body[8] = crc32c_words(dwords);
    PENZAI_TRY_VOID(transport_->send_words(body));

    PENZAI_TRY_ASSIGN(const uint8_t st_launch, recv_status());
    if (st_launch != kStatusDone) return status_to_error(st_launch, "RUN launch");
    return Ok{};
}

Status AsicClient::wait_done() {
    PENZAI_TRY_VOID(send_header(kOpWait, 0u, 0u));
    PENZAI_TRY_ASSIGN(const uint8_t st_acc, recv_status());
    if (st_acc != kStatusAccept) return status_to_error(st_acc, "WAIT header");
    PENZAI_TRY_ASSIGN(const uint8_t st_done, recv_status());
    if (st_done != kStatusDone) return status_to_error(st_done, "WAIT completion");
    return Ok{};
}

}  // namespace penzai
