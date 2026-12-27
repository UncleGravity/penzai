// SPDX-License-Identifier: Apache-2.0
#include "penzai/packing.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "penzai/bytes.hpp"

namespace penzai {

namespace {

constexpr size_t kRowsPerBlock = 16;
constexpr size_t kWeightPorts = 4;
constexpr size_t kRowsPerPort = 4;
constexpr size_t kQ1Group = 128;
constexpr size_t kQ2Group = 64;
constexpr size_t kQ8Subblocks = 4;
constexpr size_t kGgufBlockBytes = 18;  // 2B fp16 scale + 16B payload for both Q1_0 (g=128) & Q2_0 (g=64)
constexpr size_t kPortBeatBytes = 16;   // 4 lanes * 4B
constexpr size_t kQ1PortBlockBytes = (1 + kQ8Subblocks) * kPortBeatBytes;           // 80 B
constexpr size_t kQ1TotalBlockBytes = kWeightPorts * kQ1PortBlockBytes;             // 320 B
constexpr size_t kQ2PortBlockBytes = (1 + 2 * kQ8Subblocks) * kPortBeatBytes;       // 144 B
constexpr size_t kQ2TotalBlockBytes = kWeightPorts * kQ2PortBlockBytes;             // 576 B

inline size_t rowblocks_for(size_t rows) noexcept {
    return (rows + kRowsPerBlock - 1) / kRowsPerBlock;
}

inline size_t block_offset(EngineWeightFormat fmt, size_t rows, size_t k, size_t port, size_t rb, size_t q1) noexcept {
    const size_t q1_blocks = k / kQ1Group;
    const size_t per_port = (fmt == EngineWeightFormat::Q1_0) ? kQ1PortBlockBytes : kQ2PortBlockBytes;
    const size_t port_stride = rowblocks_for(rows) * q1_blocks * per_port;
    return port * port_stride + (rb * q1_blocks + q1) * per_port;
}

template <typename FetchRowFn>
Result<std::vector<uint8_t>> pack_four_port_generic(
    EngineWeightFormat fmt,
    uint32_t rows,
    uint32_t k,
    FetchRowFn&& fetch_row) {
    if (fmt != EngineWeightFormat::Q1_0 && fmt != EngineWeightFormat::Q2_0) {
        return Error{ErrorCode::InvalidArgument, "unsupported engine weight format"};
    }
    if (rows == 0 || k == 0 || (k % kQ1Group) != 0) {
        return Error{ErrorCode::InvalidArgument, "engine matrix shape requires rows>0 and k%128==0"};
    }
    const size_t out_bytes = packed_bytes(fmt, rows, k);
    std::vector<uint8_t> out(out_bytes, 0);
    const size_t q1_blocks = k / kQ1Group;
    const size_t rbs = rowblocks_for(rows);

    for (size_t port = 0; port < kWeightPorts; ++port) {
        for (size_t rb = 0; rb < rbs; ++rb) {
            const size_t row_start = rb * kRowsPerBlock + port * kRowsPerPort;
            const size_t row_count = (row_start < rows) ? std::min<size_t>(kRowsPerPort, rows - row_start) : 0;
            for (size_t q1 = 0; q1 < q1_blocks; ++q1) {
                const size_t base = block_offset(fmt, rows, k, port, rb, q1);
                for (size_t lane = 0; lane < row_count; ++lane) {
                    const size_t r = row_start + lane;
                    const std::span<const uint8_t> row_data = fetch_row(r);
                    if (fmt == EngineWeightFormat::Q1_0) {
                        const size_t src = q1 * kGgufBlockBytes;
                        // Beat 0: FP16 scale in low 16 bits of lane's 32-bit slot.
                        out[base + lane * 4 + 0] = row_data[src + 0];
                        out[base + lane * 4 + 1] = row_data[src + 1];
                        // Beats 1..4: four 32-bit sign words (128 sign bits total).
                        for (size_t sub = 0; sub < kQ8Subblocks; ++sub) {
                            const size_t dst = base + (1 + sub) * kPortBeatBytes + lane * 4;
                            std::memcpy(&out[dst], &row_data[src + 2 + sub * 4], 4);
                        }
                    } else {
                        // Q2_0 (group 64): two consecutive 18-byte GGUF blocks cover one 128-element Q1 block.
                        const size_t src0 = (q1 * 2) * kGgufBlockBytes;
                        const size_t src1 = src0 + kGgufBlockBytes;
                        out[base + lane * 4 + 0] = row_data[src0 + 0];
                        out[base + lane * 4 + 1] = row_data[src0 + 1];
                        out[base + lane * 4 + 2] = row_data[src1 + 0];
                        out[base + lane * 4 + 3] = row_data[src1 + 1];
                        for (size_t sub = 0; sub < kQ8Subblocks; ++sub) {
                            const size_t src_base = (sub < 2) ? src0 : src1;
                            const size_t src_sub = sub % 2;
                            for (size_t beat = 0; beat < 2; ++beat) {
                                const size_t dst = base + (1 + sub * 2 + beat) * kPortBeatBytes + lane * 4;
                                const size_t src = src_base + 2 + src_sub * 8 + beat * 4;
                                std::memcpy(&out[dst], &row_data[src], 4);
                            }
                        }
                    }
                }
            }
        }
    }
    return out;
}

float yarn_corr_dim(float n_dims, float orig_ctx, float rotations, float base) noexcept {
    constexpr float kPi = 3.14159265358979323846f;
    return (n_dims * std::log(orig_ctx / (rotations * 2.0f * kPi))) / (2.0f * std::log(base));
}

float yarn_ramp(float low, float high, uint32_t dim) noexcept {
    const float denom = std::max(0.001f, high - low);
    const float v = (static_cast<float>(dim / 2u) - low) / denom;
    return 1.0f - std::clamp(v, 0.0f, 1.0f);
}

uint32_t encode_program_word(uint8_t stage, uint16_t layer, uint16_t src_base, uint16_t dst_base) noexcept {
    return static_cast<uint32_t>(stage & 0x1Fu) |
           (static_cast<uint32_t>(layer & 0x3Fu) << 8u) |
           (static_cast<uint32_t>(src_base & 0x1FFu) << 14u) |
           (static_cast<uint32_t>(dst_base & 0x1FFu) << 23u);
}

}  // namespace

size_t packed_bytes(EngineWeightFormat fmt, uint32_t rows, uint32_t k) noexcept {
    const size_t per_block = (fmt == EngineWeightFormat::Q1_0) ? kQ1TotalBlockBytes : kQ2TotalBlockBytes;
    return rowblocks_for(rows) * (k / kQ1Group) * per_block;
}

Result<std::vector<uint8_t>> pack_matrix(
    EngineWeightFormat fmt,
    uint32_t rows,
    uint32_t k,
    std::span<const uint8_t> gguf_bytes) {
    const size_t src_group = (fmt == EngineWeightFormat::Q1_0) ? kQ1Group : kQ2Group;
    const size_t row_bytes = (k / src_group) * kGgufBlockBytes;
    if (gguf_bytes.size() != static_cast<size_t>(rows) * row_bytes) {
        return Error{ErrorCode::InvalidArgument, "GGUF matrix byte length mismatch"};
    }
    return pack_four_port_generic(fmt, rows, k, [&](size_t r) {
        return gguf_bytes.subspan(r * row_bytes, row_bytes);
    });
}

Result<std::vector<uint8_t>> pack_fused_qkv(
    EngineWeightFormat fmt,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t k,
    std::span<const uint8_t> q_bytes,
    std::span<const uint8_t> k_bytes,
    std::span<const uint8_t> v_bytes) {
    if (q_heads == 0 || kv_heads == 0 || head_dim == 0 || (q_heads % kv_heads) != 0 ||
        q_heads + 2ULL * kv_heads > UINT32_MAX / head_dim) {
        return Error{ErrorCode::InvalidArgument, "invalid GQA head counts"};
    }
    const size_t src_group = (fmt == EngineWeightFormat::Q1_0) ? kQ1Group : kQ2Group;
    const size_t row_bytes = (k / src_group) * kGgufBlockBytes;
    const uint32_t q_rows = q_heads * head_dim;
    const uint32_t kv_rows = kv_heads * head_dim;
    const uint32_t total_rows = q_rows + 2u * kv_rows;
    if (q_bytes.size() != q_rows * row_bytes ||
        k_bytes.size() != kv_rows * row_bytes ||
        v_bytes.size() != kv_rows * row_bytes) {
        return Error{ErrorCode::InvalidArgument, "fused QKV source byte length mismatch"};
    }
    const size_t q_group_rows = static_cast<size_t>(q_heads / kv_heads) * head_dim;
    const size_t group_rows = q_group_rows + 2u * head_dim;

    return pack_four_port_generic(fmt, total_rows, k, [&](size_t fused_row) {
        const size_t kv_h = fused_row / group_rows;
        const size_t local = fused_row % group_rows;
        if (local < q_group_rows) {
            return q_bytes.subspan((kv_h * q_group_rows + local) * row_bytes, row_bytes);
        }
        if (local < q_group_rows + head_dim) {
            return k_bytes.subspan((kv_h * head_dim + local - q_group_rows) * row_bytes, row_bytes);
        }
        return v_bytes.subspan((kv_h * head_dim + local - q_group_rows - head_dim) * row_bytes, row_bytes);
    });
}

Result<std::vector<uint8_t>> pack_fused_gate_up(
    EngineWeightFormat fmt,
    uint32_t ffn_dim,
    uint32_t k,
    std::span<const uint8_t> gate_bytes,
    std::span<const uint8_t> up_bytes) {
    const size_t src_group = (fmt == EngineWeightFormat::Q1_0) ? kQ1Group : kQ2Group;
    const size_t row_bytes = (k / src_group) * kGgufBlockBytes;
    if (ffn_dim > UINT32_MAX / 2u || gate_bytes.size() != ffn_dim * row_bytes ||
        up_bytes.size() != ffn_dim * row_bytes) {
        return Error{ErrorCode::InvalidArgument, "fused Gate/Up source byte length mismatch"};
    }
    return pack_four_port_generic(fmt, ffn_dim * 2u, k, [&](size_t fused_row) {
        const auto& src = ((fused_row & 1u) == 0u) ? gate_bytes : up_bytes;
        return src.subspan((fused_row / 2u) * row_bytes, row_bytes);
    });
}

std::vector<uint8_t> generate_rope_table(const EngineModelSpec& spec) {
    const size_t total_floats = static_cast<size_t>(spec.context_length) * spec.head_dim;
    std::vector<uint8_t> out(total_floats * sizeof(float), 0);

    const float n_dims = static_cast<float>(spec.head_dim);
    const float inv_n_dims = 1.0f / n_dims;
    const float freq_scale = 1.0f / spec.rope_scaling_factor;
    const float orig_ctx = static_cast<float>(spec.rope_original_context);
    const float corr_low = std::max(0.0f, std::floor(yarn_corr_dim(n_dims, orig_ctx, 32.0f, spec.rope_freq_base)));
    const float corr_high = std::min(n_dims - 1.0f, std::ceil(yarn_corr_dim(n_dims, orig_ctx, 1.0f, spec.rope_freq_base)));
    const float mscale = 1.0f + 0.1f * std::log(1.0f / freq_scale);

    const uint32_t pairs = spec.head_dim / 2u;
    for (uint32_t pos = 0; pos < spec.context_length; ++pos) {
        for (uint32_t pair = 0; pair < pairs; ++pair) {
            const uint32_t dim = 2u * pair;
            const float theta_extrap = static_cast<float>(pos) *
                std::pow(spec.rope_freq_base, -static_cast<float>(dim) * inv_n_dims);
            const float theta_interp = freq_scale * theta_extrap;
            const float ramp = yarn_ramp(corr_low, corr_high, dim);
            const float theta = theta_interp * (1.0f - ramp) + theta_extrap * ramp;
            const float c = std::cos(theta) * mscale;
            const float s = std::sin(theta) * mscale;

            const size_t elem = static_cast<size_t>(pos) * spec.head_dim + dim;
            write_u32_le(out, elem * 4u, f32_to_bits(c));
            write_u32_le(out, (elem + 1u) * 4u, f32_to_bits(s));
        }
    }
    return out;
}

std::vector<uint32_t> build_qwen3_program(const EngineModelSpec& spec) {
    // Stage codes match ENGINE_STAGE_* in fpga/rtl/engine/engine_defs.vh.
    constexpr uint8_t kEmbed = 0;
    constexpr uint8_t kAttnNorm = 1;
    constexpr uint8_t kQkvRope = 2;
    constexpr uint8_t kKvAppend = 4;
    constexpr uint8_t kAttention = 5;
    constexpr uint8_t kOResid = 6;
    constexpr uint8_t kFfnNorm = 8;
    constexpr uint8_t kGateUp = 9;
    constexpr uint8_t kDown = 11;
    constexpr uint8_t kFinalNorm = 13;
    constexpr uint8_t kLmHead = 14;

    std::vector<uint32_t> prog;
    prog.reserve(static_cast<size_t>(spec.layers) * 8u + 3u);
    prog.push_back(encode_program_word(kEmbed, 0, 0, 0));
    for (uint16_t l = 0; l < spec.layers; ++l) {
        prog.push_back(encode_program_word(kAttnNorm, l, 0, 0));
        prog.push_back(encode_program_word(kQkvRope, l, 0, 0));
        prog.push_back(encode_program_word(kKvAppend, l, 0, 0));
        prog.push_back(encode_program_word(kAttention, l, 0, 0));
        prog.push_back(encode_program_word(kOResid, l, 0, 0));
        prog.push_back(encode_program_word(kFfnNorm, l, 0, 0));
        prog.push_back(encode_program_word(kGateUp, l, 0, 128));
        prog.push_back(encode_program_word(kDown, l, 128, 0));
    }
    const uint16_t last = static_cast<uint16_t>(spec.layers - 1u);
    prog.push_back(encode_program_word(kFinalNorm, last, 0, 0));
    prog.push_back(encode_program_word(kLmHead, last, 0, 0));
    return prog;
}

}  // namespace penzai
