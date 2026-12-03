// SPDX-License-Identifier: Apache-2.0
#include "penzai/fpga_engine_v9.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <utility>

#include "penzai/engine_regs.hpp"
#include "penzai/types.hpp"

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

constexpr uint32_t kCtrlModelClear = 1U << 0;
constexpr uint32_t kCtrlModelBegin = 1U << 1;
constexpr uint32_t kCtrlModelLayer = 1U << 2;
constexpr uint32_t kCtrlModelSeal = 1U << 3;
constexpr uint32_t kCtrlExecute = 1U << 4;
constexpr uint32_t kCtrlRunClear = 1U << 5;
constexpr uint32_t kCtrlAckCommit = 1U << 6;
constexpr uint32_t kCtrlAckError = 1U << 7;
constexpr uint32_t kCtrlAckResult = 1U << 8;
constexpr uint32_t kCtrlAckModelError = 1U << 9;
constexpr uint32_t kCtrlAckFrontendError = 1U << 10;
constexpr uint32_t kCtrlAckMetrics = 1U << 11;
constexpr uint32_t kCtrlModelProgram = 1U << 12;

constexpr uint32_t kStatBusy = 1U << 0;
constexpr uint32_t kStatRunClear = 1U << 1;
constexpr uint32_t kStatClearDone = 1U << 2;
constexpr uint32_t kStatModelLoading = 1U << 3;
constexpr uint32_t kStatModelSealed = 1U << 4;
constexpr uint32_t kStatModelOp = 1U << 5;
constexpr uint32_t kStatExecPending = 1U << 6;
constexpr uint32_t kStatCommitPending = 1U << 7;
constexpr uint32_t kStatErrorPending = 1U << 8;
constexpr uint32_t kStatResultPending = 1U << 9;
constexpr uint32_t kStatModelErrorPending = 1U << 10;
constexpr uint32_t kStatProtocolError = 1U << 11;
constexpr uint32_t kStatFrontendErrorPending = 1U << 12;
constexpr uint32_t kStatCmdReady = 1U << 13;
constexpr uint32_t kStatModelClearReady = 1U << 14;
constexpr uint32_t kStatModelBeginReady = 1U << 15;
constexpr uint32_t kStatModelLayerReady = 1U << 16;
constexpr uint32_t kStatModelSealReady = 1U << 17;
constexpr uint32_t kStatMetricsPending = 1U << 18;
constexpr uint32_t kStatModelProgramReady = 1U << 19;

constexpr uint32_t kStatMailboxPending =
    kStatCommitPending | kStatErrorPending | kStatResultPending |
    kStatModelErrorPending | kStatFrontendErrorPending | kStatMetricsPending;

constexpr uint64_t kPollLimit = 500'000'000ULL;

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
    if (rows == 0 || k == 0 || (k % kQ1Group) != 0) {
        return Error{ErrorCode::InvalidArgument, "engine v9 matrix shape requires rows>0 and k%128==0"};
    }
    const size_t out_bytes = engine_v9_packed_bytes(fmt, rows, k);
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

uint64_t fnv64_mix(uint64_t h, uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) {
        h ^= (v >> (i * 8)) & 0xFFU;
        h *= 0x100000001b3ULL;
    }
    return h;
}

}  // namespace

size_t engine_v9_packed_bytes(EngineWeightFormat fmt, uint32_t rows, uint32_t k) noexcept {
    const size_t per_block = (fmt == EngineWeightFormat::Q1_0) ? kQ1TotalBlockBytes : kQ2TotalBlockBytes;
    return rowblocks_for(rows) * (k / kQ1Group) * per_block;
}

Result<std::vector<uint8_t>> engine_v9_pack_matrix(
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

Result<std::vector<uint8_t>> engine_v9_pack_fused_qkv(
    EngineWeightFormat fmt,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t k,
    std::span<const uint8_t> q_bytes,
    std::span<const uint8_t> k_bytes,
    std::span<const uint8_t> v_bytes) {
    if (q_heads == 0 || kv_heads == 0 || (q_heads % kv_heads) != 0) {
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

Result<std::vector<uint8_t>> engine_v9_pack_fused_gate_up(
    EngineWeightFormat fmt,
    uint32_t ffn_dim,
    uint32_t k,
    std::span<const uint8_t> gate_bytes,
    std::span<const uint8_t> up_bytes) {
    const size_t src_group = (fmt == EngineWeightFormat::Q1_0) ? kQ1Group : kQ2Group;
    const size_t row_bytes = (k / src_group) * kGgufBlockBytes;
    if (gate_bytes.size() != ffn_dim * row_bytes || up_bytes.size() != ffn_dim * row_bytes) {
        return Error{ErrorCode::InvalidArgument, "fused Gate/Up source byte length mismatch"};
    }
    return pack_four_port_generic(fmt, ffn_dim * 2u, k, [&](size_t fused_row) {
        const auto& src = ((fused_row & 1u) == 0u) ? gate_bytes : up_bytes;
        return src.subspan((fused_row / 2u) * row_bytes, row_bytes);
    });
}

std::vector<uint8_t> engine_v9_generate_rope_table(const EngineModelSpec& spec) {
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

std::vector<uint32_t> engine_v9_build_qwen3_program(const EngineModelSpec& spec) {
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

// ==================== FpgaEngineV9 Driver ====================

FpgaEngineV9::FpgaEngineV9(std::unique_ptr<RegWindow> win, std::unique_ptr<DdrHeap> heap)
    : win_(std::move(win)), heap_(std::move(heap)) {}

FpgaEngineV9::~FpgaEngineV9() {
    release_allocations();
}

void FpgaEngineV9::release_allocations() {
    if (heap_ != nullptr) {
        for (uint64_t addr : owned_allocs_) {
            heap_->free(addr);
        }
    }
    owned_allocs_.clear();
    kv_base_ = 0;
    kv_capacity_ = 0;
    logits_base_ = 0;
    logits_alloc_bytes_ = 0;
    ddr_bytes_used_ = 0;
    sealed_ = false;
}

Result<std::unique_ptr<FpgaEngineV9>> FpgaEngineV9::open_kr260(
    uint64_t mmio_base,
    size_t ddr_heap_bytes) {
    auto win = open_devmem_window(mmio_base);
    if (!win) return win.error();
    auto heap = open_xrt_ddr_heap(ddr_heap_bytes);
    if (!heap) return heap.error();
    auto eng = std::make_unique<FpgaEngineV9>(std::move(*win), std::move(*heap));
    PENZAI_TRY_STATUS(eng->check_identity());
    PENZAI_TRY_STATUS(eng->clear_run());
    return eng;
}

Status FpgaEngineV9::check_identity() {
    constexpr uint32_t kVersionV9 = 0x00010009U;
    constexpr uint32_t kVersionV10 = 0x0001000AU;
    const uint32_t id = win_->read32(engine_regs::off::ID);
    const uint32_t ver = win_->read32(engine_regs::off::VERSION);
    const uint64_t layout = win_->read64(engine_regs::off::LAYOUT_HASH_LO, engine_regs::off::LAYOUT_HASH_HI);
    const uint64_t expected_layout =
        static_cast<uint64_t>(engine_regs::rst::LAYOUT_HASH_LO) |
        (static_cast<uint64_t>(engine_regs::rst::LAYOUT_HASH_HI) << 32);
    const uint32_t masters = win_->read32(engine_regs::off::AXI_MASTERS);
    const uint32_t hz = win_->read32(engine_regs::off::CLK_HZ);

    if (id != engine_regs::rst::ID || (ver != kVersionV9 && ver != kVersionV10)) {
        return Error{ErrorCode::HardwareIdentity, "KR260 engine v9/v10 ID/VERSION mismatch"};
    }
    if (layout != expected_layout || masters != engine_regs::rst::AXI_MASTERS || hz == 0U) {
        return Error{ErrorCode::HardwareIdentity, "KR260 engine v9/v10 layout/masters/clock invalid"};
    }
    clk_hz_ = hz;
    hw_version_ = ver;
    has_logits_dma_ = (ver >= kVersionV10);
    return Ok{};
}

Status FpgaEngineV9::drain_mailboxes() {
    const uint32_t st = win_->read32(engine_regs::off::STATUS);
    uint32_t ack = 0;
    if ((st & kStatCommitPending) != 0U) ack |= kCtrlAckCommit;
    if ((st & kStatErrorPending) != 0U) ack |= kCtrlAckError;
    if ((st & kStatResultPending) != 0U) ack |= kCtrlAckResult;
    if ((st & kStatModelErrorPending) != 0U) ack |= kCtrlAckModelError;
    if ((st & kStatFrontendErrorPending) != 0U) ack |= kCtrlAckFrontendError;
    if ((st & kStatMetricsPending) != 0U) ack |= kCtrlAckMetrics;
    if (ack != 0U) {
        win_->write32(engine_regs::off::CTRL, ack);
        return wait_mailboxes_empty();
    }
    return Ok{};
}

Status FpgaEngineV9::wait_mailboxes_empty() {
    for (uint64_t i = 0; i < kPollLimit; ++i) {
        if ((win_->read32(engine_regs::off::STATUS) & kStatMailboxPending) == 0U) {
            return Ok{};
        }
    }
    return Error{ErrorCode::Timeout, "KR260 engine mailbox drain timeout"};
}

Status FpgaEngineV9::clear_run() {
    win_->write32(engine_regs::off::CTRL, kCtrlRunClear);
    for (uint64_t i = 0; i < kPollLimit; ++i) {
        const uint32_t st = win_->read32(engine_regs::off::STATUS);
        if ((st & (kStatBusy | kStatRunClear | kStatExecPending | kStatModelOp)) == 0U &&
            (st & kStatClearDone) != 0U) {
            return drain_mailboxes();
        }
    }
    return Error{ErrorCode::Timeout, "KR260 engine clear_run timeout"};
}

Status FpgaEngineV9::issue_model_op(
    uint32_t ctrl_bit,
    uint32_t ready_bit,
    uint32_t expected_mask,
    uint32_t expected_val) {
    bool ready = false;
    for (uint64_t i = 0; i < kPollLimit; ++i) {
        const uint32_t st = win_->read32(engine_regs::off::STATUS);
        if ((st & (kStatProtocolError | kStatFrontendErrorPending | kStatModelErrorPending)) != 0U) {
            const uint32_t merr = win_->read32(engine_regs::off::MODEL_SPEC_ERROR);
            const uint32_t ferr = win_->read32(engine_regs::off::FRONTEND_ERROR);
            (void)drain_mailboxes();
            char msg[128];
            std::snprintf(msg, sizeof(msg), "KR260 model_op pre-error st=0x%X merr=0x%X ferr=0x%X", st, merr, ferr);
            return Error{ErrorCode::HardwareFault, msg};
        }
        if ((st & (kStatBusy | kStatRunClear | kStatExecPending | kStatModelOp)) == 0U &&
            (st & ready_bit) != 0U) {
            ready = true;
            break;
        }
    }
    if (!ready) return Error{ErrorCode::Timeout, "KR260 model_op ready timeout"};

    win_->write32(engine_regs::off::CTRL, ctrl_bit);

    for (uint64_t i = 0; i < kPollLimit; ++i) {
        const uint32_t st = win_->read32(engine_regs::off::STATUS);
        if ((st & (kStatProtocolError | kStatFrontendErrorPending | kStatModelErrorPending)) != 0U) {
            const uint32_t merr = win_->read32(engine_regs::off::MODEL_SPEC_ERROR);
            const uint32_t ferr = win_->read32(engine_regs::off::FRONTEND_ERROR);
            (void)drain_mailboxes();
            char msg[128];
            std::snprintf(msg, sizeof(msg), "KR260 model_op rejected st=0x%X merr=0x%X ferr=0x%X", st, merr, ferr);
            return Error{ErrorCode::HardwareFault, msg};
        }
        if ((st & kStatModelOp) != 0U) continue;
        if ((st & expected_mask) == expected_val) return Ok{};
    }
    return Error{ErrorCode::Timeout, "KR260 model_op completion timeout"};
}

Result<uint64_t> FpgaEngineV9::alloc_and_upload(std::span<const uint8_t> data, size_t align) {
    const uint64_t addr = heap_->alloc(data.size(), align);
    if (addr == 0ULL) return Error{ErrorCode::OutOfMemory, "XRT DDR allocation failed during model upload"};
    owned_allocs_.push_back(addr);
    ddr_bytes_used_ += data.size();
    PENZAI_TRY_STATUS(heap_->write(addr, data));
    return addr;
}

Status FpgaEngineV9::load_and_seal(const EngineModelTensors& tensors, uint32_t kv_capacity_tokens) {
    release_allocations();
    const auto& spec = tensors.spec;
    if (tensors.layers.size() != spec.layers) {
        return Error{ErrorCode::InvalidArgument, "layer count mismatch vs EngineModelSpec"};
    }

    // 1. Pack & upload global tables (embedding, lm_head, output_norm, RoPE).
    PENZAI_TRY_ASSIGN(const auto packed_emb, engine_v9_pack_matrix(tensors.format, spec.vocab_size, spec.model_dim, tensors.embedding));
    PENZAI_TRY_ASSIGN(const uint64_t emb_addr, alloc_and_upload(packed_emb));

    uint64_t lm_addr = emb_addr;
    if (!spec.tied_embeddings) {
        PENZAI_TRY_ASSIGN(const auto packed_lm, engine_v9_pack_matrix(tensors.format, spec.vocab_size, spec.model_dim, tensors.lm_head));
        PENZAI_TRY_ASSIGN(lm_addr, alloc_and_upload(packed_lm));
    }
    PENZAI_TRY_ASSIGN(const uint64_t out_norm_addr, alloc_and_upload(tensors.output_norm));
    const auto rope_bytes = engine_v9_generate_rope_table(spec);
    PENZAI_TRY_ASSIGN(const uint64_t rope_addr, alloc_and_upload(rope_bytes));

    // 2. Pack & upload each layer's 8 DDR buffers.
    std::vector<std::array<uint64_t, 8>> layer_addrs(spec.layers);
    for (uint16_t l = 0; l < spec.layers; ++l) {
        const auto& lt = tensors.layers[l];
        PENZAI_TRY_ASSIGN(const auto qkv, engine_v9_pack_fused_qkv(
            tensors.format, spec.query_heads, spec.kv_heads, spec.head_dim, spec.model_dim, lt.wq, lt.wk, lt.wv));
        PENZAI_TRY_ASSIGN(const auto wo, engine_v9_pack_matrix(tensors.format, spec.model_dim, spec.query_width(), lt.wo));
        PENZAI_TRY_ASSIGN(const auto gu, engine_v9_pack_fused_gate_up(tensors.format, spec.ffn_dim, spec.model_dim, lt.wgate, lt.wup));
        PENZAI_TRY_ASSIGN(const auto wd, engine_v9_pack_matrix(tensors.format, spec.model_dim, spec.ffn_dim, lt.wdown));

        PENZAI_TRY_ASSIGN(layer_addrs[l][0], alloc_and_upload(qkv));
        PENZAI_TRY_ASSIGN(layer_addrs[l][1], alloc_and_upload(wo));
        PENZAI_TRY_ASSIGN(layer_addrs[l][2], alloc_and_upload(gu));
        PENZAI_TRY_ASSIGN(layer_addrs[l][3], alloc_and_upload(wd));
        PENZAI_TRY_ASSIGN(layer_addrs[l][4], alloc_and_upload(lt.attn_norm));
        PENZAI_TRY_ASSIGN(layer_addrs[l][5], alloc_and_upload(lt.attn_q_norm));
        PENZAI_TRY_ASSIGN(layer_addrs[l][6], alloc_and_upload(lt.attn_k_norm));
        PENZAI_TRY_ASSIGN(layer_addrs[l][7], alloc_and_upload(lt.ffn_norm));
    }

    // 3. Allocate zeroed KV cache arena.
    const uint64_t kv_bytes = spec.kv_cache_bytes(kv_capacity_tokens);
    const uint64_t kv_addr = heap_->alloc(static_cast<size_t>(kv_bytes), 64);
    if (kv_addr == 0ULL) return Error{ErrorCode::OutOfMemory, "XRT DDR allocation failed for KV cache"};
    owned_allocs_.push_back(kv_addr);
    ddr_bytes_used_ += kv_bytes;

    // Compute deterministic non-zero model hash.
    uint64_t mhash = 0xcbf29ce484222325ULL;
    mhash = fnv64_mix(mhash, emb_addr);
    mhash = fnv64_mix(mhash, lm_addr);
    mhash = fnv64_mix(mhash, out_norm_addr);
    mhash = fnv64_mix(mhash, rope_addr);
    for (const auto& la : layer_addrs) {
        for (uint64_t a : la) mhash = fnv64_mix(mhash, a);
    }
    if (mhash == 0ULL) mhash = 1ULL;

    const auto program = engine_v9_build_qwen3_program(spec);

    // 4. Program & seal MODEL_SPEC in engine v9 hardware registers.
    PENZAI_TRY_STATUS(clear_run());
    PENZAI_TRY_STATUS(issue_model_op(
        kCtrlModelClear, kStatModelClearReady, kStatModelLoading | kStatModelSealed, 0U));

    win_->write32(engine_regs::off::MODEL_SPEC_ID, spec.spec_id);
    win_->write64(engine_regs::off::MODEL_SPEC_HASH_LO, engine_regs::off::MODEL_SPEC_HASH_HI, mhash);
    win_->write32(engine_regs::off::MODEL_SPEC_LAYER_COUNT, spec.layers);
    win_->write32(engine_regs::off::MODEL_PROGRAM_COUNT, static_cast<uint32_t>(program.size()));
    win_->write32(engine_regs::off::MODEL_SPEC_HIDDEN_BLOCKS, spec.model_dim / 32u);
    win_->write32(engine_regs::off::MODEL_SPEC_FFN_BLOCKS, spec.ffn_dim / 32u);
    win_->write32(engine_regs::off::MODEL_SPEC_Q_HEADS, spec.query_heads);
    win_->write32(engine_regs::off::MODEL_SPEC_KV_HEADS, spec.kv_heads);
    win_->write32(engine_regs::off::MODEL_SPEC_HEAD_DIM, spec.head_dim);
    win_->write32(engine_regs::off::MODEL_SPEC_WEIGHT_FMT, static_cast<uint32_t>(tensors.format));
    win_->write32(engine_regs::off::MODEL_SPEC_CONTEXT_LIMIT, spec.context_length);
    win_->write32(engine_regs::off::MODEL_SPEC_VOCAB_ROWS, spec.vocab_size);
    win_->write64(engine_regs::off::MODEL_SPEC_EMBED_ADDR_LO, engine_regs::off::MODEL_SPEC_EMBED_ADDR_HI, emb_addr);
    win_->write64(engine_regs::off::MODEL_SPEC_LM_ADDR_LO, engine_regs::off::MODEL_SPEC_LM_ADDR_HI, lm_addr);
    win_->write64(engine_regs::off::MODEL_SPEC_FINAL_ADDR_LO, engine_regs::off::MODEL_SPEC_FINAL_ADDR_HI, out_norm_addr);
    win_->write64(engine_regs::off::MODEL_SPEC_ROPE_ADDR_LO, engine_regs::off::MODEL_SPEC_ROPE_ADDR_HI, rope_addr);

    PENZAI_TRY_STATUS(issue_model_op(
        kCtrlModelBegin, kStatModelBeginReady, kStatModelLoading | kStatModelSealed, kStatModelLoading));

    for (uint16_t l = 0; l < spec.layers; ++l) {
        for (uint32_t w = 0; w < 8u; ++w) {
            win_->write32(engine_regs::off::MODEL_SPEC_LAYER_INDEX, l);
            win_->write32(engine_regs::off::MODEL_SPEC_LAYER_WORD, w);
            win_->write64(engine_regs::off::MODEL_SPEC_LAYER_DATA_LO, engine_regs::off::MODEL_SPEC_LAYER_DATA_HI, layer_addrs[l][w]);
            PENZAI_TRY_STATUS(issue_model_op(
                kCtrlModelLayer, kStatModelLayerReady, kStatModelLoading | kStatModelSealed, kStatModelLoading));
        }
    }

    for (size_t i = 0; i < program.size(); ++i) {
        win_->write32(engine_regs::off::MODEL_PROGRAM_INDEX, static_cast<uint32_t>(i));
        win_->write32(engine_regs::off::MODEL_PROGRAM_DATA, program[i]);
        PENZAI_TRY_STATUS(issue_model_op(
            kCtrlModelProgram, kStatModelProgramReady, kStatModelLoading | kStatModelSealed, kStatModelLoading));
    }

    PENZAI_TRY_STATUS(issue_model_op(
        kCtrlModelSeal, kStatModelSealReady, kStatModelLoading | kStatModelSealed, kStatModelSealed));

    spec_ = spec;
    model_hash_ = mhash;
    kv_base_ = kv_addr;
    kv_capacity_ = kv_capacity_tokens;

    if (has_logits_dma_) {
        const size_t logits_bytes = (static_cast<size_t>(spec.vocab_size) + 3u) / 4u * 16u;
        const size_t aligned_bytes = (logits_bytes + 63u) & ~size_t{63u};
        const uint64_t laddr = heap_->alloc(aligned_bytes, 64);
        if (laddr == 0ULL) {
            release_allocations();
            return Error{ErrorCode::OutOfMemory, "DDR heap OOM allocating logits buffer"};
        }
        owned_allocs_.push_back(laddr);
        ddr_bytes_used_ += aligned_bytes;
        logits_base_ = laddr;
        logits_alloc_bytes_ = aligned_bytes;
    }

    sealed_ = true;
    return Ok{};
}

Result<EngineStepResult> FpgaEngineV9::execute_tokens(
    uint32_t first_position,
    std::span<const uint32_t> token_ids,
    bool emit_logits,
    bool capture_metrics,
    std::span<float> out_logits) {
    if (!sealed_) return Error{ErrorCode::InvalidArgument, "FpgaEngineV9 model not sealed"};
    if (token_ids.empty() || token_ids.size() > 8) {
        return Error{ErrorCode::InvalidArgument, "FpgaEngineV9 requires 1..8 tokens per tile"};
    }
    if (first_position + token_ids.size() > kv_capacity_) {
        return Error{ErrorCode::OutOfRange, "token position exceeds allocated KV cache capacity"};
    }
    const bool want_full_logits = emit_logits && has_logits_dma_ && !out_logits.empty() && logits_base_ != 0ULL;
    if (want_full_logits && out_logits.size() < spec_.vocab_size) {
        return Error{ErrorCode::InvalidArgument, "out_logits span smaller than model vocab_size"};
    }

    // Wait for CMD_READY.
    bool ready = false;
    for (uint64_t i = 0; i < kPollLimit; ++i) {
        const uint32_t st = win_->read32(engine_regs::off::STATUS);
        if ((st & (kStatErrorPending | kStatProtocolError | kStatFrontendErrorPending)) != 0U) {
            return Error{ErrorCode::HardwareFault, "KR260 engine error before execute_tokens"};
        }
        if ((st & kStatCmdReady) != 0U) {
            ready = true;
            break;
        }
    }
    if (!ready) return Error{ErrorCode::Timeout, "KR260 engine CMD_READY timeout"};

    const uint32_t tag = next_tag_++;
    if (next_tag_ == 0U) next_tag_ = 1U;
    const uint32_t n_tok = static_cast<uint32_t>(token_ids.size());
    const uint32_t lane_mask = (1U << n_tok) - 1U;
    const uint32_t shape = (n_tok & 0xFU) |
                           ((lane_mask & 0xFFU) << 8u) |
                           (emit_logits ? (1U << 16u) : 0U) |
                           (want_full_logits ? (1U << 17u) : 0U);

    win_->write32(engine_regs::off::CMD_TAG, tag);
    win_->write32(engine_regs::off::CMD_MODEL_SPEC_ID, spec_.spec_id);
    win_->write64(engine_regs::off::CMD_MODEL_SPEC_HASH_LO, engine_regs::off::CMD_MODEL_SPEC_HASH_HI, model_hash_);
    win_->write32(engine_regs::off::CMD_SHAPE, shape);
    win_->write32(engine_regs::off::CMD_POSITION_BASE, first_position);
    win_->write64(engine_regs::off::CMD_KV_BASE_LO, engine_regs::off::CMD_KV_BASE_HI, kv_base_);
    win_->write32(engine_regs::off::CMD_KV_CAPACITY, kv_capacity_);
    if (has_logits_dma_) {
        win_->write64(engine_regs::off::CMD_LOGITS_BASE_LO, engine_regs::off::CMD_LOGITS_BASE_HI,
                      want_full_logits ? logits_base_ : 0ULL);
    }
    for (uint32_t i = 0; i < 8u; ++i) {
        win_->write32(engine_regs::off::CMD_TOKEN0 + i * 4u, (i < n_tok) ? token_ids[i] : 0U);
    }

    // Single MMIO doorbell kick!
    win_->write32(engine_regs::off::CTRL, kCtrlExecute);

    bool have_commit = false;
    bool have_result = false;
    bool have_metrics = false;
    EngineStepResult out{};
    out.clk_hz = clk_hz_;

    for (uint64_t i = 0; i < kPollLimit; ++i) {
        const uint32_t st = win_->read32(engine_regs::off::STATUS);
        if ((st & (kStatErrorPending | kStatProtocolError | kStatFrontendErrorPending)) != 0U) {
            const uint32_t ecode = win_->read32(engine_regs::off::ERROR_CODE_DETAIL);
            const uint32_t eloc = win_->read32(engine_regs::off::ERROR_LOCATION);
            (void)drain_mailboxes();
            (void)clear_run();
            char msg[128];
            std::snprintf(msg, sizeof(msg), "KR260 engine runtime fault st=0x%X code=0x%X loc=0x%X", st, ecode, eloc);
            return Error{ErrorCode::HardwareFault, msg};
        }
        if ((st & kStatCommitPending) != 0U && !have_commit) {
            const uint32_t ctag = win_->read32(engine_regs::off::COMMIT_TAG);
            if (ctag != tag) return Error{ErrorCode::ProtocolError, "KR260 commit tag mismatch"};
            const uint32_t cinfo = win_->read32(engine_regs::off::COMMIT_INFO);
            out.committed_kv_len = (cinfo >> 4u) & 0x1FFFFU;
            have_commit = true;
        }
        if ((st & kStatResultPending) != 0U && !have_result) {
            const uint32_t rts = win_->read32(engine_regs::off::RESULT_TOKEN_STATUS);
            out.token = rts & 0x3FFFFU;
            out.logit = bits_to_f32(win_->read32(engine_regs::off::RESULT_LOGIT));
            const uint32_t rstat = (rts >> 18u) & 0xFFU;
            const bool rerr = (rts & (1U << 26u)) != 0U;
            if (rerr || rstat != 0U) {
                (void)drain_mailboxes();
                return Error{ErrorCode::HardwareFault, "KR260 engine returned result error bit"};
            }
            have_result = true;
        }
        if ((st & kStatMetricsPending) != 0U && !have_metrics) {
            out.cycles = win_->read64(engine_regs::off::CYCLES_LO, engine_regs::off::CYCLES_HI);
            if (capture_metrics) {
                EngineMetricsSnapshot m{};
                m.status = win_->read32(engine_regs::off::METRICS_STATUS);
                m.tag = win_->read32(engine_regs::off::METRICS_TAG);
                const uint64_t ov0 = win_->read32(engine_regs::off::METRICS_OVERFLOW0);
                const uint64_t ov1 = win_->read32(engine_regs::off::METRICS_OVERFLOW1);
                m.overflow_mask = ov0 | (ov1 << 32u);
                for (uint32_t idx = 0; idx < EngineMetricsSnapshot::kMetricCount; ++idx) {
                    win_->write32(engine_regs::off::METRICS_INDEX, idx);
                    const uint64_t lo = win_->read32(engine_regs::off::METRICS_DATA_LO);
                    const uint64_t hi = (idx == 0u) ? win_->read32(engine_regs::off::METRICS_DATA_HI) : 0ULL;
                    m.counters[idx] = lo | (hi << 32u);
                }
                m.valid = true;
                out.metrics = m;
            }
            have_metrics = true;
        }
        if (have_commit && have_metrics && (!emit_logits || have_result)) {
            const uint32_t ack = kCtrlAckCommit | (emit_logits ? kCtrlAckResult : 0U) | kCtrlAckMetrics;
            win_->write32(engine_regs::off::CTRL, ack);
            PENZAI_TRY_STATUS(wait_mailboxes_empty());
            if (want_full_logits) {
                const size_t nbytes = static_cast<size_t>(spec_.vocab_size) * sizeof(float);
                PENZAI_TRY_STATUS(heap_->read(
                    logits_base_,
                    std::span<uint8_t>(reinterpret_cast<uint8_t*>(out_logits.data()), nbytes)));
            }
            return out;
        }
    }
    return Error{ErrorCode::Timeout, "KR260 engine execute_tokens timeout"};
}

// ==================== Minimal Zero-Dependency GGUF v2/v3 Reader ====================

namespace {

struct Cursor {
    std::span<const uint8_t> buf;
    size_t pos = 0;

    [[nodiscard]] bool has(size_t n) const noexcept { return pos <= buf.size() && n <= buf.size() - pos; }
    bool read_u32(uint32_t& v) noexcept {
        if (!has(4)) return false;
        v = read_u32_le(buf, pos);
        pos += 4;
        return true;
    }
    bool read_u64(uint64_t& v) noexcept {
        if (!has(8)) return false;
        const uint64_t lo = read_u32_le(buf, pos);
        const uint64_t hi = read_u32_le(buf, pos + 4);
        v = lo | (hi << 32);
        pos += 8;
        return true;
    }
    bool read_string(std::string& out) {
        uint64_t len = 0;
        if (!read_u64(len) || !has(static_cast<size_t>(len))) return false;
        out.assign(reinterpret_cast<const char*>(buf.data() + pos), static_cast<size_t>(len));
        pos += static_cast<size_t>(len);
        return true;
    }
    bool skip_value(uint32_t vtype) {
        switch (vtype) {
            case 0: case 1: case 7: if (!has(1)) return false; pos += 1; return true;
            case 2: case 3: if (!has(2)) return false; pos += 2; return true;
            case 4: case 5: case 6: if (!has(4)) return false; pos += 4; return true;
            case 10: case 11: case 12: if (!has(8)) return false; pos += 8; return true;
            case 8: { std::string s; return read_string(s); }
            case 9: {
                uint32_t elem_type = 0;
                uint64_t count = 0;
                if (!read_u32(elem_type) || !read_u64(count)) return false;
                for (uint64_t i = 0; i < count; ++i) {
                    if (!skip_value(elem_type)) return false;
                }
                return true;
            }
            default: return false;
        }
    }
};

uint64_t gguf_tensor_nbytes(uint32_t type, std::span<const uint64_t> dims) noexcept {
    uint64_t ne = 1;
    for (uint64_t d : dims) ne *= d;
    switch (type) {
        case 0: return ne * 4ULL;              // F32
        case 1: return ne * 2ULL;              // F16
        case 2: return (ne / 32ULL) * 18ULL;   // Q4_0
        case 8: return (ne / 32ULL) * 34ULL;   // Q8_0
        case 41: return (ne / 128ULL) * 18ULL; // Q1_0
        case 42: return (ne / 64ULL) * 18ULL;  // Q2_0
        default: return 0ULL;
    }
}

}  // namespace

Result<GgufFile> GgufFile::load(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return Error{ErrorCode::IoFailure, "failed to open GGUF file: " + path};
    const auto sz = f.tellg();
    if (sz <= 24) return Error{ErrorCode::BadHeader, "GGUF file too small"};
    GgufFile out;
    out.raw_file.resize(static_cast<size_t>(sz));
    f.seekg(0, std::ios::beg);
    f.read(reinterpret_cast<char*>(out.raw_file.data()), sz);
    if (!f) return Error{ErrorCode::IoFailure, "failed to read GGUF file"};

    Cursor c{out.raw_file, 0};
    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!c.read_u32(magic) || magic != 0x46554747U || !c.read_u32(version) ||
        (version != 2U && version != 3U) || !c.read_u64(n_tensors) || !c.read_u64(n_kv)) {
        return Error{ErrorCode::BadHeader, "invalid GGUF header"};
    }

    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!c.read_string(key) || !c.read_u32(vtype)) {
            return Error{ErrorCode::BadHeader, "corrupt GGUF metadata KV"};
        }
        if (key == "general.alignment" && vtype == 4U) {
            uint32_t a = 32;
            if (!c.read_u32(a)) return Error{ErrorCode::BadHeader, "corrupt general.alignment"};
            alignment = a;
        } else if (!c.skip_value(vtype)) {
            return Error{ErrorCode::BadHeader, "unsupported GGUF metadata value type"};
        }
    }

    out.tensors.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorInfo ti{};
        uint32_t n_dims = 0;
        if (!c.read_string(ti.name) || !c.read_u32(n_dims) || n_dims > 4U) {
            return Error{ErrorCode::BadHeader, "corrupt GGUF tensor info"};
        }
        ti.dims.resize(n_dims);
        for (uint32_t d = 0; d < n_dims; ++d) {
            if (!c.read_u64(ti.dims[d])) return Error{ErrorCode::BadHeader, "corrupt GGUF tensor dim"};
        }
        if (!c.read_u32(ti.type) || !c.read_u64(ti.offset)) {
            return Error{ErrorCode::BadHeader, "corrupt GGUF tensor type/offset"};
        }
        ti.nbytes = gguf_tensor_nbytes(ti.type, ti.dims);
        out.tensors.push_back(std::move(ti));
    }

    out.data_offset = (c.pos + alignment - 1ULL) & ~(alignment - 1ULL);
    return out;
}

const GgufFile::TensorInfo* GgufFile::find_tensor(const std::string& name) const noexcept {
    for (const auto& t : tensors) {
        if (t.name == name) return &t;
    }
    return nullptr;
}

Result<std::span<const uint8_t>> GgufFile::tensor_bytes(const std::string& name) const {
    const auto* t = find_tensor(name);
    if (t == nullptr) return Error{ErrorCode::InvalidArgument, "missing GGUF tensor: " + name};
    const uint64_t start = data_offset + t->offset;
    if (start > raw_file.size() || t->nbytes > raw_file.size() - start) {
        return Error{ErrorCode::OutOfRange, "GGUF tensor out of file bounds: " + name};
    }
    return std::span<const uint8_t>(raw_file.data() + start, static_cast<size_t>(t->nbytes));
}

Result<EngineModelTensors> GgufFile::bind_bonsai_model(EngineModelSpec spec, EngineWeightFormat fmt) const {
    EngineModelTensors m{};
    m.spec = spec;
    m.format = fmt;
    PENZAI_TRY_ASSIGN(m.embedding, tensor_bytes("token_embd.weight"));
    if (spec.tied_embeddings) {
        m.lm_head = m.embedding;
    } else {
        PENZAI_TRY_ASSIGN(m.lm_head, tensor_bytes("output.weight"));
    }
    PENZAI_TRY_ASSIGN(m.output_norm, tensor_bytes("output_norm.weight"));
    m.layers.resize(spec.layers);
    for (uint16_t l = 0; l < spec.layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        PENZAI_TRY_ASSIGN(m.layers[l].wq, tensor_bytes(p + "attn_q.weight"));
        PENZAI_TRY_ASSIGN(m.layers[l].wk, tensor_bytes(p + "attn_k.weight"));
        PENZAI_TRY_ASSIGN(m.layers[l].wv, tensor_bytes(p + "attn_v.weight"));
        PENZAI_TRY_ASSIGN(m.layers[l].wo, tensor_bytes(p + "attn_output.weight"));
        PENZAI_TRY_ASSIGN(m.layers[l].wgate, tensor_bytes(p + "ffn_gate.weight"));
        PENZAI_TRY_ASSIGN(m.layers[l].wup, tensor_bytes(p + "ffn_up.weight"));
        PENZAI_TRY_ASSIGN(m.layers[l].wdown, tensor_bytes(p + "ffn_down.weight"));
        PENZAI_TRY_ASSIGN(m.layers[l].attn_norm, tensor_bytes(p + "attn_norm.weight"));
        PENZAI_TRY_ASSIGN(m.layers[l].attn_q_norm, tensor_bytes(p + "attn_q_norm.weight"));
        PENZAI_TRY_ASSIGN(m.layers[l].attn_k_norm, tensor_bytes(p + "attn_k_norm.weight"));
        PENZAI_TRY_ASSIGN(m.layers[l].ffn_norm, tensor_bytes(p + "ffn_norm.weight"));
    }
    return m;
}

}  // namespace penzai
