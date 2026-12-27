// SPDX-License-Identifier: Apache-2.0
#include "penzai/engine.hpp"

#include <cmath>
#include <cstdio>
#include <utility>

#include "penzai/bytes.hpp"
#include "penzai/packing.hpp"

namespace penzai {

namespace {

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

uint64_t fnv64_mix(uint64_t h, uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) {
        h ^= (v >> (i * 8)) & 0xFFU;
        h *= 0x100000001b3ULL;
    }
    return h;
}

size_t logits_buffer_bytes(uint32_t vocab_size) noexcept {
    // The writer emits complete 16-byte beats. Round the buffer to a cache line.
    return (static_cast<size_t>(vocab_size) * sizeof(float) + 63u) & ~size_t{63u};
}

}  // namespace

uint64_t required_ddr_bytes(
    const EngineModelSpec& spec, EngineWeightFormat fmt, uint32_t kv_capacity, bool logits_dma) noexcept {
    const uint32_t dim = spec.model_dim;
    const uint64_t embedding = packed_bytes(fmt, spec.vocab_size, dim);
    const uint64_t layer = packed_bytes(fmt, spec.qkv_bundle_rows(), dim)
                         + packed_bytes(fmt, dim, spec.query_width())
                         + packed_bytes(fmt, spec.gate_up_bundle_rows(), dim)
                         + packed_bytes(fmt, dim, spec.ffn_dim)
                         + 2 * sizeof(float) * (dim + spec.head_dim);
    const uint64_t weights = (spec.tied_embeddings ? embedding : 2 * embedding) + sizeof(float) * dim
                           + spec.rope_table_bytes() + layer * spec.layers;
    return ((weights + 4095u) & ~uint64_t{4095u}) + spec.kv_cache_bytes(kv_capacity)
         + (logits_dma ? logits_buffer_bytes(spec.vocab_size) : 0u);
}

FpgaEngine::FpgaEngine(std::unique_ptr<RegWindow> win, std::unique_ptr<DdrHeap> heap)
    : win_(std::move(win)), heap_(std::move(heap)) {}

FpgaEngine::~FpgaEngine() {
    release_allocations();
}

void FpgaEngine::release_allocations() {
    if (heap_ != nullptr) {
        for (uint64_t addr : owned_allocs_) {
            heap_->free(addr);
        }
    }
    owned_allocs_.clear();
    kv_base_ = 0;
    kv_capacity_ = 0;
    logits_base_ = 0;
    ddr_bytes_used_ = 0;
    sealed_ = false;
}

Result<std::unique_ptr<FpgaEngine>> FpgaEngine::open_kr260(
    uint64_t mmio_base,
    size_t ddr_heap_bytes) {
    auto win = open_devmem_window(mmio_base);
    if (!win) return win.error();
    auto eng = std::make_unique<FpgaEngine>(std::move(*win), nullptr);
    PENZAI_TRY_STATUS(eng->check_identity());
    PENZAI_TRY_ASSIGN(eng->heap_, open_xrt_ddr_heap(ddr_heap_bytes));
    PENZAI_TRY_STATUS(eng->clear_run());
    return eng;
}

Status FpgaEngine::check_identity() {
    PENZAI_TRY_ASSIGN(const auto info, read_engine_info(*win_));
    clk_hz_ = info.clk_hz;
    hw_version_ = info.hw_version;
    has_logits_dma_ = info.has_logits_dma;
    return Ok{};
}

Status FpgaEngine::drain_mailboxes() {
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

Status FpgaEngine::wait_mailboxes_empty() {
    for (uint64_t i = 0; i < kPollLimit; ++i) {
        if ((win_->read32(engine_regs::off::STATUS) & kStatMailboxPending) == 0U) {
            return Ok{};
        }
    }
    return Error{ErrorCode::Timeout, "KR260 engine mailbox drain timeout"};
}

Status FpgaEngine::clear_run() {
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

Status FpgaEngine::issue_model_op(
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

Result<uint64_t> FpgaEngine::alloc_and_upload(std::span<const uint8_t> data, size_t align) {
    const uint64_t addr = heap_->alloc(data.size(), align);
    if (addr == 0ULL) return Error{ErrorCode::OutOfMemory, "XRT DDR allocation failed during model upload"};
    owned_allocs_.push_back(addr);
    ddr_bytes_used_ += data.size();
    PENZAI_TRY_STATUS(heap_->write(addr, data));
    return addr;
}

Status FpgaEngine::load_and_seal(const EngineModelTensors& tensors, uint32_t kv_capacity_tokens) {
    release_allocations();
    const auto& spec = tensors.spec;
    if (spec.layers == 0 || tensors.layers.size() != spec.layers) {
        return Error{ErrorCode::InvalidArgument, "layer count mismatch vs EngineModelSpec"};
    }
    if (kv_capacity_tokens == 0 || kv_capacity_tokens > spec.context_length) {
        return Error{ErrorCode::OutOfRange, "KV capacity must be between 1 and the model context length"};
    }
    if (required_ddr_bytes(spec, tensors.format, kv_capacity_tokens, has_logits_dma_) > heap_->total_bytes()) {
        return Error{ErrorCode::OutOfMemory, "model and KV cache exceed DDR heap size, reduce KV capacity"};
    }

    // Pack and upload global tables (embedding, lm_head, output_norm, RoPE).
    PENZAI_TRY_ASSIGN(const auto packed_emb, pack_matrix(tensors.format, spec.vocab_size, spec.model_dim, tensors.embedding));
    PENZAI_TRY_ASSIGN(const uint64_t emb_addr, alloc_and_upload(packed_emb));

    uint64_t lm_addr = emb_addr;
    if (!spec.tied_embeddings) {
        PENZAI_TRY_ASSIGN(const auto packed_lm, pack_matrix(tensors.format, spec.vocab_size, spec.model_dim, tensors.lm_head));
        PENZAI_TRY_ASSIGN(lm_addr, alloc_and_upload(packed_lm));
    }
    PENZAI_TRY_ASSIGN(const uint64_t out_norm_addr, alloc_and_upload(tensors.output_norm));
    const auto rope_bytes = generate_rope_table(spec);
    PENZAI_TRY_ASSIGN(const uint64_t rope_addr, alloc_and_upload(rope_bytes));

    // Pack and upload each layer's 8 DDR buffers.
    std::vector<std::array<uint64_t, 8>> layer_addrs(spec.layers);
    for (uint16_t l = 0; l < spec.layers; ++l) {
        const auto& lt = tensors.layers[l];
        PENZAI_TRY_ASSIGN(const auto qkv, pack_fused_qkv(
            tensors.format, spec.query_heads, spec.kv_heads, spec.head_dim, spec.model_dim, lt.wq, lt.wk, lt.wv));
        PENZAI_TRY_ASSIGN(const auto wo, pack_matrix(tensors.format, spec.model_dim, spec.query_width(), lt.wo));
        PENZAI_TRY_ASSIGN(const auto gu, pack_fused_gate_up(tensors.format, spec.ffn_dim, spec.model_dim, lt.wgate, lt.wup));
        PENZAI_TRY_ASSIGN(const auto wd, pack_matrix(tensors.format, spec.model_dim, spec.ffn_dim, lt.wdown));

        PENZAI_TRY_ASSIGN(layer_addrs[l][0], alloc_and_upload(qkv));
        PENZAI_TRY_ASSIGN(layer_addrs[l][1], alloc_and_upload(wo));
        PENZAI_TRY_ASSIGN(layer_addrs[l][2], alloc_and_upload(gu));
        PENZAI_TRY_ASSIGN(layer_addrs[l][3], alloc_and_upload(wd));
        PENZAI_TRY_ASSIGN(layer_addrs[l][4], alloc_and_upload(lt.attn_norm));
        PENZAI_TRY_ASSIGN(layer_addrs[l][5], alloc_and_upload(lt.attn_q_norm));
        PENZAI_TRY_ASSIGN(layer_addrs[l][6], alloc_and_upload(lt.attn_k_norm));
        PENZAI_TRY_ASSIGN(layer_addrs[l][7], alloc_and_upload(lt.ffn_norm));
    }

    // The RTL checks the low 12 bits of CMD_KV_BASE.
    const uint64_t kv_bytes = spec.kv_cache_bytes(kv_capacity_tokens);
    const uint64_t kv_addr = heap_->alloc(static_cast<size_t>(kv_bytes), 4096);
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

    const auto program = build_qwen3_program(spec);

    // Program and seal MODEL_SPEC in engine hardware registers.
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
        const size_t aligned_bytes = logits_buffer_bytes(spec.vocab_size);
        const uint64_t laddr = heap_->alloc(aligned_bytes, 64);
        if (laddr == 0ULL) {
            release_allocations();
            return Error{ErrorCode::OutOfMemory, "DDR heap OOM allocating logits buffer"};
        }
        owned_allocs_.push_back(laddr);
        ddr_bytes_used_ += aligned_bytes;
        logits_base_ = laddr;
    }

    sealed_ = true;
    return Ok{};
}

Result<EngineStepResult> FpgaEngine::execute_tokens(
    uint32_t first_position,
    std::span<const uint32_t> token_ids,
    bool emit_logits,
    bool capture_metrics,
    std::span<float> out_logits) {
    if (!sealed_) return Error{ErrorCode::InvalidArgument, "FpgaEngine model not sealed"};
    if (token_ids.empty() || token_ids.size() > 8) {
        return Error{ErrorCode::InvalidArgument, "FpgaEngine requires 1..8 tokens per tile"};
    }
    if (first_position + token_ids.size() > kv_capacity_) {
        return Error{ErrorCode::OutOfRange, "token position exceeds allocated KV cache capacity"};
    }
    for (const uint32_t token : token_ids) {
        if (token >= spec_.vocab_size) return Error{ErrorCode::OutOfRange, "token ID outside vocabulary"};
    }
    const bool want_full_logits = !out_logits.empty();
    if (want_full_logits && !has_logits_dma_) {
        return Error{ErrorCode::Unsupported, "full logits require a v10 bitstream"};
    }
    if (want_full_logits && (!emit_logits || out_logits.size() < spec_.vocab_size)) {
        return Error{ErrorCode::InvalidArgument, "full logits require emit_logits and a vocabulary-sized output"};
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
            const uint32_t cinfo = win_->read32(engine_regs::off::COMMIT_INFO);
            out.committed_kv_len = (cinfo >> 4u) & 0x1FFFFU;
            if (ctag != tag || (cinfo & 0xFU) != n_tok || out.committed_kv_len != first_position + n_tok ||
                ((cinfo & (1U << 21)) != 0U) != emit_logits) {
                (void)clear_run();
                return Error{ErrorCode::ProtocolError, "KR260 commit does not match the issued command"};
            }
            have_commit = true;
        }
        if ((st & kStatResultPending) != 0U && !have_result) {
            const uint32_t rts = win_->read32(engine_regs::off::RESULT_TOKEN_STATUS);
            out.token = rts & 0x3FFFFU;
            out.logit = bits_to_f32(win_->read32(engine_regs::off::RESULT_LOGIT));
            const uint32_t rstat = (rts >> 18u) & 0xFFU;
            const bool rerr = (rts & (1U << 26u)) != 0U;
            if (rerr || rstat != 0U || out.token >= spec_.vocab_size || !std::isfinite(out.logit)) {
                (void)clear_run();
                return Error{ErrorCode::HardwareFault, "invalid KR260 result status, token or logit"};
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

}  // namespace penzai
