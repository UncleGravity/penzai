// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <memory>
#include <string>
#include <vector>

#include "penzai/bytes.hpp"
#include "penzai/engine.hpp"
#include "penzai/packing.hpp"
#include "test_harness.hpp"

using namespace penzai;

namespace {

// Deterministic in-memory mock of the KR260 engine AXI-Lite register file & mailbox FSM.
struct MockEngineState {
    std::array<uint32_t, 256> regs{};
    uint32_t status = 0;
    uint32_t layers_written = 0;
    uint32_t program_words_written = 0;
    uint32_t exec_count = 0;
    uint32_t last_exec_tokens = 0;
    uint32_t last_exec_pos = 0;
    bool inject_bad_tag = false;
    bool inject_runtime_fault = false;
    bool inject_result_error = false;
    bool inject_seal_reject = false;
    DdrHeap* heap = nullptr;
    uint32_t writes = 0;
    uint32_t next_token = 12;
    float next_logit = 14.5f;

    MockEngineState() {
        regs[engine_regs::off::ID / 4] = engine_regs::rst::ID;
        regs[engine_regs::off::VERSION / 4] = engine_regs::rst::VERSION;
        regs[engine_regs::off::LAYOUT_HASH_LO / 4] = engine_regs::rst::LAYOUT_HASH_LO;
        regs[engine_regs::off::LAYOUT_HASH_HI / 4] = engine_regs::rst::LAYOUT_HASH_HI;
        regs[engine_regs::off::AXI_MASTERS / 4] = engine_regs::rst::AXI_MASTERS;
        regs[engine_regs::off::CLK_HZ / 4] = 225'000'000U;
        // Ready for model_clear + clear_done.
        status = (1U << 2) | (1U << 14);
    }
};

class MockEngineWindow final : public RegWindow {
public:
    explicit MockEngineWindow(MockEngineState* st) : st_(st) {}

    [[nodiscard]] uint32_t read32(uint32_t byte_offset) const noexcept override {
        if (byte_offset == engine_regs::off::STATUS) return st_->status;
        if (byte_offset == engine_regs::off::METRICS_DATA_LO) {
            const uint32_t idx = st_->regs[engine_regs::off::METRICS_INDEX / 4];
            if (idx == 0U) return st_->regs[engine_regs::off::CYCLES_LO / 4];
            return 1000U + idx * 10U;
        }
        if (byte_offset == engine_regs::off::METRICS_DATA_HI) {
            const uint32_t idx = st_->regs[engine_regs::off::METRICS_INDEX / 4];
            return (idx == 0U) ? st_->regs[engine_regs::off::CYCLES_HI / 4] : 0U;
        }
        return st_->regs[byte_offset / 4];
    }

    void write32(uint32_t byte_offset, uint32_t value) noexcept override {
        ++st_->writes;
        if (byte_offset != engine_regs::off::CTRL) {
            st_->regs[byte_offset / 4] = value;
            return;
        }
        // CTRL pulses mirror fpga/rtl/io/penzai_top.v.
        if ((value & (1U << 5)) != 0U) {  // run_clear
            st_->status = (st_->status & (1U << 4)) | (1U << 2) | (1U << 13) | (1U << 14);
        }
        if ((value & (1U << 0)) != 0U) {  // model_clear
            st_->layers_written = 0;
            st_->program_words_written = 0;
            st_->status = (1U << 2) | (1U << 14) | (1U << 15);  // model_begin_ready
        }
        if ((value & (1U << 1)) != 0U) {  // model_begin
            st_->status = (1U << 3) | (1U << 16) | (1U << 19);  // model_loading | layer_ready | prog_ready
        }
        if ((value & (1U << 2)) != 0U) {  // model_layer
            ++st_->layers_written;
            st_->status = (1U << 3) | (1U << 16) | (1U << 19) | (1U << 17);
        }
        if ((value & (1U << 12)) != 0U) {  // model_program
            ++st_->program_words_written;
            st_->status = (1U << 3) | (1U << 19) | (1U << 17);  // model_seal_ready
        }
        if ((value & (1U << 3)) != 0U) {  // model_seal
            if (st_->inject_seal_reject) {
                st_->regs[engine_regs::off::MODEL_SPEC_ERROR / 4] = 0x42U;
                st_->status |= (1U << 10);  // model_error_pending
            } else {
                st_->status = (1U << 4) | (1U << 13) | (1U << 14);  // model_sealed | cmd_ready
            }
        }
        if ((value & (1U << 4)) != 0U) {  // execute
            ++st_->exec_count;
            const uint32_t tag = st_->regs[engine_regs::off::CMD_TAG / 4];
            const uint32_t shape = st_->regs[engine_regs::off::CMD_SHAPE / 4];
            const uint32_t ntok = shape & 0xFU;
            const bool emit_logits = (shape & (1U << 16)) != 0U;
            const uint32_t pos = st_->regs[engine_regs::off::CMD_POSITION_BASE / 4];
            st_->last_exec_tokens = ntok;
            st_->last_exec_pos = pos;

            if (st_->inject_runtime_fault) {
                st_->regs[engine_regs::off::ERROR_CODE_DETAIL / 4] = 0x0003U;
                st_->regs[engine_regs::off::ERROR_LOCATION / 4] = 0x0102U;
                st_->status |= (1U << 8);  // error_pending
                return;
            }
            st_->regs[engine_regs::off::COMMIT_TAG / 4] = st_->inject_bad_tag ? (tag ^ 1U) : tag;
            st_->regs[engine_regs::off::COMMIT_INFO / 4] =
                (ntok & 0xFU) | (((pos + ntok) & 0x1FFFFU) << 4) | (emit_logits ? (1U << 21) : 0U);
            st_->regs[engine_regs::off::CYCLES_LO / 4] = 10'678'000U;
            st_->regs[engine_regs::off::CYCLES_HI / 4] = 0U;

            st_->status |= (1U << 7) | (1U << 18);  // commit_pending | metrics_pending
            if ((shape & (1U << 17)) != 0U && st_->heap) {
                const uint64_t addr = read64(engine_regs::off::CMD_LOGITS_BASE_LO, engine_regs::off::CMD_LOGITS_BASE_HI);
                std::array<uint8_t, 32 * sizeof(float)> bytes{};
                for (uint32_t i = 0; i < 32; ++i) {
                    const float value_at_i = i == st_->next_token ? st_->next_logit : -static_cast<float>(i);
                    write_u32_le(bytes, 4u * i, f32_to_bits(value_at_i));
                }
                CHECK(st_->heap->write(addr, bytes).ok());
            }
            if (emit_logits) {
                const uint32_t err_bit = st_->inject_result_error ? (1U << 26) : 0U;
                st_->regs[engine_regs::off::RESULT_TOKEN_STATUS / 4] = (st_->next_token & 0x3FFFFU) | err_bit;
                st_->regs[engine_regs::off::RESULT_LOGIT / 4] = f32_to_bits(st_->next_logit);
                st_->status |= (1U << 9);  // result_pending
            }
        }
        // Mailbox ACKs (bits 6..11)
        if ((value & (1U << 6)) != 0U) st_->status &= ~(1U << 7);
        if ((value & (1U << 7)) != 0U) st_->status &= ~(1U << 8);
        if ((value & (1U << 8)) != 0U) st_->status &= ~(1U << 9);
        if ((value & (1U << 9)) != 0U) st_->status &= ~(1U << 10);
        if ((value & (1U << 10)) != 0U) st_->status &= ~(1U << 12);
        if ((value & (1U << 11)) != 0U) st_->status &= ~(1U << 18);
    }

private:
    MockEngineState* st_;
};

struct TinyModelBacking {
    EngineModelSpec spec;
    std::vector<uint8_t> emb;
    std::vector<uint8_t> onorm;
    std::vector<uint8_t> wq, wk, wv, wo, wg, wu, wd;
    std::vector<uint8_t> an, qn, kn, fn;
    EngineModelTensors tensors;

    static TinyModelBacking make(EngineWeightFormat fmt) {
        TinyModelBacking b;
        b.spec.spec_id = 1;
        b.spec.layers = 2;
        b.spec.context_length = 64;
        b.spec.model_dim = 128;
        b.spec.ffn_dim = 128;
        b.spec.query_heads = 2;
        b.spec.kv_heads = 1;
        b.spec.head_dim = 64;
        b.spec.vocab_size = 32;
        b.spec.tied_embeddings = true;

        const size_t group = (fmt == EngineWeightFormat::Q1_0) ? 128 : 64;
        auto mat_bytes = [&](uint32_t rows, uint32_t k) {
            return static_cast<size_t>(rows) * (k / group) * 18u;
        };

        b.emb.assign(mat_bytes(b.spec.vocab_size, b.spec.model_dim), 0x55u);
        b.onorm.assign(b.spec.model_dim * 4u, 0x00u);
        b.wq.assign(mat_bytes(b.spec.query_width(), b.spec.model_dim), 0x11u);
        b.wk.assign(mat_bytes(b.spec.kv_width(), b.spec.model_dim), 0x22u);
        b.wv.assign(mat_bytes(b.spec.kv_width(), b.spec.model_dim), 0x33u);
        b.wo.assign(mat_bytes(b.spec.model_dim, b.spec.query_width()), 0x44u);
        b.wg.assign(mat_bytes(b.spec.ffn_dim, b.spec.model_dim), 0x55u);
        b.wu.assign(mat_bytes(b.spec.ffn_dim, b.spec.model_dim), 0x66u);
        b.wd.assign(mat_bytes(b.spec.model_dim, b.spec.ffn_dim), 0x77u);
        b.an.assign(b.spec.model_dim * 4u, 0x00u);
        b.qn.assign(b.spec.head_dim * 4u, 0x00u);
        b.kn.assign(b.spec.head_dim * 4u, 0x00u);
        b.fn.assign(b.spec.model_dim * 4u, 0x00u);

        b.tensors.spec = b.spec;
        b.tensors.format = fmt;
        b.tensors.embedding = b.emb;
        b.tensors.lm_head = b.emb;
        b.tensors.output_norm = b.onorm;
        b.tensors.layers.resize(b.spec.layers);
        for (uint16_t l = 0; l < b.spec.layers; ++l) {
            b.tensors.layers[l] = {b.wq, b.wk, b.wv, b.wo, b.wg, b.wu, b.wd, b.an, b.qn, b.kn, b.fn};
        }
        return b;
    }
};

TEST(packers_rope_and_program) {
    const auto spec = EngineModelSpec::bonsai_1_7b();
    const auto prog = build_qwen3_program(spec);
    CHECK_EQ(prog.size(), static_cast<size_t>(spec.layers) * 8u + 3u);
    CHECK_EQ(prog.front() & 0x1Fu, 0u);  // embed
    CHECK_EQ(prog.back() & 0x1Fu, 14u);  // lm_head

    // Q1_0 4-port pack
    std::vector<uint8_t> q1_src(32 * (256 / 128) * 18, 0x5Au);
    auto packed_q1 = pack_matrix(EngineWeightFormat::Q1_0, 32, 256, q1_src);
    CHECK(packed_q1.ok());
    if (packed_q1) {
        CHECK_EQ(packed_q1->size(), 4u * 320u);
        CHECK_EQ(read_u32_le(*packed_q1, 0), 0x00005A5Au);
        CHECK_EQ(read_u32_le(*packed_q1, 16), 0x5A5A5A5Au);
    }

    // Q2_0 4-port pack
    std::vector<uint8_t> q2_src(16 * (128 / 64) * 18, 0x55u);
    // Port 1 receives row 4, with two FP16 scales in one word.
    write_u32_le(q2_src, 4 * 36, 0x01020304U);
    write_u32_le(q2_src, 4 * 36 + 18, 0xAABBCCDDU);
    auto packed_q2 = pack_matrix(EngineWeightFormat::Q2_0, 16, 128, q2_src);
    CHECK(packed_q2.ok());
    if (packed_q2) {
        CHECK_EQ(packed_q2->size(), 576u);
        CHECK_EQ(read_u32_le(*packed_q2, 144), 0xCCDD0304U);
        CHECK_EQ(read_u32_le(*packed_q2, 160), 0x55550102U);
        CHECK_EQ(read_u32_le(*packed_q2, 224), 0x5555AABBU);
    }
    q2_src.pop_back();
    CHECK(!pack_matrix(EngineWeightFormat::Q2_0, 16, 128, q2_src));

    // Fused GQA QKV + Gate/Up pack
    std::vector<uint8_t> q_s(256 * 18, 0x11u), k_s(128 * 18, 0x22u), v_s(128 * 18, 0x33u);
    auto qkv = pack_fused_qkv(EngineWeightFormat::Q1_0, 2, 1, 128, 128, q_s, k_s, v_s);
    CHECK(qkv.ok());
    if (qkv) {
        CHECK_EQ(qkv->size(), packed_bytes(EngineWeightFormat::Q1_0, 512, 128));
        CHECK_EQ(read_u32_le(*qkv, 0), 0x1111U);
        CHECK_EQ(read_u32_le(*qkv, 16 * 80), 0x2222U);
        CHECK_EQ(read_u32_le(*qkv, 24 * 80), 0x3333U);
    }

    auto gu = pack_fused_gate_up(EngineWeightFormat::Q1_0, 128, 128, k_s, v_s);
    CHECK(gu.ok());
    if (gu) {
        CHECK_EQ(gu->size(), packed_bytes(EngineWeightFormat::Q1_0, 256, 128));
        CHECK_EQ(read_u32_le(*gu, 0), 0x2222U);
        CHECK_EQ(read_u32_le(*gu, 4), 0x3333U);
    }

    // YaRN RoPE table size and pos=0 cos=mscale, sin=0
    EngineModelSpec small = spec;
    small.context_length = 4;
    const auto rope = generate_rope_table(small);
    CHECK_EQ(rope.size(), small.rope_table_bytes());
    const float cos0 = bits_to_f32(read_u32_le(rope, 0));
    const float sin0 = bits_to_f32(read_u32_le(rope, 4));
    CHECK(cos0 > 1.0f);
    CHECK_NEAR(sin0, 0.0f, 1e-6f);
}

TEST(identity_validation_rejects_bad_hardware) {
    MockEngineState st;
    FpgaEngine eng(std::make_unique<MockEngineWindow>(&st), make_mock_ddr_heap(1024 * 1024));
    CHECK(eng.check_identity().ok());
    CHECK_EQ(eng.clk_hz(), 225'000'000U);

    CHECK_EQ(st.writes, 0u);
    st.regs[engine_regs::off::VERSION / 4] = 0x0001000BU;
    CHECK(!eng.check_identity().ok());
    st.regs[engine_regs::off::VERSION / 4] = engine_regs::rst::VERSION;
    st.regs[engine_regs::off::AXI_MASTERS / 4] = 1U;
    CHECK(!eng.check_identity().ok());
    st.regs[engine_regs::off::AXI_MASTERS / 4] = engine_regs::rst::AXI_MASTERS;

    // Corrupt ID
    st.regs[engine_regs::off::ID / 4] ^= 1U;
    CHECK(!eng.check_identity().ok());
    st.regs[engine_regs::off::ID / 4] = engine_regs::rst::ID;

    // Corrupt layout hash
    st.regs[engine_regs::off::LAYOUT_HASH_HI / 4] ^= 0x80U;
    CHECK(!eng.check_identity().ok());
    st.regs[engine_regs::off::LAYOUT_HASH_HI / 4] = engine_regs::rst::LAYOUT_HASH_HI;

    // Zero clock
    st.regs[engine_regs::off::CLK_HZ / 4] = 0U;
    CHECK(!eng.check_identity().ok());
}

TEST(load_seal_and_execute_tokens_end_to_end) {
    MockEngineState st;
    auto backing = TinyModelBacking::make(EngineWeightFormat::Q1_0);
    auto heap = make_mock_ddr_heap(required_ddr_bytes(backing.spec, backing.tensors.format, 64), 0x140000000ULL);
    st.heap = heap.get();
    FpgaEngine eng(std::make_unique<MockEngineWindow>(&st), std::move(heap));
    CHECK(eng.check_identity().ok());
    CHECK(!eng.load_and_seal(backing.tensors, 0));
    CHECK(!eng.load_and_seal(backing.tensors, 65));
    CHECK_EQ(st.writes, 0u);
    auto seal_st = eng.load_and_seal(backing.tensors, /*kv_capacity=*/64);
    CHECK(seal_st.ok());
    CHECK(eng.is_sealed());
    CHECK_EQ(st.layers_written, 2u * 8u);
    CHECK_EQ(st.program_words_written, 2u * 8u + 3u);
    CHECK(eng.ddr_bytes_used() > 0ULL);

    // 1. Prefill 4 tokens (emit_logits=false, capture_metrics=true)
    const uint32_t prefill[4] = {10, 11, 12, 13};
    auto r0 = eng.execute_tokens(0, prefill, /*emit_logits=*/false, /*capture_metrics=*/true);
    CHECK(r0.ok());
    if (r0) {
        CHECK(r0->metrics.valid);
        CHECK_EQ(r0->metrics.total_cycles(), 10'678'000ULL);
        CHECK_EQ(r0->metrics.qkv_rope_cycles(), 1040ULL);
        CHECK_EQ(r0->metrics.weight_axi_r_beats(), 1350ULL);
    }
    if (r0) {
        CHECK_EQ(r0->committed_kv_len, 4u);
        CHECK_EQ(r0->cycles, 10'678'000ULL);
    }
    CHECK_EQ(st.regs[engine_regs::off::CMD_KV_BASE_LO / 4] & 4095U, 0U);
    CHECK_EQ(st.regs[engine_regs::off::CMD_SHAPE / 4], 0x0F04U);
    // All mailboxes should be empty.
    CHECK_EQ(st.status & ((1U << 7) | (1U << 9) | (1U << 18)), 0U);

    // 2. Decode 1 token (emit_logits=true, full FP32 logits DMA on v10!)
    CHECK(eng.has_logits_dma());
    CHECK_EQ(eng.hw_version(), 0x0001000AU);
    const uint32_t dec[1] = {14};
    std::vector<float> logits(backing.spec.vocab_size, -99.0f);
    CHECK(!eng.execute_tokens(4, dec, false, false, logits));
    CHECK(!eng.execute_tokens(4, dec, true, false, std::span(logits).first(31)));
    CHECK(!eng.execute_tokens(4, {}));
    CHECK(!eng.execute_tokens(4, std::array<uint32_t, 9>{}));
    CHECK(!eng.execute_tokens(4, std::array<uint32_t, 1>{32}));
    auto r1 = eng.execute_tokens(4, dec, /*emit_logits=*/true, /*capture_metrics=*/false, logits);
    CHECK(r1.ok());
    if (r1) {
        CHECK_EQ(r1->token, st.next_token);
        CHECK_NEAR(logits[st.next_token], st.next_logit, 1e-5f);
        CHECK_NEAR(logits[1], -1.0f, 1e-5f);
        CHECK_NEAR(logits.back(), -31.0f, 1e-5f);
        CHECK_NEAR(r1->logit, 14.5f, 1e-5f);
        CHECK_EQ(r1->committed_kv_len, 5u);
    }
    // Verify v10 set CMD_SHAPE[17] and a 64B-aligned non-zero CMD_LOGITS_BASE!
    const uint32_t last_shape = st.regs[engine_regs::off::CMD_SHAPE / 4];
    CHECK((last_shape & (1U << 17u)) != 0U);
    const uint64_t lbase =
        static_cast<uint64_t>(st.regs[engine_regs::off::CMD_LOGITS_BASE_LO / 4]) |
        (static_cast<uint64_t>(st.regs[engine_regs::off::CMD_LOGITS_BASE_HI / 4]) << 32u);
    CHECK(lbase > UINT32_MAX);
    CHECK_EQ(lbase & 63ULL, 0ULL);
    CHECK_EQ(st.exec_count, 2u);

    // 3. Reject out-of-range KV position
    auto bad_pos = eng.execute_tokens(64, dec, true);
    CHECK(!bad_pos.ok());
    CHECK_EQ(bad_pos.error().code, ErrorCode::OutOfRange);

    // 4. Backward compatibility with live v9 (0x00010009) bitstreams (no logits DMA)
    MockEngineState st_v9;
    st_v9.regs[engine_regs::off::VERSION / 4] = 0x00010009U;
    FpgaEngine eng_v9(std::make_unique<MockEngineWindow>(&st_v9), make_mock_ddr_heap(8 * 1024 * 1024));
    CHECK(eng_v9.check_identity().ok());
    CHECK(!eng_v9.has_logits_dma());
    CHECK_EQ(eng_v9.hw_version(), 0x00010009U);
    CHECK(eng_v9.load_and_seal(backing.tensors, 64).ok());
    CHECK(!eng_v9.execute_tokens(0, dec, true, false, logits));
    auto top1 = eng_v9.execute_tokens(0, dec);
    CHECK(top1.ok());
    if (top1) CHECK_EQ(top1->token, st_v9.next_token);
    CHECK_EQ(st_v9.exec_count, 1u);
    CHECK_EQ(st_v9.regs[engine_regs::off::CMD_SHAPE / 4], 0x10101U);
}

TEST(model_and_cache_must_fit_before_upload) {
    auto backing = TinyModelBacking::make(EngineWeightFormat::Q2_0);
    const auto required = required_ddr_bytes(backing.spec, backing.tensors.format, 64);
    MockEngineState st;
    FpgaEngine eng(std::make_unique<MockEngineWindow>(&st), make_mock_ddr_heap(required - 1));
    CHECK(eng.check_identity().ok());
    auto seal = eng.load_and_seal(backing.tensors, 64);
    CHECK(!seal);
    if (!seal) CHECK_EQ(seal.error().code, ErrorCode::OutOfMemory);
    CHECK_EQ(eng.ddr_bytes_used(), 0u);
    CHECK_EQ(st.writes, 0u);
}

TEST(fault_injection_bad_tag_runtime_error_and_seal_reject) {
    MockEngineState st;
    FpgaEngine eng(std::make_unique<MockEngineWindow>(&st), make_mock_ddr_heap(8 * 1024 * 1024));
    CHECK(eng.check_identity().ok());
    auto backing = TinyModelBacking::make(EngineWeightFormat::Q2_0);

    // 1. Hardware rejects seal
    st.inject_seal_reject = true;
    auto bad_seal = eng.load_and_seal(backing.tensors, 64);
    CHECK(!bad_seal.ok());
    CHECK(!eng.is_sealed());
    st.inject_seal_reject = false;

    // 2. Clean seal succeeds
    CHECK(eng.load_and_seal(backing.tensors, 64).ok());

    // 3. Bad commit tag fails closed
    st.inject_bad_tag = true;
    const uint32_t tok[1] = {7};
    auto bad_tag = eng.execute_tokens(0, tok, true);
    CHECK(!bad_tag.ok());
    CHECK_EQ(bad_tag.error().code, ErrorCode::ProtocolError);
    st.inject_bad_tag = false;
    CHECK(eng.clear_run().ok());

    // 4. Runtime hardware fault fails closed & recovers
    st.inject_runtime_fault = true;
    auto rt_fault = eng.execute_tokens(0, tok, true);
    CHECK(!rt_fault.ok());
    CHECK_EQ(rt_fault.error().code, ErrorCode::HardwareFault);
    st.inject_runtime_fault = false;

    // 5. Result error bit fails closed
    st.inject_result_error = true;
    auto res_err = eng.execute_tokens(0, tok, true);
    CHECK(!res_err.ok());
    CHECK_EQ(res_err.error().code, ErrorCode::HardwareFault);
    st.inject_result_error = false;

    // 6. Recovery succeeds on next token
    auto ok_res = eng.execute_tokens(0, tok, true);
    CHECK(ok_res.ok());
}

TEST(gguf_v3_reader_roundtrip) {
    // Write a minimal valid GGUF v3 file with 1 tensor to /tmp and parse it back.
    std::vector<uint8_t> buf;
    auto push_u32 = [&](uint32_t v) {
        const size_t o = buf.size();
        buf.resize(o + 4);
        write_u32_le(buf, o, v);
    };
    auto push_u64 = [&](uint64_t v) {
        push_u32(static_cast<uint32_t>(v & 0xFFFFFFFFULL));
        push_u32(static_cast<uint32_t>(v >> 32));
    };
    auto push_str = [&](std::string_view s) {
        push_u64(s.size());
        buf.insert(buf.end(), s.begin(), s.end());
    };

    push_u32(0x46554747U);  // "GGUF"
    push_u32(3U);           // version 3
    push_u64(1ULL);         // n_tensors
    push_u64(1ULL);         // n_kv
    push_str("general.alignment");
    push_u32(4U);           // UINT32
    const size_t align_pos = buf.size();
    push_u32(32U);          // alignment = 32

    // Tensor info: "output_norm.weight", F32 [4]
    push_str("output_norm.weight");
    push_u32(1U);           // n_dims
    const size_t dim_pos = buf.size();
    push_u64(4ULL);         // dim[0]
    push_u32(0U);           // F32
    push_u64(0ULL);         // offset

    while ((buf.size() % 32u) != 0u) buf.push_back(0u);
    for (int i = 0; i < 4; ++i) push_u32(f32_to_bits(1.25f * static_cast<float>(i + 1)));

    auto parse = [&]() -> Result<GgufFile> {
        char path[] = "/tmp/penzai-test-XXXXXX";
        const int fd = ::mkstemp(path);
        if (fd < 0) return Error{ErrorCode::IoFailure, "mkstemp failed"};
        CHECK_EQ(::write(fd, buf.data(), buf.size()), static_cast<ssize_t>(buf.size()));
        ::close(fd);
        auto result = GgufFile::load(path);
        std::remove(path);
        return result;
    };
    auto parsed = parse();
    CHECK(parsed.ok());
    if (parsed) {
        CHECK(!parsed->bind_bonsai_model());
        auto span = parsed->tensor_bytes("output_norm.weight");
        CHECK(span.ok());
        if (span) {
            CHECK_EQ(span->size(), 16u);
            CHECK_NEAR(bits_to_f32(read_u32_le(*span, 0)), 1.25f, 1e-6f);
            CHECK_NEAR(bits_to_f32(read_u32_le(*span, 12)), 5.0f, 1e-6f);
        }
    }
    write_u32_le(buf, align_pos, 0);
    CHECK(!parse());
    write_u32_le(buf, align_pos, 32);
    write_u32_le(buf, dim_pos + 4, 0x40000000U);
    CHECK(!parse());  // A wrapped element count would otherwise be 4.
    write_u32_le(buf, dim_pos + 4, 0);
    buf.pop_back();
    CHECK(!parse());
}

TEST(bonsai_shapes_formats_and_tied_embeddings) {
    // Binding examines descriptors only, so every view can share the largest allocation.
    const auto storage = std::make_unique_for_overwrite<uint8_t[]>(2560u / 64u * 151669u * 18u);
    for (const auto& s : {EngineModelSpec::bonsai_1_7b(), EngineModelSpec::bonsai_4b()}) {
        for (const auto type : {41u, 42u}) {
            TensorMap t;
            auto add = [&](const std::string& name, uint32_t width, uint32_t rows = 1) {
                const size_t bytes = rows == 1 ? width * sizeof(float) : width / (type == 41 ? 128u : 64u) * 18u * rows;
                t[name + ".weight"] = {storage.get(), bytes, rows == 1 ? 0u : type, width, rows};
            };
            add("token_embd", s.model_dim, s.vocab_size);
            add("output_norm", s.model_dim);
            for (uint16_t i = 0; i < s.layers; ++i) {
                const auto prefix = "blk." + std::to_string(i) + ".";
                add(prefix + "attn_q", s.model_dim, s.query_width());
                add(prefix + "attn_k", s.model_dim, s.kv_width());
                add(prefix + "attn_v", s.model_dim, s.kv_width());
                add(prefix + "attn_output", s.query_width(), s.model_dim);
                add(prefix + "ffn_down", s.ffn_dim, s.model_dim);
                add(prefix + "ffn_up", s.model_dim, s.ffn_dim);
                add(prefix + "ffn_gate", s.model_dim, s.ffn_dim);
                add(prefix + "attn_norm", s.model_dim);
                add(prefix + "ffn_norm", s.model_dim);
                add(prefix + "attn_q_norm", s.head_dim);
                add(prefix + "attn_k_norm", s.head_dim);
            }

            auto model = bind_bonsai_model(t);
            CHECK(model.ok());
            if (model) {
                CHECK_EQ(model->spec.spec_id, s.spec_id);
                CHECK_EQ(model->format, type == 41 ? EngineWeightFormat::Q1_0 : EngineWeightFormat::Q2_0);
                CHECK_EQ(model->embedding.data(), model->lm_head.data());
            }
            const auto reject = [&](const std::string& name, auto mutate) {
                auto bad = t;
                mutate(bad.at(name));
                CHECK(!bind_bonsai_model(bad));
            };
            reject("token_embd.weight", [](auto& x) { x.ne0 = 512; });
            reject("token_embd.weight", [](auto& x) { x.type = 142; });
            reject("blk.0.ffn_down.weight", [](auto& x) { std::swap(x.ne0, x.ne1); });
            reject("blk.1.attn_k_norm.weight", [](auto& x) { x.type = 1; });
            reject("blk.0.attn_q.weight", [](auto& x) { --x.nbytes; });
            reject("output_norm.weight", [](auto& x) { x.data = nullptr; });
            t["output.weight"] = t.at("token_embd.weight");
            CHECK(!bind_bonsai_model(t));
            t.erase("output.weight");
            t.erase("blk.27.ffn_gate.weight");
            CHECK(!bind_bonsai_model(t));
        }
    }
}

}  // namespace

PENZAI_TEST_MAIN("test_engine")
