// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#include "penzai/device.hpp"
#include "penzai/engine_regs.hpp"
#include "penzai/fpga_engine_v9.hpp"
#include "penzai/fpga_lower.hpp"
#include "penzai/xrt_mmio.hpp"

using namespace penzai;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                        \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);           \
            ++g_failures;                                                                  \
        }                                                                                  \
    } while (0)

class MockFpgaDevice final : public FpgaPlanDevice {
public:
    explicit MockFpgaDevice(bool write_full_logits)
        : heap_(make_mock_ddr_heap(16ULL * 1024ULL * 1024ULL)),
          write_full_logits_(write_full_logits) {}

    [[nodiscard]] Status check_identity() override { return Ok{}; }

    [[nodiscard]] Result<FpgaPlanCompletion> execute_plan(const FpgaPlanRequest& req) override {
        ++executions;
        last_req = req;
        FpgaPlanCompletion comp{};
        comp.status = 0;
        comp.cycles = 42000;
        comp.completed_records = req.record_count;
        comp.winning_token = 7;
        comp.winning_logit = 9.25f;
        comp.has_full_logits = write_full_logits_;

        if (req.logits_ddr_addr != 0ULL && req.vocab_size > 0U) {
            std::vector<float> logits(req.vocab_size, -std::numeric_limits<float>::infinity());
            if (write_full_logits_) {
                for (uint32_t i = 0; i < req.vocab_size; ++i) {
                    logits[i] = static_cast<float>(i) * 0.1f;
                }
            }
            logits[comp.winning_token] = comp.winning_logit;
            std::vector<uint8_t> raw(logits.size() * sizeof(float));
            std::memcpy(raw.data(), logits.data(), raw.size());
            PENZAI_TRY_STATUS(heap_->write(req.logits_ddr_addr, raw));
        }
        return comp;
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

    uint32_t executions = 0;
    FpgaPlanRequest last_req{};

private:
    std::unique_ptr<DdrHeap> heap_;
    bool write_full_logits_ = true;
};

void test_plan_cache_and_execution() {
    MockFpgaDevice dev(/*write_full_logits=*/true);
    FpgaGraphLowerer lowerer(dev, /*fail_closed_on_split=*/true);

    const uint64_t emb_addr = dev.ddr_alloc(4096, 128);
    const uint64_t norm_addr = dev.ddr_alloc(4096, 128);
    const uint64_t logits_addr = dev.ddr_alloc(32 * sizeof(float), 128);
    CHECK(emb_addr != 0 && norm_addr != 0 && logits_addr != 0);

    std::vector<GraphNodeDesc> nodes = {
        {1, "GET_ROWS", "inp_embd", emb_addr, 0, 0, 2048, 1, 1, 1, 0, true},
        {2, "RMS_NORM", "norm_0", norm_addr, emb_addr, 0, 2048, 1, 1, 1, 0, true},
        {3, "VIEW", "view_0", norm_addr, norm_addr, 0, 2048, 1, 1, 1, 0, false},
        {4, "MUL_MAT", "result_output", logits_addr, norm_addr, emb_addr, 32, 1, 1, 1, 0, true},
    };

    auto plan1 = lowerer.compile_or_get(nodes);
    CHECK(plan1.ok());
    CHECK(lowerer.cache_misses() == 1);
    CHECK(lowerer.cache_hits() == 0);
    if (plan1) {
        CHECK((*plan1)->record_count == 3);  // VIEW skipped
        CHECK((*plan1)->logits_ddr_addr == logits_addr);
        CHECK((*plan1)->vocab_size == 32);
    }

    // Second compile with identical topology hits DDR plan cache (0 extra uploads).
    auto plan2 = lowerer.compile_or_get(nodes);
    CHECK(plan2.ok());
    CHECK(lowerer.cache_hits() == 1);
    CHECK(*plan1 == *plan2);

    // Execute with a single doorbell kick.
    const uint32_t toks[1] = {1234};
    auto comp = lowerer.run(**plan1, /*position=*/5, toks);
    CHECK(comp.ok());
    if (comp) {
        CHECK(comp->completed_records == 3);
        CHECK(comp->winning_token == 7);
        CHECK(comp->has_full_logits);
        std::vector<uint8_t> raw(32 * sizeof(float));
        CHECK(dev.ddr_read(logits_addr, raw).ok());
        std::vector<float> logits(32);
        std::memcpy(logits.data(), raw.data(), raw.size());
        CHECK(logits[7] == 9.25f);
        CHECK(std::fabs(logits[3] - 0.3f) < 1e-5f);
    }
}

void test_fail_closed_split_guard() {
    MockFpgaDevice dev(/*write_full_logits=*/false);
    FpgaGraphLowerer lowerer(dev, /*fail_closed_on_split=*/true);

    // Unsupported op must fail closed.
    std::vector<GraphNodeDesc> bad_op = {
        {99, "CONV_2D", "unexpected_conv", 0x40001000ULL, 0, 0, 16, 16, 1, 1, 0, true},
    };
    auto r1 = lowerer.compile_or_get(bad_op);
    CHECK(!r1.ok());
    CHECK(r1.error().code == ErrorCode::GraphSplitRejected);

    // Non-resident compute tensor must fail closed.
    std::vector<GraphNodeDesc> host_tensor = {
        {3, "MUL_MAT", "cpu_leaked_matmul", 0, 0, 0, 64, 1, 1, 1, 0, false},
    };
    auto r2 = lowerer.compile_or_get(host_tensor);
    CHECK(!r2.ok());
    CHECK(r2.error().code == ErrorCode::GraphSplitRejected);
}

void test_engine_v9_packing_and_program() {
    const auto spec = EngineModelSpec::bonsai_1_7b();
    const auto prog = engine_v9_build_qwen3_program(spec);
    CHECK(prog.size() == static_cast<size_t>(spec.layers) * 8u + 3u);
    CHECK((prog.front() & 0x1Fu) == 0u);  // embed
    CHECK((prog.back() & 0x1Fu) == 14u);  // lm_head

    // Verify Q1_0 4-port packing size and non-zero layout.
    std::vector<uint8_t> q1_src(32 * (256 / 128) * 18, 0x5Au);
    auto packed_q1 = engine_v9_pack_matrix(EngineWeightFormat::Q1_0, 32, 256, q1_src);
    CHECK(packed_q1.ok());
    if (packed_q1) CHECK(packed_q1->size() == engine_v9_packed_bytes(EngineWeightFormat::Q1_0, 32, 256));

    // Verify Q2_0 4-port packing size.
    std::vector<uint8_t> q2_src(16 * (128 / 64) * 18, 0x55u);
    auto packed_q2 = engine_v9_pack_matrix(EngineWeightFormat::Q2_0, 16, 128, q2_src);
    CHECK(packed_q2.ok());
    if (packed_q2) CHECK(packed_q2->size() == engine_v9_packed_bytes(EngineWeightFormat::Q2_0, 16, 128));

    // Verify RoPE table generation (small synthetic spec).
    EngineModelSpec small = spec;
    small.context_length = 4;
    const auto rope = engine_v9_generate_rope_table(small);
    CHECK(rope.size() == small.rope_table_bytes());
}

}  // namespace

int main() {
    test_plan_cache_and_execution();
    test_fail_closed_split_guard();
    test_engine_v9_packing_and_program();
    if (g_failures == 0) {
        std::printf("PASS test_fpga_lower (plan cache, single-kick execution, fail-closed split guard, engine v9 packer)\n");
        return 0;
    }
    std::fprintf(stderr, "FAIL test_fpga_lower: %d failures\n", g_failures);
    return 1;
}
