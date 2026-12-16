// SPDX-License-Identifier: Apache-2.0
// Zero-patch ggml_backend_reg_t dynamic plugin for upstream llama.cpp v1.1.0+.
// Exports ONLY `ggml_backend_init` and `ggml_backend_score` with C linkage and -fvisibility=hidden.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <string_view>
#include <vector>

#include "ggml-backend-impl.h"
#include "ggml.h"
#include "ggml_buffer.hpp"
#include "penzai/device.hpp"
#include "penzai/fpga_engine_v9.hpp"
#include "penzai/packing.hpp"
#include "penzai/types.hpp"

namespace penzai::ggml_plugin {

namespace {

// Unique 16-byte GUID identifying the Penzai backend.
ggml_guid_t penzai_guid() noexcept {
    static ggml_guid guid = {
        0x50, 0x45, 0x4E, 0x5A, 0x41, 0x49, 0x56, 0x32,
        0x50, 0x52, 0x4F, 0x46, 0x32, 0x52, 0x32, 0x01,
    };
    return &guid;
}

BackendMode select_mode_from_env() noexcept {
    const char* env = std::getenv("PENZAI_BACKEND");
    if (env == nullptr || env[0] == '\0') {
#if defined(PENZAI_WITH_VERILATOR)
        return BackendMode::AsicSim;
#else
        return BackendMode::CpuRef;
#endif
    }
    const std::string_view v(env);
    if (v == "cpu-ref" || v == "cpu") return BackendMode::CpuRef;
    if (v == "asic-sim" || v == "verilator") return BackendMode::AsicSim;
    if (v == "asic" || v == "kr260-asic") return BackendMode::AsicKr260;
    if (v == "fpga" || v == "kr260-fpga") return BackendMode::FpgaPlan;
    return BackendMode::CpuRef;
}

bool map_ggml_weight_type(ggml_type t, WeightFormat& out_fmt, uint32_t& out_k_align) noexcept {
    switch (t) {
        case GGML_TYPE_Q1_0:
            out_fmt = WeightFormat::Q1_0;
            out_k_align = 128u;
            return true;
        case GGML_TYPE_Q2_0:
            out_fmt = WeightFormat::Q2_0;
            out_k_align = 64u;
            return true;
        case GGML_TYPE_Q4_0:
            out_fmt = WeightFormat::Q4_0;
            out_k_align = 32u;
            return true;
        case GGML_TYPE_Q8_0:
            out_fmt = WeightFormat::Q8_0;
            out_k_align = 32u;
            return true;
        default:
            return false;
    }
}

struct PenzaiBackendContext {
    PenzaiDeviceContext* dev_ctx = nullptr;
    std::unique_ptr<AsicClient> asic_client;
    uint32_t fpga_kv_pos = 0;
};

const char* penzai_backend_get_name(ggml_backend_t backend) {
    auto* ctx = static_cast<PenzaiBackendContext*>(backend->context);
    if (ctx != nullptr && ctx->dev_ctx != nullptr) {
        switch (ctx->dev_ctx->mode) {
            case BackendMode::CpuRef: return "Penzai(cpu-ref)";
            case BackendMode::AsicSim: return "Penzai(asic-sim)";
            case BackendMode::AsicKr260: return "Penzai(asic)";
            case BackendMode::FpgaPlan: return "Penzai(fpga)";
        }
    }
    return "Penzai";
}

void penzai_backend_free(ggml_backend_t backend) {
    auto* ctx = static_cast<PenzaiBackendContext*>(backend->context);
    if (ctx != nullptr && ctx->dev_ctx != nullptr) {
        if (ctx->dev_ctx->active_backends.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
            ctx->dev_ctx->fpga_sealed.store(false, std::memory_order_release);
            // Release XRT BO / device before process exit so libxrt_coreutil static teardown never races.
            ctx->dev_ctx->fpga_engine.reset();
        }
    }
    delete ctx;
    delete backend;
}

// ==================== ASIC Co-Processor MUL_MAT Path ====================

enum ggml_status run_asic_mul_mat(PenzaiBackendContext& ctx, ggml_tensor* dst) {
    const ggml_tensor* src0 = dst->src[0];
    const ggml_tensor* src1 = dst->src[1];
    if (src0 == nullptr || src1 == nullptr || src0->data == nullptr || src1->data == nullptr ||
        dst->data == nullptr) {
        return GGML_STATUS_FAILED;
    }

    WeightFormat fmt = WeightFormat::Q4_0;
    uint32_t k_align = 32u;
    if (!map_ggml_weight_type(src0->type, fmt, k_align)) {
        return GGML_STATUS_FAILED;
    }

    const uint32_t k_in = static_cast<uint32_t>(src0->ne[0]);
    const uint32_t n_out = static_cast<uint32_t>(src0->ne[1]);
    const uint32_t m = static_cast<uint32_t>(src1->ne[1]);
    if (k_in == 0 || n_out == 0 || m == 0 || (k_in % k_align) != 0) {
        return GGML_STATUS_FAILED;
    }

    std::shared_ptr<PackedProjection> proj;
    {
        std::lock_guard<std::mutex> lk(ctx.dev_ctx->pack_cache_mu);
        auto it = ctx.dev_ctx->pack_cache.find(src0->data);
        if (it != ctx.dev_ctx->pack_cache.end() && it->second->n_out == n_out &&
            it->second->k_in == k_in && it->second->wformat == fmt) {
            proj = it->second;
        }
    }
    if (!proj) {
        const size_t raw_bytes = ggml_nbytes(src0);
        const auto* raw_ptr = static_cast<const uint8_t*>(src0->data);
        auto packed = repack_gguf_tensor(std::span<const uint8_t>(raw_ptr, raw_bytes), n_out, k_in, fmt);
        if (!packed) {
            std::fprintf(stderr, "penzai: repack_gguf_tensor failed: %s\n", packed.error().message.c_str());
            return GGML_STATUS_FAILED;
        }
        proj = std::make_shared<PackedProjection>(std::move(*packed));
        std::lock_guard<std::mutex> lk(ctx.dev_ctx->pack_cache_mu);
        ctx.dev_ctx->pack_cache[src0->data] = proj;
    }

    const auto* act_ptr = static_cast<const float*>(src1->data);
    auto qacts = quantize_activations_k32(std::span<const float>(act_ptr, static_cast<size_t>(m) * k_in), m, k_in);
    if (!qacts) {
        std::fprintf(stderr, "penzai: quantize_activations_k32 failed: %s\n", qacts.error().message.c_str());
        return GGML_STATUS_FAILED;
    }

    auto* dst_ptr = static_cast<float*>(dst->data);
    AsicTiler tiler(*ctx.asic_client, /*overlap_weights=*/false, /*collect_stats=*/false);
    auto metrics = tiler.execute_projection(*proj, *qacts, std::span<float>(dst_ptr, static_cast<size_t>(m) * n_out));
    if (!metrics) {
        std::fprintf(stderr, "penzai: execute_projection failed: %s\n", metrics.error().message.c_str());
        return GGML_STATUS_FAILED;
    }
    return GGML_STATUS_SUCCESS;
}

// ==================== KR260 Resident FPGA Engine v9 Whole-Graph Path ====================

bool seal_fpga_engine_from_cgraph(PenzaiDeviceContext& dev_ctx, ggml_cgraph* cgraph) {
    // Capture any tensor pointers reachable from cgraph in case llama.cpp mmap'd or set them directly.
    const int n_nodes = ggml_graph_n_nodes(cgraph);
    for (int i = 0; i < n_nodes; ++i) {
        ggml_tensor* node = ggml_graph_node(cgraph, i);
        if (node == nullptr) continue;
        dev_ctx.record_tensor(node);
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (node->src[s] != nullptr) dev_ctx.record_tensor(node->src[s]);
        }
    }

    std::lock_guard<std::mutex> lk(dev_ctx.tensor_mu);
    auto lookup = [&](const std::string& name) -> Result<std::span<const uint8_t>> {
        auto it = dev_ctx.model_tensors.find(name);
        if (it == dev_ctx.model_tensors.end() || it->second.data == nullptr) {
            return Error{ErrorCode::InvalidArgument, "missing tensor for FPGA seal: " + name};
        }
        return std::span<const uint8_t>(static_cast<const uint8_t*>(it->second.data), it->second.nbytes);
    };

    auto emb_it = dev_ctx.model_tensors.find("token_embd.weight");
    if (emb_it == dev_ctx.model_tensors.end()) {
        std::fprintf(stderr, "penzai(fpga): token_embd.weight not found in model tensors\n");
        return false;
    }

    EngineModelSpec spec = (emb_it->second.ne0 == 2560) ? EngineModelSpec::bonsai_4b()
                                                        : EngineModelSpec::bonsai_1_7b();
    const EngineWeightFormat fmt = (emb_it->second.type == static_cast<uint32_t>(GGML_TYPE_Q2_0))
                                       ? EngineWeightFormat::Q2_0
                                       : EngineWeightFormat::Q1_0;

    EngineModelTensors mt{};
    mt.spec = spec;
    mt.format = fmt;
    auto emb = lookup("token_embd.weight");
    auto onorm = lookup("output_norm.weight");
    if (!emb || !onorm) {
        std::fprintf(stderr, "penzai(fpga): missing global tensors\n");
        return false;
    }
    mt.embedding = *emb;
    mt.lm_head = spec.tied_embeddings ? *emb : *lookup("output.weight");
    mt.output_norm = *onorm;
    mt.layers.resize(spec.layers);

    for (uint16_t l = 0; l < spec.layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        auto wq = lookup(p + "attn_q.weight");
        auto wk = lookup(p + "attn_k.weight");
        auto wv = lookup(p + "attn_v.weight");
        auto wo = lookup(p + "attn_output.weight");
        auto wg = lookup(p + "ffn_gate.weight");
        auto wu = lookup(p + "ffn_up.weight");
        auto wd = lookup(p + "ffn_down.weight");
        auto an = lookup(p + "attn_norm.weight");
        auto qn = lookup(p + "attn_q_norm.weight");
        auto kn = lookup(p + "attn_k_norm.weight");
        auto fn = lookup(p + "ffn_norm.weight");
        if (!wq || !wk || !wv || !wo || !wg || !wu || !wd || !an || !qn || !kn || !fn) {
            std::fprintf(stderr, "penzai(fpga): missing layer %u tensors\n", l);
            return false;
        }
        mt.layers[l] = {*wq, *wk, *wv, *wo, *wg, *wu, *wd, *an, *qn, *kn, *fn};
    }

    uint32_t kv_cap = 4096u;
    if (const char* env_kv = std::getenv("PENZAI_KV_CAPACITY"); env_kv != nullptr && env_kv[0] != '\0') {
        kv_cap = static_cast<uint32_t>(std::strtoul(env_kv, nullptr, 0));
    }

    if (auto st = dev_ctx.fpga_engine->load_and_seal(mt, kv_cap); !st) {
        std::fprintf(stderr, "penzai(fpga): load_and_seal failed: %s\n", st.error().message.c_str());
        return false;
    }
    dev_ctx.fpga_sealed.store(true, std::memory_order_release);
    std::fprintf(stderr, "penzai(fpga): sealed engine v%u (%.2f MHz, %.1f MiB DDR, kv=%u, logits=%s)\n",
                 dev_ctx.fpga_engine->hw_version() & 0xFFFFu,
                 static_cast<double>(dev_ctx.fpga_engine->clk_hz()) / 1e6,
                 static_cast<double>(dev_ctx.fpga_engine->ddr_bytes_used()) / (1024.0 * 1024.0),
                 kv_cap,
                 dev_ctx.fpga_engine->has_logits_dma() ? "fp32-dma" : "top1-shim");
    return true;
}

struct FpgaGraphEndpoints {
    const ggml_tensor* inp_tokens = nullptr;
    const ggml_tensor* inp_pos = nullptr;
    ggml_tensor* result_output = nullptr;
};

FpgaGraphEndpoints find_fpga_graph_endpoints(ggml_cgraph* cgraph, uint32_t spec_vocab) noexcept {
    FpgaGraphEndpoints ep{};
    ep.inp_tokens = ggml_graph_get_tensor(cgraph, "inp_tokens");
    ep.inp_pos = ggml_graph_get_tensor(cgraph, "inp_pos");
    ep.result_output = ggml_graph_get_tensor(cgraph, "result_output");
    if (ep.inp_tokens != nullptr && ep.inp_pos != nullptr && ep.result_output != nullptr) {
        return ep;
    }
    ggml_tensor* fallback_output = nullptr;
    const int n_nodes = ggml_graph_n_nodes(cgraph);
    for (int i = 0; i < n_nodes; ++i) {
        ggml_tensor* node = ggml_graph_node(cgraph, i);
        if (node == nullptr) continue;
        const std::string_view nm(ggml_get_name(node));
        if (ep.inp_tokens == nullptr && nm == "inp_tokens") ep.inp_tokens = node;
        if (ep.inp_pos == nullptr && nm == "inp_pos") ep.inp_pos = node;
        if (ep.result_output == nullptr && nm == "result_output") ep.result_output = node;
        if (node->type == GGML_TYPE_F32 && static_cast<uint32_t>(node->ne[0]) == spec_vocab) {
            fallback_output = node;
        }
        if (ep.inp_tokens == nullptr || ep.inp_pos == nullptr) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor* src = node->src[s];
                if (src == nullptr) continue;
                const std::string_view snm(ggml_get_name(src));
                if (ep.inp_tokens == nullptr && snm == "inp_tokens") ep.inp_tokens = src;
                if (ep.inp_pos == nullptr && snm == "inp_pos") ep.inp_pos = src;
            }
        }
    }
    if (ep.result_output == nullptr) ep.result_output = fallback_output;
    return ep;
}

enum ggml_status run_fpga_cgraph(PenzaiBackendContext& ctx, ggml_cgraph* cgraph) {
    if (ctx.dev_ctx == nullptr || ctx.dev_ctx->fpga_engine == nullptr || cgraph == nullptr) {
        return GGML_STATUS_FAILED;
    }
    if (!ctx.dev_ctx->fpga_engine->is_sealed()) {
        if (!seal_fpga_engine_from_cgraph(*ctx.dev_ctx, cgraph)) {
            return GGML_STATUS_FAILED;
        }
    }

    const uint32_t spec_vocab = ctx.dev_ctx->fpga_engine->spec().vocab_size;
    const FpgaGraphEndpoints ep = find_fpga_graph_endpoints(cgraph, spec_vocab);
    const ggml_tensor* inp_tokens = ep.inp_tokens;
    const ggml_tensor* inp_pos = ep.inp_pos;
    ggml_tensor* result_output = ep.result_output;

    if (inp_tokens == nullptr || inp_tokens->data == nullptr || inp_pos == nullptr || inp_pos->data == nullptr) {
        std::fprintf(stderr, "penzai(fpga): fail-closed — inp_tokens/inp_pos missing from cgraph\n");
        return GGML_STATUS_FAILED;
    }

    const uint32_t n_tokens = static_cast<uint32_t>(inp_tokens->ne[0]);
    const auto* tok_i32 = static_cast<const int32_t*>(inp_tokens->data);
    const auto* pos_i32 = static_cast<const int32_t*>(inp_pos->data);
    if (n_tokens == 0 || pos_i32[0] < 0) {
        return GGML_STATUS_FAILED;
    }

    const uint32_t base_pos = static_cast<uint32_t>(pos_i32[0]);
    if (base_pos == 0u) {
        if (auto st = ctx.dev_ctx->fpga_engine->clear_run(); !st) {
            std::fprintf(stderr, "penzai(fpga): clear_run failed: %s\n", st.error().message.c_str());
            return GGML_STATUS_FAILED;
        }
        ctx.fpga_kv_pos = 0u;
    } else if (base_pos > ctx.fpga_kv_pos) {
        // Forward gap past written KV history is invalid; prefix reuse (base_pos <= fpga_kv_pos) is native.
        std::fprintf(stderr,
                     "penzai(fpga): KV gap detected (got pos=%u > hw_kv=%u); "
                     "run llama-server with --parallel 1 --no-context-shift\n",
                     base_pos, ctx.fpga_kv_pos);
        return GGML_STATUS_FAILED;
    }

    std::array<uint32_t, 8> stack_tokens{};
    std::vector<uint32_t> heap_tokens;
    uint32_t* tok_u32 = stack_tokens.data();
    if (n_tokens > stack_tokens.size()) {
        heap_tokens.resize(n_tokens);
        tok_u32 = heap_tokens.data();
    }
    for (uint32_t i = 0; i < n_tokens; ++i) {
        tok_u32[i] = static_cast<uint32_t>(tok_i32[i]);
    }

    const bool has_out_buf =
        result_output != nullptr &&
        result_output->data != nullptr &&
        result_output->type == GGML_TYPE_F32;
    const bool use_full_logits = ctx.dev_ctx->fpga_engine->has_logits_dma() && has_out_buf;

    // Zero-copy fast path: stream full FP32 logits directly into the final row of result_output->data
    // when its stride matches spec_vocab (eliminates 1.2 MiB of temp alloc/fill/copy per token on A53).
    std::vector<float> full_logits_scratch;
    std::span<float> logits_dst{};
    if (use_full_logits) {
        const uint32_t vocab = static_cast<uint32_t>(result_output->ne[0]);
        const uint32_t n_rows = static_cast<uint32_t>(std::max<int64_t>(1, result_output->ne[1]));
        const size_t last_row = static_cast<size_t>(n_rows - 1u) * vocab;
        if (vocab == spec_vocab) {
            logits_dst = std::span<float>(static_cast<float*>(result_output->data) + last_row, spec_vocab);
        } else {
            full_logits_scratch.resize(spec_vocab);
            logits_dst = std::span<float>(full_logits_scratch);
        }
    }

    EngineStepResult final_step{};
    uint32_t offset = 0;
    while (offset < n_tokens) {
        const uint32_t chunk = std::min<uint32_t>(8u, n_tokens - offset);
        const bool is_last = (offset + chunk == n_tokens);
        const bool emit_logits = is_last && (result_output != nullptr);
        auto step = ctx.dev_ctx->fpga_engine->execute_tokens(
            base_pos + offset,
            std::span<const uint32_t>(tok_u32 + offset, chunk),
            emit_logits,
            /*capture_metrics=*/false,
            (emit_logits && use_full_logits) ? logits_dst : std::span<float>{});
        if (!step) {
            std::fprintf(stderr, "penzai(fpga): execute_tokens failed at pos=%u: %s\n",
                         base_pos + offset, step.error().message.c_str());
            return GGML_STATUS_FAILED;
        }
        if (is_last) final_step = *step;
        offset += chunk;
    }
    ctx.fpga_kv_pos = base_pos + n_tokens;

    if (has_out_buf) {
        const uint32_t vocab = static_cast<uint32_t>(result_output->ne[0]);
        const uint32_t n_rows = static_cast<uint32_t>(std::max<int64_t>(1, result_output->ne[1]));
        auto* out_f32 = static_cast<float*>(result_output->data);
        const float neg_inf = -std::numeric_limits<float>::infinity();
        const size_t last_row = static_cast<size_t>(n_rows - 1u) * vocab;
        if (use_full_logits) {
            if (last_row > 0u) {
                std::fill(out_f32, out_f32 + last_row, neg_inf);
            }
            if (!full_logits_scratch.empty()) {
                const size_t copy_n = std::min<size_t>(vocab, full_logits_scratch.size());
                std::memcpy(out_f32 + last_row, full_logits_scratch.data(), copy_n * sizeof(float));
                if (copy_n < vocab) {
                    std::fill(out_f32 + last_row + copy_n, out_f32 + last_row + vocab, neg_inf);
                }
            }
        } else {
            const size_t total = static_cast<size_t>(vocab) * n_rows;
            std::fill(out_f32, out_f32 + total, neg_inf);
            if (final_step.token < vocab) {
                out_f32[last_row + final_step.token] = final_step.logit;
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status penzai_backend_graph_compute(ggml_backend_t backend, ggml_cgraph* cgraph) {
    auto* ctx = static_cast<PenzaiBackendContext*>(backend->context);
    if (ctx == nullptr || ctx->dev_ctx == nullptr || cgraph == nullptr) {
        return GGML_STATUS_FAILED;
    }

    if (ctx->dev_ctx->mode == BackendMode::FpgaPlan) {
        return run_fpga_cgraph(*ctx, cgraph);
    }

    const int n_nodes = ggml_graph_n_nodes(cgraph);
    for (int i = 0; i < n_nodes; ++i) {
        ggml_tensor* node = ggml_graph_node(cgraph, i);
        if (node == nullptr || node->op == GGML_OP_NONE) continue;
        if (node->op == GGML_OP_MUL_MAT) {
            const enum ggml_status st = run_asic_mul_mat(*ctx, node);
            if (st != GGML_STATUS_SUCCESS) return st;
        } else {
            return GGML_STATUS_FAILED;
        }
    }
    return GGML_STATUS_SUCCESS;
}

// ==================== Device Interface ====================

const char* penzai_dev_get_name(ggml_backend_dev_t dev) {
    auto* ctx = static_cast<PenzaiDeviceContext*>(dev->context);
    if (ctx != nullptr && ctx->mode == BackendMode::FpgaPlan) return "PenzaiFPGA0";
    return "PenzaiASIC0";
}

const char* penzai_dev_get_description(ggml_backend_dev_t dev) {
    auto* ctx = static_cast<PenzaiDeviceContext*>(dev->context);
    if (ctx == nullptr) return "Penzai Accelerator";
    switch (ctx->mode) {
        case BackendMode::CpuRef: return "Penzai GF180 Profile-2 Rev 3 (CPU Reference Emulator)";
        case BackendMode::AsicSim: return "Penzai GF180 Profile-2 Rev 3 (Verilator RTL Co-Sim)";
        case BackendMode::AsicKr260: return "Penzai GF180 Profile-2 Rev 3 (KR260 ASIC Bridge)";
        case BackendMode::FpgaPlan: return "Penzai KR260 Resident Engine v9/v10 FPGA Accelerator";
    }
    return "Penzai Accelerator";
}

void penzai_dev_get_memory(ggml_backend_dev_t dev, size_t* free_bytes, size_t* total_bytes) {
    auto* ctx = static_cast<PenzaiDeviceContext*>(dev->context);
    if (ctx != nullptr && ctx->mode == BackendMode::FpgaPlan) {
        *free_bytes = 1500ULL * 1024ULL * 1024ULL;
        *total_bytes = 1500ULL * 1024ULL * 1024ULL;
    } else {
        *free_bytes = 512ULL * 1024ULL * 1024ULL;
        *total_bytes = 512ULL * 1024ULL * 1024ULL;
    }
}

enum ggml_backend_dev_type penzai_dev_get_type(ggml_backend_dev_t dev) {
    auto* ctx = static_cast<PenzaiDeviceContext*>(dev->context);
    if (ctx != nullptr && ctx->mode == BackendMode::FpgaPlan) {
        return GGML_BACKEND_DEVICE_TYPE_GPU;
    }
    return GGML_BACKEND_DEVICE_TYPE_ACCEL;
}

void penzai_dev_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props* props) {
    props->name = penzai_dev_get_name(dev);
    props->description = penzai_dev_get_description(dev);
    penzai_dev_get_memory(dev, &props->memory_free, &props->memory_total);
    props->type = penzai_dev_get_type(dev);
    props->device_id = nullptr;
    props->caps.async = false;
    props->caps.host_buffer = false;
    props->caps.buffer_from_host_ptr = false;
    props->caps.events = false;
}

ggml_backend_t penzai_dev_init_backend(ggml_backend_dev_t dev, const char*) {
    auto* dev_ctx = static_cast<PenzaiDeviceContext*>(dev->context);
    if (dev_ctx == nullptr) return nullptr;

    auto* bctx = new (std::nothrow) PenzaiBackendContext();
    if (bctx == nullptr) return nullptr;
    bctx->dev_ctx = dev_ctx;

    if (dev_ctx->mode == BackendMode::FpgaPlan) {
        if (dev_ctx->fpga_engine == nullptr) {
            auto eng = FpgaEngineV9::open_kr260(dev_ctx->mmio_base != 0ULL ? dev_ctx->mmio_base : 0xA0000000ULL);
            if (!eng) {
                std::fprintf(stderr, "penzai(fpga): open_kr260 failed: %s\n", eng.error().message.c_str());
                delete bctx;
                return nullptr;
            }
            dev_ctx->fpga_engine = std::move(*eng);
        }
    } else {
        std::unique_ptr<WireTransport> tr;
        if (dev_ctx->mode == BackendMode::CpuRef) {
            tr = make_cpu_ref_transport();
        } else if (dev_ctx->mode == BackendMode::AsicSim) {
            auto r = make_verilator_asic_transport();
            if (!r) {
                std::fprintf(stderr, "penzai(asic-sim): %s\n", r.error().message.c_str());
                delete bctx;
                return nullptr;
            }
            tr = std::move(*r);
        } else {
            auto r = make_kr260_asic_transport(dev_ctx->mmio_base != 0ULL ? dev_ctx->mmio_base : 0xA0010000ULL);
            if (!r) {
                std::fprintf(stderr, "penzai(asic): %s\n", r.error().message.c_str());
                delete bctx;
                return nullptr;
            }
            tr = std::move(*r);
        }
        bctx->asic_client = std::make_unique<AsicClient>(std::move(tr));
        if (auto st = bctx->asic_client->reset(); !st) {
            std::fprintf(stderr, "penzai: ASIC reset failed: %s\n", st.error().message.c_str());
            delete bctx;
            return nullptr;
        }
    }

    auto* backend = new (std::nothrow) ggml_backend{};
    if (backend == nullptr) {
        delete bctx;
        return nullptr;
    }
    backend->guid = penzai_guid();
    backend->iface.get_name = penzai_backend_get_name;
    backend->iface.free = penzai_backend_free;
    backend->iface.graph_compute = penzai_backend_graph_compute;
    backend->device = dev;
    backend->context = bctx;
    dev_ctx->active_backends.fetch_add(1u, std::memory_order_acq_rel);
    return backend;
}

ggml_backend_buffer_type_t penzai_dev_get_buffer_type(ggml_backend_dev_t dev) {
    return get_penzai_buffer_type(dev);
}

bool penzai_dev_supports_op(ggml_backend_dev_t dev, const ggml_tensor* op) {
    auto* ctx = static_cast<PenzaiDeviceContext*>(dev->context);
    if (ctx == nullptr || op == nullptr) return false;

    if (ctx->mode == BackendMode::FpgaPlan) {
        // Claim the entire Qwen3/Bonsai transformer graph so ggml_backend_sched
        // hands one unsplit cgraph to run_fpga_cgraph().
        return true;
    }

    if (op->op != GGML_OP_MUL_MAT || op->type != GGML_TYPE_F32) return false;
    const ggml_tensor* src0 = op->src[0];
    const ggml_tensor* src1 = op->src[1];
    if (src0 == nullptr || src1 == nullptr) return false;
    if (src1->type != GGML_TYPE_F32) return false;
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) return false;
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) return false;

    WeightFormat fmt = WeightFormat::Q4_0;
    uint32_t k_align = 32u;
    if (!map_ggml_weight_type(src0->type, fmt, k_align)) return false;
    if (src0->ne[0] <= 0 || (static_cast<uint64_t>(src0->ne[0]) % k_align) != 0ULL) return false;
    return true;
}

bool penzai_dev_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    if (buft == get_penzai_buffer_type(dev)) return true;
    return ggml_backend_buft_is_host(buft);
}

bool penzai_dev_offload_op(ggml_backend_dev_t dev, const ggml_tensor* op) {
    return penzai_dev_supports_op(dev, op);
}

// ==================== Registry Singleton ====================

const char* penzai_reg_get_name(ggml_backend_reg_t) { return "Penzai"; }
size_t penzai_reg_get_device_count(ggml_backend_reg_t) { return 1; }

ggml_backend_dev_t penzai_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    if (index != 0) return nullptr;
    return static_cast<ggml_backend_dev_t>(reg->context);
}

ggml_backend_reg_t penzai_backend_reg() {
    static PenzaiDeviceContext dev_ctx{};
    static ggml_backend_device dev{};
    static ggml_backend_reg reg{};
    static bool initialized = false;
    if (!initialized) {
        dev_ctx.mode = select_mode_from_env();
        if (const char* mmio = std::getenv("PENZAI_MMIO_BASE"); mmio != nullptr && mmio[0] != '\0') {
            dev_ctx.mmio_base = std::strtoull(mmio, nullptr, 0);
        }

        reg.api_version = GGML_BACKEND_API_VERSION;
        reg.iface.get_name = penzai_reg_get_name;
        reg.iface.get_device_count = penzai_reg_get_device_count;
        reg.iface.get_device = penzai_reg_get_device;
        reg.context = &dev;

        dev.iface.get_name = penzai_dev_get_name;
        dev.iface.get_description = penzai_dev_get_description;
        dev.iface.get_memory = penzai_dev_get_memory;
        dev.iface.get_type = penzai_dev_get_type;
        dev.iface.get_props = penzai_dev_get_props;
        dev.iface.init_backend = penzai_dev_init_backend;
        dev.iface.get_buffer_type = penzai_dev_get_buffer_type;
        dev.iface.supports_op = penzai_dev_supports_op;
        dev.iface.supports_buft = penzai_dev_supports_buft;
        dev.iface.offload_op = penzai_dev_offload_op;
        dev.reg = &reg;
        dev.context = &dev_ctx;

        initialized = true;
    }
    return &reg;
}

}  // namespace

}  // namespace penzai::ggml_plugin

extern "C" {

__attribute__((visibility("default")))
ggml_backend_reg_t ggml_backend_init(void) {
    return penzai::ggml_plugin::penzai_backend_reg();
}

__attribute__((visibility("default")))
int ggml_backend_score(void) {
    return 100;
}

}  // extern "C"
