// SPDX-License-Identifier: Apache-2.0
// Zero-patch ggml_backend_reg_t dynamic plugin for upstream llama.cpp v1.1.0+.
// Exports ONLY `ggml_backend_init` and `ggml_backend_score` with C linkage and -fvisibility=hidden.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <string_view>
#include <vector>

#include "ggml-backend-impl.h"
#include "ggml.h"
#include "ggml_buffer.hpp"
#include "penzai/device.hpp"
#include "penzai/fpga_lower.hpp"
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
    std::unique_ptr<FpgaGraphLowerer> fpga_lowerer;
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
    delete ctx;
    delete backend;
}

enum ggml_status run_asic_mul_mat(PenzaiBackendContext& ctx, ggml_tensor* dst) {
    const ggml_tensor* src0 = dst->src[0];  // Weights [K, N_out] (ggml ne[0]=K, ne[1]=N_out)
    const ggml_tensor* src1 = dst->src[1];  // Activations [K, M] (ggml ne[0]=K, ne[1]=M)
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

    // Look up or lazily repack GGUF weights once per tensor pointer.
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

    // Quantize FP32 activations X[M, K] into K32 INT8 + FP16 scales.
    const auto* act_ptr = static_cast<const float*>(src1->data);
    auto qacts = quantize_activations_k32(std::span<const float>(act_ptr, static_cast<size_t>(m) * k_in), m, k_in);
    if (!qacts) {
        std::fprintf(stderr, "penzai: quantize_activations_k32 failed: %s\n", qacts.error().message.c_str());
        return GGML_STATUS_FAILED;
    }

    auto* dst_ptr = static_cast<float*>(dst->data);
    AsicTiler tiler(*ctx.asic_client, /*enable_ping_pong=*/true);
    auto metrics = tiler.execute_projection(*proj, *qacts, std::span<float>(dst_ptr, static_cast<size_t>(m) * n_out));
    if (!metrics) {
        std::fprintf(stderr, "penzai: execute_projection failed: %s\n", metrics.error().message.c_str());
        return GGML_STATUS_FAILED;
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status run_fpga_cgraph(PenzaiBackendContext& ctx, ggml_cgraph* cgraph) {
    if (ctx.fpga_lowerer == nullptr || cgraph == nullptr) return GGML_STATUS_FAILED;
    const int n_nodes = ggml_graph_n_nodes(cgraph);
    std::vector<GraphNodeDesc> nodes;
    nodes.reserve(static_cast<size_t>(n_nodes));

    for (int i = 0; i < n_nodes; ++i) {
        ggml_tensor* t = ggml_graph_node(cgraph, i);
        if (t == nullptr) continue;
        GraphNodeDesc d{};
        d.op_code = static_cast<uint32_t>(t->op);
        d.op_name = ggml_op_name(t->op);
        d.tensor_name = ggml_get_name(t);
        d.dst_ddr_addr = tensor_fpga_ddr_addr(t);
        d.src0_ddr_addr = (t->src[0] != nullptr) ? tensor_fpga_ddr_addr(t->src[0]) : 0ULL;
        d.src1_ddr_addr = (t->src[1] != nullptr) ? tensor_fpga_ddr_addr(t->src[1]) : 0ULL;
        d.ne0 = static_cast<uint32_t>(t->ne[0]);
        d.ne1 = static_cast<uint32_t>(t->ne[1]);
        d.ne2 = static_cast<uint32_t>(t->ne[2]);
        d.ne3 = static_cast<uint32_t>(t->ne[3]);
        d.dtype = static_cast<uint32_t>(t->type);
        d.resident_on_fpga = (d.dst_ddr_addr != 0ULL);
        nodes.push_back(std::move(d));
    }

    auto plan = ctx.fpga_lowerer->compile_or_get(nodes);
    if (!plan) {
        std::fprintf(stderr, "penzai(fpga): %s\n", plan.error().message.c_str());
        return GGML_STATUS_FAILED;
    }

    const uint32_t tok_ids[1] = {0u};
    auto comp = ctx.fpga_lowerer->run(**plan, /*position=*/0u, tok_ids);
    if (!comp) {
        std::fprintf(stderr, "penzai(fpga): execute_plan failed: %s\n", comp.error().message.c_str());
        return GGML_STATUS_FAILED;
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
        case BackendMode::CpuRef: return "Penzai GF180 Profile-2 Rev 2 (CPU Reference Emulator)";
        case BackendMode::AsicSim: return "Penzai GF180 Profile-2 Rev 2 (Verilator RTL Co-Sim)";
        case BackendMode::AsicKr260: return "Penzai GF180 Profile-2 Rev 2 (KR260 ASIC Bridge)";
        case BackendMode::FpgaPlan: return "Penzai KR260 Resident Command-Plan FPGA Accelerator";
    }
    return "Penzai Accelerator";
}

void penzai_dev_get_memory(ggml_backend_dev_t dev, size_t* free_bytes, size_t* total_bytes) {
    auto* ctx = static_cast<PenzaiDeviceContext*>(dev->context);
    if (ctx != nullptr && ctx->mode == BackendMode::FpgaPlan) {
        *free_bytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
        *total_bytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
    } else {
        *free_bytes = 512ULL * 1024ULL * 1024ULL;
        *total_bytes = 512ULL * 1024ULL * 1024ULL;
    }
}

enum ggml_backend_dev_type penzai_dev_get_type(ggml_backend_dev_t dev) {
    auto* ctx = static_cast<PenzaiDeviceContext*>(dev->context);
    if (ctx != nullptr && ctx->mode == BackendMode::FpgaPlan) {
        return GGML_BACKEND_DEVICE_TYPE_GPU;  // Whole-graph offload target
    }
    return GGML_BACKEND_DEVICE_TYPE_ACCEL;  // Co-processor claiming MUL_MAT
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
        if (dev_ctx->fpga_device == nullptr) {
            auto fpga = open_kr260_fpga_device(dev_ctx->mmio_base != 0ULL ? dev_ctx->mmio_base : 0xA0000000ULL);
            if (!fpga) {
                std::fprintf(stderr, "penzai(fpga): open_kr260_fpga_device failed: %s\n",
                             fpga.error().message.c_str());
                delete bctx;
                return nullptr;
            }
            dev_ctx->fpga_device = std::move(*fpga);
        }
        bctx->fpga_lowerer = std::make_unique<FpgaGraphLowerer>(*dev_ctx->fpga_device, /*fail_closed=*/true);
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
    return backend;
}

ggml_backend_buffer_type_t penzai_dev_get_buffer_type(ggml_backend_dev_t dev) {
    return get_penzai_buffer_type(dev);
}

bool penzai_dev_supports_op(ggml_backend_dev_t dev, const ggml_tensor* op) {
    auto* ctx = static_cast<PenzaiDeviceContext*>(dev->context);
    if (ctx == nullptr || op == nullptr) return false;

    if (ctx->mode == BackendMode::FpgaPlan) {
        switch (op->op) {
            case GGML_OP_NONE:
            case GGML_OP_DUP:
            case GGML_OP_ADD:
            case GGML_OP_MUL:
            case GGML_OP_RMS_NORM:
            case GGML_OP_MUL_MAT:
            case GGML_OP_CPY:
            case GGML_OP_CONT:
            case GGML_OP_RESHAPE:
            case GGML_OP_VIEW:
            case GGML_OP_PERMUTE:
            case GGML_OP_TRANSPOSE:
            case GGML_OP_GET_ROWS:
            case GGML_OP_SET_ROWS:
            case GGML_OP_SOFT_MAX:
            case GGML_OP_ROPE:
            case GGML_OP_FLASH_ATTN_EXT:
            case GGML_OP_UNARY:
            case GGML_OP_GLU:
                return true;
            default:
                return false;
        }
    }

    // ASIC modes: claim 2D GGML_OP_MUL_MAT for Q1_0 / Q2_0 / Q4_0 / Q8_0 weights -> F32 output.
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
    auto* ctx = static_cast<PenzaiDeviceContext*>(dev->context);
    if (ctx != nullptr && ctx->mode != BackendMode::FpgaPlan) {
        return ggml_backend_buft_is_host(buft);
    }
    return false;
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
