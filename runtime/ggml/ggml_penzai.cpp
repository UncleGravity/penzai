// SPDX-License-Identifier: Apache-2.0
// Dynamic backend for stock llama.cpp. Registration does not touch the board.
#include <atomic>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <new>
#include <string_view>

#include "ggml-backend-impl.h"
#include "ggml_graph.hpp"
#include "penzai/engine.hpp"

namespace penzai::ggml_plugin {
namespace {

struct Backend {
    std::unique_ptr<FpgaEngine> engine;
    uint32_t capacity = 4096;
    uint32_t kv_length = 0;
};

// The resident engine has one model and one KV history.
std::atomic_flag in_use{};

Status compute(Backend& state, ggml_cgraph* graph) {
    auto& engine = *state.engine;
    if (!engine.is_sealed()) {
        auto model = bind_graph_model(graph);
        if (!model) return model.error();
        auto batch = read_batch(graph, model->spec, state.capacity, 0);
        if (!batch) return batch.error();
        if (auto status = engine.load_and_seal(*model, state.capacity); !status) return status;
        std::fprintf(stderr, "penzai: sealed engine v%u (%.2f MHz, %.1f MiB DDR, kv=%u, logits=%s)\n",
                     engine.hw_version() & 0xffffu, static_cast<double>(engine.clk_hz()) / 1e6,
                     static_cast<double>(engine.ddr_bytes_used()) / (1024.0 * 1024.0),
                     state.capacity, engine.has_logits_dma() ? "fp32-dma" : "top1");
        return execute_batch(engine, *batch, state.kv_length);
    }
    auto batch = read_batch(graph, engine.spec(), state.capacity, state.kv_length);
    if (!batch) return batch.error();
    return execute_batch(engine, *batch, state.kv_length);
}

enum ggml_status graph_compute(ggml_backend_t backend, ggml_cgraph* graph) {
    if (!graph) return GGML_STATUS_FAILED;
    auto status = compute(*static_cast<Backend*>(backend->context), graph);
    if (!status) {
        std::fprintf(stderr, "penzai: %s\n", status.error().message.c_str());
        return GGML_STATUS_FAILED;
    }
    return GGML_STATUS_SUCCESS;
}

void free_backend(ggml_backend_t backend) {
    delete static_cast<Backend*>(backend->context);
    delete backend;
    in_use.clear();
}

bool read_option(const char* name, auto& value) {
    const char* env = std::getenv(name);
    if (!env || !*env) return true;
    std::string_view text(env);
    const bool hex = text.starts_with("0x") || text.starts_with("0X");
    if (hex) text.remove_prefix(2);
    const char* end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value, hex ? 16 : 10);
    if (result.ec == std::errc{} && result.ptr == end && value != 0) return true;
    std::fprintf(stderr, "penzai: invalid %s=%s\n", name, env);
    return false;
}

ggml_backend_t init_backend(ggml_backend_dev_t device, const char*) {
    std::unique_ptr<Backend> state(new (std::nothrow) Backend{});
    std::unique_ptr<ggml_backend> backend(new (std::nothrow) ggml_backend{});
    if (!state || !backend) return nullptr;

    uint64_t base = engine_regs::kKernelBaseAddr;
    if (!read_option("PENZAI_MMIO_BASE", base) || !read_option("PENZAI_KV_CAPACITY", state->capacity)) {
        return nullptr;
    }
    if (in_use.test_and_set()) {
        std::fprintf(stderr, "penzai: only one active context is supported on PenzaiFPGA0\n");
        return nullptr;
    }
    auto engine = FpgaEngine::open_kr260(base);
    if (!engine) {
        in_use.clear();
        std::fprintf(stderr, "penzai: open_kr260 failed: %s\n", engine.error().message.c_str());
        return nullptr;
    }
    state->engine = std::move(*engine);

    static ggml_guid guid = {
        0x50, 0x45, 0x4e, 0x5a, 0x41, 0x49, 0x56, 0x32,
        0x50, 0x52, 0x4f, 0x46, 0x32, 0x52, 0x32, 0x01,
    };
    backend->guid = &guid;
    backend->iface.get_name = [](ggml_backend_t) { return "Penzai(fpga)"; };
    backend->iface.free = free_backend;
    backend->iface.graph_compute = graph_compute;
    backend->device = device;
    backend->context = state.release();
    return backend.release();
}

// Keep ggml's standard host allocation and transfer callbacks. The FPGA packs
// the weights once into its own DDR when the first complete graph arrives.
ggml_backend_buffer_type_t buffer_type(ggml_backend_dev_t device) {
    static ggml_backend_buffer_type type = [device] {
        auto host = *ggml_backend_cpu_buffer_type();
        host.iface.get_name = [](ggml_backend_buffer_type_t) { return "Penzai_FPGA"; };
        host.device = device;
        return host;
    }();
    return &type;
}

// Keep the Qwen3 graph on one device, while leaving sampling on the host.
// Individual operations are never submitted to the FPGA independently.
bool supports_op(ggml_backend_dev_t, const ggml_tensor* node) {
    if (!node) return false;
    switch (node->op) {
        case GGML_OP_NONE:
        case GGML_OP_DUP:  // llama.cpp keeps an inactive embedding branch in the graph.
        case GGML_OP_VIEW:
        case GGML_OP_RESHAPE:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_CPY:
        case GGML_OP_CONT:
        case GGML_OP_GET_ROWS:
        case GGML_OP_SET_ROWS:
        case GGML_OP_MUL_MAT:
        case GGML_OP_ADD:
        case GGML_OP_MUL:
        case GGML_OP_RMS_NORM:
        case GGML_OP_ROPE:
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_SOFT_MAX:
        case GGML_OP_GLU:
            return true;
        default:
            return false;
    }
}

struct Registration {
    ggml_backend_reg reg{};
    ggml_backend_device dev{};

    Registration() {
        reg.api_version = GGML_BACKEND_API_VERSION;
        reg.iface.get_name = [](ggml_backend_reg_t) { return "Penzai"; };
        reg.iface.get_device_count = [](ggml_backend_reg_t) -> size_t { return 1; };
        reg.iface.get_device = [](ggml_backend_reg_t r, size_t i) {
            return i == 0 ? static_cast<ggml_backend_dev_t>(r->context) : nullptr;
        };
        reg.context = &dev;

        dev.reg = &reg;
        dev.iface.get_name = [](ggml_backend_dev_t) { return "PenzaiFPGA0"; };
        dev.iface.get_description = [](ggml_backend_dev_t) { return "Penzai KR260 resident FPGA engine v9/v10"; };
        dev.iface.get_memory = [](ggml_backend_dev_t, size_t* available, size_t* total) {
            *available = *total = kDefaultHeapBytes;
        };
        dev.iface.get_type = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; };
        dev.iface.get_props = [](ggml_backend_dev_t d, ggml_backend_dev_props* props) {
            *props = {};
            props->name = d->iface.get_name(d);
            props->description = d->iface.get_description(d);
            d->iface.get_memory(d, &props->memory_free, &props->memory_total);
            props->type = d->iface.get_type(d);
        };
        dev.iface.init_backend = init_backend;
        dev.iface.get_buffer_type = buffer_type;
        dev.iface.supports_op = supports_op;
        dev.iface.offload_op = supports_op;
        dev.iface.supports_buft = [](ggml_backend_dev_t, ggml_backend_buffer_type_t type) {
            return type && ggml_backend_buft_is_host(type);
        };
    }
};

}  // namespace
}  // namespace penzai::ggml_plugin

extern "C" __attribute__((visibility("default"))) ggml_backend_reg_t ggml_backend_init() {
    static penzai::ggml_plugin::Registration registration;
    return &registration.reg;
}

extern "C" __attribute__((visibility("default"))) int ggml_backend_score() {
    return 100;
}
