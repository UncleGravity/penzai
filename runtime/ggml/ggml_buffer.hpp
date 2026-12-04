// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

#include "ggml-backend-impl.h"
#include "penzai/device.hpp"
#include "penzai/fpga_engine_v9.hpp"
#include "penzai/packing.hpp"

namespace penzai::ggml_plugin {

enum class BackendMode : uint8_t {
    CpuRef,
    AsicSim,
    AsicKr260,
    FpgaPlan,
};

struct RecordedTensor {
    const void* data = nullptr;
    size_t nbytes = 0;
    uint32_t type = 0;
    int64_t ne0 = 0;
    int64_t ne1 = 0;
};

// Shared device context owned by the Penzai ggml_backend_dev.
struct PenzaiDeviceContext {
    BackendMode mode = BackendMode::CpuRef;
    uint64_t mmio_base = 0;

    // For FPGA mode: KR260 resident engine v9/v10 controller (owns packed XRT DDR weights & KV arena).
    std::unique_ptr<FpgaEngineV9> fpga_engine;
    std::atomic<uint32_t> active_backends{0};
    std::atomic<bool> fpga_sealed{false};

    // Recorded model tensors loaded into Penzai buffers via set_tensor (used to seal engine v9 once).
    std::mutex tensor_mu;
    std::unordered_map<std::string, RecordedTensor> model_tensors;

    // Cache of pre-packed Profile-2 Rev 2 weight projections keyed by tensor data pointer.
    std::mutex pack_cache_mu;
    std::unordered_map<const void*, std::shared_ptr<PackedProjection>> pack_cache;

    void record_tensor(const ggml_tensor* tensor) {
        if (tensor == nullptr || tensor->data == nullptr) return;
        const char* nm = ggml_get_name(tensor);
        if (nm == nullptr || nm[0] == '\0') return;
        std::lock_guard<std::mutex> lk(tensor_mu);
        model_tensors[nm] = RecordedTensor{
            tensor->data,
            ggml_nbytes(tensor),
            static_cast<uint32_t>(tensor->type),
            tensor->ne[0],
            tensor->ne[1],
        };
    }

    void invalidate_packed(const void* data_ptr) {
        std::lock_guard<std::mutex> lk(pack_cache_mu);
        pack_cache.erase(data_ptr);
    }
};

// Returns the singleton Penzai buffer type bound to the given device.
ggml_backend_buffer_type_t get_penzai_buffer_type(ggml_backend_dev_t dev);

// Checks if a ggml_backend_buffer_t belongs to the Penzai buffer type.
bool is_penzai_buffer(ggml_backend_buffer_t buf) noexcept;

}  // namespace penzai::ggml_plugin
