// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>

#include "ggml-backend-impl.h"
#include "penzai/device.hpp"
#include "penzai/packing.hpp"

namespace penzai::ggml_plugin {

enum class BackendMode : uint8_t {
    CpuRef,
    AsicSim,
    AsicKr260,
    FpgaPlan,
};

// Shared device context owned by the Penzai ggml_backend_dev.
struct PenzaiDeviceContext {
    BackendMode mode = BackendMode::CpuRef;
    uint64_t mmio_base = 0;

    // For FPGA mode: physically-addressable DDR + MMIO plan engine.
    std::unique_ptr<FpgaPlanDevice> fpga_device;

    // Cache of pre-packed Profile-2 Rev 2 weight projections keyed by tensor data pointer.
    // Repacked once on model load / first use, then reused with zero overhead on every token!
    std::mutex pack_cache_mu;
    std::unordered_map<const void*, std::shared_ptr<PackedProjection>> pack_cache;

    void invalidate_packed(const void* data_ptr) {
        std::lock_guard<std::mutex> lk(pack_cache_mu);
        pack_cache.erase(data_ptr);
    }
};

// Returns the singleton Penzai buffer type bound to the given device.
ggml_backend_buffer_type_t get_penzai_buffer_type(ggml_backend_dev_t dev);

// Checks if a ggml_backend_buffer_t belongs to the Penzai buffer type.
bool is_penzai_buffer(ggml_backend_buffer_t buf) noexcept;

// Resolves a tensor's FPGA physical DDR address (returns 0 if not in FPGA DDR).
uint64_t tensor_fpga_ddr_addr(const ggml_tensor* tensor) noexcept;

}  // namespace penzai::ggml_plugin
