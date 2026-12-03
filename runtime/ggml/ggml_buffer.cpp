// SPDX-License-Identifier: Apache-2.0
#include "ggml_buffer.hpp"

#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>

namespace penzai::ggml_plugin {

namespace {

constexpr size_t kBufferAlign = 128;

struct PenzaiBufferContext {
    PenzaiDeviceContext* dev_ctx = nullptr;
    bool is_fpga_ddr = false;
    uint64_t ddr_base = 0;
    void* host_base = nullptr;
    size_t size = 0;
};

void penzai_buf_free(ggml_backend_buffer_t buffer) {
    auto* ctx = static_cast<PenzaiBufferContext*>(buffer->context);
    if (ctx != nullptr) {
        if (ctx->is_fpga_ddr && ctx->dev_ctx != nullptr && ctx->dev_ctx->fpga_device != nullptr &&
            ctx->ddr_base != 0ULL) {
            ctx->dev_ctx->fpga_device->ddr_free(ctx->ddr_base);
        } else if (ctx->host_base != nullptr) {
            std::free(ctx->host_base);
        }
        delete ctx;
    }
}

void* penzai_buf_get_base(ggml_backend_buffer_t buffer) {
    auto* ctx = static_cast<PenzaiBufferContext*>(buffer->context);
    if (ctx == nullptr) return nullptr;
    if (ctx->is_fpga_ddr) {
        // Encode the physical DDR base address as the opaque ggml tensor data base pointer
        // so ggml_alloc computes tensor->data = ddr_base + offset automatically.
        return reinterpret_cast<void*>(static_cast<uintptr_t>(ctx->ddr_base));
    }
    return ctx->host_base;
}

void penzai_buf_memset_tensor(
    ggml_backend_buffer_t buffer,
    ggml_tensor* tensor,
    uint8_t value,
    size_t offset,
    size_t size) {
    auto* ctx = static_cast<PenzaiBufferContext*>(buffer->context);
    if (ctx == nullptr || size == 0) return;
    if (ctx->is_fpga_ddr && ctx->dev_ctx->fpga_device != nullptr) {
        const uint64_t addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(tensor->data)) + offset;
        std::vector<uint8_t> zeros(size, value);
        (void)ctx->dev_ctx->fpga_device->ddr_write(addr, zeros);
    } else if (tensor->data != nullptr) {
        std::memset(static_cast<uint8_t*>(tensor->data) + offset, value, size);
        ctx->dev_ctx->invalidate_packed(tensor->data);
    }
}

void penzai_buf_set_tensor(
    ggml_backend_buffer_t buffer,
    ggml_tensor* tensor,
    const void* data,
    size_t offset,
    size_t size) {
    auto* ctx = static_cast<PenzaiBufferContext*>(buffer->context);
    if (ctx == nullptr || size == 0 || data == nullptr) return;
    if (ctx->is_fpga_ddr && ctx->dev_ctx->fpga_device != nullptr) {
        const uint64_t addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(tensor->data)) + offset;
        const auto* src = static_cast<const uint8_t*>(data);
        (void)ctx->dev_ctx->fpga_device->ddr_write(addr, std::span<const uint8_t>(src, size));
    } else if (tensor->data != nullptr) {
        std::memcpy(static_cast<uint8_t*>(tensor->data) + offset, data, size);
        ctx->dev_ctx->invalidate_packed(tensor->data);
    }
}

void penzai_buf_get_tensor(
    ggml_backend_buffer_t buffer,
    const ggml_tensor* tensor,
    void* data,
    size_t offset,
    size_t size) {
    auto* ctx = static_cast<PenzaiBufferContext*>(buffer->context);
    if (ctx == nullptr || size == 0 || data == nullptr) return;
    if (ctx->is_fpga_ddr && ctx->dev_ctx->fpga_device != nullptr) {
        const uint64_t addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(tensor->data)) + offset;
        auto* dst = static_cast<uint8_t*>(data);
        (void)ctx->dev_ctx->fpga_device->ddr_read(addr, std::span<uint8_t>(dst, size));
    } else if (tensor->data != nullptr) {
        std::memcpy(data, static_cast<const uint8_t*>(tensor->data) + offset, size);
    }
}

void penzai_buf_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto* ctx = static_cast<PenzaiBufferContext*>(buffer->context);
    if (ctx == nullptr || ctx->size == 0) return;
    if (ctx->is_fpga_ddr && ctx->dev_ctx->fpga_device != nullptr) {
        std::vector<uint8_t> chunk(std::min<size_t>(ctx->size, 1024ULL * 1024ULL), value);
        for (size_t off = 0; off < ctx->size; off += chunk.size()) {
            const size_t n = std::min(chunk.size(), ctx->size - off);
            (void)ctx->dev_ctx->fpga_device->ddr_write(
                ctx->ddr_base + off, std::span<const uint8_t>(chunk.data(), n));
        }
    } else if (ctx->host_base != nullptr) {
        std::memset(ctx->host_base, value, ctx->size);
    }
}

const char* penzai_buft_get_name(ggml_backend_buffer_type_t buft) {
    auto* dev_ctx = static_cast<PenzaiDeviceContext*>(buft->context);
    if (dev_ctx != nullptr && dev_ctx->mode == BackendMode::FpgaPlan) {
        return "Penzai_FPGA_DDR";
    }
    return "Penzai_ASIC";
}

ggml_backend_buffer_t penzai_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto* dev_ctx = static_cast<PenzaiDeviceContext*>(buft->context);
    if (dev_ctx == nullptr) return nullptr;

    auto* ctx = new (std::nothrow) PenzaiBufferContext();
    if (ctx == nullptr) return nullptr;
    ctx->dev_ctx = dev_ctx;
    ctx->size = size;

    const size_t alloc_bytes = (size == 0) ? kBufferAlign : ((size + kBufferAlign - 1) & ~(kBufferAlign - 1));
    if (dev_ctx->mode == BackendMode::FpgaPlan && dev_ctx->fpga_device != nullptr) {
        ctx->is_fpga_ddr = true;
        ctx->ddr_base = dev_ctx->fpga_device->ddr_alloc(alloc_bytes, kBufferAlign);
        if (ctx->ddr_base == 0ULL) {
            delete ctx;
            return nullptr;
        }
    } else {
        ctx->is_fpga_ddr = false;
        void* ptr = nullptr;
        if (::posix_memalign(&ptr, kBufferAlign, alloc_bytes) != 0 || ptr == nullptr) {
            delete ctx;
            return nullptr;
        }
        std::memset(ptr, 0, alloc_bytes);
        ctx->host_base = ptr;
    }

    ggml_backend_buffer_i iface{};
    iface.free_buffer = penzai_buf_free;
    iface.get_base = penzai_buf_get_base;
    iface.memset_tensor = penzai_buf_memset_tensor;
    iface.set_tensor = penzai_buf_set_tensor;
    iface.get_tensor = penzai_buf_get_tensor;
    iface.clear = penzai_buf_clear;

    return ggml_backend_buffer_init(buft, iface, ctx, size);
}

size_t penzai_buft_get_alignment(ggml_backend_buffer_type_t) {
    return kBufferAlign;
}

bool penzai_buft_is_host(ggml_backend_buffer_type_t buft) {
    auto* dev_ctx = static_cast<PenzaiDeviceContext*>(buft->context);
    if (dev_ctx != nullptr && dev_ctx->mode == BackendMode::FpgaPlan) {
        return false;
    }
    return true;
}

}  // namespace

ggml_backend_buffer_type_t get_penzai_buffer_type(ggml_backend_dev_t dev) {
    static ggml_backend_buffer_type buft{};
    static bool initialized = false;
    if (!initialized) {
        buft.iface.get_name = penzai_buft_get_name;
        buft.iface.alloc_buffer = penzai_buft_alloc_buffer;
        buft.iface.get_alignment = penzai_buft_get_alignment;
        buft.iface.is_host = penzai_buft_is_host;
        buft.device = dev;
        buft.context = dev != nullptr ? dev->context : nullptr;
        initialized = true;
    }
    return &buft;
}

bool is_penzai_buffer(ggml_backend_buffer_t buf) noexcept {
    if (buf == nullptr || buf->buft == nullptr) return false;
    return buf->buft->iface.alloc_buffer == penzai_buft_alloc_buffer;
}

uint64_t tensor_fpga_ddr_addr(const ggml_tensor* tensor) noexcept {
    if (tensor == nullptr || tensor->buffer == nullptr || !is_penzai_buffer(tensor->buffer)) {
        return 0ULL;
    }
    auto* ctx = static_cast<const PenzaiBufferContext*>(tensor->buffer->context);
    if (ctx == nullptr || !ctx->is_fpga_ddr) return 0ULL;
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(tensor->data));
}

}  // namespace penzai::ggml_plugin
