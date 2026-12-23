// SPDX-License-Identifier: Apache-2.0
#include "ggml_buffer.hpp"

#include <cstdlib>
#include <cstring>
#include <new>
#include <span>
#include <utility>

namespace penzai::ggml_plugin {

namespace {

constexpr size_t kBufferAlign = 128;

struct PenzaiBufferContext {
    PenzaiDeviceContext* dev_ctx = nullptr;
    void* host_base = nullptr;
    size_t size = 0;

    std::mutex mu;
    std::unordered_map<const void*, std::shared_ptr<const PackedProjection>> packed;

    void invalidate(const ggml_tensor* tensor) {
        // ggml flattens nested views onto the owning tensor.
        packed.erase((tensor->view_src ? tensor->view_src : tensor)->data);
    }
};

void penzai_buf_free(ggml_backend_buffer_t buffer) {
    auto* ctx = static_cast<PenzaiBufferContext*>(buffer->context);
    if (ctx != nullptr) {
        if (ctx->host_base != nullptr) {
            std::free(ctx->host_base);
        }
        delete ctx;
    }
}

void* penzai_buf_get_base(ggml_backend_buffer_t buffer) {
    auto* ctx = static_cast<PenzaiBufferContext*>(buffer->context);
    return (ctx != nullptr) ? ctx->host_base : nullptr;
}

void penzai_buf_memset_tensor(
    ggml_backend_buffer_t buffer,
    ggml_tensor* tensor,
    uint8_t value,
    size_t offset,
    size_t size) {
    auto* ctx = static_cast<PenzaiBufferContext*>(buffer->context);
    if (ctx == nullptr || size == 0 || tensor == nullptr || tensor->data == nullptr) return;
    std::lock_guard lock(ctx->mu);
    std::memset(static_cast<uint8_t*>(tensor->data) + offset, value, size);
    ctx->invalidate(tensor);
}

void penzai_buf_set_tensor(
    ggml_backend_buffer_t buffer,
    ggml_tensor* tensor,
    const void* data,
    size_t offset,
    size_t size) {
    auto* ctx = static_cast<PenzaiBufferContext*>(buffer->context);
    if (ctx == nullptr || size == 0 || data == nullptr || tensor == nullptr || tensor->data == nullptr) return;
    {
        std::lock_guard lock(ctx->mu);
        std::memcpy(static_cast<uint8_t*>(tensor->data) + offset, data, size);
        ctx->invalidate(tensor);
    }
    if (ctx->dev_ctx->mode == BackendMode::FpgaPlan &&
        !ctx->dev_ctx->fpga_sealed.load(std::memory_order_relaxed)) {
        ctx->dev_ctx->record_tensor(tensor);
    }
}

void penzai_buf_get_tensor(
    ggml_backend_buffer_t,
    const ggml_tensor* tensor,
    void* data,
    size_t offset,
    size_t size) {
    if (size == 0 || data == nullptr || tensor == nullptr || tensor->data == nullptr) return;
    std::memcpy(data, static_cast<const uint8_t*>(tensor->data) + offset, size);
}

void penzai_buf_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto* ctx = static_cast<PenzaiBufferContext*>(buffer->context);
    if (ctx == nullptr || ctx->size == 0 || ctx->host_base == nullptr) return;
    std::lock_guard lock(ctx->mu);
    std::memset(ctx->host_base, value, ctx->size);
    ctx->packed.clear();
}

void penzai_buf_reset(ggml_backend_buffer_t buffer) {
    auto* ctx = static_cast<PenzaiBufferContext*>(buffer->context);
    std::lock_guard lock(ctx->mu);
    ctx->packed.clear();
}

const char* penzai_buft_get_name(ggml_backend_buffer_type_t buft) {
    auto* dev_ctx = static_cast<PenzaiDeviceContext*>(buft->context);
    if (dev_ctx != nullptr && dev_ctx->mode == BackendMode::FpgaPlan) {
        return "Penzai_FPGA";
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
    void* ptr = nullptr;
    if (::posix_memalign(&ptr, kBufferAlign, alloc_bytes) != 0 || ptr == nullptr) {
        delete ctx;
        return nullptr;
    }
    std::memset(ptr, 0, alloc_bytes);
    ctx->host_base = ptr;

    ggml_backend_buffer_i iface{};
    iface.free_buffer = penzai_buf_free;
    iface.get_base = penzai_buf_get_base;
    iface.memset_tensor = penzai_buf_memset_tensor;
    iface.set_tensor = penzai_buf_set_tensor;
    iface.get_tensor = penzai_buf_get_tensor;
    iface.clear = penzai_buf_clear;
    iface.reset = penzai_buf_reset;

    return ggml_backend_buffer_init(buft, iface, ctx, size);
}

size_t penzai_buft_get_alignment(ggml_backend_buffer_type_t) {
    return kBufferAlign;
}

bool penzai_buft_is_host(ggml_backend_buffer_type_t buft) {
    // A host destination lets ggml copy non-host sources directly into raw
    // storage, bypassing the ASIC weight cache's invalidation hooks.
    const auto* ctx = static_cast<const PenzaiDeviceContext*>(buft->context);
    return ctx && ctx->mode == BackendMode::FpgaPlan;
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

Result<std::shared_ptr<const PackedProjection>> packed_weights(
    const ggml_tensor* tensor, WeightFormat fmt, const DeviceInfo& info) {
    const auto n = static_cast<uint32_t>(tensor->ne[1]);
    const auto k = static_cast<uint32_t>(tensor->ne[0]);
    // Only cache base tensors whose writes and lifetime this buffer owns.
    auto* buf = tensor->buffer;
    const bool cacheable = !tensor->view_src && is_penzai_buffer(buf) &&
                           buf->usage != GGML_BACKEND_BUFFER_USAGE_COMPUTE;
    auto* ctx = cacheable ? static_cast<PenzaiBufferContext*>(buf->context) : nullptr;
    std::unique_lock<std::mutex> lock;
    if (ctx) {
        lock = std::unique_lock(ctx->mu);
        if (auto it = ctx->packed.find(tensor->data); it != ctx->packed.end()) {
            const auto& p = *it->second;
            if (p.n_out == n && p.k_in == k && p.wformat == fmt &&
                p.tile_k == projection_tile_k(info, n, k, fmt, p.wscale_group)) {
                return it->second;
            }
        }
    }

    const auto* raw = static_cast<const uint8_t*>(tensor->data);
    auto packed = repack_gguf_tensor(std::span(raw, ggml_nbytes(tensor)), n, k, fmt, info);
    if (!packed) return packed.error();
    auto proj = std::make_shared<const PackedProjection>(std::move(*packed));
    if (ctx) ctx->packed[tensor->data] = proj;
    return proj;
}

}  // namespace penzai::ggml_plugin
