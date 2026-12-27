// SPDX-License-Identifier: Apache-2.0
#include "penzai/device.hpp"

#include <cstring>
#include <map>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace penzai {

namespace {

// Simple aligned offset allocator used by both XrtDdrHeap and MockDdrHeap.
class RegionAllocator {
public:
    explicit RegionAllocator(size_t total_bytes) : total_bytes_(total_bytes) {
        free_blocks_.emplace(0, total_bytes);
    }

    [[nodiscard]] Result<size_t> alloc(size_t bytes, size_t alignment) {
        if (bytes == 0 || alignment == 0 || (alignment & (alignment - 1)) != 0) {
            return Error{ErrorCode::InvalidArgument, "invalid DDR allocation size or alignment"};
        }
        for (auto it = free_blocks_.begin(); it != free_blocks_.end(); ++it) {
            const size_t start = it->first;
            const size_t len = it->second;
            const size_t aligned = (start + alignment - 1) & ~(alignment - 1);
            const size_t pad = aligned - start;
            if (pad <= len && bytes <= len - pad) {
                const size_t tail_start = aligned + bytes;
                const size_t tail_len = (start + len) - tail_start;
                free_blocks_.erase(it);
                if (pad > 0) free_blocks_.emplace(start, pad);
                if (tail_len > 0) free_blocks_.emplace(tail_start, tail_len);
                live_blocks_.emplace(aligned, bytes);
                return aligned;
            }
        }
        return Error{ErrorCode::OutOfMemory, "DDR heap exhausted"};
    }

    void free(size_t offset) {
        auto live_it = live_blocks_.find(offset);
        if (live_it == live_blocks_.end()) return;
        size_t start = live_it->first;
        size_t len = live_it->second;
        live_blocks_.erase(live_it);

        // Coalesce with next free block.
        auto next_it = free_blocks_.lower_bound(start);
        if (next_it != free_blocks_.end() && start + len == next_it->first) {
            len += next_it->second;
            next_it = free_blocks_.erase(next_it);
        }
        // Coalesce with previous free block.
        if (next_it != free_blocks_.begin()) {
            auto prev_it = std::prev(next_it);
            if (prev_it->first + prev_it->second == start) {
                start = prev_it->first;
                len += prev_it->second;
                free_blocks_.erase(prev_it);
            }
        }
        free_blocks_.emplace(start, len);
    }

    [[nodiscard]] bool check_range(size_t offset, size_t bytes) const noexcept {
        return offset <= total_bytes_ && bytes <= total_bytes_ - offset;
    }

private:
    size_t total_bytes_ = 0;
    std::map<size_t, size_t> free_blocks_;
    std::map<size_t, size_t> live_blocks_;
};

#if defined(__linux__)

class DevMemWindow final : public RegWindow {
public:
    DevMemWindow(int fd, void* map, size_t span) noexcept : fd_(fd), map_(map), span_(span) {}

    ~DevMemWindow() override {
        if (map_ != nullptr && map_ != MAP_FAILED) {
            ::munmap(map_, span_);
        }
        if (fd_ >= 0) {
            ::close(fd_);
        }
    }

    DevMemWindow(const DevMemWindow&) = delete;
    DevMemWindow& operator=(const DevMemWindow&) = delete;

    [[nodiscard]] uint32_t read32(uint32_t byte_offset) const noexcept override {
        const auto* regs = reinterpret_cast<const volatile uint32_t*>(map_);
        return regs[byte_offset / 4];
    }

    void write32(uint32_t byte_offset, uint32_t value) noexcept override {
        auto* regs = reinterpret_cast<volatile uint32_t*>(map_);
        regs[byte_offset / 4] = value;
    }

private:
    int fd_ = -1;
    void* map_ = nullptr;
    size_t span_ = 0;
};

struct XrtApi {
    using DeviceOpenFn = void* (*)(unsigned int);
    using DeviceCloseFn = int (*)(void*);
    using BOAllocFn = void* (*)(void*, size_t, uint64_t, uint32_t);
    using BOFreeFn = int (*)(void*);
    using BOMapFn = void* (*)(void*);
    using BOAddressFn = uint64_t (*)(void*);
    using BOSyncFn = int (*)(void*, int, size_t, size_t);

    static constexpr int kSyncToDevice = 0;
    static constexpr int kSyncFromDevice = 1;

    void* lib = nullptr;
    DeviceOpenFn device_open = nullptr;
    DeviceCloseFn device_close = nullptr;
    BOAllocFn bo_alloc = nullptr;
    BOFreeFn bo_free = nullptr;
    BOMapFn bo_map = nullptr;
    BOAddressFn bo_address = nullptr;
    BOSyncFn bo_sync = nullptr;

    ~XrtApi() {
        if (lib != nullptr) ::dlclose(lib);
    }

    XrtApi() = default;
    XrtApi(const XrtApi&) = delete;
    XrtApi& operator=(const XrtApi&) = delete;
    XrtApi(XrtApi&& other) noexcept
        : lib(std::exchange(other.lib, nullptr)),
          device_open(other.device_open),
          device_close(other.device_close),
          bo_alloc(other.bo_alloc),
          bo_free(other.bo_free),
          bo_map(other.bo_map),
          bo_address(other.bo_address),
          bo_sync(other.bo_sync) {}

    template <typename Fn>
    static bool load_sym(void* handle, const char* name, Fn& out) noexcept {
        void* sym = ::dlsym(handle, name);
        if (sym == nullptr) return false;
        std::memcpy(&out, &sym, sizeof(out));
        return true;
    }

    [[nodiscard]] static Result<XrtApi> open() {
        XrtApi api;
        api.lib = ::dlopen("libxrt_coreutil.so.2", RTLD_NOW | RTLD_LOCAL);
        if (api.lib == nullptr) {
            return Error{ErrorCode::DeviceUnavailable, "dlopen(libxrt_coreutil.so.2) failed"};
        }
        if (!load_sym(api.lib, "xrtDeviceOpen", api.device_open) ||
            !load_sym(api.lib, "xrtDeviceClose", api.device_close) ||
            !load_sym(api.lib, "xrtBOAlloc", api.bo_alloc) ||
            !load_sym(api.lib, "xrtBOFree", api.bo_free) ||
            !load_sym(api.lib, "xrtBOMap", api.bo_map) ||
            !load_sym(api.lib, "xrtBOAddress", api.bo_address) ||
            !load_sym(api.lib, "xrtBOSync", api.bo_sync)) {
            return Error{ErrorCode::DeviceUnavailable, "missing XRT C symbol in libxrt_coreutil.so.2"};
        }
        return api;
    }
};

class XrtDdrHeap final : public DdrHeap {
public:
    XrtDdrHeap(XrtApi api, void* dev, void* bo, uint8_t* mapped, uint64_t phys_base, size_t total_bytes)
        : api_(std::move(api)),
          dev_(dev),
          bo_(bo),
          mapped_(mapped),
          phys_base_(phys_base),
          total_bytes_(total_bytes),
          allocator_(total_bytes) {}

    ~XrtDdrHeap() override {
        if (bo_ != nullptr) api_.bo_free(bo_);
        if (dev_ != nullptr) api_.device_close(dev_);
    }

    XrtDdrHeap(const XrtDdrHeap&) = delete;
    XrtDdrHeap& operator=(const XrtDdrHeap&) = delete;

    [[nodiscard]] uint64_t alloc(size_t bytes, size_t alignment) override {
        auto res = allocator_.alloc(bytes, alignment);
        if (!res) return 0;
        return phys_base_ + *res;
    }

    void free(uint64_t phys_addr) override {
        if (phys_addr < phys_base_) return;
        allocator_.free(static_cast<size_t>(phys_addr - phys_base_));
    }

    [[nodiscard]] Status write(uint64_t phys_addr, std::span<const uint8_t> data) override {
        if (phys_addr < phys_base_) return Error{ErrorCode::InvalidArgument, "DDR address below heap base"};
        const size_t offset = static_cast<size_t>(phys_addr - phys_base_);
        if (!allocator_.check_range(offset, data.size())) {
            return Error{ErrorCode::OutOfRange, "DDR write out of bounds"};
        }
        if (!data.empty()) {
            std::memcpy(mapped_ + offset, data.data(), data.size());
            if (api_.bo_sync(bo_, XrtApi::kSyncToDevice, data.size(), offset) != 0) {
                return Error{ErrorCode::IoFailure, "xrtBOSync(TO_DEVICE) failed"};
            }
        }
        return Ok{};
    }

    [[nodiscard]] Status read(uint64_t phys_addr, std::span<uint8_t> out) override {
        if (phys_addr < phys_base_) return Error{ErrorCode::InvalidArgument, "DDR address below heap base"};
        const size_t offset = static_cast<size_t>(phys_addr - phys_base_);
        if (!allocator_.check_range(offset, out.size())) {
            return Error{ErrorCode::OutOfRange, "DDR read out of bounds"};
        }
        if (!out.empty()) {
            if (api_.bo_sync(bo_, XrtApi::kSyncFromDevice, out.size(), offset) != 0) {
                return Error{ErrorCode::IoFailure, "xrtBOSync(FROM_DEVICE) failed"};
            }
            std::memcpy(out.data(), mapped_ + offset, out.size());
        }
        return Ok{};
    }

    [[nodiscard]] uint64_t base_phys_addr() const noexcept override { return phys_base_; }
    [[nodiscard]] size_t total_bytes() const noexcept override { return total_bytes_; }

private:
    XrtApi api_;
    void* dev_ = nullptr;
    void* bo_ = nullptr;
    uint8_t* mapped_ = nullptr;
    uint64_t phys_base_ = 0;
    size_t total_bytes_ = 0;
    RegionAllocator allocator_;
};

#endif  // defined(__linux__)

class MockDdrHeap final : public DdrHeap {
public:
    MockDdrHeap(size_t total_bytes, uint64_t base_phys_addr)
        : storage_(total_bytes, 0), base_phys_addr_(base_phys_addr), allocator_(total_bytes) {}

    [[nodiscard]] uint64_t alloc(size_t bytes, size_t alignment) override {
        auto res = allocator_.alloc(bytes, alignment);
        if (!res) return 0;
        return base_phys_addr_ + *res;
    }

    void free(uint64_t phys_addr) override {
        if (phys_addr < base_phys_addr_) return;
        allocator_.free(static_cast<size_t>(phys_addr - base_phys_addr_));
    }

    [[nodiscard]] Status write(uint64_t phys_addr, std::span<const uint8_t> data) override {
        if (phys_addr < base_phys_addr_) return Error{ErrorCode::InvalidArgument, "DDR address below heap base"};
        const size_t offset = static_cast<size_t>(phys_addr - base_phys_addr_);
        if (!allocator_.check_range(offset, data.size())) {
            return Error{ErrorCode::OutOfRange, "DDR write out of bounds"};
        }
        if (!data.empty()) std::memcpy(storage_.data() + offset, data.data(), data.size());
        return Ok{};
    }

    [[nodiscard]] Status read(uint64_t phys_addr, std::span<uint8_t> out) override {
        if (phys_addr < base_phys_addr_) return Error{ErrorCode::InvalidArgument, "DDR address below heap base"};
        const size_t offset = static_cast<size_t>(phys_addr - base_phys_addr_);
        if (!allocator_.check_range(offset, out.size())) {
            return Error{ErrorCode::OutOfRange, "DDR read out of bounds"};
        }
        if (!out.empty()) std::memcpy(out.data(), storage_.data() + offset, out.size());
        return Ok{};
    }

    [[nodiscard]] uint64_t base_phys_addr() const noexcept override { return base_phys_addr_; }
    [[nodiscard]] size_t total_bytes() const noexcept override { return storage_.size(); }

private:
    std::vector<uint8_t> storage_;
    uint64_t base_phys_addr_ = 0;
    RegionAllocator allocator_;
};

Result<std::unique_ptr<RegWindow>> map_devmem(uint64_t phys_base, bool writable) {
#if defined(__linux__)
    constexpr size_t span_bytes = 0x10000;
    const int fd = ::open("/dev/mem", (writable ? O_RDWR : O_RDONLY) | O_SYNC);
    if (fd < 0) return Error{ErrorCode::DeviceUnavailable, "open(/dev/mem) failed (run as root on KR260)"};
    void* map = ::mmap(nullptr, span_bytes, PROT_READ | (writable ? PROT_WRITE : 0), MAP_SHARED, fd, static_cast<off_t>(phys_base));
    if (map == MAP_FAILED || map == nullptr) {
        ::close(fd);
        return Error{ErrorCode::DeviceUnavailable, "mmap(/dev/mem) failed"};
    }
    return std::unique_ptr<RegWindow>(std::make_unique<DevMemWindow>(fd, map, span_bytes));
#else
    (void)phys_base;
    (void)writable;
    return Error{ErrorCode::Unsupported, "/dev/mem MMIO is only available on Linux (KR260)"};
#endif
}

}  // namespace

Result<EngineInfo> read_engine_info(const RegWindow& win) {
    constexpr uint32_t kVersionV9 = 0x00010009U;
    constexpr uint32_t kVersionV10 = 0x0001000AU;
    const uint32_t id = win.read32(engine_regs::off::ID);
    const uint32_t ver = win.read32(engine_regs::off::VERSION);
    const uint64_t layout = win.read64(engine_regs::off::LAYOUT_HASH_LO, engine_regs::off::LAYOUT_HASH_HI);
    const uint64_t expected_layout =
        static_cast<uint64_t>(engine_regs::rst::LAYOUT_HASH_LO) |
        (static_cast<uint64_t>(engine_regs::rst::LAYOUT_HASH_HI) << 32);
    const uint32_t masters = win.read32(engine_regs::off::AXI_MASTERS);
    const uint32_t hz = win.read32(engine_regs::off::CLK_HZ);

    if (id != engine_regs::rst::ID || (ver != kVersionV9 && ver != kVersionV10)) {
        return Error{ErrorCode::HardwareIdentity, "KR260 engine v9/v10 ID/VERSION mismatch"};
    }
    if (layout != expected_layout || masters != engine_regs::rst::AXI_MASTERS || hz == 0U) {
        return Error{ErrorCode::HardwareIdentity, "KR260 engine v9/v10 layout/masters/clock invalid"};
    }
    return EngineInfo{id, ver, hz, masters, layout, ver == kVersionV10};
}

Result<EngineInfo> probe_kr260(uint64_t mmio_base) {
    PENZAI_TRY_ASSIGN(auto win, map_devmem(mmio_base, false));
    return read_engine_info(*win);
}

Result<std::unique_ptr<RegWindow>> open_devmem_window(uint64_t phys_base) {
    return map_devmem(phys_base, true);
}

Result<std::unique_ptr<DdrHeap>> open_xrt_ddr_heap(size_t total_bytes) {
#if defined(__linux__)
    auto api_res = XrtApi::open();
    if (!api_res) return api_res.error();
    XrtApi api = std::move(*api_res);

    void* dev = api.device_open(0);
    if (dev == nullptr) return Error{ErrorCode::DeviceUnavailable, "xrtDeviceOpen(0) failed"};

    constexpr uint64_t kXrtBoFlagsCacheable = 1ULL << 24;
    void* bo = api.bo_alloc(dev, total_bytes, kXrtBoFlagsCacheable, 0U);
    if (bo == nullptr) {
        bo = api.bo_alloc(dev, total_bytes, 0ULL, 0U);
    }
    if (bo == nullptr) {
        api.device_close(dev);
        return Error{ErrorCode::OutOfMemory, "xrtBOAlloc failed"};
    }
    void* mapped = api.bo_map(bo);
    if (mapped == nullptr || mapped == MAP_FAILED) {
        api.bo_free(bo);
        api.device_close(dev);
        return Error{ErrorCode::IoFailure, "xrtBOMap failed"};
    }
    auto* bytes = static_cast<uint8_t*>(mapped);
    const uint64_t phys_base = api.bo_address(bo);
    if (phys_base == 0 || (phys_base & 4095u) != 0 || total_bytes > UINT64_MAX - phys_base) {
        api.bo_free(bo);
        api.device_close(dev);
        return Error{ErrorCode::DeviceUnavailable, "invalid or unaligned XRT DDR address"};
    }
    return std::unique_ptr<DdrHeap>(
        std::make_unique<XrtDdrHeap>(std::move(api), dev, bo, bytes, phys_base, total_bytes));
#else
    (void)total_bytes;
    return Error{ErrorCode::Unsupported, "XRT DDR heap is only available on Linux (KR260)"};
#endif
}

std::unique_ptr<DdrHeap> make_mock_ddr_heap(size_t total_bytes, uint64_t base_phys_addr) {
    return std::make_unique<MockDdrHeap>(total_bytes, base_phys_addr);
}

}  // namespace penzai
