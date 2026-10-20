#pragma once
#include "bonsai2_graph.h"
#include "../engine/experimental/bonsai2_recipe.h"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace penzai::experimental::bonsai2_model {
namespace recipes=penzai::experimental::bonsai2::recipes;
enum class Role : uint32_t { immutable=1,state=2,work=3 };
struct InstallCallbacks {
    void *user=nullptr;
    // Copy/install the complete borrowed image synchronously. A successful
    // return transfers one allocation to InstalledModel. Each result must be
    // disjoint,64-byte aligned and fit the40-bit device range. On throw/failure
    // before return, the callback retains responsibility for its own allocation.
    recipes::Asset (*install)(void*,const char *name,const void *data,size_t bytes,Role role)=nullptr;
    void (*release)(void*,recipes::Asset) noexcept=nullptr;
};
struct InstallationStats {uint64_t immutable_bytes=0,mutable_bytes=0;uint32_t images=0;};
class InstalledModel {
public:
    InstalledModel(const bonsai2_graph::Recognized&,InstallCallbacks);
    ~InstalledModel();
    InstalledModel(const InstalledModel&)=delete;
    InstalledModel&operator=(const InstalledModel&)=delete;
    const recipes::Model &assets()const noexcept;
    const InstallationStats &statistics()const noexcept;
    // Require exact tensor identity/address/length/name continuity, including
    // the private CPU context's state bindings. CPU state payload is never used.
    void validateBindings(const bonsai2_graph::Recognized&)const;
private:
    struct Impl;
    std::unique_ptr<Impl>impl;
};
struct ExecuteCallbacks {
    void *user=nullptr;
    // The transport preflights all relocation and executes the entire plan.
    // It commits its position only after all device commands succeed.
    bool (*execute)(void*,const recipes::Plan&,uint32_t position,uint32_t tokens)=nullptr;
    bool (*read)(void*,recipes::Asset,size_t offset,void *output,size_t bytes)=nullptr;
    // Optional immutable-origin template path. Runtime IDs and position are
    // explicit; the canonical callback remains available for diagnostics.
    bool (*executeTemplate)(void*,const recipes::Plan&,const uint32_t *ids,uint32_t position,uint32_t tokens)=nullptr;
};
struct Options {bool graph_cache=true,plan_cache=true;};
struct Statistics {
    uint64_t requests=0,graph_hits=0,graph_misses=0,plan_hits=0,plan_misses=0;
    uint64_t capture_ns=0,recognize_ns=0,plan_ns=0,install_ns=0,execute_ns=0,readback_ns=0;
};
// Two model-local templates. Only the documented dynamic fields are patched;
// ownership/model assets must outlive this object. Returned plan is borrowed
// until the next call. No position-indexed or unbounded command cache exists.
class Plans {
public:
    explicit Plans(const recipes::Model&);
    ~Plans();
    const recipes::Plan &get(const uint32_t*ids,uint32_t tokens,uint32_t position,bool emit,bool reuse,bool &hit);
    const recipes::Plan &getTemplate(uint32_t tokens,bool emit,bool &hit);
private:
    struct Impl;std::unique_ptr<Impl>impl;
};
// Private append-only graph executor. First validated request installs the
// immutable model and zeroed device state. No CPU model arithmetic is invoked.
// Any recognition/install/execute/readback error permanently poisons Session;
// destroy/recreate both llama context and Session to recover. The caller keeps
// Profile/callback owners alive and serializes all calls.
class Session {
public:
    Session(bonsai2_graph::Profile&,InstallCallbacks,ExecuteCallbacks);
    ~Session();
    Session(const Session&)=delete;
    Session&operator=(const Session&)=delete;
    static int32_t intercept(void*,const penzai_graph_request*,penzai_graph_result*) noexcept;
    uint32_t position()const noexcept;
    bool poisoned()const noexcept;
    const std::string &error()const noexcept;
    const InstalledModel *model()const noexcept;
    bool setOptions(Options)noexcept;
    const Statistics &statistics()const noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl>impl;
};
} // namespace penzai::experimental::bonsai2_model
