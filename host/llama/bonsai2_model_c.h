#pragma once
#include "graph_executor.h"
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#ifdef __cplusplus
extern "C" {
#endif
struct penzai_bonsai2_session;
struct penzai_bonsai2_asset {uint64_t address,bytes;};
enum {PENZAI_BONSAI2_IMMUTABLE=1,PENZAI_BONSAI2_STATE=2,PENZAI_BONSAI2_WORK=3};
enum {PENZAI_BONSAI2_OPTIONS_VERSION=1,PENZAI_BONSAI2_STATS_VERSION=1,
    PENZAI_BONSAI2_DISABLE_GRAPH_CACHE=1,PENZAI_BONSAI2_DISABLE_PLAN_CACHE=2};
struct penzai_bonsai2_options {uint32_t struct_size,version,flags,reserved;};
struct penzai_bonsai2_stats {
    uint32_t struct_size,version;
    uint64_t requests,graph_hits,graph_misses,plan_hits,plan_misses;
    uint64_t capture_ns,recognize_ns,plan_ns,install_ns,execute_ns,readback_ns,serialize_ns;
};
struct penzai_bonsai2_callbacks {
    void *user;
    bool (*install)(void*,const char*,const void*,size_t,uint32_t,struct penzai_bonsai2_asset*);
    void (*release)(void*,struct penzai_bonsai2_asset);
    // Borrowed canonical little-endian128-byte records with virtual asset
    // addresses. The bridge replaces every DDR slot with a handle relocation
    // before RPC; physical addresses never cross the host protocol.
    bool (*execute)(void*,const uint8_t*,size_t,uint32_t,uint32_t);
    bool (*read)(void*,struct penzai_bonsai2_asset,size_t,void*,size_t);
    // Optional pair. Install receives immutable origin records with typed
    // plan-ABI metadata in words26/27; run receives only that template's identity
    // and bounded runtime parameters. Neither callback owns borrowed pointers.
    bool (*install_plan)(void*,uint64_t,const uint8_t*,size_t,uint32_t);
    bool (*run_plan)(void*,uint64_t,const uint32_t*,uint32_t,uint32_t);
};
struct penzai_bonsai2_session *penzai_bonsai2_create(const char *gguf_path,
    const struct penzai_bonsai2_callbacks*,char *error,size_t error_capacity);
bool penzai_bonsai2_attach(struct penzai_bonsai2_session*,struct llama_context*,uint32_t capacity);
// Destroy the attached llama context first. Callback owner remains alive until
// destroy returns; all installed assets are released in reverse order.
void penzai_bonsai2_destroy(struct penzai_bonsai2_session*);
const char *penzai_bonsai2_error(const struct penzai_bonsai2_session*);
uint32_t penzai_bonsai2_position(const struct penzai_bonsai2_session*);
bool penzai_bonsai2_poisoned(const struct penzai_bonsai2_session*);
// Configure before the first intercepted request. Disabling caches preserves
// all validation and execution rules; it is an instrumented comparison mode.
bool penzai_bonsai2_set_options(struct penzai_bonsai2_session*,const struct penzai_bonsai2_options*);
// Caller supplies struct_size/version. Times are cumulative host wall time;
// execute_ns includes serialize_ns and transport, but excludes readback_ns.
bool penzai_bonsai2_get_stats(const struct penzai_bonsai2_session*,struct penzai_bonsai2_stats*);
#ifdef __cplusplus
}
#endif
