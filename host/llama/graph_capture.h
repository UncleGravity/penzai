#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct ggml_tensor;
struct penzai_graph_capture;

enum {
    PENZAI_GRAPH_MAX_DIMS = 4,
    PENZAI_GRAPH_MAX_SRC = 10,
    PENZAI_GRAPH_OP_PARAMS = 64,
    PENZAI_GRAPH_NAME = 64,
};
#define PENZAI_GRAPH_NO_TENSOR UINT32_MAX

// Metadata is owned by the capture. Tensor data and identity are borrowed from
// the live CPU llama model/context. Only populated graph inputs are copied.
struct penzai_graph_tensor {
    uintptr_t identity;
    const void * data;
    uint64_t data_size;
    int64_t ne[PENZAI_GRAPH_MAX_DIMS];
    uint64_t nb[PENZAI_GRAPH_MAX_DIMS];
    uint64_t view_offset;
    uint32_t src[PENZAI_GRAPH_MAX_SRC];
    uint32_t view_src;
    int32_t op;
    int32_t type;
    int32_t flags;
    int32_t buffer_usage;
    bool buffer_is_host;
    uint32_t input_offset;
    uint32_t input_size;
    uint8_t op_params[PENZAI_GRAPH_OP_PARAMS];
    char name[PENZAI_GRAPH_NAME];
};

#ifdef __cplusplus
extern "C" {
#endif

struct penzai_graph_capture * penzai_graph_capture_create(size_t max_input_bytes);
void penzai_graph_capture_free(struct penzai_graph_capture * capture);
void penzai_graph_capture_reset(struct penzai_graph_capture * capture);

// Install as llama_context_params.cb_eval, with the capture as user data.
// Always returns false to preserve the CPU scheduler's normal batching. Every
// ask=true node, including independent KV write effects, enters the schedule.
// Capture errors are checked after llama_decode; they never cross the C ABI.
bool penzai_graph_capture_eval(struct ggml_tensor * tensor, bool ask, void * capture);

bool penzai_graph_capture_ok(const struct penzai_graph_capture * capture);
const char * penzai_graph_capture_error(const struct penzai_graph_capture * capture);
size_t penzai_graph_capture_tensor_count(const struct penzai_graph_capture * capture);
const struct penzai_graph_tensor * penzai_graph_capture_tensors(const struct penzai_graph_capture * capture);
size_t penzai_graph_capture_schedule_count(const struct penzai_graph_capture * capture);
const uint32_t * penzai_graph_capture_schedule(const struct penzai_graph_capture * capture);
size_t penzai_graph_capture_input_count(const struct penzai_graph_capture * capture);
const uint8_t * penzai_graph_capture_inputs(const struct penzai_graph_capture * capture);

#ifdef __cplusplus
}
#endif
