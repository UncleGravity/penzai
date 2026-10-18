#ifndef PENZAI_GRAPH_EXECUTOR_H
#define PENZAI_GRAPH_EXECUTOR_H

#include "llama.h"

#ifdef __cplusplus
extern "C" {
#endif

// Experimental winner-only executor for a private, append-only llama context.
// No llama_context_params ABI changes. All calls are synchronous and require
// the caller to serialize access to the context and callback state.
struct penzai_graph_request {
    uint32_t struct_size;
    uint32_t token_count;
    struct ggml_cgraph * graph;
    uint64_t generation;
    const llama_token * tokens;
    const llama_pos * positions;
    uint32_t first_position;
    uint32_t capacity_tokens;
    uint32_t output_index; // final token index, or UINT32_MAX for no output
    uint32_t reserved;
};

struct penzai_graph_result {
    uint32_t struct_size;
    uint32_t committed_tokens;
    uint32_t flags;
    llama_token token;
    float winning_logit; // meaningful only with HAS_WINNER
};

enum { PENZAI_GRAPH_RESULT_HAS_WINNER = 1u };

// Called after allocation and input population, before any graph computation.
// graph and tensors are read-only, borrowed until the next decode/reservation.
// Identical generation means graph topology AND tensor/data addresses remain
// unchanged; dynamic input contents must still be checked on every invocation.
// Return 0 only after executing the whole graph and populating result. Any
// other status permanently fails the context. CPU fallback is never attempted.
typedef int32_t (*penzai_graph_executor_fn)(
    void * user_data,
    const struct penzai_graph_request * request,
    struct penzai_graph_result * result);

// One-shot registration before any evaluation or public memory export. Requires
// causal text generation, one sequence, and no adapters/backend samplers. Each
// decode must contain explicit contiguous positions for sequence 0, 1..8 tokens,
// and zero outputs or one output at the final token. No reset, state save/load, context
// sharing or configuration mutation is supported after registration. Destroy
// and recreate both context and executor session to restart after any failure.
// The caller owns user_data and keeps it alive through context destruction.
LLAMA_API bool penzai_llama_set_graph_executor(
    struct llama_context * ctx,
    uint32_t capacity_tokens,
    penzai_graph_executor_fn executor,
    void * user_data);

// Returns the most recent successful winner; false after a no-output batch. Full-vocabulary logits getters
// return NULL in this mode; llama_get_sampled_token_ith and greedy sampling may
// consume the winner. This API does not claim full logits or embeddings exist.
LLAMA_API bool penzai_llama_get_graph_result(
    const struct llama_context * ctx,
    struct penzai_graph_result * result);

#ifdef __cplusplus
}
#endif
#endif
