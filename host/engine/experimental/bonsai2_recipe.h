#pragma once
#include "bonsai2_command.h"
#include <vector>

namespace penzai::experimental::bonsai2::recipes {
// Assets are installed immutable DDR images. Q2 matrices are M16 tiles, each
// port-major exactly as weight_quad128 consumes. Small gate matrices contain
// four sequential zipped [2048][4] F32 groups. State is session-owned DDR.
struct Asset{uint64_t address=0,bytes=0;};
struct Recurrent{
    Asset input_norm,output_norm,convolution_kernel,alpha,beta,bias,a;
    Asset qkv,z,output,signs,convolution_state,recurrent_state;
};
struct FeedForward{Asset norm,gate,up,down,signs2048,signs6144;};
struct Attention{Asset input_norm,q,k,v,output,q_norm,k_norm,signs,rope_table,k_cache,v_cache;};
struct Embedding{Asset tied_matrix,ones512,signs2048;};
struct Output{Asset output_norm,tied_matrix,signs2048,logits_work;};
struct Layer{Recurrent recurrent;Attention attention;FeedForward feed_forward;};
struct Model{std::array<Layer,24>layers;Embedding embedding;Output output;};
struct Plan{
    std::vector<command::Record> commands;
    uint64_t weight_bytes=0,load_bytes=0,store_bytes=0;
};
// A validated layer recipe consumes and updates the active token-major prefix
// of Residual. It has no host arithmetic or activation callbacks. State updates
// commit incrementally; the session must poison on any command failure and
// advance its position only after the whole graph succeeds. tokens is 1..8.
// Building a plan performs no device writes and validates every asset first.
Plan recurrent(const Recurrent&,uint32_t tokens);
// FFN has no persistent state. It updates only the selected contiguous
// Residual rows [first_token, first_token+tokens), using local Query/Q8 rows
// starting at zero. Other Residual rows are neither read nor overwritten.
Plan feedForward(const FeedForward&,uint32_t tokens,uint32_t first_token=0);
Plan attention(const Attention&,uint32_t tokens,uint32_t position);
Plan embedding(const Embedding&,const uint32_t*token_ids,uint32_t tokens);
Plan output(const Output&,uint32_t tokens);
// Every token runs every stateful layer. The final stateless FFN runs only on
// the last token when emitting logits, and is omitted for no-output requests.
Plan wholeModel(const Model&,const uint32_t*token_ids,uint32_t tokens,uint32_t position,bool emit);
} // namespace penzai::experimental::bonsai2::recipes
