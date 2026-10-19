#pragma once

#include "graph_capture.h"
#include "graph_executor.h"
#include <cstdint>
#include <array>
#include <memory>
#include <string>
#include <vector>

namespace penzai::experimental::bonsai2_graph {

// A finite validation template for Prism 0082ac24 / Ternary-Bonsai-2-2B-Q2_0.
// Recognition does not execute a model, produce a device program, or add it to
// the production model allowlist. GGML constructs metadata only in this path.
struct Binding {
    std::string name;
    uintptr_t tensor_identity;
    const void * data;
    uint64_t bytes;
};

struct Recognized {
    std::vector<Binding> weights;
    std::vector<Binding> states; // layer ordered: R,S for recurrent; K,V otherwise
    std::vector<Binding> transforms; // verified H512, signs2048, signs6144
    // Borrowed live input buffers: tokens, recurrent copy index, positions,
    // K/V indices, causal mask, output IDs. Valid only for this generation.
    std::array<Binding,7> inputs{};
    uint32_t tensors = 0;
    uint32_t scheduled = 0;
    uint32_t tokens = 0;
    uint32_t kv_length = 0;
};

class Profile {
public:
    explicit Profile(const char * gguf_path);
    ~Profile();
    Profile(const Profile &) = delete;
    Profile & operator=(const Profile &) = delete;

    // Checks the entire scheduled graph and source/view closure, including
    // zeroing/copy/write effects and populated input values. Throws on any
    // mismatch; no partial bindings are published. Context capacity is limited
    // to 1..512, one append-only sequence, batches 1..8, final-token output or none.
    Recognized recognize(const penzai_graph_request &, const penzai_graph_capture &) const;
    static void validateLiveInputs(const penzai_graph_request &,const Recognized &);
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

// One current entry in one private context. A generation change invalidates
// every borrowed input pointer before any can be read. The pinned hook promises
// immutable topology/parameters/backing within a generation; pointers alone
// are never cache keys. Persistent binding continuity is checked on each miss.
class Cache {
public:
    const Recognized *probe(const penzai_graph_request &,bool reuse=true);
    void install(const penzai_graph_request &,Recognized);
private:
    uint64_t latest_generation=0,generation=0;
    uintptr_t latest_graph=0,graph=0;
    uint32_t tokens=0,capacity=0,kv=0;
    bool valid=false,emit=false,initial=false;
    Recognized recognized;
};

} // namespace penzai::experimental::bonsai2_graph
