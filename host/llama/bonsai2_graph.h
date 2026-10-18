#pragma once

#include "graph_capture.h"
#include "graph_executor.h"
#include <cstdint>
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
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

} // namespace penzai::experimental::bonsai2_graph
