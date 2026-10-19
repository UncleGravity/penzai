#include "bonsai2_graph.h"
#include "ggml.h"
#include "llama.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <vector>

// Prism extensions are deliberately not needed by the recognizer. Exercise
// their ownership guards here without importing private C++ context headers.
void llama_set_mtp_chain(llama_context *, int32_t);
void llama_set_capture_layers(llama_context *, const int32_t *, size_t);
void llama_set_dspark_ctx(llama_context *, const float *, int64_t, int64_t, const int32_t *);
float * llama_get_embeddings_capture(llama_context *);
const llama_token * llama_get_mtp_chain_ids(llama_context *);
namespace b2 = penzai::experimental::bonsai2_graph;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "Bonsai2 graph test line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)
static void quiet(ggml_log_level, const char *, void *) {}

struct Session {
    b2::Profile & profile;
    penzai_graph_capture * capture = penzai_graph_capture_create(1 << 20);
    b2::Recognized previous;
    b2::Cache cache;
    uint32_t calls = 0, cpu_calls = 0, negative_checks = 0, committed = 0;
    uint32_t cache_hits=0,cache_misses=0,cache_checks=0;
    uint64_t generation = 0;
    bool mutations = false, fail = false;
    std::vector<std::pair<ggml_tensor *, void *>> live_nodes;
    explicit Session(b2::Profile & p) : profile(p) { CHECK(capture); }
    ~Session() { penzai_graph_capture_free(capture); }
};
static void cache_tests(Session&s,const penzai_graph_request&request,const b2::Recognized&recognized){
    b2::Cache cache;CHECK(!cache.probe(request));cache.install(request,recognized);CHECK(cache.probe(request));
    auto rejected=[&](auto action){bool failed=false;try{action();}catch(const std::exception&){failed=true;}CHECK(failed);++s.cache_checks;};
    for(const auto&input:recognized.inputs)if(input.bytes){
        auto*byte=static_cast<uint8_t*>(const_cast<void*>(input.data));const auto old=*byte;*byte^=1;
        rejected([&]{(void)cache.probe(request);});*byte=old;CHECK(cache.probe(request));
    }
    for(unsigned mutation=0;mutation<6;++mutation){auto changed=request;
        if(mutation==0)changed.generation=0;
        if(mutation==1)changed.graph=reinterpret_cast<ggml_cgraph*>(reinterpret_cast<uintptr_t>(changed.graph)+16);
        if(mutation==2)--changed.capacity_tokens;
        if(mutation==3)changed.output_index=UINT32_MAX;
        if(mutation==4)changed.token_count=0;
        if(mutation==5)changed.reserved=1;
        auto copy=cache;rejected([&]{(void)copy.probe(changed);});
    }
    auto newer=request;++newer.generation;
    // Invalid old bytes must never be read on a new allocation generation.
    auto*old_input=static_cast<uint8_t*>(const_cast<void*>(recognized.inputs[0].data));const auto old=*old_input;*old_input^=1;
    auto advanced=cache;CHECK(!advanced.probe(newer));*old_input=old;
    rejected([&]{(void)advanced.probe(request);});advanced.install(newer,recognized);CHECK(advanced.probe(newer));
    for(unsigned list=0;list<3;++list){auto changed=recognized;
        auto&bindings=list==0?changed.weights:list==1?changed.states:changed.transforms;
        ++bindings[0].tensor_identity;auto copy=cache;CHECK(!copy.probe(newer));
        rejected([&]{copy.install(newer,changed);});
    }
    CHECK(!cache.probe(request,false));cache.install(request,recognized);CHECK(cache.probe(request));
}
static bool cpu_eval(ggml_tensor *, bool ask, void * user) {
    if (ask) ++static_cast<Session *>(user)->cpu_calls;
    return false;
}
static void same_bindings(const std::vector<b2::Binding> & a, const std::vector<b2::Binding> & b) {
    CHECK(a.size() == b.size());
    for (size_t i = 0; i < a.size(); ++i) CHECK(a[i].name == b[i].name && a[i].tensor_identity == b[i].tensor_identity &&
            a[i].data == b[i].data && a[i].bytes == b[i].bytes);
}
static void mutation_tests(Session & s, const penzai_graph_request & request) {
    auto * nodes = const_cast<penzai_graph_tensor *>(penzai_graph_capture_tensors(s.capture));
    auto * schedule = const_cast<uint32_t *>(penzai_graph_capture_schedule(s.capture));
    const size_t count = penzai_graph_capture_tensor_count(s.capture);
    auto rejected = [&](const std::function<void()> & change, const std::function<void()> & restore) {
        change();
        bool failed = false;
        try { (void)s.profile.recognize(request, *s.capture); } catch (const std::exception &) { failed = true; }
        restore();
        CHECK(failed);
        ++s.negative_checks;
    };
    auto find = [&](ggml_op op) -> penzai_graph_tensor & {
        for (size_t i = 0; i < count; ++i) if (nodes[i].op == op) return nodes[i];
        CHECK(false); return nodes[0];
    };
    for (auto op : {GGML_OP_GATED_DELTA_NET, GGML_OP_ROPE, GGML_OP_GLU, GGML_OP_L2_NORM, GGML_OP_RMS_NORM}) {
        auto & n = find(op); const auto old = n.op_params[0];
        rejected([&] { n.op_params[0] ^= 1; }, [&] { n.op_params[0] = old; });
    }
    auto & gdn = find(GGML_OP_GATED_DELTA_NET);
    rejected([&] { std::swap(gdn.src[0], gdn.src[1]); }, [&] { std::swap(gdn.src[0], gdn.src[1]); });
    auto & view = find(GGML_OP_VIEW); const auto stride = view.nb[1];
    rejected([&] { view.nb[1] += 4; }, [&] { view.nb[1] = stride; });
    const auto first = schedule[0];
    rejected([&] { schedule[0] = schedule[1]; }, [&] { schedule[0] = first; });
    // Every dynamic input participates: tokens, recurrent-copy index, four-axis
    // positions, K/V indices, causal mask and final output IDs.
    auto * inputs = const_cast<uint8_t *>(penzai_graph_capture_inputs(s.capture));
    for (size_t i = 0; i < count; ++i) if ((nodes[i].flags & GGML_TENSOR_FLAG_INPUT) && nodes[i].input_size) {
        auto & byte = inputs[nodes[i].input_offset]; const auto old = byte;
        rejected([&] { byte ^= 1; }, [&] { byte = old; });
    }
    penzai_graph_tensor * first_state = nullptr;
    for (size_t i = 0; i < count; ++i) {
        auto & n = nodes[i];
        if (n.op == GGML_OP_NONE && std::strncmp(n.name, "cache_", 6) == 0) {
            if (!first_state) first_state = &n;
            else {
                const void * data = n.data;
                rejected([&] { n.data = first_state->data; }, [&] { n.data = data; });
                break;
            }
        }
    }
    for (size_t i = 0; i < count; ++i) if (std::strcmp(nodes[i].name, "prism.hadamard.signs.2048") == 0) {
        auto & n = nodes[i]; const void * data = n.data;
        std::vector<float> bad(static_cast<const float *>(data), static_cast<const float *>(data) + 2048);
        bad[0] = -bad[0];
        rejected([&] { n.data = bad.data(); }, [&] { n.data = data; });
    }
    (void)s.profile.recognize(request, *s.capture);
}
static int32_t intercept(void * user, const penzai_graph_request * request, penzai_graph_result * result) {
    auto & s = *static_cast<Session *>(user);
    ++s.calls;
    try {
        CHECK(request->first_position == s.committed);
        if (s.fail) return -1;
        const auto*cached=s.cache.probe(*request);
        if(cached)++s.cache_hits;else ++s.cache_misses;
        penzai_graph_capture_reset(s.capture);
        const auto count = ggml_graph_n_nodes(request->graph);
        if (s.generation == request->generation) {
            CHECK(s.live_nodes.size() == size_t(count));
            for (int i = 0; i < count; ++i) {
                auto * n = ggml_graph_node(request->graph, i);
                CHECK(s.live_nodes[i].first == n && s.live_nodes[i].second == n->data);
            }
        } else {
            CHECK(request->generation > s.generation);
            s.live_nodes.clear();
            for (int i = 0; i < count; ++i) {
                auto * n = ggml_graph_node(request->graph, i);
                s.live_nodes.emplace_back(n, n->data);
            }
        }
        s.generation = request->generation;
        for (int i = 0; i < count; ++i) penzai_graph_capture_eval(ggml_graph_node(request->graph, i), true, s.capture);
        auto recognized = s.profile.recognize(*request, *s.capture);
        b2::Profile::validateLiveInputs(*request,recognized);
        if(cached){same_bindings(cached->weights,recognized.weights);same_bindings(cached->states,recognized.states);}
        CHECK(recognized.weights.size() == 320 && recognized.states.size() == 48 && recognized.transforms.size() == 3);
        if (!s.previous.weights.empty()) {
            same_bindings(s.previous.weights, recognized.weights);
            same_bindings(s.previous.states, recognized.states);
            same_bindings(s.previous.transforms, recognized.transforms);
        }
        if(s.mutations)cache_tests(s,*request,recognized);
        s.cache.install(*request,recognized);
        s.previous = std::move(recognized);
        if (s.mutations) { mutation_tests(s, *request); s.mutations = false; }
        s.committed += request->token_count;
        *result = {sizeof(*result), s.committed,
            request->output_index == UINT32_MAX ? 0u : PENZAI_GRAPH_RESULT_HAS_WINNER, 123, 1.0f};
        return 0; // Test stub only: no model arithmetic or device execution.
    } catch (const std::exception & error) {
        std::fprintf(stderr, "position=%u tokens=%u: %s\n", request->first_position, request->token_count, error.what());
        return -1;
    }
}
static llama_context * context(llama_model * model, Session & s, uint32_t capacity) {
    auto p = llama_context_default_params();
    p.n_ctx = capacity; p.n_batch = 8; p.n_ubatch = 8; p.n_seq_max = 1;
    p.n_threads = 1; p.n_threads_batch = 1; p.n_rs_seq = 0;
    p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; p.op_offload = false;
    p.cb_eval = cpu_eval; p.cb_eval_user_data = &s;
    auto * ctx = llama_init_from_model(model, p); CHECK(ctx); return ctx;
}
static int decode(llama_context * ctx, uint32_t n, uint32_t pos, bool emit) {
    auto b = llama_batch_init(n, 0, 1); b.n_tokens = n;
    for (uint32_t i = 0; i < n; ++i) {
        b.token[i] = 123 + ((pos + i) * 17) % 1000; b.pos[i] = pos + i;
        b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = emit && i + 1 == n;
    }
    const int status = llama_decode(ctx, b); llama_batch_free(b); return status;
}
int main(int argc, char ** argv) {
    CHECK(argc == 2);
    llama_log_set(quiet, nullptr); llama_backend_init();
    b2::Profile profile(argv[1]);
    auto mp = llama_model_default_params();
    ggml_backend_dev_t devices[] = {nullptr}; mp.devices = devices;
    mp.n_gpu_layers = 0; mp.use_extra_bufts = false;
    auto * model = llama_model_load_from_file(argv[1], mp); CHECK(model);
    uint32_t calls = 0, negatives = 0, lifecycle = 0,cache_hits=0,cache_misses=0,cache_checks=0;
    for (uint32_t n = 1; n <= 8; ++n) for (bool emit : {false, true}) {
        Session s(profile); auto * ctx = context(model, s, 128);
        CHECK(penzai_llama_set_graph_executor(ctx, 128, intercept, &s));
        s.mutations = n == 3 && emit;
        CHECK(decode(ctx, n, 0, emit) == 0);
        CHECK(decode(ctx, n, n, emit) == 0);
        CHECK(decode(ctx, 1, 2 * n, true) == 0);
        penzai_graph_result r{}; r.struct_size = sizeof r;
        CHECK(penzai_llama_get_graph_result(ctx, &r) && r.token == 123 && llama_get_logits(ctx) == nullptr);
        CHECK(s.cpu_calls == 0); calls += s.calls; negatives += s.negative_checks;
        cache_hits+=s.cache_hits;cache_misses+=s.cache_misses;cache_checks+=s.cache_checks;
        llama_free(ctx);
    }
    {
        Session s(profile); auto * ctx = context(model, s, 512);
        CHECK(penzai_llama_set_graph_executor(ctx, 512, intercept, &s));
        for (uint32_t pos = 0; pos < 272; pos += 8) CHECK(decode(ctx, 8, pos, pos % 16 == 0) == 0);
        for(uint32_t pos=272;pos<280;++pos)CHECK(decode(ctx,1,pos,true)==0);
        CHECK(s.previous.kv_length == 512);
        s.fail = true; CHECK(decode(ctx, 1, s.committed, true) != 0);
        const auto before = s.calls; s.fail = false;
        CHECK(decode(ctx, 1, s.committed, true) != 0 && s.calls == before);
        penzai_graph_result r{}; r.struct_size = sizeof r;
        CHECK(!penzai_llama_get_graph_result(ctx, &r) && s.cpu_calls == 0);
        calls += s.calls;cache_hits+=s.cache_hits;cache_misses+=s.cache_misses;++lifecycle; llama_free(ctx);
    }
    // New Prism API surfaces must not silently invalidate authoritative state.
    for (int operation = 0; operation < 3; ++operation) for (bool before_attach : {false, true}) {
        Session s(profile); auto * ctx = context(model, s, 128);
        if (!before_attach) CHECK(penzai_llama_set_graph_executor(ctx, 128, intercept, &s));
        const int32_t layer = 0; const float feature = 0;
        if (operation == 0) llama_set_mtp_chain(ctx, 1);
        if (operation == 1) llama_set_capture_layers(ctx, &layer, 1);
        if (operation == 2) llama_set_dspark_ctx(ctx, &feature, 1, 1, nullptr);
        if (before_attach) CHECK(!penzai_llama_set_graph_executor(ctx, 128, intercept, &s));
        else {
            CHECK(decode(ctx, 1, 0, true) != 0 && s.calls == 0 && s.cpu_calls == 0);
            CHECK(llama_get_embeddings_capture(ctx) == nullptr && llama_get_mtp_chain_ids(ctx) == nullptr);
        }
        ++lifecycle; llama_free(ctx);
    }
    llama_model_free(model); llama_backend_free();
    CHECK(cache_hits>0&&cache_misses>0&&cache_checks>=17);
    std::printf("{\"test\":\"bonsai2_graph\",\"passed\":true,\"recognized_requests\":%u,"
                "\"mutation_rejections\":%u,\"lifecycle_checks\":%u,\"cpu_graph_execution\":0,"
                "\"cache_hits\":%u,\"cache_misses\":%u,\"cache_rejections\":%u,"
                "\"model_execution\":false,\"recipe_lowering\":false}\n", calls - 1, negatives, lifecycle,cache_hits,cache_misses,cache_checks);
}
