#include "graph_capture.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <unordered_map>
#include <vector>

static_assert(PENZAI_GRAPH_MAX_DIMS == GGML_MAX_DIMS, "GGML dimensions changed");
static_assert(PENZAI_GRAPH_MAX_SRC == GGML_MAX_SRC, "GGML sources changed");
static_assert(PENZAI_GRAPH_OP_PARAMS == GGML_MAX_OP_PARAMS, "GGML parameters changed");
static_assert(PENZAI_GRAPH_NAME == GGML_MAX_NAME, "GGML names changed");

struct penzai_graph_capture {
    explicit penzai_graph_capture(size_t maximum) : max_input_bytes(maximum) {}

    size_t max_input_bytes;
    std::unordered_map<const ggml_tensor *, uint32_t> identities;
    std::vector<penzai_graph_tensor> tensors;
    std::vector<uint32_t> schedule;
    std::vector<uint8_t> inputs;
    const char * error = nullptr;

    uint32_t snapshot(ggml_tensor * tensor) {
        if (tensor == nullptr) {
            return PENZAI_GRAPH_NO_TENSOR;
        }
        const auto found = identities.find(tensor);
        if (found != identities.end()) {
            return found->second;
        }
        if (tensors.size() >= PENZAI_GRAPH_NO_TENSOR) {
            throw std::length_error("too many graph tensors");
        }
        const uint32_t id = static_cast<uint32_t>(tensors.size());
        identities.emplace(tensor, id);
        tensors.emplace_back();

        penzai_graph_tensor copy = {};
        copy.identity = reinterpret_cast<uintptr_t>(tensor);
        copy.data = tensor->data;
        copy.data_size = ggml_nbytes(tensor);
        for (size_t i = 0; i < GGML_MAX_DIMS; ++i) {
            copy.ne[i] = tensor->ne[i];
            copy.nb[i] = tensor->nb[i];
        }
        copy.view_offset = tensor->view_offs;
        for (size_t i = 0; i < GGML_MAX_SRC; ++i) {
            copy.src[i] = snapshot(tensor->src[i]);
        }
        copy.view_src = snapshot(tensor->view_src);
        copy.op = tensor->op;
        copy.type = tensor->type;
        copy.flags = tensor->flags;
        copy.buffer_usage = tensor->buffer == nullptr ? -1 : ggml_backend_buffer_get_usage(tensor->buffer);
        copy.buffer_is_host = tensor->buffer != nullptr && ggml_backend_buffer_is_host(tensor->buffer);
        std::memcpy(copy.op_params, tensor->op_params, sizeof(copy.op_params));
        std::memcpy(copy.name, tensor->name, sizeof(copy.name));
        copy.name[sizeof(copy.name) - 1] = '\0';

        // Inputs have already been populated by llama_decode when ask=true is
        // invoked. Cache leaves and model weights are deliberately not copied.
        if ((tensor->flags & GGML_TENSOR_FLAG_INPUT) != 0) {
            const size_t size = ggml_nbytes(tensor);
            const size_t limit = std::min(max_input_bytes, static_cast<size_t>(std::numeric_limits<uint32_t>::max()));
            if (inputs.size() > limit || size > limit - inputs.size()) {
                throw std::length_error("graph input capture exceeds byte limit");
            }
            if (!ggml_is_contiguous(tensor)) {
                throw std::runtime_error("noncontiguous graph input");
            }
            if (tensor->buffer == nullptr || tensor->data == nullptr) {
                throw std::runtime_error("unallocated graph input");
            }
            copy.input_offset = static_cast<uint32_t>(inputs.size());
            copy.input_size = static_cast<uint32_t>(size);
            inputs.resize(inputs.size() + size);
            ggml_backend_tensor_get(tensor, inputs.data() + copy.input_offset, 0, size);
        }
        tensors[id] = copy;
        return id;
    }
};

extern "C" penzai_graph_capture * penzai_graph_capture_create(size_t max_input_bytes) {
    try {
        return new penzai_graph_capture(max_input_bytes);
    } catch (...) {
        return nullptr;
    }
}

extern "C" void penzai_graph_capture_free(penzai_graph_capture * capture) {
    delete capture;
}

extern "C" void penzai_graph_capture_reset(penzai_graph_capture * capture) {
    if (capture == nullptr) return;
    capture->identities.clear();
    capture->tensors.clear();
    capture->schedule.clear();
    capture->inputs.clear();
    capture->error = nullptr;
}

extern "C" bool penzai_graph_capture_eval(ggml_tensor * tensor, bool ask, void * user_data) {
    auto * capture = static_cast<penzai_graph_capture *>(user_data);
    if (capture == nullptr || !ask || capture->error != nullptr) return false;
    try {
        capture->schedule.push_back(capture->snapshot(tensor));
    } catch (const std::bad_alloc &) {
        capture->error = "out of memory while capturing GGML graph";
    } catch (const std::length_error &) {
        capture->error = "GGML graph capture exceeds configured size limit";
    } catch (...) {
        capture->error = "GGML graph input is unavailable or unsupported";
    }
    return false;
}

extern "C" bool penzai_graph_capture_ok(const penzai_graph_capture * capture) {
    return capture != nullptr && capture->error == nullptr && !capture->schedule.empty();
}

extern "C" const char * penzai_graph_capture_error(const penzai_graph_capture * capture) {
    if (capture == nullptr) return "null GGML graph capture";
    if (capture->error != nullptr) return capture->error;
    if (capture->schedule.empty()) return "GGML graph capture is empty";
    return "";
}

extern "C" size_t penzai_graph_capture_tensor_count(const penzai_graph_capture * capture) {
    return capture == nullptr ? 0 : capture->tensors.size();
}

extern "C" const penzai_graph_tensor * penzai_graph_capture_tensors(const penzai_graph_capture * capture) {
    return capture == nullptr ? nullptr : capture->tensors.data();
}

extern "C" size_t penzai_graph_capture_schedule_count(const penzai_graph_capture * capture) {
    return capture == nullptr ? 0 : capture->schedule.size();
}

extern "C" const uint32_t * penzai_graph_capture_schedule(const penzai_graph_capture * capture) {
    return capture == nullptr ? nullptr : capture->schedule.data();
}

extern "C" size_t penzai_graph_capture_input_count(const penzai_graph_capture * capture) {
    return capture == nullptr ? 0 : capture->inputs.size();
}

extern "C" const uint8_t * penzai_graph_capture_inputs(const penzai_graph_capture * capture) {
    return capture == nullptr ? nullptr : capture->inputs.data();
}
