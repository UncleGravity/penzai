// SPDX-License-Identifier: Apache-2.0
#include "penzai/model.hpp"

#include <bit>
#include <fcntl.h>
#include <map>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_set>

#include "penzai/bytes.hpp"

namespace penzai {
namespace {

// GGUF stores ggml type numbers. These differ from MODEL_SPEC_WEIGHT_FMT.
constexpr uint32_t kF32 = 0;
constexpr uint32_t kQ1 = 41;
constexpr uint32_t kQ2 = 42;

size_t tensor_size(uint32_t type, uint64_t ne0, uint64_t ne1) {
    if (ne0 == 0 || ne1 == 0) return 0;
    const size_t group = type == kQ1 ? 128 : type == kQ2 ? 64 : 1;
    const size_t bytes = type == kF32 ? 4 : 18;
    if ((type != kF32 && type != kQ1 && type != kQ2) || ne0 % group != 0 ||
        ne0 / group > SIZE_MAX / bytes / ne1) return 0;
    return static_cast<size_t>(ne0 / group * bytes * ne1);
}

struct Cursor {
    std::span<const uint8_t> buf;
    size_t pos = 0;

    bool read_u32(uint32_t& value) {
        if (buf.size() - pos < 4) return false;
        value = read_u32_le(buf, pos);
        pos += 4;
        return true;
    }
    bool read_u64(uint64_t& value) {
        uint32_t lo = 0, hi = 0;
        if (!read_u32(lo) || !read_u32(hi)) return false;
        value = lo | (static_cast<uint64_t>(hi) << 32);
        return true;
    }
    bool read_string(std::string_view& out) {
        uint64_t len = 0;
        if (!read_u64(len) || len > buf.size() - pos) return false;
        out = {reinterpret_cast<const char*>(buf.data() + pos), static_cast<size_t>(len)};
        pos += static_cast<size_t>(len);
        return true;
    }
    bool skip_value(uint32_t type) {
        uint64_t count = 1;
        if (type == 9 && (!read_u32(type) || !read_u64(count))) return false;  // Array
        if (type == 8) {
            std::string_view str;
            for (uint64_t i = 0; i < count; ++i) {
                if (!read_string(str)) return false;
            }
            return true;
        }
        // Fixed-width scalar elements in GGUF metadata type order.
        constexpr size_t widths[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        if (type >= std::size(widths) || !widths[type] || count > (buf.size() - pos) / widths[type]) {
            return false;
        }
        pos += static_cast<size_t>(count) * widths[type];
        return true;
    }
};

}  // namespace

Result<EngineModelTensors> bind_bonsai_model(const TensorMap& tensors) {
    const auto emb = tensors.find("token_embd.weight");
    if (emb == tensors.end()) return Error{ErrorCode::InvalidArgument, "missing token_embd.weight"};
    const auto type = emb->second.type;
    if (type != kQ1 && type != kQ2) {
        return Error{ErrorCode::Unsupported, "expected Q1_0 or Q2_0 (group 64) weights"};
    }

    EngineModelTensors model;
    auto& spec = model.spec;
    if (emb->second.ne0 == EngineModelSpec::bonsai_1_7b().model_dim) {
        spec = EngineModelSpec::bonsai_1_7b();
    } else if (emb->second.ne0 == EngineModelSpec::bonsai_4b().model_dim) {
        spec = EngineModelSpec::bonsai_4b();
    } else {
        return Error{ErrorCode::Unsupported, "unsupported embedding width, expected Bonsai 1.7B or 4B"};
    }
    model.format = type == kQ1 ? EngineWeightFormat::Q1_0 : EngineWeightFormat::Q2_0;

    auto get = [&](const std::string& name, uint32_t ne0, uint32_t ne1 = 1) -> Result<std::span<const uint8_t>> {
        const auto it = tensors.find(name);
        if (it == tensors.end()) return Error{ErrorCode::InvalidArgument, "missing tensor: " + name};
        const TensorView& t = it->second;
        const auto expected_type = ne1 == 1 ? kF32 : type;
        if (!t.data || t.type != expected_type || t.ne0 != ne0 || t.ne1 != ne1 ||
            t.nbytes != tensor_size(expected_type, ne0, ne1)) {
            return Error{ErrorCode::InvalidArgument, "wrong type, dimensions or byte length for " + name};
        }
        return std::span<const uint8_t>(static_cast<const uint8_t*>(t.data), t.nbytes);
    };

    const auto dim = spec.model_dim;
    PENZAI_TRY_ASSIGN(model.embedding, get("token_embd.weight", dim, spec.vocab_size));
    model.lm_head = model.embedding;
    PENZAI_TRY_ASSIGN(model.output_norm, get("output_norm.weight", dim));
    model.layers.resize(spec.layers);
    for (uint16_t i = 0; i < spec.layers; ++i) {
        auto& layer = model.layers[i];
        const std::string p = "blk." + std::to_string(i) + ".";
        PENZAI_TRY_ASSIGN(layer.wq, get(p + "attn_q.weight", dim, spec.query_width()));
        PENZAI_TRY_ASSIGN(layer.wk, get(p + "attn_k.weight", dim, spec.kv_width()));
        PENZAI_TRY_ASSIGN(layer.wv, get(p + "attn_v.weight", dim, spec.kv_width()));
        PENZAI_TRY_ASSIGN(layer.wo, get(p + "attn_output.weight", spec.query_width(), dim));
        PENZAI_TRY_ASSIGN(layer.wgate, get(p + "ffn_gate.weight", dim, spec.ffn_dim));
        PENZAI_TRY_ASSIGN(layer.wup, get(p + "ffn_up.weight", dim, spec.ffn_dim));
        PENZAI_TRY_ASSIGN(layer.wdown, get(p + "ffn_down.weight", spec.ffn_dim, dim));
        PENZAI_TRY_ASSIGN(layer.attn_norm, get(p + "attn_norm.weight", dim));
        PENZAI_TRY_ASSIGN(layer.attn_q_norm, get(p + "attn_q_norm.weight", spec.head_dim));
        PENZAI_TRY_ASSIGN(layer.attn_k_norm, get(p + "attn_k_norm.weight", spec.head_dim));
        PENZAI_TRY_ASSIGN(layer.ffn_norm, get(p + "ffn_norm.weight", dim));
    }
    if (tensors.size() != 2u + 11u * spec.layers) {
        return Error{ErrorCode::Unsupported, "unexpected weights or biases for tied-embedding Bonsai"};
    }
    return model;
}

Result<GgufFile> GgufFile::load(const std::string& path) {
    // Keep tensor data file-backed while packing into XRT, especially for 4B Q2_0.
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return Error{ErrorCode::IoFailure, "failed to open GGUF file: " + path};
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 24) {
        ::close(fd);
        return Error{ErrorCode::BadHeader, "invalid or truncated GGUF file"};
    }
    const size_t size = static_cast<size_t>(st.st_size);
    void* data = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (data == MAP_FAILED) return Error{ErrorCode::IoFailure, "failed to map GGUF file"};
    GgufFile out;
    out.mapping_.reset(static_cast<uint8_t*>(data), [size](uint8_t* p) { ::munmap(p, size); });

    Cursor c{{out.mapping_.get(), size}};
    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!c.read_u32(magic) || magic != 0x46554747U || !c.read_u32(version) ||
        (version != 2 && version != 3) || !c.read_u64(n_tensors) || !c.read_u64(n_kv) ||
        n_tensors == 0 || n_tensors > 512 || n_kv > 4096) {
        return Error{ErrorCode::BadHeader, "invalid GGUF header or unsupported table size"};
    }

    uint32_t alignment = 32;
    std::unordered_set<std::string_view> keys;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string_view key;
        uint32_t type = 0;
        if (!c.read_string(key) || key.empty() || key.size() > 65535 || !keys.insert(key).second ||
            !c.read_u32(type)) return Error{ErrorCode::BadHeader, "invalid GGUF metadata key"};
        if (key == "general.alignment") {
            if (type != 4 || !c.read_u32(alignment) || !std::has_single_bit(alignment)) {
                return Error{ErrorCode::BadHeader, "invalid GGUF alignment"};
            }
        } else if (key == "general.architecture" || key == "qwen3.rope.scaling.type") {
            std::string_view value;
            const auto expected = key == "general.architecture" ? "qwen3" : "yarn";
            if (type != 8 || !c.read_string(value) || value != expected) {
                return Error{ErrorCode::Unsupported, "expected " + std::string(key) + " = " + expected};
            }
        } else if (key.starts_with("qwen3.")) {
            uint32_t value = 0;
            const bool is_float = key == "qwen3.rope.scaling.factor" || key == "qwen3.rope.freq_base" ||
                                  key == "qwen3.attention.layer_norm_rms_epsilon";
            if (type != (is_float ? 6u : 4u) || !c.read_u32(value)) {
                return Error{ErrorCode::Unsupported, "invalid model metadata: " + std::string(key)};
            }
            out.parameters_.emplace(key, value);
        } else if (!c.skip_value(type)) {
            return Error{ErrorCode::BadHeader, "invalid GGUF metadata value"};
        }
    }

    // Offsets are relative to the aligned end of the complete tensor directory.
    std::map<uint64_t, std::string> offsets;
    for (uint64_t i = 0; i < n_tensors; ++i) {
        std::string_view name;
        uint32_t rank = 0, type = 0;
        uint64_t ne0 = 0, ne1 = 1, offset = 0;
        if (!c.read_string(name) || name.empty() || name.size() > 64 ||
            !c.read_u32(rank) || (rank != 1 && rank != 2) ||
            !c.read_u64(ne0) || (rank == 2 && !c.read_u64(ne1)) ||
            ne0 > INT64_MAX || ne1 > INT64_MAX || !c.read_u32(type) || !c.read_u64(offset) ||
            offset % alignment != 0 || !offsets.emplace(offset, name).second) {
            return Error{ErrorCode::BadHeader, "invalid GGUF tensor descriptor or offset"};
        }
        const size_t bytes = tensor_size(type, ne0, ne1);
        if (!bytes) return Error{ErrorCode::Unsupported, "invalid or unsupported tensor: " + std::string(name)};
        const TensorView view{nullptr, bytes, type, static_cast<int64_t>(ne0), static_cast<int64_t>(ne1)};
        if (!out.tensors_.emplace(name, view).second) {
            return Error{ErrorCode::BadHeader, "duplicate GGUF tensor: " + std::string(name)};
        }
    }
    const size_t base = (c.pos + alignment - 1u) & ~(static_cast<size_t>(alignment) - 1u);
    if (base > size) return Error{ErrorCode::BadHeader, "truncated GGUF tensor directory"};
    uint64_t limit = size - base;
    for (auto it = offsets.rbegin(); it != offsets.rend(); ++it) {
        const auto& [offset, name] = *it;
        auto& t = out.tensors_.at(name);
        if (offset > limit || t.nbytes > limit - offset) {
            return Error{ErrorCode::BadHeader, "overlapping or truncated GGUF tensor: " + name +
                (t.type == kQ2 ? " (Q2_0 must use group 64)" : "")};
        }
        t.data = out.mapping_.get() + base + offset;
        limit = offset;
    }
    return out;
}

Result<std::span<const uint8_t>> GgufFile::tensor_bytes(const std::string& name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) return Error{ErrorCode::InvalidArgument, "missing tensor: " + name};
    return std::span<const uint8_t>(static_cast<const uint8_t*>(it->second.data), it->second.nbytes);
}

Result<EngineModelTensors> GgufFile::bind_bonsai_model() const {
    PENZAI_TRY_ASSIGN(auto model, penzai::bind_bonsai_model(tensors_));
    const auto& s = model.spec;
    const std::pair<const char*, uint32_t> expected[] = {
        {"qwen3.block_count", s.layers},
        {"qwen3.context_length", s.context_length},
        {"qwen3.embedding_length", s.model_dim},
        {"qwen3.feed_forward_length", s.ffn_dim},
        {"qwen3.attention.head_count", s.query_heads},
        {"qwen3.attention.head_count_kv", s.kv_heads},
        {"qwen3.attention.key_length", s.head_dim},
        {"qwen3.attention.value_length", s.head_dim},
        {"qwen3.rope.scaling.original_context_length", s.rope_original_context},
        {"qwen3.rope.scaling.factor", f32_to_bits(s.rope_scaling_factor)},
        {"qwen3.rope.freq_base", f32_to_bits(s.rope_freq_base)},
        {"qwen3.attention.layer_norm_rms_epsilon", f32_to_bits(1e-6f)},
    };
    for (const auto& [key, value] : expected) {
        auto it = parameters_.find(key);
        if (it != parameters_.end() && it->second != value) {
            return Error{ErrorCode::Unsupported, std::string("unsupported value for ") + key};
        }
    }
    return model;
}

}  // namespace penzai
