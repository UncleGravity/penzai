// SPDX-License-Identifier: Apache-2.0
// Standalone FastConformer ternary Audio Classifier FFN Runner (zero llama.cpp dependency).
// Links directly to libpenzai_runtime and runs on cpu-ref, asic-sim (Verilator RTL), or asic (KR260).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "benchmark.hpp"
#include "penzai/packing.hpp"
#include "penzai/types.hpp"

using namespace penzai;

namespace {

void print_usage(const char* argv0) {
    std::fprintf(stderr,
                 "Usage: %s [--backend cpu-ref|asic-sim|asic] [--mmio 0xA0010000] "
                 "[--repeat 1] [--warmup 0] [--json] [--frames 4] [--layer-dir <dir-with-npy-files>]\n",
                 argv0);
}

// Accept the little-endian, C-order NPY v1/v2 files emitted by numpy.save.
// Bias vectors establish the two dimensions before we read scales or weights.
template <typename T>
bool read_npy(const std::string& path, std::vector<T>& values, const std::string& dtype,
              uint32_t rows = 0, uint32_t cols = 0) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint8_t magic[10]{};
    f.read(reinterpret_cast<char*>(magic), 10);
    if (!f || magic[0] != 0x93 || std::memcmp(magic + 1, "NUMPY", 5) != 0) return false;
    uint32_t hdr_len = 0;
    if (magic[6] == 1) {
        hdr_len = static_cast<uint32_t>(magic[8]) | (static_cast<uint32_t>(magic[9]) << 8u);
    } else if (magic[6] == 2) {
        uint8_t extra[2]{};
        f.read(reinterpret_cast<char*>(extra), 2);
        if (!f) return false;
        hdr_len = static_cast<uint32_t>(magic[8]) | (static_cast<uint32_t>(magic[9]) << 8u) |
                  (static_cast<uint32_t>(extra[0]) << 16u) | (static_cast<uint32_t>(extra[1]) << 24u);
    } else {
        return false;
    }
    if (hdr_len == 0 || hdr_len > 4096) return false;
    std::string header(hdr_len, ' ');
    if (!f.read(header.data(), hdr_len) || header.back() != '\n') return false;
    header.erase(header.find_last_not_of(" \n") + 1);
    const auto start = f.tellg();
    f.seekg(0, std::ios::end);
    const auto bytes = f.tellg() - start;
    if (!f || bytes <= 0) return false;
    if (!rows) {
        if (bytes > 131072 * static_cast<std::streamoff>(sizeof(T))) return false;
        rows = static_cast<uint32_t>(static_cast<size_t>(bytes) / sizeof(T));
    }
    const auto count = static_cast<size_t>(rows) * (cols ? cols : 1);
    if (!rows || static_cast<size_t>(bytes) != count * sizeof(T)) return false;
    std::string shape = std::to_string(rows) + ",";
    if (cols) shape += " " + std::to_string(cols);
    if (header != "{'descr': '" + dtype + "', 'fortran_order': False, 'shape': (" + shape + "), }")
        return false;
    values.resize(count);
    f.seekg(start);
    return static_cast<bool>(f.read(reinterpret_cast<char*>(values.data()), bytes));
}

struct FfnLayer {
    uint32_t d_model = 176;
    uint32_t d_ff = 704;
    std::vector<int8_t> w1;     // [d_ff, d_model] ternary {-1, 0, +1}
    std::vector<uint16_t> s1;   // [d_ff] FP16 per-row scale
    std::vector<float> b1;      // [d_ff]
    std::vector<int8_t> w2;     // [d_model, d_ff] ternary {-1, 0, +1}
    std::vector<uint16_t> s2;   // [d_model] FP16 per-row scale
    std::vector<float> b2;      // [d_model]
};

bool load_layer_from_dir(const std::string& dir, FfnLayer& layer) {
    if (!read_npy(dir + "/linear1.bias_fp32.npy", layer.b1, "<f4") ||
        !read_npy(dir + "/linear2.bias_fp32.npy", layer.b2, "<f4")) return false;
    layer.d_ff = static_cast<uint32_t>(layer.b1.size());
    layer.d_model = static_cast<uint32_t>(layer.b2.size());
    if (!bench::valid_shape(1, layer.d_ff, layer.d_model) ||
        !read_npy(dir + "/linear1.scale_fp16.npy", layer.s1, "<f2", layer.d_ff) ||
        !read_npy(dir + "/linear2.scale_fp16.npy", layer.s2, "<f2", layer.d_model) ||
        !read_npy(dir + "/linear1.codes_int8.npy", layer.w1, "|i1", layer.d_ff, layer.d_model) ||
        !read_npy(dir + "/linear2.codes_int8.npy", layer.w2, "|i1", layer.d_model, layer.d_ff))
        return false;
    const auto finite = [](float v) { return std::isfinite(v); };
    const auto scale = [finite](uint16_t v) { return finite(f16_bits_to_f32(v)); };
    const auto ternary = [](int8_t v) { return v >= -1 && v <= 1; };
    return std::ranges::all_of(layer.s1, scale) && std::ranges::all_of(layer.s2, scale) &&
           std::ranges::all_of(layer.b1, finite) && std::ranges::all_of(layer.b2, finite) &&
           std::ranges::all_of(layer.w1, ternary) && std::ranges::all_of(layer.w2, ternary);
}

FfnLayer make_synthetic_fastconformer_layer() {
    FfnLayer l;
    l.d_model = 176;
    l.d_ff = 704;
    l.w1.resize(static_cast<size_t>(l.d_ff) * l.d_model);
    l.s1.assign(l.d_ff, f32_to_f16_bits(0.0625f));
    l.b1.assign(l.d_ff, 0.01f);
    l.w2.resize(static_cast<size_t>(l.d_model) * l.d_ff);
    l.s2.assign(l.d_model, f32_to_f16_bits(0.0625f));
    l.b2.assign(l.d_model, -0.005f);
    // Vary the signs across rows instead of repeating just four nearly
    // cancelling rows. Keep one zero per quartet and a reproducible input.
    std::mt19937 random(803);
    for (auto* weights : {&l.w1, &l.w2}) {
        for (size_t i = 0; i < weights->size(); i += 4) {
            const auto bits = random();
            for (size_t j = 0; j < 4; ++j)
                (*weights)[i + j] = j == (bits & 3u) ? 0 : (bits & (4u << j)) ? 1 : -1;
        }
    }
    return l;
}

// Auto-detects strict 3:4 SHERRY34 vs general ternary Q2_0 ({-1, 0, +1}),
// padding only the tail columns with zero activations.
bool is_strict_sherry34(std::span<const int8_t> w_nk, uint32_t n_out, uint32_t k_in) {
    if ((k_in % 4u) != 0u) return false;
    for (uint32_t r = 0; r < n_out; ++r) {
        for (uint32_t c = 0; c < k_in; c += 4u) {
            int zeros = 0;
            for (uint32_t j = 0; j < 4u; ++j) {
                const int8_t v = w_nk[r * k_in + c + j];
                if (v < -1 || v > 1) return false;
                if (v == 0) ++zeros;
            }
            if (zeros != 1) return false;
        }
    }
    return true;
}

Result<PackedProjection> pack_ternary_linear(
    std::span<const int8_t> w_nk,
    std::span<const uint16_t> s_n,
    uint32_t n_out,
    uint32_t k_in,
    const DeviceInfo& device) {
    const bool sherry = is_strict_sherry34(w_nk, n_out, k_in);
    const auto chosen_fmt = sherry ? WeightFormat::Sherry34 : WeightFormat::Q2_0;
    const uint32_t align = sherry ? 32u : 64u;
    const uint32_t k_pad = (k_in + align - 1u) & ~(align - 1u);
    // Each output has one scale. Share it across two K32 blocks when possible.
    const bool paired = k_pad % 64u == 0;
    const ScaleGroup sg = paired ? ScaleGroup::K64 : ScaleGroup::K32;
    const uint32_t groups_per_row = k_pad / (paired ? 64u : 32u);

    std::vector<int8_t> w_pad(static_cast<size_t>(n_out) * k_pad, 0);
    std::vector<uint16_t> s_pad(static_cast<size_t>(n_out) * groups_per_row, 0);

    for (uint32_t r = 0; r < n_out; ++r) {
        for (uint32_t g = 0; g < groups_per_row; ++g) {
            s_pad[r * groups_per_row + g] = s_n[r];
        }
        std::memcpy(&w_pad[r * k_pad], &w_nk[r * k_in], k_in);
        if (sherry) {
            for (uint32_t c = k_in; c < k_pad; ++c) {
                w_pad[r * k_pad + c] = ((c % 4u) == 0u) ? int8_t{0} : int8_t{1};
            }
        }
    }
    const auto depth = projection_tile_k(device, n_out, k_pad, chosen_fmt, sg);
    return pack_dense_projection(w_pad, s_pad, n_out, k_pad, chosen_fmt, sg, depth);
}

float silu(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

}  // namespace

int main(int argc, char** argv) {
    bench::Options opts;
    std::string backend = "asic-sim";
    std::string layer_dir;
    uint64_t mmio_base = 0xA0010000ULL;
    uint32_t frames = 4;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--backend" && i + 1 < argc) {
            backend = argv[++i];
        } else if (arg == "--mmio" && i + 1 < argc) {
            mmio_base = std::strtoull(argv[++i], nullptr, 0);
        } else if (arg == "--frames" && i + 1 < argc) {
            if (!bench::number(argv[++i], frames)) return 2;
        } else if (arg == "--layer-dir" && i + 1 < argc) {
            layer_dir = argv[++i];
        } else if (!opts.parse(i, argc, argv)) {
            print_usage(argv[0]);
            return 2;
        }
    }

    if (opts.capture && (opts.warmup || opts.repeat != 1)) return 2;
    FfnLayer layer;
    if (!layer_dir.empty()) {
        if (!load_layer_from_dir(layer_dir, layer)) {
            std::fprintf(stderr, "ERROR: failed to load FastConformer FFN .npy files from %s\n",
                         layer_dir.c_str());
            return 1;
        }
    } else {
        layer = make_synthetic_fastconformer_layer();
    }

    if (!bench::valid_shape(frames, layer.d_ff, layer.d_model)) return 2;
    auto transport = open_transport(backend, mmio_base);
    if (!transport) {
        std::fprintf(stderr, "Cannot open %s: %s\n", backend.c_str(), transport.error().message.c_str());
        return 1;
    }
    auto recorder = std::make_unique<RecordingTransport>(std::move(*transport), opts.capture);
    auto& tap = *recorder;
    AsicClient client(std::move(recorder));
    if (auto r = client.reset(); !r) {
        std::fprintf(stderr, "ERROR: reset failed: %s\n", r.error().message.c_str());
        return 1;
    }

    const auto info = client.info();
    if (!info) {
        std::fprintf(stderr, "ERROR: INFO failed: %s\n", info.error().message.c_str());
        return 1;
    }

    auto p1 = pack_ternary_linear(layer.w1, layer.s1, layer.d_ff, layer.d_model, *info);
    auto p2 = pack_ternary_linear(layer.w2, layer.s2, layer.d_model, layer.d_ff, *info);
    if (!p1 || !p2) {
        std::fprintf(stderr, "ERROR: ternary weight packing failed: %s\n",
                     (!p1 ? p1.error().message : p2.error().message).c_str());
        return 1;
    }

    // Synthetic acoustic frame features x[frames, d_model].
    std::vector<float> x_in(static_cast<size_t>(frames) * layer.d_model);
    for (size_t i = 0; i < x_in.size(); ++i) {
        x_in[i] = std::sin(static_cast<float>(i) * 0.073f) * 0.8f;
    }

    // 1. Hardware execution: linear1 -> bias + SiLU -> linear2 + bias.
    AsicTiler tiler(client, /*overlap_weights=*/false, /*collect_stats=*/false);
    // The tiler completes its reads before returning. Quantize the entire
    // hidden tensor before letting the second projection overwrite it.
    const size_t max_codes = static_cast<size_t>(frames) * std::max(p1->k_in, p2->k_in);
    QuantizedActivations acts;
    acts.q8.reserve(max_codes);
    acts.sx.reserve(max_codes / 32u);
    std::vector<float> y_hw;
    y_hw.reserve(static_cast<size_t>(frames) * std::max(layer.d_ff, layer.d_model));

    auto linear = [&](std::span<const float> input, uint32_t width,
                      const PackedProjection& weights) -> Result<ProjectionMetrics> {
        PENZAI_TRY_VOID(quantize_activations_k32_into(input, frames, width, weights.k_in, acts));
        y_hw.resize(static_cast<size_t>(frames) * weights.n_out);
        return tiler.execute_projection(weights, acts, y_hw);
    };
    bench::Sample sample;
    ProjectionMetrics m1, m2;
    bool reused = false;
    auto forward = [&]() -> Status {
        PENZAI_TRY_ASSIGN(m1, linear(x_in, layer.d_model, *p1));
        const auto* codes = acts.q8.data();
        const auto* scales = acts.sx.data();
        const auto* result = y_hw.data();
        for (size_t i = 0; i < y_hw.size(); ++i)
            y_hw[i] = silu(y_hw[i] + layer.b1[i % layer.d_ff]);
        PENZAI_TRY_ASSIGN(m2, linear(y_hw, layer.d_ff, *p2));
        reused = codes == acts.q8.data() && scales == acts.sx.data() && result == y_hw.data();
        for (size_t i = 0; i < y_hw.size(); ++i)
            y_hw[i] += layer.b2[i % layer.d_model];
        return Ok{};
    };
    if (!sample.measure(tap, opts, forward) || !bench::finish(tap)) return 1;
    const size_t workspace_bytes = acts.q8.capacity() * sizeof(int8_t) + acts.sx.capacity() * sizeof(uint16_t) +
                                   y_hw.capacity() * sizeof(float);

    // 2. FP32 golden reference for end-to-end cosine accuracy verification.
    std::vector<float> h1_gold(static_cast<size_t>(frames) * layer.d_ff, 0.0f);
    for (uint32_t f = 0; f < frames; ++f) {
        for (uint32_t r = 0; r < layer.d_ff; ++r) {
            double acc = 0.0;
            const double sw = static_cast<double>(f16_bits_to_f32(layer.s1[r]));
            for (uint32_t c = 0; c < layer.d_model; ++c) {
                acc += static_cast<double>(x_in[f * layer.d_model + c]) *
                       static_cast<double>(layer.w1[r * layer.d_model + c]) * sw;
            }
            h1_gold[f * layer.d_ff + r] = silu(static_cast<float>(acc) + layer.b1[r]);
        }
    }
    double dot = 0.0, hw_sq = 0.0, gold_sq = 0.0;
    for (uint32_t f = 0; f < frames; ++f) {
        for (uint32_t r = 0; r < layer.d_model; ++r) {
            double acc = 0.0;
            const double sw = static_cast<double>(f16_bits_to_f32(layer.s2[r]));
            for (uint32_t c = 0; c < layer.d_ff; ++c) {
                acc += static_cast<double>(h1_gold[f * layer.d_ff + c]) *
                       static_cast<double>(layer.w2[r * layer.d_ff + c]) * sw;
            }
            const float g = static_cast<float>(acc) + layer.b2[r];
            const float h = y_hw[f * layer.d_model + r];
            dot += static_cast<double>(h) * static_cast<double>(g);
            hw_sq += static_cast<double>(h) * static_cast<double>(h);
            gold_sq += static_cast<double>(g) * static_cast<double>(g);
        }
    }
    const double cosine = dot / (std::sqrt(hw_sq * gold_sq) + 1e-12);

    if (!std::isfinite(cosine) || cosine <= 0.99) {
        std::fprintf(stderr, "Layer cosine %.6f did not exceed 0.99 against the floating-point reference.\n", cosine);
        return 1;
    }
    const auto* fmt1 = p1->wformat == WeightFormat::Sherry34 ? "SHERRY34" : "Q2_0";
    const auto* fmt2 = p2->wformat == WeightFormat::Sherry34 ? "SHERRY34" : "Q2_0";
    const auto tiles = m1.tiles_executed + m2.tiles_executed;
    if (opts.json) {
        std::printf("{\"frames\":%u,\"width\":%u,\"hidden\":%u,\"formats\":[\"%s\",\"%s\"],"
                    "\"tile_k\":[%u,%u],\"tiles\":%" PRIu64 ",\"cosine\":%.9g,\"workspace_bytes\":%zu,",
                    frames, layer.d_model, layer.d_ff, fmt1, fmt2, p1->tile_k, p2->tile_k, tiles, cosine,
                    workspace_bytes);
        std::printf("\"reused_buffers\":%s,", reused ? "true" : "false");
        sample.fields(backend == "asic-sim");
        std::puts("}");
        return !opts.capture || bench::capture(tap, y_hw) ? 0 : 1;
    }
    std::printf("FastConformer FFN  backend=%s  source=%s  frames=%u  (%u->%u->%u)\n",
                backend.c_str(), layer_dir.empty() ? "synthetic" : layer_dir.c_str(),
                frames, layer.d_model, layer.d_ff, layer.d_model);
    std::printf("  weights=%s/%s  tile_k=%u/%u\n", fmt1, fmt2, p1->tile_k, p2->tile_k);
    std::printf("  workspace_bytes=%zu  wall=%.3f ms\n", workspace_bytes, sample.wall_ms);
    std::printf("  cosine=%.6f  cycles=%" PRIu64 "  tiles=%" PRIu64 "  max_active_banks=%u\n",
                cosine, sample.cycles, tiles, tap.max_active_banks());
    return 0;
}
