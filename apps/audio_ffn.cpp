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
#include <string>
#include <string_view>
#include <vector>

#include "penzai/device.hpp"
#include "penzai/packing.hpp"
#include "penzai/types.hpp"

using namespace penzai;

namespace {

void print_usage(const char* argv0) {
    std::fprintf(stderr,
                 "Usage: %s [--backend cpu-ref|asic-sim|asic] [--mmio 0xA0010000] "
                 "[--frames 4] [--layer-dir <dir-with-npy-files>]\n",
                 argv0);
}

// Minimal NPY v1/v2 loader (zero third-party dependencies).
bool read_npy_bytes(const std::string& path, std::vector<uint8_t>& out_payload) {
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
    f.seekg(static_cast<std::streamoff>(hdr_len), std::ios::cur);
    if (!f) return false;
    out_payload.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return !out_payload.empty();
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
    std::vector<uint8_t> w1_raw, s1_raw, b1_raw, w2_raw, s2_raw, b2_raw;
    if (!read_npy_bytes(dir + "/linear1.codes_int8.npy", w1_raw) ||
        !read_npy_bytes(dir + "/linear1.scale_fp16.npy", s1_raw) ||
        !read_npy_bytes(dir + "/linear1.bias_fp32.npy", b1_raw) ||
        !read_npy_bytes(dir + "/linear2.codes_int8.npy", w2_raw) ||
        !read_npy_bytes(dir + "/linear2.scale_fp16.npy", s2_raw) ||
        !read_npy_bytes(dir + "/linear2.bias_fp32.npy", b2_raw)) {
        return false;
    }
    if (b1_raw.size() % sizeof(float) != 0 || b2_raw.size() % sizeof(float) != 0) return false;
    layer.d_ff = static_cast<uint32_t>(b1_raw.size() / sizeof(float));
    layer.d_model = static_cast<uint32_t>(b2_raw.size() / sizeof(float));
    if (w1_raw.size() != static_cast<size_t>(layer.d_ff) * layer.d_model ||
        w2_raw.size() != static_cast<size_t>(layer.d_model) * layer.d_ff ||
        s1_raw.size() != static_cast<size_t>(layer.d_ff) * sizeof(uint16_t) ||
        s2_raw.size() != static_cast<size_t>(layer.d_model) * sizeof(uint16_t)) {
        return false;
    }
    layer.w1.resize(w1_raw.size());
    std::memcpy(layer.w1.data(), w1_raw.data(), w1_raw.size());
    layer.s1.resize(layer.d_ff);
    std::memcpy(layer.s1.data(), s1_raw.data(), s1_raw.size());
    layer.b1.resize(layer.d_ff);
    std::memcpy(layer.b1.data(), b1_raw.data(), b1_raw.size());

    layer.w2.resize(w2_raw.size());
    std::memcpy(layer.w2.data(), w2_raw.data(), w2_raw.size());
    layer.s2.resize(layer.d_model);
    std::memcpy(layer.s2.data(), s2_raw.data(), s2_raw.size());
    layer.b2.resize(layer.d_model);
    std::memcpy(layer.b2.data(), b2_raw.data(), b2_raw.size());
    return true;
}

FfnLayer make_synthetic_fastconformer_layer() {
    FfnLayer l;
    l.d_model = 176;
    l.d_ff = 704;
    l.w1.resize(static_cast<size_t>(l.d_ff) * l.d_model);
    l.s1.assign(l.d_ff, f32_to_f16_bits(0.0625f));
    l.b1.assign(l.d_ff, 0.01f);
    for (uint32_t r = 0; r < l.d_ff; ++r) {
        for (uint32_t c = 0; c < l.d_model; ++c) {
            const uint32_t zpos = (r + c / 4u) % 4u;
            l.w1[r * l.d_model + c] =
                ((c % 4u) == zpos) ? int8_t{0} : (((r * 3u + c) % 2u) ? int8_t{1} : int8_t{-1});
        }
    }
    l.w2.resize(static_cast<size_t>(l.d_model) * l.d_ff);
    l.s2.assign(l.d_model, f32_to_f16_bits(0.0625f));
    l.b2.assign(l.d_model, -0.005f);
    for (uint32_t r = 0; r < l.d_model; ++r) {
        for (uint32_t c = 0; c < l.d_ff; ++c) {
            const uint32_t zpos = (r + c / 4u) % 4u;
            l.w2[r * l.d_ff + c] =
                ((c % 4u) == zpos) ? int8_t{0} : (((r + c * 5u) % 2u) ? int8_t{1} : int8_t{-1});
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
            frames = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 0));
        } else if (arg == "--layer-dir" && i + 1 < argc) {
            layer_dir = argv[++i];
        } else {
            print_usage(argv[0]);
            return 2;
        }
    }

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

    std::unique_ptr<WireTransport> tr;
    if (backend == "cpu-ref") {
        tr = make_cpu_ref_transport();
    } else if (backend == "asic-sim") {
        auto r = make_verilator_asic_transport();
        if (!r) {
            std::fprintf(stderr, "ERROR: asic-sim unavailable: %s\n", r.error().message.c_str());
            return 1;
        }
        tr = std::move(*r);
    } else if (backend == "asic") {
        auto r = make_kr260_asic_transport(mmio_base);
        if (!r) {
            std::fprintf(stderr, "ERROR: KR260 ASIC open failed: %s\n", r.error().message.c_str());
            return 1;
        }
        tr = std::move(*r);
    } else {
        std::fprintf(stderr, "ERROR: unknown backend '%s'\n", backend.c_str());
        return 2;
    }

    AsicClient client(std::move(tr));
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
    const auto start = std::chrono::steady_clock::now();
    const uint64_t cyc0 = client.transport().total_cycles();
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
    const auto m1 = linear(x_in, layer.d_model, *p1);
    if (!m1) {
        std::fprintf(stderr, "ERROR: linear1 failed: %s\n", m1.error().message.c_str());
        return 1;
    }
    for (uint32_t f = 0; f < frames; ++f) {
        for (uint32_t c = 0; c < layer.d_ff; ++c) {
            const size_t i = static_cast<size_t>(f) * layer.d_ff + c;
            y_hw[i] = silu(y_hw[i] + layer.b1[c]);
        }
    }

    const auto m2 = linear(y_hw, layer.d_ff, *p2);
    if (!m2) {
        std::fprintf(stderr, "ERROR: linear2 failed: %s\n", m2.error().message.c_str());
        return 1;
    }
    for (uint32_t f = 0; f < frames; ++f) {
        for (uint32_t c = 0; c < layer.d_model; ++c) {
            y_hw[static_cast<size_t>(f) * layer.d_model + c] += layer.b2[c];
        }
    }
    const uint64_t total_rtl_cycles = client.transport().total_cycles() - cyc0;

    const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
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

    std::printf("FastConformer FFN  backend=%s  source=%s  frames=%u  (%u->%u->%u)\n",
                backend.c_str(), layer_dir.empty() ? "synthetic" : layer_dir.c_str(),
                frames, layer.d_model, layer.d_ff, layer.d_model);
    std::printf("  weights=%s/%s  tile_k=%u/%u\n",
                p1->wformat == WeightFormat::Sherry34 ? "SHERRY34" : "Q2_0",
                p2->wformat == WeightFormat::Sherry34 ? "SHERRY34" : "Q2_0",
                p1->tile_k, p2->tile_k);
    std::printf("  workspace_bytes=%zu  wall=%.3f ms\n", workspace_bytes, wall_ms);
    std::printf("  cosine=%.6f  rtl_cycles=%llu  tiles=%llu  max_active_banks=%u\n",
                cosine,
                static_cast<unsigned long long>(total_rtl_cycles),
                static_cast<unsigned long long>(m1->tiles_executed + m2->tiles_executed),
                client.transport().max_active_banks());

    if (!(cosine > 0.99)) {
        std::fprintf(stderr, "Layer cosine did not exceed 0.99 against the floating-point reference.\n");
        return 1;
    }
    return client.transport().max_active_banks() <= 1 ? 0 : 1;
}
