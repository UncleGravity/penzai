// SPDX-License-Identifier: Apache-2.0
#include "penzai/packing.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <string>

namespace penzai {

// ==================== IEEE-754 Binary16 Conversions ====================

uint16_t f32_to_f16_bits(float value) noexcept {
    const uint32_t f = std::bit_cast<uint32_t>(value);
    const uint16_t sign = static_cast<uint16_t>((f >> 16u) & 0x8000u);
    const uint32_t exp = (f >> 23u) & 0xFFu;
    const uint32_t frac = f & 0x7FFFFFu;

    if (exp == 0xFFu) {
        if (frac == 0u) return static_cast<uint16_t>(sign | 0x7C00u);  // Inf
        return static_cast<uint16_t>(sign | 0x7E00u | static_cast<uint16_t>(frac >> 13u));  // NaN
    }

    const int32_t unbiased = static_cast<int32_t>(exp) - 127;
    if (unbiased > 15) {
        return static_cast<uint16_t>(sign | 0x7C00u);  // Overflow -> Inf
    }
    if (unbiased < -25) {
        return sign;  // Underflow -> signed zero
    }
    if (unbiased < -14) {
        // Subnormal binary16
        const uint32_t mant = 0x800000u | frac;
        const uint32_t shift = static_cast<uint32_t>(-14 - unbiased) + 13u;
        uint32_t half_mant = mant >> shift;
        const uint32_t rem_mask = (1u << shift) - 1u;
        const uint32_t rem = mant & rem_mask;
        const uint32_t halfway = 1u << (shift - 1u);
        if (rem > halfway || (rem == halfway && (half_mant & 1u) != 0u)) {
            half_mant += 1u;
        }
        return static_cast<uint16_t>(sign | static_cast<uint16_t>(half_mant));
    }

    uint32_t h_exp = static_cast<uint32_t>(unbiased + 15);
    uint32_t h_frac = frac >> 13u;
    const uint32_t rem = frac & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_frac & 1u) != 0u)) {
        h_frac += 1u;
        if (h_frac == 0x400u) {
            h_frac = 0u;
            h_exp += 1u;
            if (h_exp >= 31u) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | static_cast<uint16_t>(h_exp << 10u) | static_cast<uint16_t>(h_frac));
}

float f16_bits_to_f32(uint16_t bits) noexcept {
    const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16u;
    const uint32_t exp5 = (bits >> 10u) & 0x1Fu;
    const uint32_t frac = bits & 0x3FFu;

    if (exp5 == 0x1Fu) {
        const uint32_t f32 = sign | 0x7F800000u | (frac << 13u);
        return std::bit_cast<float>(f32);
    }
    if (exp5 == 0u) {
        if (frac == 0u) return std::bit_cast<float>(sign);
        uint32_t m = frac;
        int32_t e = -14;
        while ((m & 0x400u) == 0u) {
            m <<= 1u;
            --e;
        }
        m &= 0x3FFu;
        const uint32_t f32 = sign | (static_cast<uint32_t>(e + 127) << 23u) | (m << 13u);
        return std::bit_cast<float>(f32);
    }
    const uint32_t f32 = sign | ((exp5 + 112u) << 23u) | (frac << 13u);
    return std::bit_cast<float>(f32);
}

// ==================== Exact Profile-2 Rev 2 FP32 Scaler & fadd ====================

bool scale_dot_to_fp32_bits(int32_t dot, uint16_t sx_bits, uint16_t sw_bits, uint32_t& out_bits) noexcept {
    const uint32_t sx_exp = (sx_bits >> 10u) & 0x1Fu;
    const uint32_t sw_exp = (sw_bits >> 10u) & 0x1Fu;
    if (sx_exp == 0x1Fu || sw_exp == 0x1Fu) {
        out_bits = 0u;
        return false;  // COMPUTE_FAULT on Inf/NaN scale
    }
    if (dot < -524288 || dot > 524288) {
        out_bits = 0u;
        return false;
    }

    const uint32_t sign_x = (sx_bits >> 15u) & 1u;
    const uint32_t sign_w = (sw_bits >> 15u) & 1u;
    const uint64_t mant_x = (sx_exp == 0u) ? (sx_bits & 0x3FFu) : (1024u | (sx_bits & 0x3FFu));
    const uint64_t mant_w = (sw_exp == 0u) ? (sw_bits & 0x3FFu) : (1024u | (sw_bits & 0x3FFu));
    const int32_t exp_x = (sx_exp == 0u) ? -24 : (static_cast<int32_t>(sx_exp) - 25);
    const int32_t exp_w = (sw_exp == 0u) ? -24 : (static_cast<int32_t>(sw_exp) - 25);

    const uint64_t dot_abs = static_cast<uint64_t>(dot < 0 ? -dot : dot);
    const uint64_t mag_prod = dot_abs * mant_x * mant_w;
    if (mag_prod == 0u) {
        out_bits = 0u;
        return true;
    }

    const uint32_t sign = sign_x ^ sign_w ^ (dot < 0 ? 1u : 0u);
    const uint32_t lead = static_cast<uint32_t>(63 - std::countl_zero(mag_prod));  // 0..40
    const int32_t exp_t = 127 + exp_x + exp_w + static_cast<int32_t>(lead);       // guaranteed [79, 177]

    const uint64_t sig = (lead >= 23u) ? (mag_prod >> (lead - 23u)) : (mag_prod << (23u - lead));
    out_bits = (sign << 31u) | (static_cast<uint32_t>(exp_t) << 23u) | static_cast<uint32_t>(sig & 0x7FFFFFu);
    return true;
}

uint32_t penzai_fadd_bits(uint32_t a_bits, uint32_t b_bits) noexcept {
    const uint32_t sa = (a_bits >> 31u) & 1u;
    const uint32_t sb = (b_bits >> 31u) & 1u;
    const uint32_t ea = (a_bits >> 23u) & 0xFFu;
    const uint32_t eb = (b_bits >> 23u) & 0xFFu;
    const uint32_t ma = a_bits & 0x7FFFFFu;
    const uint32_t mb = b_bits & 0x7FFFFFu;

    const bool a_zero = (ea == 0u);
    const bool b_zero = (eb == 0u);
    if (a_zero && b_zero) return 0u;
    if (a_zero) return b_bits;
    if (b_zero) return a_bits;

    const bool a_ge_b = (ea >= eb);
    const uint32_t exp_big = a_ge_b ? ea : eb;
    const uint32_t exp_diff = a_ge_b ? (ea - eb) : (eb - ea);
    const uint32_t mant_big = (1u << 23u) | (a_ge_b ? ma : mb);
    const uint32_t mant_small = (1u << 23u) | (a_ge_b ? mb : ma);
    const uint32_t sign_big = a_ge_b ? sa : sb;
    const uint32_t sign_small = a_ge_b ? sb : sa;

    const uint32_t mant_small_aligned = (exp_diff > 24u) ? 0u : (mant_small >> exp_diff);
    const bool small_bigger = (mant_small_aligned > mant_big);
    const uint32_t m1 = small_bigger ? mant_small_aligned : mant_big;
    const uint32_t m2 = small_bigger ? mant_big : mant_small_aligned;
    const uint32_t res_sign = small_bigger ? sign_small : sign_big;

    const uint32_t mant_sum = (sign_big == sign_small) ? (m1 + m2) : (m1 - m2);
    if (mant_sum == 0u) return res_sign << 31u;

    const uint32_t lead = static_cast<uint32_t>(31 - std::countl_zero(mant_sum));
    int32_t exp_signed = static_cast<int32_t>(exp_big);
    uint32_t mant_norm = mant_sum;
    if (lead > 23u) {
        const uint32_t r = lead - 23u;
        mant_norm = mant_sum >> r;
        exp_signed += static_cast<int32_t>(r);
    } else if (lead < 23u) {
        const uint32_t l = 23u - lead;
        mant_norm = mant_sum << l;
        exp_signed -= static_cast<int32_t>(l);
    }

    if (exp_signed <= 0) return res_sign << 31u;
    if (exp_signed >= 255) return (res_sign << 31u) | (0xFEu << 23u) | 0x7FFFFFu;
    return (res_sign << 31u) | (static_cast<uint32_t>(exp_signed) << 23u) | (mant_norm & 0x7FFFFFu);
}

// ==================== Exact Profile-2 Rev 3 Streaming Epilogue ====================

uint32_t apply_act_bits(uint32_t x_bits, ActMode act) noexcept {
    if (act == ActMode::None) return x_bits;
    const uint32_t sx = (x_bits >> 31u) & 1u;
    const uint32_t ex = (x_bits >> 23u) & 0xFFu;
    const uint32_t mx = x_bits & 0x7FFFFFu;
    if (act == ActMode::Relu) return sx ? 0u : x_bits;
    if (ex == 0u) return 0u;
    if (ex >= 130u) return sx ? 0u : x_bits;

    static constexpr std::array<uint16_t, 32> kSiluBase = {
        1024, 1151, 1275, 1391, 1497, 1592, 1674, 1745,
        1804, 1853, 1893, 1925, 1951, 1972, 1988, 2001,
        2011, 2019, 2026, 2030, 2034, 2037, 2040, 2042,
        2043, 2044, 2045, 2046, 2046, 2047, 2047, 2047,
    };
    static constexpr std::array<uint8_t, 32> kSiluDiff = {
        127, 124, 116, 106, 95, 82, 71, 59,
        49, 40, 32, 26, 21, 16, 13, 10,
        8, 6, 5, 4, 3, 3, 2, 1,
        1, 1, 1, 0, 1, 0, 0, 0,
    };

    const uint32_t u_shift = 129u - ex;
    const uint32_t u10 = (u_shift >= 10u) ? 0u : (((1u << 9u) | (mx >> 14u)) >> u_shift);
    const uint32_t seg = (u10 >> 5u) & 0x1Fu;
    const uint32_t frac = u10 & 0x1Fu;
    const uint32_t sig_pos = static_cast<uint32_t>(kSiluBase[seg]) +
                             ((static_cast<uint32_t>(kSiluDiff[seg]) * frac) >> 5u);
    const uint32_t sig_val = sx ? (2048u - sig_pos) : sig_pos;
    const uint32_t mant16 = (1u << 15u) | (mx >> 8u);
    const uint32_t prod = mant16 * sig_val;
    const uint32_t lead = static_cast<uint32_t>(31 - std::countl_zero(prod));
    const int32_t exp_out = static_cast<int32_t>(ex) + static_cast<int32_t>(lead) - 26;
    if (exp_out <= 0) return sx << 31u;
    const uint32_t norm = (lead >= 23u) ? (prod >> (lead - 23u)) : (prod << (23u - lead));
    return (sx << 31u) | (static_cast<uint32_t>(exp_out) << 23u) | (norm & 0x7FFFFFu);
}

void requant_k32_block(
    std::span<const uint32_t, 32> y_bits,
    uint16_t& out_sx,
    std::span<int8_t, 32> out_q8) noexcept {
    static constexpr std::array<uint16_t, 16> kRqSxMant = {
        73, 138, 202, 267, 331, 396, 460, 525, 589, 654, 718, 783, 847, 912, 976, 9,
    };
    static constexpr std::array<uint16_t, 16> kRqRecip = {
        1911, 1804, 1710, 1624, 1547, 1476, 1413, 1353, 1300, 1249, 1203, 1160, 1120, 1083, 1048, 1015,
    };

    uint32_t max_abs = 0u;
    for (uint32_t u : y_bits) {
        const uint32_t mag = u & 0x7FFFFFFFu;
        if (mag > max_abs) max_abs = mag;
    }
    const uint32_t max_exp = (max_abs >> 23u) & 0xFFu;
    const uint32_t bin = (max_abs >> 19u) & 0xFu;
    const int32_t bump = (bin == 15u) ? 1 : 0;
    const int32_t sx_exp_s = static_cast<int32_t>(max_exp) - 119 + bump;

    if (max_exp == 0u || sx_exp_s <= 0) {
        out_sx = 0u;
        for (size_t i = 0; i < 32u; ++i) out_q8[i] = 0;
        return;
    }

    uint32_t max_exp_eff = max_exp;
    uint32_t recip = kRqRecip[bin];
    if (sx_exp_s >= 31) {
        out_sx = 0x7BFFu;
        max_exp_eff = 149u;
        recip = 1015u;
    } else {
        out_sx = static_cast<uint16_t>((static_cast<uint32_t>(sx_exp_s) << 10u) | kRqSxMant[bin]);
    }

    for (size_t i = 0; i < 32u; ++i) {
        const uint32_t u = y_bits[i];
        const bool sign = ((u >> 31u) & 1u) != 0u;
        const uint32_t ey = (u >> 23u) & 0xFFu;
        const uint32_t my = (1u << 7u) | ((u >> 16u) & 0x7Fu);
        uint32_t qm = 0u;
        if (ey == 0u) {
            qm = 0u;
        } else if (ey > max_exp_eff) {
            qm = 127u;
        } else {
            const uint32_t dexp = max_exp_eff - ey;
            if (dexp < 8u) {
                const uint32_t sh = 11u + dexp;
                const uint32_t prod = my * recip;
                const uint32_t qr = (prod + (1u << (sh - 1u))) >> sh;
                qm = (qr > 127u) ? 127u : qr;
            }
        }
        out_q8[i] = (sign && qm != 0u) ? static_cast<int8_t>(-static_cast<int32_t>(qm))
                                       : static_cast<int8_t>(qm);
    }
}

// ==================== 5-Format 16-Lane Tile Packing ====================

namespace {

Result<uint8_t> encode_sherry_quartet(std::array<int8_t, 4> q) {
    int zero_idx = -1;
    uint8_t signs = 0u;
    uint8_t nz_pos = 0u;
    for (int i = 0; i < 4; ++i) {
        if (q[static_cast<size_t>(i)] == 0) {
            if (zero_idx != -1) {
                return make_error(ErrorCode::InvalidArgument, "SHERRY34 quartet has more than one zero");
            }
            zero_idx = i;
        } else if (q[static_cast<size_t>(i)] == -1 || q[static_cast<size_t>(i)] == 1) {
            if (q[static_cast<size_t>(i)] < 0) {
                signs |= static_cast<uint8_t>(1u << nz_pos);
            }
            ++nz_pos;
        } else {
            return make_error(ErrorCode::InvalidArgument, "SHERRY34 weight must be in {-1, 0, +1}");
        }
    }
    if (zero_idx < 0 || nz_pos != 3u) {
        return make_error(ErrorCode::InvalidArgument, "SHERRY34 quartet must have exactly one zero");
    }
    return static_cast<uint8_t>(static_cast<uint8_t>(zero_idx) | static_cast<uint8_t>(signs << 2u));
}

int8_t decode_sherry_code(uint8_t code, int k_in_q) noexcept {
    const int z = static_cast<int>(code & 3u);
    if (k_in_q == z) return 0;
    uint8_t neg = 0u;
    if (k_in_q == 0) neg = (code >> 2u) & 1u;
    else if (k_in_q == 1) neg = (z == 0) ? ((code >> 2u) & 1u) : ((code >> 3u) & 1u);
    else if (k_in_q == 2) neg = (z < 2) ? ((code >> 3u) & 1u) : ((code >> 4u) & 1u);
    else neg = (code >> 4u) & 1u;
    return neg ? -1 : 1;
}

}  // namespace

Result<std::vector<uint8_t>> pack_weights_tile(
    std::span<const int8_t> weights_kn,
    uint8_t n,
    uint16_t k,
    WeightFormat wformat) {
    if (n < 1 || n > 64 || k < 32 || k > 256 || (k % 32u) != 0u) {
        return make_error(ErrorCode::InvalidArgument, "Invalid tile (n, k) dimensions");
    }
    if (weights_kn.size() != static_cast<size_t>(k) * static_cast<size_t>(n)) {
        return make_error(ErrorCode::InvalidArgument, "weights_kn span size mismatch");
    }

    const uint32_t panels = (static_cast<uint32_t>(n) + 15u) / 16u;
    const uint32_t blocks = static_cast<uint32_t>(k) / 32u;
    if (wformat == WeightFormat::Q4_0 && panels * blocks > 16u) {
        return make_error(ErrorCode::InvalidArgument, "Q4_0 tile exceeds 4 KiB weight bank");
    }
    if (wformat == WeightFormat::Q8_0 && panels * blocks > 8u) {
        return make_error(ErrorCode::InvalidArgument, "Q8_0 tile exceeds 4 KiB weight bank");
    }

    std::vector<uint32_t> words;
    auto at = [&](uint32_t r, uint32_t c) -> int8_t {
        return weights_kn[static_cast<size_t>(r) * static_cast<size_t>(n) + static_cast<size_t>(c)];
    };

    switch (wformat) {
        case WeightFormat::Q1_0: {
            words.reserve(panels * (k / 2u));
            for (uint32_t p = 0; p < panels; ++p) {
                for (uint32_t r = 0; r < k; r += 2u) {
                    uint32_t w32 = 0u;
                    for (uint32_t half = 0; half < 2u; ++half) {
                        for (uint32_t lane = 0; lane < 16u; ++lane) {
                            const uint32_t col = p * 16u + lane;
                            const int8_t w = (col < n) ? at(r + half, col) : int8_t{-1};
                            if (w != -1 && w != 1) {
                                return make_error(ErrorCode::InvalidArgument, "Q1_0 weight must be -1 or +1");
                            }
                            if (w == 1) w32 |= (1u << (half * 16u + lane));
                        }
                    }
                    words.push_back(w32);
                }
            }
            break;
        }
        case WeightFormat::Q2_0: {
            words.reserve(panels * k);
            for (uint32_t p = 0; p < panels; ++p) {
                for (uint32_t r = 0; r < k; ++r) {
                    uint32_t w32 = 0u;
                    for (uint32_t lane = 0; lane < 16u; ++lane) {
                        const uint32_t col = p * 16u + lane;
                        const int8_t w = (col < n) ? at(r, col) : int8_t{0};
                        if (w < -1 || w > 1) {
                            return make_error(ErrorCode::InvalidArgument, "Q2_0 weight must be in {-1, 0, +1}");
                        }
                        const uint32_t code = static_cast<uint32_t>(w + 1);  // 00=-1, 01=0, 10=+1
                        w32 |= (code << (2u * lane));
                    }
                    words.push_back(w32);
                }
            }
            break;
        }
        case WeightFormat::Sherry34: {
            words.reserve(panels * 5u * (k / 8u));
            for (uint32_t p = 0; p < panels; ++p) {
                for (uint32_t r8 = 0; r8 < k; r8 += 8u) {
                    std::array<uint32_t, 5> chunk{};
                    for (uint32_t q_idx = 0; q_idx < 2u; ++q_idx) {
                        const uint32_t r0 = r8 + q_idx * 4u;
                        for (uint32_t lane = 0; lane < 16u; ++lane) {
                            const uint32_t col = p * 16u + lane;
                            uint8_t code = 0u;
                            if (col < n) {
                                PENZAI_TRY_ASSIGN(code, encode_sherry_quartet({
                                    at(r0, col), at(r0 + 1u, col), at(r0 + 2u, col), at(r0 + 3u, col)}));
                            }
                            const uint32_t bit_pos = q_idx * 80u + lane * 5u;
                            const uint32_t w_i = bit_pos / 32u;
                            const uint32_t b_i = bit_pos % 32u;
                            chunk[w_i] |= (static_cast<uint32_t>(code) << b_i);
                            if (b_i > 27u) {
                                chunk[w_i + 1u] |= (static_cast<uint32_t>(code) >> (32u - b_i));
                            }
                        }
                    }
                    for (uint32_t w : chunk) words.push_back(w);
                }
            }
            break;
        }
        case WeightFormat::Q4_0: {
            words.reserve(panels * k * 2u);
            for (uint32_t p = 0; p < panels; ++p) {
                for (uint32_t r = 0; r < k; ++r) {
                    uint32_t w_lo = 0u, w_hi = 0u;
                    for (uint32_t lane = 0; lane < 16u; ++lane) {
                        const uint32_t col = p * 16u + lane;
                        const int8_t w = (col < n) ? at(r, col) : int8_t{0};
                        if (w < -8 || w > 7) {
                            return make_error(ErrorCode::InvalidArgument, "Q4_0 weight outside [-8, +7]");
                        }
                        const uint32_t q = static_cast<uint32_t>(w + 8) & 0xFu;
                        if (lane < 8u) w_lo |= (q << (4u * lane));
                        else w_hi |= (q << (4u * (lane - 8u)));
                    }
                    words.push_back(w_lo);
                    words.push_back(w_hi);
                }
            }
            break;
        }
        case WeightFormat::Q8_0: {
            words.reserve(panels * k * 4u);
            for (uint32_t p = 0; p < panels; ++p) {
                for (uint32_t r = 0; r < k; ++r) {
                    for (uint32_t grp = 0; grp < 4u; ++grp) {
                        uint32_t w32 = 0u;
                        for (uint32_t sub = 0; sub < 4u; ++sub) {
                            const uint32_t lane = grp * 4u + sub;
                            const uint32_t col = p * 16u + lane;
                            const uint8_t b = (col < n) ? static_cast<uint8_t>(at(r, col)) : 0u;
                            w32 |= (static_cast<uint32_t>(b) << (8u * sub));
                        }
                        words.push_back(w32);
                    }
                }
            }
            break;
        }
    }

    std::vector<uint8_t> out(words.size() * 4u);
    for (size_t i = 0; i < words.size(); ++i) {
        write_u32_le(out, i * 4u, words[i]);
    }
    return out;
}

Result<std::vector<int8_t>> unpack_weights_tile(
    std::span<const uint8_t> packed,
    uint8_t n,
    uint16_t k,
    WeightFormat wformat) {
    if (n < 1 || n > 64 || k < 32 || k > 256 || (k % 32u) != 0u) {
        return make_error(ErrorCode::InvalidArgument, "Invalid tile (n, k) dimensions");
    }
    const uint32_t panels = (static_cast<uint32_t>(n) + 15u) / 16u;
    const uint32_t words_per_blk =
        (wformat == WeightFormat::Q1_0) ? 16u :
        (wformat == WeightFormat::Q2_0) ? 32u :
        (wformat == WeightFormat::Sherry34) ? 20u :
        (wformat == WeightFormat::Q4_0) ? 64u : 128u;
    const size_t need_bytes = static_cast<size_t>(panels) * (k / 32u) * words_per_blk * 4u;
    if (packed.size() < need_bytes) {
        return make_error(ErrorCode::OutOfRange, "Packed weight buffer smaller than tile requires");
    }

    std::vector<int8_t> out(static_cast<size_t>(k) * static_cast<size_t>(n), 0);
    auto set = [&](uint32_t r, uint32_t c, int8_t v) {
        out[static_cast<size_t>(r) * static_cast<size_t>(n) + static_cast<size_t>(c)] = v;
    };

    switch (wformat) {
        case WeightFormat::Q1_0: {
            for (uint32_t p = 0; p < panels; ++p) {
                for (uint32_t j = 0; j < k / 2u; ++j) {
                    const uint32_t w = read_u32_le(packed, static_cast<size_t>(p * (k / 2u) + j) * 4u);
                    for (uint32_t half = 0; half < 2u; ++half) {
                        for (uint32_t lane = 0; lane < 16u; ++lane) {
                            const uint32_t col = p * 16u + lane;
                            if (col < n) {
                                const bool bit = ((w >> (half * 16u + lane)) & 1u) != 0u;
                                set(j * 2u + half, col, bit ? 1 : -1);
                            }
                        }
                    }
                }
            }
            break;
        }
        case WeightFormat::Q2_0: {
            for (uint32_t p = 0; p < panels; ++p) {
                for (uint32_t r = 0; r < k; ++r) {
                    const uint32_t w = read_u32_le(packed, static_cast<size_t>(p * k + r) * 4u);
                    for (uint32_t lane = 0; lane < 16u; ++lane) {
                        const uint32_t col = p * 16u + lane;
                        if (col < n) {
                            const uint32_t code = (w >> (2u * lane)) & 3u;
                            set(r, col, code == 0u ? -1 : (code == 2u ? 1 : 0));
                        }
                    }
                }
            }
            break;
        }
        case WeightFormat::Sherry34: {
            const uint32_t wpp = 5u * (k / 8u);
            for (uint32_t p = 0; p < panels; ++p) {
                for (uint32_t g8 = 0; g8 < k / 8u; ++g8) {
                    std::array<uint32_t, 5> chunk{};
                    for (uint32_t wi = 0; wi < 5u; ++wi) {
                        chunk[wi] = read_u32_le(packed, static_cast<size_t>(p * wpp + g8 * 5u + wi) * 4u);
                    }
                    for (uint32_t q_idx = 0; q_idx < 2u; ++q_idx) {
                        for (uint32_t lane = 0; lane < 16u; ++lane) {
                            const uint32_t col = p * 16u + lane;
                            if (col >= n) continue;
                            const uint32_t bit_pos = q_idx * 80u + lane * 5u;
                            const uint32_t w_i = bit_pos / 32u;
                            const uint32_t b_i = bit_pos % 32u;
                            uint32_t code = (chunk[w_i] >> b_i) & 0x1Fu;
                            if (b_i > 27u) {
                                code |= (chunk[w_i + 1u] << (32u - b_i)) & 0x1Fu;
                            }
                            for (int ki = 0; ki < 4; ++ki) {
                                set(g8 * 8u + q_idx * 4u + static_cast<uint32_t>(ki), col,
                                    decode_sherry_code(static_cast<uint8_t>(code), ki));
                            }
                        }
                    }
                }
            }
            break;
        }
        case WeightFormat::Q4_0: {
            for (uint32_t p = 0; p < panels; ++p) {
                for (uint32_t r = 0; r < k; ++r) {
                    const size_t base = static_cast<size_t>((p * k + r) * 2u) * 4u;
                    const uint32_t w_lo = read_u32_le(packed, base);
                    const uint32_t w_hi = read_u32_le(packed, base + 4u);
                    for (uint32_t lane = 0; lane < 16u; ++lane) {
                        const uint32_t col = p * 16u + lane;
                        if (col < n) {
                            const uint32_t q = ((lane < 8u) ? (w_lo >> (4u * lane))
                                                            : (w_hi >> (4u * (lane - 8u)))) & 0xFu;
                            set(r, col, static_cast<int8_t>(static_cast<int32_t>(q) - 8));
                        }
                    }
                }
            }
            break;
        }
        case WeightFormat::Q8_0: {
            for (uint32_t p = 0; p < panels; ++p) {
                for (uint32_t r = 0; r < k; ++r) {
                    const size_t base = static_cast<size_t>((p * k + r) * 4u) * 4u;
                    for (uint32_t grp = 0; grp < 4u; ++grp) {
                        const uint32_t w = read_u32_le(packed, base + grp * 4u);
                        for (uint32_t sub = 0; sub < 4u; ++sub) {
                            const uint32_t lane = grp * 4u + sub;
                            const uint32_t col = p * 16u + lane;
                            if (col < n) {
                                set(r, col, static_cast<int8_t>((w >> (8u * sub)) & 0xFFu));
                            }
                        }
                    }
                }
            }
            break;
        }
    }
    return out;
}

// ==================== K32 Activation Quantization ====================

Result<QuantizedActivations> quantize_activations_k32(
    std::span<const float> x_mk,
    uint32_t m,
    uint32_t k) {
    QuantizedActivations out;
    PENZAI_TRY_VOID(quantize_activations_k32_into(x_mk, m, k, k, out));
    return out;
}

Status quantize_activations_k32_into(
    std::span<const float> x, uint32_t m, uint32_t width, uint32_t padded_k,
    QuantizedActivations& out) {
    if (m == 0 || width == 0 || padded_k < width || padded_k % 32u != 0u) {
        return make_error(ErrorCode::InvalidArgument, "Invalid activation dimensions or K32 padding");
    }
    if (x.size() != static_cast<size_t>(m) * width) {
        return make_error(ErrorCode::InvalidArgument, "x_mk span size mismatch");
    }

    // Clear reused bytes too. Zero-scale blocks and padded tails skip writes.
    const size_t count = static_cast<size_t>(m) * padded_k;
    out.q8.assign(count, 0);
    out.sx.assign(count / 32u, 0);
    out.m = m;
    out.k = padded_k;
    for (uint32_t row = 0; row < m; ++row) {
        const size_t src = static_cast<size_t>(row) * width;
        const size_t dst = static_cast<size_t>(row) * padded_k;
        for (uint32_t col = 0; col < width; col += 32u) {
            const uint32_t len = std::min(32u, width - col);
            float amax = 0.0f;
            for (uint32_t j = 0; j < len; ++j) {
                const float v = x[src + col + j];
                if (!std::isfinite(v)) {
                    return make_error(ErrorCode::InvalidArgument, "Non-finite activation");
                }
                amax = std::max(amax, std::fabs(v));
            }
            const uint16_t d16 = f32_to_f16_bits(amax / 127.0f);
            if (d16 == 0) continue;
            const float scale = f16_bits_to_f32(d16);
            if (!std::isfinite(scale)) {
                return make_error(ErrorCode::OutOfRange, "Activation scale exceeds FP16 range");
            }
            out.sx[(dst + col) / 32u] = d16;
            for (uint32_t j = 0; j < len; ++j) {
                const long q = std::lround(x[src + col + j] / scale);
                out.q8[dst + col + j] = static_cast<int8_t>(std::clamp<long>(q, -127L, 127L));
            }
        }
    }
    return Ok{};
}

// ==================== Whole-Matrix Tile Repacking ====================

uint16_t projection_tile_k(
    const DeviceInfo& device, uint32_t n_out, uint32_t k_in,
    WeightFormat wformat, ScaleGroup wscale_group) noexcept {
    const bool ternary = wformat == WeightFormat::Q2_0 || wformat == WeightFormat::Sherry34;
    if (!ternary || wscale_group != ScaleGroup::K64 ||
        k_in <= 128u || (device.capabilities & kCapKExt256) == 0u) {
        return 128u;
    }

    // Deeper slices shrink the row batch in Bank 2. Prefer the shallowest depth
    // that cuts at least a third of the K slices. Narrow outputs only benefit
    // reliably when one slice lets every batch reuse its weights.
    const auto slices = [k_in](uint32_t depth) { return 1u + (k_in - 1u) / depth; };
    for (const auto depth : std::array<uint16_t, 2>{192, 256}) {
        if (depth > (device.max_dims >> 16u)) continue;
        if (n_out < 64u && k_in > depth) continue;
        if (3u * slices(depth) <= 2u * slices(128u)) return depth;
    }
    return 128u;
}

Result<PackedProjection> pack_dense_projection(
    std::span<const int8_t> weights_nk,
    std::span<const uint16_t> scales_ng,
    uint32_t n_out,
    uint32_t k_in,
    WeightFormat wformat,
    ScaleGroup wscale_group,
    uint16_t max_tile_k) {
    if (n_out == 0 || k_in == 0 || (k_in % 32u) != 0u) {
        return make_error(ErrorCode::InvalidArgument, "Projection requires N >= 1 and K multiple of 32");
    }
    if (max_tile_k < 32u || max_tile_k > 256u || (max_tile_k % 32u) != 0u) {
        return make_error(ErrorCode::InvalidArgument, "max_tile_k must be a multiple of 32 in [32, 256]");
    }
    const uint32_t grp_size =
        (wscale_group == ScaleGroup::K32) ? 32u :
        (wscale_group == ScaleGroup::K64) ? 64u : 128u;
    if (max_tile_k < grp_size) {
        return make_error(ErrorCode::InvalidArgument, "max_tile_k must be >= weight scale group size");
    }
    if ((k_in % grp_size) != 0u) {
        return make_error(ErrorCode::InvalidArgument, "K must be a multiple of scale group size");
    }
    const uint32_t groups_per_row = k_in / grp_size;
    if (weights_nk.size() != static_cast<size_t>(n_out) * k_in ||
        scales_ng.size() != static_cast<size_t>(n_out) * groups_per_row) {
        return make_error(ErrorCode::InvalidArgument, "Weight or scale span size mismatch");
    }

    PackedProjection proj;
    proj.n_out = n_out;
    proj.k_in = k_in;
    proj.wformat = wformat;
    proj.wscale_group = wscale_group;
    // Align tile_k down to a multiple of grp_size so every tile boundary k0 falls on a scale group edge.
    proj.tile_k = static_cast<uint16_t>((max_tile_k / grp_size) * grp_size);
    // Clamp tile_n so each tile fits Bank 0/1 (4 KiB W) and Bank 2 Sw (256 FP16 scales).
    uint8_t tile_n = 64u;
    const uint32_t max_k_blocks = static_cast<uint32_t>(proj.tile_k) / 32u;
    if (wformat == WeightFormat::Q8_0) {
        tile_n = static_cast<uint8_t>(std::min<uint32_t>(64u, (8u / max_k_blocks) * 16u));
    } else if (wformat == WeightFormat::Q4_0) {
        tile_n = static_cast<uint8_t>(std::min<uint32_t>(64u, (16u / max_k_blocks) * 16u));
    }
    if (wscale_group == ScaleGroup::K32 && max_k_blocks * tile_n > 256u) {
        tile_n = static_cast<uint8_t>((256u / max_k_blocks) & ~uint32_t{15u});
    }
    if (tile_n < 16u) tile_n = 16u;
    proj.tile_n = tile_n;

    for (uint32_t n0 = 0; n0 < n_out; n0 += proj.tile_n) {
        const uint8_t tn = static_cast<uint8_t>(std::min<uint32_t>(proj.tile_n, n_out - n0));
        for (uint32_t k0 = 0; k0 < k_in; k0 += proj.tile_k) {
            const uint16_t tk = static_cast<uint16_t>(std::min<uint32_t>(proj.tile_k, k_in - k0));
            std::vector<int8_t> tile_w(static_cast<size_t>(tk) * tn);
            for (uint32_t r = 0; r < tk; ++r) {
                for (uint32_t c = 0; c < tn; ++c) {
                    tile_w[static_cast<size_t>(r) * tn + c] =
                        weights_nk[static_cast<size_t>(n0 + c) * k_in + (k0 + r)];
                }
            }
            PENZAI_TRY_ASSIGN(auto packed_w, pack_weights_tile(tile_w, tn, tk, wformat));

            const uint32_t gw_rows = wscale_rows(tk, wscale_group);
            const size_t sw_raw_bytes = static_cast<size_t>(gw_rows) * tn * 2u;
            const size_t sw_aligned = (sw_raw_bytes + 3u) & ~size_t{3u};
            std::vector<uint8_t> sw_bytes(sw_aligned, 0u);
            const uint32_t g0 = k0 / grp_size;
            for (uint32_t g = 0; g < gw_rows; ++g) {
                for (uint32_t c = 0; c < tn; ++c) {
                    const uint16_t s = scales_ng[static_cast<size_t>(n0 + c) * groups_per_row + (g0 + g)];
                    write_u16_le(sw_bytes, (static_cast<size_t>(g) * tn + c) * 2u, s);
                }
            }

            proj.tiles.push_back(PackedProjection::Tile{
                .n0 = n0,
                .k0 = k0,
                .n = tn,
                .k = tk,
                .w_bytes = std::move(packed_w),
                .sw_bytes = std::move(sw_bytes),
            });
        }
    }
    return proj;
}

Result<PackedProjection> repack_gguf_tensor(
    std::span<const uint8_t> raw_gguf,
    uint32_t n_out,
    uint32_t k_in,
    WeightFormat wformat,
    const DeviceInfo& device) {
    if (wformat == WeightFormat::Sherry34) {
        return make_error(ErrorCode::Unsupported, "SHERRY34 uses pack_dense_projection (not raw GGUF)");
    }

    ScaleGroup grp = ScaleGroup::K32;
    uint32_t blk_elems = 32u;
    size_t blk_bytes = 18u;
    switch (wformat) {
        case WeightFormat::Q1_0: grp = ScaleGroup::K128; blk_elems = 128u; blk_bytes = 18u; break;
        case WeightFormat::Q2_0: grp = ScaleGroup::K64;  blk_elems = 64u;  blk_bytes = 18u; break;
        case WeightFormat::Q4_0: grp = ScaleGroup::K32;  blk_elems = 32u;  blk_bytes = 18u; break;
        case WeightFormat::Q8_0: grp = ScaleGroup::K32;  blk_elems = 32u;  blk_bytes = 34u; break;
        default: break;
    }
    if (n_out == 0 || k_in == 0 || (k_in % blk_elems) != 0u) {
        return make_error(ErrorCode::InvalidArgument, "GGUF K must be a multiple of quant block size");
    }
    const uint32_t blocks_per_row = k_in / blk_elems;
    const size_t expected_bytes = static_cast<size_t>(n_out) * blocks_per_row * blk_bytes;
    if (raw_gguf.size() < expected_bytes) {
        return make_error(ErrorCode::OutOfRange, "Raw GGUF tensor buffer truncated");
    }

    std::vector<int8_t> weights_nk(static_cast<size_t>(n_out) * k_in);
    std::vector<uint16_t> scales_ng(static_cast<size_t>(n_out) * blocks_per_row);

    for (uint32_t row = 0; row < n_out; ++row) {
        for (uint32_t b = 0; b < blocks_per_row; ++b) {
            const size_t off = (static_cast<size_t>(row) * blocks_per_row + b) * blk_bytes;
            scales_ng[static_cast<size_t>(row) * blocks_per_row + b] = read_u16_le(raw_gguf, off);
            const size_t w_base = static_cast<size_t>(row) * k_in + static_cast<size_t>(b) * blk_elems;

            if (wformat == WeightFormat::Q1_0) {
                for (uint32_t bi = 0; bi < 16u; ++bi) {
                    const uint8_t byte = raw_gguf[off + 2u + bi];
                    for (uint32_t bit = 0; bit < 8u; ++bit) {
                        weights_nk[w_base + bi * 8u + bit] = ((byte >> bit) & 1u) ? 1 : -1;
                    }
                }
            } else if (wformat == WeightFormat::Q2_0) {
                for (uint32_t bi = 0; bi < 16u; ++bi) {
                    const uint8_t byte = raw_gguf[off + 2u + bi];
                    weights_nk[w_base + bi * 4u + 0u] = static_cast<int8_t>(static_cast<int>(byte & 3u) - 1);
                    weights_nk[w_base + bi * 4u + 1u] = static_cast<int8_t>(static_cast<int>((byte >> 2u) & 3u) - 1);
                    weights_nk[w_base + bi * 4u + 2u] = static_cast<int8_t>(static_cast<int>((byte >> 4u) & 3u) - 1);
                    weights_nk[w_base + bi * 4u + 3u] = static_cast<int8_t>(static_cast<int>((byte >> 6u) & 3u) - 1);
                }
            } else if (wformat == WeightFormat::Q4_0) {
                // Standard GGUF Q4_0 layout: low nibbles = elements 0..15, high nibbles = elements 16..31
                for (uint32_t bi = 0; bi < 16u; ++bi) {
                    const uint8_t byte = raw_gguf[off + 2u + bi];
                    weights_nk[w_base + bi] = static_cast<int8_t>(static_cast<int>(byte & 0xFu) - 8);
                    weights_nk[w_base + 16u + bi] = static_cast<int8_t>(static_cast<int>((byte >> 4u) & 0xFu) - 8);
                }
            } else if (wformat == WeightFormat::Q8_0) {
                for (uint32_t bi = 0; bi < 32u; ++bi) {
                    weights_nk[w_base + bi] = static_cast<int8_t>(raw_gguf[off + 2u + bi]);
                }
            }
        }
    }
    const auto depth = projection_tile_k(device, n_out, k_in, wformat, grp);
    return pack_dense_projection(weights_nk, scales_ng, n_out, k_in, wformat, grp, depth);
}

}  // namespace penzai
