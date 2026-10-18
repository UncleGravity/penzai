#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace penzai::experimental::bonsai2_rope {
// Text-only coefficient setup for the validated Prism Bonsai2-2B profile:
// IMRoPE40, rotary64, sections11/11/10/0, t=h=w=position, extra axis0,
// freq_base1e7, freq_scale1, ext_factor0, attn_factor1. These parameters must
// remain part of the model/profile binding. This is position-only setup, not
// CPU fallback for activation computation. Keep float recurrence/order equal
// to pinned GGML ggml_mrope_cache_init; independent pow(base,i) rounds differently.
inline bool coefficients(uint32_t first_position,uint32_t tokens,float *output,size_t elements) {
    if(!output||tokens==0||tokens>8||first_position>512-tokens||elements<size_t(tokens)*64)return false;
    const float scale=std::pow(10000000.0f,-2.0f/64.0f);
    for(uint32_t token=0;token<tokens;++token){
        float theta=float(first_position+token);
        for(uint32_t pair=0;pair<32;++pair){
            output[token*64+pair*2]=std::cos(theta);
            output[token*64+pair*2+1]=std::sin(theta);
            theta*=scale;
        }
    }
    return true;
}
} // namespace penzai::experimental::bonsai2_rope
