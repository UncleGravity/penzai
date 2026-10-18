#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
namespace gdn_test {
using Words = std::array<uint32_t,128>;
using Floats = std::array<float,128>;
inline uint32_t bits(float x) { uint32_t u; std::memcpy(&u,&x,4); return u; }
inline float value(uint32_t u) { float x; std::memcpy(&x,&u,4); return x; }
// Independent integer models of the reused leaves, including their explicit
// truncation, FTZ and signed-zero behavior. CPU reference below calls the actual
// shared scalar recurrence rather than this model.
inline uint32_t multiply(uint32_t x,uint32_t y) {
    int ex=(x>>23)&255,ey=(y>>23)&255; uint32_t sign=(x^y)&0x80000000u;
    if(!ex || !ey)return 0;
    uint64_t p=uint64_t((x&0x7fffff)|0x800000)*((y&0x7fffff)|0x800000);
    bool high=p>=(uint64_t(1)<<47); int e=ex+ey-127+high;
    if(e<=0)return sign;
    if(e>=255)return sign|0x7f7fffff;
    return sign|(uint32_t(e)<<23)|uint32_t((p>>(high?24:23))&0x7fffff);
}
inline uint32_t add(uint32_t x,uint32_t y) {
    int ex=(x>>23)&255,ey=(y>>23)&255;
    if(!ex)return y;if(!ey)return x;
    uint32_t big=ex>=ey?x:y,small=ex>=ey?y:x;
    int e=std::max(ex,ey),d=std::abs(ex-ey);
    uint32_t p=(big&0x7fffff)|0x800000,q=d>24?0:((small&0x7fffff)|0x800000)>>d;
    uint32_t sign=(q>p?small:big)&0x80000000u;
    uint32_t total=((x^y)&0x80000000u)?(p>q?p-q:q-p):p+q;
    if(!total)return sign;
    int lead=31-__builtin_clz(total),shift=lead-23;e+=shift;
    if(e<=0)return sign;if(e>=255)return sign|0x7f7fffff;
    uint32_t norm=shift>=0?total>>shift:total<<-shift;
    return sign|(uint32_t(e)<<23)|(norm&0x7fffff);
}
inline uint32_t row(Words &s,const Words&q,const Words&k,uint32_t v,uint32_t decay,uint32_t beta,uint32_t scale) {
    uint32_t prediction=0,answer=0;
    for(unsigned i=0;i<128;++i){s[i]=multiply(s[i],decay);prediction=add(prediction,multiply(s[i],k[i]));}
    uint32_t delta=multiply(add(v,prediction^0x80000000u),beta);
    for(unsigned i=0;i<128;++i){s[i]=add(s[i],multiply(delta,k[i]));answer=add(answer,multiply(s[i],q[i]));}
    return multiply(answer,scale);
}
struct Case { Words state,q,k,out,cpu;uint32_t v,decay,beta,scale,answer,cpu_answer; };
} // namespace gdn_test
