#pragma once
#include "../gdn_tile/vectors.h"
#include "bonsai2_packed.h"
#include <array>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
namespace b2=penzai::experimental::bonsai2;
using namespace gdn_tile_test;
struct Span{unsigned region,offset,bytes;};
struct Config{
    uint32_t tag=1,decay=bits(.99f),beta=bits(.2f);
    std::array<Span,5> spans={{{0,0,512},{0,512,512},{0,1024,32},{0,2048,2048},{0,1056,32}}};
};
using Packed=std::array<uint8_t,2048>;
static void check(bool b,const char*m){if(!b)throw std::runtime_error(m);}
static Packed encode(const std::array<Words,8>&rows){
    Packed p{};Floats row{};for(unsigned r=0;r<8;++r){for(unsigned i=0;i<128;++i)row[i]=value(rows[r][i]);check(b2::encodePackedRow(row.data(),p.data()+r*256,b2::StatePrecision::f16),"reference F16 overflow");}return p;
}
static Tile rounded(Tile c){
    Packed p=encode(c.state);Floats row{};for(unsigned r=0;r<8;++r){check(b2::decodePackedRow(p.data()+r*256,row.data(),b2::StatePrecision::f16),"reference decode");for(unsigned i=0;i<128;++i)c.state[r][i]=bits(row[i]);}evaluate(c);return c;
}
