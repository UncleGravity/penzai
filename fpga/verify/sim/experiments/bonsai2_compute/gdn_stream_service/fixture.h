#pragma once
#define GDN_VECTOR_ROWS 16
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
struct Config{uint32_t tag=1;unsigned head=0;std::array<Span,6> spans={{{0,2048,512},{0,1024,512},{0,2560,64},{0,81920,4096},{0,3072,64},{0,94208,128}}};};
using Packed=std::array<uint8_t,4096>;
static void check(bool b,const char*m){if(!b)throw std::runtime_error(m);}
static Packed encode(const std::array<Words,16>&rows){Packed p{};Floats row{};for(unsigned r=0;r<16;++r){for(unsigned i=0;i<128;++i)row[i]=value(rows[r][i]);check(b2::encodePackedRow(row.data(),p.data()+r*256,b2::StatePrecision::f16),"reference F16 overflow");}return p;}
static Tile rounded(Tile c){Packed p=encode(c.state);Floats row{};for(unsigned r=0;r<16;++r){check(b2::decodePackedRow(p.data()+r*256,row.data(),b2::StatePrecision::f16),"reference decode");for(unsigned i=0;i<128;++i)c.state[r][i]=bits(row[i]);}evaluate(c);return c;}
