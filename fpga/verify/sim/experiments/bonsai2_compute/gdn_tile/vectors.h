#pragma once
#include "../gdn/oracle.h"
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <vector>
namespace gdn_tile_test {
using namespace gdn_test;
// On-disk vectors always contain eight rows sharing Q/K. A four-lane replay
// executes the first/second four rows separately, without changing the oracle.
struct Tile {
    uint32_t tag=0,decay=0,beta=0,scale=0;
    Words q{},k{};
    std::array<Words,8> state{},expected{};
    std::array<uint32_t,8> values{},answers{};
};
inline void emit(FILE*f,const Tile&c) {
    std::fprintf(f,"%08x %08x %08x %08x\n",c.tag,c.decay,c.beta,c.scale);
    for(unsigned i=0;i<128;++i)std::fprintf(f,"%08x %08x\n",c.q[i],c.k[i]);
    for(unsigned row=0;row<8;++row){
        std::fprintf(f,"%08x %08x\n",c.values[row],c.answers[row]);
        for(unsigned i=0;i<128;++i)std::fprintf(f,"%08x %08x\n",c.state[row][i],c.expected[row][i]);
    }
}
inline std::vector<Tile> read(const char*path) {
    std::ifstream f(path);unsigned count=0;f>>count;
    if(!count || count>100000)throw std::runtime_error("invalid vector count");
    std::vector<Tile> result(count);f>>std::hex;
    for(auto&c:result){
        f>>c.tag>>c.decay>>c.beta>>c.scale;
        for(unsigned i=0;i<128;++i)f>>c.q[i]>>c.k[i];
        for(unsigned row=0;row<8;++row){f>>c.values[row]>>c.answers[row];for(unsigned i=0;i<128;++i)f>>c.state[row][i]>>c.expected[row][i];}
    }
    if(!f)throw std::runtime_error("truncated vectors");
    std::string tail;if(f>>tail)throw std::runtime_error("unexpected trailing vector data");
    return result;
}
inline void evaluate(Tile&c) {
    for(unsigned row=0;row<8;++row){c.expected[row]=c.state[row];c.answers[row]=gdn_test::row(c.expected[row],c.q,c.k,c.values[row],c.decay,c.beta,c.scale);}
}
}
