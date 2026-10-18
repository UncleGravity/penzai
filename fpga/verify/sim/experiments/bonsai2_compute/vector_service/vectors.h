#pragma once
#include "../gdn/oracle.h"
#include <array>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <vector>
namespace vector_test {
using gdn_test::bits;using gdn_test::value;using gdn_test::multiply;using gdn_test::add;
using Words=std::vector<uint32_t>;
struct Case{unsigned tag=1,op=0,channels=4;std::array<Words,6> data;};
inline unsigned count(unsigned op,unsigned channels,unsigned role){
    if(op==0)return role==0?channels*3:role==1||role==4?channels:role==2?channels*4:0;
    if(op==1)return role==0?2048:role==1?8192:role==4?4:0;
    if(op==2)return 16;return 0;
}
inline void shape(Case&c){for(unsigned r=0;r<6;++r)c.data[r].resize(count(c.op,c.channels,r));}
inline std::array<Words,6> reference(const Case&c,bool cpu=false){
    auto out=c.data;
    if(c.op==0){for(unsigned channel=0;channel<c.channels;++channel){uint32_t sum=0;float scalar=0;
        for(unsigned tap=0;tap<4;++tap){uint32_t x=tap==3?c.data[1][channel]:c.data[0][channel*3+tap],w=c.data[2][channel*4+tap];sum=add(sum,multiply(x,w));scalar+=value(x)*value(w);}
        out[4][channel]=cpu?bits(scalar):sum;out[0][channel*3]=c.data[0][channel*3+1];out[0][channel*3+1]=c.data[0][channel*3+2];out[0][channel*3+2]=c.data[1][channel];}}
    if(c.op==1){for(unsigned row=0;row<4;++row){uint32_t sum=0;float scalar=0;for(unsigned i=0;i<2048;++i){sum=add(sum,multiply(c.data[0][i],c.data[1][i*4+row]));scalar+=value(c.data[0][i])*value(c.data[1][i*4+row]);}out[4][row]=cpu?bits(scalar):sum;}}
    if(c.op==2){for(unsigned h=0;h<16;++h){float x=value(c.data[0][h])+value(c.data[2][h]);float soft=x>20?x:std::log(1.0f+std::exp(x));out[4][h]=bits(std::exp(value(c.data[3][h])*soft));out[5][h]=bits(1.0f/(1.0f+std::exp(-value(c.data[1][h]))));}}
    return out;
}
inline void emit(FILE*f,const Case&c){std::fprintf(f,"%u %u %u\n",c.tag,c.op,c.channels);for(const auto&v:c.data){std::fprintf(f,"%zu\n",v.size());for(auto u:v)std::fprintf(f,"%08x\n",u);}}
inline std::vector<Case> read(const char*path){std::ifstream f(path);unsigned n=0;f>>n;if(!n||n>10000)throw std::runtime_error("vector count");std::vector<Case> cases(n);for(auto&c:cases){f>>std::dec>>c.tag>>c.op>>c.channels;for(unsigned r=0;r<6;++r){unsigned size=0;f>>std::dec>>size;if(size!=count(c.op,c.channels,r))throw std::runtime_error("vector shape");c.data[r].resize(size);for(auto&u:c.data[r])f>>std::hex>>u;}}if(!f)throw std::runtime_error("truncated vectors");return cases;}
}
