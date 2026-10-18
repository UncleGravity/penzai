#include "vectors.h"
#include <random>
using namespace vector_test;
int main(int argc,char**argv){
    if(argc!=2)return 2;std::vector<Case> cases;std::mt19937 rng(0x26a8412);
    auto random=[&](){return float(int32_t(rng()%2000001)-1000000)/1000000.f;};
    for(unsigned channels:{4u,8u,12u,16u,128u,512u,1024u,1536u})for(unsigned variant=0;variant<2;++variant){Case c;c.op=0;c.channels=channels;shape(c);for(unsigned role:{0u,1u,2u})for(auto&v:c.data[role])v=bits(random()*(role==2?.25f:1.f));if(variant==0)for(unsigned ch=0;ch<channels;++ch){c.data[0][ch*3]=bits(.125f*float(ch%7));c.data[2][ch*4+3]=bits(.25f);}c.tag=cases.size()+1;cases.push_back(c);}
    for(unsigned n=0;n<8;++n){Case c;c.op=1;c.channels=0;shape(c);for(auto&v:c.data[0])v=bits(random());for(auto&v:c.data[1])v=bits(random()*.01f);if(n==0){std::fill(c.data[0].begin(),c.data[0].end(),0);c.data[0][2047]=bits(1);for(unsigned r=0;r<4;++r)c.data[1][2047*4+r]=bits(float(r+1));}c.tag=cases.size()+1;cases.push_back(c);}
    for(unsigned n=0;n<32;++n){Case c;c.op=2;c.channels=0;shape(c);for(unsigned h=0;h<16;++h){c.data[0][h]=bits(random()*20);c.data[1][h]=bits(random()*20);c.data[2][h]=bits(random()*2);c.data[3][h]=bits(-std::abs(random())*4);}c.tag=cases.size()+1;cases.push_back(c);}
    FILE*f=std::fopen(argv[1],"w");if(!f)throw std::runtime_error("vector output");std::fprintf(f,"%zu\n",cases.size());for(const auto&c:cases)emit(f,c);std::fclose(f);
    std::printf("{\"status\":\"pass\",\"cases\":%zu,\"conv_cases\":16,\"gemv_cases\":8,\"gate_cases\":32}\n",cases.size());
}
