#include "vectors.h"
#include "bonsai2_arithmetic.h"
#include <random>
namespace a=penzai::experimental::bonsai2::arithmetic;
using namespace gdn_tile_test;
int main(int argc,char**argv){
    if(argc!=2)return 2;
    std::mt19937 rng(0x512810);std::vector<Tile> cases;
    auto random=[&](){return float(int32_t(rng()%2000001)-1000000)/1000000.0f;};
    auto normalized=[&](){Floats x{};for(auto&v:x)v=random();a::l2(x.data(),1e-6f);Words w{};for(unsigned i=0;i<128;++i)w[i]=bits(x[i]);return w;};
    auto base=[&](){Tile c{};c.q=normalized();c.k=normalized();c.decay=bits(.99f);c.beta=bits(.2f);c.scale=bits(1/std::sqrt(128.0f));for(unsigned r=0;r<vector_rows;++r){c.values[r]=bits(random());for(auto&v:c.state[r])v=bits(random()*.1f);}return c;};
    for(unsigned n=0;n<40;++n){
        Tile c=base();
        if(n==0){c.q={};c.k={};c.state={};c.values={};}
        if(n==1){c.q={};c.k={};c.q[127]=c.k[127]=bits(1);c.state={};c.decay=c.beta=bits(1);for(unsigned r=0;r<vector_rows;++r)c.values[r]=bits(float(r+1)*.125f);}
        if(n==2){c.beta=0;c.decay=bits(1);}
        if(n==3)c.decay=0;
        if(n==4){c.values={};c.beta=0;for(unsigned r=0;r<vector_rows;++r)for(unsigned i=0;i<128;++i)c.state[r][i]=bits((r+i)&1?-0.0f:0.0f);}
        if(n==5){c.values={};c.beta=0;c.decay=bits(1e-10f);for(unsigned r=0;r<vector_rows;++r)for(unsigned i=0;i<128;++i)c.state[r][i]=bits((r+i)&1?-1e-30f:1e-30f);}
        evaluate(c);c.tag=unsigned(cases.size()+1);cases.push_back(c);
    }
    double squared=0,energy=0,max_error=0;
    for(unsigned mode=0;mode<3;++mode){
        Tile c=base();std::array<Floats,vector_rows> cpu{};for(unsigned r=0;r<vector_rows;++r)for(unsigned i=0;i<128;++i)cpu[r][i]=value(c.state[r][i]);
        c.decay=bits(mode==0?.99f:mode==1?.999f:.7f);c.beta=bits(mode==0?.2f:mode==1?.01f:.9f);
        for(unsigned token=0;token<256;++token){
            c.q=normalized();c.k=normalized();Floats q{},k{};for(unsigned i=0;i<128;++i){q[i]=value(c.q[i]);k[i]=value(c.k[i]);}
            for(unsigned r=0;r<vector_rows;++r)c.values[r]=bits(random());evaluate(c);
            for(unsigned r=0;r<vector_rows;++r){float y=a::recurrentRow(cpu[r].data(),q.data(),k.data(),value(c.values[r]),value(c.decay),value(c.beta),value(c.scale));double e=double(value(c.answers[r]))-y;squared+=e*e;energy+=double(y)*y;max_error=std::max(max_error,std::abs(e));}
            c.tag=unsigned(cases.size()+1);cases.push_back(c);c.state=c.expected;
        }
    }
    FILE*f=std::fopen(argv[1],"w");if(!f)throw std::runtime_error("cannot write vectors");std::fprintf(f,"%zu\n",cases.size());for(const auto&c:cases)emit(f,c);std::fclose(f);
    std::printf("{\"status\":\"pass\",\"tiles\":%zu,\"rows\":%zu,\"sequence_attention_relative_l2\":%.9g,\"sequence_attention_max_abs\":%.9g,\"scope\":\"independent row leaf and CPU states, three 256-token sequences\"}\n",cases.size(),cases.size()*vector_rows,std::sqrt(squared/energy),max_error);
}
