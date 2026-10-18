#include "bonsai2_arithmetic.h"
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace a = penzai::experimental::bonsai2::arithmetic;
#include "oracle.h"
using namespace gdn_test;
struct Error {
    double state_squared=0,state_energy=0,answer_squared=0,answer_energy=0;
    double state_max=0,answer_max=0;unsigned words=0;
    void collect(const Case&c){
        for(unsigned i=0;i<128;++i){double x=value(c.out[i]),y=value(c.cpu[i]),d=x-y;state_squared+=d*d;state_energy+=y*y;state_max=std::max(state_max,std::abs(d));++words;}
        double x=value(c.answer),y=value(c.cpu_answer),d=x-y;answer_squared+=d*d;answer_energy+=y*y;answer_max=std::max(answer_max,std::abs(d));
    }
    void print(const char*name,unsigned count)const{
        std::printf("{\"name\":\"%s\",\"rows\":%u,\"state_max_abs\":%.9g,\"state_relative_rms\":%.9g,\"attention_max_abs\":%.9g,\"attention_relative_rms\":%.9g}",name,count,state_max,std::sqrt(state_squared/std::max(state_energy,1e-300)),answer_max,std::sqrt(answer_squared/std::max(answer_energy,1e-300)));
    }
};
int main(int argc,char**argv){
    if(argc!=2)return 2;
    std::vector<Case> cases;std::mt19937 rng(0xb025a1);
    auto random=[&](){return float(int32_t(rng()%2000001)-1000000)/1000000.0f;};
    auto normalized=[&](){Floats x{};for(float &v:x)v=random();a::l2(x.data(),1e-6f);return x;};
    auto make=[&](Words &state,Floats &cpu,const Floats&q,const Floats&k,float v,float decay,float beta){
        Case c{};c.state=state;c.v=bits(v);c.decay=bits(decay);c.beta=bits(beta);c.scale=bits(1.0f/std::sqrt(128.0f));
        for(unsigned i=0;i<128;++i){c.q[i]=bits(q[i]);c.k[i]=bits(k[i]);}
        c.answer=row(state,c.q,c.k,c.v,c.decay,c.beta,c.scale);c.out=state;
        c.cpu_answer=bits(a::recurrentRow(cpu.data(),q.data(),k.data(),v,decay,beta,value(c.scale)));
        for(unsigned i=0;i<128;++i)c.cpu[i]=bits(cpu[i]);
        cases.push_back(c);
    };
    Error one;
    for(unsigned n=0;n<40;++n){
        Words s{};Floats cpu{},q=normalized(),k=normalized();
        for(unsigned i=0;i<128;++i)s[i]=bits(cpu[i]=random()*0.2f);
        float v=random()*2,decay=0.5f+std::abs(random())*0.5f,beta=std::abs(random());
        if(n==0){s={};cpu={};q={};k={};v=0;}
        if(n==1){s={};cpu={};q={};k={};q[127]=k[127]=1;v=1;decay=1;beta=1;}
        if(n==2){beta=0;decay=1;}
        if(n==3){decay=0;}
        if(n==4){for(unsigned i=0;i<128;++i)s[i]=bits(cpu[i]=(i&1)?-0.0f:0.0f);beta=0;v=0;}
        if(n==5){for(unsigned i=0;i<128;++i)s[i]=bits(cpu[i]=(i&1)?-1e-30f:1e-30f);decay=1e-10f;beta=0;v=0;}
        make(s,cpu,q,k,v,decay,beta);one.collect(cases.back());
    }
    std::array<Error,3> sequence{};
    const float decays[]={0.99f,0.999f,0.7f},betas[]={0.2f,0.01f,0.9f};
    for(unsigned mode=0;mode<3;++mode){
        Words s{};Floats cpu{};
        for(unsigned i=0;i<128;++i)s[i]=bits(cpu[i]=random()*0.05f);
        for(unsigned token=0;token<256;++token){make(s,cpu,normalized(),normalized(),random(),decays[mode],betas[mode]);sequence[mode].collect(cases.back());}
    }
    FILE*f=std::fopen(argv[1],"w");if(!f)throw std::runtime_error("open vectors");
    std::fprintf(f,"%zu\n",cases.size());
    for(size_t n=0;n<cases.size();++n){const auto&c=cases[n];
        std::fprintf(f,"%08x %08x %08x %08x %08x %08x %08x\n",unsigned(n+1),c.v,c.decay,c.beta,c.scale,c.answer,c.cpu_answer);
        for(unsigned i=0;i<128;++i)std::fprintf(f,"%08x %08x %08x %08x %08x\n",c.state[i],c.q[i],c.k[i],c.out[i],c.cpu[i]);
    }
    std::fclose(f);
    std::printf("{\"arithmetic\":\"existing truncating/FTZ leaves; CPU scalar recurrence comparison\",\"reference\":\"arithmetic::recurrentRow with -ffp-contract=off\",\"data\":\"deterministic synthetic normalized Q/K, independent persistent CPU and leaf states\",\"cases\":[");
    one.print("single_row",40);
    for(unsigned i=0;i<3;++i){std::printf(",");sequence[i].print(i==0?"256token_decay_099":i==1?"256token_decay_0999":"256token_decay_07",256);}
    std::puts("]}");
}
