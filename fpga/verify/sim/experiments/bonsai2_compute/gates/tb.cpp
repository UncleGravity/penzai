#include "Vbonsai2_gates.h"
#include "verilated.h"
#include "../gdn/oracle.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>

using gdn_test::bits;
using gdn_test::value;
using Input=std::array<uint32_t,4>;
static void check(bool ok,const char *s){if(!ok){std::fprintf(stderr,"FAIL %s\n",s);std::abort();}}
struct Sim {
    Vbonsai2_gates d;uint64_t cycles=0,checks=0,errors=0,cancelled=0,held=0,real_checks=0;
    double max_decay=0,max_beta=0,sum_decay=0,sum_beta=0,ref_decay=0,ref_beta=0;
    Sim(){d.rst_n=0;step();step();d.rst_n=1;step();}
    void step(){d.clk=0;d.eval();d.clk=1;d.eval();d.clk=0;d.eval();++cycles;}
    void start(Input in){
        check(d.input_ready,"ready before gate");d.input_valid=1;d.input_alpha=in[0];d.input_beta=in[1];d.input_bias=in[2];d.input_a=in[3];d.output_ready=0;step();
        d.input_valid=0;d.input_alpha=d.input_beta=d.input_bias=d.input_a=0x7fc00000;d.eval();
    }
    void run(Input in,bool error=false,bool real=false){
        start(in);for(unsigned age=0;!d.output_valid;++age){check(age<150,"gate timeout");check(!d.input_ready,"busy input readiness");step();}
        if(bool(d.output_error)!=error){std::fprintf(stderr,"gate error=%d expected=%d in=%08x/%08x/%08x/%08x\n",d.output_error,error,in[0],in[1],in[2],in[3]);check(false,"gate error contract");}
        if(error)check(d.output_decay==0&&d.output_beta==0,"fault pair was not zero");
        else {
            const float x=value(in[0])+value(in[2]);
            const float alpha=value(in[3])*(x>20?x:std::log(1.0f+std::exp(x)));
            const float decay=std::exp(alpha),beta=1.0f/(1.0f+std::exp(-value(in[1])));
            double de=std::abs(double(value(d.output_decay))-decay),be=std::abs(double(value(d.output_beta))-beta);
            max_decay=std::max(max_decay,de);max_beta=std::max(max_beta,be);
            if(de>6e-5||be>1.31e-5){std::fprintf(stderr,"gate numerical error decay%.9g beta%.9g input%.9g/%.9g/%.9g/%.9g result%.9g/%.9g ref%.9g/%.9g\n",de,be,value(in[0]),value(in[1]),value(in[2]),value(in[3]),value(d.output_decay),value(d.output_beta),decay,beta);check(false,"gate approximation bound");}
            check(value(d.output_decay)>=0&&value(d.output_decay)<=1&&value(d.output_beta)>=0&&value(d.output_beta)<=1,"gate unit range");
            if(real){sum_decay+=de*de;sum_beta+=be*be;ref_decay+=double(decay)*decay;ref_beta+=double(beta)*beta;++real_checks;}
        }
        const uint32_t saved_decay=d.output_decay,saved_beta=d.output_beta;
        for(unsigned i=0;i<(checks%7);++i){step();++held;check(d.output_valid&&d.output_decay==saved_decay&&d.output_beta==saved_beta&&bool(d.output_error)==error,"held gate pair");}
        ++checks;errors+=error;d.output_ready=1;step();check(!d.output_valid&&d.input_ready,"gate retirement");
    }
    void cancel(unsigned age,bool reset){
        start({bits(0.125f),bits(-1.375f),bits(-1),bits(-0.5f)});for(unsigned i=0;i<age;++i)step();
        if(reset)d.rst_n=0;else d.clear=1;step();check(!d.output_valid&&!d.input_ready,"cancel gate ports");d.clear=0;d.rst_n=1;step();
        for(unsigned i=0;i<100;++i){check(!d.output_valid,"stale cancelled gate");step();}++cancelled;
        run({bits(-0.75f),bits(0.125f),bits(-1),bits(-1)});
    }
};
int main(int argc,char**argv){
    Verilated::commandArgs(argc,argv);Sim s;
    for(int x=-256;x<=256;++x)for(float a:{0.0f,-0.125f,-1.0f,-16.0f})for(float beta:{-20.0f,-1.375f,0.0f,0.125f,20.0f})
        s.run({bits(float(x)/8),bits(beta),bits(0.0625f),bits(a)});
    for(unsigned field=0;field<4;++field)for(uint32_t bad:{1u,0x80000001u,0x7f800000u,0xff800000u,0x7fc00001u}){
        Input in={bits(1),bits(2),bits(-0.5f),bits(-1)};in[field]=bad;s.run(in,true);
    }
    s.run({bits(0),bits(0),bits(0),bits(1)},true);
    s.run({0x7f7fffff,bits(0),0x7f7fffff,bits(-1)},true);
    s.run({bits(16),bits(0),bits(0),0xff7fffff},true);
    for(unsigned age=0;age<100;++age){s.cancel(age,false);s.cancel(age,true);}
    if(argc==2){
        std::ifstream f(argv[1]);check(bool(f),"gate real vector file");unsigned count=0;f>>count;
        for(unsigned i=0;i<count;++i){Input in{};for(auto&u:in)f>>std::hex>>u;check(bool(f),"gate real vector record");s.run(in,false,true);}
    }else check(argc==1,"usage: gates-test [real-vectors.hex]");
    std::printf("PASS Bonsai2 gates checks=%llu errors=%llu cancelled=%llu held=%llu cycles=%llu max_decay_abs=%.9g max_beta_abs=%.9g real_gates=%llu real_decay_relative_l2=%.9g real_beta_relative_l2=%.9g\n",(unsigned long long)s.checks,(unsigned long long)s.errors,(unsigned long long)s.cancelled,(unsigned long long)s.held,(unsigned long long)s.cycles,s.max_decay,s.max_beta,(unsigned long long)s.real_checks,std::sqrt(s.sum_decay/std::max(1e-30,s.ref_decay)),std::sqrt(s.sum_beta/std::max(1e-30,s.ref_beta)));
}
