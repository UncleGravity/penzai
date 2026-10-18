#include "Vbonsai2_nonlinear.h"
#include "verilated.h"
#include "../gdn/oracle.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

using gdn_test::bits;
using gdn_test::value;
static void check(bool ok,const char *s){if(!ok){std::fprintf(stderr,"FAIL %s\n",s);std::abort();}}
static double function(bool soft,double x){return soft?std::log1p(std::exp(x)):1.0/(1.0+std::exp(-x));}
struct Expected {uint32_t data;bool error;};
static Expected expected(bool soft,uint32_t u){
    unsigned exponent=(u>>23)&255;
    if(exponent==255 || (exponent==0 && (u&0x7fffff)))return {0,true};
    float x=value(u);
    if(x<=-16)return {0,false};
    if(x>=16)return {soft?u:bits(1),false};
    double lo=std::floor(double(x)*32)/32, hi=lo+1.0/32;
    double slope=(function(soft,hi)-function(soft,lo))*32;
    uint32_t m=bits(float(slope)), b=bits(float(function(soft,lo)-slope*lo));
    return {gdn_test::add(gdn_test::multiply(u,m),b),false};
}
struct Sim {
    Vbonsai2_nonlinear d;
    uint64_t cycles=0,checks=0,rejected=0,cancelled=0,held=0;
    double max_error[2]={};
    Sim(){d.rst_n=0;step();step();d.rst_n=1;step();}
    void step(){d.clk=0;d.eval();d.clk=1;d.eval();d.clk=0;d.eval();++cycles;}
    void start(bool soft,uint32_t u){
        check(d.input_ready,"start ready");d.input_valid=1;d.input_softplus=soft;d.input_data=u;d.output_ready=0;step();
        d.input_valid=0;d.input_softplus=!soft;d.input_data=0x7fc00000;d.eval();
    }
    void run(bool soft,uint32_t u){
        const auto e=expected(soft,u);start(soft,u);
        for(unsigned age=0;!d.output_valid;++age){check(age<40,"result timeout");check(!d.input_ready,"busy readiness");step();}
        if(d.output_data!=e.data || bool(d.output_error)!=e.error){
            std::fprintf(stderr,"mode%d input%08x actual%08x/%d expected%08x/%d\n",soft,u,d.output_data,d.output_error,e.data,e.error);check(false,"exact leaf oracle");
        }
        for(unsigned i=0;i<(u%5);++i){step();++held;check(d.output_valid&&d.output_data==e.data&&bool(d.output_error)==e.error,"held result");}
        if(!e.error){
            double x=value(u),ref=soft?(x>30?x:std::log1p(std::exp(x))):(x>100?1:x< -100?0:function(false,x));
            double error=std::abs(double(value(e.data))-ref);
            max_error[soft]=std::max(max_error[soft],error);
            check(error<=(soft?3.4e-5:1.3e-5),"real-function error bound");
            check(!std::signbit(value(e.data)),"negative activation");
            if(!soft)check(value(e.data)<=1,"sigmoid above one");
        }
        ++checks;rejected+=e.error;d.output_ready=1;step();check(!d.output_valid&&d.input_ready,"retirement");
    }
    void cancel(unsigned age,bool reset){
        start(false,bits(1.125f));for(unsigned i=0;i<age;++i)step();
        if(reset)d.rst_n=0;else d.clear=1;step();
        check(!d.output_valid&&!d.input_ready,"cancel edge outputs");d.clear=0;d.rst_n=1;step();
        for(unsigned i=0;i<32;++i){check(!d.output_valid,"stale cancelled result");step();}
        ++cancelled;run(true,bits(-1.3125f));
    }
};
int main(int argc,char**argv){
    Verilated::commandArgs(argc,argv);Sim s;
    for(bool soft:{false,true}){
        // Dense sweep including every segment boundary and interior samples.
        for(int i=-32768;i<=32768;++i)s.run(soft,bits(float(i)/2048));
        for(int i=-512;i<=512;++i){float x=float(i)/32;s.run(soft,bits(std::nextafter(x,-INFINITY)));s.run(soft,bits(std::nextafter(x,INFINITY)));}
        for(uint32_t u:{0u,0x80000000u,1u,0x80000001u,0x007fffffu,0x807fffffu,0x00800000u,0x80800000u,0x7f7fffffu,0xff7fffffu,0x7f800000u,0xff800000u,0x7fc00001u})s.run(soft,u);
        uint32_t random=0x51aed009;
        for(unsigned i=0;i<20000;++i){random^=random<<13;random^=random>>17;random^=random<<5;s.run(soft,random);}
    }
    for(unsigned age=0;age<24;++age){s.cancel(age,false);s.cancel(age,true);}
    std::printf("PASS Bonsai2 nonlinear checks=%llu rejected=%llu cancelled=%llu held=%llu cycles=%llu max_sigmoid_abs=%.9g max_softplus_abs=%.9g\n",(unsigned long long)s.checks,(unsigned long long)s.rejected,(unsigned long long)s.cancelled,(unsigned long long)s.held,(unsigned long long)s.cycles,s.max_error[0],s.max_error[1]);
}
