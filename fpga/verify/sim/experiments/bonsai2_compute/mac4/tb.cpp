#include "Vbonsai2_mac4.h"
#include "Vbonsai2_mac4___024root.h"
#include "verilated.h"
#include "../gdn/oracle.h"
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>
using gdn_test::bits;
using gdn_test::value;
using Words=std::array<uint32_t,4>;
struct Beat{Words data,weight;};
static void check(bool ok,const char*s){if(!ok){std::fprintf(stderr,"FAIL %s\n",s);std::abort();}}
struct Sim{
    Vbonsai2_mac4 d;uint64_t cycles=0,cases=0,accepted=0,cancelled=0;uint32_t tag=0;
    double max_abs=0,max_relative=0;bool pauses=true;
    Sim(){d.rst_n=0;step();step();d.rst_n=1;step();}
    void step(){
        d.clk=0;d.eval();d.clk=1;d.eval();d.clk=0;d.eval();++cycles;
        check(d.rootp->bonsai2_mac4__DOT__reserved_q<=4&&d.rootp->bonsai2_mac4__DOT__count_q<=4,
            "MAC four-entry reservation/product bounds");
    }
    void start(unsigned count){
        check(d.cfg_ready,"MAC launch readiness");d.cfg_valid=1;d.cfg_terms=count;d.cfg_tag=++tag;d.done_ready=0;step();
        d.cfg_valid=0;d.cfg_terms=0;d.cfg_tag=0;d.eval();
    }
    void send(const Beat&b,bool last){
        for(unsigned age=0;!d.input_ready;++age){check(age<30&&!d.done_valid,"MAC input readiness timeout");step();}
        if(pauses)for(unsigned idle=0;idle<cycles%3;++idle)step();
        d.input_valid=1;d.input_last=last;for(unsigned i=0;i<4;++i){d.input_data[i]=b.data[i];d.input_weight[i]=b.weight[i];}step();++accepted;
        d.input_valid=0;for(unsigned i=0;i<4;++i){d.input_data[i]=0x7fc00000;d.input_weight[i]=0x7fc00000;}d.eval();
    }
    void finish(unsigned status,const Words&result={}){
        for(unsigned age=0;!d.done_valid;++age){check(age<30,"MAC completion timeout");step();}
        check(d.done_tag==tag&&d.done_status==status,"MAC tag/status");
        for(unsigned hold=0;hold<5;++hold){
            check(d.done_valid&&d.done_tag==tag&&d.done_status==status&&!d.input_ready&&!d.cfg_ready,"MAC held completion");
            for(unsigned i=0;i<4;++i)if(d.done_result[i]!=(status?0:result[i])){std::fprintf(stderr,"tag%u lane%u result%08x expected%08x status%u\n",tag,i,d.done_result[i],result[i],status);check(false,"MAC exact integer oracle");}step();
        }
        d.done_ready=1;step();check(d.cfg_ready&&!d.done_valid,"MAC retired");++cases;
    }
    void run(const std::vector<Beat>&data){
        auto begin=cycles;
        Words result{};std::array<float,4>cpu{};start(unsigned(data.size()));
        for(unsigned t=0;t<data.size();++t){
            for(unsigned i=0;i<4;++i){result[i]=gdn_test::add(result[i],gdn_test::multiply(data[t].data[i],data[t].weight[i]));cpu[i]+=value(data[t].data[i])*value(data[t].weight[i]);}
            send(data[t],t+1==data.size());
        }
        finish(0,result);double error2=0,ref2=0;
        for(unsigned i=0;i<4;++i){double e=std::abs(double(value(result[i]))-cpu[i]);max_abs=std::max(max_abs,e);error2+=e*e;ref2+=double(cpu[i])*cpu[i];}
        max_relative=std::max(max_relative,std::sqrt(error2/std::max(ref2,1e-30)));
        if(!pauses){check(cycles-begin<=data.size()*6+30,"continuous-input throughput regression");if(data.size()>1)std::printf("MAC4_MEASURE terms=%zu cycles=%llu ordered_exact=1\n",data.size(),(unsigned long long)(cycles-begin));}
    }
};
static void control_boundaries(Sim&s,const Beat&base){
    auto&r=*s.d.rootp;
    auto wait=[&](auto predicate){for(unsigned age=0;!predicate();++age){check(age<40&&!s.d.done_valid,"MAC targeted boundary timeout");s.step();}};
    auto cancel=[&](bool reset){
        if(reset)s.d.rst_n=0;else s.d.clear=1;s.step();
        check(!s.d.done_valid&&!s.d.input_ready&&!s.d.cfg_ready,"MAC targeted cancellation ports");
        s.d.rst_n=1;s.d.clear=0;s.step();
        for(unsigned age=0;age<24;++age){check(!s.d.done_valid,"MAC targeted stale completion");s.step();}
        ++s.cancelled;s.run({base});
    };
    Beat invalid=base;invalid.data[0]=0x7fc00000;
    s.pauses=false;
    // A captured malformed slot and a preceding add return release two distinct
    // reservations. Exercise operand and framing failures on precisely that edge.
    for(bool bad_frame:{false,true}){
        s.start(3);s.send(base,false);
        wait([&](){return r.bonsai2_mac4__DOT__arithmetic__BRA__0__KET____DOT__addition__DOT__valid_s3;});
        s.send(bad_frame?base:invalid,bad_frame);
        check(r.bonsai2_mac4__DOT__pending_bad&&r.bonsai2_mac4__DOT__add_return&&
            r.bonsai2_mac4__DOT__reserved_q==2&&!s.d.input_ready,"MAC bad slot/add return alignment");
        s.step();check(r.bonsai2_mac4__DOT__reserved_q==0&&!r.bonsai2_mac4__DOT__pending_q,
            "MAC simultaneous two-reservation release");s.finish(bad_frame?7:4);
    }
    // CLEAR/reset must discard an accepted but unlaunched slot, even if malformed.
    for(bool malformed:{false,true})for(bool reset:{false,true}){
        s.start(1);s.send(malformed?invalid:base,true);
        check(r.bonsai2_mac4__DOT__pending_q&&r.bonsai2_mac4__DOT__reserved_q==1,
            "MAC captured cancellation slot");cancel(reset);
    }
    Beat large=base;large.data[0]=0x7effffff;large.weight[0]=bits(1);
    // A later malformed slot cannot mask an earlier overflowing ordered sum,
    // including when both failures become visible on the very same edge.
    for(bool bad_frame:{false,true}){
        s.start(4);s.send(large,false);s.send(large,false);
        wait([&](){return r.bonsai2_mac4__DOT__retired_q==1&&
            r.bonsai2_mac4__DOT__arithmetic__BRA__0__KET____DOT__addition__DOT__valid_s3;});
        s.send(bad_frame?base:invalid,bad_frame);
        check(r.bonsai2_mac4__DOT__pending_bad&&r.bonsai2_mac4__DOT__arithmetic_fault,
            "MAC simultaneous earlier arithmetic/later input failure");
        s.finish(8);
    }
    // The final add must cross the publication fence: its raw fault cannot
    // expose a successful completion, and CLEAR can still discard that decision.
    for(unsigned mode=0;mode<3;++mode){
        s.start(2);s.send(large,false);s.send(large,true);
        wait([&](){return r.bonsai2_mac4__DOT__arithmetic_fault&&r.bonsai2_mac4__DOT__add_return;});
        check(!s.d.done_valid,"MAC raw final fault is private");s.step();
        check(r.bonsai2_mac4__DOT__arithmetic_fault_q&&!s.d.done_valid&&!s.d.input_ready,
            "MAC final fault publication fence");
        if(mode==0)s.finish(8);else cancel(mode==2);
    }
    // A product fault may be discovered on an input acceptance edge. The newly
    // captured private slot is discarded, and cannot launch or publish a result.
    Beat overflow=base;overflow.data[0]=0x7f7fffff;overflow.weight[0]=bits(2);
    s.start(3);s.send(overflow,false);
    wait([&](){return r.bonsai2_mac4__DOT__arithmetic_fault;});
    check(s.d.input_ready,"MAC registered arithmetic decision boundary");s.send(base,false);
    check(r.bonsai2_mac4__DOT__arithmetic_fault_q&&r.bonsai2_mac4__DOT__pending_q&&
        !r.bonsai2_mac4__DOT__multiply_start&&!s.d.input_ready&&!s.d.done_valid,
        "MAC pending input suppressed by registered fault");s.finish(8);
    s.pauses=true;
    std::puts("MAC4_CONTROL bad_slot_add_return=2 pending_cancellations=4 same_edge_fault_priority=2 final_fault_fences=3 fault_edge_acceptance=1");
}
int main(int argc,char**argv){
    Verilated::commandArgs(argc,argv);Sim s;uint32_t random=0x8923fb15;
    auto next=[&](){random^=random<<13;random^=random>>17;random^=random<<5;return bits(float(int(random%20001)-10000)/4096);};
    for(unsigned n:{1u,2u,3u,4u,31u,128u,2048u,8192u})for(unsigned trial=0;trial<8;++trial){
        std::vector<Beat>data(n);for(auto&b:data)for(unsigned i=0;i<4;++i){b.data[i]=next();b.weight[i]=next();}s.run(data);
    }
    for(unsigned n:{0u,8193u,16383u}){s.start(n);s.finish(1);}
    Beat base{{bits(1),bits(2),bits(-3),bits(0)}, {bits(-1),bits(0.25f),bits(2),bits(1)}};
    s.start(4);s.send(base,true);s.finish(7);
    s.start(1);s.send(base,false);s.finish(7);
    for(unsigned lane=0;lane<4;++lane)for(unsigned operand=0;operand<2;++operand)for(uint32_t u:{1u,0x80000001u,0x7f800000u,0xff800000u,0x7fc00001u}){
        Beat b=base;(operand?b.weight:b.data)[lane]=u;s.start(1);s.send(b,true);s.finish(4);
    }
    Beat large=base;large.data[0]=0x7f7fffff;large.weight[0]=bits(2);s.start(1);s.send(large,true);s.finish(8);
    large.data[0]=0x7effffff;large.weight[0]=bits(1);s.start(2);s.send(large,false);s.send(large,true);s.finish(8);
    for(unsigned age=0;age<24;++age)for(bool reset:{false,true}){
        s.start(1);s.send(base,true);for(unsigned i=0;i<age;++i)s.step();
        if(reset)s.d.rst_n=0;else s.d.clear=1;s.step();check(!s.d.done_valid&&!s.d.cfg_ready&&!s.d.input_ready,"MAC cancellation ports");
        s.d.rst_n=1;s.d.clear=0;s.step();for(unsigned i=0;i<24;++i){check(!s.d.done_valid,"stale MAC completion");s.step();}++s.cancelled;s.run({base});
    }
    // Continuous traffic fills the bounded reservation window, and clear/reset
    // cuts across multiply, queued products and dependent adds with work live.
    s.pauses=false;for(unsigned n:{4u,31u,2048u,8192u})s.run(std::vector<Beat>(n,base));
    for(unsigned age=0;age<24;++age)for(bool reset:{false,true}){
        s.start(8);for(unsigned i=0;i<4;++i)s.send(base,false);for(unsigned i=0;i<age;++i)s.step();
        if(reset)s.d.rst_n=0;else s.d.clear=1;s.step();
        s.d.rst_n=1;s.d.clear=0;s.step();for(unsigned i=0;i<24;++i){check(!s.d.done_valid,"stale pipelined MAC completion");s.step();}
        ++s.cancelled;s.run({base});
    }
    s.start(8);s.send(base,false);s.send(base,false);s.send(base,true);s.finish(7);
    // An invalid later term must not hide an earlier arithmetic failure.
    Beat invalid=base;invalid.data[0]=0x7fc00000;
    s.start(4);s.send(large,false);s.send(large,false);s.send(invalid,false);s.finish(8);
    s.start(4);s.send(base,false);s.send(base,false);s.send(invalid,false);s.finish(4);
    s.pauses=true;
    control_boundaries(s,base);
    if(argc==2){
        std::ifstream f(argv[1]);check(bool(f),"real MAC vectors");unsigned count=0;f>>count;
        for(unsigned c=0;c<count;++c){unsigned terms=0;f>>std::dec>>terms;check(terms>0&&terms<=8192,"real MAC term count");std::vector<Beat>data(terms);
            for(auto&b:data){for(auto&u:b.data)f>>std::hex>>u;for(auto&u:b.weight)f>>std::hex>>u;}check(bool(f),"real MAC vector payload");s.run(data);
        }
    }else check(argc==1,"usage: mac4-test [vectors.hex]");
    std::printf("PASS Bonsai2 MAC4 cases=%llu accepted_beats=%llu cancellations=%llu cycles=%llu max_cpu_abs=%.9g max_case_relative_l2=%.9g\n",(unsigned long long)s.cases,(unsigned long long)s.accepted,(unsigned long long)s.cancelled,(unsigned long long)s.cycles,s.max_abs,s.max_relative);
}
