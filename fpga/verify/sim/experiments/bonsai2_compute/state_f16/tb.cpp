#include "Vbonsai2_state_f16.h"
#include "verilated.h"
#include "bonsai2_packed.h"
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <vector>
namespace b2=penzai::experimental::bonsai2;
static void check(bool x,const char *s){if(!x){std::fprintf(stderr,"FAIL %s\n",s);std::abort();}}
static float value(uint32_t u){float f;std::memcpy(&f,&u,4);return f;}
static uint32_t bits(float f){uint32_t u;std::memcpy(&u,&f,4);return u;}
struct Record{bool unpack,error;uint32_t data;};
static Record reference(bool unpack,uint32_t data){
    std::array<float,128> row{};std::array<uint8_t,256> packed{};
    bool ok;
    if(unpack){
        packed[0]=uint8_t(data);packed[1]=uint8_t(data>>8);
        ok=(data>>16)==0&&b2::decodePackedRow(packed.data(),row.data(),b2::StatePrecision::f16);
        return {true,!ok,ok?bits(row[0]):0};
    }
    row[0]=value(data);ok=b2::encodePackedRow(row.data(),packed.data(),b2::StatePrecision::f16);
    return {false,!ok,ok?uint32_t(packed[0])+(uint32_t(packed[1])<<8):0};
}
struct Sim{
    Vbonsai2_state_f16 d;std::deque<Record> queue;
    uint64_t cycles=0,accepted=0,checked=0,errors=0,held=0,replaced=0,cancelled=0;
    bool stalled=false;Record saved{};
    Sim(){d.rst_n=0;step();step();d.rst_n=1;step();}
    void step(){
        d.clk=0;d.eval();
        if(d.rst_n&&!d.clear){
            if(stalled)check(d.output_valid&&bool(d.output_unpack)==saved.unpack&&bool(d.output_error)==saved.error&&d.output_data==saved.data,"held output changed");
            const bool pop=d.output_valid&&d.output_ready,push=d.input_valid&&d.input_ready;
            if(pop){
                check(!queue.empty(),"output without prior accepted input");auto r=queue.front();queue.pop_front();
                if(bool(d.output_unpack)!=r.unpack||bool(d.output_error)!=r.error||d.output_data!=r.data){
                    std::fprintf(stderr,"mismatch unpack%d got%08x/%d expected%08x/%d\n",r.unpack,d.output_data,d.output_error,r.data,r.error);check(false,"codec payload");
                }
                ++checked;errors+=r.error;
            }
            if(push){queue.push_back(reference(d.input_unpack,d.input_data));++accepted;}
            replaced+=pop&&push;held+=d.output_valid&&!d.output_ready;
            check(queue.size()<=1,"elastic occupancy");
            stalled=d.output_valid&&!d.output_ready;saved={bool(d.output_unpack),bool(d.output_error),d.output_data};
        }else {cancelled+=queue.size();queue.clear();stalled=false;}
        d.clk=1;d.eval();d.clk=0;d.eval();++cycles;
    }
    void send(bool unpack,uint32_t data){
        d.input_valid=1;d.input_unpack=unpack;d.input_data=data;
        for(unsigned wait=0;;++wait){check(wait<100,"input timeout");d.output_ready=cycles%11>=4;d.eval();bool fire=d.input_ready;step();if(fire)break;}
    }
    void drain(){d.input_valid=0;d.output_ready=1;while(!queue.empty())step();step();check(!d.output_valid,"extra result");}
};
int main(int argc,char**argv){
    Verilated::commandArgs(argc,argv);Sim s;
    // Every binary16 code: finite normal/subnormal/zero and all NaN/Inf codes.
    for(uint32_t h=0;h<65536;++h){s.send(true,h);auto r=reference(true,h);if(!r.error)s.send(false,r.data);}
    // Tie and adjacent FP32 values on both sides of every positive half gap.
    for(uint32_t h=0;h<0x7bff;++h){
        auto a=reference(true,h),b=reference(true,h+1);
        const uint32_t midpoint=bits((value(a.data)+value(b.data))*0.5f);
        for(uint32_t sign:{0u,0x80000000u})for(int delta:{-1,0,1})s.send(false,(midpoint+delta)|sign);
    }
    for(uint32_t u:{0u,0x80000000u,1u,0x80000001u,0x7f800000u,0xff800000u,0x7fc00001u,0x7f7fffffu,0x477fe000u,0x477fefffu,0x477ff000u,0x33800000u,0x33000000u})s.send(false,u);
    uint32_t random=0x93abcdef;
    for(unsigned i=0;i<200000;++i){random^=random<<13;random^=random>>17;random^=random<<5;s.send(false,random);}
    for(uint32_t bad:{0x10000u,0x12343c00u,0xffff0000u})s.send(true,bad);
    s.drain();
    // Cancel a full stalled slot, then exercise replacement/recovery again.
    for(bool reset:{false,true}){
        s.d.input_valid=1;s.d.input_unpack=0;s.d.input_data=0x3f800000;s.d.output_ready=0;s.step();
        for(unsigned i=0;i<4;++i)s.step();
        s.d.input_valid=0;if(reset)s.d.rst_n=0;else s.d.clear=1;s.step();s.d.rst_n=1;s.d.clear=0;
        s.send(true,1);s.send(false,0x80000000);s.drain();
    }
    check(s.accepted==s.checked+s.cancelled&&s.cancelled==2&&s.replaced>1000&&s.held>1000,"scoreboard coverage");
    std::printf("PASS F16 codec accepted=%llu checked=%llu rejected=%llu cancelled=%llu replacements=%llu held_cycles=%llu\n",(unsigned long long)s.accepted,(unsigned long long)s.checked,(unsigned long long)s.errors,(unsigned long long)s.cancelled,(unsigned long long)s.replaced,(unsigned long long)s.held);
}
