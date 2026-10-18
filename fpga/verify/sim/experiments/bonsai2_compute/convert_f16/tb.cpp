#include "Vbonsai2_convert_f16.h"
#include "verilated.h"
#include "bonsai2_packed.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
namespace b2=penzai::experimental::bonsai2;
static void check(bool b,const char*s){if(!b){std::fprintf(stderr,"FAIL %s\n",s);std::exit(1);}}
static float value(uint32_t u){float f;std::memcpy(&f,&u,4);return f;}
static bool encode(uint32_t u,uint16_t &h){std::array<float,128>row{};std::array<uint8_t,256>packed{};row[0]=value(u);
    bool ok=b2::encodePackedRow(row.data(),packed.data(),b2::StatePrecision::f16);h=uint16_t(packed[0])|(uint16_t(packed[1])<<8);return ok;}
struct Sim{
    Vbonsai2_convert_f16 d;
    std::array<std::vector<uint32_t>,2>memory{std::vector<uint32_t>(24576),std::vector<uint32_t>(16384)},before,expected;
    std::array<uint32_t,9>response{},held_payload{};
    unsigned count=8,source=0,dest=1,source_offset=0,dest_offset=0,tag=0,commands=0,delay=0,status=0,rsp_tag=0;
    unsigned fault_at=0,fault_kind=0;bool pending=false,held=false,stalls=false;
    uint64_t cycles=0,cases=0,cancels=0,total_commands=0,encoded_values=0,held_control=0;
    Sim(){d.rst_n=0;step();step();d.rst_n=1;step();}
    void low(){d.clk=0;d.eval();}
    void step(){if(!d.rst_n||d.clear){pending=false;held=false;}
        d.mem_req_ready=d.rst_n&&!d.clear&&!pending&&(!stalls||cycles%7>=3);
        d.mem_rsp_valid=d.rst_n&&!d.clear&&pending&&delay==0;d.mem_rsp_tag=rsp_tag;d.mem_rsp_status=status;
        for(unsigned i=0;i<9;++i)d.mem_rsp_data[i]=response[i];low();
        if(held){check(d.mem_req_valid&&d.mem_req_control==held_control,"held command changed");for(unsigned i=0;i<9;++i)check(d.mem_req_data[i]==held_payload[i],"held payload changed");}
        held=d.mem_req_valid&&!d.mem_req_ready;held_control=d.mem_req_control;for(unsigned i=0;i<9;++i)held_payload[i]=d.mem_req_data[i];
        bool request=d.mem_req_valid&&d.mem_req_ready,ack=d.mem_rsp_valid&&d.mem_rsp_ready;uint64_t control=d.mem_req_control;
        std::array<uint32_t,9>payload{};for(unsigned i=0;i<9;++i)payload[i]=d.mem_req_data[i];
        d.clk=1;d.eval();++cycles;if(ack)pending=false;else if(pending&&delay)--delay;
        if(request){check(!pending,"multiple owned memory requests");unsigned r=(control>>58)&3,a=(control>>32)&0x1ffff;bool write=(control>>60)&1;
            check((control>>61)==0&&((control>>49)&0x1ff)==0&&uint32_t(control)==tag&&r<2&&a+16<=memory[r].size()*4,"canonical/bounded request");
            unsigned group=commands/3,phase=commands%3;check(write==(phase==2),"read/read/write order");
            check(r==(write?dest:source)&&a==(write?dest_offset+group*16:source_offset+group*32+phase*16),"conversion address");
            response.fill(0);status=0;rsp_tag=tag;
            if(write){for(unsigned i=4;i<9;++i)check(payload[i]==0,"write padding");std::copy_n(payload.begin(),4,memory[r].begin()+a/4);}
            else{for(auto x:payload)check(x==0,"read payload");std::copy_n(memory[r].begin()+a/4,4,response.begin());}
            ++commands;++total_commands;if(commands==fault_at){if(fault_kind==1)status=7;else if(fault_kind==2)rsp_tag^=1;else response[8]=1;}
            pending=true;delay=stalls?cycles%4+1:0;
        }
    }
    void setup(unsigned n){count=n;for(unsigned r=0;r<2;++r)for(size_t i=0;i<memory[r].size();++i)memory[r][i]=0x41aa0000^(r<<17)^uint32_t(i*31);
        // Mix signed zero, F32/half subnormals, ties and ordinary finite values.
        const uint32_t directed[]={0,0x80000000,1,0x80000001,0x33800000,0x33000000,0x33000001,0x387fc000,0x38800000,0x3f801000,0x3f803000,0x477fe000,0xc77fe000};
        uint32_t random=0x93abcdef;for(unsigned i=0;i<n;++i){random^=random<<13;random^=random>>17;random^=random<<5;
            memory[source][source_offset/4+i]=i<13?directed[i]:((random&0x807fffff)|((100+(random%40))<<23));}
        before=memory;expected=memory;for(unsigned i=0;i<n;i+=2){uint16_t a,b;check(encode(memory[source][source_offset/4+i],a)&&encode(memory[source][source_offset/4+i+1],b),"finite fixture");expected[dest][dest_offset/4+i/2]=uint32_t(a)|(uint32_t(b)<<16);}
        d.cfg_count=n;d.cfg_source_region=source;d.cfg_destination_region=dest;d.cfg_source_offset=source_offset;d.cfg_destination_offset=dest_offset;
    }
    void start(){low();check(d.cfg_ready&&!pending,"start ownership");commands=0;d.cfg_tag=++tag;d.cfg_valid=1;d.done_ready=0;step();d.cfg_valid=0;
        d.cfg_count=0;d.cfg_source_offset=d.cfg_destination_offset=131071;d.cfg_tag=0xdeadbeef;}
    void finish(unsigned expected_status=0){for(unsigned age=0;!d.done_valid;++age){check(age<500000,"conversion watchdog");step();low();}
        if(d.done_status!=expected_status)std::fprintf(stderr,"tag%u expected%u got%u commands%u\n",tag,expected_status,unsigned(d.done_status),commands);
        check(d.done_status==expected_status&&d.done_tag==tag&&!pending,"status/ownership");
        for(unsigned i=0;i<7;++i){step();low();check(d.done_valid&&d.done_tag==tag&&d.done_status==expected_status&&!d.cfg_ready&&!d.mem_req_valid,"held completion");}
        if(!expected_status){check(memory==expected&&commands==count/8*3,"exact packed bytes/full canaries");encoded_values+=count;}
        else for(unsigned r=0;r<2;++r)for(size_t i=0;i<memory[r].size();++i)if(r!=dest||i<dest_offset/4||i>=dest_offset/4+count/2)check(memory[r][i]==before[r][i],"failure arena canary");
        d.done_ready=1;step();d.done_ready=0;low();check(d.cfg_ready&&!d.done_valid&&!d.busy,"completion release");++cases;
    }
    void run(unsigned n,unsigned status=0){setup(n);start();finish(status);}
    void cancel(bool reset){auto saved=memory;d.rst_n=!reset;d.clear=!reset;step();d.rst_n=1;d.clear=0;
        for(unsigned i=0;i<8;++i){step();low();check(d.cfg_ready&&!d.done_valid&&!d.mem_req_valid&&!d.busy,"cancel retained work");}
        check(memory==saved&&!pending,"cancel modified payload");++cancels;}
};
int main(int argc,char**argv){Verilated::commandArgs(argc,argv);Sim s;
    for(unsigned n:{8u,16u,24u,128u,512u,4096u,16384u}){s.stalls=false;s.run(n);auto a=s.memory;s.stalls=true;s.run(n);check(a==s.memory,"stall equality");}
    s.dest=0;s.run(16384);s.dest_offset=65536;s.run(8192);s.source=1;s.source_offset=65536-16384;s.dest=0;s.dest_offset=98304-8192;s.run(4096);
    s.source=0;s.source_offset=0;s.dest=1;s.dest_offset=0;
    for(unsigned kind=0;kind<17;++kind){s.setup(8);unsigned status=3;
        if(kind==0)s.d.cfg_count=0;else if(kind==1)s.d.cfg_count=7;else if(kind==2)s.d.cfg_count=9;else if(kind==3)s.d.cfg_count=16392;
        else if(kind==4)s.d.cfg_source_region=2;else if(kind==5)s.d.cfg_destination_region=3;
        else if(kind==6){s.d.cfg_destination_region=0;s.d.cfg_destination_offset=16;}
        else if(kind>=7&&kind<=10){s.d.cfg_source_offset=1u<<(kind-7);status=1;}
        else if(kind>=11&&kind<=14){s.d.cfg_destination_offset=1u<<(kind-11);status=1;}
        else if(kind==15){s.d.cfg_source_offset=98304-16;status=2;}else{s.d.cfg_destination_offset=65536;status=2;}
        s.start();s.finish(status);check(s.commands==0,"bad config issued requests");}
    for(unsigned lane=0;lane<8;++lane)for(uint32_t bad:{0x7f800000u,0xff800000u,0x7fc00001u,0x477ff000u,0x7f7fffffu}){
        s.setup(24);s.memory[s.source][8+lane]=bad;s.before=s.memory;s.start();s.finish(4);check(s.commands==(lane<4?4u:5u),"invalid value wrote failed group");}
    for(unsigned at:{1u,2u,3u,4u,8u,9u})for(unsigned kind=1;kind<=3;++kind){s.fault_at=at;s.fault_kind=kind;s.run(24,5);check(s.commands==at,"memory error extra command");}s.fault_at=0;
    for(bool reset:{false,true})for(unsigned age:{0u,1u,2u,3u,5u,8u,12u,17u,24u,40u,60u}){s.setup(128);s.start();for(unsigned i=0;i<age;++i)s.step();s.cancel(reset);s.run(8);}
    s.setup(8);s.start();while(!s.d.done_valid)s.step();s.cancel(false);s.run(8);
    std::printf("{\"convert_f16\":true,\"passed\":true,\"cases\":%llu,\"cancellations\":%llu,\"encoded_values\":%llu,\"scratch_commands\":%llu,\"cycles\":%llu,\"oracle\":\"packed IEEE F16 RNE codec\",\"full_model_execution\":false}\n",(unsigned long long)s.cases,(unsigned long long)s.cancels,(unsigned long long)s.encoded_values,(unsigned long long)s.total_commands,(unsigned long long)s.cycles);
}
