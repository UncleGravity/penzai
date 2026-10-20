#include "Vbonsai2_rope64.h"
#include "verilated.h"
#include "../gdn/oracle.h"
#include "../../../../../../host/llama/bonsai2_rope.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>
using gdn_test::bits;using gdn_test::value;
namespace b2r=penzai::experimental::bonsai2_rope;
static void check(bool b,const char*s){if(!b){std::fprintf(stderr,"FAIL %s\n",s);std::exit(1);}}
struct Case {
    unsigned layer=0,tokens=1,heads=2,position=0;
    std::vector<uint32_t> input,coeff,official;
    Case(unsigned t=1,unsigned h=2,unsigned p=0):tokens(t),heads(h),position(p),input(t*h*256),coeff(t*64){
        std::vector<float> c(t*64);check(b2r::coefficients(p,t,c.data(),c.size()),"coefficient setup");std::memcpy(coeff.data(),c.data(),c.size()*4);
        for(size_t i=0;i<input.size();++i)input[i]=i%79==0?0x80000000:bits(float(int((i*421+17)%2049)-1024)/128);
    }
    std::vector<uint32_t> expected()const {
        auto out=input;
        for(unsigned t=0;t<tokens;++t)for(unsigned h=0;h<heads;++h)for(unsigned p=0;p<32;++p){
            const size_t i=(t*heads+h)*256+p;const uint32_t c=coeff[t*64+p*2],s=coeff[t*64+p*2+1];
            out[i]=gdn_test::add(gdn_test::multiply(input[i],c),gdn_test::multiply(input[i+32],s)^0x80000000);
            out[i+32]=gdn_test::add(gdn_test::multiply(input[i],s),gdn_test::multiply(input[i+32],c));
        }return out;
    }
};
struct Place {unsigned sr=0,dr=1,cr=0,so=0,dx=0,co=65536;};
struct Metric {double maximum=0,sq=0,ref=0,reference_max=0;void add(double a,double b){check(std::isfinite(a)&&std::isfinite(b),"finite result");maximum=std::max(maximum,std::abs(a-b));sq+=(a-b)*(a-b);ref+=b*b;reference_max=std::max(reference_max,std::abs(b));}double relative()const{return std::sqrt(sq/std::max(ref,1e-30));}};
struct Sim {
    Vbonsai2_rope64 d;
    std::array<std::vector<uint32_t>,2> memory{std::vector<uint32_t>(98304/4),std::vector<uint32_t>(65536/4)},initial,expected;
    std::array<uint32_t,9> response{},held_data{};
    uint64_t cycles=0,cases=0,cancels=0,total_commands=0,command=0,read_count=0,write_count=0,held_control=0;
    uint32_t tag=0,response_tag=0;unsigned delay=0,response_status=0,error_at=0,error_kind=0;
    bool pending=false,stalls=false,held=false;
    Place place;size_t data_bytes=0,coeff_bytes=0;
    void low(){d.clk=0;d.eval();}
    bool within(unsigned r,unsigned offset,unsigned br,unsigned base,size_t size)const{return r==br&&offset>=base&&uint64_t(offset)+16<=uint64_t(base)+size;}
    void step(){
        if(!d.rst_n||d.clear){pending=false;held=false;}
        d.mem_req_ready=d.rst_n&&!d.clear&&!pending&&(!stalls||cycles%7>=2);
        d.mem_rsp_valid=d.rst_n&&!d.clear&&pending&&delay==0;
        d.mem_rsp_tag=response_tag;d.mem_rsp_status=response_status;for(unsigned i=0;i<9;++i)d.mem_rsp_data[i]=response[i];low();
        if(held){check(d.mem_req_valid&&d.mem_req_control==held_control,"held scratch control");for(unsigned i=0;i<9;++i)check(d.mem_req_data[i]==held_data[i],"held scratch data");}
        held=d.mem_req_valid&&!d.mem_req_ready;held_control=d.mem_req_control;for(unsigned i=0;i<9;++i)held_data[i]=d.mem_req_data[i];
        const bool take=d.mem_req_valid&&d.mem_req_ready,retire=d.mem_rsp_valid&&d.mem_rsp_ready;
        const uint64_t control=d.mem_req_control;std::array<uint32_t,9> payload{};for(unsigned i=0;i<9;++i)payload[i]=d.mem_req_data[i];
        d.clk=1;d.eval();++cycles;
        if(retire)pending=false;else if(pending&&delay)--delay;
        if(take){
            check(!pending,"multiple scratch ownership");++command;++total_commands;
            const unsigned region=(control>>58)&3,offset=(control>>32)&0x1ffff;const bool write=(control>>60)&1;
            check(uint32_t(control)==tag&&(control>>61)==0&&((control>>49)&0x1ff)==0&&region<2&&(offset&15)==0&&offset+16<=memory[region].size()*4,"canonical scratch descriptor");
            for(unsigned i=4;i<9;++i)check(payload[i]==0,"raw payload padding");
            response.fill(0);response_tag=tag;response_status=0;
            if(write){check(within(region,offset,place.dr,place.dx,data_bytes),"write outside destination");for(unsigned i=0;i<4;++i)memory[region][offset/4+i]=payload[i];++write_count;}
            else {check(within(region,offset,place.sr,place.so,data_bytes)||within(region,offset,place.cr,place.co,coeff_bytes),"read outside input/coefficient spans");for(auto x:payload)check(x==0,"read payload nonzero");for(unsigned i=0;i<4;++i)response[i]=memory[region][offset/4+i];++read_count;}
            if(command==error_at){if(error_kind==1)response_status=7;else if(error_kind==2)response_tag^=1;else response[8]=1;}
            pending=true;delay=stalls?unsigned(cycles%5)+1:0;
        }
    }
    Sim(){d.rst_n=0;step();step();d.rst_n=1;step();}
    void load(const Case &c,Place p={}){
        place=p;data_bytes=c.input.size()*4;coeff_bytes=c.coeff.size()*4;
        for(unsigned r=0;r<2;++r)for(size_t i=0;i<memory[r].size();++i)memory[r][i]=0x41200000^(r<<17)^uint32_t(i*71);
        check(p.so+data_bytes<=memory[p.sr].size()*4&&p.dx+data_bytes<=memory[p.dr].size()*4&&p.co+coeff_bytes<=memory[p.cr].size()*4,"test placement");
        std::copy(c.input.begin(),c.input.end(),memory[p.sr].begin()+p.so/4);std::copy(c.coeff.begin(),c.coeff.end(),memory[p.cr].begin()+p.co/4);
        initial=memory;expected=memory;auto result=c.expected();std::copy(result.begin(),result.end(),expected[p.dr].begin()+p.dx/4);
    }
    void configure(const Case &c,Place p){
        d.cfg_tokens=c.tokens;d.cfg_heads=c.heads;d.cfg_first_position=c.position;
        d.cfg_source_region=p.sr;d.cfg_destination_region=p.dr;d.cfg_coeff_region=p.cr;
        d.cfg_source_offset=p.so;d.cfg_destination_offset=p.dx;d.cfg_coeff_offset=p.co;
    }
    void start(){low();check(d.cfg_ready&&!pending,"configuration readiness");d.cfg_tag=++tag;d.cfg_valid=1;d.done_ready=0;command=read_count=write_count=0;step();d.cfg_valid=0;
        d.cfg_tokens=0;d.cfg_heads=15;d.cfg_first_position=131071;d.cfg_source_offset=131071;d.cfg_destination_offset=131071;d.cfg_coeff_offset=131071;d.cfg_tag=0xdeadbeef;
    }
    void finish(unsigned status){
        for(unsigned age=0;!d.done_valid;++age){check(age<200000,"operation watchdog");step();low();}
        check(d.done_status==status&&d.done_tag==tag&&!pending,"completion status/tag/drain");
        for(unsigned i=0;i<8;++i){step();low();check(d.done_valid&&d.done_status==status&&d.done_tag==tag&&!d.cfg_ready&&!d.mem_req_valid&&!d.mem_rsp_ready,"held completion");}
        if(status==0){check(memory==expected,"exact oracle/canary equality");check(command==data_bytes/1024*144&&read_count==data_bytes/1024*80&&write_count==data_bytes/16,"scratch command counts");}
        else {for(unsigned r=0;r<2;++r)for(size_t i=0;i<memory[r].size();++i)if(!within(r,unsigned(i*4)&~15u,place.dr,place.dx,data_bytes))check(memory[r][i]==initial[r][i],"failure changed outside destination");}
        d.done_ready=1;step();d.done_ready=0;low();check(d.cfg_ready&&!d.busy,"completion retired");++cases;
    }
    void run(const Case &c,Place p={},bool stall=false,unsigned status=0){load(c,p);stalls=stall;configure(c,p);start();finish(status);}
    void cancel(bool reset){auto before=memory;if(reset)d.rst_n=0;else d.clear=1;step();d.rst_n=1;d.clear=0;
        for(unsigned i=0;i<12;++i){step();low();check(d.cfg_ready&&!d.busy&&!d.done_valid&&!d.mem_req_valid&&!pending,"cancellation left operation");}check(memory==before,"clear mutated payload");++cancels;}
};
static void read(std::ifstream&f,void*p,size_t n){f.read(static_cast<char*>(p),n);check(bool(f),"fixture read");}
int main(int argc,char**argv){
    Verilated::commandArgs(argc,argv);Sim sim;Metric model;unsigned model_cases=0;uint64_t model_values=0;
    float guard[512];std::fill_n(guard,512,17.f);for(auto args:{std::pair<unsigned,unsigned>{0,0},{0,9},{505,8},{512,1},{0xffffffffu,1}}){check(!b2r::coefficients(args.first,args.second,guard,512),"coefficient invalid range accepted");for(float x:guard)check(x==17,"coefficient rejection mutated output");}
    check(!b2r::coefficients(0,8,guard,511)&&!b2r::coefficients(0,1,nullptr,64),"coefficient bad span accepted");
    for(unsigned t=1;t<=8;++t)for(unsigned h:{2u,8u}){Case c(t,h,t==8?504:255);sim.run(c);auto clean=sim.memory;sim.run(c,{},true);check(clean==sim.memory,"stall changed result");}
    for(unsigned h:{2u,8u}){Case c(8,h,0);Place p{0,0,1,unsigned(98304-c.input.size()*4),unsigned(98304-c.input.size()*4),0};sim.run(c,p,true);}
    sim.run(Case(1,8,511),{1,0,1,0,32768,65536-256},true);
    sim.run(Case(2,2,256),{0,0,1,16,32768,65536-512},true);
    const Case base(1,2,7);
    // Reject every low alignment bit in each span independently; no memory I/O.
    for(unsigned field=0;field<3;++field)for(unsigned bit:{1u,2u,4u,8u}){sim.load(base);sim.configure(base,{});if(field==0)sim.d.cfg_source_offset|=bit;if(field==1)sim.d.cfg_destination_offset|=bit;if(field==2)sim.d.cfg_coeff_offset|=bit;sim.start();sim.finish(1);check(sim.command==0,"bad alignment issued I/O");}
    for(unsigned which=0;which<13;++which){sim.load(base);sim.configure(base,{});unsigned status=3;
        if(which==0)sim.d.cfg_tokens=0;else if(which==1)sim.d.cfg_tokens=9;else if(which==2)sim.d.cfg_heads=1;else if(which==3)sim.d.cfg_heads=4;
        else if(which==4)sim.d.cfg_source_region=2;else if(which==5){sim.d.cfg_destination_region=0;sim.d.cfg_destination_offset=16;}
        else if(which==6)sim.d.cfg_coeff_offset=0;else if(which==7){sim.d.cfg_coeff_region=1;sim.d.cfg_coeff_offset=0;}
        else if(which==8){sim.d.cfg_source_offset=98304-2048+16;status=2;}else if(which==9){sim.d.cfg_destination_offset=65536-2048+16;status=2;}
        else if(which==10){sim.d.cfg_coeff_offset=98304-256+16;status=2;}else if(which==11){sim.d.cfg_first_position=512;status=2;}
        else {sim.d.cfg_first_position=131071;status=2;}
        sim.start();sim.finish(status);check(sim.command==0,"rejected descriptor issued I/O");
    }
    for(unsigned index:{0u,32u,64u,511u})for(uint32_t invalid:{1u,0x7f800000u,0x7fc00001u,0x71800001u}){auto c=base;c.input[index]=invalid;sim.run(c,{},true,4);}
    for(unsigned index:{0u,3u,63u})for(uint32_t invalid:{1u,0x7f800000u,0x3f800001u}){auto c=base;c.coeff[index]=invalid;sim.run(c,{},true,4);}
    // All five private response captures (A/B, both coefficient halves, copy)
    // must remain unpublished on an error. Recover after each fault without
    // CLEAR so a speculative invalid payload cannot leak into the next command.
    for(unsigned at:{1u,2u,3u,4u,5u,6u,49u,100u,288u})for(unsigned kind=1;kind<=3;++kind){
        sim.error_at=at;sim.error_kind=kind;sim.run(base,{},true,5);
        check(sim.command==at,"memory failure did not stop after owned response");
        sim.error_at=0;sim.run(base,{},true);
    }
    sim.error_at=0;sim.run(base,{},true);
    for(bool reset:{false,true})for(unsigned age:{0u,1u,2u,8u,15u,30u,42u,80u,200u,1000u}){sim.load(base);sim.configure(base,{});sim.start();for(unsigned i=0;i<age;++i)sim.step();sim.cancel(reset);sim.run(base,{},true);}
    sim.load(base);sim.configure(base,{});sim.start();while(!sim.d.done_valid)sim.step();sim.cancel(false);sim.run(base);
    if(argc>1){std::ifstream f(argv[1],std::ios::binary);check(bool(f),"fixture open");uint32_t header[3];read(f,header,sizeof(header));check(header[0]==0x52303634&&header[1]==1&&header[2]==12,"fixture header");
        for(unsigned n=0;n<header[2];++n){uint32_t info[4];read(f,info,sizeof(info));check((info[0]==3||info[0]==23)&&(info[1]==2||info[1]==8)&&info[2]>=1&&info[2]<=8&&info[3]+info[2]<=512,"fixture shape");
            Case c(info[2],info[1],info[3]);c.layer=info[0];std::vector<uint32_t>coeff(c.coeff.size());read(f,coeff.data(),coeff.size()*4);check(coeff==c.coeff,"coefficient position/profile binding changed");read(f,c.input.data(),c.input.size()*4);c.official.resize(c.input.size());read(f,c.official.data(),c.official.size()*4);
            sim.run(c);auto clean=sim.memory;sim.run(c,{},true);check(sim.memory==clean,"model stalls changed result");Metric m;auto out=c.expected();
            for(size_t i=0;i<out.size();++i){m.add(value(out[i]),value(c.official[i]));model.add(value(out[i]),value(c.official[i]));if(i%256>=64)check(out[i]==c.input[i]&&out[i]==c.official[i],"partial RoPE changed unrotated channels");}
            if(!(m.maximum<1e-5&&m.relative()<1e-6))std::fprintf(stderr,"layer%u heads%u tokens%u pos%u error abs %.9g rel %.9g refmax %.9g\n",c.layer,c.heads,c.tokens,c.position,m.maximum,m.relative(),m.reference_max);
            check(m.maximum<1e-5&&m.relative()<1e-6,"RoPE CPU arithmetic error bound");
            std::printf("{\"layer\":%u,\"heads\":%u,\"tokens\":%u,\"position\":%u,\"max_abs\":%.9g,\"relative_l2\":%.9g,\"reference_max\":%.9g}\n",c.layer,c.heads,c.tokens,c.position,m.maximum,m.relative(),m.reference_max);++model_cases;model_values+=out.size();
        }char extra;check(!f.read(&extra,1),"fixture trailing bytes");}
    std::printf("{\"rope64\":true,\"passed\":true,\"cases\":%llu,\"cancellations\":%llu,\"scratch_commands\":%llu,\"cycles\":%llu,\"official_cases\":%u,\"official_values\":%llu,\"official_max_abs\":%.9g,\"official_relative_l2\":%.9g,\"full_model_execution\":false}\n",(unsigned long long)sim.cases,(unsigned long long)sim.cancels,(unsigned long long)sim.total_commands,(unsigned long long)sim.cycles,model_cases,(unsigned long long)model_values,model.maximum,model.relative());
}
