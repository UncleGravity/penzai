#include "Vbonsai2_vector_service.h"
#include "verilated.h"
#include "vectors.h"
#include <string>
using namespace vector_test;
static void check(bool b,const char*m){if(!b)throw std::runtime_error(m);}
struct Span{unsigned region=0,offset=0,bytes=0;};
struct Config{unsigned op=0,channels=4;uint32_t tag=1;std::array<Span,6> spans{};};
static Config layout(const Case&c,unsigned region=0,bool inplace=false){Config x;x.op=c.op;x.channels=c.channels;x.tag=c.tag;unsigned offset=512;for(unsigned r=0;r<6;++r)if(!c.data[r].empty()){x.spans[r]={region,offset,unsigned(c.data[r].size()*4)};offset+=x.spans[r].bytes+64;}if(inplace)x.spans[4]=x.spans[1];return x;}
struct Bench{
    Vbonsai2_vector_service d;Config cfg;
    std::array<std::vector<uint32_t>,2> memory={std::vector<uint32_t>(98304/4),std::vector<uint32_t>(65536/4)};
    uint64_t cycles=0,requests=0,writes=0,completions=0,cancellations=0,ready_cycle=0,fault_request=0;unsigned fault=0;
    uint32_t rng=0x176789bc,response_tag=0;unsigned response_status=0;bool pending=false,held=false,done_held=false,stalled=true,profile=false;
    uint64_t hold_request=0,hold_until=0,slow_response=0;
    uint64_t held_control=0;std::array<uint32_t,9> held_data{},response{};uint32_t held_tag=0;unsigned held_status=0;
    std::array<double,3> numeric_squared{},numeric_energy{},numeric_max{};std::array<uint64_t,3> operation_cycles{},operations{};
    uint32_t random(){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;}
    void tick(){
        d.clk=0;d.mem_req_ready=!pending && (!stalled || random()%4!=0) && !(requests+1==hold_request && cycles<hold_until);d.mem_rsp_valid=pending && cycles>=ready_cycle;d.mem_rsp_tag=response_tag;d.mem_rsp_status=response_status;for(unsigned i=0;i<9;++i)d.mem_rsp_data[i]=response[i];d.eval();
        if(d.rst_n && !d.clear){if(held){check(d.mem_req_valid && d.mem_req_control==held_control,"held request changed");for(unsigned i=0;i<9;++i)check(d.mem_req_data[i]==held_data[i],"held request data changed");}if(done_held)check(d.done_valid && d.done_tag==held_tag && d.done_status==held_status,"held done changed");check(!d.done_valid || (!pending && !d.mem_req_valid),"undrained completion");}
        else check(!d.mem_req_valid && !d.mem_rsp_ready && !d.done_valid && !d.cfg_ready,"clear handshake");
        bool req=d.mem_req_valid && d.mem_req_ready,rsp=d.mem_rsp_valid && d.mem_rsp_ready;auto control=d.mem_req_control;std::array<uint32_t,9> data{};for(unsigned i=0;i<9;++i)data[i]=d.mem_req_data[i];
        held=d.mem_req_valid && !d.mem_req_ready;held_control=control;held_data=data;done_held=d.done_valid && !d.done_ready;held_tag=d.done_tag;held_status=d.done_status;
        d.clk=1;d.eval();if(!d.rst_n || d.clear)pending=held=done_held=false;else{if(rsp)pending=false;if(req){check(!pending,"two outstanding requests");++requests;unsigned region=(control>>58)&3,offset=(control>>32)&0x1ffff;bool write=(control>>60)&1;check(region<2 && !(control>>61) && !((control>>49)&0x1ff) && uint32_t(control)==cfg.tag,"request grammar/captured tag");check(offset%16==0 && offset+16<=memory[region].size()*4,"request bounds");response.fill(0);response_tag=uint32_t(control);response_status=0;for(unsigned i=4;i<9;++i)check(data[i]==0,"request padding");if(write){++writes;for(unsigned i=0;i<4;++i)memory[region][offset/4+i]=data[i];}else{for(auto u:data)check(u==0,"read payload");for(unsigned i=0;i<4;++i)response[i]=memory[region][offset/4+i];}if(requests==fault_request){if(fault==1)response_status=2;if(fault==2)response_tag^=1;if(fault==3)response[8]=1;if(fault==4)response[0]=1;}ready_cycle=cycles+1+(stalled?random()%6:0)+(requests==slow_response?40:0);pending=true;}}
        ++cycles;d.clk=0;d.eval();
    }
    Bench(){d.rst_n=0;d.clear=0;d.cfg_valid=0;d.done_ready=0;tick();tick();d.rst_n=1;tick();}
    void configure(const Config&c){cfg=c;d.cfg_tag=c.tag;d.cfg_op=c.op;d.cfg_channels=c.channels;d.cfg_regions=0;for(unsigned i=0;i<4;++i)d.cfg_offsets[i]=0;for(unsigned r=0;r<6;++r){d.cfg_regions|=c.spans[r].region<<(r*2);for(unsigned bit=0;bit<17;++bit)if((c.spans[r].offset>>bit)&1)d.cfg_offsets[(r*17+bit)/32]|=1u<<((r*17+bit)%32);}}
    void start(){check(d.cfg_ready,"config not ready");d.cfg_valid=1;tick();d.cfg_valid=0;d.cfg_tag=~cfg.tag;d.cfg_op=3;d.cfg_channels=2047;d.cfg_regions=4095;for(unsigned i=0;i<4;++i)d.cfg_offsets[i]=0xffffffff;}
    unsigned finish(){for(unsigned n=0;n<250000 && !d.done_valid;++n)tick();check(d.done_valid,"command timeout");unsigned status=d.done_status;check(d.done_tag==cfg.tag,"done tag");auto r=requests;d.cfg_valid=1;for(unsigned n=0;n<9;++n){tick();check(requests==r,"I/O while done held");}d.cfg_valid=0;d.done_ready=1;tick();d.done_ready=0;tick();check(d.cfg_ready && !d.busy,"done release");++completions;return status;}
    void populate(const Case&c){for(auto&r:memory)std::fill(r.begin(),r.end(),0x7fc051a7);for(unsigned role=0;role<(c.op==0?3:c.op==1?2:4);++role){auto s=cfg.spans[role];std::copy(c.data[role].begin(),c.data[role].end(),memory[s.region].begin()+s.offset/4);}}
    unsigned reads(const Case&c){return c.op==0?c.channels*2:c.op==1?2560:16;}
    unsigned write_count(const Case&c){return c.op==0?c.channels:c.op==1?1:8;}
    void positive(const Case&c,Config config){configure(config);populate(c);auto expected_memory=memory;auto oracle=reference(c),cpu=reference(c,true);auto r=requests,w=writes,begin=cycles;start();check(finish()==0,"valid command rejected");operation_cycles[c.op]+=cycles-begin;++operations[c.op];check(requests-r==reads(c)+write_count(c) && writes-w==write_count(c),"operation transfer count");
        for(unsigned role:{0u,4u,5u}){if((role==0 && c.op!=0)||(role==5 && c.op!=2))continue;auto s=cfg.spans[role];for(unsigned i=0;i<oracle[role].size();++i){uint32_t actual=memory[s.region][s.offset/4+i];if(c.op!=2 || role==0){if(actual!=oracle[role][i]){std::fprintf(stderr,"op%u channels%u role%u i%u actual%08x expected%08x\n",c.op,c.channels,role,i,actual,oracle[role][i]);check(false,"ordered MAC/history mismatch");}}else{double error=std::abs(double(value(actual))-value(cpu[role][i]));check(error<=(role==4?6e-5:1.31e-5),"gate approximation bound");}expected_memory[s.region][s.offset/4+i]=actual;if(role>=4){double y=value(cpu[role][i]),error=double(value(actual))-y;numeric_squared[c.op]+=error*error;numeric_energy[c.op]+=y*y;numeric_max[c.op]=std::max(numeric_max[c.op],std::abs(error));}}}
        check(memory==expected_memory,"out-of-span/source/canary write");
        if(profile)std::printf("VECTOR_MEASURE op=%u channels=%u tag=%u cycles=%llu reads=%llu writes=%llu\n",c.op,c.channels,c.tag,(unsigned long long)(cycles-begin),(unsigned long long)(requests-r-(writes-w)),(unsigned long long)(writes-w));
    }
    void reject(Config c,unsigned expected){configure(c);auto before=memory;auto r=requests;start();auto status=finish();if(status!=expected)std::fprintf(stderr,"descriptor op%u C%u status%u expected%u\n",c.op,c.channels,status,expected);check(status==expected,"descriptor rejection");check(memory==before && requests==r,"invalid descriptor I/O");}
    void bad_value(Case c,unsigned role,unsigned index,uint32_t bad,unsigned status,unsigned preceding_groups=0){configure(layout(c));populate(c);auto before=memory;auto w=writes;auto s=cfg.spans[role];memory[s.region][s.offset/4+index]=bad;before=memory;start();check(finish()==status,"bad-value status");check(writes-w==preceding_groups*4,"bad-value publication count");if(!preceding_groups)check(memory==before,"arithmetic fault changed memory");}
};
int main(int argc,char**argv){try{
    check(argc==2 || argc==3,"usage: vector-test FILE [--real|--profile]");bool real=argc==3 && std::string(argv[2])=="--real",profile=argc==3 && std::string(argv[2])=="--profile";check(argc==2 || real || profile,"unknown mode");auto cases=read(argv[1]);Bench b;b.profile=profile;b.stalled=!profile;unsigned negatives=0;
    for(unsigned i=0;i<cases.size();++i){auto c=cases[i];auto config=layout(c,i%2,c.op==0 && i%2);if(i%4==0)config.spans[4].offset=(config.spans[4].region?65536:98304)-config.spans[4].bytes;b.positive(c,config);}
    if(!real && !profile){for(unsigned op=0;op<3;++op){const Case&c=*std::find_if(cases.begin(),cases.end(),[&](const Case&x){return x.op==op && (op!=0 || x.channels==8);});auto config=layout(c);auto reject=[&](Config x,unsigned status){b.reject(x,status);++negatives;};
        for(unsigned r=0;r<6;++r){if(config.spans[r].bytes){for(unsigned bit=0;bit<4;++bit){auto x=config;x.spans[r].offset|=1u<<bit;reject(x,1);}auto x=config;x.spans[r].region=2;reject(x,3);x=config;x.spans[r].offset=131056;reject(x,2);}else{auto x=config;x.spans[r].offset=16;reject(x,3);x=config;x.spans[r].region=1;reject(x,3);}}
        for(unsigned a=0;a<6;++a)for(unsigned z=a+1;z<6;++z)if(config.spans[a].bytes && config.spans[z].bytes && !(op==0 && a==1 && z==4)){auto x=config;x.spans[z].offset=x.spans[a].offset;reject(x,3);}
        if(op==0){for(unsigned count:{0u,1u,2u,3u,5u,1537u,2047u}){auto x=config;x.channels=count;reject(x,3);}auto x=config;x.spans[4].offset=x.spans[1].offset+16;reject(x,3);}else{auto x=config;x.channels=4;reject(x,3);}
        for(unsigned role=0;role<(op==0?3u:op==1?2u:4u);++role){Case small=c;if(op==0){small.channels=4;for(unsigned r=0;r<6;++r)small.data[r].resize(count(0,4,r));}for(unsigned index:{0u,unsigned(small.data[role].size()-1)}){b.bad_value(small,role,index,0x7fc00000,op==2?8:4);++negatives;}}
        if(op==0){b.bad_value(c,2,4*7+3,0x7fc00000,4,1);++negatives;}
        unsigned read_count=b.reads(c),total=read_count+b.write_count(c);
        for(unsigned at:{1u,read_count/2,read_count,read_count+1,total})for(unsigned mode=1;mode<=3;++mode){b.configure(config);b.populate(c);auto r=b.requests;b.fault=mode;b.fault_request=r+at;b.start();check(b.finish()==5,"scratch fault status");check(b.requests-r==at,"I/O after response fault");b.fault_request=0;++negatives;}
        b.configure(config);b.populate(c);b.fault=4;b.fault_request=b.requests+total;b.start();check(b.finish()==5,"nonzero ack accepted");b.fault_request=0;++negatives;
        for(unsigned delay:{0u,1u,40u,300u,1000u,5000u,50000u})for(bool reset:{false,true}){b.configure(config);b.populate(c);b.start();for(unsigned i=0;i<delay;++i)b.tick();if(reset)b.d.rst_n=0;else b.d.clear=1;b.tick();b.d.rst_n=1;b.d.clear=0;auto r=b.requests;for(unsigned i=0;i<20;++i)b.tick();check(!b.d.busy && !b.d.done_valid && b.requests==r && !b.pending,"cancel stale work");++b.cancellations;b.positive(c,config);}
    }}
    if(!real && !profile){
        // A child arithmetic error can arrive while the next read is stalled
        // before acceptance or waiting for its response. Neither case may
        // revoke an advertised request or publish a partial dot product.
        Case c=*std::find_if(cases.begin(),cases.end(),[](const Case&x){return x.op==1;});
        for(bool accumulation:{false,true})for(bool response_wait:{false,true}){
            std::fill(c.data[0].begin(),c.data[0].end(),0);std::fill(c.data[1].begin(),c.data[1].end(),0);
            c.data[0][0]=accumulation?0x7effffff:0x7f7fffff;c.data[1][0]=bits(accumulation?1.f:2.f);
            if(accumulation){c.data[0][1]=0x7effffff;c.data[1][4]=bits(1.f);}
            b.configure(layout(c));b.populate(c);auto before=b.memory;auto r=b.requests,w=b.writes;
            unsigned target=accumulation?4:3;b.stalled=false;
            if(response_wait)b.slow_response=r+target;else{b.hold_request=r+target;b.hold_until=b.cycles+100;}
            b.start();check(b.finish()==8,"read-ahead arithmetic fault");
            check(b.requests-r==target && b.writes==w && b.memory==before && !b.pending,"read-ahead fault drain/publication");
            b.hold_request=b.slow_response=0;b.stalled=true;++negatives;
        }
    }
    std::printf("{\"status\":\"pass\",\"real\":%s,\"negative_cases\":%u,\"cancellations\":%llu,\"operations\":[",real?"true":"false",negatives,(unsigned long long)b.cancellations);for(unsigned op=0;op<3;++op){if(op)std::printf(",");std::printf("{\"op\":%u,\"commands\":%llu,\"mean_cycles\":%.3f,\"cpu_relative_l2\":%.9g,\"cpu_max_abs\":%.9g}",op,(unsigned long long)b.operations[op],double(b.operation_cycles[op])/b.operations[op],std::sqrt(b.numeric_squared[op]/std::max(1e-300,b.numeric_energy[op])),b.numeric_max[op]);}std::puts("]}");
}catch(const std::exception&e){std::fprintf(stderr,"VECTOR SERVICE FAIL: %s\n",e.what());return 1;}}
