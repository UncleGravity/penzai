#include "Vbonsai2_system.h"
#include <array>
#include <deque>
#include <cstring>
#include <cstdio>
static void observe(Vbonsai2_system &d);
#define BONSAI2_SYSTEM_OBSERVE(d) observe(d)
#include "../system/fixture.h"

// Fractional scales are exact powers of two. All accumulated values fit in24
// bits at denominator128, so this oracle is an exact integer calculation from
// logical weights/input values, independent of RTL packing and accumulation.
static uint32_t mix(uint32_t x){x^=x>>16;x*=0x7feb352d;x^=x>>15;x*=0x846ca68b;x^=x>>16;return x;}
static int code(unsigned row,unsigned k){const unsigned salt=row<16?0:mix((row/16)*0x9e3779b9u^(k/32)*0x85ebca6bu);return int((row*13+k*7+(k/17)*5+salt)%3)-1;}
static int quant(unsigned token,unsigned k){return int((token*43+k*17+(k/29)*11)%127)-63;}
static unsigned we(unsigned row,unsigned group){return 1+(row*7+group*3+group/5+(row<16?0:mix((row/16)*65537u+group)))%3;}
static unsigned qe(unsigned token,unsigned block){return 2+(token*3+block+block/7)%3;}
static uint16_t scale(unsigned exponent){return uint16_t(0x3c00-exponent*1024);}
static uint32_t oracle(unsigned row,unsigned token,unsigned columns){
    int64_t sum=0;for(unsigned k=0;k<columns;++k)sum+=int64_t(code(row,k))*quant(token,k)*(1<<(7-we(row,k/64)-qe(token,k/32)));
    require(std::abs(sum)<(1<<24),"oracle exact F32 domain");return bits(float(sum)/128.f);
}
struct Seen{unsigned wave,block;uint64_t cycle;};
struct Monitor{
    Sim*sim=nullptr;bool enabled=false,error=false,held_request=false,held_response=false,held_engine=false;
    unsigned tokens=0,view=0,columns=0,rows=16;uint64_t cycles=0,requests=0,responses=0,engine_requests=0,engine_responses=0;
    uint64_t blocked_request=0,blocked_response=0,blocked_engine=0,max_outstanding=0,clears=0;
    Seen last_request{};std::array<uint32_t,34>last_response{},last_engine{};
    std::deque<Seen> admitted,physical,returned;
    std::array<unsigned,512>coverage{};
    void begin(Sim&s,unsigned k,unsigned n,unsigned v,unsigned r=16){*this={};sim=&s;columns=k;tokens=n;view=v;rows=r;enabled=true;}
    void cancel(){admitted.clear();physical.clear();returned.clear();held_request=held_response=held_engine=false;++clears;}
    std::array<uint32_t,34> canonical(Seen x,bool native)const{
        std::array<uint32_t,34> result{};
        for(unsigned lane=0;lane<4;++lane){unsigned token=x.wave*4+lane;const auto&r=sim->q8[view][token][x.block];
            for(unsigned byte=0;byte<34;++byte){unsigned index=lane*34+byte;uint8_t value=0;
                if(!native)value=r[byte];else if(token<tokens)value=byte<32?r[byte+2]:r[byte-32];
                result[index/4]|=uint32_t(value)<<(8*(index%4));
            }
        }return result;
    }
} monitor;
static void observe(Vbonsai2_system&d){
#ifdef BONSAI2_BASELINE
    (void)d;
#else
    if(!monitor.enabled)return;auto&m=monitor;++m.cycles;
    if(!d.rst_n||d.clear){m.cancel();return;}
    if(d.test_engine_request&&d.test_engine_request_ready){
        require(d.test_engine_addr<m.columns/32&&d.test_engine_wave*4<m.tokens,"engine native address extent");
        m.admitted.push_back({unsigned(d.test_engine_wave),unsigned(d.test_engine_addr),m.cycles});++m.engine_requests;
    }
    if(m.held_request)require(d.test_request_valid&&d.test_request_wave==m.last_request.wave&&d.test_request_addr==m.last_request.block,"held native request changed/withdrawn");
    m.held_request=d.test_request_valid&&!d.test_request_ready;
    m.last_request={unsigned(d.test_request_wave),unsigned(d.test_request_addr),m.cycles};
    if(m.held_request)++m.blocked_request;
    if(d.test_physical_request){
        require(!m.admitted.empty(),"native request without engine credit");auto x=m.admitted.front();m.admitted.pop_front();
        require(x.cycle<m.cycles,"native request fell through acceptance register");
        require(x.wave==d.test_request_wave&&d.test_request_addr==m.view*256+x.block,"native view/wave/address mapping");
        require(++m.coverage[x.wave*256+x.block]<=m.rows/16,"duplicate native request");x.cycle=m.cycles;m.physical.push_back(x);++m.requests;
    }
    if(m.held_response)require(d.test_response_valid&&std::equal(m.last_response.begin(),m.last_response.end(),d.test_response_data.data()),"held arena response changed");
    m.held_response=d.test_response_valid&&!d.test_response_ready;
    std::copy_n(d.test_response_data.data(),34,m.last_response.begin());if(m.held_response)++m.blocked_response;
    if(d.test_response_valid){require(!m.physical.empty(),"native response without accepted request");auto expected=m.canonical(m.physical.front(),false);require(std::equal(expected.begin(),expected.end(),d.test_response_data.data()),"actual arena Q8 response/order");}
    if(d.test_physical_response){auto x=m.physical.front();m.physical.pop_front();x.cycle=m.cycles;m.returned.push_back(x);++m.responses;}
    if(d.test_failed)m.held_engine=false;
    if(m.held_engine)require(d.test_engine_response&&std::equal(m.last_engine.begin(),m.last_engine.end(),d.test_engine_data.data()),"held engine response changed");
    m.held_engine=d.test_engine_response&&!d.test_engine_response_ready;
    std::copy_n(d.test_engine_data.data(),34,m.last_engine.begin());if(m.held_engine)++m.blocked_engine;
    if(d.test_engine_response){require(!m.returned.empty(),"engine response without native return");require(m.returned.front().cycle<m.cycles,"native response fell through return register");auto expected=m.canonical(m.returned.front(),true);require(std::equal(expected.begin(),expected.end(),d.test_engine_data.data()),"canonical-to-native active lane transpose");}
    if(d.test_engine_response&&d.test_engine_response_ready){m.returned.pop_front();++m.engine_responses;}
    m.max_outstanding=std::max(m.max_outstanding,m.engine_requests-m.engine_responses);
    require(m.engine_requests-m.engine_responses<=4,"native credit bound exceeded");
    if(d.done_valid)require(m.physical.empty()&&!m.held_request,"completion with owned native memory work");
#endif
}
struct Native:Sim{
    uint64_t exact=0;unsigned active_rows=16,output_base=32,output_stride=96;
    void data(unsigned cols,unsigned tokens,unsigned view,unsigned rows=16){
        weights(cols);weight_memory.assign(size_t(cols/128*9)*64*(rows/16),0);
        random_weight_reads=true;projection_weight_rows=rows;
        for(unsigned beat=0;beat<cols/128*9;++beat)for(unsigned row=0;row<rows;++row){
            uint32_t value=0;unsigned group=beat/9;
            if(beat%9==0)value=uint32_t(scale(we(row,group*2)))|(uint32_t(scale(we(row,group*2+1)))<<16);
            else for(unsigned q=0;q<16;++q)value|=uint32_t(code(row,group*128+(beat%9-1)*16+q)+1)<<(q*2);
            unsigned offset=((row/16*4+row%16/4)*(cols/128*9)+beat)*16+(row%4)*4;std::memcpy(weight_memory.data()+offset,&value,4);
        }
        for(unsigned t=0;t<8;++t)for(unsigned b=0;b<cols/32;++b){auto&r=q8[view][t][b];uint16_t h=t<tokens?scale(qe(t,b)):0x7e00;
            std::memcpy(r.data(),&h,2);for(unsigned j=0;j<32;++j)r[j+2]=uint8_t(quant(t,b*32+j));host(true,view+2,0,t,b,r);
        }
    }
    void setup(unsigned cols,unsigned tokens,unsigned view,unsigned rows=16,unsigned base=32,unsigned stride=96){data(cols,tokens,view,rows);defaults();active_rows=rows;output_base=base;output_stride=stride;d.cfg_columns=cols;d.cfg_tokens=tokens;d.cfg_source_region=view+2;d.cfg_parameters[1]=rows;d.cfg_destination_offset=base;d.cfg_output_stride=stride;monitor.begin(*this,cols,tokens,view,rows);}
    void checkOutput(unsigned cols,unsigned tokens,unsigned limit=0){
        for(unsigned t=0;t<tokens;++t)for(unsigned p=0;p<(limit?limit:active_rows)/4;++p){auto r=host(false,0,output_base+t*output_stride+p*16,0,0);
            for(unsigned lane=0;lane<4;++lane){uint32_t actual;std::memcpy(&actual,r.data()+lane*4,4);require(actual==oracle(p*4+lane,t,cols),"independent scaled integer projection");++exact;}
            std::copy_n(r.begin(),16,raw[0].begin()+output_base+t*output_stride+p*16);
        }
    }
    void positive(unsigned cols,unsigned tokens,unsigned view,bool stalled,unsigned rows=16,unsigned base=32,unsigned stride=96){
        stalls=stalled;setup(cols,tokens,view,rows,base,stride);while(stalled&&cycle%143)tick();auto begin=cycle,reads=weight_reads;start(3);
        wait([&]{return d.done_valid;},"native projection done");auto elapsed=cycle-begin;finish();
#ifndef BONSAI2_BASELINE
        require(monitor.requests==(cols/32)*((tokens+3)/4)*(rows/16)&&monitor.requests==monitor.responses&&monitor.requests==monitor.engine_responses,"exact native wave transfer count");
        require(monitor.admitted.empty()&&monitor.returned.empty(),"successful native command left credits");
#endif
        monitor.enabled=false;require(weight_reads-reads==uint64_t(cols/128*9)*4*(rows/16),"unchanged weight traffic");checkOutput(cols,tokens);verify();
        std::printf("{\"kind\":\"projection\",\"columns\":%u,\"rows\":%u,\"tokens\":%u,\"view\":%u,\"stalls\":%u,\"cycles\":%llu,\"weight_bytes\":%llu,\"native_requests\":%llu,\"native_responses\":%llu,\"max_outstanding\":%llu,\"request_stalls\":%llu,\"response_stalls\":%llu,\"engine_response_stalls\":%llu,\"exact_outputs\":%u}\n",cols,rows,tokens,view,stalled,(unsigned long long)elapsed,(unsigned long long)((weight_reads-reads)*16),(unsigned long long)monitor.requests,(unsigned long long)monitor.responses,(unsigned long long)monitor.max_outstanding,(unsigned long long)monitor.blocked_request,(unsigned long long)monitor.blocked_response,(unsigned long long)monitor.blocked_engine,tokens*rows);std::fflush(stdout);
    }
#ifndef BONSAI2_BASELINE
    void held(bool response,unsigned cancel_mode){
        stalls=true;setup(6144,8,1);d.test_hold_request=!response;d.test_hold_response=response;start(3);
        wait([&]{return response?bool(d.test_response_valid):bool(d.test_request_valid);},"held native point");
        for(unsigned i=0;i<30;++i){tick();require(!d.done_valid&&!d.cfg_ready&&!d.host_req_ready,"held native ownership");}
        if(cancel_mode){
            if(cancel_mode==1){d.clear=1;tick();d.clear=0;}
            else {
                // A shared physical reset cancels both DUT and slave protocol
                // state; arena payloads remain and must still pass canaries.
                d.rst_n=0;tick();for(auto&r:reader)r={};
                d.m_axi_weight_rvalid=0;d.m_axi_weight_rlast=0;d.m_axi_weight_rresp=0;
                tick();d.rst_n=1;
            }
            d.test_hold_request=d.test_hold_response=0;active=false;
            wait([&]{require(!d.done_valid,"canceled native completion");return bool(d.cfg_ready);},"native clear quarantine");
            for(unsigned i=0;i<20;++i){tick();require(!d.test_engine_response&&!d.test_response_valid,"stale native response after clear");}
            ++cancellations;monitor.enabled=false;verify();
        }else{
            d.test_hold_request=d.test_hold_response=0;finish();monitor.enabled=false;checkOutput(6144,8);verify();
        }
        std::printf("{\"kind\":\"held_transfer\",\"response\":%u,\"cancel_mode\":%u,\"status\":\"PASS\"}\n",response,cancel_mode);
        positive(2048,3,0,false);
    }
    void memoryError(bool response){
        stalls=true;setup(6144,response?1:8,1);d.test_hold_request=!response;d.test_hold_response=response;fault_port=0;fault_beat=response?6:3;monitor.error=true;start(3);
        wait([&]{return response?bool(d.test_response_valid):bool(d.test_request_valid);},"native pending before reader fault",2000);
        wait([&]{return bool(d.test_failed);},"reader fault reached projection",2000);
        for(unsigned i=0;i<30;++i){tick();require(!d.done_valid&&!d.cfg_ready&&!d.host_req_ready,"error released owned native transfer");}
        d.test_hold_request=d.test_hold_response=0;finish(-1);monitor.enabled=false;fault_port=fault_beat=-1;verify();std::printf("{\"kind\":\"AXI_fault_while_native_owned\",\"response\":%u,\"status\":\"PASS\"}\n",response);positive(2048,1,0,false);
    }
    void badScale(unsigned tokens,unsigned lane){
        setup(2048,tokens,1);d.test_bad_scale_lanes=1u<<lane;monitor.error=true;start(3);finish(5);monitor.enabled=false;d.test_bad_scale_lanes=0;verify();positive(2048,1,0,false);
    }
#endif
};
#ifndef BONSAI2_NO_MAIN
int main(int argc,char**argv){Verilated::commandArgs(argc,argv);Native s;
    for(bool stalls:{false,true})for(unsigned cols:{2048u,6144u})for(unsigned tokens:{1u,3u,4u,8u})for(unsigned view:{0u,1u})s.positive(cols,tokens,view,stalls);
#ifndef BONSAI2_BASELINE
    for(bool response:{false,true})for(unsigned cancel_mode:{0u,1u,2u})s.held(response,cancel_mode);
    for(bool response:{false,true})s.memoryError(response);
    s.badScale(1,0);s.badScale(3,2);s.badScale(8,3);
#endif
    std::printf("{\"status\":\"PASS\",\"cases\":%u,\"cancellations\":%u,\"exact_outputs\":%llu,\"checked_bytes\":%llu,\"actual_arena_and_AXI\":true}\n",s.cases,s.cancellations,(unsigned long long)s.exact,(unsigned long long)s.checked_bytes);
}

#endif
