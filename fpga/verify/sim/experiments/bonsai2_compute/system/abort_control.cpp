#include "Vbonsai2_system.h"
#include "Vbonsai2_system___024root.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
static uint64_t trace_hash=1469598103934665603ull,trace_ticks=0;
static bool tracing=false;
static void hash_word(uint64_t x){for(unsigned i=0;i<8;++i){trace_hash^=uint8_t(x>>(8*i));trace_hash*=1099511628211ull;}}
static void observe(Vbonsai2_system &d){
    if(!tracing)return;
    ++trace_ticks;
    hash_word(d.cfg_ready);hash_word(d.busy);hash_word(d.done_valid);hash_word(d.done_tag);hash_word(d.done_status);
    hash_word(d.host_req_ready);hash_word(d.host_rsp_valid);hash_word(d.host_rsp_tag);hash_word(d.host_rsp_status);
    for(unsigned i=0;i<9;++i)hash_word(d.host_rsp_data[i]);
    hash_word(d.m_axi_weight_arvalid);hash_word(d.m_axi_weight_arready);hash_word(d.m_axi_weight_arlen);
    for(unsigned i=0;i<5;++i)hash_word(d.m_axi_weight_araddr[i]);
    hash_word(d.m_axi_weight_rready);hash_word(d.m_axi_weight_rvalid);hash_word(d.m_axi_weight_rlast);
    hash_word(d.m_axi_dma_arvalid);hash_word(d.m_axi_dma_araddr);hash_word(d.m_axi_dma_arlen);hash_word(d.m_axi_dma_rready);
    hash_word(d.m_axi_dma_awvalid);hash_word(d.m_axi_dma_awaddr);hash_word(d.m_axi_dma_awlen);hash_word(d.m_axi_dma_bready);
    hash_word(d.m_axi_dma_wvalid);hash_word(d.m_axi_dma_wstrb);hash_word(d.m_axi_dma_wlast);
    for(unsigned i=0;i<4;++i)hash_word(d.m_axi_dma_wdata[i]);
}
#define BONSAI2_SYSTEM_OBSERVE(d) observe(d)
#include "fixture.h"
static void trace_begin(){trace_hash=1469598103934665603ull;trace_ticks=0;tracing=true;}
static void trace_end(const char *name,unsigned id){tracing=false;std::printf("TRACE %s %u %llu %016llx\n",name,id,(unsigned long long)trace_ticks,(unsigned long long)trace_hash);}
#ifdef BONSAI2_ABORT_REGISTERED
static void fault(Sim &s,bool cancel){
    // Port 1 crosses a page after 112 beats. Malformed code in the last
    // preceding zipped packet fails real projection validation while its next
    // AR is held. Releasing that AR in the delayed abort window must retain
    // ownership until its complete response has drained.
    s.stalls=false;s.weights(2048);s.inputs(2048,1,0);s.weight_memory[111*16]=3;s.defaults();
    s.start(3);s.wait([&]{return s.reader[1].active;},"first port1 AR");s.hold_weight_ar=2;
    auto &r=*s.d.rootp;
    s.wait([&]{return r.bonsai2_system__DOT__weight_abort;},"real malformed projection abort");
    require(!r.bonsai2_system__DOT__weight_abort_q,"physical abort did not register");
    require((s.d.m_axi_weight_arvalid&2)&&s.reader[1].index==112&&!s.reader[1].active,"next page AR held at fault");
    const auto ars=s.weight_ar;
    s.hold_weight_r=15;s.hold_weight_ar=0;s.tick();
    require(s.weight_ar==ars+1&&s.reader[1].active,"intervening edge accepted extra AR");
    require(r.bonsai2_system__DOT__weight_abort_q&&r.bonsai2_system__DOT__weights_aborted_q&&r.bonsai2_system__DOT__compute_completed_q,"raw fault bookkeeping and queued abort");
    require(r.bonsai2_system__DOT__status_q==4,"original projection error retained");
    if(cancel){s.d.clear=1;s.tick();s.d.clear=0;require(!r.bonsai2_system__DOT__weight_abort_q,"CLEAR retained pending abort");}
    else s.tick();
    for(unsigned i=0;i<40;++i){s.tick();require(s.reader[1].active&&!s.d.done_valid&&!s.d.cfg_ready&&!s.d.host_req_ready,"delayed abort released held AXI ownership");}
    s.hold_weight_r=0;
    if(cancel){s.active=false;s.wait([&]{require(!s.d.done_valid,"CLEAR published stale fault");return s.d.cfg_ready;},"CLEAR drains delayed abort AR");require(s.weightIdle(),"CLEAR retained AXI ownership");++s.cancellations;}
    else s.finish(4);
    s.verify();s.projection(2048,1,0);
    std::printf("ABORT %s extra_AR=1 held_R_cycles=40 drained=1\n",cancel?"clear":"fault");
}
#endif
int main(int argc,char **argv){
    Verilated::commandArgs(argc,argv);Sim s;unsigned id=0;
    if(argc>1&&std::strcmp(argv[1],"--fault")==0){
#ifdef BONSAI2_ABORT_REGISTERED
        fault(s,false);fault(s,true);
#else
        require(false,"fault suite requires registered abort candidate");
#endif
    }else{
        for(bool stall:{false,true}){s.stalls=stall;for(unsigned cols:{2048u,6144u})for(unsigned t:{1u,8u}){trace_begin();s.projection(cols,t,cols==2048?0:1);trace_end("projection",id++);}
            for(unsigned region:{0u,1u})for(bool store:{false,true}){trace_begin();s.transfer(store,region,4112);trace_end("dma",id++);}}
        trace_begin();s.norm(128,1,false);trace_end("norm",id++);trace_begin();s.norm(256,8,true);trace_end("norm",id++);
    }
    std::printf("{\"status\":\"PASS\",\"cases\":%u,\"cancellations\":%u,\"cycles\":%llu}\n",s.cases,s.cancellations,(unsigned long long)s.cycle);
}
