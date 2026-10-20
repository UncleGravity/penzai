#include "Vbonsai2_system.h"
#include "Vbonsai2_system___024root.h"
#include "verilated.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#ifndef BONSAI2_ADMISSION_ADDR_W
#define BONSAI2_ADMISSION_ADDR_W 40
#endif
static constexpr unsigned address_width=BONSAI2_ADMISSION_ADDR_W;
using Wide=unsigned __int128;
static uint32_t context_rows;static unsigned context_columns;static uint64_t context_address;
static void require(bool ok,const char*message){if(!ok){std::fprintf(stderr,"FAIL %s width=%u rows=%u columns=%u address=%016llx\n",message,address_width,context_rows,context_columns,(unsigned long long)context_address);std::abort();}}
// Independent original full-address contract, deliberately using a 128-bit
// sum and multiplication rather than the candidate's truncated-address sum.
static bool range_ok(uint32_t rows,unsigned columns,uint64_t address){
    const Wide bytes=Wide((rows>>4)&2047)*(columns==6144?27648:9216);
    return rows>=16&&rows<=16384&&(rows&15)==0&&address!=0&&(address&15)==0&&
        Wide(address)<(Wide(1)<<address_width)&&Wide(address)+bytes<=(Wide(1)<<address_width);
}
struct Sim{
    Vbonsai2_system d;uint64_t cycles=0;unsigned cases=0,cancellations=0,tag=1,stage_checks=0;
    void quiet(){
        require(!d.m_axi_weight_arvalid&&!d.m_axi_dma_arvalid&&!d.m_axi_dma_awvalid&&!d.m_axi_dma_wvalid,"unexpected external traffic");
        require(!d.rootp->bonsai2_system__DOT__compute_req&&!d.rootp->bonsai2_system__DOT__stream_cfg_valid,"unexpected scratch traffic");
    }
    void tick(){d.clk=0;d.eval();quiet();d.clk=1;d.eval();d.clk=0;d.eval();++cycles;}
    template<class F>void wait(F f,const char*message){for(unsigned n=0;!f();++n){require(n<100,message);tick();}}
    Sim(){d.rst_n=0;tick();tick();d.rst_n=1;tick();}
    void start(unsigned op,uint32_t rows,unsigned columns,uint64_t address,unsigned bytes=12345){
        context_rows=rows;context_columns=columns;context_address=address;
        wait([&]{return d.cfg_ready;},"admission ready");d.cfg_parallel=0;d.cfg_op=op;d.cfg_tag=tag++;
        d.cfg_tokens=0;d.cfg_columns=columns;d.cfg_external_address=address;d.cfg_byte_count=bytes;
        d.cfg_source_region=2;d.cfg_destination_region=0;d.cfg_destination_offset=32;d.cfg_output_stride=96;
        std::fill_n(d.cfg_parameters.data(),8,0u);d.cfg_parameters[1]=rows;
        d.cfg_valid=1;tick();d.cfg_valid=0;
        // Every downstream decision must use the accepted copy.
        d.cfg_op=255;d.cfg_tag=~(tag-1);d.cfg_tokens=15;d.cfg_columns=65535;
        d.cfg_external_address=~uint64_t(0);d.cfg_byte_count=131071;std::fill_n(d.cfg_parameters.data(),8,~0u);
        stage(4);
    }
    void stage(unsigned expected){
        d.eval();require(d.rootp->bonsai2_system__DOT__state_q==expected,"admission stage ordering");
        require(!d.cfg_ready&&!d.host_req_ready&&!d.done_valid&&d.busy,"setup ownership");
        require(!d.rootp->bonsai2_system__DOT__compute_start&&!d.rootp->bonsai2_system__DOT__dma_start&&!d.rootp->bonsai2_system__DOT__weight_cmd_valid,"primary started before validation");
        quiet();++stage_checks;
    }
    void validate(unsigned expected_parent){
        tick();stage(5);
        require(d.rootp->bonsai2_system__DOT__weight_kib_q==(((context_rows>>4)&2047)*(context_columns==6144?27:9)),"bounded captured weight span");
        tick();require(d.rootp->bonsai2_system__DOT__state_q==(expected_parent?3:1),"validated next state");
        require(d.rootp->bonsai2_system__DOT__status_q==expected_parent,"parent status precedence");
    }
    void finish(unsigned status){
        wait([&]{return d.done_valid;},"completion");
        for(unsigned n=0;n<3;++n){require(d.done_tag==tag-1&&d.done_status==status&&!d.cfg_ready&&!d.host_req_ready,"held completion payload/ownership");tick();}
        d.done_ready=1;tick();d.done_ready=0;wait([&]{return d.cfg_ready;},"completion release");++cases;
    }
    void projection(uint32_t rows,unsigned columns,uint64_t address){
        const unsigned parent=range_ok(rows,columns,address)?0:0x81;start(3,rows,columns,address);validate(parent);finish(parent?parent:1);
    }
    void cancel(){
        d.clear=1;tick();d.clear=0;d.eval();
        wait([&]{require(!d.done_valid,"stale completion after setup CLEAR");return d.cfg_ready;},"setup CLEAR release");
        for(unsigned n=0;n<5;++n){tick();require(!d.done_valid&&!d.busy&&d.cfg_ready,"setup CLEAR retained work");}++cancellations;
    }
};
int main(int argc,char**argv){
    Verilated::commandArgs(argc,argv);Sim s;
    // Exhaust every bounded tile field; full p1 rejects its noncanonical half.
    for(unsigned rows=0;rows<32768;rows+=16)for(unsigned columns:{2048u,6144u})s.projection(rows,columns,16);
    for(uint32_t rows:{0u,1u,15u,16u,17u,32u,16368u,16384u,16385u,16400u,32768u,0xfffffff0u,0xffffffffu,0x10000010u})
    for(unsigned columns:{0u,2048u,4096u,6144u,65535u}){
        const Wide limit=Wide(1)<<address_width,bytes=Wide((rows>>4)&2047)*(columns==6144?27648:9216);
        std::vector<uint64_t> addresses={0,1,15,16,0x5000,~uint64_t(15)};
        for(Wide address:{limit-16,limit,limit+16})if(address<=~uint64_t(0))addresses.push_back(uint64_t(address));
        if(limit>=bytes+16)addresses.push_back(uint64_t(limit-bytes-16));
        if(limit>=bytes&&limit-bytes<=~uint64_t(0))addresses.push_back(uint64_t(limit-bytes));
        if(limit>=bytes&&limit-bytes+16<=~uint64_t(0))addresses.push_back(uint64_t(limit-bytes+16));
        for(auto address:addresses)s.projection(rows,columns,address);
    }
    // Reserved opcode wins over all other malformed fields; extended compute
    // address/count rules retain their original precedence over child schema.
    for(unsigned op:{13u,14u,255u}){s.start(op,0xffffffffu,6144,~uint64_t(0));s.validate(0x80);s.finish(0x80);}
    for(unsigned op=6;op<=12;++op){s.start(op,16,2048,0,1);s.validate(3);s.finish(3);}
    for(unsigned op:{6u,7u,8u,9u,12u}){s.start(op,16,2048,16,0);s.validate(3);s.finish(3);}
    // Opcodes 0..2 ignore external fields, and 10/11 accept their reader base.
    // Stop at START so this admission-only test performs no child operation.
    for(unsigned op:{0u,1u,2u,10u,11u}){s.start(op,16,2048,16,op<3?12345:0);s.validate(0);s.cancel();}
    // CLEAR wins over both setup stages, for primary compute and DMA owners,
    // including descriptors whose pending validation would have failed.
    for(unsigned stage:{4u,5u})for(unsigned op:{3u,4u,5u,7u,255u}){
        s.start(op,16,2048,16,0);if(stage==5){s.tick();s.stage(5);}s.cancel();s.projection(16,2048,16);
    }
    std::printf("{\"status\":\"PASS\",\"address_width\":%u,\"cases\":%u,\"cancellations\":%u,\"stage_checks\":%u,\"cycles\":%llu,\"external_and_scratch_requests\":0,\"full_tile_field_sweep\":true,\"exact_end_allowed\":true,\"captured_descriptor_only\":true}\n",address_width,s.cases,s.cancellations,s.stage_checks,(unsigned long long)s.cycles);
}
