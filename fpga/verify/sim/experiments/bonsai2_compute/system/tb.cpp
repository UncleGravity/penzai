#include "fixture.h"
int main(int argc,char **argv){
    Verilated::commandArgs(argc,argv);Sim s;
    for(bool stall:{false,true}){s.stalls=stall;for(unsigned cols:{2048u,6144u})for(unsigned t:{1u,8u})s.projection(cols,t,cols==2048?0:1);for(unsigned region:{0u,1u}){s.transfer(false,region,4112);s.transfer(true,region,4112);}}
    s.norm(128,1,false);s.norm(256,8,true);s.norm(2048,1,false);s.norm(2048,1,true);
    s.stalls=true;
    for(unsigned op:{13u,14u,255u}){s.defaults();auto ar=s.weight_ar+s.ar_count+s.aw_count;s.start(op);s.finish(0x80);require(ar==s.weight_ar+s.ar_count+s.aw_count,"reserved op emitted AXI");}
    for(uint64_t address:{0ull,1ull,(1ull<<40)-16,~uint64_t(15)}){s.defaults();s.d.cfg_external_address=address;auto ar=s.weight_ar;s.start(3);s.finish(0x81);require(ar==s.weight_ar,"bad full weight extent emitted AXI");}
    for(unsigned bad:{0u,9u}){s.defaults();s.d.cfg_tokens=bad;auto ar=s.weight_ar;s.start(3);s.finish(1);require(ar==s.weight_ar,"invalid compute descriptor fetched weights");}
    s.defaults();s.d.cfg_columns=4096;auto ar=s.weight_ar;s.start(3);s.finish(1);require(ar==s.weight_ar,"invalid columns fetched weights");
    for(unsigned op:{4u,5u}){s.defaults();s.d.cfg_byte_count=0;auto ar=s.ar_count+s.aw_count;s.start(op);s.finish(0x11);require(ar==s.ar_count+s.aw_count,"invalid DMA command emitted traffic");}
    s.weight_base=(uint64_t(1)<<40)-9216;s.projection(2048,1,0);s.weight_base=0x5000;
    for(int port:{0,3}){
        s.weights(2048);s.defaults();s.fault_port=port;s.fault_beat=9;s.start(3);s.finish(-1);s.fault_port=s.fault_beat=-1;s.verify();s.projection(2048,1,0);
        s.weights(2048);s.defaults();s.early_port=port;s.early_beat=9;s.start(3);s.finish(-1);s.early_port=s.early_beat=-1;s.verify();s.projection(2048,1,0);
    }
    // Force a genuine post-error AXI quarantine: one other physical port stops
    // returning its accepted burst after the bad packet has reached the zip.
    s.weights(2048);s.defaults();s.fault_port=0;s.fault_beat=9;s.start(3);
    s.wait([&]{return s.reader[0].index>=10&&s.reader[3].index>=10;},"error packet reached both ports");s.hold_weight_r=8;
    for(unsigned i=0;i<40;++i){s.tick();require(s.reader[3].active&&!s.d.done_valid&&!s.d.cfg_ready&&!s.d.host_req_ready,"reader error released held AXI ownership");}
    s.hold_weight_r=0;s.finish(-1);s.fault_port=s.fault_beat=-1;s.verify();s.projection(2048,1,0);
    // A bad validated packet must abort the physical readers even when their
    // remaining buffered streams cannot be consumed by the failed projection.
    s.weights(2048);s.weight_memory[16]=3;s.defaults();s.start(3);s.finish(4);s.verify();s.projection(2048,1,0);
    s.weights(2048);s.defaults();s.hold_weight_ar=15;s.start(3);s.wait([&]{return s.d.m_axi_weight_arvalid;},"held weight AR");s.cancel();
    s.weights(2048);s.defaults();s.hold_weight_r=15;s.start(3);s.wait([&]{return s.reader[0].active&&s.reader[1].active&&s.reader[2].active&&s.reader[3].active;},"held four weight read bursts");s.cancel();
    s.defaults();s.d.cfg_external_address=0x3000;s.d.cfg_byte_count=16;s.d.cfg_source_region=0;s.hold_aw=true;s.start(5);s.wait([&]{return s.d.m_axi_dma_awvalid;},"held DMA AW");s.cancel();
    std::printf("{\"status\":\"PASS\",\"cases\":%u,\"cancellations\":%u,\"cycles\":%llu,\"host_commands\":%llu,\"weight_AR\":%llu,\"weight_R_beats\":%llu,\"dma_AR\":%llu,\"dma_AW\":%llu,\"checked_bytes\":%llu,\"single_compute_fabric\":true,\"actual_resident_arenas\":true}\n",s.cases,s.cancellations,(unsigned long long)s.cycle,(unsigned long long)s.host_commands,(unsigned long long)s.weight_ar,(unsigned long long)s.weight_reads,(unsigned long long)s.ar_count,(unsigned long long)s.aw_count,(unsigned long long)s.checked_bytes);
}
