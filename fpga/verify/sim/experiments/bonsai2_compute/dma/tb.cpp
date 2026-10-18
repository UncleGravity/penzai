#include "Vbonsai2_dma.h"
#include "verilated.h"
#include "axi_fixture.h"

struct Sim : AxiFixture {
    Vbonsai2_dma d;
    std::array<std::vector<uint8_t>,2> scratch{{std::vector<uint8_t>(98304),std::vector<uint8_t>(65536)}};
    uint64_t mem_count=0;
    uint32_t command_tag=0;
    bool hold_mem=false,hold_mem_response=false;
    int scratch_fault=-1;
    bool wrong_tag=false,bad_scratch_data=false;
    int response_delay=-1;
    bool mem_write=false;
    unsigned mem_region=0, mem_offset=0, command_mem_count=0;
    uint32_t mem_tag=0;
    std::array<uint8_t,16> mem_payload{};
    unsigned tests=0,cancellations=0;
    bool req_held=false;
    uint64_t saved_req=0;
    std::array<uint8_t,16> saved_req_data{};
    Sim() {
        for(auto &v:scratch) std::fill(v.begin(),v.end(),0xa5);
        d.rst_n=0; for(int i=0;i<4;++i) tick(); d.rst_n=1; tick();
    }
    template<class P> void wait(P predicate,const char *message) {
        for(unsigned i=0;!predicate();++i){require(i<50000,message);tick();}
    }
    void tick() {
        d.clk=0;
        driveAxi(d);
        d.mem_req_ready=!hold_mem&&response_delay<0&&!d.mem_rsp_valid&&allow(7,3);
        if(response_delay==0&&!d.mem_rsp_valid&&!hold_mem_response) {
            d.mem_rsp_valid=1;d.mem_rsp_tag=mem_tag+(wrong_tag?1:0);
            d.mem_rsp_status=int(command_mem_count-1)==scratch_fault?2:0;
            std::fill_n(d.mem_rsp_data.data(),9,0u);
            if(!mem_write) put(d.mem_rsp_data,scratch[mem_region].data()+mem_offset,16);
            if(bad_scratch_data) d.mem_rsp_data[8]=0x8000;
            if(mem_write&&d.mem_rsp_status==0) std::copy(mem_payload.begin(),mem_payload.end(),scratch[mem_region].begin()+mem_offset);
            response_delay=-1;
        }
        if(response_delay>0) --response_delay;
        if(d.clear) { d.mem_rsp_valid=0;response_delay=-1; }
        d.eval();
        if(d.rst_n) require(!req_held||d.clear||(d.mem_req_valid&&d.mem_req_control==saved_req&&get(d.mem_req_data)==saved_req_data),"scratch request changed under stall");
        req_held=d.mem_req_valid&&!d.mem_req_ready;saved_req=d.mem_req_control;saved_req_data=get(d.mem_req_data);
        const bool mf=d.mem_rsp_valid&&d.mem_rsp_ready;
        sampleAxi(d);
        if(d.mem_req_valid&&d.mem_req_ready) {
            require(response_delay<0&&!d.mem_rsp_valid,"overlapping scratch request");
            auto c=d.mem_req_control;mem_write=(c>>60)&1;mem_region=(c>>58)&3;mem_offset=(c>>32)&0x1ffff;mem_tag=uint32_t(c);
            require(mem_region<2&&mem_offset%16==0&&mem_offset+16<=scratch[mem_region].size(),"bad scratch address");
            require((c>>61)==0&&((c>>49)&511)==0,"bad raw scratch operands");
            mem_payload=get(d.mem_req_data);
            for(unsigned i=mem_write?4:0;i<9;++i) require(d.mem_req_data[i]==0,"bad scratch payload");
            response_delay=stalls?3:1;++command_mem_count;++mem_count;
        }
        d.clk=1;d.eval();
        retireAxi(d);
        if(mf) d.mem_rsp_valid=0;
        d.clk=0;d.eval();++cycle;
    }
    void idle() { for(unsigned i=0;!d.cfg_ready;++i) {require(i<50000,"idle/drain timeout");tick();} }
    void start(bool store,unsigned region,uint64_t external,unsigned offset,unsigned bytes) {
        idle();read_index=0;command_mem_count=0;
        d.cfg_store=store;d.cfg_region=region;d.cfg_external_address=external;
        d.cfg_scratch_offset=offset;d.cfg_byte_count=bytes;d.cfg_tag=0x12340000u+tests+cancellations;
        command_tag=d.cfg_tag;
        d.cfg_valid=1;tick();d.cfg_valid=0;
        // Every command must use captured fields after acceptance.
        d.cfg_store=!store;d.cfg_region=3;d.cfg_external_address=~uint64_t(0);
        d.cfg_scratch_offset=131071;d.cfg_byte_count=131071;d.cfg_tag^=0xa55aa55a;
    }
    void finish(unsigned status) {
        for(unsigned i=0;!d.done_valid;++i){require(i<300000,"completion timeout");tick();}
        require(d.done_status==status,"unexpected completion status");
        require(d.done_tag==command_tag,"completion tag");
        auto saved=d.done_status;const auto ar=ar_count,aw=aw_count,w=w_count,m=mem_count;
        for(unsigned i=0;i<7;++i){
            tick();require(d.done_valid&&d.done_status==saved&&d.done_tag==command_tag&&d.busy&&!d.cfg_ready,"completion not held");
            require(ar_count==ar&&aw_count==aw&&w_count==w&&mem_count==m,"traffic after held completion");
        }
        require(!read_active&&!write_active&&!b_pending&&!d.m_axi_bvalid,"completion before AXI drain");
        require(response_delay<0&&!d.mem_rsp_valid,"completion before scratch drain");
        d.done_ready=1;tick();d.done_ready=0;idle();++tests;
    }
    void copy(bool store,unsigned region,uint64_t external,unsigned offset,unsigned bytes) {
        auto want_ddr=ddr;auto want_scratch=scratch;
        if(store) std::copy_n(scratch[region].begin()+offset,bytes,want_ddr.begin()+ddrOffset(external,bytes));
        else std::copy_n(ddr.begin()+ddrOffset(external,bytes),bytes,want_scratch[region].begin()+offset);
        auto before_mem=mem_count;
        start(store,region,external,offset,bytes);finish(0);
        require(ddr==want_ddr&&scratch==want_scratch,"copy bytes/canaries mismatch");
        require(mem_count-before_mem==bytes/16,"wrong scratch transaction count");
    }
    void reject(unsigned region,uint64_t external,unsigned offset,unsigned bytes) {
        auto a=ar_count,w=aw_count,m=mem_count;auto before=scratch;auto before_ddr=ddr;
        start(false,region,external,offset,bytes);finish(1);
        require(a==ar_count&&w==aw_count&&m==mem_count&&before==scratch&&before_ddr==ddr,"invalid command had side effects");
    }
    void cancel(unsigned quarantine_hold=0) {
        d.clear=1;tick();d.clear=0;
        for(unsigned i=0;i<quarantine_hold;++i){
            tick();require(!d.cfg_ready&&!d.done_valid&&d.busy,"cancel released ownership before delayed AXI drain");
        }
        hold_ar=hold_aw=hold_w=hold_mem=hold_mem_response=hold_b=false;
        for(unsigned i=0;!d.cfg_ready;++i){require(i<50000,"cancel drain timeout");require(!d.done_valid,"cancel published stale completion");tick();}
        require(!read_active&&!write_active&&!b_pending&&!d.m_axi_bvalid,"cancel reuse before AXI drain");
        ++cancellations;copy(false,0,0x2000,128,32);
    }
};
int main(int argc,char **argv) {
    Verilated::commandArgs(argc,argv);Sim s;
    for(bool stalls:{false,true}) {
        s.stalls=stalls;
        for(unsigned region=0;region<2;++region) {
            auto capacity=unsigned(s.scratch[region].size());
            for(unsigned bytes:{16u,32u,4096u,4112u,8192u,capacity}) {
                s.copy(false,region,0xff0,capacity-bytes,bytes);
                s.copy(true,region,0x20000,capacity-bytes,bytes);
            }
        }
    }
    s.reject(2,0,0,16);s.reject(3,0,0,16);s.reject(0,0,0,0);
    s.reject(0,0,98304,16);s.reject(1,0,65536,16);s.reject(0,0,0,98320);
    s.reject(0,uint64_t(1)<<40,0,16);s.reject(0,(uint64_t(1)<<40)-16,0,32);
    for(unsigned bit:{1u,2u,4u,8u}) {s.reject(0,bit,0,16);s.reject(0,0,bit,16);s.reject(0,0,0,16+bit);}
    s.read_fault=2;s.start(false,0,0x1000,0,128);s.finish(2);s.read_fault=-1;s.copy(false,0,0x1000,0,128);
    s.write_fault=true;s.start(true,0,0x1000,0,128);s.finish(2);s.write_fault=false;s.copy(true,0,0x1000,0,128);
    for(bool store:{false,true}) {
        s.scratch_fault=2;s.start(store,0,0x2000,0,128);s.finish(3);s.scratch_fault=-1;
        s.wrong_tag=true;s.start(store,0,0x2000,0,32);s.finish(3);s.wrong_tag=false;
        s.bad_scratch_data=true;s.start(store,0,0x2000,0,32);s.finish(3);s.bad_scratch_data=false;
        s.copy(store,0,0x2000,0,128);
    }
    s.hold_ar=true;s.start(false,0,0x3000,0,128);s.wait([&]{return s.d.m_axi_arvalid;},"AR cancellation phase");s.tick();s.cancel();
    s.hold_aw=true;s.start(true,0,0x3000,0,128);s.wait([&]{return s.d.m_axi_awvalid;},"AW cancellation phase");s.tick();s.cancel();
    s.hold_w=true;s.start(true,0,0x3000,0,128);s.wait([&]{return s.d.m_axi_wvalid;},"W cancellation phase");s.tick();s.cancel();
    s.hold_mem=true;s.start(false,0,0x3000,0,128);s.wait([&]{return s.d.mem_req_valid;},"scratch cancellation phase");s.tick();s.cancel();
    s.hold_mem_response=true;s.start(true,0,0x3000,0,128);s.wait([&]{return s.response_delay>=0;},"scratch response cancellation phase");s.tick();s.cancel();
    // A legal transfer whose exclusive end is exactly2^40 must not be
    // confused with a wrapped or out-of-range start address.
    s.stalls=false;s.ddr_base=(uint64_t(1)<<40)-s.ddr.size();
    for(bool store:{false,true}) {
        s.copy(store,0,(uint64_t(1)<<40)-16,98304-16,16);
        s.copy(store,1,(uint64_t(1)<<40)-4096,65536-4096,4096);
    }
    s.ddr_base=0;
    s.reject(0,~uint64_t(15),0,32);
    for(bool late:{false,true}) {
        if(late)s.late_last=7;else s.early_last=2;
        s.start(false,0,0x3000,0,128);s.finish(2);
        s.late_last=s.early_last=-1;s.copy(false,0,0x3000,0,128);
    }
    // RRESP failure arrives on the AXI bus while the first valid scratch
    // request is stalled. The owned request must remain stable and finish;
    // no data from the bad/later beats may enter scratch.
    {
        const auto before=s.scratch;auto expected=before;
        std::copy_n(s.ddr.begin()+0x3000,16,expected[0].begin());
        s.read_fault=1;s.hold_mem=true;s.start(false,0,0x3000,0,128);
        s.wait([&]{return s.d.mem_req_valid&&s.read_index>=2;},"overlapped RRESP fault");
        for(unsigned i=0;i<12;++i){s.tick();require(!s.d.done_valid&&!s.d.cfg_ready&&s.d.mem_req_valid,"read fault abandoned owned scratch request");}
        s.hold_mem=false;s.finish(2);s.read_fault=-1;
        require(s.scratch==expected,"read error wrote fault/later beats");
        s.copy(false,0,0x3000,0,128);
    }
    // The first burst is exactly one beat. Its B error overlaps the already
    // issued next-burst scratch read, held both before and after acceptance.
    for(bool hold_response:{false,true}) {
        s.hold_b=true;const auto a=s.aw_count,w=s.w_count,b=s.b_count;
        auto expected=s.ddr;std::copy_n(s.scratch[0].begin(),16,expected.begin()+0xff0);
        s.start(true,0,0xff0,0,4112);
        s.wait([&]{return s.b_pending;},"first store burst response pending");
        if(hold_response){
            s.hold_mem_response=true;
            s.wait([&]{return s.command_mem_count==2&&s.response_delay>=0;},"second scratch response held");
        }else{
            s.hold_mem=true;
            s.wait([&]{return s.d.mem_req_valid;},"second scratch request held");
        }
        s.write_fault=true;s.hold_b=false;
        for(unsigned i=0;i<12;++i){
            s.tick();require(!s.d.done_valid&&!s.d.cfg_ready,"B error completed before owned scratch drain");
            require(hold_response?s.d.mem_rsp_ready:s.d.mem_req_valid,"B error withdrew owned scratch transaction");
        }
        require(s.b_count-b==1,"B fault was not accepted during held scratch ownership");
        s.hold_mem=s.hold_mem_response=false;s.finish(2);s.write_fault=false;
        require(s.aw_count-a==1&&s.w_count-w==1&&s.command_mem_count==2,"B error issued another burst or lost scratch drain");
        require(s.ddr==expected,"B-error partial write footprint");
        s.copy(true,0,0x2000,0,128);
    }
    // A missing B response must quarantine ownership after clear. A B response
    // accepted on the clear edge must likewise produce no stale completion.
    for(bool same_edge:{false,true}) {
        s.hold_b=true;s.start(true,0,0x3000,0,16);
        s.wait([&]{return s.b_pending;},"B cancellation phase");
        if(same_edge){s.d.m_axi_bvalid=1;s.d.m_axi_bresp=0;s.b_pending=false;}
        s.cancel(same_edge?0:7);
    }
    std::printf("PASS DMA cases=%u cancellations=%u cycles=%llu scratch_beats=%llu AR=%llu AW=%llu W=%llu\n",s.tests,s.cancellations,(unsigned long long)s.cycle,(unsigned long long)s.mem_count,(unsigned long long)s.ar_count,(unsigned long long)s.aw_count,(unsigned long long)s.w_count);
}
