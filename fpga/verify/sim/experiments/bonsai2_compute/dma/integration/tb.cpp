#include "Vbonsai2_dma_sim.h"
#include "verilated.h"
#include "../axi_fixture.h"

struct Sim : AxiFixture {
    Vbonsai2_dma_sim d;
    std::array<std::vector<uint8_t>,2> shadow{{std::vector<uint8_t>(98304),std::vector<uint8_t>(65536)}};
    uint64_t host_commands=0,mem_commands=0,mem_replies=0,physical_commits=0,dma_physical_commits=0,checked_bytes=0;
    unsigned cases=0,cancellations=0,active_region=0,active_offset=0,active_bytes=0;
    unsigned command_reads=0,command_writes=0,command_commits=0,command_replies=0;
    uint64_t active_address=0;bool active=false,store=false,hold_mem=false,hold_rsp=false;
    uint32_t tag=1,active_tag=0;
    bool req_held=false;uint64_t held_control=0;std::array<uint8_t,16>held_data{};
    Sim(){d.rst_n=0;for(unsigned i=0;i<4;++i)tick();d.rst_n=1;tick();seed();}
    template<class P>void wait(P condition,const char *message,unsigned limit=300000){for(unsigned i=0;!condition();++i){require(i<limit,message);tick();}}
    void prepare(){
        d.clk=0;driveAxi(d);
        d.allow_mem_request=!hold_mem&&allow(7,3);d.allow_mem_response=!hold_rsp&&allow(11,3);d.eval();
    }
    void tick(){
        prepare();sampleAxi(d);
        if(d.rst_n&&!d.clear)require(!req_held||(d.mem_req_valid&&d.mem_req_control==held_control&&get(d.mem_req_data)==held_data),"actual-arena DMA request changed while held");
        req_held=d.mem_req_valid&&!d.mem_req_ready&&!d.clear;held_control=d.mem_req_control;held_data=get(d.mem_req_data);
        if(d.mem_req_valid&&d.mem_req_ready){
            require(active,"scratch DMA request without owner");
            const auto c=d.mem_req_control;const bool writing=(c>>60)&1;const unsigned offset=(c>>32)&0x1ffff;
            require(uint32_t(c)==active_tag&&((c>>58)&3)==active_region&&writing!=store,"DMA captured descriptor/routing");
            const unsigned index=writing?command_writes++:command_reads++;
            require(offset==active_offset+16*index&&offset+16<=active_offset+active_bytes,"DMA scratch sequence/extent");
            ++mem_commands;
        }
        if(d.native_commit){
            const unsigned region=d.native_region,offset=(unsigned(d.native_row)*2+d.native_wave)*16;
            require(region<2&&offset+16<=shadow[region].size()&&d.native_mask==15,"physical RAM commit extent/mask");
            const auto bytes=get(d.native_data);
            if(active){
                require(!store&&region==active_region&&offset==active_offset+16*command_commits,"physical commit differs from commanded flat layout");
                require(std::equal(bytes.begin(),bytes.end(),ddr.begin()+ddrOffset(active_address+16*command_commits)),"RAM commit bytes differ from DDR source");
                ++command_commits;++dma_physical_commits;
            }
            std::copy(bytes.begin(),bytes.end(),shadow[region].begin()+offset);++physical_commits;
        }
        if(d.mem_rsp_valid&&d.mem_rsp_ready){
            require(active,"scratch reply without DMA owner");
            if(!store)require(command_commits>command_replies,"load acknowledgment preceded physical commit");
            ++command_replies;++mem_replies;
        }
        d.clk=1;d.eval();retireAxi(d);d.clk=0;d.eval();++cycle;
    }
    std::array<uint8_t,16> host(bool write,unsigned region,unsigned offset,const uint8_t *bytes=nullptr){
        require(!active,"host transaction during DMA");
        d.host_req_control=uint64_t(tag++)|(uint64_t(offset)<<32)|(uint64_t(region)<<58)|(uint64_t(write)<<60);
        std::fill_n(d.host_req_data.data(),9,0u);if(write)put(d.host_req_data,bytes,16);
        d.host_req_valid=1;d.host_rsp_ready=0;prepare();wait([&]{return d.host_req_ready;},"host request");tick();d.host_req_valid=0;
        prepare();wait([&]{return d.host_rsp_valid;},"host response");
        require(d.host_rsp_tag==uint32_t(d.host_req_control)&&d.host_rsp_status==0,"host response identity");
        const auto result=get(d.host_rsp_data);for(unsigned i=4;i<9;++i)require(d.host_rsp_data[i]==0,"host raw high padding");
        if(host_commands%127==0)for(unsigned i=0;i<4;++i){tick();require(d.host_rsp_valid&&get(d.host_rsp_data)==result,"held host response changed");}
        d.host_rsp_ready=1;tick();d.host_rsp_ready=0;++host_commands;return result;
    }
    void seed(){
        for(unsigned region=0;region<2;++region)for(unsigned offset=0;offset<shadow[region].size();offset+=16){
            std::array<uint8_t,16>bytes{};for(unsigned i=0;i<16;++i)bytes[i]=uint8_t((offset+i)*29u^((offset+i)>>9)^region*113^0x95);
            const auto response=host(true,region,offset,bytes.data());require(response==std::array<uint8_t,16>{},"host write acknowledgment payload");
            require(std::equal(bytes.begin(),bytes.end(),shadow[region].begin()+offset),"seed physical mapping");
        }
    }
    void verify(){
        require(!active,"readback during DMA");
        for(unsigned region=0;region<2;++region)for(unsigned offset=0;offset<shadow[region].size();offset+=16){
            const auto actual=host(false,region,offset);require(std::equal(actual.begin(),actual.end(),shadow[region].begin()+offset),"arena data/neighbor canary mismatch");checked_bytes+=16;
        }
        d.check_canaries=1;tick();d.check_canaries=0;
    }
    void start(bool writing,unsigned region,uint64_t address,unsigned offset,unsigned bytes){
        wait([&]{return d.cfg_ready;},"DMA idle");store=writing;active_region=region;active_address=address;active_offset=offset;active_bytes=bytes;
        command_reads=command_writes=command_commits=command_replies=0;read_index=0;active_tag=tag++;
        d.cfg_store=writing;d.cfg_region=region;d.cfg_external_address=address;d.cfg_scratch_offset=offset;d.cfg_byte_count=bytes;d.cfg_tag=active_tag;
        d.cfg_valid=1;active=true;tick();d.cfg_valid=0;
        d.cfg_store=!writing;d.cfg_region=3;d.cfg_external_address=~uint64_t(0);d.cfg_scratch_offset=d.cfg_byte_count=131071;d.cfg_tag^=0xff00ff00;
    }
    void finish(unsigned status){
        wait([&]{return d.done_valid;},"DMA completion");require(d.done_tag==active_tag&&d.done_status==status,"DMA completion status/tag");
        require(!read_active&&!write_active&&!b_pending&&!d.m_axi_bvalid,"DMA completion before AXI drain");
        require(command_reads+command_writes==command_replies,"DMA completion before scratch drain");
        const auto io=mem_commands,commits=physical_commits,ars=ar_count,aws=aw_count,ws=w_count;
        for(unsigned i=0;i<7;++i){tick();require(d.done_valid&&d.done_tag==active_tag&&d.done_status==status&&!d.cfg_ready&&!d.host_req_ready,"held done ownership");require(io==mem_commands&&commits==physical_commits&&ars==ar_count&&aws==aw_count&&ws==w_count,"traffic after completion");}
        d.done_ready=1;tick();d.done_ready=0;active=false;wait([&]{return d.cfg_ready;},"DMA release");++cases;
    }
    void copy(bool writing,unsigned region,uint64_t address,unsigned offset,unsigned bytes){
        auto expected_ddr=ddr;auto expected_shadow=shadow;
        if(writing)std::copy_n(shadow[region].begin()+offset,bytes,expected_ddr.begin()+ddrOffset(address,bytes));
        else std::copy_n(ddr.begin()+ddrOffset(address,bytes),bytes,expected_shadow[region].begin()+offset);
        start(writing,region,address,offset,bytes);finish(0);
        require(ddr==expected_ddr&&shadow==expected_shadow,"transfer modified unrelated bytes or wrong placement");
        require(command_replies==bytes/16&&command_commits==(writing?0:bytes/16),"transfer beat/commit count");verify();
    }
    void cancel(unsigned delay=0){
        d.clear=1;tick();d.clear=0;
        for(unsigned i=0;i<delay;++i){tick();require(!d.cfg_ready&&!d.host_req_ready&&!d.done_valid,"cancel reused bus before drain");}
        hold_ar=hold_aw=hold_w=hold_b=hold_mem=hold_rsp=false;
        wait([&]{require(!d.done_valid,"stale canceled completion");return d.cfg_ready;},"cancel quarantine");
        require(!read_active&&!write_active&&!b_pending&&!d.m_axi_bvalid,"cancel incomplete AXI drain");
        active=false;++cancellations;verify();copy(false,0,0x2000,128,32);
    }
};
int main(int argc,char **argv){
    Verilated::commandArgs(argc,argv);Sim s;
    for(bool stalls:{false,true}){
        s.stalls=stalls;
        for(unsigned region=0;region<2;++region){
            unsigned cap=s.shadow[region].size();
            for(unsigned bytes:{16u,4112u,cap}){
                s.copy(false,region,0xff0,cap-bytes,bytes);
                s.copy(true,region,0x20000,cap-bytes,bytes);
            }
        }
    }
    s.stalls=false;s.ddr_base=(uint64_t(1)<<40)-s.ddr.size();
    s.copy(false,0,(uint64_t(1)<<40)-16,98304-16,16);s.copy(true,1,(uint64_t(1)<<40)-4096,65536-4096,4096);s.ddr_base=0;
    for(bool writing:{false,true}){
        if(writing)s.write_fault=true;else s.read_fault=2;
        s.start(writing,0,0x2000,0,128);s.finish(2);s.write_fault=false;s.read_fault=-1;s.verify();s.copy(writing,0,0x2000,0,128);
        s.d.inject_status=2;s.start(writing,1,0x2000,0,128);s.finish(3);s.d.inject_status=0;s.verify();s.copy(writing,1,0x2000,0,128);
        s.d.inject_tag=1;s.start(writing,1,0x2000,0,32);s.finish(3);s.d.inject_tag=0;s.verify();s.copy(writing,1,0x2000,0,32);
    }
    s.hold_ar=true;s.start(false,0,0x3000,0,128);s.wait([&]{return s.d.m_axi_arvalid;},"cancel AR");s.tick();s.cancel(7);
    s.hold_aw=true;s.start(true,0,0x3000,0,128);s.wait([&]{return s.d.m_axi_awvalid;},"cancel AW");s.tick();s.cancel(7);
    s.hold_w=true;s.start(true,0,0x3000,0,128);s.wait([&]{return s.d.m_axi_wvalid;},"cancel W");s.tick();s.cancel(7);
    s.hold_b=true;s.start(true,0,0x3000,0,16);s.wait([&]{return s.b_pending;},"cancel B");s.cancel(7);
    s.hold_mem=true;s.start(false,0,0x3000,0,128);s.wait([&]{return s.d.mem_req_valid;},"cancel scratch request");s.cancel();
    s.hold_rsp=true;s.start(false,0,0x3000,0,128);s.wait([&]{return s.command_commits==1;},"cancel after physical commit before reply");s.cancel();
    s.hold_rsp=true;s.start(true,1,0x3000,0,128);s.wait([&]{return s.command_reads==1;},"cancel scratch read response");s.cancel();
    // Writer error while the next source request is held in the real adapter.
    for(bool response:{false,true}){
        s.hold_b=true;s.start(true,0,0xff0,0,4112);s.wait([&]{return s.b_pending;},"held B setup");
        if(response){s.hold_rsp=true;s.wait([&]{return s.command_reads==2;},"held actual read response");}
        else{s.hold_mem=true;s.wait([&]{return s.d.mem_req_valid;},"held actual read request");}
        s.write_fault=true;s.hold_b=false;const auto before_b=s.b_count;
        for(unsigned i=0;i<12;++i){s.tick();require(!s.d.done_valid&&!s.d.cfg_ready,"error released actual scratch owner");}
        require(s.b_count==before_b+1,"overlap B response not accepted");
        s.hold_rsp=s.hold_mem=false;s.finish(2);s.write_fault=false;s.verify();s.copy(true,0,0x2000,0,128);
    }
    std::printf("{\"status\":\"PASS\",\"cases\":%u,\"cancellations\":%u,\"host_commands\":%llu,\"dma_scratch_commands\":%llu,\"dma_scratch_replies\":%llu,\"physical_commits\":%llu,\"dma_physical_commits\":%llu,\"checked_bytes\":%llu,\"cycles\":%llu,\"real_resident_arenas\":true,\"unused_physical_canaries\":true}\n",s.cases,s.cancellations,(unsigned long long)s.host_commands,(unsigned long long)s.mem_commands,(unsigned long long)s.mem_replies,(unsigned long long)s.physical_commits,(unsigned long long)s.dma_physical_commits,(unsigned long long)s.checked_bytes,(unsigned long long)s.cycle);
}
