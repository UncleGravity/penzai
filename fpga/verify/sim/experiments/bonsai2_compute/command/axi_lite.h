#pragma once
#include "../dma/axi_fixture.h"
#include <functional>
using Command=std::array<uint32_t,32>;
static uint32_t view(unsigned region,unsigned offset=0){return (region<<17)|offset;}
static Command command(unsigned op,uint32_t tag=0x81424901){
    Command r{};r[0]=0x10000|op;r[1]=tag;
    switch(op){
        case 0:r[2]=(2048u<<16)|1;r[4]=view(1);r[5]=view(0);r[6]=view(0,80000);r[10]=0x358637bd;break;
        case 1:r[2]=(512u<<16)|1;r[4]=view(1);r[5]=view(0);r[6]=view(0,80000);break;
        case 2:r[2]=(2048u<<16)|1;r[4]=view(1);r[5]=view(2);break;
        case 3:r[2]=(2048u<<16)|1;r[4]=view(2);r[5]=view(0);r[10]=64;r[11]=16;r[18]=0x5000;break;
        case 4:r[3]=16;r[5]=view(0);r[18]=0x3000;break;
        case 5:r[3]=16;r[4]=view(1);r[18]=0x4000;break;
        case 6:r[2]=4u<<16|1;r[4]=view(0);r[5]=view(0,256);r[6]=view(0,512);r[8]=view(0,768);break;
        case 7:r[2]=1;r[4]=view(0);r[5]=view(0,512);r[6]=view(0,1024);r[7]=view(0,2048);r[8]=view(0,4096);r[9]=view(0,8192);r[10]=7;break;
        case 8:r[2]=4u<<16|1;r[4]=view(0);r[5]=view(0,256);r[6]=view(0,512);break;
        case 9:r[2]=256u<<16|1;r[4]=view(1);r[5]=view(0);r[6]=view(0,80000);r[10]=8;r[11]=511;break;
        case 10:r[2]=2048u<<16|1;r[5]=view(1);r[10]=248319;r[18]=0x80000000;break;
        case 11:r[2]=256u<<16|1;r[4]=view(1);r[5]=view(0);r[10]=511;r[18]=0x80000000;r[20]=0x90000000;break;
        case 12:r[2]=16384u<<16|1;r[4]=view(1);r[5]=view(0);break;
    }return r;
}
template<class S>struct Lite {
    S &s;unsigned transactions=0;
    template<class P>void wait(P p,const char *message,unsigned limit=200000){for(unsigned i=0;!p();++i){require(i<limit,message);s.tick();}}
    // Independent AW/W arrival order; responses held for chosen cycles.
    unsigned write(unsigned address,uint32_t data,unsigned strb=15,int order=0,unsigned hold=0,const std::function<void()> &after_commit={}){
        auto &d=s.d;d.s_axi_awaddr=address;d.s_axi_wdata=data;d.s_axi_wstrb=strb;d.s_axi_bready=0;
        d.s_axi_awvalid=order>=0;d.s_axi_wvalid=order<=0;bool aw=false,w=false;
        for(unsigned i=0;!aw||!w;++i){require(i<1000,"AXIL write channel timeout");s.prepare();
            const bool af=d.s_axi_awvalid&&d.s_axi_awready,wf=d.s_axi_wvalid&&d.s_axi_wready;s.tick();
            if(af){aw=true;d.s_axi_awvalid=0;}if(wf){w=true;d.s_axi_wvalid=0;}
            if(i==2){if(!aw)d.s_axi_awvalid=1;if(!w)d.s_axi_wvalid=1;}
        }
        wait([&]{return d.s_axi_bvalid;},"AXIL B timeout");const unsigned response=d.s_axi_bresp;if(after_commit)after_commit();
        for(unsigned i=0;i<hold;++i){s.tick();require(d.s_axi_bvalid&&d.s_axi_bresp==response&&!d.s_axi_awready&&!d.s_axi_wready,"AXIL B/ownership unstable");}
        d.s_axi_bready=1;s.tick();d.s_axi_bready=0;++transactions;return response;
    }
    uint32_t read(unsigned address,unsigned expected_response=0,unsigned hold=0){
        auto &d=s.d;d.s_axi_araddr=address;d.s_axi_arvalid=1;d.s_axi_rready=0;s.prepare();wait([&]{return d.s_axi_arready;},"AXIL AR timeout");s.tick();d.s_axi_arvalid=0;
        wait([&]{return d.s_axi_rvalid;},"AXIL R timeout");const uint32_t value=d.s_axi_rdata;require(d.s_axi_rresp==expected_response,"AXIL read response");
        for(unsigned i=0;i<hold;++i){d.s_axi_araddr^=0x154;s.tick();require(d.s_axi_rvalid&&d.s_axi_rdata==value&&d.s_axi_rresp==expected_response&&!d.s_axi_arready,"AXIL held R changed");}
        d.s_axi_rready=1;s.tick();d.s_axi_rready=0;++transactions;return value;
    }
    void stage(const Command &r){for(unsigned i=0;i<32;++i)require(write(0x100+i*4,r[i],15,int(i%3)-1)==0,"stage write");}
    void frozen(const Command &r){for(unsigned i=0;i<32;++i)require(read(0x200+i*4)==r[i],"frozen record differs from submitted bytes");}
    void submit(const Command &r){stage(r);require(write(0x1c,1)==0,"submit");}
    void finish(uint32_t tag,unsigned status){wait([&]{return read(0x18)&4;},"mailbox completion timeout");const auto actual_tag=read(0x20),actual_status=read(0x24);if(actual_tag!=tag||actual_status!=status)std::fprintf(stderr,"completion expected tag=%08x status=%02x actual tag=%08x status=%02x\n",tag,status,actual_tag,actual_status);require(actual_tag==tag&&actual_status==status,"completion identity/status");require(read(0x28)>0,"missing execution cycles");require(write(0x1c,2)==0,"ack");}
};
