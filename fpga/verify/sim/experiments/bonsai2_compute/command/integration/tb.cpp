#include "Vbonsai2_command_sim.h"
#include "verilated.h"
#include "../axi_lite.h"
#include <cmath>
#include <cstring>
static uint32_t fbits(float f){uint32_t b;std::memcpy(&b,&f,4);return b;}
static float floating(uint32_t b){float f;std::memcpy(&f,&b,4);return f;}
struct Sim:AxiFixture{
    Vbonsai2_command_sim d;Lite<Sim> bus{*this};uint32_t tag=100;unsigned cases=0,cancellations=0;uint64_t host_commands=0,checked_bytes=0;
    std::array<std::vector<uint8_t>,2> raw{{std::vector<uint8_t>(98304),std::vector<uint8_t>(65536)}};
    using Record=std::array<uint8_t,34>;std::array<Record,4096> q8{};
    Sim(){d.rst_n=0;for(unsigned i=0;i<4;++i)tick();d.rst_n=1;tick();seed();}
    void prepare(){d.clk=0;driveAxi(d);d.eval();}
    void tick(){prepare();require(!d.debug_weight_arvalid,"control test unexpectedly fetched weights");sampleAxi(d);d.clk=1;d.eval();retireAxi(d);d.clk=0;d.eval();++cycle;}
    Record host(bool write,unsigned region,unsigned offset,unsigned token=0,unsigned block=0,const Record &data={}){
        d.host_req_control=tag++|(uint64_t(offset)<<32)|(uint64_t(block%64)<<49)|(uint64_t(token)<<55)|(uint64_t(region)<<58)|(uint64_t(write)<<60)|(uint64_t(block/64)<<61);
        put(d.host_req_data,data.data(),34);d.host_req_valid=1;d.host_rsp_ready=0;prepare();bus.wait([&]{return d.host_req_ready;},"host request");tick();d.host_req_valid=0;
        bus.wait([&]{return d.host_rsp_valid;},"host reply");require(d.host_rsp_tag==uint32_t(d.host_req_control)&&d.host_rsp_status==0,"host reply fields");Record result{};for(unsigned b=0;b<34;++b)result[b]=uint8_t(d.host_rsp_data[b/4]>>(8*(b%4)));if(write)require(result==Record{},"write ack payload");
        d.host_rsp_ready=1;tick();d.host_rsp_ready=0;++host_commands;return result;
    }
    void seed(){for(unsigned r=0;r<2;++r)for(unsigned o=0;o<raw[r].size();o+=16){Record b{};for(unsigned i=0;i<16;++i)raw[r][o+i]=b[i]=uint8_t((o+i)*37+(r+1)*59+((o+i)>>8));host(true,r,o,0,0,b);}for(unsigned i=0;i<q8.size();++i){for(unsigned b=0;b<34;++b)q8[i][b]=uint8_t(i*13+b*19+0x51);host(true,2+i/2048,0,(i/256)%8,i%256,q8[i]);}}
    void verify(){for(unsigned r=0;r<2;++r)for(unsigned o=0;o<raw[r].size();o+=16){auto b=host(false,r,o);require(std::equal(b.begin(),b.begin()+16,raw[r].begin()+o),"raw arena content/canary");checked_bytes+=16;}for(unsigned i=0;i<q8.size();++i){require(host(false,2+i/2048,0,(i/256)%8,i%256)==q8[i],"Q8 arena content/canary");checked_bytes+=34;}}
    void f32(unsigned region,unsigned offset,unsigned count,float x){Record b{};for(unsigned lane=0;lane<4;++lane){uint32_t v=fbits(x);std::memcpy(b.data()+lane*4,&v,4);}for(unsigned i=0;i<count*4;i+=16){host(true,region,offset+i,0,0,b);std::copy_n(b.begin(),16,raw[region].begin()+offset+i);}}
    void adopt(unsigned region,unsigned offset,unsigned bytes){for(unsigned i=0;i<bytes;i+=16){auto b=host(false,region,offset+i);std::copy_n(b.begin(),16,raw[region].begin()+offset+i);}}
    void expect(unsigned region,unsigned offset,unsigned count,float x,float tolerance=0){for(unsigned i=0;i<count*4;i+=16){auto b=host(false,region,offset+i);for(unsigned lane=0;lane<4;++lane){uint32_t v;std::memcpy(&v,b.data()+lane*4,4);require(std::isfinite(floating(v))&&std::abs(floating(v)-x)<=tolerance,"numeric command result");}std::copy_n(b.begin(),16,raw[region].begin()+offset+i);}}
    void execute(Command r,unsigned status=0){r[1]=tag++;const auto count=d.debug_commands;bus.submit(r);bus.finish(r[1],status);require(d.debug_commands==count+(status>=0xa0?0:1),"record dispatch count");bus.frozen(r);++cases;}
    void dma(bool store,unsigned region,unsigned offset,unsigned bytes,uint64_t address){auto r=command(store?5:4);r[3]=bytes;r[store?4:5]=view(region,offset);r[18]=uint32_t(address);r[19]=uint32_t(address>>32);execute(r);if(store)require(std::equal(raw[region].begin()+offset,raw[region].begin()+offset+bytes,ddr.begin()+ddrOffset(address,bytes)),"DMA store bytes");else std::copy_n(ddr.begin()+ddrOffset(address,bytes),bytes,raw[region].begin()+offset);verify();}
};
int main(int argc,char **argv){Verilated::commandArgs(argc,argv);Sim s;
    for(bool stalled:{false,true}){s.stalls=stalled;for(unsigned region=0;region<2;++region){s.dma(false,region,0,unsigned(s.raw[region].size()),0xff0);s.dma(true,region,0,unsigned(s.raw[region].size()),0x1fff0);}}
    // Production leaf span checks still run after schema decoding, with no I/O.
    for(unsigned op:{0u,1u,2u,3u,4u,5u}){auto r=command(op);if(op==3)r[18]=0;else r[op==4?5:4]|=1;auto before=s.d.debug_scratch;auto ar=s.ar_count,aw=s.aw_count;s.execute(r,op==3?0x81:op>=4?0x11:1);require(before==s.d.debug_scratch&&ar==s.ar_count&&aw==s.aw_count,"bad child descriptor caused traffic");}
    for(unsigned op:{0u,2u,6u,7u,8u}){auto r=command(op);r[31]=1;auto before=s.d.debug_scratch;s.execute(r,0xa1);require(before==s.d.debug_scratch,"reserved record caused scratch access");}
    s.f32(1,0,512,1);s.f32(0,80000,512,2);auto r=command(0);r[2]=128u<<16|1;s.execute(r);s.expect(0,0,128,2/std::sqrt(1.f+1e-6f),1e-4f);s.verify();
    r=command(0);r[0]|=256;r[2]=128u<<16|1;r[6]=0;r[10]=fbits(1e-12f);s.execute(r);s.expect(0,0,128,1/std::sqrt(128.f),1e-5f);s.verify();
    s.f32(0,80000,512,1);r=command(1);s.execute(r);auto b=s.host(false,0,0);uint32_t v;std::memcpy(&v,b.data(),4);require(std::abs(floating(v)-std::sqrt(512.f))<1e-4f,"FWHT DC");for(unsigned i=4;i<2048;i+=4){auto x=i%16?b:s.host(false,0,i);if(i%16==0)b=x;std::memcpy(&v,b.data()+i%16,4);require((v&0x7fffffff)==0,"FWHT other coefficients");}s.adopt(0,0,2048);s.verify();
    r=command(2);r[2]=512u<<16|7u<<8|1;r[5]=view(3);r[10]=240;s.execute(r);for(unsigned block=240;block<256;++block){b=s.host(false,3,0,7,block);require(b[0]==0x08&&b[1]==0x20,"pack half scale");for(unsigned i=2;i<34;++i)require(b[i]==127,"pack codes");s.q8[2048+7*256+block]=b;}s.verify();
    // Router's shared raw services, all reached through the actual mailbox.
    r=command(6);s.f32(0,0,12,0);s.f32(0,256,4,1);s.f32(0,512,16,1);s.execute(r);s.expect(0,768,4,1);s.adopt(0,0,48);for(unsigned c=0;c<4;++c){uint32_t history[3];std::memcpy(history,s.raw[0].data()+c*12,12);require(history[0]==0&&history[1]==0&&history[2]==fbits(1),"CONV history order");}s.verify();
    r=command(7);s.f32(0,0,128,0);s.f32(0,512,128,0);s.f32(0,1024,8,0);s.f32(0,2048,512,0);s.f32(0,8192,32,.5f);r[10]=15;s.execute(r);s.expect(0,4096,8,0);s.expect(0,2048,512,0);s.verify();
    r=command(8);r[4]=view(1);r[6]=view(1,256);s.f32(1,0,4,2);s.f32(1,256,4,3);s.execute(r);s.expect(0,256,4,5);s.verify();
    // A reader error retires through the real DMA drain; the explicit ACK then
    // admits an exact retry. Destination bytes already committed are retained.
    s.read_fault=int(s.read_index)+4;r=command(4);r[1]=s.tag++;r[3]=4112;r[18]=0xff0;s.bus.submit(r);s.bus.finish(r[1],0x12);s.read_fault=-1;s.adopt(0,0,4112);s.verify();++s.cases;s.dma(false,0,0,4112,0xff0);
    // CLEAR while physical AR or AW remains held. Control write response is
    // preserved, local completion disappears, and fresh SUBMIT is rejected
    // until the original accepted AXI request drains.
    for(bool store:{false,true}){r=command(store?5:4);r[1]=s.tag++;r[3]=16;s.hold_ar=!store;s.hold_aw=store;s.bus.submit(r);s.bus.wait([&]{return store?s.d.m_axi_awvalid:s.d.m_axi_arvalid;},"held physical address");
        require(s.bus.write(0x1c,4,15,0,4)==0,"AXIL clear");require(s.bus.write(0x1c,1)==2,"clear bypassed AXI quarantine");for(unsigned i=0;i<5;++i){s.tick();require(!s.d.host_req_ready,"clear admitted host during AXI drain");}
        s.hold_ar=s.hold_aw=false;s.bus.wait([&]{return s.bus.read(0x18)&1;},"clear quarantine drain");require(!(s.bus.read(0x18)&4),"canceled completion");s.adopt(store?1:0,0,16);s.verify();++s.cancellations;s.dma(false,0,0,16,0x3000);}
    std::printf("{\"status\":\"PASS\",\"cases\":%u,\"cancellations\":%u,\"command_dispatches\":%u,\"axi_lite_transactions\":%u,\"scratch_transactions\":%u,\"host_commands\":%llu,\"dma_AR\":%llu,\"dma_AW\":%llu,\"checked_bytes\":%llu,\"cycles\":%llu,\"actual_resident_arenas\":true}\n",s.cases,s.cancellations,s.d.debug_commands,s.bus.transactions,s.d.debug_scratch,(unsigned long long)s.host_commands,(unsigned long long)s.ar_count,(unsigned long long)s.aw_count,(unsigned long long)s.checked_bytes,(unsigned long long)s.cycle);
}
