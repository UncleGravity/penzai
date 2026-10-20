#include "Vbonsai2_command_mailbox.h"
#include "verilated.h"
#include "axi_lite.h"
#include <cstring>
struct Sim {
    Vbonsai2_command_mailbox d;uint64_t cycle=0;unsigned starts=0,clears=0,delay=0,latency=8,quarantine=0;
    bool live=false,hold=false;uint32_t active_tag=0;unsigned returned_status=0;bool bad_tag=false;
    Command expected{};bool check=false;
    Sim(){d.rst_n=0;for(unsigned i=0;i<4;++i)tick();d.rst_n=1;tick();}
    void prepare(){d.clk=0;d.cfg_ready=!live&&!hold&&!quarantine;d.system_busy=live||quarantine;d.done_valid=live&&delay==0;d.done_tag=active_tag+(bad_tag?1:0);d.done_status=returned_status;d.eval();}
    void tick(){prepare();const bool start=d.cfg_valid&&d.cfg_ready,finish=d.done_valid&&d.done_ready,clear=d.system_clear;
        if(start&&check){require(d.cfg_op==(expected[0]&255)&&d.cfg_tag==expected[1]&&d.cfg_tokens==(expected[2]&15)&&d.cfg_columns==(expected[2]>>16)&&d.cfg_first_token==((expected[2]>>8)&7),"captured command header changed");
            require(d.cfg_source_region==((expected[4]>>17)&3)&&d.cfg_source_offset==(expected[4]&131071)&&d.cfg_destination_region==((expected[5]>>17)&3)&&d.cfg_destination_offset==(expected[5]&131071)&&d.cfg_aux_region==((expected[6]>>17)&3)&&d.cfg_aux_offset==(expected[6]&131071),"captured views changed");
            require(d.cfg_external_address==(uint64_t(expected[19])<<32|expected[18])&&d.cfg_byte_count==(expected[3]&131071)&&d.cfg_l2==bool(expected[0]&256),"captured address/flag changed");
            require(d.cfg_epsilon==((expected[0]&255)==0?expected[10]:0)&&d.cfg_output_stride==((expected[0]&255)==3?expected[10]:0),"captured typed parameter changed");
            require(d.cfg_first_block==((expected[0]&255)==2?(expected[10]&255):0),"captured Q8 block");
            for(unsigned role=0;role<6;++role){unsigned offset=0;for(unsigned bit=0;bit<17;++bit)offset|=((d.cfg_offsets[(role*17+bit)/32]>>((role*17+bit)%32))&1)<<bit;require(offset==(expected[4+role]&131071)&&((d.cfg_regions>>(2*role))&3)==((expected[4+role]>>17)&3),"captured six-view bundle");}
            for(unsigned p=0;p<8;++p)require(d.cfg_parameters[p]==expected[10+p]&&d.cfg_addresses[p]==expected[18+p],"captured parameter bundle");}
        d.clk=1;d.eval();if(quarantine)--quarantine;
        if(clear){live=false;quarantine=30;++clears;}else if(start){live=true;delay=latency;active_tag=d.cfg_tag;++starts;}else if(finish)live=false;else if(live&&delay)--delay;
        d.clk=0;d.eval();++cycle;
    }
};
int main(int argc,char **argv){Verilated::commandArgs(argc,argv);Sim s;Lite<Sim>b{s};unsigned cases=0;
    require(b.read(0)==0xb05a4200&&b.read(4)==0x10002&&b.read(8)==0x1c480857&&b.read(12)==0x57553fb3&&b.read(16)==2&&b.read(20)==8191,"experimental identity/layout");
    for(unsigned i=0;i<32;++i)require(b.read(0x100+4*i)==0&&b.read(0x200+4*i)==0,"reset record not zero");
    uint32_t value=0;for(unsigned strobe=0;strobe<16;++strobe){const uint32_t data=0xa5c37e19u^(strobe*0x01030507u);require(b.write(0x100,data,strobe,int(strobe%3)-1,5)==0,"strobe write");for(unsigned byte=0;byte<4;++byte)if(strobe>>byte&1)value=(value&~(255u<<(8*byte)))|(data&(255u<<(8*byte)));require(b.read(0x100,0,5)==value,"WSTRB byte merge");++cases;}
    for(unsigned address:{1u,0x102u,0x180u,0x280u,0xffcu}){require(b.write(address,1)==2,"bad write address accepted");b.read(address,2,3);++cases;}
    for(unsigned address:{0u,4u,0x18u,0x20u,0x200u})require(b.write(address,1)==2,"read-only register write");
    for(unsigned control:{0u,2u,3u,5u,6u,7u,16u,0xffffffffu}){require(b.write(0x1c,control)==2,"invalid control accepted");++cases;}
    for(unsigned strobe=1;strobe<15;++strobe){require(b.write(0x1c,4,strobe)==2,"partial control accepted");++cases;}
    require(b.write(0x1c,4,0)==0&&s.clears==0,"zero strobe acted");
    auto execute=[&](Command r,unsigned status=0){const unsigned before=s.starts;s.expected=r;s.check=status<0xa0;b.submit(r);b.finish(r[1],status);require(s.starts==before+(status<0xa0?1:0),"invalid record reached child or valid record missing");++cases;};
    for(unsigned op=0;op<13;++op){execute(command(op,0xc0000000+op));}
    // New opcodes retain the same immutable128-byte mailbox snapshot. Exhaust
    // every reserved bit, plus actual maximum positions/token IDs and widths.
    for(unsigned op=9;op<13;++op){auto base=command(op);std::vector<unsigned> unused{3,7,8,9,22,23,24,25,26,27,28,29,30,31};
        if(op!=10&&op!=11){unused.push_back(18);unused.push_back(19);}if(op!=11){unused.push_back(20);unused.push_back(21);}
        if(op!=9)unused.push_back(6);if(op==10)unused.push_back(4);
        for(unsigned w=10;w<18;++w)if((op==9&&w>=12)||(op==10&&w>=11)||(op==11&&w>=11)||op==12)unused.push_back(w);
        for(unsigned word:unused)for(unsigned bit=0;bit<32;++bit){auto x=base;x[word]|=1u<<bit;execute(x,0xa1);}
        for(unsigned word=4;word<10;++word)for(unsigned bit=19;bit<32;++bit){auto x=base;x[word]|=1u<<bit;execute(x,0xa1);}
        for(unsigned bit=8;bit<16;++bit){auto x=base;x[0]|=1u<<bit;execute(x,0xa1);}
        for(unsigned tokens:{0u,9u,255u}){auto x=base;x[2]=(x[2]&~255u)|tokens;execute(x,op==10&&tokens==0?0xa1:0xa3);}
    }
    for(unsigned op:{9u,11u}){auto x=command(op);unsigned pos=op==9?11:10;x[2]=(x[2]&~255u)|8;x[pos]=504;execute(x);x[pos]=505;execute(x,0xa3);x[pos]=0xffffffff;execute(x,0xa3);}
    for(unsigned heads:{0u,1u,3u,16u,0xffffffffu}){auto x=command(9);x[10]=heads;execute(x,0xa3);}
    {auto x=command(10);x[2]=2048u<<16|8;for(unsigned i=0;i<8;++i)x[10+i]=248319-i;execute(x);x[17]=248320;execute(x,0xa3);}
    for(unsigned count:{0u,4u,9u,16385u,65535u}){auto x=command(12);x[2]=count<<16|1;execute(x,0xa3);}
        Command l2=command(0);l2[0]|=256;l2[2]=256u<<16|8;l2[6]=0;l2[10]=0x2b8cbccc;execute(l2);
    Command packed=command(2);packed[2]=6144u<<16|7u<<8|1;packed[5]=view(3);execute(packed);
    auto slice=command(2);slice[2]=512u<<16|8;slice[10]=240;execute(slice);slice[10]=241;execute(slice,0xa3);slice[10]=256;execute(slice,0xa3);
    for(unsigned sub=0;sub<3;++sub){auto v=command(6);v[10]=sub;if(sub){v[2]=1;if(sub==1)v[6]=0;else {v[7]=view(0,1024);v[9]=view(0,1280);}}execute(v);}
    for(unsigned sub=0;sub<5;++sub){auto v=command(8);v[10]=sub;if(sub==2)v[6]=0;execute(v);}
    for(unsigned op:{6u,7u,8u}){auto base=command(op);for(unsigned word=11;word<32;++word)for(unsigned bit=0;bit<32;++bit){auto v=base;v[word]|=1u<<bit;execute(v,0xa1);}}
    {auto g=command(7);g[10]=15;execute(g);g[10]=16;execute(g,0xa3);g[10]=0xffffffff;execute(g,0xa3);}
    for(unsigned op:{6u,7u,8u}){for(unsigned role=4;role<10;++role)for(unsigned bit=19;bit<32;++bit){auto x=command(op);x[role]|=1u<<bit;execute(x,0xa1);}for(unsigned bit=8;bit<16;++bit){auto x=command(op);x[0]|=1u<<bit;execute(x,0xa1);}}
    for(unsigned op:{6u,8u}){auto v=command(op);v[10]=op==6?3:5;execute(v,0xa3);v=command(op);v[2]=op==6?(1537u<<16|1):(24580u<<16|1);execute(v,0xa3);}
    Command projected=command(3);projected[2]=6144u<<16|8;projected[4]=view(3);projected[10]=131056;projected[19]=255;execute(projected);
    // Row count is explicit in interface1.1. Legacy p1=0 is rejected rather
    // than silently meaning M16; p1 is captured with the other parameters.
    for(unsigned rows:{16u,32u,64u,256u,512u,4096u,16368u,16384u}){auto x=command(3);x[11]=rows;execute(x);}
    for(unsigned rows:{0u,1u,15u,17u,18u,20u,24u,16383u,16385u,16400u,65536u,0xffffffffu}){auto x=command(3);x[11]=rows;execute(x,0xa3);}
    for(unsigned bit=15;bit<32;++bit){auto x=command(3);x[11]|=1u<<bit;execute(x,0xa3);}
    // Mutate every bit of globally reserved words and every unused operand in
    // every opcode. This is based on the public finite schema, not child wires.
    for(unsigned op=0;op<6;++op){Command base=command(op);std::vector<unsigned>unused{7,8,9,12,13,14,15,16,17,20,21,22,23,24,25,26,27,28,29,30,31};
        if(op!=3)unused.push_back(11);
        if(op<4)unused.push_back(3);if(op!=0&&op!=2&&op!=3)unused.push_back(10);if(op<3){unused.push_back(18);unused.push_back(19);}if(op>=2)unused.push_back(6);if(op==4)unused.push_back(4);if(op==5)unused.push_back(5);if(op>=4)unused.push_back(2);
        for(unsigned word:unused)for(unsigned bit=0;bit<32;++bit){auto r=base;r[word]|=1u<<bit;execute(r,0xa1);}
        for(unsigned word=4;word<7;++word)for(unsigned bit=19;bit<32;++bit){auto r=base;r[word]|=1u<<bit;execute(r,0xa1);}
        for(unsigned bit=9;bit<16;++bit){auto r=base;r[0]|=1u<<bit;execute(r,0xa1);}
        if(op!=0){auto r=base;r[0]|=256;execute(r,0xa1);}
    }
    for(unsigned version:{0u,2u,0xffffu}){auto r=command(0);r[0]=version<<16;execute(r,0xa0);}
    for(unsigned op=13;op<256;++op){Command r{};r[0]=0x10000|op;r[1]=op;execute(r,0xa2);}
    for(unsigned op=0;op<4;++op){for(unsigned tokens:{0u,9u,15u,16u,128u,255u}){auto r=command(op);r[2]=(r[2]&~255u)|tokens;execute(r,0xa3);}for(unsigned columns:{0u,127u,4096u,65535u}){auto r=command(op);r[2]=(columns<<16)|(r[2]&65535);execute(r,0xa3);}}
    for(unsigned first:{8u,16u,255u}){auto r=command(2);r[2]|=first<<8;execute(r,0xa3);}auto r=command(2);r[2]=(2048u<<16)|(7u<<8)|2;execute(r,0xa3);
    for(unsigned word:{4u,5u}){auto x=command(0);x[word]=view(2);execute(x,0xa3);}r=command(3);r[10]=1u<<17;execute(r,0xa3);r=command(3);r[4]=view(2,16);execute(r,0xa3);
    for(unsigned op:{4u,5u})for(unsigned bytes:{0u,1u,15u,131072u,0x80000010u}){r=command(op);r[3]=bytes;execute(r,0xa3);}
    // Full descriptor is held before child acceptance; changing staging while
    // the child stalls cannot affect it. The B response itself is backpressured.
    r=command(11,0x12345678);r[19]=0x12;r[21]=0x34;s.expected=r;s.check=true;b.stage(r);const unsigned before=s.starts;
    require(b.write(0x1c,1,15,0,6,[&]{s.hold=true;})==0,"stalled submit");require(s.starts==before,"dispatch fell through submit");
    for(unsigned i=0;i<32;++i)require(b.write(0x100+4*i,~r[i])==0,"busy staging write");b.frozen(r);require(s.starts==before,"held config accepted");
    require(b.write(0x1c,1)==2&&b.write(0x1c,2)==2,"busy submit/ack accepted");s.hold=false;b.finish(r[1],0);require(s.starts==before+1,"stalled command missing");++cases;
    // Errors and wrong completion tags never impersonate successful completion.
    s.returned_status=0x24;execute(command(3),0x24);s.returned_status=0;s.bad_tag=true;
    s.expected=command(0);s.check=true;b.submit(s.expected);b.finish(s.expected[1],0xb0);s.bad_tag=false;++cases;
    // Cancel dispatch, active operation, and held completion. Admission remains
    // blocked during a child's explicit quarantine, including stale done input.
    for(unsigned phase=0;phase<3;++phase){r=command(0,0x4400+phase);s.expected=r;s.check=true;s.latency=phase==1?1000:8;b.stage(r);
        require(b.write(0x1c,1,15,0,0,phase==0?std::function<void()>([&]{s.hold=true;}):std::function<void()>())==0,"cancel submit");
        if(phase==2)b.wait([&]{return b.read(0x18)&4;},"held completion");require(b.write(0x1c,4)==0,"clear command");s.hold=false;
        require((b.read(0x18)&5)==0&&b.write(0x1c,1)==2,"clear quarantine admitted command");b.wait([&]{return b.read(0x18)&1;},"quarantine drain");require(!(b.read(0x18)&4),"canceled completion survived");s.latency=8;execute(command(0));++cases;}
    // Read and write responses own independent channels, including when the
    // addressed staging word changes while a read response is already held.
    require(b.write(0x100,0x31415926,15,0,4,[&]{require(b.read(0,0,5)==0xb05a4200,"read while B stalled");})==0,"concurrent read/write");
    s.d.s_axi_araddr=0x100;s.d.s_axi_arvalid=1;s.d.s_axi_rready=0;s.tick();s.d.s_axi_arvalid=0;
    require(s.d.s_axi_rvalid&&s.d.s_axi_rdata==0x31415926,"held read setup");require(b.write(0x100,0x27182818)==0,"write while R stalled");require(s.d.s_axi_rvalid&&s.d.s_axi_rdata==0x31415926,"held read resampled changed staging");s.d.s_axi_rready=1;s.tick();s.d.s_axi_rready=0;++cases;
    for(unsigned response=0;response<2;++response){
        if(response==0){s.d.s_axi_araddr=0;s.d.s_axi_arvalid=1;s.tick();s.d.s_axi_arvalid=0;require(s.d.s_axi_rvalid,"R reset setup");}
        else {s.d.s_axi_awaddr=0x100;s.d.s_axi_wdata=0x55;s.d.s_axi_wstrb=15;s.d.s_axi_awvalid=s.d.s_axi_wvalid=1;s.tick();s.d.s_axi_awvalid=s.d.s_axi_wvalid=0;s.tick();require(s.d.s_axi_bvalid,"B reset setup");}
        s.d.rst_n=0;s.tick();s.d.rst_n=1;s.tick();require(!s.d.s_axi_rvalid&&!s.d.s_axi_bvalid,"reset retained AXIL response");++cases;
    }
    // Incomplete independent write channels are canceled by reset, not paired
    // with unrelated traffic after reset.
    for(unsigned part=0;part<2;++part){s.d.s_axi_awaddr=0x100;s.d.s_axi_wdata=0xdeadbeef;s.d.s_axi_wstrb=15;s.d.s_axi_awvalid=part==0;s.d.s_axi_wvalid=part==1;s.tick();s.d.s_axi_awvalid=s.d.s_axi_wvalid=0;s.d.rst_n=0;s.tick();s.d.rst_n=1;s.tick();require(!s.d.s_axi_bvalid&&b.read(0x100)==0,"reset retained partial AXIL write");++cases;}
    std::printf("{\"status\":\"PASS\",\"cases\":%u,\"axi_lite_transactions\":%u,\"child_commands\":%u,\"clear_commands\":%u,\"cycles\":%llu}\n",cases,b.transactions,s.starts,s.clears,(unsigned long long)s.cycle);
}
