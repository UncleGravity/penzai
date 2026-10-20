#include "Vbonsai2_command_mailbox.h"
#include "verilated.h"
#include "Vbonsai2_command_mailbox___024root.h"
#include "../command/axi_lite.h"
#include <cstring>
#ifndef TEST_ADDR_W
#define TEST_ADDR_W 40
#endif
static_assert(TEST_ADDR_W==32||TEST_ADDR_W==40||TEST_ADDR_W==64,"unsupported plan test address width");
struct Sim {
    Vbonsai2_command_mailbox d;
    uint64_t cycle=0,base=0x1f80,address=0;unsigned remaining=0,received=0,bursts=0;
    unsigned starts=0,finished=0,delay=0,latency=40,tag=0,quarantine=0;
    uint32_t wanted_counts[13]={};uint64_t wanted_cycles[13]={};
    unsigned side_delay=0,side_tag=0,primary_index=0,side_index=0;
    unsigned fail_command=~0u,fail_beat=~0u,bad_last=~0u;
    unsigned overlapping=0,dual_ready=0,lease_after_primary=0;
    bool live=false,side_live=false,stall_ar=false,stall_r=false,hold_command=false,wrong_tag=false;
    bool hold_done=false,inject_unknown=false,unknown_sent=false;
    bool response_valid=false;unsigned response_word=0;
    std::vector<Command> plan,expected;
    std::vector<unsigned> latencies,statuses,completion_order;
    Sim(){d.rst_n=0;for(unsigned i=0;i<4;++i)tick();d.rst_n=1;tick();}
    bool choose_side()const{return side_live&&side_delay==0;}
    bool unknown()const{return inject_unknown&&!unknown_sent&&live&&side_live;}
    void prepare(){
        d.clk=0;d.eval();
        d.cfg_ready=!quarantine&&!hold_command&&(d.cfg_parallel?!side_live&&d.group_hold:!live&&!side_live);
        d.system_busy=live||side_live||quarantine;
        d.done_valid=!hold_done&&(unknown()||choose_side()||(live&&delay==0));
        const unsigned index=choose_side()?side_index:primary_index;
        d.done_tag=unknown()?0xdeadbeef:(choose_side()?side_tag:tag)+(wrong_tag?1:0);
        d.done_status=index<statuses.size()?statuses[index]:(index==fail_command?0x24:0);
        d.m_axi_plan_arready=!stall_ar&&!remaining&&!response_valid&&(cycle%5!=0);
        if(!response_valid&&remaining&&!stall_r&&cycle%7!=1){response_valid=true;response_word=unsigned((address-base)/4);}
        d.m_axi_plan_rvalid=response_valid;
        d.m_axi_plan_rlast=(remaining==1)^(received==bad_last);
        d.m_axi_plan_rresp=received==fail_beat?2:0;
        for(unsigned j=0;j<4;++j)d.m_axi_plan_rdata[j]=response_valid?plan.at((response_word+j)/32)[(response_word+j)%32]:0;
        d.eval();
    }
    void tick(){
        prepare();const bool ar=d.m_axi_plan_arvalid&&d.m_axi_plan_arready,r=d.m_axi_plan_rvalid&&d.m_axi_plan_rready;
        const bool start=d.cfg_valid&&d.cfg_ready,finish=d.done_valid&&d.done_ready,clear=d.system_clear;
        const bool parallel=d.cfg_parallel,side=choose_side(),bad=unknown();
        const unsigned new_tag=d.cfg_tag;
        const auto araddr=d.m_axi_plan_araddr;const unsigned beats=d.m_axi_plan_arlen+1;
        if(ar){require(d.m_axi_plan_arsize==4&&d.m_axi_plan_arburst==1,"plan read shape");require((araddr&4095)+beats*16<=4096,"plan burst crosses4K");require(!remaining,"multiple read bursts");}
        if(live&&side_live)++overlapping;
        if(live&&side_live&&delay==0&&side_delay==0)++dual_ready;
        if(!live&&d.group_hold)++lease_after_primary;
        if(side_live&&!clear)require(d.group_hold,"group lease dropped with DMA live");
        if(start){require(starts<expected.size(),"unexpected command issued");const auto&e=expected[starts];
            require(d.cfg_op==(e[0]&255)&&d.cfg_tag==e[1],"plan order/tag");
            require(d.cfg_tokens==(e[2]&15)&&d.cfg_columns==(e[2]>>16),"plan shape");
            for(unsigned j=0;j<8;++j)require(d.cfg_parameters[j]==e[10+j]&&d.cfg_addresses[j]==e[18+j],"dynamic substitution");
            if(parallel)require(d.group_hold&&(d.cfg_op==4||d.cfg_op==5)&&!side_live,"invalid parallel admission");
            else require(!live&&!side_live&&!d.group_hold,"sequential admission with owners");
        }
        auto *root=d.rootp;
        const bool metric_reset=!d.rst_n||d.system_clear||(root->bonsai2_command_mailbox__DOT__executor__DOT__start_valid&&root->bonsai2_command_mailbox__DOT__executor__DOT__start_ready);
        if(metric_reset){std::memset(wanted_counts,0,sizeof(wanted_counts));std::memset(wanted_cycles,0,sizeof(wanted_cycles));}
        else if(root->bonsai2_command_mailbox__DOT__executor__DOT__metric_retire){
            const auto op=root->bonsai2_command_mailbox__DOT__executor__DOT__metric_op;
            require(op<13,"metric op bound");++wanted_counts[op];wanted_cycles[op]+=root->bonsai2_command_mailbox__DOT__executor__DOT__metric_cycles+1;
        }
        d.clk=1;d.eval();
        if(root->bonsai2_command_mailbox__DOT__plan_done){
            for(unsigned op=0;op<13;++op){
                require(root->bonsai2_command_mailbox__DOT__executor__DOT__counts[op]==wanted_counts[op],"DONE preceded final metric count");
                require(root->bonsai2_command_mailbox__DOT__executor__DOT__active_cycles[op]==wanted_cycles[op],"DONE preceded final metric cycles");
            }
        }
        if(ar){address=araddr;remaining=beats;++bursts;}
        if(r){response_valid=false;address+=16;--remaining;++received;}
        if(quarantine)--quarantine;
        if(clear){live=side_live=false;quarantine=17;}
        else{
            if(live&&delay)--delay;
            if(side_live&&side_delay)--side_delay;
            if(finish){
                if(bad)unknown_sent=true;
                else{completion_order.push_back(side?side_index:primary_index);if(side)side_live=false;else live=false;++finished;}
            }
            if(start){
                const unsigned duration=starts<latencies.size()?latencies[starts]:latency;
                if(parallel){side_tag=new_tag;side_live=true;side_delay=duration;side_index=starts;}
                else{tag=new_tag;live=true;delay=duration;primary_index=starts;}
                ++starts;
            }
        }
        d.clk=0;d.eval();
        if(start&&!parallel&&expected[starts-1][27])require(d.group_hold,"lease not raised on GDN admission");
        ++cycle;
    }
};
static void configure(Sim&s,Lite<Sim>&b,unsigned position=19,unsigned tokens=1){
    require(b.write(0x40,uint32_t(s.base))==0&&b.write(0x44,uint32_t(s.base>>32))==0,"plan address setup");
    require(b.write(0x48,s.plan.size())==0&&b.write(0x4c,0x1234)==0,"plan count/tag setup");
    require(b.write(0x50,position)==0&&b.write(0x54,tokens)==0,"plan runtime setup");
    for(unsigned i=0;i<8;++i)require(b.write(0x58+i*4,i<tokens?77+i:0)==0,"plan IDs setup");
}
static uint64_t completed(Sim&s,Lite<Sim>&b,unsigned status,unsigned count,unsigned failed){
    b.wait([&]{return b.read(0x18)&4;},"plan completion",100000);
    require(b.read(0x20)==0x1234&&b.read(0x24)==status,"plan result status");
    require(b.read(0x30)==count&&b.read(0x34)==failed,"plan result index");
    const auto lo=b.read(0x28),hi=b.read(0x2c);require(lo||hi||status==0xb1,"plan cycle counter");
    for(unsigned i=0;i<60;++i)s.tick();require(b.read(0x28)==lo&&b.read(0x2c)==hi,"held result changed");
    require(b.write(0x1c,2)==0,"plan ack");b.wait([&]{return b.read(0x18)==1;},"plan reader drain");return uint64_t(hi)<<32|lo;
}
int main(int argc,char**argv){Verilated::commandArgs(argc,argv);unsigned cases=0;
    // All opcodes, dynamic substitutions, three4K boundaries, prefetch while
    // compute stalls, independent AXIL AW/W and held replies.
    for(unsigned tokens:{1u,8u}){Sim s;Lite<Sim>b{s};
        for(unsigned i=0;i<100;++i){auto r=command(i%13,i+1);r[26]=0;
            if(i%13==10){r[2]=2048u<<16|tokens;r[26]=1;}
            if(i%13==9){r[2]=256u<<16|tokens;r[26]=2;}
            if(i%13==11){r[2]=256u<<16|tokens;r[26]=3;}
            if(i%13==4)r[26]=4;if(i%13==5)r[26]=5;s.plan.push_back(r);
            auto e=r;e[26]=0;if(r[26]==1)for(unsigned t=0;t<8;++t)e[10+t]=t<tokens?77+t:0;
            if(r[26]==2)e[11]=19;if(r[26]==3)e[10]=19;if(r[26]==4)e[18]+=19*256;if(r[26]==5)e[18]+=19*1024;
            s.expected.push_back(e);
        }
        configure(s,b,19,tokens);require(b.write(0x1c,8,15,1,5)==0,"start plan");
        require(b.write(0x40,0)==2&&b.write(0x1c,1)==2&&b.write(0x1c,8)==2,"running plan ownership");
        completed(s,b,0,100,~0u);require(s.starts==100&&s.finished==100&&s.bursts>=4,"plan execution count");
        unsigned count=0;for(unsigned op=0;op<13;++op){count+=b.read(0x300+op*16);require(b.read(0x304+op*16)>0,"opcode cycles");}require(count==100,"opcode counts");++cases;
    }
    for(unsigned failure:{0u,1u,7u,31u}){Sim s;Lite<Sim>b{s};for(unsigned i=0;i<50;++i)s.plan.push_back(command(0,i+1));s.expected=s.plan;s.fail_command=failure;
        configure(s,b);require(b.write(0x1c,8)==0,"failure start");completed(s,b,0x24,failure,failure);require(s.starts==failure+1,"issued beyond failing command");++cases;
    }
    for(unsigned mode=0;mode<4;++mode){Sim s;Lite<Sim>b{s};s.plan={command(0,1),command(0,2),command(0,3)};s.expected=s.plan;
        if(mode==0)s.plan[1][31]=1;if(mode==1)s.plan[1][26]=6;if(mode==2)s.plan[1][26]=1;if(mode==3)s.wrong_tag=true;
        configure(s,b);require(b.write(0x1c,8)==0,"bad record start");completed(s,b,mode==0?0xa1:mode==3?0xb0:0xb3,mode==3?0:1,mode==3?0:1);++cases;
    }
    for(unsigned fault:{0u,3u,7u,8u,25u,255u}){Sim s;Lite<Sim>b{s};for(unsigned i=0;i<70;++i)s.plan.push_back(command(0,i+1));s.expected=s.plan;s.fail_beat=fault;
        configure(s,b);require(b.write(0x1c,8)==0,"read fault start");b.wait([&]{return b.read(0x18)&4;},"read fault completion");
        require(b.read(0x24)==0xb2&&b.read(0x30)==s.finished&&b.read(0x34)==fault/8,"read fault boundary");require(b.write(0x1c,2)==0,"read fault ack");++cases;
    }
    // Clear while AR is stalled, while R is stalled, during a running command,
    // and while completion is held. No new admission until both owners drain.
    for(unsigned phase=0;phase<4;++phase){Sim s;Lite<Sim>b{s};for(unsigned i=0;i<10;++i)s.plan.push_back(command(0,i+1));s.expected=s.plan;
        s.stall_ar=phase==0;s.stall_r=phase==1;s.latency=phase==2?10000:40;
        configure(s,b);require(b.write(0x1c,8)==0,"cancel start");
        if(phase==0)b.wait([&]{return s.d.m_axi_plan_arvalid;},"held AR");
        if(phase==1)b.wait([&]{return s.remaining!=0;},"stalled R");
        if(phase==2)b.wait([&]{return s.live;},"running command");
        if(phase==3)b.wait([&]{return b.read(0x18)&4;},"held plan result");
        require(b.write(0x1c,4)==0,"cancel plan");if(phase<2){for(unsigned i=0;i<30;++i)s.tick();require(b.read(0x18)!=1&&b.write(0x1c,8)==2,"canceled read ownership lost");}
        s.stall_ar=s.stall_r=false;b.wait([&]{return b.read(0x18)==1;},"canceled read drain");require(!s.remaining&&!s.response_valid,"AXI not drained");++cases;
    }
    for(unsigned mode=0;mode<8;++mode){Sim s;Lite<Sim>b{s};s.plan={command(0)};s.expected=s.plan;configure(s,b);
        if(mode==0)b.write(0x48,0);if(mode==1)b.write(0x48,262145);if(mode==2)b.write(0x40,1);if(mode==3){if(TEST_ADDR_W<64)b.write(0x44,uint32_t(uint64_t(1)<<(TEST_ADDR_W-32)));else{b.write(0x40,0xffffff80);b.write(0x44,0xffffffff);b.write(0x48,2);}}
        if(mode==4)b.write(0x50,512);if(mode==5)b.write(0x54,0);if(mode==6)b.write(0x54,17);if(mode==7){b.write(0x50,511);b.write(0x54,8);}
        require(b.write(0x1c,8)==0,"invalid plan descriptor accepted for check");completed(s,b,0xb1,0,0);require(!s.starts&&!s.bursts,"bad descriptor caused work");++cases;
    }
    // The lease spans early GDN completion, the gaps between sequential DMA
    // followers, and every accepted-child drain. No second DMA may overlap.
    for(unsigned followers:{1u,2u})for(unsigned gdn_latency:{0u,30u,500u})for(unsigned dma_latency:{0u,80u}){
        Sim s;Lite<Sim>b{s};s.plan={command(0,1),command(7,2)};s.plan[1][27]=followers;
        s.latencies={3,gdn_latency};
        for(unsigned i=0;i<followers;++i){s.plan.push_back(command(4+i,3+i));s.latencies.push_back(dma_latency);}
        s.plan.push_back(command(12,9));s.latencies.push_back(3);s.expected=s.plan;
        configure(s,b);require(b.read(0x38)==1&&b.read(0x3c)==3,"plan ABI/capabilities");
        require(b.write(0x1c,8)==0,"overlap success start");completed(s,b,0,s.plan.size(),~0u);
        require(s.starts==s.plan.size()&&s.finished==s.starts&&!s.d.group_hold,"overlap completion ownership");
        if(gdn_latency==500)require(s.overlapping>0,"no GDN/DMA overlap measured");
        if(gdn_latency==0)require(s.lease_after_primary>0,"early GDN lease not exercised");
        require(b.read(0x370)==1&&b.read(0x340)==1&&b.read(0x350)==followers-1,"overlap opcode counts");++cases;
    }
    {Sim s;Lite<Sim>b{s};s.plan={command(7,1),command(4,2),command(5,3)};s.plan[0][27]=2;s.expected=s.plan;s.latencies={10000,1,1};
        configure(s,b);require(b.write(0x1c,8)==0,"out-of-order prefix start");
        b.wait([&]{return s.finished==2;},"both DMA followers finish before GDN");
        require(b.read(0x30)==0&&s.d.group_hold&&s.live,"prefix advanced across unfinished GDN");
        require(b.read(0x340)==1&&b.read(0x350)==1&&b.read(0x370)==0,"completed child counts");
        s.delay=0;completed(s,b,0,3,~0u);++cases;
    }
    // Both completions ready together: side priority, then GDN next cycle.
    {Sim s;Lite<Sim>b{s};s.plan={command(7,1),command(4,2)};s.plan[0][27]=1;s.expected=s.plan;s.latency=10000;
        configure(s,b);require(b.write(0x1c,8)==0,"dual completion start");b.wait([&]{return s.starts==2;},"dual owners");
        s.delay=s.side_delay=0;s.hold_done=true;for(unsigned i=0;i<100;++i)s.tick();require(s.d.group_hold,"held dual lease");
        s.hold_done=false;const auto wall=completed(s,b,0,2,~0u);require(s.dual_ready>=100&&s.completion_order==std::vector<unsigned>({1,0}),"dual completion ordering");
        require(uint64_t(b.read(0x374))+b.read(0x344)>wall,"overlapped child cycles should exceed wall cycles");++cases;
    }
    // Completion order must not choose the failed record. Every accepted child
    // drains even after a younger failure, and successful prefix is exact.
    for(unsigned mode=0;mode<6;++mode){Sim s;Lite<Sim>b{s};
        s.plan={command(7,1),command(4,2),command(5,3),command(0,4)};s.plan[0][27]=2;s.expected=s.plan;s.latency=10000;s.statuses={0,0,0,0};
        configure(s,b);require(b.write(0x1c,8)==0,"overlap failure start");b.wait([&]{return s.starts==2;},"failure dual owners");
        unsigned failed=0,status=0x26,prefix=0,issued=2;
        if(mode==0){s.statuses[0]=0x26;s.delay=1;s.side_delay=80;}
        if(mode==1){s.statuses[0]=0x26;s.statuses[1]=0x24;s.delay=80;s.side_delay=1;}
        if(mode==2){s.statuses[1]=0x24;s.delay=80;s.side_delay=1;failed=prefix=1;status=0x24;}
        if(mode==3){s.statuses[1]=0x24;s.delay=1;s.side_delay=80;failed=prefix=1;status=0x24;}
        if(mode>=4){
            s.side_delay=0;b.wait([&]{return s.starts==3;},"second DMA owner");issued=3;
            if(mode==4){s.statuses[2]=0x25;s.delay=1;s.side_delay=80;failed=prefix=2;status=0x25;}
            else{s.statuses[0]=0x26;s.delay=80;s.side_delay=1;}
        }
        completed(s,b,status,prefix,failed);require(s.starts==issued&&s.finished==issued,"failed group did not drain exact owners");
        require(b.read(0x370)+b.read(0x340)+b.read(0x350)==issued,"failed child omitted from counters");++cases;
    }
    // Backpressure on a follower keeps its immutable descriptor and the lease
    // even if GDN finishes. A failure arriving on that held issue edge wins.
    for(unsigned failure:{0u,0x26u}){Sim s;Lite<Sim>b{s};s.plan={command(7,1),command(4,2),command(5,3)};s.plan[0][27]=2;s.expected=s.plan;s.latency=10000;s.statuses={failure,0,0};
        configure(s,b);require(b.write(0x1c,8)==0,"held follower start");b.wait([&]{return s.starts==1;},"GDN admitted before backpressure");
        s.hold_command=true;b.wait([&]{return s.d.cfg_valid&&s.d.cfg_parallel;},"held follower issue");
        const auto held_tag=s.d.cfg_tag;for(unsigned i=0;i<40;++i){s.tick();require(s.d.cfg_valid&&s.d.cfg_parallel&&s.d.cfg_tag==held_tag&&s.d.group_hold,"held follower changed");}
        s.delay=0;
        if(failure){s.hold_command=false;completed(s,b,failure,0,0);require(s.starts==1,"issued follower on failing GDN edge");}
        else{b.wait([&]{return !s.live;},"GDN completes while follower held");require(s.d.group_hold,"lease dropped before held follower");s.hold_command=false;s.latency=1;completed(s,b,0,3,~0u);}
        ++cases;
    }
    // A bad second follower is rejected after a successful first DMA, while
    // the older GDN completion still controls the successful prefix.
    {Sim s;Lite<Sim>b{s};s.plan={command(7,1),command(4,2),command(5,3)};s.plan[0][27]=2;s.plan[2][31]=1;s.expected=s.plan;s.latencies={500,1,1};
        configure(s,b);require(b.write(0x1c,8)==0,"bad second follower start");completed(s,b,0xa1,2,2);require(s.starts==2&&s.finished==2,"bad second follower owners");++cases;
    }
    // A child error cannot publish plan completion while an accepted fetch
    // burst is stalled. Unblocking the read retires that last external owner.
    {Sim s;Lite<Sim>b{s};s.plan={command(7,1),command(4,2),command(5,3)};s.plan[0][27]=2;
        for(unsigned i=0;i<20;++i)s.plan.push_back(command(0,4+i));s.expected=s.plan;s.latency=10000;s.statuses={0,0x24};
        configure(s,b);require(b.write(0x1c,8)==0,"fault read-drain start");b.wait([&]{return s.starts==2;},"fault read-drain dual owners");
        s.stall_r=true;s.delay=s.side_delay=0;for(unsigned i=0;i<100;++i)s.tick();require(s.finished==2&&s.remaining&&!(b.read(0x18)&4)&&s.d.group_hold,"fault escaped read drain");
        s.stall_r=false;completed(s,b,0x24,1,1);require(s.starts==2,"read-drain fault issued later record");++cases;
    }
    // Metadata is checked before admission, including the whole group extent.
    for(unsigned mode=0;mode<5;++mode){Sim s;Lite<Sim>b{s};s.plan={command(7,1),command(4,2),command(5,3)};s.plan[0][27]=2;
        if(mode==0)s.plan[0][27]=3;if(mode==1)s.plan[0]=command(0,1),s.plan[0][27]=1;
        if(mode==2)s.plan.resize(2);if(mode==3)s.plan.resize(1);if(mode==4)s.plan[0][27]=0x10000;
        s.expected=s.plan;configure(s,b);require(b.write(0x1c,8)==0,"invalid group metadata start");completed(s,b,0xb3,0,0);require(s.starts==0,"invalid group issued GDN");++cases;
    }
    // Invalid follower decoding waits for already accepted GDN work.
    for(unsigned mode=0;mode<5;++mode){Sim s;Lite<Sim>b{s};s.plan={command(7,1),command(4,2),command(5,3)};s.plan[0][27]=2;s.latency=300;
        if(mode==0)s.plan[1]=command(0,2);if(mode==1)s.plan[1][27]=1;if(mode==2)s.plan[1][31]=1;if(mode==3)s.plan[1][26]=6;if(mode==4)s.plan[1][1]=1;
        s.expected=s.plan;configure(s,b);require(b.write(0x1c,8)==0,"invalid follower start");completed(s,b,mode==2?0xa1:0xb3,1,1);
        require(s.starts==1&&s.finished==1,"invalid follower lost accepted GDN");++cases;
    }
    // Fetch failure in either follower while GDN is running; later failures
    // may not hide an earlier GDN arithmetic failure.
    for(unsigned follower:{1u,2u})for(unsigned gdn_status:{0u,0x26u}){Sim s;Lite<Sim>b{s};
        s.plan={command(7,1),command(4,2),command(5,3),command(0,4)};s.plan[0][27]=2;s.expected=s.plan;
        s.latencies={1000,1,1,1};s.statuses={gdn_status,0,0,0};s.fail_beat=follower*8+3;
        configure(s,b);require(b.write(0x1c,8)==0,"group fetch fault start");
        b.wait([&]{return b.read(0x18)&4;},"group fetch fault completion");
        require(s.starts>=1&&s.starts<=follower&&s.finished==s.starts,"group fetch fault owners");
        require(b.read(0x24)==(gdn_status?gdn_status:0xb2)&&b.read(0x34)==(gdn_status?0:follower),"fetch failure PC precedence");
        require(b.read(0x30)==(gdn_status?0:s.starts),"fetch failure prefix");require(b.write(0x1c,2)==0,"group fetch fault ack");++cases;
    }
    // CLEAR must cancel two live children and preserve external reader drain.
    for(unsigned mode=0;mode<3;++mode){Sim s;Lite<Sim>b{s};s.plan={command(7,1),command(4,2),command(5,3),command(0,4)};s.plan[0][27]=2;s.expected=s.plan;s.latency=10000;
        configure(s,b);require(b.write(0x1c,8)==0,"group cancel start");b.wait([&]{return s.starts==2;},"cancel dual owners");
        if(mode==1){s.delay=0;b.wait([&]{return !s.live;},"cancel after GDN completion");}
        if(mode==2){s.side_delay=0;b.wait([&]{return s.starts==3;},"cancel second DMA");}
        require(s.d.group_hold,"missing cancel lease");require(b.write(0x1c,4)==0,"clear overlapping plan");
        b.wait([&]{return b.read(0x18)==1;},"overlap cancel drain");require(!s.d.group_hold&&!s.live&&!s.side_live&&!s.remaining,"overlap clear retained ownership");++cases;
    }
    // A dual-owner unknown tag is quarantined; it cannot silently release a
    // guessed owner. The software timeout/CLEAR path is the escape hatch.
    {Sim s;Lite<Sim>b{s};s.plan={command(7,1),command(4,2),command(5,3)};s.plan[0][27]=2;s.expected=s.plan;s.latency=10000;s.inject_unknown=true;
        configure(s,b);require(b.write(0x1c,8)==0,"unknown dual tag start");b.wait([&]{return s.unknown_sent;},"unknown completion injected");
        for(unsigned i=0;i<100;++i)s.tick();require(s.starts==2&&s.live&&s.side_live&&s.d.group_hold&&!(b.read(0x18)&4),"unknown tag released owners");
        require(b.read(0x34)==0&&b.read(0x30)==0,"unknown dual tag failure boundary");
        require(b.write(0x1c,4)==0,"clear unknown tag quarantine");b.wait([&]{return b.read(0x18)==1;},"unknown tag clear drain");++cases;
    }
    // Unknown completion with only DMA remaining must retire/count that DMA,
    // while preserving the successfully completed older GDN prefix.
    {Sim s;Lite<Sim>b{s};s.plan={command(7,1),command(4,2)};s.plan[0][27]=1;s.expected=s.plan;s.latencies={0,10000};
        configure(s,b);require(b.write(0x1c,8)==0,"sole side mismatch start");b.wait([&]{return !s.live&&s.side_live;},"sole DMA owner");
        s.wrong_tag=true;s.side_delay=0;completed(s,b,0xb0,1,1);
        require(b.read(0x370)==1&&b.read(0x340)==1&&s.finished==2,"sole mismatched DMA metric missing");++cases;
    }
    // An unknown dual-owner event does not count either owner. Both later
    // tagged completions retire normally while the original fault is retained.
    {Sim s;Lite<Sim>b{s};s.plan={command(7,1),command(4,2)};s.plan[0][27]=1;s.expected=s.plan;s.latency=10000;s.inject_unknown=true;
        configure(s,b);require(b.write(0x1c,8)==0,"unknown then drain start");b.wait([&]{return s.unknown_sent;},"unknown dual event");
        require(b.read(0x370)==0&&b.read(0x340)==0&&s.live&&s.side_live,"unknown dual event counted guessed owner");
        s.delay=s.side_delay=0;completed(s,b,0xb0,0,0);
        require(b.read(0x370)==1&&b.read(0x340)==1&&s.finished==2,"tagged drain lost owner metrics");++cases;
    }

    // Registered validation and immediate owner events share one sampling edge.
    for(unsigned status:{0u,0x26u}){Sim s;Lite<Sim>b{s};s.plan={command(7,1),command(4,2)};s.plan[0][27]=1;s.plan[1][31]=1;s.expected=s.plan;s.latency=10000;s.statuses={status,0};
        configure(s,b);require(b.write(0x1c,8)==0,"validation completion start");
        b.wait([&]{return s.d.rootp->bonsai2_command_mailbox__DOT__executor__DOT__state==4&&s.d.rootp->bonsai2_command_mailbox__DOT__executor__DOT__record_pc==1;},"follower CHECK");
        s.delay=0;s.prepare();require(s.d.done_valid&&s.d.done_ready,"completion not aligned to CHECK");s.tick();
        require(s.d.rootp->bonsai2_command_mailbox__DOT__executor__DOT__decode_fault_q,"validation event not retained");
        require(s.d.rootp->bonsai2_command_mailbox__DOT__executor__DOT__completion_fault_q==bool(status),"completion event not retained");
        require(!s.d.cfg_valid&&s.starts==1,"bad validation issued");
        completed(s,b,status?status:0xa1,status?0:1,status?0:1);require(s.finished==1,"validation completion owner lost");++cases;
    }
    // CLEAR on the pending validation edge discards all event registers, then
    // drains the already accepted read before a fresh plan may start.
    {Sim s;Lite<Sim>b{s};s.plan={command(0,1),command(0,2)};s.plan[0][31]=1;s.expected=s.plan;
        configure(s,b);require(b.write(0x1c,8)==0,"pending validation clear start");
        b.wait([&]{return s.d.rootp->bonsai2_command_mailbox__DOT__executor__DOT__decode_fault_q;},"pending validation fault");
        s.d.clear=1;s.tick();s.d.clear=0;s.tick();
        require(!s.d.rootp->bonsai2_command_mailbox__DOT__executor__DOT__decode_fault_q&&!s.d.rootp->bonsai2_command_mailbox__DOT__executor__DOT__fetch_fault_q&&!s.d.rootp->bonsai2_command_mailbox__DOT__executor__DOT__completion_fault_q,"CLEAR retained fault candidates");
        b.wait([&]{return b.read(0x18)==1;},"pending validation clear drain");require(!s.starts&&!s.remaining,"pending validation clear caused work or lost reader");
        s.plan[0][31]=0;s.expected=s.plan;s.received=0;s.finished=s.starts=0;
        configure(s,b);require(b.write(0x1c,8)==0,"restart after pending validation clear");completed(s,b,0,2,~0u);++cases;
    }
    // Align an accepted error beat with CHECK. The current record is fully
    // prefetched; the error belongs to the following record. Decode must win
    // unless an older GDN completion fails on that same edge.
    for(unsigned status:{0u,0x26u}){Sim s;Lite<Sim>b{s};s.base=0x2000;s.plan={command(7,1),command(4,2),command(0,3),command(0,4)};s.plan[0][27]=1;s.plan[1][31]=1;s.expected=s.plan;s.latency=10000;s.statuses={status,0,0,0};
        configure(s,b);require(b.write(0x1c,8)==0,"triple event start");
        b.wait([&]{return s.received==16;},"prefetch two records");s.stall_r=true;
        b.wait([&]{return s.d.rootp->bonsai2_command_mailbox__DOT__executor__DOT__state==3&&s.d.rootp->bonsai2_command_mailbox__DOT__executor__DOT__record_pc==1;},"follower PATCH before error");
        s.fail_beat=16;s.stall_r=false;s.tick();
        require(s.d.rootp->bonsai2_command_mailbox__DOT__executor__DOT__state==4,"expected CHECK after PATCH");
        s.delay=0;s.prepare();require(s.d.rootp->bonsai2_command_mailbox__DOT__executor__DOT__fetch_event,"fetch error did not align with CHECK");
        s.tick();require(s.d.rootp->bonsai2_command_mailbox__DOT__executor__DOT__decode_fault_q&&s.d.rootp->bonsai2_command_mailbox__DOT__executor__DOT__fetch_fault_q,"simultaneous validation/fetch event lost");
        require(s.d.rootp->bonsai2_command_mailbox__DOT__executor__DOT__completion_fault_q==bool(status),"triple completion not sampled");
        completed(s,b,status?status:0xa1,status?0:1,status?0:1);require(s.starts==1&&s.finished==1,"triple event admitted invalid follower");++cases;
    }

    // A later fault at the same PC cannot overwrite the earlier protocol
    // failure, even while both tagged owners are retained for drain.
    {Sim s;Lite<Sim>b{s};s.plan={command(7,1),command(4,2)};s.plan[0][27]=1;s.expected=s.plan;s.latency=10000;s.inject_unknown=true;s.statuses={0,0};
        configure(s,b);require(b.write(0x1c,8)==0,"same-PC chronology start");b.wait([&]{return s.unknown_sent;},"same-PC first protocol fault");
        for(unsigned i=0;i<3;++i)s.tick();require(s.d.rootp->bonsai2_command_mailbox__DOT__plan_status==0xb0&&s.d.rootp->bonsai2_command_mailbox__DOT__plan_failed==0,"protocol fault not published");
        s.statuses[0]=0x26;s.delay=1;s.side_delay=0;completed(s,b,0xb0,0,0);require(s.finished==2&&b.read(0x370)==1&&b.read(0x340)==1,"same-PC drain metrics");++cases;
    }

    // Two attributed completions on adjacent clocks must consume/refill the
    // single metric slot. Exercise both orders and every success/fault pairing.
    for(unsigned order=0;order<2;++order)for(unsigned failures=0;failures<4;++failures){
        Sim s;Lite<Sim>b{s};s.plan={command(7,1),command(4,2)};s.plan[0][27]=1;s.expected=s.plan;s.latency=10000;
        s.statuses={failures&1?0x24u:0u,failures&2?0x25u:0u};configure(s,b);require(b.write(0x1c,8)==0,"adjacent metric start");
        b.wait([&]{return s.starts==2;},"adjacent metric owners");s.delay=order?1:0;s.side_delay=order?0:1;
        s.tick();require(s.finished==1,"first adjacent completion missing");s.tick();require(s.finished==2,"second adjacent completion missing");
        const unsigned status=failures&1?0x24:failures&2?0x25:0;
        completed(s,b,status,failures&1?0:failures&2?1:2,failures&1?0:failures&2?1:~0u);
        require(b.read(0x370)==1&&b.read(0x340)==1,"adjacent metric tuple dropped");++cases;
    }
    // CLEAR between acceptance and deferred publication discards the slot;
    // unreset private tuple payload must not leak into a later idle cycle.
    for(unsigned order=0;order<2;++order){
        Sim s;Lite<Sim>b{s};s.plan={command(7,1),command(4,2)};s.plan[0][27]=1;s.expected=s.plan;s.latency=10000;
        configure(s,b);require(b.write(0x1c,8)==0,"pending metric clear start");b.wait([&]{return s.starts==2;},"pending metric owners");
        s.delay=order?10000:0;s.side_delay=order?0:10000;s.tick();require(s.finished==1,"pending metric not accepted");
        s.d.clear=1;s.tick();s.d.clear=0;for(unsigned j=0;j<30;++j)s.tick();
        for(unsigned op=0;op<13;++op)require(s.d.rootp->bonsai2_command_mailbox__DOT__executor__DOT__counts[op]==0&&s.d.rootp->bonsai2_command_mailbox__DOT__executor__DOT__active_cycles[op]==0,"cleared metric tuple leaked");++cases;
    }

    // Preserve the public descriptor and address boundaries at every supported
    // test width. These cases exercise the bus interface, not private registers.
    unsigned boundary_cases=0;
    for(unsigned position:{0u,1u,255u,256u,503u,504u,510u,511u})for(unsigned tokens:{1u,8u}){
        if(position+tokens>512)continue;
        Sim s;Lite<Sim>b{s};
        for(unsigned patch=1;patch<=5;++patch){unsigned op=patch==1?10:patch==2?9:patch==3?11:patch;
            auto r=command(op,patch);r[26]=patch;if(patch<=3)r[2]=(r[2]&~255u)|tokens;s.plan.push_back(r);
            auto e=r;e[26]=0;
            if(patch==1)for(unsigned i=0;i<8;++i)e[10+i]=i<tokens?77+i:0;
            if(patch==2)e[11]=position;if(patch==3)e[10]=position;
            if(patch>=4){uint64_t a=(uint64_t(e[19])<<32|e[18])+(uint64_t(position)<<(patch==4?8:10));e[18]=uint32_t(a);e[19]=uint32_t(a>>32);}s.expected.push_back(e);
        }
        configure(s,b,position,tokens);require(b.write(0x1c,8)==0,"boundary position start");completed(s,b,0,5,~0u);++boundary_cases;
    }
    for(unsigned position:{512u,513u,0xffffffffu}){Sim s;Lite<Sim>b{s};s.plan={command(0)};s.expected=s.plan;configure(s,b,position,1);require(b.write(0x1c,8)==0,"bad full-width position start");completed(s,b,0xb1,0,0);require(!s.starts&&!s.bursts,"truncated bad position admitted");++boundary_cases;}
    {Sim s;Lite<Sim>b{s};s.plan={command(0)};s.expected=s.plan;configure(s,b,511,2);require(b.write(0x1c,8)==0,"bad context end start");completed(s,b,0xb1,0,0);require(!s.starts&&!s.bursts,"context end truncation admitted");++boundary_cases;}
    for(unsigned count:{262145u,524288u,0x80040000u,0xffffffffu}){Sim s;Lite<Sim>b{s};s.plan={command(0)};s.expected=s.plan;configure(s,b);b.write(0x48,count);require(b.write(0x1c,8)==0,"bad full-width count start");completed(s,b,0xb1,0,0);require(!s.starts&&!s.bursts,"truncated bad count admitted");++boundary_cases;}
    for(unsigned patch:{4u,5u})for(unsigned position:{0u,1u,511u}){
        const uint64_t offset=uint64_t(position)<<(patch==4?8:10);
        // ADDR_W=64 retains the existing modulo-64 patch arithmetic. Narrower
        // interfaces reject original high bits as well as the offset carry.
        const uint64_t limit=TEST_ADDR_W==64?0:uint64_t(1)<<TEST_ADDR_W;
        std::vector<uint64_t> addresses={0,0x1000,0xffffffffULL-offset,0xfffffff0ULL-offset,UINT64_MAX-offset,UINT64_MAX};
        if(TEST_ADDR_W<64){addresses.push_back(limit-1-offset);addresses.push_back(limit-offset);addresses.push_back(limit);addresses.push_back(limit|0x1000);}
        for(uint64_t address:addresses){Sim s;Lite<Sim>b{s};auto r=command(patch,1);r[26]=patch;r[18]=uint32_t(address);r[19]=uint32_t(address>>32);s.plan={r};
            const uint64_t sum=address+offset;const bool bad=TEST_ADDR_W<64&&(address>=limit||sum>=limit);
            auto e=r;e[26]=0;e[18]=uint32_t(sum);e[19]=uint32_t(sum>>32);s.expected={e};
            configure(s,b,position,1);require(b.write(0x1c,8)==0,"boundary address patch start");completed(s,b,bad?0xb3:0,bad?0:1,bad?0:~0u);require(s.starts==unsigned(!bad),"address boundary issued invalid command");++boundary_cases;
        }
    }
    // A group at the upper record boundary checks all 19-bit PCs and the
    // success sentinel through public commands, without injecting internal state.
    if(TEST_ADDR_W==40){for(unsigned group_fault:{0u,0x24u}){
        Sim s;Lite<Sim>b{s};s.base=0x2000;s.latency=0;const unsigned count=262144;
        s.plan.reserve(count);for(unsigned i=0;i<count-3;++i)s.plan.push_back(command(0,i+1));
        auto g=command(7,count-2);g[27]=2;s.plan.push_back(g);s.plan.push_back(command(4,count-1));s.plan.push_back(command(5,count));s.expected=s.plan;
        if(group_fault)s.fail_command=count-1;
        configure(s,b,511,1);require(b.write(0x1c,8)==0,"maximum plan count start");
        b.wait([&]{return b.read(0x18)&4;},"maximum plan completion",20000000);
        completed(s,b,group_fault,group_fault?count-1:count,group_fault?count-1:~0u);
        require(s.starts==count&&s.finished==count,"maximum plan command count");
        require(b.read(0x300)==count-3&&b.read(0x370)==1&&b.read(0x340)==1&&b.read(0x350)==1,"maximum plan metrics");++boundary_cases;
    }}
    std::printf("PASS bounded widths ADDR_W=%u boundary_cases=%u original_cases=%u\n",TEST_ADDR_W,boundary_cases,cases);
    std::printf("PASS resident plan: %u success/fault/cancel cases; finite substitutions,4K bursts,held results,owner drain,bounded GDN/DMA overlap\n",cases);
}
