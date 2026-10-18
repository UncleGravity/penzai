#include "Vbonsai2_gdn_service_sim.h"
#include "verilated.h"
#include "../fixture.h"
struct Bench{
    Vbonsai2_gdn_service_sim d;
    std::array<std::vector<uint32_t>,2> shadow={std::vector<uint32_t>(98304/4),std::vector<uint32_t>(65536/4)};
    uint64_t cycles=0,host_transfers=0,service_requests=0,physical_writes=0,commands=0;
    uint64_t launch_cycle=0,execution_cycles=0,max_execution_cycles=0;
    uint32_t rng=0x567a9821,host_tag=1;bool active=false,held=false;
    uint64_t held_control=0;std::array<uint32_t,9> held_data{};
    Config cfg;Tile expected;Packed packed{};unsigned issued=0,committed=0;
    uint32_t random(){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;}
    static uint32_t packed_word(const Packed&p,unsigned i){return uint32_t(p[i*4])|uint32_t(p[i*4+1])<<8|uint32_t(p[i*4+2])<<16|uint32_t(p[i*4+3])<<24;}
    void tick(){
        d.clk=0;d.allow_mem_request=random()%4!=0;d.allow_mem_response=random()%3!=0;d.eval();
        if(d.rst_n && !d.clear){
            if(held){check(d.mem_req_valid && d.mem_req_control==held_control,"held service request changed");for(unsigned i=0;i<9;++i)check(d.mem_req_data[i]==held_data[i],"held request payload changed");}
            if(active)check(!d.host_req_ready,"host stole service ownership");
        }
        held=d.mem_req_valid && !d.mem_req_ready;held_control=d.mem_req_control;for(unsigned i=0;i<9;++i)held_data[i]=d.mem_req_data[i];
        if(d.mem_req_valid && d.mem_req_ready){
            check(active,"service request without command");auto control=d.mem_req_control;bool write=(control>>60)&1;unsigned region=(control>>58)&3,offset=(control>>32)&0x1ffff;
            check(!(control>>61) && !((control>>49)&0x1ff) && uint32_t(control)==cfg.tag,"generated request grammar/tag");
            unsigned role=issued<2?2:issued<34?0:issued<66?1:issued<194?3:issued<322?3:4;
            unsigned index=issued<2?issued:issued<34?issued-2:issued<66?issued-34:issued<194?issued-66:issued<322?issued-194:issued-322;
            check(issued<324 && write==(issued>=194) && region==cfg.spans[role].region && offset==cfg.spans[role].offset+index*16,"service request sequence/extent");
            for(unsigned i=4;i<9;++i)check(d.mem_req_data[i]==0,"request high padding");
            for(unsigned i=0;i<4;++i){uint32_t value=write?(role==3?packed_word(packed,index*4+i):expected.answers[index*4+i]):0;check(d.mem_req_data[i]==value,"packed/attention write payload");}
            ++issued;++service_requests;
        }
        // RAM's registered write intent describes the physical commit on this
        // edge, including an edge on which clear is also asserted.
        if(d.native_commit){
            unsigned region=d.native_region;unsigned offset=(unsigned(d.native_row)*2+unsigned(d.native_wave))*16;
            check(offset+16<=shadow[region].size()*4 && d.native_mask==15,"native physical bounds/mask");
            if(active){bool allowed=false;for(unsigned role:{3u,4u}){auto s=cfg.spans[role];allowed|=region==s.region && offset>=s.offset && offset+16<=s.offset+s.bytes;}check(allowed,"native write corrupted source/canary");++committed;}
            for(unsigned i=0;i<4;++i)shadow[region][offset/4+i]=d.native_data[i];++physical_writes;
        }
        d.clk=1;d.eval();++cycles;d.clk=0;d.eval();if(!d.rst_n || d.clear)held=false;
    }
    Bench(){d.rst_n=0;d.clear=0;d.cfg_valid=0;d.done_ready=0;d.host_req_valid=0;d.host_rsp_ready=0;d.check_canaries=0;tick();tick();d.rst_n=1;tick();}
    std::array<uint32_t,4> host(bool write,unsigned region,unsigned offset,const uint32_t*words=nullptr){
        check(!active,"host called during service");uint32_t tag=++host_tag;
        d.host_req_control=(uint64_t(write)<<60)|(uint64_t(region)<<58)|(uint64_t(offset)<<32)|tag;
        for(unsigned i=0;i<9;++i)d.host_req_data[i]=write && i<4?words[i]:0;
        d.host_req_valid=1;d.host_rsp_ready=0;
        for(unsigned n=0;;++n){check(n<100,"host request timeout");d.eval();bool fire=d.host_req_ready;tick();if(fire)break;}d.host_req_valid=0;
        for(unsigned n=0;!d.host_rsp_valid;++n){check(n<100,"host response timeout");tick();}
        check(d.host_rsp_tag==tag && d.host_rsp_status==0,"host response");std::array<uint32_t,4> out{};for(unsigned i=0;i<4;++i)out[i]=d.host_rsp_data[i];for(unsigned i=4;i<9;++i)check(d.host_rsp_data[i]==0,"host response padding");
        for(unsigned hold=0;hold<3;++hold){tick();check(d.host_rsp_valid && d.host_rsp_tag==tag,"host response not held");for(unsigned i=0;i<4;++i)check(d.host_rsp_data[i]==out[i],"held host data changed");}
        d.host_rsp_ready=1;tick();d.host_rsp_ready=0;tick();++host_transfers;return out;
    }
    void initialize(){for(unsigned r=0;r<2;++r)for(unsigned offset=0;offset<shadow[r].size()*4;offset+=16){std::array<uint32_t,4> words{};for(unsigned i=0;i<4;++i)words[i]=0x6abc0000^(r<<24)^(offset+i);host(true,r,offset,words.data());}}
    void configure(const Config&c){
        cfg=c;d.cfg_tag=c.tag;d.cfg_decay=c.decay;d.cfg_beta=c.beta;
        d.cfg_q_region=c.spans[0].region;d.cfg_q_offset=c.spans[0].offset;d.cfg_k_region=c.spans[1].region;d.cfg_k_offset=c.spans[1].offset;
        d.cfg_values_region=c.spans[2].region;d.cfg_values_offset=c.spans[2].offset;d.cfg_state_region=c.spans[3].region;d.cfg_state_offset=c.spans[3].offset;
        d.cfg_attention_region=c.spans[4].region;d.cfg_attention_offset=c.spans[4].offset;
    }
    void load(unsigned role,const uint32_t*words){auto s=cfg.spans[role];for(unsigned i=0;i<s.bytes/4;i+=4)host(true,s.region,s.offset+i*4,words+i);}
    void state_input(const Tile&c,bool persistent){auto p=encode(c.state);auto s=cfg.spans[3];for(unsigned beat=0;beat<128;++beat){std::array<uint32_t,4> words{};for(unsigned i=0;i<4;++i)words[i]=packed_word(p,beat*4+i);if(persistent){for(unsigned i=0;i<4;++i)check(shadow[s.region][s.offset/4+beat*4+i]==words[i],"carried physical state differs from next input");}else host(true,s.region,s.offset+beat*16,words.data());}}
    void launch(Tile c,Config config,bool persistent=false){
        c=rounded(c);config.tag=c.tag;config.decay=c.decay;config.beta=c.beta;configure(config);expected=c;packed=encode(c.expected);
        load(0,c.q.data());load(1,c.k.data());load(2,c.values.data());state_input(c,persistent);issued=committed=0;
        check(d.cfg_ready,"service cfg not ready");launch_cycle=cycles;d.cfg_valid=1;tick();d.cfg_valid=0;active=true;
        // Live cfg mutation and host contention must not affect captured work.
        d.cfg_tag=~cfg.tag;d.cfg_decay=0x7fc00000;d.cfg_beta=0;d.cfg_q_offset=d.cfg_k_offset=d.cfg_state_offset=131071;
        d.host_req_valid=1;
    }
    void finish(){
        for(unsigned n=0;n<30000 && !d.done_valid;++n)tick();check(d.done_valid && d.done_status==0 && d.done_tag==cfg.tag,"service completion");
        check(issued==324 && committed==130,"service request/physical commit count");
        auto elapsed=cycles-launch_cycle;execution_cycles+=elapsed;max_execution_cycles=std::max(max_execution_cycles,elapsed);
        for(unsigned n=0;n<11;++n){tick();check(d.done_valid && d.done_status==0 && d.done_tag==cfg.tag,"held service completion changed");}
        d.host_req_valid=0;d.done_ready=1;tick();d.done_ready=0;active=false;tick();++commands;
        for(unsigned role:{3u,4u}){auto s=cfg.spans[role];for(unsigned beat=0;beat<s.bytes/16;++beat){auto data=host(false,s.region,s.offset+beat*16);for(unsigned i=0;i<4;++i){auto value=role==3?packed_word(packed,beat*4+i):expected.answers[beat*4+i];check(data[i]==value,"physical state/attention readback");}}}
    }
    void cancel(bool reset,unsigned request_count,bool during_math=false){
        for(unsigned n=0;;++n){check(n<30000,"cancel point timeout");if((during_math && issued==194 && n>4000) || (!during_math && issued>=request_count))break;tick();}
        d.host_req_valid=0;if(reset)d.rst_n=0;else d.clear=1;tick();d.rst_n=1;d.clear=0;active=false;auto r=service_requests,w=physical_writes;
        for(unsigned n=0;n<25;++n)tick();check(!d.busy && !d.done_valid && service_requests==r && physical_writes==w,"stale transfer after clear");
    }
    void canaries(){
        for(unsigned r=0;r<2;++r)for(unsigned offset=0;offset<shadow[r].size()*4;offset+=16){auto data=host(false,r,offset);for(unsigned i=0;i<4;++i)check(data[i]==shadow[r][offset/4+i],"full-arena shadow mismatch");}
        d.check_canaries=1;tick();d.check_canaries=0;
    }
};
int main(int argc,char**argv){
    try{
        check(argc==3,"usage: arena-test SYNTHETIC_VECTORS REAL_VECTORS");auto synthetic=read(argv[1]),real=read(argv[2]);check(real.size()==3072,"real vectors geometry");Bench b;b.initialize();
        for(unsigned i=0;i<16;++i){Config c;if(i%2)c.spans={{{1,0,512},{1,512,512},{1,1024,32},{0,96256,2048},{1,65504,32}}};b.launch(synthetic[i],c);b.finish();}
        for(bool reset:{false,true})for(unsigned point:{1u,66u,194u,195u,260u,324u}){b.launch(synthetic[1],Config{});b.cancel(reset,point);b.launch(synthetic[1],Config{});b.finish();}
        b.launch(synthetic[1],Config{});b.cancel(false,0,true);b.launch(synthetic[1],Config{});b.finish();
        unsigned actual=0;for(unsigned i=0;i<real.size();++i){if(!((i/768)&1))continue;unsigned token=(i%768)/3,group=i%3;Config c;c.spans[3].offset=4096+group*2048;b.launch(real[i],c,token!=0);b.finish();++actual;}
        b.canaries();std::printf("{\"status\":\"pass\",\"actual_persistent_tiles\":%u,\"actual_rows\":%u,\"commands\":%llu,\"cancellations\":13,\"service_requests\":%llu,\"host_transfers\":%llu,\"physical_commits\":%llu,\"cycles\":%llu,\"mean_execution_cycles\":%.3f,\"max_execution_cycles\":%llu,\"canaries\":\"all accessible raw bytes plus unused physical R/Query, Q8 and NewKV\"}\n",actual,actual*8,(unsigned long long)b.commands,(unsigned long long)b.service_requests,(unsigned long long)b.host_transfers,(unsigned long long)b.physical_writes,(unsigned long long)b.cycles,double(b.execution_cycles)/b.commands,(unsigned long long)b.max_execution_cycles);
    }catch(const std::exception&e){std::fprintf(stderr,"GDN ARENA FAIL: %s\n",e.what());return 1;}
}
