#include "Vbonsai2_gdn_service.h"
#include "verilated.h"
#include "fixture.h"
struct Bench{
    Vbonsai2_gdn_service d;
    std::array<std::vector<uint32_t>,2> memory={std::vector<uint32_t>(98304/4),std::vector<uint32_t>(65536/4)};
    uint64_t cycles=0,requests=0,writes=0,completions=0,cancellations=0,ready_cycle=0;
    uint64_t fault_request=0;unsigned fault=0;uint32_t rng=0x783a9b11;
    bool pending=false,held=false,done_held=false,stalled=true;
    uint64_t held_control=0;std::array<uint32_t,9> held_data{},response{};
    uint32_t response_tag=0,held_tag=0;unsigned response_status=0,held_status=0;
    Config cfg{};
    uint32_t random(){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;}
    void tick(){
        d.clk=0;d.mem_req_ready=!pending && (!stalled || random()%4!=0);
        d.mem_rsp_valid=pending && cycles>=ready_cycle;d.mem_rsp_tag=response_tag;d.mem_rsp_status=response_status;
        for(unsigned i=0;i<9;++i)d.mem_rsp_data[i]=response[i];d.eval();
        if(d.rst_n && !d.clear){
            if(held){check(d.mem_req_valid && d.mem_req_control==held_control,"held request control changed");for(unsigned i=0;i<9;++i)check(d.mem_req_data[i]==held_data[i],"held request data changed");}
            if(done_held)check(d.done_valid && d.done_tag==held_tag && d.done_status==held_status,"held completion changed");
            check(!(d.cfg_ready && d.busy),"ready while busy");check(!d.done_valid || (!pending && !d.mem_req_valid),"completion before owned response drained");
        }else check(!d.mem_req_valid && !d.mem_rsp_ready && !d.done_valid && !d.cfg_ready,"handshake during clear/reset");
        bool req=d.mem_req_valid && d.mem_req_ready,rsp=d.mem_rsp_valid && d.mem_rsp_ready;auto control=d.mem_req_control;
        std::array<uint32_t,9> data{};for(unsigned i=0;i<9;++i)data[i]=d.mem_req_data[i];
        held=d.mem_req_valid && !d.mem_req_ready;held_control=control;held_data=data;
        done_held=d.done_valid && !d.done_ready;held_tag=d.done_tag;held_status=d.done_status;
        d.clk=1;d.eval();
        if(!d.rst_n || d.clear){pending=held=done_held=false;}
        else{
            if(rsp)pending=false;
            if(req){
                check(!pending,"more than one request outstanding");++requests;
                unsigned region=(control>>58)&3,offset=(control>>32)&0x1ffff;bool write=(control>>60)&1;
                check(region<2 && !(control>>61) && !((control>>49)&0x1ff),"noncanonical raw request");check(offset%16==0 && offset+16<=memory[region].size()*4,"out of bounds request");check(uint32_t(control)==cfg.tag,"request used live cfg tag");
                for(unsigned i=4;i<9;++i)check(data[i]==0,"write padding");response.fill(0);response_tag=uint32_t(control);response_status=0;
                if(write){++writes;for(unsigned i=0;i<4;++i)memory[region][offset/4+i]=data[i];}
                else{for(auto x:data)check(x==0,"read data nonzero");for(unsigned i=0;i<4;++i)response[i]=memory[region][offset/4+i];}
                if(requests==fault_request){if(fault==1)response_status=2;if(fault==2)response_tag^=1;if(fault==3)response[8]=1;if(fault==4)response[0]=1;}
                ready_cycle=cycles+1+(stalled?random()%7:0);pending=true;
            }
        }
        ++cycles;d.clk=0;d.eval();
    }
    Bench(){d.rst_n=0;d.clear=0;d.cfg_valid=0;d.done_ready=0;tick();tick();d.rst_n=1;tick();}
    void configure(const Config&c){
        cfg=c;d.cfg_tag=c.tag;d.cfg_decay=c.decay;d.cfg_beta=c.beta;
        d.cfg_q_region=c.spans[0].region;d.cfg_q_offset=c.spans[0].offset;d.cfg_k_region=c.spans[1].region;d.cfg_k_offset=c.spans[1].offset;
        d.cfg_values_region=c.spans[2].region;d.cfg_values_offset=c.spans[2].offset;d.cfg_state_region=c.spans[3].region;d.cfg_state_offset=c.spans[3].offset;
        d.cfg_attention_region=c.spans[4].region;d.cfg_attention_offset=c.spans[4].offset;
    }
    void start(){
        check(d.cfg_ready,"not ready");d.cfg_valid=1;tick();d.cfg_valid=0;
        // Every live descriptor changes after the accepting edge.
        d.cfg_tag=~cfg.tag;d.cfg_decay=0x7fc00000;d.cfg_beta=0xbf800000;
        d.cfg_q_region=d.cfg_k_region=d.cfg_values_region=d.cfg_state_region=d.cfg_attention_region=3;
        d.cfg_q_offset=d.cfg_k_offset=d.cfg_values_offset=d.cfg_state_offset=d.cfg_attention_offset=131071;
    }
    unsigned finish(){
        for(unsigned n=0;n<30000 && !d.done_valid;++n)tick();check(d.done_valid,"command timeout");unsigned status=d.done_status;check(d.done_tag==cfg.tag,"completion tag");
        auto count=requests;d.cfg_valid=1;for(unsigned n=0;n<9;++n){tick();check(requests==count,"I/O while done held");}d.cfg_valid=0;d.done_ready=1;tick();d.done_ready=0;tick();check(d.cfg_ready && !d.busy,"completion release");++completions;return status;
    }
    void fill(){for(auto&r:memory)std::fill(r.begin(),r.end(),0x7fc051a7);}
    void write_words(Span s,const uint32_t*p,unsigned count){check(count*4==s.bytes,"fixture extent");std::copy_n(p,count,memory[s.region].data()+s.offset/4);}
    void write_packed(Span s,const Packed&p){for(unsigned i=0;i<512;++i)memory[s.region][s.offset/4+i]=uint32_t(p[i*4])|uint32_t(p[i*4+1])<<8|uint32_t(p[i*4+2])<<16|uint32_t(p[i*4+3])<<24;}
    void compare_packed(Span s,const Packed&p){for(unsigned i=0;i<512;++i){uint32_t expected=uint32_t(p[i*4])|uint32_t(p[i*4+1])<<8|uint32_t(p[i*4+2])<<16|uint32_t(p[i*4+3])<<24;check(memory[s.region][s.offset/4+i]==expected,"packed persistence mismatch");}}
    void populate(const Tile&c,bool preserve_state=false){write_words(cfg.spans[0],c.q.data(),128);write_words(cfg.spans[1],c.k.data(),128);write_words(cfg.spans[2],c.values.data(),8);auto p=encode(c.state);if(preserve_state)compare_packed(cfg.spans[3],p);else write_packed(cfg.spans[3],p);}
    void unchanged_outside(const std::array<std::vector<uint32_t>,2>&before){
        for(unsigned r=0;r<2;++r)for(unsigned i=0;i<memory[r].size();++i){bool allowed=false;for(unsigned role:{3u,4u}){auto s=cfg.spans[role];allowed|=r==s.region && i*4>=s.offset && i*4<s.offset+s.bytes;}if(!allowed)check(memory[r][i]==before[r][i],"source/canary changed");}
    }
    uint64_t positive(Tile c,Config config,bool reset_memory=true,bool persistent=false){
        c=rounded(c);config.tag=c.tag;config.decay=c.decay;config.beta=c.beta;configure(config);if(reset_memory)fill();populate(c,persistent);const auto before=memory;auto r=requests,w=writes,begin=cycles;
        start();check(finish()==0,"valid command failed");check(requests-r==324 && writes-w==130,"wrong transfer count");compare_packed(cfg.spans[3],encode(c.expected));
        for(unsigned row=0;row<8;++row)check(memory[cfg.spans[4].region][cfg.spans[4].offset/4+row]==c.answers[row],"F32 attention mismatch");unchanged_outside(before);return cycles-begin;
    }
    void reject(Config c,unsigned expected){configure(c);auto before=memory;auto r=requests;start();auto actual=finish();if(actual!=expected){std::fprintf(stderr,"descriptor expected=%u actual=%u\n",expected,actual);for(auto span:c.spans)std::fprintf(stderr,"region=%u offset=%u bytes=%u\n",span.region,span.offset,span.bytes);}check(actual==expected,"descriptor rejection status");check(requests==r && before==memory,"rejected descriptor performed I/O");}
    void runtime_failure(Tile c,unsigned expected,int corrupt_role=-1,unsigned word=0,uint32_t corruption=0){
        Config config;config.tag=c.tag;config.decay=c.decay;config.beta=c.beta;configure(config);fill();populate(c);if(corrupt_role>=0){auto s=cfg.spans[unsigned(corrupt_role)];memory[s.region][s.offset/4+word]=corruption;}auto before=memory;auto w=writes;start();check(finish()==expected,"runtime rejection status");check(writes==w && memory==before,"prepublication error wrote memory");
    }
};
int main(int argc,char**argv){
    try{
        if(argc!=2 && argc!=3)return 2;bool real=argc==3 && std::string(argv[2])=="--real";if(argc==3 && !real)return 2;
        const auto cases=read(argv[1]);Bench b;unsigned good=0,negative=0;uint64_t total=0,clean=0;
        if(real){
            check(cases.size()==3072,"real vector geometry");b.fill();
            for(unsigned i=0;i<cases.size();++i){unsigned section=i/768;if(!(section&1))continue;unsigned token=(i%768)/3,group=i%3;Config c;c.spans[3].offset=4096+group*2048;total+=b.positive(cases[i],c,false,token!=0);++good;}
        }else{
            b.stalled=false;clean=b.positive(cases[1],Config{});b.stalled=true;
            for(unsigned i=0;i<cases.size();++i){Config c;if(i%3==1){c.spans={{{1,0,512},{1,512,512},{1,1024,32},{0,96256,2048},{1,65504,32}}};}if(i%3==2){for(auto&s:c.spans){s.region=1;s.offset+=4096;}}total+=b.positive(cases[i],c);++good;}
            Config c;c.spans={{{0,0,512},{0,1024,512},{0,2048,32},{0,4096,2048},{0,8192,32}}};
            for(unsigned role=0;role<5;++role){for(unsigned bit=0;bit<4;++bit){auto x=c;x.spans[role].offset|=1u<<bit;b.reject(x,1);++negative;}auto x=c;x.spans[role].region=2;b.reject(x,3);++negative;x=c;x.spans[role].offset=131056;b.reject(x,2);++negative;}
            for(unsigned a=0;a<5;++a)for(unsigned z=a+1;z<5;++z){auto x=c;x.spans[z].offset=x.spans[a].offset+16;b.reject(x,3);++negative;}
            for(uint32_t value:{0xbf800000u,0x3f800001u,1u,0x7fc00000u}){auto x=c;x.decay=value;b.reject(x,4);++negative;x=c;x.beta=value;b.reject(x,4);++negative;}
            for(unsigned role:{0u,1u,2u})for(unsigned word:{0u,role==2?7u:127u}){b.runtime_failure(cases[1],4,int(role),word,0x7fc00000);++negative;}
            for(unsigned word:{0u,255u,511u}){b.runtime_failure(cases[1],9,3,word,0x7c007c00);++negative;}
            auto overflow=cases[1];overflow.values[7]=bits(1e6f);b.runtime_failure(overflow,9);++negative;
            // Owned response faults, including late physical writes. The fake
            // target commits writes before their acknowledgement, as real RAM
            // does; completion must wait for that acknowledgement to be drained.
            for(unsigned at:{1u,2u,3u,34u,35u,66u,67u,194u,195u,257u,322u,323u,324u})for(unsigned mode=1;mode<=3;++mode){
                auto x=rounded(cases[1]);Config config;config.tag=x.tag;config.decay=x.decay;config.beta=x.beta;b.configure(config);b.fill();b.populate(x);auto before=b.memory;auto w=b.writes,r=b.requests;
                b.fault_request=r+at;b.fault=mode;b.start();check(b.finish()==5,"memory fault status");check(b.requests-r==at,"memory error issued more work");check(b.writes-w==(at>194?at-194:0),"partial physical write count");b.unchanged_outside(before);if(at<=194)check(b.memory==before,"read error mutated memory");b.fault_request=0;++negative;
            }
            // Nonzero acknowledgements are invalid even with status/tag OK.
            b.configure(c);b.fill();b.populate(cases[1]);b.fault_request=b.requests+195;b.fault=4;b.start();check(b.finish()==5,"nonzero write ack accepted");b.fault_request=0;++negative;
            // Cancel loading, computing, encoding and a held/completed write;
            // the shared target response pipeline is cancelled on the same edge.
            for(unsigned delay:{0u,1u,40u,300u,1500u,3000u,6500u,8500u,10000u,15000u})for(bool reset:{false,true}){
                b.configure(c);b.fill();b.populate(cases[1]);b.start();for(unsigned n=0;n<delay;++n)b.tick();b.d.cfg_valid=0;if(reset)b.d.rst_n=0;else b.d.clear=1;b.tick();b.d.rst_n=1;b.d.clear=0;auto count=b.requests;
                for(unsigned n=0;n<20;++n)b.tick();check(!b.d.busy && !b.d.done_valid && b.requests==count && !b.pending,"stale work after cancellation");++b.cancellations;b.positive(cases[1],Config{});
            }
        }
        std::printf("{\"status\":\"pass\",\"real_sequences\":%s,\"positive_tiles\":%u,\"rows\":%u,\"negative_cases\":%u,\"cancellations\":%llu,\"completions\":%llu,\"clean_cycles_including_completion_hold\":%llu,\"mean_stalled_cycles\":%.3f,\"scratch_reads_per_tile\":194,\"scratch_writes_per_tile\":130,\"private_payload_bytes\":7168}\n",real?"true":"false",good,good*8,negative,(unsigned long long)b.cancellations,(unsigned long long)b.completions,(unsigned long long)clean,double(total)/good);
    }catch(const std::exception&e){std::fprintf(stderr,"GDN SERVICE FAIL: %s\n",e.what());return 1;}
}
