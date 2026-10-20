#include "Vbonsai2_local_stream_sim.h"
#include "verilated.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

static void check(bool yes,const char* message){if(!yes)throw std::runtime_error(message);}
struct Job {bool active=false,write=false;unsigned region=0,offset=0,bytes=0,sent=0,received=0;uint32_t tag=0;int malformed=-1;bool holding_write=false;};
struct Bench {
    Vbonsai2_local_stream_sim d;
    std::array<std::vector<uint32_t>,2> shadow{std::vector<uint32_t>(98304/4),std::vector<uint32_t>(65536/4)};
    std::array<Job,2> jobs{};
    uint64_t cycles=0,reads=0,writes=0,commits=0,read_beats=0,write_beats=0;
    std::array<bool,2> held_read{};std::array<std::array<uint32_t,4>,2> held_payload{};std::array<bool,2> held_last{};
    unsigned completed=0,aborted=0,cleared=0;uint32_t rng=0x6d2093f1,tag=0;bool stalled=false,pause_reads=false,pause_writes=false;
    uint32_t random(){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;}
    uint32_t pattern(unsigned c,unsigned beat,unsigned word){return 0xa7310000u^(jobs[c].tag*0x10203u)^(beat*16+word*4)^(c<<29);}
    static void field(uint64_t&v,unsigned c,unsigned width,uint64_t x){const uint64_t mask=((uint64_t(1)<<width)-1)<<(c*width);v=(v&~mask)|((x<<(c*width))&mask);}
    void tick(){
        d.clk=0;d.stream_wvalid=0;d.stream_rready=0;d.stream_wlast=0;
        for(unsigned c=0;c<2;++c)if(jobs[c].active){auto&j=jobs[c];
            if(j.write&&j.sent<j.bytes/16&&(j.holding_write||(!pause_writes&&(!stalled||random()%4)))){
                j.holding_write=true;d.stream_wvalid|=1u<<c;bool last=j.sent+1==j.bytes/16;if(int(j.sent)==j.malformed)last=!last;if(last)d.stream_wlast|=1u<<c;
                for(unsigned w=0;w<4;++w)d.stream_wdata[c*4+w]=pattern(c,j.sent,w);
            }
            if(!j.write&&!pause_reads&&(!stalled||random()%3))d.stream_rready|=1u<<c;
        }
        d.eval();
        for(unsigned region=0;region<2;++region)if(d.physical_valid&(1u<<region)){
            const unsigned offset=(d.physical_offset>>(17*region))&0x1ffff;
            check(offset%16==0&&offset+16<=shadow[region].size()*4,"physical commit bounds");
            for(unsigned w=0;w<4;++w)shadow[region][offset/4+w]=d.physical_data[region*4+w];++commits;
        }
        if(d.rst_n&&!d.clear){
            reads+=bool(d.read_issue&1)+bool(d.read_issue&2);writes+=bool(d.write_issue&1)+bool(d.write_issue&2);
            for(unsigned c=0;c<2;++c){auto&j=jobs[c];
                if(held_read[c]&&!(d.stream_abort&(1u<<c))){check(d.stream_rvalid&(1u<<c),"held read valid withdrawn");check(bool(d.stream_rlast&(1u<<c))==held_last[c],"held read last changed");for(unsigned w=0;w<4;++w)check(d.stream_rdata[c*4+w]==held_payload[c][w],"held read payload changed");}
                held_read[c]=(d.stream_rvalid&(1u<<c))&&!(d.stream_rready&(1u<<c));held_last[c]=d.stream_rlast&(1u<<c);for(unsigned w=0;w<4;++w)held_payload[c][w]=d.stream_rdata[c*4+w];
                if((d.stream_wvalid&d.stream_wready)&(1u<<c)){check(j.active&&j.write,"unexpected write acceptance");++j.sent;++write_beats;j.holding_write=false;}
                if((d.stream_rvalid&d.stream_rready)&(1u<<c)){
                    check(j.active&&!j.write&&j.received<j.bytes/16,"unexpected read output");
                    check(bool(d.stream_rlast&(1u<<c))==(j.received+1==j.bytes/16),"read frame");
                    for(unsigned w=0;w<4;++w)check(d.stream_rdata[c*4+w]==shadow[j.region][j.offset/4+j.received*4+w],"read payload");
                    ++j.received;++read_beats;
                }
            }
        }else {held_read={};check(!d.stream_cfg_ready&&!d.stream_wready&&!d.stream_rvalid&&!d.stream_done_valid,"stream handshake during clear/reset");}
        d.clk=1;d.eval();d.clk=0;d.eval();++cycles;
    }
    Bench(){d.rst_n=0;d.clear=0;d.req_valid=0;d.rsp_ready=0;d.native_q8_owner=0;d.q8_rd_req_valid=0;d.q8_rd_rsp_ready=0;d.stream_cfg_valid=0;d.stream_abort=0;d.stream_done_ready=0;tick();tick();d.rst_n=1;tick();}
    std::array<uint32_t,4> raw(bool write,unsigned region,unsigned offset,const uint32_t*data=nullptr){
        d.req_control=(uint64_t(write)<<60)|(uint64_t(region)<<58)|(uint64_t(offset)<<32)|(++tag);for(unsigned i=0;i<9;++i)d.req_data[i]=write&&i<4?data[i]:0;
        d.req_valid=1;for(unsigned n=0;;++n){check(n<200,"raw admission timeout");d.eval();bool fire=d.req_ready;tick();if(fire)break;}d.req_valid=0;
        for(unsigned n=0;!d.rsp_valid;++n){check(n<200,"raw response timeout");tick();}check(d.rsp_status==0&&d.rsp_tag==tag,"raw response identity");
        std::array<uint32_t,4> result{};for(unsigned i=0;i<4;++i)result[i]=d.rsp_data[i];d.rsp_ready=1;tick();d.rsp_ready=0;tick();return result;
    }
    void initialize(){for(unsigned region=0;region<2;++region)for(unsigned off=0;off<shadow[region].size()*4;off+=16){std::array<uint32_t,4>x{};for(unsigned i=0;i<4;++i)x[i]=0xca710000^(region<<25)^(off+i);raw(true,region,off,x.data());}}
    void configure(unsigned c,bool write,unsigned region,unsigned offset,unsigned bytes){
        check(!(d.stream_busy&(1u<<c)),"configure busy client");Job j{};j.write=write;j.region=region;j.offset=offset;j.bytes=bytes;j.tag=++tag;jobs[c]=j;
        auto f=d.stream_cfg_offset;field(f,c,17,offset);d.stream_cfg_offset=f;f=d.stream_cfg_bytes;field(f,c,17,bytes);d.stream_cfg_bytes=f;
        f=d.stream_cfg_tag;field(f,c,32,j.tag);d.stream_cfg_tag=f;
        d.stream_cfg_region=(d.stream_cfg_region&~(3u<<(2*c)))|((region&3)<<(2*c));d.stream_cfg_write=(d.stream_cfg_write&~(1u<<c))|(unsigned(write)<<c);
    }
    void start(unsigned c,bool write,unsigned region,unsigned offset,unsigned bytes){
        configure(c,write,region,offset,bytes);d.stream_cfg_valid|=1u<<c;
        for(unsigned n=0;;++n){check(n<200,"stream admission timeout");d.eval();bool fire=d.stream_cfg_ready&(1u<<c);tick();if(fire)break;}
        d.stream_cfg_valid&=~(1u<<c);jobs[c].active=true;
        // Captured descriptors must survive arbitrary changes to live fields.
        auto f=d.stream_cfg_offset;field(f,c,17,131071);d.stream_cfg_offset=f;f=d.stream_cfg_bytes;field(f,c,17,131071);d.stream_cfg_bytes=f;f=d.stream_cfg_tag;field(f,c,32,~jobs[c].tag);d.stream_cfg_tag=f;
    }
    unsigned status(unsigned c){return (d.stream_done_status>>(c*8))&255;}
    void finish(unsigned c,unsigned expected=0){
        for(unsigned n=0;!(d.stream_done_valid&(1u<<c));++n){check(n<100000,"stream completion timeout");tick();}
        check(status(c)==expected,"completion status");check(uint32_t(d.stream_done_tag>>(c*32))==jobs[c].tag,"completion tag");
        unsigned bytes=(d.stream_done_bytes>>(c*17))&0x1ffff;
        if(expected==0){check(bytes==jobs[c].bytes,"completion extent");check((jobs[c].write?jobs[c].sent:jobs[c].received)*16==bytes,"stream extent");}
        if(jobs[c].write&&(expected==0||expected==10))for(unsigned b=0;b<jobs[c].sent;++b)for(unsigned w=0;w<4;++w)check(shadow[jobs[c].region][jobs[c].offset/4+b*4+w]==pattern(c,b,w),"write did not physically commit");
        for(unsigned n=0;n<5;++n){tick();check((d.stream_done_valid&(1u<<c))&&status(c)==expected,"completion not held");}
        d.stream_done_ready|=1u<<c;tick();d.stream_done_ready&=~(1u<<c);jobs[c].active=false;tick();++completed;
    }
    void verify(){for(unsigned region=0;region<2;++region)for(unsigned off=0;off<shadow[region].size()*4;off+=16){auto got=raw(false,region,off);for(unsigned w=0;w<4;++w)check(got[w]==shadow[region][off/4+w],"arena shadow/canary mismatch");}}
    void pair(bool a,bool b,unsigned ra,unsigned rb,unsigned bytes){start(0,a,ra,8192,bytes);start(1,b,rb,32768,bytes);finish(0);finish(1);}
};
int main(int argc,char**argv){
    Verilated::commandArgs(argc,argv);
    try{Bench b;b.initialize();
        for(bool stalls:{false,true}){b.stalled=stalls;
            for(unsigned region=0;region<2;++region)for(bool write:{false,true})for(unsigned bytes:{16u,32u,4096u,8192u}){b.start(0,write,region,region?65536-bytes:98304-bytes,bytes);b.finish(0);}
            for(bool a:{false,true})for(bool z:{false,true})for(unsigned other:{0u,1u})b.pair(a,z,0,other,4096);
        }
        b.stalled=false;
        for(unsigned region:{0u,1u,2u,3u}){auto r=b.reads,w=b.writes;b.start(0,false,region,0,0);b.finish(0,3);check(r==b.reads&&w==b.writes,"zero rejected span touched memory");}
        for(unsigned bit=0;bit<4;++bit){b.start(0,false,0,1u<<bit,16);b.finish(0,1);b.start(0,true,0,0,16+(1u<<bit));b.finish(0,1);}
        for(unsigned region=0;region<2;++region){b.start(0,false,region,region?65520:98288,32);b.finish(0,2);}
        b.start(0,false,2,0,16);b.finish(0,3);
        b.pause_writes=true;b.start(0,true,0,81920,4096);auto r=b.reads,w=b.writes;b.start(1,false,0,81920,4096);b.finish(1,11);check(r==b.reads&&w==b.writes,"conflicting span performed IO");b.pause_writes=false;b.finish(0);
        // Read/read overlap is safe and must route each return to its owner.
        b.start(0,false,0,81920,4096);b.start(1,false,0,81920,4096);b.finish(0);b.finish(1);
        for(bool write:{false,true})for(unsigned delay:{0u,1u,3u,12u,47u}){b.pause_reads=!write;b.start(0,write,0,81920,4096);for(unsigned n=0;n<delay;++n)b.tick();b.d.stream_abort=1;b.tick();b.d.stream_abort=0;b.pause_reads=false;b.finish(0,10);++b.aborted;}
        for(unsigned bad:{0u,7u,255u}){b.start(0,true,0,81920,4096);b.jobs[0].malformed=int(bad);b.finish(0,7);}
        for(unsigned delay:{0u,1u,3u,8u,40u}){b.start(0,true,0,81920,4096);b.start(1,false,0,86016,4096);for(unsigned n=0;n<delay;++n)b.tick();b.d.clear=1;b.tick();b.d.clear=0;b.jobs={};for(unsigned n=0;n<20;++n)b.tick();check(!b.d.stream_busy&&!b.d.stream_done_valid,"stale ownership after clear");++b.cleared;b.pair(false,true,0,0,256);}
        b.verify();
        for(bool write:{false,true}){auto begin=b.cycles,beats=write?b.write_beats:b.read_beats;b.start(0,write,0,0,98304);b.finish(0);std::printf("{\"kind\":\"throughput\",\"write\":%s,\"bytes\":98304,\"beats\":%llu,\"cycles_including_admission_and_hold\":%llu}\n",write?"true":"false",(unsigned long long)((write?b.write_beats:b.read_beats)-beats),(unsigned long long)(b.cycles-begin));}
        b.verify();std::printf("{\"status\":\"PASS\",\"completions\":%u,\"aborts\":%u,\"clears\":%u,\"native_reads\":%llu,\"native_writes\":%llu,\"physical_commits\":%llu,\"cycles\":%llu}\n",b.completed,b.aborted,b.cleared,(unsigned long long)b.reads,(unsigned long long)b.writes,(unsigned long long)b.commits,(unsigned long long)b.cycles);
    }catch(const std::exception&e){std::fprintf(stderr,"LOCAL STREAM FAIL: %s\n",e.what());return 1;}
}
