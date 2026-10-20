#include "Vbonsai2_memory.h"
#include "verilated.h"
#include <array>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

static void check(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
struct Bench {
    Vbonsai2_memory d;
    unsigned raw_count=0,checks=0,cycles=0;
    std::array<unsigned,2> cfg_count{},read_count{};
    uint32_t next_tag=100;
    const std::array<uint32_t,4> marker{0x12345678,0x87654321,0xabcdef01,0x10203040};
    void tick(){
        d.clk=0;d.eval();
        if(d.rst_n&&!d.clear){
            const bool raw=d.req_valid&&d.req_ready;
            const unsigned cfg=d.stream_cfg_valid&d.stream_cfg_ready;
            check(!(raw&&cfg),"raw and stream accepted on same edge");
            check(cfg!=3,"two stream descriptors accepted on same edge");
            raw_count+=raw;
            for(unsigned c=0;c<2;++c){cfg_count[c]+=bool(cfg&(1u<<c));
                if((d.stream_rvalid&d.stream_rready)&(1u<<c)){
                    check(d.stream_rlast&(1u<<c),"single-beat stream last missing");
                    for(unsigned w=0;w<4;++w)check(d.stream_rdata[c*4+w]==marker[w],"stream/raw ownership data mismatch");
                    ++read_count[c];
                }
            }
        }else check(!d.req_ready&&!d.rsp_valid&&!d.stream_cfg_ready&&!d.stream_rvalid&&!d.stream_done_valid,"handshake during reset/clear");
        d.clk=1;d.eval();d.clk=0;d.eval();++cycles;
    }
    Bench(){d.rst_n=0;d.clear=0;d.req_valid=0;d.rsp_ready=0;d.native_q8_owner=0;d.q8_rd_req_valid=0;d.q8_rd_rsp_ready=0;
        d.stream_cfg_valid=0;d.stream_cfg_write=0;d.stream_cfg_region=0;d.stream_cfg_offset=0;d.stream_cfg_bytes=0;d.stream_cfg_tag=0;
        d.stream_abort=0;d.stream_wvalid=0;d.stream_wlast=0;d.stream_rready=3;d.stream_done_ready=0;tick();tick();d.rst_n=1;tick();}
    uint32_t queue_raw(bool write=false,unsigned region=0){
        uint32_t tag=++next_tag;d.req_control=(uint64_t(write)<<60)|(uint64_t(region)<<58)|tag;
        for(unsigned w=0;w<9;++w)d.req_data[w]=write&&w<4?marker[w]:0;
        d.req_valid=1;d.eval();return tag;
    }
    void response(uint32_t tag,bool read=true){
        for(unsigned n=0;!d.rsp_valid;++n){check(n<100,"raw response timeout");tick();}
        check(d.rsp_tag==tag&&d.rsp_status==0,"raw response identity/status");
        if(read)for(unsigned w=0;w<4;++w)check(d.rsp_data[w]==marker[w],"raw payload lost");
        d.rsp_ready=1;tick();d.rsp_ready=0;
    }
    void pending_raw(uint32_t tag,unsigned before){
        for(unsigned n=0;raw_count==before;++n){check(n<100,"pending raw starvation after stream drain");tick();}
        d.req_valid=0;check(raw_count==before+1,"raw accepted more than once");response(tag);tick();
    }
    void raw(bool write=false,unsigned region=0){unsigned before=raw_count;uint32_t tag=queue_raw(write,region);
        check(d.req_ready,"idle raw acquired extra latency");tick();d.req_valid=0;check(raw_count==before+1,"raw request not accepted");response(tag,!write);tick();}
    void cfg(unsigned c,unsigned region=0,unsigned bytes=16){
        const uint64_t extent_mask=uint64_t(0x1ffff)<<(c*17),tag_mask=uint64_t(0xffffffff)<<(c*32);
        d.stream_cfg_region=(d.stream_cfg_region&~(3u<<(c*2)))|(region<<(c*2));
        d.stream_cfg_bytes=(d.stream_cfg_bytes&~extent_mask)|(uint64_t(bytes)<<(c*17));
        d.stream_cfg_tag=(d.stream_cfg_tag&~tag_mask)|(uint64_t(200+c)<<(c*32));
        d.stream_cfg_valid|=1u<<c;d.eval();
    }
    void finish(unsigned c,unsigned status=0){
        for(unsigned n=0;!(d.stream_done_valid&(1u<<c));++n){check(n<100,"stream completion timeout");tick();}
        check(((d.stream_done_status>>(c*8))&255)==status,"stream status");
        check(uint32_t(d.stream_done_tag>>(c*32))==200+c,"stream tag");
        check(((d.stream_done_bytes>>(c*17))&0x1ffff)==(status?0:16),"stream extent");
        for(unsigned n=0;n<3;++n){check(!d.req_ready,"raw bypassed held stream completion");tick();}
        d.stream_done_ready|=1u<<c;tick();d.stream_done_ready&=~(1u<<c);
    }
    void cancel(){d.clear=1;tick();d.req_valid=0;d.stream_cfg_valid=0;d.clear=0;
        for(unsigned n=0;n<12;++n){tick();check(!d.rsp_valid&&!d.stream_busy&&!d.stream_done_valid,"stale request after clear");}++checks;}
    void run(){
        raw(true,0);raw(true,1);
        if(!LOCAL_STREAM){
            cfg(0);cfg(1);for(unsigned n=0;n<4;++n){raw();check(!d.stream_cfg_ready&&!d.stream_busy,"legacy mode admitted stream");++checks;}
            cancel();raw();return;
        }
        // Pending valid or malformed stream descriptors beat a simultaneous raw
        // request. Even an error completion retains the stream's ownership.
        for(unsigned c=0;c<2;++c)for(unsigned bytes:{0u,16u}){
            unsigned before=raw_count,accepted=cfg_count[c],reads=read_count[c];uint32_t tag=queue_raw();cfg(c,0,bytes);
            check(!d.req_ready&&(d.stream_cfg_ready&(1u<<c)),"stream did not win idle arbitration");tick();
            check(raw_count==before&&cfg_count[c]==accepted+1,"simultaneous ownership");d.stream_cfg_valid=0;
            finish(c,bytes?0:3);pending_raw(tag,before);check(read_count[c]==reads+bool(bytes),"malformed span performed IO");++checks;
        }
        // Both streams arbitrate one descriptor per edge; raw remains pending
        // until both disjoint read spans and their held completions drain.
        unsigned before=raw_count;uint32_t tag=queue_raw();cfg(0);cfg(1,1);
        for(unsigned n=0;d.stream_cfg_valid;++n){check(n<10,"dual stream arbitration stalled");d.eval();unsigned accepted=d.stream_cfg_valid&d.stream_cfg_ready;
            check(!d.req_ready&&accepted&&accepted!=3,"dual stream grant");tick();d.stream_cfg_valid&=~accepted;}
        finish(0);finish(1);pending_raw(tag,before);++checks;
        // An accepted raw operation keeps its owner across a blocked response;
        // no descriptor can steal the arenas before that response is consumed.
        tag=queue_raw();check(d.req_ready,"raw should initially be ready");tick();d.req_valid=0;cfg(0);
        for(unsigned n=0;n<12;++n){check(!d.stream_cfg_ready&&!d.stream_busy,"stream stole outstanding raw ownership");tick();}
        check(d.rsp_valid,"raw response did not settle");response(tag);d.eval();check(d.stream_cfg_ready&1,"stream did not resume after raw response");
        tick();d.stream_cfg_valid=0;finish(0);++checks;
        // Clear cancels accepted raw work plus a pending stream, and accepted
        // stream work plus a pending raw request, without a stale response.
        queue_raw();tick();d.req_valid=0;cfg(0);cancel();raw();
        cfg(0);tick();d.stream_cfg_valid=0;before=raw_count;queue_raw();check(!d.req_ready,"raw passed active stream");cancel();check(raw_count==before,"pending raw accepted during clear");raw();
        // Native Q8 ownership still rejects raw Q8 access, while Query access
        // remains immediately available when no local descriptor is pending.
        d.native_q8_owner=1;queue_raw();d.req_control|=uint64_t(1)<<59;d.eval();check(!d.req_ready,"raw Q8 bypassed native owner");
        d.req_valid=0;raw();d.native_q8_owner=0;++checks;
    }
};
int main(int argc,char**argv){Verilated::commandArgs(argc,argv);try{Bench b;b.run();std::printf("{\"status\":\"PASS\",\"local_stream\":%d,\"arbitration_cases\":%u,\"raw_accepts\":%u,\"stream_accepts\":%u,\"cycles\":%u}\n",LOCAL_STREAM,b.checks,b.raw_count,b.cfg_count[0]+b.cfg_count[1],b.cycles);return 0;}catch(const std::exception&e){std::fprintf(stderr,"MEMORY ARBITRATION FAIL: %s\n",e.what());return 1;}}
