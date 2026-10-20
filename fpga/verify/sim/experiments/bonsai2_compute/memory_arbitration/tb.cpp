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
        // Admission captures a raw Q8 descriptor even while the native reader
        // owns the bank. Capture is not execution: the request keeps its slot,
        // cannot respond or admit a stream, and waits for native ownership to end.
        // Query traffic remains immediately available before that slot is taken.
        raw(true,2);d.native_q8_owner=1;raw();
        before=raw_count;tag=queue_raw(false,2);check(d.req_ready,"raw Q8 descriptor not captured");
        tick();d.req_valid=0;d.req_control=UINT64_MAX;
        check(raw_count==before+1,"raw Q8 capture count");cfg(0);
        for(unsigned n=0;n<6;++n){
            check(!d.req_ready&&!d.rsp_valid&&!d.stream_cfg_ready&&!d.stream_busy,"queued Q8 lost ownership or executed early");tick();
        }
        // The expanded native suite also checks bank canaries via live native
        // reads for both queued reads/writes, malformed payloads, and CLEAR.
        d.native_q8_owner=0;response(tag);d.eval();
        check(d.stream_cfg_ready&1,"stream did not resume after queued Q8 response");
        tick();d.stream_cfg_valid=0;finish(0);++checks;
    }
};
struct NativeBench:Bench {
 using Lane=std::array<uint32_t,9>;using Quad=std::array<Lane,4>;unsigned native_cases=0;
 Lane payload(unsigned seed){Lane x{};for(unsigned i=0;i<9;++i)x[i]=0x65a10000u^(seed*0x10231u)^(i*0x101u);x[8]&=0xffff;return x;}
 uint32_t queue_q8(bool write,unsigned wave,unsigned block,unsigned lane,const Lane&data){
  uint32_t tag=++next_tag;d.req_control=(uint64_t(write)<<60)|(uint64_t(2+(block>>8))<<58)|(uint64_t((block>>6)&3)<<61)|(uint64_t(wave)<<57)|(uint64_t(lane)<<55)|(uint64_t(block&63)<<49)|tag;
  for(unsigned i=0;i<9;++i)d.req_data[i]=data[i];d.req_valid=1;d.eval();return tag;
 }
 void poison(){d.req_valid=0;d.req_control=UINT64_MAX;for(unsigned i=0;i<9;++i)d.req_data[i]=i==8?0xffff:0xdeadbeef;d.eval();}
 void take(uint32_t tag,const Lane&expected,unsigned status=0){
  for(unsigned n=0;!d.rsp_valid;++n){check(n<100,"deferred Q8 timeout");tick();}
  for(unsigned hold=0;hold<4;++hold){check(d.rsp_valid&&d.rsp_tag==tag&&d.rsp_status==status,"held Q8 identity/status");for(unsigned i=0;i<9;++i)check(d.rsp_data[i]==expected[i],"held Q8 payload");tick();}
  d.rsp_ready=1;tick();d.rsp_ready=0;
 }
 void q8(bool write,unsigned wave,unsigned block,unsigned lane,const Lane&data,const Lane&expected){uint32_t tag=queue_q8(write,wave,block,lane,data);check(d.req_ready,"idle Q8 extra latency");tick();poison();take(tag,expected);tick();}
 void native_read(unsigned wave,unsigned block,const Quad&expected){
  check(d.native_q8_owner,"missing native owner");d.q8_rd_req_wave=wave;d.q8_rd_req_addr=block;d.q8_rd_req_valid=1;d.q8_rd_rsp_ready=0;
  for(unsigned n=0;;++n){check(n<100,"native read blocked by reserved raw");d.eval();bool fire=d.q8_rd_req_ready;tick();if(fire)break;}d.q8_rd_req_valid=0;
  for(unsigned n=0;!d.q8_rd_rsp_valid;++n){check(n<100,"native response timeout");tick();}
  for(unsigned hold=0;hold<4;++hold){check(d.q8_rd_rsp_valid,"held native response lost");for(unsigned l=0;l<4;++l)for(unsigned bit=0;bit<272;++bit){unsigned a=l*272+bit;check(((d.q8_rd_rsp_data[a/32]>>(a%32))&1)==((expected[l][bit/32]>>(bit%32))&1),"queued raw corrupted native data");}tick();}
  d.q8_rd_rsp_ready=1;tick();d.q8_rd_rsp_ready=0;d.eval();
 }
 void deferred(unsigned wave,unsigned block,unsigned lane,bool write,Quad&expected){
  Lane zero{},next=payload(100+wave*100+block+lane);d.native_q8_owner=1;unsigned before=raw_count;uint32_t tag=queue_q8(write,wave,block,lane,write?next:zero);
  check(d.req_ready,"conflict descriptor not accepted");tick();poison();check(raw_count==before+1,"capture count");
  native_read(wave,block,expected);for(unsigned n=0;n<5;++n){check(!d.rsp_valid,"Q8 work before native release");tick();}
  if(LOCAL_STREAM){cfg(0);for(unsigned n=0;n<4;++n){check(!d.stream_cfg_ready&&!d.stream_busy,"span stole raw reservation");tick();}}
  d.native_q8_owner=0;d.eval();
  take(tag,write?zero:expected[lane]);if(LOCAL_STREAM){check(d.stream_cfg_ready&1,"span did not resume after response");tick();d.stream_cfg_valid=0;finish(0);}
  if(write)expected[lane]=next;d.native_q8_owner=1;native_read(wave,block,expected);d.native_q8_owner=0;++native_cases;
 }
 void test(){
  Lane zero{};run();
  for(unsigned owner:{0u,1u})for(unsigned region:{0u,1u})for(bool write:{false,true}){d.native_q8_owner=owner;unsigned start=cycles;raw(write,region);std::printf("{\"normal_raw_latency\":true,\"native_owner\":%u,\"region\":%u,\"write\":%u,\"cycles\":%u}\n",owner,region,unsigned(write),cycles-start);}d.native_q8_owner=0;
  for(unsigned wave:{0u,1u})for(unsigned block:{0u,511u}){
   Quad expected{};for(unsigned lane=0;lane<4;++lane){expected[lane]=payload(1+wave*100+block+lane);q8(true,wave,block,lane,expected[lane],zero);}
   for(unsigned lane:{0u,3u})for(bool write:{false,true})deferred(wave,block,lane,write,expected);
   for(unsigned bad:{0u,1u,2u}){d.native_q8_owner=1;Lane invalid{};if(bad==0)invalid[0]=1;uint32_t tag=queue_q8(false,wave,block,0,invalid);if(bad==1)d.req_control|=uint64_t(1)<<63;if(bad==2)d.req_control|=uint64_t(1)<<32;d.eval();
    check(d.req_ready,"malformed descriptor not accepted");tick();poison();take(tag,zero,3);native_read(wave,block,expected);d.native_q8_owner=0;d.eval();++native_cases;
   }
   for(bool write:{false,true})for(unsigned delay:{0u,1u,5u}){d.native_q8_owner=1;queue_q8(write,wave,block,0,write?payload(999):zero);tick();poison();for(unsigned n=0;n<delay;++n){check(!d.rsp_valid,"Q8 completed before clear");tick();}if(LOCAL_STREAM)cfg(0);
    d.clear=1;tick();d.req_valid=0;d.stream_cfg_valid=0;d.clear=0;d.native_q8_owner=0;for(unsigned n=0;n<8;++n){tick();check(!d.rsp_valid&&!d.stream_busy&&!d.stream_done_valid&&!d.q8_rd_rsp_valid,"stale ownership after clear");}q8(false,wave,block,0,zero,expected[0]);++native_cases;
   }
  }
 }
};
int main(int argc,char**argv){Verilated::commandArgs(argc,argv);try{NativeBench b;b.test();std::printf("{\"status\":\"PASS\",\"native_admission_cases\":%u,\"contract\":\"capture_then_wait\",\"local_stream\":%d,\"original_arbitration_cases\":%u,\"cycles\":%u}\n",b.native_cases,LOCAL_STREAM,b.checks,b.cycles);return 0;}catch(const std::exception&e){std::fprintf(stderr,"NATIVE ADMISSION FAIL: %s\n",e.what());return 1;}}
