#include "Vbonsai2_local_span.h"
#include "verilated.h"
#include <cstdint>
#include <cstdio>
#include <stdexcept>

static void need(bool ok, const char *why) { if (!ok) throw std::runtime_error(why); }
struct Bench {
    Vbonsai2_local_span d;
    uint32_t accepted=0, drained=0, committed=0, limit=0;
    uint64_t clocks=0, recovery_edges=0, continuous_drains=0;
    bool pending_commit=false;
    static uint32_t word(uint32_t beat, unsigned lane) { return 0x51a70000u ^ (beat*73u+lane*0x10101u); }
    void low() { d.clk=0; d.eval(); }
    void edge() { d.clk=1; d.eval(); ++clocks; d.clk=0; d.eval(); }
    Bench() {
        d.rst_n=0; d.clear=0; d.cfg_valid=0; d.cfg_write=1; d.cfg_region=0;
        d.cfg_offset=128; d.cfg_bytes=0; d.cfg_tag=0; d.cfg_conflict=0;
        d.abort_span=0; d.wvalid=0; d.wlast=0; d.rready=0; d.done_ready=0;
        d.rd_ready=0; d.rsp_valid=0; d.rsp_last=0; d.wr_ready=0; d.wr_commit=0;
        low(); edge(); edge(); d.rst_n=1; low();
    }
    void start(uint32_t beats) {
        need(!d.busy && d.cfg_ready,"not idle");
        accepted=drained=committed=0; pending_commit=false; limit=beats;
        d.cfg_bytes=beats*16; d.cfg_tag=0xabcd1234; d.cfg_valid=1; low(); edge();
        d.cfg_valid=0; low(); need(d.busy,"descriptor not captured");
    }
    struct Event { bool input, output; };
    Event step(bool producer, bool consumer, bool abort=false) {
        d.wvalid=producer && accepted<limit; d.wlast=accepted+1==limit;
        for(unsigned lane=0;lane<4;++lane)d.wdata[lane]=word(accepted,lane);
        d.wr_ready=consumer; d.wr_commit=pending_commit; d.abort_span=abort; low();
        const uint32_t occupancy=accepted-drained;
        need(occupancy<=4,"external occupancy overflow");
        const bool active=!d.done_valid && d.busy;
        if(active && !abort) need(bool(d.wready)==(accepted<limit && occupancy<4),"ready is not registered capacity");
        if(abort) need(!d.wready,"abort accepted producer");
        Event e{bool(d.wvalid&&d.wready),bool(d.wr_valid&&d.wr_ready)};
        if(e.output) {
            need(d.wr_region==0 && d.wr_offset==128+16*drained,"native address order");
            for(unsigned lane=0;lane<4;++lane)need(d.wr_data[lane]==word(drained,lane),"native data order");
        }
        if(occupancy==4&&consumer&&active&&!abort) { need(!e.input&&e.output,"full recovery boundary"); ++recovery_edges; }
        edge(); accepted+=e.input; drained+=e.output; committed+=pending_commit;
        pending_commit=e.output; return e;
    }
    void finish(unsigned status) {
        // The abort request remains asserted while its accepted writes drain.
        for(unsigned n=0;!d.done_valid&&n<1000;++n)step(false,true,status!=0);
        need(d.done_valid,"completion timeout");
        need(d.done_status==status&&d.done_tag==0xabcd1234,"completion status/tag");
        need(d.done_bytes==committed*16&&committed==drained&&drained==accepted,"completion before commit");
        const auto bytes=d.done_bytes;
        d.wvalid=1; d.wr_commit=0; pending_commit=false; d.abort_span=0;
        for(unsigned n=0;n<5;++n) { low(); need(d.done_valid&&!d.wready&&!d.wr_valid&&d.done_bytes==bytes,"held completion changed"); edge(); }
        d.wvalid=0; d.done_ready=1; edge(); d.done_ready=0; low(); need(!d.busy,"completion did not retire");
    }
    void flush(bool reset) {
        d.wvalid=1; d.wr_ready=1; d.wr_commit=pending_commit;
        if(reset)d.rst_n=0;else d.clear=1;
        low(); need(!d.wready&&!d.wr_valid&&!d.done_valid,"clear/reset leaked handshake"); edge();
        d.clear=0;d.rst_n=1;d.wvalid=0;d.wr_commit=0;d.abort_span=0;pending_commit=false;
        low();need(!d.busy&&d.cfg_ready,"clear/reset retained ownership");
    }
};
int main(int argc,char**argv) {
    Verilated::commandArgs(argc,argv);
    try {
        Bench b; uint64_t clean=0,recovery=0,stalled=0;
        b.start(64); auto first=b.clocks;
        while(b.accepted<64)b.step(true,true);
        b.finish(0);clean=b.clocks-first;
        b.start(64); first=b.clocks;
        for(unsigned i=0;i<4;++i)need(b.step(true,false).input,"initial fill stalled");
        for(unsigned i=0;i<7;++i)need(!b.step(true,false).input,"full FIFO accepted");
        need(!b.step(true,true).input,"full pop permitted immediate refill");
        auto e=b.step(true,true);need(e.input&&e.output,"next-clock refill failed");
        while(b.drained<64) { e=b.step(true,true);need(e.output,"continuous native drain bubbled");++b.continuous_drains; }
        b.finish(0);recovery=b.clocks-first;
        b.start(256);first=b.clocks;
        for(unsigned n=0;b.accepted<256&&n<10000;++n)b.step(true,(n%17)>=9);
        need(b.accepted==256,"periodic backpressure timeout");b.finish(0);stalled=b.clocks-first;
        b.start(32);for(unsigned i=0;i<4;++i)b.step(true,false);
        b.step(true,false,true);b.finish(10);need(b.accepted==4,"abort changed accepted prefix");
        for(bool reset:{false,true}) {
            b.start(32);for(unsigned i=0;i<4;++i)b.step(true,false);b.flush(reset);
            b.start(8);while(b.accepted<8)b.step(true,true);b.finish(0);
        }
        need(b.recovery_edges>=2,"missing repeated full recovery");
        std::printf("{\"status\":\"PASS\",\"cases\":8,\"full_recovery_edges\":%llu,\"continuous_native_drains\":%llu,\"clean64_cycles_including_held_done\":%llu,\"recovery64_cycles_including_held_done\":%llu,\"stalled256_cycles_including_held_done\":%llu,\"aborts\":1,\"clears\":1,\"resets\":1}\n",(unsigned long long)b.recovery_edges,(unsigned long long)b.continuous_drains,(unsigned long long)clean,(unsigned long long)recovery,(unsigned long long)stalled);
        return 0;
    } catch(const std::exception&e) { std::fprintf(stderr,"FAIL %s\n",e.what());return 1; }
}
