#include "Vbonsai2_gdn_tile.h"
#include "verilated.h"
#include "vectors.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#ifndef TEST_LANES
#define TEST_LANES 8
#endif
#ifndef TEST_CONTEXTS
#define TEST_CONTEXTS 1
#endif
using namespace gdn_tile_test;
constexpr unsigned physical_lanes=TEST_LANES,contexts=TEST_CONTEXTS,lanes=physical_lanes*contexts,input_beats=64+lanes*32;
static_assert(vector_rows>=lanes && vector_rows%lanes==0,"vector/tile geometry mismatch");
struct Bench {
    Vbonsai2_gdn_tile d;
    uint64_t cycles=0,completions=0,cancellations=0;
#ifdef TEST_PIPELINE_PROBE
    bool profile=false;
    unsigned tracked_inflight=0,max_inflight=0;
    uint64_t arithmetic_cycles=0,mul_issues=0,add_issues=0,dual_issues=0,dual_returns=0,coincident_faults=0,final_fault_fences=0;
    void pipeline(){
        if(d.rst_n && !d.clear && d.probe_arithmetic && d.probe_fault && d.probe_mul_return && d.probe_add_return)++coincident_faults;
        if(d.rst_n && !d.clear && d.probe_fault_pending){
            check(!d.probe_mul_issue && !d.probe_add_issue && !d.probe_state_write,"pending fault issued private work");
            check(!d.output_valid && !d.done_valid,"pending fault escaped publication fence");
            final_fault_fences+=d.probe_publication_fence;
        }
        if(!profile)return;
        check(d.probe_inflight==tracked_inflight,"arithmetic ownership ledger mismatch");
        arithmetic_cycles+=d.probe_arithmetic;mul_issues+=d.probe_mul_issue;add_issues+=d.probe_add_issue;
        dual_issues+=d.probe_mul_issue && d.probe_add_issue;dual_returns+=d.probe_mul_return && d.probe_add_return;
        tracked_inflight+=d.probe_mul_issue+d.probe_add_issue;
        check(tracked_inflight>=unsigned(d.probe_mul_return+d.probe_add_return),"unowned arithmetic result");
        tracked_inflight-=d.probe_mul_return+d.probe_add_return;max_inflight=std::max(max_inflight,tracked_inflight);
    }
#endif
    uint32_t random=0x792568aa;
    bool output_held=false,done_held=false;
    std::array<uint32_t,4> held_data{};
    std::array<uint32_t,lanes> held_attention{};
    unsigned held_row=0,held_beat=0,held_last=0;uint32_t held_tag=0,held_status=0;
    uint32_t next(){random^=random<<13;random^=random>>17;random^=random<<5;return random;}
    void check(bool c,const char*m){if(!c)throw std::runtime_error(std::string(m)+" at cycle "+std::to_string(cycles));}
    void tick(){
        d.clk=0;d.eval();
#ifdef TEST_PIPELINE_PROBE
        pipeline();
#endif
        if(d.rst_n && !d.clear){
            if(output_held){check(d.output_valid && d.output_row==held_row && d.output_beat==held_beat && d.output_last==held_last,"held output metadata changed");for(unsigned i=0;i<4;++i)check(d.output_data[i]==held_data[i],"held output data changed");}
            if(done_held){check(d.done_valid && d.done_tag==held_tag && d.done_status==held_status,"held completion changed");for(unsigned i=0;i<lanes;++i)check(d.done_attention[i]==held_attention[i],"held attention changed");}
            check(!(d.cfg_ready && d.busy),"ready while busy");check(!d.output_valid || !d.input_ready,"capture overlaps publication");check(!d.done_valid || !d.output_valid,"completion overlaps publication");
            output_held=d.output_valid && !d.output_ready;done_held=d.done_valid && !d.done_ready;
            held_row=d.output_row;held_beat=d.output_beat;held_last=d.output_last;held_tag=d.done_tag;held_status=d.done_status;
            for(unsigned i=0;i<4;++i)held_data[i]=d.output_data[i];for(unsigned i=0;i<lanes;++i)held_attention[i]=d.done_attention[i];
        }else{output_held=done_held=false;check(!d.output_valid && !d.done_valid && !d.cfg_ready && !d.input_ready,"handshake during reset/clear");}
        d.clk=1;d.eval();++cycles;d.clk=0;d.eval();
    }
    Bench(){d.rst_n=0;d.clear=0;d.cfg_valid=0;d.input_valid=0;d.output_ready=0;d.done_ready=0;tick();tick();d.rst_n=1;tick();}
    void start(const Tile&c,unsigned base){
        d.cfg_valid=0;d.input_valid=0;d.done_ready=0;d.output_ready=0;d.eval();check(d.cfg_ready,"command not ready");
        d.cfg_tag=c.tag;d.cfg_decay=c.decay;d.cfg_beta=c.beta;d.cfg_scale=c.scale;for(unsigned r=0;r<lanes;++r)d.cfg_values[r]=c.values[base+r];d.cfg_valid=1;tick();d.cfg_valid=0;
        d.cfg_tag=~c.tag;d.cfg_decay=0xbf800000;d.cfg_beta=0x40000000;d.cfg_scale=0;for(unsigned r=0;r<lanes;++r)d.cfg_values[r]=0x7fc00000;
    }
    void input(const Tile&c,unsigned base,unsigned beat,bool last){
        const Words&words=beat<32?c.q:beat<64?c.k:c.state[base+(beat-64)/32];unsigned offset=(beat%32)*4;
        for(unsigned i=0;i<4;++i)d.input_data[i]=words[offset+i];d.input_last=last;
    }
    void finish(const Tile&c,unsigned base,unsigned status){
        check(d.done_valid && d.done_tag==c.tag && d.done_status==status,"wrong completion");
        for(unsigned r=0;r<lanes;++r)check(d.done_attention[r]==(status?0:c.answers[base+r]),"wrong attention/failure output");
        d.input_valid=0;d.cfg_valid=1;d.output_ready=0;d.done_ready=0;for(unsigned i=0;i<7;++i)tick();d.cfg_valid=0;d.done_ready=1;tick();d.done_ready=0;check(d.cfg_ready,"failed to release service");++completions;
    }
    uint64_t positive(const Tile&c,unsigned base,bool stalled){
#ifdef TEST_PIPELINE_PROBE
        profile=!stalled;
#endif
        uint64_t begin=cycles;start(c,base);unsigned sent=0,received=0;
        for(unsigned timeout=0;timeout<20000;++timeout){
            d.input_valid=sent<input_beats && (!stalled || next()%4!=0);if(sent<input_beats)input(c,base,sent,sent==input_beats-1);
            d.output_ready=!stalled || next()%3!=0;d.cfg_valid=stalled && next()%7==0;d.eval();bool accepted=d.input_valid && d.input_ready;
            if(d.output_valid){
                check(sent==input_beats,"output before complete capture");check(received<lanes*32 && d.output_row==received/32 && d.output_beat==received%32 && d.output_last==(received==lanes*32-1),"output order/framing");
                for(unsigned i=0;i<4;++i){auto expected=c.expected[base+received/32][(received%32)*4+i];if(d.output_data[i]!=expected){std::fprintf(stderr,"tag=%u row=%u key=%u got=%08x expected=%08x\n",c.tag,base+received/32,(received%32)*4+i,d.output_data[i],expected);check(false,"leaf semantic mismatch");}}
                if(d.output_ready)++received;
            }
            if(d.done_valid){check(sent==input_beats && received==lanes*32,"premature completion");auto elapsed=cycles-begin;
#ifdef TEST_PIPELINE_PROBE
                if(profile){
                    check(arithmetic_cycles==1582+6*(contexts-1) && mul_issues==514*contexts && add_issues==385*contexts,"ordered arithmetic schedule changed");
                    check(tracked_inflight==0 && max_inflight>=2 && dual_issues>0 && dual_returns>0,"missing pipeline overlap or undrained arithmetic");
                    std::printf("PIPELINE {\"lanes\":%u,\"physical_lanes\":%u,\"contexts\":%u,\"arithmetic_cycles\":%llu,\"mul_issues\":%llu,\"add_issues\":%llu,\"dual_issues\":%llu,\"dual_returns\":%llu,\"max_inflight\":%u}\n",lanes,physical_lanes,contexts,(unsigned long long)arithmetic_cycles,(unsigned long long)mul_issues,(unsigned long long)add_issues,(unsigned long long)dual_issues,(unsigned long long)dual_returns,max_inflight);
                }
                profile=false;
#endif
                finish(c,base,0);return elapsed;}
            tick();if(accepted)++sent;
        }
        throw std::runtime_error("positive timeout");
    }
    void negative(const Tile&c,unsigned status,int bad_beat=-1,unsigned bad_word=0,uint32_t bad=0x7fc00000,int last_beat=input_beats-1){
        start(c,0);unsigned sent=0;
        for(unsigned timeout=0;timeout<20000;++timeout){
            d.input_valid=sent<input_beats;d.output_ready=1;if(sent<input_beats){input(c,0,sent,int(sent)==last_beat);if(int(sent)==bad_beat)d.input_data[bad_word]=bad;}d.eval();bool accepted=d.input_valid && d.input_ready;
            check(!d.output_valid,"failed tile published partial state");if(d.done_valid){finish(c,0,status);return;}tick();if(accepted)++sent;
        }
        throw std::runtime_error("negative timeout");
    }
    void cancel(const Tile&c,unsigned delay,bool reset=false,bool output=false){
        start(c,0);unsigned sent=0,received=0;
        for(unsigned n=0;n<20000;++n){
            d.input_valid=sent<input_beats;if(sent<input_beats)input(c,0,sent,sent==input_beats-1);d.output_ready=1;d.eval();bool accepted=d.input_valid && d.input_ready;
            if(d.output_valid && d.output_ready)++received;
            if((output && received==17) || (!output && n==delay))break;
            tick();if(accepted)++sent;check(n<19999,"cancel timeout");
        }
        d.input_valid=0;d.cfg_valid=0;d.done_ready=0;if(reset)d.rst_n=0;else d.clear=1;tick();d.rst_n=1;d.clear=0;
        for(unsigned n=0;n<20;++n){d.input_valid=1;d.output_ready=1;d.done_ready=1;tick();check(!d.busy && !d.output_valid && !d.done_valid && !d.input_ready,"stale work after cancel");}
        d.input_valid=0;d.done_ready=0;++cancellations;positive(c,0,true);
    }
#ifdef TEST_PIPELINE_PROBE
    void cancel_pending_fault(const Tile&bad,const Tile&recovery){
        start(bad,0);unsigned sent=0;
        for(unsigned n=0;;++n){
            check(n<20000,"pending fault cancellation timeout");
            d.input_valid=sent<input_beats;if(sent<input_beats)input(bad,0,sent,sent==input_beats-1);
            d.output_ready=1;d.eval();const bool accepted=d.input_valid && d.input_ready;
            check(!d.output_valid && !d.done_valid,"fault published before pending cancellation");
            if(d.probe_fault_pending)break;
            tick();if(accepted)++sent;
        }
        d.clear=1;d.input_valid=0;tick();d.clear=0;
        for(unsigned n=0;n<20;++n){tick();check(!d.busy && !d.probe_fault_pending && !d.output_valid && !d.done_valid,"CLEAR retained pending fault");}
        ++cancellations;positive(recovery,0,true);
    }
#endif
};
int main(int argc,char**argv){
    try{
        if(argc!=2 && argc!=3)return 2;bool only=argc==3 && std::string(argv[2])=="--vectors-only";if(argc==3 && !only)return 2;
        const auto cases=read(argv[1]);if(cases.size()<2)throw std::runtime_error("insufficient vectors");Bench b;uint64_t clean=b.positive(cases[1],0,false),total=0,max_cycles=0,commands=0;
        for(const auto&c:cases)for(unsigned base=0;base<vector_rows;base+=lanes){auto n=b.positive(c,base,true);total+=n;max_cycles=std::max(max_cycles,n);++commands;}
        unsigned failures=0;const auto c=cases[1];
        if(!only){
            auto bad=[&](Tile x,unsigned status,int beat=-1,unsigned word=0,uint32_t value=0x7fc00000,int last=input_beats-1){b.negative(x,status,beat,word,value,last);++failures;};
            for(unsigned row=0;row<lanes;++row)if(row==0 || row==physical_lanes-1 || row==physical_lanes || row==lanes-1)for(uint32_t v:{0x7fc00000u,0x7f800000u,0xff800000u,1u}){auto x=c;x.values[row]=v;bad(x,4);}
            for(uint32_t v:{0xbf000000u,0x3f800001u,1u}){auto x=c;x.decay=v;bad(x,4);x=c;x.beta=v;bad(x,4);}
            for(uint32_t v:{0u,0x80000000u,0xbf800000u,0x7fc00000u,1u}){auto x=c;x.scale=v;bad(x,4);}
            for(unsigned beat:{0u,31u,32u,63u,64u,input_beats-1})for(unsigned word=0;word<4;++word)bad(c,4,int(beat),word,word==0?1u:word==1?0xff800000u:0x7fc00000u);
            for(int last:{0,31,32,63,64,int(input_beats-2),-1})bad(c,7,-1,0,0,last);
            auto overflow=c;overflow.state[lanes-1].fill(0x7f000000);overflow.k.fill(bits(1));bad(overflow,8);
            overflow=c;overflow.values[lanes-1]=0x7f000000;overflow.k.fill(bits(2));overflow.q.fill(bits(1));bad(overflow,8);
            // Force failures on clocks where the other arithmetic pipeline
            // also retires a good result. Neither return may publish state.
            overflow=c;overflow.state={};overflow.k={};overflow.k[1]=bits(4);overflow.state[lanes-1][1]=0x7f000000;bad(overflow,8);
            overflow=c;overflow.state={};overflow.k={};overflow.q={};overflow.beta=0;overflow.q[1]=bits(4);overflow.state[lanes-1][1]=0x7f000000;bad(overflow,8);
            overflow=c;overflow.state={};overflow.k={};overflow.k[0]=bits(.5f);overflow.state[lanes-1][0]=0x7f600000;overflow.values[lanes-1]=0x7f600000;bad(overflow,8);
            overflow=c;overflow.state={};overflow.k={};overflow.q={};overflow.beta=0;overflow.q[0]=overflow.q[1]=bits(1);overflow.state[lanes-1][0]=overflow.state[lanes-1][1]=0x7f400000;bad(overflow,8);
            // Final scale failure must not expose the already-updated tile.
            overflow=c;overflow.scale=0x7f600000;overflow.values[lanes-1]=bits(2);bad(overflow,8);
            // Only the final row/context overflows SCALE. The fault must win
            // in EMIT_READ before the first state beat can become valid.
            auto final_scale=c;final_scale.state={};final_scale.q={};final_scale.k={};final_scale.values={};
            final_scale.q[0]=final_scale.k[0]=bits(1);final_scale.decay=0;final_scale.beta=bits(1);
            final_scale.values[lanes-1]=bits(2);final_scale.scale=0x7f600000;bad(final_scale,8);
#ifdef TEST_PIPELINE_PROBE
            b.cancel_pending_fault(final_scale,c);
            overflow=c;overflow.state[lanes-1].fill(0x7f000000);overflow.k.fill(bits(1));
            b.cancel_pending_fault(overflow,c);
#endif
            // Coincident framing and value errors retain deterministic priority.
            bad(c,7,0,3,0x7fc00000,0);
            // Failed input beats may enter private payload RAM. A fresh command
            // without CLEAR/reset must overwrite Q, K and the final state word
            // before arithmetic can observe any of that rejected payload.
            for(unsigned beat:{31u,63u,input_beats-1}){
                bad(c,4,int(beat),3,0x7fc00000);
                b.positive(cases[0],0,true);
            }
            bad(c,7,int(input_beats-1),3,0x7fc00000,-1);
            b.positive(c,0,true);
            for(unsigned delay:{0u,1u,31u,63u,input_beats-1,input_beats,input_beats+5,input_beats+16,input_beats+17,input_beats+779,input_beats+800,input_beats+811,input_beats+1574})b.cancel(c,delay);
            b.cancel(c,0,false,true);b.cancel(c,500,true);b.cancel(c,0,true,true);
        }
#ifdef TEST_PIPELINE_PROBE
        if(!only)b.check(b.coincident_faults>=4 && b.final_fault_fences>=1,"missing simultaneous/final-result fault coverage");
        std::printf("PIPELINE_FAULTS {\"coincident_faults\":%llu,\"final_fault_fences\":%llu}\n",(unsigned long long)b.coincident_faults,(unsigned long long)b.final_fault_fences);
#endif
        uint64_t model_cycles=clean*(2048/lanes)*18;
        std::printf("{\"status\":\"pass\",\"lanes\":%u,\"vector_tiles\":%llu,\"vector_rows\":%llu,\"negative_cases\":%u,\"completions\":%llu,\"cancellations\":%llu,\"clean_cycles_per_tile\":%llu,\"stalled_max_cycles_per_tile\":%llu,\"stalled_mean_cycles_per_tile\":%.3f,\"serial_cycles_2048_rows_18_layers\":%llu,\"serial_seconds_at_225mhz\":%.9g,\"payload_storage_bytes\":%u,\"note\":\"ordered pipelined row arithmetic; excludes DMA, packing and other operations; no measured frequency claim\"}\n",lanes,(unsigned long long)commands,(unsigned long long)(commands*lanes),failures,(unsigned long long)b.completions,(unsigned long long)b.cancellations,(unsigned long long)clean,(unsigned long long)max_cycles,double(total)/commands,(unsigned long long)model_cycles,double(model_cycles)/225e6,(lanes+2)*512);
    }catch(const std::exception&e){std::fprintf(stderr,"GDN TILE FAIL: %s\n",e.what());return 1;}
}
