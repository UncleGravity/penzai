#include "Vbonsai2_gdn_row.h"
#include "verilated.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Case {
    uint32_t tag,value,decay,beta,scale,answer,cpu_answer;
    std::array<uint32_t,128> state,q,k,expected,cpu;
};
struct Bench {
    Vbonsai2_gdn_row d;
    uint64_t cycles=0,completions=0,cancellations=0;
    uint32_t random=0x795231ab;
    bool output_held=false,done_held=false;
    uint32_t held_value=0,held_key=0,held_last=0,held_tag=0,held_status=0,held_answer=0;
    uint32_t next(){random^=random<<13;random^=random>>17;random^=random<<5;return random;}
    void check(bool condition,const char*message){if(!condition)throw std::runtime_error(std::string(message)+" at cycle "+std::to_string(cycles));}
    void tick(){
        d.clk=0;d.eval();
        if(d.rst_n && !d.clear){
            if(output_held)check(d.output_valid && d.output_state==held_value && d.output_key==held_key && d.output_last==held_last,"output changed under backpressure");
            if(done_held)check(d.done_valid && d.done_tag==held_tag && d.done_status==held_status && d.done_attention==held_answer,"completion changed under backpressure");
            check(!(d.cfg_ready && d.busy),"ready while busy");
            check(!d.output_valid || !d.input_ready,"input overlaps publication");
            check(!d.done_valid || !d.output_valid,"completion overlaps state publication");
            output_held=d.output_valid && !d.output_ready;
            done_held=d.done_valid && !d.done_ready;
            held_value=d.output_state;held_key=d.output_key;held_last=d.output_last;
            held_tag=d.done_tag;held_status=d.done_status;held_answer=d.done_attention;
        }else{output_held=false;done_held=false;check(!d.output_valid && !d.done_valid && !d.cfg_ready && !d.input_ready,"handshake during clear/reset");}
        d.clk=1;d.eval();++cycles;d.clk=0;d.eval();
    }
    Bench(){d.rst_n=0;d.clear=0;d.cfg_valid=0;d.input_valid=0;d.output_ready=0;d.done_ready=0;tick();tick();d.rst_n=1;tick();}
    void start(const Case&c){
        d.cfg_valid=0;d.input_valid=0;d.done_ready=0;d.output_ready=0;d.eval();check(d.cfg_ready,"command not ready");
        d.cfg_tag=c.tag;d.cfg_value=c.value;d.cfg_decay=c.decay;d.cfg_beta=c.beta;d.cfg_scale=c.scale;d.cfg_valid=1;tick();
        d.cfg_valid=0;
        // Every descriptor operand changes after capture, including to invalid
        // values. A service that reads live cfg inputs will fail these vectors.
        d.cfg_tag=~c.tag;d.cfg_value=0x7fc00000;d.cfg_decay=0xbf800000;d.cfg_beta=0x40000000;d.cfg_scale=0;
    }
    void input(const Case&c,unsigned i,bool last){d.input_state=c.state[i];d.input_q=c.q[i];d.input_k=c.k[i];d.input_last=last;}
    void finish(uint32_t tag,unsigned status,uint32_t answer=0){
        check(d.done_valid && d.done_tag==tag && d.done_status==status,"wrong completion");
        check(d.done_attention==answer,"wrong attention/failure output");
        d.input_valid=0;d.cfg_valid=1;d.output_ready=0;d.done_ready=0;
        for(unsigned i=0;i<7;++i)tick();
        d.cfg_valid=0;d.done_ready=1;tick();d.done_ready=0;check(d.cfg_ready,"completion failed to release service");++completions;
    }
    uint64_t positive(const Case&c,bool stalled){
        uint64_t begin=cycles;start(c);unsigned sent=0,received=0;
        for(unsigned timeout=0;timeout<20000;++timeout){
            d.input_valid=sent<128 && (!stalled || (next()%4)!=0);
            if(sent<128)input(c,sent,sent==127);
            d.output_ready=!stalled || next()%3!=0;
            d.cfg_valid=stalled && (next()%7)==0;d.eval();
            bool accepted=d.input_valid && d.input_ready;
            if(d.output_valid){
                check(sent==128,"output before complete operand capture");
                check(received<128 && d.output_key==received && d.output_last==(received==127),"output ordering/framing");
                if(d.output_state!=c.expected[received]){
                    std::fprintf(stderr,"tag=%u key=%u got=%08x expected=%08x\n",c.tag,received,d.output_state,c.expected[received]);
                    check(false,"leaf-semantic state mismatch");
                }
                if(d.output_ready)++received;
            }
            if(d.done_valid){check(sent==128 && received==128,"premature completion");uint64_t elapsed=cycles-begin;finish(c.tag,0,c.answer);return elapsed;}
            tick();if(accepted)++sent;
        }
        throw std::runtime_error("positive command timed out");
    }
    void negative(Case c,unsigned status,int bad_index=-1,int operand=0,int last_index=127){
        start(c);unsigned sent=0;
        for(unsigned timeout=0;timeout<20000;++timeout){
            d.input_valid=sent<128;d.output_ready=1;d.eval();
            if(sent<128){input(c,sent,int(sent)==last_index);if(int(sent)==bad_index){
                if(operand==0)d.input_state=0x7fc00000;
                if(operand==1)d.input_q=0x7f800000;
                if(operand==2)d.input_k=1;
            }}
            d.eval();bool accepted=d.input_valid && d.input_ready;
            check(!d.output_valid,"failed command published state");
            if(d.done_valid){finish(c.tag,status);return;}
            tick();if(accepted)++sent;
        }
        throw std::runtime_error("negative command timed out");
    }
    void cancel(const Case&c,unsigned delay,bool reset=false,bool during_output=false){
        start(c);unsigned sent=0,received=0;
        for(unsigned n=0;n<20000;++n){
            d.input_valid=sent<128;if(sent<128)input(c,sent,sent==127);
            d.output_ready=1;d.eval();bool accepted=d.input_valid && d.input_ready;
            if(d.output_valid && d.output_ready)++received;
            if((during_output && received==17) || (!during_output && n==delay))break;
            tick();if(accepted)++sent;
            check(n<19999,"clear point timed out");
        }
        d.input_valid=0;d.cfg_valid=0;d.done_ready=0;
        if(reset)d.rst_n=0;else d.clear=1;
        tick();d.rst_n=1;d.clear=0;
        for(unsigned n=0;n<20;++n){d.input_valid=1;d.output_ready=1;d.done_ready=1;tick();check(!d.busy && !d.output_valid && !d.done_valid && !d.input_ready,"stale work after cancellation");}
        d.input_valid=0;d.done_ready=0;++cancellations;
        positive(c,true);
    }
};
int main(int argc,char**argv){
    try{
        if(argc!=2 && argc!=3)return 2;
        const bool vectors_only=argc==3 && std::string(argv[2])=="--vectors-only";
        if(argc==3 && !vectors_only)return 2;
        std::ifstream f(argv[1]);unsigned count;f>>count;std::vector<Case> cases(count);f>>std::hex;
        for(auto&c:cases){f>>c.tag>>c.value>>c.decay>>c.beta>>c.scale>>c.answer>>c.cpu_answer;for(unsigned i=0;i<128;++i)f>>c.state[i]>>c.q[i]>>c.k[i]>>c.expected[i]>>c.cpu[i];}
        if(!f || count<800)throw std::runtime_error("incomplete vectors");
        Bench b;uint64_t clean=b.positive(cases[1],false),max_cycles=0,total=0;
        for(size_t i=0;i<cases.size();++i){uint64_t n=b.positive(cases[i],true);total+=n;max_cycles=std::max(max_cycles,n);}
        Case c=cases[1];unsigned failures=0;
        if(!vectors_only){
        auto bad=[&](Case x,unsigned status,int index=-1,int operand=0,int last=127){b.negative(x,status,index,operand,last);++failures;};
        for(uint32_t v:{0x7f800000u,0xff800000u,0x7fc00000u,1u}){auto x=c;x.value=v;bad(x,4);}
        for(uint32_t v:{0xbf000000u,0x3f800001u,1u}){auto x=c;x.decay=v;bad(x,4);x=c;x.beta=v;bad(x,4);}
        for(uint32_t v:{0u,0x80000000u,0xbf800000u,0x7fc00000u,1u}){auto x=c;x.scale=v;bad(x,4);}
        for(int index:{0,63,127})for(int operand=0;operand<3;++operand)bad(c,4,index,operand);
        for(int last:{0,63,126,-1})bad(c,7,-1,0,last);
        auto overflow=c;overflow.state.fill(0x7f000000);overflow.k.fill(0x3f800000);bad(overflow,8);
        // A later delta/update overflow also must publish no partial row.
        overflow=c;overflow.value=0x7f000000;overflow.k.fill(0x40000000);overflow.q.fill(0x3f800000);bad(overflow,8);
        for(unsigned delay:{0u,1u,63u,127u,128u,132u,138u,500u,2600u,3000u,5000u,7000u})b.cancel(c,delay);
        b.cancel(c,0,false,true);b.cancel(c,500,true);b.cancel(c,0,true,true);
        }
        std::printf("{\"status\":\"pass\",\"vector_rows\":%zu,\"negative_cases\":%u,\"completions\":%llu,\"cancellations\":%llu,\"clean_cycles_per_row\":%llu,\"stalled_max_cycles_per_row\":%llu,\"stalled_mean_cycles_per_row\":%.3f,\"serial_cycles_2048_rows_18_layers\":%llu,\"serial_seconds_at_225mhz\":%.9g,\"note\":\"scalar proof baseline; excludes other operations, DMA and packed-state rounding; no measured frequency claim\"}\n",cases.size(),failures,(unsigned long long)b.completions,(unsigned long long)b.cancellations,(unsigned long long)clean,(unsigned long long)max_cycles,double(total)/cases.size(),(unsigned long long)(clean*2048*18),double(clean*2048*18)/225e6);
    }catch(const std::exception&e){std::fprintf(stderr,"GDN FAIL: %s\n",e.what());return 1;}
}
