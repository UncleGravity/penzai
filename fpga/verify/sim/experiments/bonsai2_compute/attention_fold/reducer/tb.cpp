#include "Vsim.h"
#include <array>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

using Words=std::array<uint32_t,32>;
static uint64_t random_state=0x1b7291ad6e39025full;
static uint32_t random32(){random_state^=random_state<<13;random_state^=random_state>>7;random_state^=random_state<<17;return uint32_t(random_state);}
static void require(bool x,const char*message){if(!x){std::fprintf(stderr,"FAIL: %s\n",message);std::exit(1);}}
static Words values(unsigned index){
    Words w{};
    for(unsigned i=0;i<32;i++){
        uint32_t r=random32();
        switch(index%16){
        case 0:w[i]=0;break;
        case 1:w[i]=0x80000000;break;
        case 2:w[i]=(i&1)?0:0x80000000;break;
        case 3:w[i]=0x3f800000;break;
        case 4:w[i]=(i&1)?0xbf800000:0x3f800000;break;
        case 5:w[i]=(i&1)?0xc7800080:0x47800000;break;
        case 6:w[i]=((i&1)<<31)|((1u+(i*7)%249)<<23)|(r&0x7fffff);break;
        case 7:w[i]=((i&1)<<31)|0x00800000|(r&0x7fffff);break;
        case 8:w[i]=((i&1)<<31)|0x7e7fffff;break;
        case 9:w[i]=(i%3)?0:0x3f800000;break;
        case 10:w[i]=(r&0x80000000)|((100+(r%51))<<23)|(r&0x7fffff);break;
        case 11:w[i]=(r&0x80000000)|((1+(r%249))<<23)|(r&0x7fffff);break;
        case 12:w[i]=(i%8==0)?0x33800000:(i%8==1)?0x3f800000:(i%8==2)?0xbf800000:0;break;
        case 13:w[i]=0x00800001+((i&1)?0x80000000:0);break;
        case 14:w[i]=0x3f000001+((i&1)?0x80000000:0);break;
        default:w[i]=(r&0x80000000)|((80+(r%90))<<23)|(r&0x7fffff);break;
        }
    }
    return w;
}
struct Pending{Words words;uint64_t accepted;std::array<uint32_t,4> roots{};bool roots_valid=false,reference_valid=false;uint32_t reference=0;unsigned groups=0,finals=0;};
struct Test{
    Vsim d;
    uint64_t cycle=0,accepted=0,completed=0,canceled=0,clear_edges=0,reset_edges=0;
    uint64_t group_launches=0,final_launches=0;
    std::unique_ptr<Pending> pending;
    std::vector<unsigned> candidate_latency,reference_latency,ready_latency,accept_intervals;
    uint64_t last_accept=0;bool have_last=false,was_ready=false;
    void step(){
        d.clk=0;d.eval();
        bool reset=!d.rst_n||d.clear;
        if(reset){
            if(pending){canceled++;pending.reset();}
            if(d.clear)clear_edges++;else reset_edges++;
            have_last=false;
            require(!d.input_ready,"ready during reset/clear");
        }else{
            if(d.input_valid&&d.input_ready){
                require(!pending,"accept overwrites pending transaction");
                Words w{};for(unsigned i=0;i<32;i++)w[i]=d.input_data[i];
                pending=std::make_unique<Pending>();pending->words=w;pending->accepted=cycle;
                if(have_last)accept_intervals.push_back(unsigned(cycle-last_accept));
                last_accept=cycle;have_last=true;accepted++;
            }
            if(d.probe_sub_issue){
                require(bool(pending),"subtree issue without accepted snapshot");
                require(d.probe_sub_index==pending->groups,"subtree group order/count");
                for(unsigned i=0;i<8;i++)require(d.probe_sub_data[i]==pending->words[pending->groups*8+i],"subtree did not read accepted snapshot");
                pending->groups++;group_launches++;
            }
            if(d.probe_final_issue){
                require(bool(pending)&&pending->roots_valid,"final launched before reference roots");
                require(pending->groups==4&&pending->finals==0,"extra or missing subgroup/final math");
                for(unsigned i=0;i<4;i++)require(d.probe_final_data[i]==pending->roots[i],"final root/order differs from original tree");
                pending->finals++;final_launches++;
            }
        }
        bool ready_before=d.input_ready;
        d.clk=1;d.eval();
        if(reset){require(!d.output_valid&&!d.reference_valid,"phantom output on reset/clear");}
        else{
            if(d.reference_roots_valid){
                require(bool(pending)&&!pending->roots_valid,"extra reference root group");
                for(unsigned i=0;i<4;i++)pending->roots[i]=d.reference_roots[i];
                pending->roots_valid=true;
            }
            if(d.reference_valid){
                require(bool(pending)&&!pending->reference_valid,"extra/out-of-order reference output");
                pending->reference=d.reference_data;pending->reference_valid=true;
                reference_latency.push_back(unsigned(cycle-pending->accepted));
            }
            if(d.output_valid){
                require(bool(pending)&&pending->reference_valid,"extra/out-of-order folded output");
                require(d.output_data==pending->reference,"folded sum not bit-identical");
                require(pending->groups==4&&pending->finals==1,"wrong arithmetic launch count");
                candidate_latency.push_back(unsigned(cycle-pending->accepted));
                completed++;pending.reset();
            }
            if(!ready_before&&d.input_ready&&have_last)ready_latency.push_back(unsigned(cycle-last_accept));
        }
        cycle++;
    }
    void drive(const Words&w,bool valid){d.input_valid=valid;for(unsigned i=0;i<32;i++)d.input_data[i]=w[i];}
    void idle(unsigned count){for(unsigned i=0;i<count;i++){drive(values(unsigned(cycle)),false);step();}}
    void start(const Words&w){d.clk=0;d.eval();require(d.input_ready,"not ready at declared cadence");drive(w,true);step();drive(values(11),false);}
    void reset(){d.rst_n=0;d.clear=0;d.input_valid=0;step();step();d.rst_n=1;step();}
};
int main(int argc,char**argv){
    Verilated::commandArgs(argc,argv);
    Test t;t.reset();
    // Repeated 32-clock accepted cadence. Idle buses change on every edge,
    // including the first edge after acceptance and all subgroup/root stages.
    constexpr unsigned repeated=8192;
    for(unsigned n=0;n<repeated;n++){
        t.start(values(n));t.idle(31);
    }
    t.idle(40);
    require(t.completed==repeated,"32-clock stream dropped transactions");
    require(t.accept_intervals.size()==repeated-1&&
        std::all_of(t.accept_intervals.begin(),t.accept_intervals.end(),[](unsigned n){return n==32;}),"cadence was not exactly32");
    unsigned repeated_intervals=unsigned(t.accept_intervals.size());
    // Sparse request intervals and legal held-valid admission demonstrate the
    // actual ready bound rather than assuming the target cadence is adequate.
    for(unsigned n=0;n<128;n++){t.start(values(n+300));t.idle(32+random32()%32);}
    t.idle(40);t.have_last=false;
    unsigned minimum_interval=1000;
    for(unsigned n=0;n<32;n++){
        auto w=values(n+500);bool fired=false;
        while(!fired){t.drive(w,true);t.d.clk=0;t.d.eval();fired=t.d.input_ready;t.step();}
        if(n)minimum_interval=std::min(minimum_interval,t.accept_intervals.back());
    }
    t.drive(values(11),false);t.idle(40);
    // Clear and reset on every elapsed work edge: snapshot, four subgroup
    // launches, subtree/root collection, final tree and output boundary.
    unsigned cancellation_trials=0;
    for(unsigned kind=0;kind<2;kind++)for(unsigned offset=1;offset<=30;offset++){
        t.start(values(700+offset));t.idle(offset-1);
        if(kind)t.d.rst_n=0;else t.d.clear=1;
        t.drive(values(11),true);t.step();cancellation_trials++;
        t.d.rst_n=1;t.d.clear=0;t.drive(values(11),false);t.idle(40);
        require(!t.pending,"cancel left owned work");
        t.start(values(900+offset));t.idle(40); // restart from fresh input
    }
    // Input-valid on an idle reset/clear edge is never accepted.
    for(unsigned kind=0;kind<2;kind++){
        uint64_t before=t.accepted;
        if(kind)t.d.rst_n=0;else t.d.clear=1;
        t.drive(values(11),true);t.step();
        require(t.accepted==before,"accepted input on reset/clear");
        t.d.rst_n=1;t.d.clear=0;t.drive(values(11),false);t.idle(40);
    }
    require(!t.pending&&t.accepted==t.completed+t.canceled,"lost or extra terminal result");
    auto same=[](const std::vector<unsigned>&v,unsigned n){return !v.empty()&&std::all_of(v.begin(),v.end(),[n](unsigned x){return x==n;});};
    require(same(t.reference_latency,24),"reference latency changed");
    require(same(t.candidate_latency,29),"candidate latency exceeds proposed bound");
    require(same(t.ready_latency,30),"candidate ready latency exceeds proposed bound");
    require(minimum_interval==31,"candidate cannot reaccept within32clocks");
    std::printf("{\"status\":\"pass\",\"accepted\":%llu,\"completed\":%llu,\"canceled\":%llu,\"exact32_intervals\":%u,\"cancellation_trials\":%u,\"reference_latency_elapsed_edges\":24,\"candidate_latency_elapsed_edges\":29,\"ready_after_elapsed_edges\":30,\"minimum_accept_interval\":%u,\"extra_output_latency\":5,\"physical_adders\":10,\"baseline_physical_adders\":31,\"executed_additions_per_completed_vector\":31,\"subtree_launches_including_canceled\":%llu,\"final_launches_including_canceled\":%llu,\"cycles\":%llu,\"scope\":\"isolated fixed32 transaction equivalence; no integrated attention/resource/timing claim\"}\n",
      (unsigned long long)t.accepted,(unsigned long long)t.completed,(unsigned long long)t.canceled,repeated_intervals,cancellation_trials,minimum_interval,
      (unsigned long long)t.group_launches,(unsigned long long)t.final_launches,(unsigned long long)t.cycle);
}
