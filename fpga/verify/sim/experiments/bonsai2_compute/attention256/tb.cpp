#include "Vbonsai2_attention256.h"
#include "Vbonsai2_attention256___024root.h"
#include "verilated.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <deque>
#include <string>
#include <vector>
static void check(bool b,const char *s){if(!b){std::fprintf(stderr,"FAIL %s\n",s);std::exit(1);}}
static uint32_t bits(float f){uint32_t u;std::memcpy(&u,&f,4);return u;}
static float value(uint32_t u){float f;std::memcpy(&f,&u,4);return f;}
static float half(uint16_t h){
    const uint32_t e=(h>>10)&31,m=h&1023;
    if(!e)return std::copysign(0.f,h&0x8000?-1.f:1.f); // existing hardware FTZ widening
    check(e!=31,"nonfinite reference half");
    return value((uint32_t(h&0x8000)<<16)|((e+112)<<23)|(m<<13));
}
struct Case {
    uint32_t layer=0,tokens=1,history=0;
    std::vector<uint32_t> q,official;
    std::vector<uint16_t> k,v;
    explicit Case(uint32_t t=1,uint32_t h=0):tokens(t),history(h),q(t*2048),k((h+t)*512),v((h+t)*512){}
};
static std::vector<double> reference(const Case &c){
    std::vector<double> out(c.tokens*2048),scores(c.history+c.tokens);
    for(uint32_t t=0;t<c.tokens;++t)for(uint32_t h=0;h<8;++h){
        double maximum=-INFINITY;
        for(uint32_t pos=0;pos<=c.history+t;++pos){
            double dot=0;for(uint32_t d=0;d<256;++d)dot+=double(value(c.q[t*2048+h*256+d]))*half(c.k[pos*512+(h/4)*256+d]);
            scores[pos]=dot/16;maximum=std::max(maximum,scores[pos]);
        }
        double denom=0;for(uint32_t pos=0;pos<=c.history+t;++pos){scores[pos]=std::exp(scores[pos]-maximum);denom+=scores[pos];}
        for(uint32_t d=0;d<256;++d){double sum=0;for(uint32_t pos=0;pos<=c.history+t;++pos)sum+=scores[pos]*half(c.v[pos*512+(h/4)*256+d]);out[t*2048+h*256+d]=sum/denom;}
    }return out;
}
struct Metric {
    double abs=0,sq=0,ref=0,maxref=0;
    void add(double a,double b){check(std::isfinite(a)&&std::isfinite(b),"nonfinite output");abs=std::max(abs,std::abs(a-b));sq+=(a-b)*(a-b);ref+=b*b;maxref=std::max(maxref,std::abs(b));}
    double relative()const{return std::sqrt(sq/std::max(ref,1e-30));}
};
struct Sim {
    Vbonsai2_attention256 d;
    uint64_t cycles=0,requests=0,canceled=0,slot_pops=0,slot_overlap=0,slot_held=0;
    struct Packet {std::array<uint32_t,8> data{};uint64_t cycle;};
    std::array<std::deque<Packet>,3> pending;
    std::array<size_t,3> accepted{},extent{};
    void monitor(){
        if(!d.rst_n||d.clear||!d.rootp->bonsai2_attention256__DOT__running){for(auto &q:pending)q.clear();return;}
        auto &r=*d.rootp;
        const bool child[]={bool(r.bonsai2_attention256__DOT__kernel__DOT__q_tvalid&&r.bonsai2_attention256__DOT__kernel__DOT__q_tready),
            bool(r.bonsai2_attention256__DOT__kernel__DOT__k_tvalid&&r.bonsai2_attention256__DOT__kernel__DOT__k_tready),
            bool(r.bonsai2_attention256__DOT__kernel__DOT__v_tvalid&&r.bonsai2_attention256__DOT__kernel__DOT__v_tready)};
        const bool push[]={bool(d.q_valid&&d.q_ready),bool(d.k_valid&&d.k_ready),bool(d.v_valid&&d.v_ready)};
        const bool full[]={bool(r.bonsai2_attention256__DOT__q_full),bool(r.bonsai2_attention256__DOT__k_full),bool(r.bonsai2_attention256__DOT__v_full)};
        const bool last[]={bool(d.q_last),bool(d.k_last),bool(d.v_last)};
        const uint32_t *slots[]={r.bonsai2_attention256__DOT__q_slot.data(),r.bonsai2_attention256__DOT__k_slot.data(),r.bonsai2_attention256__DOT__v_slot.data()};
        const uint32_t *input[]={d.q_data.data(),d.k_data.data(),d.v_data.data()};
        bool failed=false;
        for(unsigned stream=0;stream<3;++stream){
            auto &q=pending[stream];const size_t words=stream?4:8;
            check(full[stream]==!q.empty(),"slot ownership mismatch");
            if(full[stream]){for(size_t x=0;x<words;++x)check(slots[stream][x]==q.front().data[x],"slot payload changed or reordered");if(!child[stream])++slot_held;}
            if(child[stream]){check(!q.empty()&&q.front().cycle<cycles,"same-cycle packet fallthrough");q.pop_front();++slot_pops;}
            if(push[stream]){
                bool bad=last[stream]!=(accepted[stream]+1==extent[stream]);
                for(size_t x=0;x<words;++x){const uint32_t u=input[stream][x];
                    if(!stream)bad|=(u&0x7fffffff)>0x71800000u||(!(u&0x7f800000)&&(u&0x7fffff));
                    else bad|=((u&0x7c00)==0x7c00)||((u&0x7c000000)==0x7c000000);
                }
                ++accepted[stream];failed|=bad;
                if(!bad){Packet p{};p.cycle=cycles;std::copy_n(input[stream],words,p.data.begin());q.push_back(p);check(q.size()==1,"slot exceeded one packet");}
                if(child[stream])++slot_overlap;
            }
        }
        if(failed)for(auto &q:pending)q.clear();
    }
    void low(){d.clk=0;d.eval();}
    void tick(){low();monitor();d.clk=1;d.eval();++cycles;}
    void quiet(){d.cfg_valid=0;d.q_valid=d.k_valid=d.v_valid=0;d.output_ready=0;d.done_ready=0;}
    Sim(){quiet();d.clear=0;d.rst_n=0;for(int i=0;i<3;++i)tick();d.rst_n=1;tick();}
    void cancel(bool reset=false){quiet();if(reset)d.rst_n=0;else d.clear=1;tick();d.rst_n=1;d.clear=0;tick();
        for(int i=0;i<8;++i){low();check(d.cfg_ready&&!d.busy&&!d.output_valid&&!d.done_valid,"cancellation left work");tick();}++canceled;}
    void begin(uint32_t t,uint32_t h){accepted={0,0,0};extent={size_t(t)*256,size_t(t+h)*64,size_t(t+h)*64};quiet();low();check(d.cfg_ready,"not ready for cfg");d.cfg_tokens=t;d.cfg_history_tokens=h;d.cfg_tag=uint32_t(++requests);d.cfg_valid=1;tick();d.cfg_valid=0;tick();
        // Live descriptor pins may change while the accepted command owns the kernel.
        d.cfg_tokens=15;d.cfg_history_tokens=131071;d.cfg_tag=0xdeadbeef;
    }
    void finish(uint8_t status){low();check(d.done_valid&&d.done_status==status&&d.done_tag==requests,"completion status/tag");
        for(int i=0;i<7;++i){tick();low();check(d.done_valid&&d.done_status==status&&d.done_tag==requests&&!d.cfg_ready&&!d.q_ready&&!d.k_ready&&!d.v_ready&&!d.output_valid,"held completion");}
        d.done_ready=1;tick();d.done_ready=0;low();check(d.cfg_ready&&!d.busy,"completion retirement");}
    // Fault stream 0/1/2, mode 1 early/missing LAST, 2 nonfinite, 3 both,
    // mode4 F32 subnormal. Stream3 corrupts the output counter on the first
    // returned packet to exercise internal framing faults and slot retirement.
    // A correct frame is otherwise always supplied.
    std::vector<uint32_t> run(const Case &c,bool stalls=false,int fault_stream=-1,size_t fault_beat=0,int mode=0){
        begin(c.tokens,c.history);std::vector<uint32_t> out;size_t qi=0,ki=0,vi=0;bool qhold=false,khold=false,vhold=false,injected=false;
        const size_t nq=c.q.size()/8,nkv=c.k.size()/8;std::array<uint32_t,8> held{};bool stalled=false;
        for(uint64_t i=0;i<50000000;++i){
            low();if(d.done_valid){check(fault_stream>=0||out.size()==c.q.size(),"short output");
                if(fault_stream<0)check(qi==nq&&ki==nkv&&vi==nkv,"short input acceptance");
                if(fault_stream==3)check(injected,"missing output framing injection");
                quiet();finish(fault_stream<0?0:fault_stream==3?4:(mode==1||mode==3?2:3));return out;}
            if(!qhold&&qi<nq&&(!stalls||i%7!=2))qhold=true;
            if(!khold&&ki<nkv&&(!stalls||i%11!=3))khold=true;
            if(!vhold&&vi<nkv&&(!stalls||i%13!=5))vhold=true;
            d.q_valid=qhold;d.k_valid=khold;d.v_valid=vhold;
            d.q_last=qi+1==nq;d.k_last=ki+1==nkv;d.v_last=vi+1==nkv;
            if(qhold)for(int x=0;x<8;++x)d.q_data[x]=c.q[qi*8+x];
            if(khold)for(int x=0;x<4;++x)d.k_data[x]=uint32_t(c.k[ki*8+x*2])|(uint32_t(c.k[ki*8+x*2+1])<<16);
            if(vhold)for(int x=0;x<4;++x)d.v_data[x]=uint32_t(c.v[vi*8+x*2])|(uint32_t(c.v[vi*8+x*2+1])<<16);
            if(fault_stream==0&&qi==fault_beat){if(mode==1||mode==3)d.q_last=!d.q_last;if(mode>=2)d.q_data[0]=mode==4?1:mode==5?0x71800001:0x7fc00001;}
            if(fault_stream==1&&ki==fault_beat){if(mode==1||mode==3)d.k_last=!d.k_last;if(mode>=2)d.k_data[0]=(d.k_data[0]&0xffff0000)|0x7c00;}
            if(fault_stream==2&&vi==fault_beat){if(mode==1||mode==3)d.v_last=!d.v_last;if(mode>=2)d.v_data[0]=(d.v_data[0]&0xffff0000)|0x7e01;}
            d.output_ready=!stalls||i%9<4;low();
            if(fault_stream==3 && !injected && d.output_valid && d.output_ready){
                // Premature LAST, or an out-of-range packet, respectively.
                d.rootp->bonsai2_attention256__DOT__out_count=mode==1?nq-1:nq;
                injected=true;low();
            }
            if(stalled){check(d.output_valid,"lost held output");for(int x=0;x<8;++x)check(d.output_data[x]==held[x],"held output changed");}
            stalled=d.output_valid&&!d.output_ready;
            if(stalled)for(int x=0;x<8;++x)held[x]=d.output_data[x];
            if(d.output_valid&&d.output_ready){size_t b=out.size()/8;if(fault_stream!=3)check(d.output_token==b/256&&d.output_head==(b/32)%8&&d.output_beat==b%32&&bool(d.output_last)==(b+1==nq),"output coordinates");for(int x=0;x<8;++x)out.push_back(d.output_data[x]);}
            bool qf=d.q_valid&&d.q_ready,kf=d.k_valid&&d.k_ready,vf=d.v_valid&&d.v_ready;
            tick();if(qf){++qi;qhold=false;}if(kf){++ki;khold=false;}if(vf){++vi;vhold=false;}
        }check(false,"run watchdog");return out;
    }
};
static Case synthetic(unsigned t,unsigned history){
    Case c(t,history);
    for(size_t p=0;p<history+t;++p)for(size_t h=0;h<2;++h)for(size_t x=0;x<256;++x)
        c.v[p*512+h*256+x]=uint16_t(0x3800+((p*7+h*13+x)%32)*16); // varied exact half values
    return c;
}
static void read(std::ifstream &f,void *p,size_t n){f.read(static_cast<char*>(p),n);check(bool(f),"fixture read");}
int main(int argc,char **argv){
    Verilated::commandArgs(argc,argv);Sim s;unsigned exact=0,numerical=0,faults=0,model_cases=0;Metric total,official;
    for(auto pair:{std::pair<unsigned,unsigned>{1,0},{2,0},{3,2},{4,0},{5,3},{6,0},{7,1},{8,0},{1,511}}){
        auto c=synthetic(pair.first,pair.second);auto a=s.run(c),b=s.run(c,true);check(a==b,"stall changed arithmetic");
        auto ref=reference(c);Metric m;for(size_t i=0;i<a.size();++i)m.add(value(a[i]),ref[i]);
        check(m.abs<0.0002&&m.relative()<0.0002,"uniform causal attention error");
        if(pair.second==0&&pair.first==1){for(size_t i=0;i<a.size();++i)check(a[i]==bits(half(c.v[(i/256%8)/4*256+i%256])),"one-position exact");++exact;}++numerical;
    }
    // Only channel255 contributes to the score: catches a truncated128-dim tree.
    {auto c=synthetic(1,1);for(unsigned h=0;h<8;++h)c.q[h*256+255]=bits(16.f);
        for(unsigned h=0;h<2;++h)c.k[512+h*256+255]=0x3c00;
        auto a=s.run(c),b=s.run(c,true);check(a==b,"upper-half dot stall equality");auto ref=reference(c);Metric m;
        for(size_t i=0;i<a.size();++i)m.add(value(a[i]),ref[i]);check(m.relative()<0.01,"upper-half dot omitted");++numerical;}
    auto c=synthetic(1,0);
    for(int stream=0;stream<3;++stream)for(int mode=1;mode<=3;++mode)for(size_t beat:{size_t(0),size_t(17),size_t(stream?63:255)}){s.run(c,true,stream,beat,mode);++faults;}
    s.run(c,false,0,0,4);s.run(c,false,0,0,5);faults+=2;
    for(int mode:{1,2}){s.run(c,false,3,0,mode);++faults;
        auto got=s.run(c,true);auto ref=reference(c);for(size_t i=0;i<got.size();++i)check(std::abs(value(got[i])-ref[i])<0.0002,"output fault recovery without CLEAR");}
    for(auto p:{std::pair<unsigned,unsigned>{0,0},{9,0},{15,0},{1,512},{8,505},{8,131071}}){s.begin(p.first,p.second);s.finish(1);++faults;}
    // F16 subnormal input is allowed and the production widening policy is FTZ.
    c.v.assign(c.v.size(),1);auto sub=s.run(c,true);for(auto x:sub)check(x==0,"F16 subnormal widening contract");++exact;
    // Clear/reset at ingress (with K/V slots full) and while output is blocked.
    for(bool reset:{false,true})for(unsigned phase:{0u,1u,2u}){
        c=synthetic(1,0);s.begin(1,0);size_t q=0,k=0,v=0;
        for(uint64_t i=0;i<100000;++i){
            s.d.q_valid=q<256 && (phase!=0||i>20);s.d.k_valid=k<64;s.d.v_valid=v<64;
            s.d.q_last=q==255;s.d.k_last=k==63;s.d.v_last=v==63;
            for(int x=0;x<8;++x)s.d.q_data[x]=0;
            for(int x=0;x<4;++x){s.d.k_data[x]=0;s.d.v_data[x]=0x3c003c00;}
            s.low();bool qf=s.d.q_valid&&s.d.q_ready,kf=s.d.k_valid&&s.d.k_ready,vf=s.d.v_valid&&s.d.v_ready;
            bool stop=(phase==0&&i==5)||(phase==1&&q==180)||(phase==2&&s.d.output_valid);
            s.tick();q+=qf;k+=kf;v+=vf;if(stop)break;check(i+1<100000,"cancel watchdog");
        }s.cancel(reset);s.run(c,true);
    }
    if(argc>1){std::ifstream f(argv[1],std::ios::binary);check(bool(f),"fixture open");uint32_t h[3];read(f,h,sizeof(h));check(h[0]==0x41323536&&h[1]==1&&h[2]==6,"fixture header");
        for(unsigned n=0;n<h[2];++n){uint32_t ch[3];read(f,ch,sizeof(ch));check((ch[0]==3||ch[0]==23)&&ch[1]>=1&&ch[1]<=8&&ch[1]+ch[2]<=512,"fixture geometry");
            Case a(ch[1],ch[2]);a.layer=ch[0];a.official.resize(a.q.size());read(f,a.q.data(),a.q.size()*4);read(f,a.k.data(),a.k.size()*2);read(f,a.v.data(),a.v.size()*2);read(f,a.official.data(),a.official.size()*4);
            auto got=s.run(a),stalled=s.run(a,true);check(got==stalled,"model stalls changed arithmetic");auto ref=reference(a);Metric m,o;
            for(size_t i=0;i<got.size();++i){m.add(value(got[i]),ref[i]);o.add(value(got[i]),value(a.official[i]));total.add(value(got[i]),ref[i]);official.add(value(got[i]),value(a.official[i]));}
            std::printf("{\"layer\":%u,\"tokens\":%u,\"history\":%u,\"double_ftz_max_abs\":%.9g,\"double_ftz_rel_l2\":%.9g,\"official_max_abs\":%.9g,\"official_rel_l2\":%.9g,\"reference_max\":%.9g}\n",a.layer,a.tokens,a.history,m.abs,m.relative(),o.abs,o.relative(),o.maxref);
            check(m.relative()<0.01&&o.relative()<0.01,"model attention relative error exceeds 1 percent screen");++numerical;++model_cases;
        }char extra;check(!f.read(&extra,1),"fixture trailing bytes");}
    check(s.slot_pops>0&&s.slot_overlap>0&&s.slot_held>0,"missing slot schedules");
    std::printf("{\"slot_pops\":%llu,\"slot_pop_push\":%llu,\"slot_held_cycles\":%llu}\n",(unsigned long long)s.slot_pops,(unsigned long long)s.slot_overlap,(unsigned long long)s.slot_held);
    std::printf("{\"attention256\":true,\"passed\":true,\"requests\":%llu,\"exact_cases\":%u,\"numerical_cases\":%u,\"faults\":%u,\"cancellations\":%llu,\"cycles\":%llu,\"official_cases\":%u,\"official_max_abs\":%.9g,\"official_rel_l2\":%.9g,\"full_model_execution\":false}\n",(unsigned long long)s.requests,exact,numerical,faults,(unsigned long long)s.canceled,(unsigned long long)s.cycles,model_cases,official.abs,official.relative());
}
