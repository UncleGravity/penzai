#include "Vbonsai2_attention.h"
#include "verilated.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>
static void check(bool b,const char*s){if(!b){std::fprintf(stderr,"FAIL %s\n",s);std::exit(1);}}
static uint32_t bits(float f){uint32_t u;std::memcpy(&u,&f,4);return u;}
static float value(uint32_t u){float f;std::memcpy(&f,&u,4);return f;}
static float half(uint16_t h){unsigned e=(h>>10)&31;check(e!=31,"finite oracle half");return value((uint32_t(h&0x8000)<<16)|(e?((e+112)<<23)|(uint32_t(h&1023)<<13):0));}
struct Case{unsigned layer=0,tokens,history;std::vector<uint32_t>q,official;std::vector<uint16_t>k,v;
    Case(unsigned t=1,unsigned h=0):tokens(t),history(h),q(t*2048),k((t+h)*512),v((t+h)*512){for(size_t i=0;i<v.size();++i)v[i]=uint16_t(0x3800+((i*7+i/512*13)%32)*16);}};
struct Metric{double absolute=0,sq=0,ref=0,maximum=0;uint64_t count=0;
    void add(double a,double b){check(std::isfinite(a)&&std::isfinite(b),"nonfinite output");absolute=std::max(absolute,std::abs(a-b));sq+=(a-b)*(a-b);ref+=b*b;maximum=std::max(maximum,std::abs(b));++count;}
    double relative()const{return std::sqrt(sq/std::max(ref,1e-30));}};
static std::vector<double> reference(const Case&c){std::vector<double>out(c.tokens*2048),score(c.tokens+c.history);
    for(unsigned t=0;t<c.tokens;++t)for(unsigned h=0;h<8;++h){double maximum=-INFINITY,denom=0;
        for(unsigned p=0;p<=c.history+t;++p){double dot=0;for(unsigned x=0;x<256;++x)dot+=double(value(c.q[t*2048+h*256+x]))*half(c.k[p*512+(h/4)*256+x]);score[p]=dot/16;maximum=std::max(maximum,score[p]);}
        for(unsigned p=0;p<=c.history+t;++p){score[p]=std::exp(score[p]-maximum);denom+=score[p];}
        for(unsigned x=0;x<256;++x){double sum=0;for(unsigned p=0;p<=c.history+t;++p)sum+=score[p]*half(c.v[p*512+(h/4)*256+x]);out[t*2048+h*256+x]=sum/denom;}
    }return out;}
struct Sim{
    Vbonsai2_attention d;Case input;
    std::array<std::vector<uint32_t>,2>memory{std::vector<uint32_t>(24576),std::vector<uint32_t>(16384)},before;
    unsigned source=0,dest=1,source_offset=0,dest_offset=0;
    uint64_t kbase=0x100000,vbase=0x200000,cycles=0,cases=0,cancels=0,total_scratch=0,total_reader=0,quarantine=0;
    unsigned tag=0,scratch_count=0,reader_count=0,reader_beats=0,writes=0,reader_state=0,reader_delay=0,row_beat=0;
    unsigned scratch_fault_at=0,scratch_fault_kind=0,read_fault_at=0,read_fault_kind=0,terminal_fault_at=0,terminal_fault_kind=0,active_terminal=0;
    unsigned scratch_delay=0,scratch_status=0,scratch_tag=0;std::array<uint32_t,9>response{},held_data{};
    bool pending=false,stalls=false,last_cfg=false,held_mem=false,held_cmd=false;
    uint64_t held_control=0,held_address=0,active_address=0;
    Sim(){d.rst_n=0;step();step();d.rst_n=1;step();}
    void low(){d.clk=0;d.eval();}
    void step(){
        if(!d.rst_n){reader_state=0;pending=false;held_mem=held_cmd=false;}
        if(d.clear){pending=false;held_mem=held_cmd=false;}
        low();if(d.read_abort&&reader_state&&reader_state!=4){reader_state=4;reader_delay=9;}
        d.read_cmd_ready=d.rst_n&&!d.read_abort&&reader_state==0&&(!stalls||cycles%5!=1);
        d.read_busy=reader_state==1||reader_state==2||reader_state==4;
        d.read_valid=reader_state==2;d.read_done_valid=reader_state==3;
        d.read_done_error=active_terminal==6||active_terminal==7;d.read_done_status=d.read_done_error?9:0;
        d.read_error=0;d.read_last=row_beat==63;for(unsigned i=0;i<16;++i)d.read_data[i]=0;
        if(reader_state==2){bool isv=active_address>=vbase&&active_address<vbase+uint64_t(input.tokens+input.history)*1024;
            uint64_t base=isv?vbase:kbase;check(active_address>=base,"reader address ownership");const auto&data=isv?input.v:input.k;
            size_t off=(active_address-base)/2+row_beat*8;check(off+8<=data.size(),"reader payload bounds");
            for(unsigned i=0;i<4;++i)d.read_data[i]=uint32_t(data[off+i*2])|(uint32_t(data[off+i*2+1])<<16);
            if(reader_beats+1==read_fault_at){if(read_fault_kind==1)d.read_error=1;else if(read_fault_kind==2)d.read_last=!d.read_last;else if(read_fault_kind==3)d.read_data[4]=1;else d.read_data[0]=0x7e007e00;}
        }
        d.mem_req_ready=d.rst_n&&!d.clear&&!pending&&(!stalls||cycles%7>=2);
        d.mem_rsp_valid=d.rst_n&&!d.clear&&pending&&scratch_delay==0;d.mem_rsp_tag=scratch_tag;d.mem_rsp_status=scratch_status;
        for(unsigned i=0;i<9;++i)d.mem_rsp_data[i]=response[i];low();
        if(held_cmd&&!d.read_abort)check(d.read_cmd_valid&&d.read_cmd_base_addr==held_address,"held DDR command");
        held_cmd=d.read_cmd_valid&&!d.read_cmd_ready;held_address=d.read_cmd_base_addr;
        if(held_mem&&!d.read_abort){check(d.mem_req_valid&&d.mem_req_control==held_control,"held scratch command");for(unsigned i=0;i<9;++i)check(d.mem_req_data[i]==held_data[i],"held scratch payload");}
        held_mem=d.mem_req_valid&&!d.mem_req_ready;held_control=d.mem_req_control;for(unsigned i=0;i<9;++i)held_data[i]=d.mem_req_data[i];
        last_cfg=d.cfg_valid&&d.cfg_ready;bool cmd=d.read_cmd_valid&&d.read_cmd_ready,beat=d.read_valid&&d.read_ready,term=d.read_done_valid&&d.read_done_ready;
        bool req=d.mem_req_valid&&d.mem_req_ready,rsp=d.mem_rsp_valid&&d.mem_rsp_ready;uint64_t addr=d.read_cmd_base_addr,control=d.mem_req_control;
        std::array<uint32_t,9>payload{};for(unsigned i=0;i<9;++i)payload[i]=d.mem_req_data[i];
        if(cmd)check(d.read_cmd_port_mask==1&&d.read_cmd_port_beats==64&&!pending&&scratch_count==input.tokens*512,"DDR command count/phase");
        d.clk=1;d.eval();++cycles;
        if(reader_state==4){if(reader_delay)--reader_delay;else reader_state=0;}
        else if(reader_state==1){if(reader_delay)--reader_delay;else reader_state=active_terminal==7||active_terminal==8?3:2;}
        else if(beat){++reader_beats;if(row_beat==63)reader_state=3;else{++row_beat;reader_state=1;reader_delay=stalls?cycles%3:0;}}
        else if(term)reader_state=0;
        if(cmd){check(addr==(reader_count%2?vbase:kbase)+uint64_t(reader_count/2)*1024,"DDR row order/address");
            ++reader_count;++total_reader;active_address=addr;row_beat=0;active_terminal=reader_count==terminal_fault_at?terminal_fault_kind:0;reader_state=1;reader_delay=stalls?cycles%6+1:0;}
        if(rsp)pending=false;else if(pending&&scratch_delay)--scratch_delay;
        if(req){++scratch_count;++total_scratch;check(!pending&&reader_state==0,"scratch/DDR exclusive ownership");
            unsigned r=(control>>58)&3,a=(control>>32)&0x1ffff;bool write=(control>>60)&1;
            check((control>>61)==0&&((control>>49)&0x1ff)==0&&uint32_t(control)==tag&&r<2&&a+16<=memory[r].size()*4,"scratch canonical fields/bounds");
            response.fill(0);scratch_status=0;scratch_tag=tag;
            if(!write){check(scratch_count<=input.tokens*512&&r==source&&a==source_offset+(scratch_count-1)*16,"Q address/order");for(auto x:payload)check(x==0,"read payload zero");std::copy_n(memory[r].data()+a/4,4,response.begin());}
            else{check(scratch_count>input.tokens*512&&reader_count==(input.history+input.tokens)*2,"output before Q/KV complete");check(r==dest&&a==dest_offset+writes*16,"output address/order");++writes;
                for(unsigned i=4;i<9;++i)check(payload[i]==0,"write padding");std::copy_n(payload.begin(),4,memory[r].begin()+a/4);}
            if(scratch_count==scratch_fault_at){if(scratch_fault_kind==1)scratch_status=7;else if(scratch_fault_kind==2)scratch_tag^=1;else response[8]=1;}
            pending=true;scratch_delay=stalls?cycles%4+1:0;
        }
    }
    void setup(const Case&c){input=c;for(unsigned r=0;r<2;++r)for(size_t i=0;i<memory[r].size();++i)memory[r][i]=0x41aa0000^(r<<17)^uint32_t(i*31);
        std::copy(input.q.begin(),input.q.end(),memory[source].begin()+source_offset/4);before=memory;
        d.cfg_tokens=c.tokens;d.cfg_history_tokens=c.history;d.cfg_source_region=source;d.cfg_destination_region=dest;
        d.cfg_source_offset=source_offset;d.cfg_destination_offset=dest_offset;d.cfg_k_address=kbase;d.cfg_v_address=vbase;
    }
    void start(){check(!pending&&reader_state==0,"launch ownership");scratch_count=reader_count=reader_beats=writes=0;d.done_ready=0;d.cfg_tag=++tag;d.cfg_valid=1;
        for(unsigned age=0;;++age){check(age<30,"cfg watchdog");step();if(last_cfg)break;}d.cfg_valid=0;
        d.cfg_tokens=0;d.cfg_history_tokens=131071;d.cfg_source_offset=131071;d.cfg_destination_offset=131071;d.cfg_k_address=d.cfg_v_address=0;d.cfg_tag=0xdeadbeef;
    }
    std::vector<uint32_t>finish(unsigned status=0){
        for(unsigned age=0;!d.done_valid;++age){if(age==30000000)std::fprintf(stderr,"watchdog tag%u scratch%u reader%u beat%u state%u\n",tag,scratch_count,reader_count,row_beat,reader_state);check(age<30000000,"attention watchdog");step();low();}
        if(d.done_status!=status)std::fprintf(stderr,"status tag%u expected%u got%u scratch%u reader%u\n",tag,status,unsigned(d.done_status),scratch_count,reader_count);
        check(d.done_status==status&&d.done_tag==tag&&!pending&&reader_state==0,"completion status/drain");
        for(unsigned i=0;i<7;++i){step();low();check(d.done_valid&&d.done_status==status&&d.done_tag==tag&&!d.cfg_ready&&!d.mem_req_valid&&!d.read_cmd_valid,"held done");}
        for(unsigned r=0;r<2;++r)for(size_t i=0;i<memory[r].size();++i)if(r!=dest||i<dest_offset/4||i>=dest_offset/4+input.tokens*2048)check(memory[r][i]==before[r][i],"arena canary");
        if(!status)check(scratch_count==input.tokens*1024&&writes==input.tokens*512&&reader_count==2*(input.tokens+input.history)&&reader_beats==reader_count*64,"successful traffic extent");
        std::vector<uint32_t>out(memory[dest].begin()+dest_offset/4,memory[dest].begin()+dest_offset/4+input.tokens*2048);
        d.done_ready=1;step();d.done_ready=0;low();check(!d.done_valid&&!d.busy,"completion release");++cases;return out;
    }
    std::vector<uint32_t>run(const Case&c,unsigned status=0){setup(c);start();return finish(status);}
    void cancel(bool reset){auto saved=memory;d.clear=!reset;d.rst_n=!reset;step();d.clear=0;d.rst_n=1;
        for(unsigned i=0;i<40;++i){step();low();check(!d.done_valid&&!d.mem_req_valid&&!d.read_cmd_valid,"canceled traffic");if(reader_state){++quarantine;check(!d.cfg_ready,"admitted while draining");}if(d.cfg_ready)break;check(i+1<40,"cancel watchdog");}
        check(saved==memory&&!pending&&reader_state==0&&d.cfg_ready,"cancellation ownership/payload");++cancels;
    }
};
static void read(std::ifstream&f,void*p,size_t n){f.read(static_cast<char*>(p),n);check(bool(f),"fixture read");}
int main(int argc,char**argv){Verilated::commandArgs(argc,argv);Sim s;Metric official;unsigned actual=0;
    for(unsigned t=1;t<=8;++t){Case c(t,t%3);s.stalls=false;auto a=s.run(c);s.stalls=true;auto b=s.run(c);check(a==b,"stall changed outputs");auto ref=reference(c);Metric m;for(size_t i=0;i<a.size();++i)m.add(value(a[i]),ref[i]);check(m.relative()<.0002,"uniform causal arithmetic");}
    {Case c(1,511);auto a=s.run(c);auto ref=reference(c);Metric m;for(size_t i=0;i<a.size();++i)m.add(value(a[i]),ref[i]);check(m.relative()<.0002,"KV512 arithmetic");}
    Case c(1,1);for(unsigned h=0;h<8;++h)c.q[h*256+255]=bits(16.f);for(unsigned h=0;h<2;++h)c.k[512+h*256+255]=0x3c00;
    auto base=s.run(c);s.dest=0;s.dest_offset=0;check(s.run(c)==base,"inplace output");s.dest_offset=8192;check(s.run(c)==base,"disjoint same arena");
    s.source=1;s.source_offset=65536-8192;s.dest=0;s.dest_offset=98304-8192;check(s.run(c)==base,"exact-end relocation");s.source=0;s.source_offset=0;s.dest=1;s.dest_offset=0;
    auto oldk=s.kbase,oldv=s.vbase;s.kbase=(uint64_t(1)<<40)-2048;s.vbase=0x100000;check(s.run(c)==base,"40bit exact end");s.kbase=oldk;s.vbase=oldv;
    for(unsigned kind=0;kind<20;++kind){s.setup(Case());unsigned status=3;
        switch(kind){case 0:s.d.cfg_tokens=0;break;case 1:s.d.cfg_tokens=9;break;case 2:s.d.cfg_history_tokens=512;break;case 3:s.d.cfg_source_region=2;break;case 4:s.d.cfg_destination_region=3;break;
            case 5:s.d.cfg_k_address=0;break;case 6:s.d.cfg_v_address=0;break;case 7:s.d.cfg_v_address=s.kbase+16;break;
            case 8:s.d.cfg_destination_region=0;s.d.cfg_destination_offset=16;break;
            case 9:case 10:case 11:case 12:s.d.cfg_source_offset=1u<<(kind-9);status=1;break;
            case 13:s.d.cfg_destination_offset=8;status=1;break;case 14:s.d.cfg_k_address|=1;status=1;break;case 15:s.d.cfg_v_address|=8;status=1;break;
            case 16:s.d.cfg_source_offset=98304-8192+16;status=2;break;case 17:s.d.cfg_destination_offset=65536-8192+16;status=2;break;
            case 18:s.d.cfg_k_address=(uint64_t(1)<<40)-1024+16;status=2;break;case 19:s.d.cfg_v_address=uint64_t(1)<<40;status=2;break;}
        s.start();s.finish(status);check(s.scratch_count==0&&s.reader_count==0,"invalid cfg I/O");}
    for(unsigned at:{1u,257u,512u,513u,769u,1024u})for(unsigned kind=1;kind<=3;++kind){s.scratch_fault_at=at;s.scratch_fault_kind=kind;s.run(Case(),5);check(s.scratch_count==at,"scratch fault extra request");}s.scratch_fault_at=0;
    for(unsigned at:{1u,32u,64u,65u,128u})for(unsigned kind=1;kind<=4;++kind){s.read_fault_at=at;s.read_fault_kind=kind;s.run(Case(),kind==4?0x13:0x23);}s.read_fault_at=0;
    for(unsigned at:{1u,2u})for(unsigned kind:{6u,7u,8u}){s.terminal_fault_at=at;s.terminal_fault_kind=kind;s.run(Case(),kind==8?0x22:0x29);check(s.reader_count==at,"terminal error extra command");}s.terminal_fault_at=0;
    for(unsigned index:{0u,8u,2040u})for(unsigned q:{1u,0x7fc00000u,0x71800001u}){Case bad;bad.q[index]=q;s.run(bad,0x13);}
    for(bool reset:{false,true})for(unsigned phase=0;phase<6;++phase){s.setup(Case(2));s.start();
        for(unsigned age=0;;++age){check(age<300000,"cancel phase watchdog");s.step();bool stop=phase==0||
            (phase==1&&s.pending)||(phase==2&&s.reader_state==1)||(phase==3&&s.reader_state==2&&s.row_beat>20)||
            (phase==4&&s.writes>5&&s.pending)||(phase==5&&s.d.done_valid);if(stop)break;}
        s.cancel(reset);s.run(Case());}
    if(argc>1){std::ifstream f(argv[1],std::ios::binary);check(bool(f),"fixture open");uint32_t header[3];read(f,header,sizeof(header));check(header[0]==0x41323536&&header[1]==1&&header[2]==6,"fixture header");
        for(unsigned n=0;n<header[2];++n){uint32_t h[3];read(f,h,sizeof(h));Case a(h[1],h[2]);a.layer=h[0];a.official.resize(a.q.size());
            read(f,a.q.data(),a.q.size()*4);read(f,a.k.data(),a.k.size()*2);read(f,a.v.data(),a.v.size()*2);read(f,a.official.data(),a.official.size()*4);
            s.stalls=false;auto got=s.run(a);s.stalls=true;check(s.run(a)==got,"real model stalls changed output");Metric m;auto ref=reference(a);Metric r;
            for(size_t i=0;i<got.size();++i){m.add(value(got[i]),value(a.official[i]));official.add(value(got[i]),value(a.official[i]));r.add(value(got[i]),ref[i]);}
            check(m.relative()<.01&&r.relative()<.01,"official numeric screen");++actual;
            std::printf("{\"layer\":%u,\"tokens\":%u,\"history\":%u,\"official_max_abs\":%.9g,\"official_relative_l2\":%.9g,\"reference_max\":%.9g}\n",a.layer,a.tokens,a.history,m.absolute,m.relative(),m.maximum);
        }char extra;check(!f.read(&extra,1),"fixture trailing data");}
    check(s.quarantine>0,"no reader quarantine exercised");
    std::printf("{\"attention_memory\":true,\"passed\":true,\"cases\":%llu,\"cancellations\":%llu,\"reader_quarantine_cycles\":%llu,\"scratch_commands\":%llu,\"reader_commands\":%llu,\"cycles\":%llu,\"official_cases\":%u,\"official_values\":%llu,\"official_max_abs\":%.9g,\"official_relative_l2\":%.9g,\"full_model_execution\":false}\n",(unsigned long long)s.cases,(unsigned long long)s.cancels,(unsigned long long)s.quarantine,(unsigned long long)s.total_scratch,(unsigned long long)s.total_reader,(unsigned long long)s.cycles,actual,(unsigned long long)official.count,official.absolute,official.relative());
}
