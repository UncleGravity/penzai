// Reuse the maintained service driver, slot scoreboard and real-op fixture format.
// The runner builds this exact program against frozen parallel and folded RTL.
#define main existing_attention_suite_main
#include "../../attention256/tb.cpp"
#undef main

struct Evidence {
    FILE *file;
    unsigned cases=0;
    explicit Evidence(const char *path):file(std::fopen(path,"wb")){check(file,"evidence open");}
    void save(const Case &c,const std::vector<uint32_t>&out,bool stalls,const char *kind,uint64_t cycles){
        uint32_t h[]={++cases,c.layer,c.tokens,c.history,uint32_t(out.size())};
        check(std::fwrite(h,sizeof(h),1,file)==1,"evidence header write");
        check(std::fwrite(out.data(),4,out.size(),file)==out.size(),"evidence output write");
        std::printf("{\"case\":%u,\"kind\":\"%s\",\"layer\":%u,\"tokens\":%u,\"history\":%u,\"stalls\":%s,\"cycles\":%llu,\"values\":%zu}\n",
            cases,kind,c.layer,c.tokens,c.history,stalls?"true":"false",(unsigned long long)cycles,out.size());
    }
};
int main(int argc,char**argv){
    Verilated::commandArgs(argc,argv);check(argc==3,"usage: binary official.bin outputs.bin");
    Sim s;Evidence e(argv[2]);unsigned faults=0,model_cases=0;
    auto run=[&](const Case&c,bool stalls,const char*kind){auto start=s.cycles;auto out=s.run(c,stalls);e.save(c,out,stalls,kind,s.cycles-start);return out;};
    for(auto p:{std::pair<unsigned,unsigned>{1,0},{2,0},{3,2},{4,0},{5,3},{6,0},{7,1},{8,0},{1,511},{8,504}}){
        auto c=synthetic(p.first,p.second);
        // Nonzero mixed-sign Q/K exercise all32 partials and changing maxima.
        for(size_t i=0;i<c.q.size();i++)c.q[i]=bits(float(int(i%19)-9)/32.f);
        for(size_t i=0;i<c.k.size();i++)c.k[i]=uint16_t((i&1?0x8000:0)|0x3000|((i*13)%1024));
        auto a=run(c,false,"synthetic"),b=run(c,true,"synthetic");check(a==b,"stalls changed synthetic outputs");
    }
    {auto c=synthetic(1,1);for(unsigned h=0;h<8;h++)c.q[h*256+255]=bits(16.f);
        for(unsigned h=0;h<2;h++)c.k[512+h*256+255]=0x3c00;
        check(run(c,false,"upper_channel255")==run(c,true,"upper_channel255"),"upper channel stalls");}
    {auto c=synthetic(1,0);c.v.assign(c.v.size(),1);auto out=run(c,true,"f16_subnormal");for(auto x:out)check(x==0,"FTZ policy changed");}
    std::ifstream f(argv[1],std::ios::binary);check(bool(f),"fixture open");uint32_t h[3];read(f,h,sizeof(h));check(h[0]==0x41323536&&h[1]==1&&h[2]==6,"fixture header");
    for(unsigned n=0;n<h[2];n++){
        uint32_t ch[3];read(f,ch,sizeof(ch));Case c(ch[1],ch[2]);c.layer=ch[0];c.official.resize(c.q.size());
        check((c.layer==3||c.layer==23)&&c.tokens>=1&&c.tokens<=8&&c.tokens+c.history<=512,"fixture geometry");
        read(f,c.q.data(),c.q.size()*4);read(f,c.k.data(),c.k.size()*2);read(f,c.v.data(),c.v.size()*2);read(f,c.official.data(),c.official.size()*4);
        auto a=run(c,false,"official"),b=run(c,true,"official");check(a==b,"model stalls changed outputs");
        Metric m;for(size_t i=0;i<a.size();i++)m.add(value(a[i]),value(c.official[i]));check(m.relative()<0.01,"existing official attention screen changed");++model_cases;
    }
    char extra;check(!f.read(&extra,1),"fixture trailing bytes");
    auto c=synthetic(1,0);
    for(int stream=0;stream<3;stream++)for(int mode=1;mode<=3;mode++)for(size_t beat:{size_t(0),size_t(17),size_t(stream?63:255)}){
        auto start=s.cycles;auto out=s.run(c,true,stream,beat,mode);e.save(c,out,true,"fault",s.cycles-start);++faults;
    }
    s.run(c,false,0,0,4);s.run(c,false,0,0,5);faults+=2;
    for(auto p:{std::pair<unsigned,unsigned>{0,0},{9,0},{15,0},{1,512},{8,505},{8,131071}}){s.begin(p.first,p.second);s.finish(1);++faults;}
    // Clear/reset at ingress, Q load, score snapshot, subgroup pipeline,
    // root/final tree and blocked external output. Restart must match golden.
    auto golden=run(c,false,"recovery_golden");
    for(bool reset:{false,true})for(unsigned phase=0;phase<7;phase++){
        s.begin(1,0);size_t q=0,k=0,v=0;uint64_t tree_cycle=UINT64_MAX;
        for(uint64_t i=0;i<100000;i++){
            s.d.q_valid=q<256&&(phase!=0||i>20);s.d.k_valid=k<64;s.d.v_valid=v<64;
            s.d.q_last=q==255;s.d.k_last=k==63;s.d.v_last=v==63;
            for(int x=0;x<8;x++)s.d.q_data[x]=0;
            for(int x=0;x<4;x++){s.d.k_data[x]=0;s.d.v_data[x]=0x3c003c00;}
            s.low();
            if(s.d.rootp->bonsai2_attention256__DOT__kernel__DOT__tree_pending&&tree_cycle==UINT64_MAX)tree_cycle=i;
            bool qf=s.d.q_valid&&s.d.q_ready,kf=s.d.k_valid&&s.d.k_ready,vf=s.d.v_valid&&s.d.v_ready;
            bool stop=(phase==0&&i==5)||(phase==1&&q==180)||(phase==2&&i==tree_cycle)||
                (phase==3&&tree_cycle!=UINT64_MAX&&i==tree_cycle+5)||
                (phase==4&&tree_cycle!=UINT64_MAX&&i==tree_cycle+19)||
                (phase==5&&tree_cycle!=UINT64_MAX&&i==tree_cycle+28)||(phase==6&&s.d.output_valid);
            s.tick();q+=qf;k+=kf;v+=vf;if(stop)break;check(i+1<100000,"cancel watchdog");
        }
        s.cancel(reset);check(run(c,true,"recovery")==golden,"clear/reset retry changed arithmetic");
    }
    check(s.slot_pops&&s.slot_overlap&&s.slot_held,"missing ingress slot coverage");
    check(std::fclose(e.file)==0,"evidence close");s.d.final();
    std::printf("{\"passed\":true,\"cases\":%u,\"model_cases\":%u,\"faults\":%u,\"cancellations\":%llu,\"slot_pops\":%llu,\"slot_pop_push\":%llu,\"slot_held_cycles\":%llu,\"cycles\":%llu}\n",
        e.cases,model_cases,faults,(unsigned long long)s.canceled,(unsigned long long)s.slot_pops,(unsigned long long)s.slot_overlap,(unsigned long long)s.slot_held,(unsigned long long)s.cycles);
}
