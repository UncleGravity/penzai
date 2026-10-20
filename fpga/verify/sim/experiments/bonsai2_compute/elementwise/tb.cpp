#include "Vbonsai2_elementwise.h"
#include "../raw_fixture.h"
#include "../gdn/oracle.h"

struct Sim:RawScratchBench<Vbonsai2_elementwise>{
    uint64_t cases=0,values=0,cancelled=0;double max_error[5]{};
    void configure(unsigned op=0,unsigned n=128,unsigned alias=0){
        dut.cfg_tag=unsigned(cases+1);dut.cfg_op=op;dut.cfg_count=n;
        dut.cfg_source_region=0;dut.cfg_source_offset=0;
        dut.cfg_aux_region=op==2?0:1;dut.cfg_aux_offset=0;
        dut.cfg_destination_region=alias==2?1:0;dut.cfg_destination_offset=alias?0:32768;
    }
    void populate(unsigned n){
        for(auto&r:memory)std::fill(r.begin(),r.end(),0x7fc0cafe);
        for(unsigned i=0;i<n;++i){memory[0][i]=bits(float(int((i*1337)%65537)-32768)/1024);memory[1][i]=bits(float(int((i*719)%8191)-4095)/1024);}
    }
    void good(unsigned op,unsigned n,unsigned alias=0,bool boundary=false){
        configure(op,n,alias);populate(n);
        if(boundary){dut.cfg_source_offset=98304-n*4;std::copy_n(memory[0].begin(),n,memory[0].end()-n);dut.cfg_destination_region=1;dut.cfg_destination_offset=65536-n*4;}
        auto before=memory;unsigned sr=dut.cfg_source_region,so=dut.cfg_source_offset/4,ar=dut.cfg_aux_region,ao=dut.cfg_aux_offset/4,dr=dut.cfg_destination_region,offset=dut.cfg_destination_offset/4;
        const uint64_t old_requests=requests,old_writes=writes;start();
        // All descriptor fields become unrelated immediately after acceptance.
        dut.cfg_op=7;dut.cfg_count=32767;dut.cfg_source_region=3;dut.cfg_aux_region=3;dut.cfg_destination_region=3;
        dut.cfg_source_offset=dut.cfg_aux_offset=dut.cfg_destination_offset=131071;dut.cfg_tag=0;
        require(finish()==0,"elementwise good status");
        require(writes-old_writes==n/4 && requests-old_requests==(op==2?2:3)*(n/4),"elementwise traffic count");
        for(unsigned i=0;i<n;++i){
            uint32_t a=before[sr][so+i],b=before[ar][ao+i],actual=memory[dr][offset+i];
            if(op<=1){uint32_t expected=op==0?gdn_test::add(a,b):gdn_test::multiply(a,b);require(actual==expected,"exact integer leaf arithmetic");}
            double x=value(a),y=value(b),expected=op==0?x+y:op==1?x*y:op==2?x/(1+std::exp(-x)):op==3?x*y/(1+std::exp(-x)):y/(1+std::exp(-x));
            double error=std::abs(value(actual)-expected);max_error[op]=std::max(max_error[op],error);
            require(std::isfinite(value(actual)) && error<0.0006,"elementwise numerical bound");++values;
        }
        for(unsigned r=0;r<2;++r)for(unsigned i=0;i<memory[r].size();++i)if(r!=dr || i<offset || i>=offset+n)require(memory[r][i]==before[r][i],"elementwise canary");++cases;
    }
    void reject(unsigned status){auto before=memory;auto count=requests;start();require(finish()==status,"elementwise reject status");require(requests==count && before==memory,"descriptor touched memory");++cases;}
};
int main(int argc,char**argv){
    Verilated::commandArgs(argc,argv);Sim s;s.reset();
    for(unsigned op=0;op<5;++op)for(unsigned n:{4u,128u,512u,2048u,6144u})for(unsigned alias=0;alias<3;++alias)s.good(op,n,alias);
    for(unsigned op=0;op<5;++op)s.good(op,128,0,true);
    // The longest legal span fills Query and aliases its source. MUL/ADD use
    // one shared Query input for both operands so the smaller R arena is irrelevant.
    for(unsigned op:{0u,1u,2u,3u,4u}){
        s.configure(op,24576,1);for(auto&r:s.memory)std::fill(r.begin(),r.end(),bits(0.25f));
        s.dut.cfg_aux_region=0;s.start();require(s.finish()==0,"full Query span");++s.cases;
    }
    for(unsigned op:{5u,6u,7u}){s.configure(op);s.reject(3);}
    for(unsigned n:{0u,1u,3u,24577u,32767u}){s.configure(0,n);s.reject(3);}
    for(unsigned region:{2u,3u}){s.configure();s.dut.cfg_source_region=region;s.reject(3);s.configure();s.dut.cfg_aux_region=region;s.reject(3);s.configure();s.dut.cfg_destination_region=region;s.reject(3);}
    s.configure(2);s.dut.cfg_aux_region=1;s.reject(3);
    s.configure(2);s.dut.cfg_aux_offset=16;s.reject(3);
    s.configure();s.dut.cfg_destination_offset=16;s.reject(3);
    s.configure();s.dut.cfg_destination_region=1;s.dut.cfg_destination_offset=16;s.reject(3);
    for(unsigned port=0;port<3;++port){s.configure();if(port==0)s.dut.cfg_source_offset=1;if(port==1)s.dut.cfg_aux_offset=1;if(port==2)s.dut.cfg_destination_offset=32769;s.reject(1);}
    for(unsigned port=0;port<3;++port){s.configure();if(port==0)s.dut.cfg_source_offset=98288;if(port==1)s.dut.cfg_aux_offset=65520;if(port==2)s.dut.cfg_destination_offset=98288;s.reject(2);}
    for(unsigned op=0;op<5;++op)for(unsigned operand=0;operand<(op==2?1u:2u);++operand)for(uint32_t bad:{1u,0x80000001u,0x7f800000u,0xff800000u,0x7fc00001u}){
        s.configure(op);s.populate(128);s.memory[operand][3]=bad;auto before=s.memory;s.start();require(s.finish()==4,"bad operand status");require(s.memory==before,"bad first beat wrote memory");++s.cases;
    }
    for(unsigned op:{0u,1u,3u,4u}){
        s.configure(op);s.populate(128);s.memory[0][0]=bits(32);s.memory[1][0]=0x7f7fffff;
        auto before=s.memory;auto writes=s.writes;s.start();require(s.finish()==8,"saturated result status");
        require(s.memory==before && s.writes==writes,"bad first result escaped private storage");++s.cases;
        // Recover without CLEAR: every successful beat must replace failed
        // private results before they can reach scratch memory.
        s.good(op,128);
    }
    for(unsigned fault=1;fault<=4;++fault){s.configure();s.populate(128);s.fault=fault;s.fault_request=s.requests+(fault==4?3:1);s.start();require(s.finish()==5,"scratch failure status");s.fault=0;s.fault_request=0;++s.cases;}
    for(unsigned op=0;op<5;++op)for(unsigned age:{1u,7u,18u,29u,44u,70u})for(bool reset:{false,true}){
        s.configure(op);s.populate(128);s.start();for(unsigned i=0;i<age;++i)s.tick();
        if(reset)s.dut.rst_n=0;else s.dut.clear=1;s.tick();require(!s.dut.done_valid&&!s.dut.mem_req_valid&&!s.dut.cfg_ready,"clear ports");
        s.dut.rst_n=1;s.dut.clear=0;s.tick();for(unsigned i=0;i<40;++i){s.tick();require(!s.dut.done_valid,"stale canceled result");}++s.cancelled;s.good(op,128);
    }
    std::printf("PASS Bonsai2 elementwise cases=%llu checked_values=%llu cancellations=%llu requests=%llu cycles=%llu max_abs=[%.9g,%.9g,%.9g,%.9g,%.9g]\n",(unsigned long long)s.cases,(unsigned long long)s.values,(unsigned long long)s.cancelled,(unsigned long long)s.requests,(unsigned long long)s.cycle,s.max_error[0],s.max_error[1],s.max_error[2],s.max_error[3],s.max_error[4]);
}
