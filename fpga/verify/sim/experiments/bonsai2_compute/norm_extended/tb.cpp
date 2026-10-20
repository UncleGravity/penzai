#include "../norm/fixture.h"

static void good(Bench&b,unsigned columns,unsigned tokens,bool l2,bool inplace,unsigned pattern){
    b.configure(tokens,inplace);b.dut.cfg_columns=columns;b.dut.cfg_l2=l2;
    b.dut.cfg_epsilon=bits(l2?1e-12f:1e-6f);
    const unsigned source=65536-tokens*columns*4,destination=inplace?source:98304-tokens*columns*4;
    b.dut.cfg_source_offset=source;b.dut.cfg_destination_offset=destination;b.dut.cfg_gamma_offset=0;
    for(auto&r:b.memory)std::fill(r.begin(),r.end(),0x7fc051a7);
    for(unsigned t=0;t<tokens;++t)for(unsigned i=0;i<columns;++i){
        float x=0;
        if(pattern==1)x=float(int((i*37+t*71)%509)-254)/131;
        if(pattern==2)x=float(int(i%7)-3)*1e-8f;
        if(pattern==3)x=float(int(i%7)-3)*1e-7f;
        if(pattern==4)x=i==columns-1?1.0001f:0;
        b.memory[1][source/4+t*columns+i]=bits(x);
    }
    if(!l2)for(unsigned i=0;i<columns;++i)b.memory[0][i]=bits(float((i*13)%127+1)/65);
    else {b.dut.cfg_gamma_region=3;b.dut.cfg_gamma_offset=131071;}
    const auto before=b.memory;auto requests=b.requests,writes=b.writes;
    b.start();
    // Deliberately mutate every descriptor bus after acceptance.
    b.dut.cfg_tag^=0x80000000;b.dut.cfg_tokens=0;b.dut.cfg_columns=0;b.dut.cfg_l2=!l2;b.dut.cfg_epsilon=0;
    b.dut.cfg_source_region=b.dut.cfg_destination_region=b.dut.cfg_gamma_region=3;
    b.dut.cfg_source_offset=b.dut.cfg_destination_offset=b.dut.cfg_gamma_offset=131071;
    require(b.finish()==0,"extended valid norm command");
    require(b.requests-requests==uint64_t(tokens)*(columns/4)*(l2?4:5),"extended norm exact read/write count");
    require(b.writes-writes==uint64_t(tokens)*(columns/4),"extended norm output beats");
    double error2=0,ref2=0,maxabs=0;
    const unsigned out=inplace?1:0;
    for(unsigned t=0;t<tokens;++t){
        double sum=0;for(unsigned i=0;i<columns;++i){float x=value(before[1][source/4+t*columns+i]);sum+=float(x*x);}
        float inverse=l2?1/std::max(std::sqrt(float(sum)),1e-6f):1/std::sqrt(float(sum/columns)+1e-6f);
        for(unsigned i=0;i<columns;++i){
            float expected=value(before[1][source/4+t*columns+i])*inverse;if(!l2)expected*=value(before[0][i]);
            float actual=value(b.memory[out][destination/4+t*columns+i]);require(std::isfinite(actual),"extended norm finite result");
            double e=double(actual)-expected;error2+=e*e;ref2+=double(expected)*expected;maxabs=std::max(maxabs,std::abs(e));
        }
    }
    for(unsigned r=0;r<2;++r)for(unsigned i=0;i<b.memory[r].size();++i)
        if(r!=out || i<destination/4 || i>=destination/4+tokens*columns)require(b.memory[r][i]==before[r][i],"extended norm canary");
    double relative=std::sqrt(error2/std::max(ref2,1e-30));require(relative<2e-4&&maxabs<1e-3,"extended RMS/L2 numerical bound");
    std::printf("norm width=%u tokens=%u l2=%u inplace=%u pattern=%u max_abs=%.9g relative_l2=%.9g\n",columns,tokens,l2,inplace,pattern,maxabs,relative);
}
int main(int argc,char**argv){
    Verilated::commandArgs(argc,argv);Bench b;b.reset();unsigned cases=0;
    for(unsigned width:{128u,256u,2048u})for(unsigned tokens:{1u,8u})for(bool l2:{false,true})for(bool inplace:{false,true})for(unsigned pattern=0;pattern<5;++pattern){good(b,width,tokens,l2,inplace,pattern);++cases;}
    for(unsigned width:{0u,127u,129u,512u,6144u,65535u,8320u,8448u,10240u,16512u,33024u,34816u}){b.configure();b.dut.cfg_columns=width;b.rejected(3);}
    for(bool l2:{false,true}){
        b.configure();b.dut.cfg_columns=128;b.dut.cfg_l2=l2;b.dut.cfg_epsilon=bits(l2?1e-12f:1e-6f);b.dut.cfg_source_offset=65536-16;b.rejected(2);
        b.configure(1,true);b.dut.cfg_columns=128;b.dut.cfg_l2=l2;b.dut.cfg_destination_offset=16;b.rejected(3);
        b.configure();b.dut.cfg_columns=256;b.dut.cfg_l2=l2;b.dut.cfg_epsilon=bits(-1);b.rejected(3);
        for(unsigned fault=1;fault<=3;++fault){b.configure();b.populate(1);b.dut.cfg_columns=128;b.dut.cfg_l2=l2;b.fault=fault;b.fault_request=b.requests+3;b.start();require(b.finish()==5,"extended memory error");}
        b.fault=0;
    }
    // Preserve full descriptor capture, rejection priority and the CHECK fence.
    for(unsigned kind=0;kind<3;++kind){
        b.configure();b.dut.cfg_columns=kind==0?8320:128;
        b.dut.cfg_source_offset=kind==2?65520:65524;
        const auto requests=b.requests;const auto before=b.memory;b.start();
        require(!b.dut.mem_req_valid&&!b.dut.done_valid&&!b.dut.cfg_ready,"CHECK must precede I/O and completion");
        b.dut.cfg_columns=128;b.dut.cfg_source_offset=0;b.dut.cfg_epsilon=bits(1e-6f);
        require(b.finish()==(kind==0?3:kind==1?1:2),"captured CHECK status priority");
        require(b.requests==requests&&b.memory==before,"CHECK rejection performed I/O");
    }
    for(bool invalid:{false,true}){
        b.configure();b.dut.cfg_columns=invalid?8320:128;const auto requests=b.requests;b.start();
        require(!b.dut.mem_req_valid&&!b.dut.done_valid,"pre-CLEAR CHECK fence");
        b.dut.clear=1;b.tick();b.dut.clear=0;
        for(unsigned i=0;i<4;++i){b.tick();require(b.dut.cfg_ready&&!b.dut.busy&&!b.dut.done_valid&&b.requests==requests,"CLEAR in CHECK retained work");}
    }
    // Cancel an owned source response and then immediately reuse both modes.
    b.configure();b.populate(1);b.dut.cfg_columns=128;b.dut.cfg_l2=1;b.start();while(!b.pending)b.tick();
    b.dut.clear=1;b.tick();b.dut.clear=0;b.tick();require(!b.pending&&b.dut.cfg_ready&&!b.dut.done_valid,"extended cancel");
    good(b,128,1,true,false,1);good(b,256,1,false,false,1);
    std::printf("PASS extended normalization numeric_cases=%u descriptor_negatives=21 memory_faults=6 cancellation=3 check_cancellations=2\n",cases+2);
}
