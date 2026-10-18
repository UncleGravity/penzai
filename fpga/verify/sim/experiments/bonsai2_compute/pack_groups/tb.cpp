#include "../fixture.h"
int main(int argc,char**argv){
    Verilated::commandArgs(argc,argv);check(argc==3,"pack-groups MODEL CAPTURES");llama_backend_init();Simulation s(bd::Protocol::extended_q8_v2);GroupedMatmuls cpu;
    uint64_t cases=0,records=0;
    auto run=[&](unsigned columns,unsigned tokens,unsigned token,unsigned block,unsigned region){
        s.initialize();Vec input(size_t(columns)*tokens);
        for(size_t i=0;i<input.size();++i)input[i]=float(int((i*719+block*17)%8191)-4095)/1024;
        s.write(0,98304-input.size()*4,input.data(),input.size()*4);
        Descriptor d;d.op=2;d.columns=columns;d.tokens=tokens;d.first_token=token;d.first_block=block;d.source_region=0;d.source=98304-input.size()*4;d.destination_region=region;
        auto expected=quantize(input,cpu);s.run(d);
        for(unsigned t=0;t<tokens;++t){auto result=s.read(region,(t+token)*s.q8_row_bytes+block*34,columns/32*34,true);check(std::equal(result.begin(),result.end(),expected.begin()+t*columns/32*34),"selected Q8 block interval exact CPU bytes");std::copy(result.begin(),result.end(),s.expected[region].begin()+(t+token)*s.q8_row_bytes+block*34);}
        s.verifyUntouched();++cases;records+=tokens*columns/32;
    };
    for(unsigned region:{2u,3u})for(unsigned block:{0u,15u,16u,48u,63u,64u,191u,192u,239u,240u})run(512,1,7,block,region);
    run(512,8,0,48,2);run(512,4,4,240,3);run(2048,8,0,192,3);run(6144,4,4,64,2);
    for(unsigned columns:{512u,2048u,6144u})for(unsigned block:{257-columns/32,255u}){
        Descriptor d;d.op=2;d.columns=columns;d.first_block=block;d.source_region=0;d.destination_region=2;
        auto before=s.reads+s.writes;s.run(d,nullptr,3);check(s.reads+s.writes==before,"overflowing Q8 interval touched memory");++cases;
    }
    std::printf("PASS grouped Q8 packing cases=%llu exact_records=%llu native_arena_canaries=1 stalls=%u\n",(unsigned long long)cases,(unsigned long long)records,s.stalls);llama_backend_free();
}
