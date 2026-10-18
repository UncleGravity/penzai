// Full6144-column FFN-down matrix using real model weights and reconstructed
// official-input FFN activations. The tested device stages are pack + Q2 GEMM;
// CPU reconstruction does not count as upstream hardware execution.
#include "../fixture.h"

static Vec downInput(ModelWeights&w,const Vec&inputs,unsigned position,unsigned tokens){
    auto norm=w.floatsRole("post_attention_norm.weight");
    auto gate=w.matrixRole("ffn_gate.weight"),up=w.matrixRole("ffn_up.weight");
    Vec x(size_t(tokens)*2048),g(size_t(tokens)*6144),u(g.size());
    for(unsigned t=0;t<tokens;++t)b2::arithmetic::rms(inputs.data()+(position+t)*2048,norm.data,x.data()+t*2048,2048,1e-6f);
    for(size_t i=0;i<x.size();i+=512)b2::arithmetic::rotateBlock(x.data()+i,x.data()+i,w.signs.data()+i%2048);
    GroupedMatmuls cpu;auto q8=quantize(x,cpu);
    check(GroupedMatmuls::projectQ2(&cpu,gate,q8.data(),2176,tokens,0,6144,g.data(),6144),"FFN gate CPU reconstruction");
    check(GroupedMatmuls::projectQ2(&cpu,up,q8.data(),2176,tokens,0,6144,u.data(),6144),"FFN up CPU reconstruction");
    for(size_t i=0;i<g.size();++i)g[i]=b2::arithmetic::silu(g[i])*u[i];
    auto id=gguf_find_key(w.meta,"prism.hadamard.sign_values");
    check(id>=0,"wide sign metadata");const auto*signs=static_cast<const int32_t*>(gguf_get_arr_data(w.meta,id));
    Vec s(signs+2048,signs+8192);
    for(size_t i=0;i<g.size();i+=512)b2::arithmetic::rotateBlock(g.data()+i,g.data()+i,s.data()+i%6144);
    return g;
}
static void runCase(Simulation&s,ModelWeights&w,const Vec&inputs,unsigned position,unsigned tokens,unsigned region){
    auto matrix=w.matrixRole("ffn_down.weight");check(matrix.input_width==6144&&matrix.output_width==2048,"FFN-down model geometry");
    auto x=downInput(w,inputs,position,tokens);s.initialize();s.profile={};s.weight_beats=0;
    const std::string prefix="layer"+std::to_string(w.layer)+"-tokens"+std::to_string(tokens);
    const size_t q8bytes=192*34;
    std::vector<uint8_t>packed(size_t(tokens)*q8bytes);
    uint64_t pack_cycles=0,projection_cycles=0;
    Descriptor d;d.op=2;d.columns=6144;d.source_region=0;d.destination_region=region;
    for(unsigned first=0;first<tokens;first+=4){
        d.tokens=std::min(4u,tokens-first);d.first_token=first;
        s.write(0,0,x.data()+first*6144,size_t(d.tokens)*6144*4);
        pack_cycles+=s.run(d);
        for(unsigned t=first;t<first+d.tokens;++t){
            auto row=s.read(region,t*s.q8_row_bytes,q8bytes,true);std::copy(row.begin(),row.end(),packed.begin()+t*q8bytes);
        }
    }
    GroupedMatmuls cpu;auto cpupacked=quantize(x,cpu);auto actualf32=dequantize(packed),cpuf32=dequantize(cpupacked);
    Metric packing;packing.add(actualf32.data(),cpuf32.data(),actualf32.size());check(packing.relative()<1e-3,"wide Q8 characterization");
    const auto*trait=ggml_get_type_traits_cpu(GGML_TYPE_Q2_0);check(trait&&trait->vec_dot,"wide CPU dot");
    Metric projection;Vec outputs(size_t(tokens)*2048);uint64_t exact=0;
    for(unsigned row=0;row<2048;row+=16){
        bp::WideWeights stream;check(bp::pack(matrix,row,stream),"wide selected row packing");
        d.op=3;d.columns=6144;d.tokens=tokens;d.first_token=0;d.source_region=region;d.destination_region=0;d.destination=row*4;d.stride=8192;
        std::array<unsigned,8*192>coverage{};s.access_observer=[&](uint64_t control){if(!((control>>60)&1)){
            unsigned t=(control>>55)&7,b=((control>>49)&63)|(((control>>61)&3)<<6);
            check(t<tokens&&b<192,"wide Q8 addressing");check(++coverage[t*192+b]==1,"duplicate wide Q8 block");
        }};
        projection_cycles+=s.runStream(d,stream.data(),stream.size());s.access_observer={};
        for(unsigned t=0;t<tokens;++t){
            for(unsigned b=0;b<192;++b)check(coverage[t*192+b]==1,"missing wide Q8 block");
            auto actual=s.floats(0,t*8192+row*4,16,false);Vec reference(16);
            for(unsigned r=0;r<16;++r){
                uint32_t expected;check(bp::integerProjection(matrix,row+r,packed.data()+t*q8bytes,expected),"wide raw integer oracle");
                check(bits(actual[r])==expected,"wide exact projection result");++exact;
                trait->vec_dot(6144,reference.data()+r,0,static_cast<const uint8_t*>(matrix.data)+(row+r)*1728,0,packed.data()+t*q8bytes,0,1);
                outputs[t*2048+row+r]=actual[r];
            }
            projection.add(actual.data(),reference.data(),16);std::memcpy(s.expected[0].data()+t*8192+row*4,actual.data(),64);
        }
    }
    check(projection.relative()<1e-5,"wide CPU projection characterization");
    check(s.weight_beats==128*432,"wide accepted weight count");s.verifyUntouched();
    saveOutput(prefix+"-pack.q8",packed.data(),packed.size());saveOutput(prefix+"-down.f32",outputs.data(),outputs.size()*4);
    std::printf("{\"layer\":%u,\"tokens\":%u,\"columns\":6144,\"rows\":2048,\"q8_region\":%u,\"exact_values\":%llu,\"weight_payload_bytes\":%llu,\"pack_cycles\":%llu,\"projection_cycles\":%llu,",w.layer,tokens,region,(unsigned long long)exact,(unsigned long long)s.weight_beats*64,(unsigned long long)pack_cycles,(unsigned long long)projection_cycles);
    packing.print("packing");std::printf(",");projection.print("projection");std::puts("}");std::fflush(stdout);
}
int main(int argc,char**argv){
    Verilated::commandArgs(argc,argv);check(argc==3,"usage: wide-test MODEL.gguf CAPTURE_DIR");llama_backend_init();
    Simulation s(bd::Protocol::extended_q8_v2);
    for(unsigned layer:{0u,22u}){
        ModelWeights w(argv[1],layer);std::ifstream f(std::filesystem::path(argv[2])/("layer"+std::to_string(layer)+"-output.f32"),std::ios::binary);
        Vec inputs(256*2048);check(bool(f.read(reinterpret_cast<char*>(inputs.data()),inputs.size()*4)),"captured attention residual");
        runCase(s,w,inputs,0,1,2);runCase(s,w,inputs,248,8,3);
    }
    // All invalid descriptors must complete without a single memory access.
    auto reject=[&](const Descriptor&d,unsigned status){auto count=s.reads+s.writes;s.run(d,nullptr,status);check(s.reads+s.writes==count,"invalid wide descriptor touched memory");};
    for(unsigned columns:{0u,256u,2047u,4096u,6145u,65535u}){
        Descriptor d;d.columns=columns;d.op=2;d.destination_region=2;reject(d,3);
        d.op=3;d.source_region=2;d.destination_region=0;reject(d,1);
    }
    Descriptor d;d.op=2;d.columns=6144;d.destination_region=2;d.source_region=0;d.tokens=5;reject(d,2);
    d.source_region=1;d.tokens=3;reject(d,2);
    std::printf("PASS Bonsai2 wide full FFN-down matrices cases=4 exact_values=36864 invalid_descriptors=14 stalls=%u\n",s.stalls);
    llama_backend_free();
}
