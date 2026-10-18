// Complete four-head input projection group, not a complete recurrent block.
// Real RTL supplies every norm/FWHT/Q8/Q2 result. Independent raw-weight integer
// sums prove every projection bit, while separate Prism metrics measure drift.
#include "../fixture.h"

static void oracleSelfTest() {
    check(bp::halfUnits(0x0001) == 1 && bp::halfUnits(0x8001) == -1 &&
        bp::halfUnits(0x3c00) == (int64_t(1) << 24) && bp::halfUnits(0x8000) == 0,
        "integer half scale units");
    check(bp::truncatedF32(0) == 0 && bp::truncatedF32(__int128(1) << 48) == bits(1.0f) &&
        bp::truncatedF32(-(__int128(1) << 48)) == bits(-1.0f) &&
        bp::truncatedF32((__int128(1) << 48) + 1) == bits(1.0f) &&
        bp::truncatedF32(1) == bits(0x1p-48f), "integer emitter zero/sign/truncation");
    std::array<uint8_t, 576> raw{};
    std::array<uint8_t, 2176> act{};
    for (unsigned i = 0; i < 32; ++i) {
        raw[i*18+1] = 0x3c; // weight scale1; code0=-1
    }
    for (unsigned i = 0; i < 64; ++i) {
        act[i*34+1] = 0x3c; // activation scale1
        std::fill_n(act.data()+i*34+2, 32, uint8_t(1));
    }
    b2::Matrix matrix{b2::Format::q2_0_g64, raw.data(), raw.size(), 2048, 1};
    uint32_t result;
    check(bp::integerProjection(matrix, 0, act.data(), result) && result == bits(-2048.0f),
        "independent full-row known answer");
    raw[2] |= 3;
    check(!bp::integerProjection(matrix, 0, act.data(), result), "oracle rejects reserved ternary code");
}

static void fullGroup(Simulation &sim, ModelWeights &loaded, const Vec &inputs,
                      unsigned position, uint8_t tokens, unsigned first_channel) {
    check(sim.rtl.variant_tile && !sim.rtl.variant_fast, "full group requires routed tile/registered composition");
    check(first_channel % 512 == 0 && first_channel <= 1536, "four-head group selection");
    const auto weights = loaded.bindings();
    const size_t n = size_t(tokens) * 2048;
    constexpr uint32_t gamma=70000, signs=81920, z_base=49152;
    const uint8_t q8_region = first_channel ? 3 : 2;
    const std::string prefix="layer"+std::to_string(loaded.layer)+"-tokens"+std::to_string(tokens);
    sim.initialize();
    sim.write(1, 0, inputs.data()+position*2048, n*4);
    sim.write(0, gamma, weights.input_norm.data, 8192);
    sim.write(0, signs, weights.signs2048.data, 8192);
    sim.profile={}; sim.weight_beats=sim.weight_blocked=sim.weight_empty=0;
    const auto start_operations=sim.operations;
    Vec reference(n);
    for (unsigned t=0;t<tokens;++t)
        b2::arithmetic::rms(inputs.data()+(position+t)*2048,weights.input_norm.data,
            reference.data()+t*2048,2048,weights.epsilon);
    Descriptor d;d.tokens=tokens;d.aux=gamma;d.stride=6144;
    const auto norm_cycles=sim.run(d);
    auto normed=sim.floats(0,0,n);
    Metric norm;norm.add(normed.data(),reference.data(),n);
    check(norm.relative()<1e-3,"full-group norm characterization");
    saveOutput(prefix+"-norm.f32",normed.data(),n*4);
    auto local_rotation=normed;rotate(local_rotation,weights);rotate(reference,weights);
    d.op=1;d.tokens=1;d.source_region=d.destination_region=d.aux_region=0;
    uint64_t rotation_cycles=0;
    for(size_t i=0;i<n;i+=512){
        d.source=d.destination=uint32_t(i*4);d.aux=signs+uint32_t(i%2048*4);
        rotation_cycles+=sim.run(d);
    }
    auto rotated=sim.floats(0,0,n);
    Metric rotation,rotation_chain;
    rotation.add(rotated.data(),local_rotation.data(),n);rotation_chain.add(rotated.data(),reference.data(),n);
    check(rotation.relative()<1e-4 && rotation_chain.relative()<2e-3,"full-group FWHT characterization");
    saveOutput(prefix+"-rotation.f32",rotated.data(),n*4);
    d.op=2;d.tokens=tokens;d.source=d.destination=0;d.destination_region=q8_region;
    const auto pack_cycles=sim.run(d);
    const auto packed=sim.read(q8_region,0,size_t(tokens)*2176,true);
    saveOutput(prefix+"-pack.q8",packed.data(),packed.size());
    GroupedMatmuls cpu;
    const auto local_packed=quantize(rotated,cpu),reference_packed=quantize(reference,cpu);
    const auto unpacked=dequantize(packed),local_unpacked=dequantize(local_packed),reference_unpacked=dequantize(reference_packed);
    Metric packing,packing_chain;
    packing.add(unpacked.data(),local_unpacked.data(),n);packing_chain.add(unpacked.data(),reference_unpacked.data(),n);
    check(packing.relative()<1e-3,"full-group Q8 characterization");
    std::array<Metric,4> local_metrics,chain_metrics;
    std::array<uint64_t,4> projection_cycles{};
    uint64_t exact_values=0, accepted_weight_bytes=0;
    const char *roles[]={"q","k","v","z"};
    for(unsigned role=0;role<4;++role){
        const auto matrix=role==3?weights.z:weights.qkv;
        const unsigned first_row=(role==3?0:role*2048)+first_channel;
        const unsigned base=role==3?z_base:role*2048;
        const unsigned stride=role==3?2048:6144;
        Vec actual(size_t(tokens)*512),local(actual.size()),chain(actual.size());
        check(GroupedMatmuls::projectQ2(&cpu,matrix,packed.data(),2176,tokens,first_row,512,local.data(),512),"Prism local full group");
        check(GroupedMatmuls::projectQ2(&cpu,matrix,reference_packed.data(),2176,tokens,first_row,512,chain.data(),512),"Prism chain full group");
        for(unsigned slice=0;slice<512;slice+=16){
            bp::Weights stream;
            check(bp::pack(matrix,first_row+slice,stream),"full-group selected weight packing");
            std::array<unsigned,512> read_coverage{};
            std::array<unsigned,32> write_coverage{};
            sim.access_observer=[&](uint64_t control){
                const unsigned region=(control>>58)&3;
                if((control>>60)&1){
                    const unsigned offset=(control>>32)&0x1ffff;
                    check(region==0 && offset>=base+slice*4,"group write origin");
                    const unsigned relative=offset-base-slice*4;
                    const unsigned token=relative/stride,word=relative%stride;
                    check(token<tokens && word<64 && word%16==0,"group write token/stride");
                    check(++write_coverage[token*4+word/16]==1,"duplicate group output packet");
                }else{
                    const unsigned token=(control>>55)&7,block=(control>>49)&63;
                    check(region==q8_region && token<tokens,"resident Q8 read selection");
                    check(++read_coverage[token*64+block]==1,"duplicate resident Q8 read");
                }
            };
            d.op=3;d.tokens=tokens;d.source_region=q8_region;d.source=0;
            d.destination_region=0;d.destination=base+slice*4;d.stride=stride;
            const auto prior=sim.weight_beats;
            projection_cycles[role]+=sim.run(d,&stream);
            sim.access_observer={};
            check(sim.weight_beats-prior==144,"selected command weight count");
            accepted_weight_bytes+=(sim.weight_beats-prior)*64;
            for(unsigned t=0;t<tokens;++t){
                for(unsigned i=0;i<64;++i)check(read_coverage[t*64+i]==1,"missing resident Q8 block");
                for(unsigned i=0;i<4;++i)check(write_coverage[t*4+i]==1,"missing group output packet");
                const auto chunk=sim.floats(0,base+t*stride+slice*4,16,false);
                for(unsigned row=0;row<16;++row){
                    uint32_t expected;
                    check(bp::integerProjection(matrix,first_row+slice+row,packed.data()+t*2176,expected),"integer raw-weight oracle");
                    if(bits(chunk[row])!=expected){
                        std::fprintf(stderr,"integer mismatch layer%u role%s token%u row%u actual%08x expected%08x\n",loaded.layer,roles[role],t,first_row+slice+row,bits(chunk[row]),expected);
                        check(false,"full-group RTL integer projection mismatch");
                    }
                    actual[t*512+slice+row]=chunk[row];++exact_values;
                }
                // Only validated results enter the expected RAM image; reads
                // never feed an arithmetic result back into the RTL.
                std::memcpy(sim.expected[0].data()+base+t*stride+slice*4,chunk.data(),64);
            }
        }
        local_metrics[role].add(actual.data(),local.data(),actual.size());
        chain_metrics[role].add(actual.data(),chain.data(),actual.size());
        check(local_metrics[role].relative()<1e-4 && chain_metrics[role].relative()<1e-2,"full-group projection characterization");
        saveOutput(prefix+"-"+roles[role]+".f32",actual.data(),actual.size()*4);
    }
    check(exact_values==size_t(tokens)*2048 && accepted_weight_bytes==1179648 &&
        sim.weight_beats==18432,"full-group weight/output conservation");
    check(sim.operations-start_operations==130+4*tokens,"full-group command count");
    check(sim.profile[3].reads==uint64_t(128)*64*tokens && sim.profile[3].writes==uint64_t(128)*4*tokens,"full-group traffic");
    sim.verifyUntouched(); // All four full physical views, including Q8 and R.
    std::printf("{\"case\":\"full_group\",\"layer\":%u,\"position\":%u,\"tokens\":%u,\"first_channel\":%u,\"q8_region\":%u,\"injected_stalls\":%s,",loaded.layer,position,tokens,first_channel,q8_region,sim.stalls?"true":"false");
    norm.print("norm");std::printf(",");rotation.print("rotation_local");std::printf(",");rotation_chain.print("rotation_chain");std::printf(",");packing.print("packing_local");std::printf(",");packing_chain.print("packing_chain");
    std::printf(",\"projection\":{");
    for(unsigned role=0;role<4;++role){if(role)std::printf(",");std::printf("\"%s\":{",roles[role]);local_metrics[role].print("local");std::printf(",");chain_metrics[role].print("chain");std::printf(",\"commands\":32,\"cycles\":%llu}",(unsigned long long)projection_cycles[role]);}
    std::printf("},\"norm_cycles\":%llu,\"rotation_cycles\":%llu,\"pack_cycles\":%llu,\"projection_commands\":128,\"commands\":%llu,\"exact_integer_values\":%llu,\"weight_beats\":%llu,\"weight_bytes\":%llu,\"weight_blocked_cycles\":%llu,\"weight_ready_empty_cycles\":%llu,\"resident_q8_preserved\":true,\"canaries\":true,\"profile\":{",(unsigned long long)norm_cycles,(unsigned long long)rotation_cycles,(unsigned long long)pack_cycles,(unsigned long long)(sim.operations-start_operations),(unsigned long long)exact_values,(unsigned long long)sim.weight_beats,(unsigned long long)accepted_weight_bytes,(unsigned long long)sim.weight_blocked,(unsigned long long)sim.weight_empty);
    const char *names[]={"norm","rotation","pack","projection"};
    for(unsigned i=0;i<4;++i){if(i)std::printf(",");sim.profile[i].print(names[i]);}
    std::printf("}}\n");std::fflush(stdout);
}
int main(int argc,char **argv){
    check(argc==3,"usage: full_group MODEL.gguf CAPTURE_DIR");
    Verilated::commandArgs(argc,argv);llama_log_set(log_ignore,nullptr);llama_backend_init();
    oracleSelfTest();Simulation sim;
    for(unsigned layer:{0u,22u}){
        ModelWeights loaded(argv[1],layer);Vec inputs(256*2048);
        std::ifstream in(std::filesystem::path(argv[2])/("layer"+std::to_string(layer)+"-input.f32"),std::ios::binary);
        check(bool(in.read(reinterpret_cast<char*>(inputs.data()),inputs.size()*4)),"canonical full-group input missing");
        fullGroup(sim,loaded,inputs,0,1,0);
        fullGroup(sim,loaded,inputs,248,8,1536);
    }
    llama_backend_free();std::puts("{\"status\":\"pass\",\"full_group_cases\":4,\"tokens\":18,\"projection_commands\":512,\"exact_integer_values\":36864}");
}
