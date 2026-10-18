#include "../recipe_fixture.h"
static std::vector<float>capture(const std::filesystem::path&p){std::vector<float>v(256*2048);std::ifstream f(p,std::ios::binary);require(bool(f.read(reinterpret_cast<char*>(v.data()),v.size()*4)),"official capture read");return v;}
static void compare(const std::vector<float>&actual,const float*reference,const char*stage,unsigned layer,unsigned position,unsigned tokens){
    double squared=0,scale=0,maximum=0,refmaximum=0;for(unsigned i=0;i<actual.size();++i){require(std::isfinite(actual[i])&&std::isfinite(reference[i]),"finite layer output");double e=double(actual[i])-reference[i];squared+=e*e;scale+=double(reference[i])*reference[i];maximum=std::max(maximum,std::abs(e));refmaximum=std::max(refmaximum,std::abs(double(reference[i])));}
    const double relative=std::sqrt(squared/std::max(scale,1e-30));std::printf("{\"stage\":\"%s\",\"layer\":%u,\"position\":%u,\"tokens\":%u,\"values\":%zu,\"relative_l2\":%.9g,\"max_abs\":%.9g,\"reference_max_abs\":%.9g}\n",stage,layer,position,tokens,actual.size(),relative,maximum,refmaximum);std::fflush(stdout);
    require(relative<0.02,"integrated layer gross numerical regression"); // Characterization guard, not model-quality approval.
}
static std::vector<float>cpuFFN(bf::ModelWeights&w,const std::vector<float>&input){
    const unsigned tokens=input.size()/2048;auto gamma=w.floatsRole("post_attention_norm.weight");std::vector<float>x(input.size()),gate(tokens*6144),up(gate.size()),output(input);
    auto id=gguf_find_key(w.meta,"prism.hadamard.sign_values");const auto*values=static_cast<const int32_t*>(gguf_get_arr_data(w.meta,id));std::vector<float>signs(values+2048,values+8192);
    const auto*q8=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);const auto*q2=ggml_get_type_traits_cpu(GGML_TYPE_Q2_0);require(q8&&q8->from_float&&q2&&q2->vec_dot,"FFN CPU traits");
    for(unsigned t=0;t<tokens;++t)b2::arithmetic::rms(input.data()+t*2048,gamma.data,x.data()+t*2048,2048,1e-6f);
    for(size_t i=0;i<x.size();i+=512)b2::arithmetic::rotateBlock(x.data()+i,x.data()+i,w.signs.data()+i%2048);
    std::vector<uint8_t>packed(x.size()/32*34);q8->from_float(x.data(),packed.data(),x.size());
    auto project=[&](const char*role,unsigned columns,unsigned rows,const std::vector<uint8_t>&source,std::vector<float>&dest){auto m=w.matrixRole(role);for(unsigned t=0;t<tokens;++t)for(unsigned row=0;row<rows;++row)q2->vec_dot(columns,&dest[t*rows+row],0,static_cast<const uint8_t*>(m.data)+row*(columns/64*18),0,source.data()+t*(columns/32*34),0,1);};
    project("ffn_gate.weight",2048,6144,packed,gate);project("ffn_up.weight",2048,6144,packed,up);
    for(size_t i=0;i<gate.size();++i)gate[i]=b2::arithmetic::silu(gate[i])*up[i];for(size_t i=0;i<gate.size();i+=512)b2::arithmetic::rotateBlock(gate.data()+i,gate.data()+i,signs.data()+i%6144);
    packed.resize(gate.size()/32*34);q8->from_float(gate.data(),packed.data(),gate.size());project("ffn_down.weight",6144,2048,packed,x);for(size_t i=0;i<output.size();++i)output[i]+=x[i];return output;
}
int main(int argc,char**argv){
    Verilated::commandArgs(argc,argv);require(argc==3,"usage: layer-recipe MODEL CAPTURES");llama_backend_init();Device device;
    for(unsigned layer:{0u,22u}){
        bf::ModelWeights weights(argv[1],layer);Pool pool;auto recurrent=pool.recurrent(weights);auto ffn=pool.ffn(weights);
        auto inputs=capture(std::filesystem::path(argv[2])/("layer"+std::to_string(layer)+"-input.f32"));auto expected=capture(std::filesystem::path(argv[2])/("layer"+std::to_string(layer)+"-output.f32"));
        unsigned position=0;for(unsigned tokens:{8u,1u,8u}){
            device.input(inputs.data()+position*2048,tokens);auto plan=recipe::recurrent(recurrent,tokens);const auto start=device.cycle;device.execute(plan,pool);auto actual=device.output(tokens);compare(actual,expected.data()+position*2048,"recurrent",layer,position,tokens);
            auto referenceFFN=cpuFFN(weights,actual);auto ffplan=recipe::feedForward(ffn,tokens);device.execute(ffplan,pool);auto final=device.output(tokens);compare(final,referenceFFN.data(),"ffn_local",layer,position,tokens);
            std::printf("{\"layer\":%u,\"position\":%u,\"tokens\":%u,\"commands\":%zu,\"cycles_including_fixture_readback\":%llu,\"weight_bytes\":%llu,\"load_bytes\":%llu,\"store_bytes\":%llu}\n",layer,position,tokens,plan.commands.size()+ffplan.commands.size(),(unsigned long long)(device.cycle-start),(unsigned long long)(plan.weight_bytes+ffplan.weight_bytes),(unsigned long long)(plan.load_bytes+ffplan.load_bytes),(unsigned long long)(plan.store_bytes+ffplan.store_bytes));std::fflush(stdout);position+=tokens;
        }
    }
    std::printf("PASS real recurrent+FFN layer recipes layers=2 batches=6 tokens=34 commands=%llu cycles=%llu\n",(unsigned long long)device.recipe_commands,(unsigned long long)device.cycle);llama_backend_free();
}
