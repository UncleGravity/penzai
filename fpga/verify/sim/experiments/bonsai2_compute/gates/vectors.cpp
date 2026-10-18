#include "bonsai2_test_fixture.h"
#include "bonsai2_arithmetic.h"
#include "../gdn/oracle.h"
#include <filesystem>
#include <fstream>

namespace fixture=bonsai2_fixture;
namespace b2=penzai::experimental::bonsai2;
using fixture::check;
int main(int argc,char**argv){
    check(argc==4,"usage: gate-vectors MODEL.gguf CAPTURE_DIR OUTPUT.hex");
    FILE*out=std::fopen(argv[3],"w");check(out,"gate output file");std::fprintf(out,"8192\n");
    llama_backend_init();
    for(unsigned layer:{0u,22u}){
        fixture::ModelWeights weights(argv[1],layer);fixture::Matmuls mm(weights);
        const auto gamma=weights.floatsRole("attn_norm.weight"),bias=weights.floatsRole("ssm_dt.bias"),a=weights.floatsRole("ssm_a");
        const auto alpha_weight=weights.matrixRole("ssm_alpha.weight"),beta_weight=weights.matrixRole("ssm_beta.weight");
        std::ifstream input(std::filesystem::path(argv[2])/("layer"+std::to_string(layer)+"-input.f32"),std::ios::binary);
        check(bool(input),"captured layer input");
        std::array<float,8*2048> x{},normalized{};std::array<float,8*16> alpha{},beta{};
        double lo=1e30,hi=-1e30,alo=1e30,ahi=-1e30;
        for(unsigned pos=0;pos<256;pos+=8){
            input.read(reinterpret_cast<char*>(x.data()),sizeof(x));check(bool(input),"capture truncated");
            for(unsigned t=0;t<8;++t)b2::arithmetic::rms(x.data()+t*2048,gamma.data,normalized.data()+t*2048,2048,1e-6f);
            check(fixture::Matmuls::compute(&mm,alpha_weight,normalized.data(),8,alpha.data()),"alpha projection");
            check(fixture::Matmuls::compute(&mm,beta_weight,normalized.data(),8,beta.data()),"beta projection");
            for(unsigned i=0;i<128;++i){
                const unsigned h=i%16;float v=alpha[i]+bias.data[h];lo=std::min(lo,double(v));hi=std::max(hi,double(v));alo=std::min(alo,double(a.data[h]));ahi=std::max(ahi,double(a.data[h]));
                std::fprintf(out,"%08x %08x %08x %08x\n",gdn_test::bits(alpha[i]),gdn_test::bits(beta[i]),gdn_test::bits(bias.data[h]),gdn_test::bits(a.data[h]));
            }
        }
        check(input.peek()==std::ifstream::traits_type::eof(),"capture unexpected length");
        std::printf("{\"layer\":%u,\"heads\":16,\"tokens\":256,\"alpha_plus_bias_min\":%.9g,\"alpha_plus_bias_max\":%.9g,\"a_min\":%.9g,\"a_max\":%.9g,\"scope\":\"CPU RMS and F32 gate projections reconstructed from official captured block inputs\"}\n",layer,lo,hi,alo,ahi);
    }
    std::fclose(out);llama_backend_free();
}
