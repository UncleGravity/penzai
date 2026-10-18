#include "bonsai2_sequence_fixture.h"
#include "vectors.h"
#include <filesystem>
namespace fixture=bonsai2_sequence_fixture;
namespace b2=penzai::experimental::bonsai2;
using namespace vector_test;
int main(int argc,char**argv){
    fixture::check(argc==3,"usage: real-vectors MODEL.gguf EVIDENCE_DIR");std::filesystem::path evidence=argv[2];std::filesystem::create_directories(evidence);
    llama_backend_init();fixture::ModelWeights early(argv[1],0),late(argv[1],22);fixture::Reference first(0),second(22);fixture::capture_reference(argv[1],early,late,first,second,evidence);
    FILE*f=std::fopen((evidence/"vectors.hex").c_str(),"w");fixture::check(f,"vectors output");std::fprintf(f,"608\n");unsigned tag=0,conv=0,gemv=0,gates=0;
    for(unsigned layer=0;layer<2;++layer){auto&ref=layer?second:first;auto weights=(layer?late:early).bindings();const auto&qkv=ref.stages[size_t(b2::Stage::qkv_projection)];const auto&norm=ref.stages[size_t(b2::Stage::input_norm)];
        for(unsigned token:{0u,7u,127u,255u}){
            for(unsigned group=0;group<4;++group){Case c;c.op=0;c.channels=1536;shape(c);for(unsigned local=0;local<1536;++local){unsigned channel=(local/512)*2048+group*512+local%512;for(unsigned tap=0;tap<3;++tap)c.data[0][local*3+tap]=token+tap<3?0:bits(qkv[(token+tap-3)*6144+channel]);c.data[1][local]=bits(qkv[token*6144+channel]);for(unsigned tap=0;tap<4;++tap)c.data[2][local*4+tap]=bits(weights.conv_kernel.data[channel*4+tap]);}c.tag=++tag;emit(f,c);++conv;}
            for(const auto*matrix:{&weights.alpha,&weights.beta})for(unsigned group=0;group<4;++group){Case c;c.op=1;c.channels=0;shape(c);auto w=static_cast<const float*>(matrix->data);for(unsigned i=0;i<2048;++i){c.data[0][i]=bits(norm[token*2048+i]);for(unsigned row=0;row<4;++row)c.data[1][i*4+row]=bits(w[(group*4+row)*2048+i]);}c.tag=++tag;emit(f,c);++gemv;}
        }
        const auto&alpha=ref.stages[size_t(b2::Stage::alpha_projection)],&beta=ref.stages[size_t(b2::Stage::beta_projection)];
        for(unsigned token=0;token<256;++token){Case c;c.op=2;c.channels=0;shape(c);for(unsigned h=0;h<16;++h){c.data[0][h]=bits(alpha[token*16+h]);c.data[1][h]=bits(beta[token*16+h]);c.data[2][h]=bits(weights.dt_bias.data[h]);c.data[3][h]=bits(weights.decay_a.data[h]);}c.tag=++tag;emit(f,c);++gates;}
    }
    fixture::check(tag==608,"real vector total");std::fclose(f);llama_backend_free();std::printf("{\"status\":\"pass\",\"cases\":%u,\"conv_groups_1536\":%u,\"gemv4_commands\":%u,\"gates16_commands\":%u,\"layers\":[0,22],\"upstream\":\"actual official CPU stages and GGUF weights; isolated operation comparison\"}\n",tag,conv,gemv,gates);
}
