#include "bonsai2_sequence_fixture.h"
#include "bonsai2_arithmetic.h"
#include "vectors.h"
#include <cstdio>
#include <filesystem>
namespace fixture=bonsai2_sequence_fixture;
namespace b2=penzai::experimental::bonsai2;
namespace arithmetic=b2::arithmetic;
using namespace gdn_tile_test;
using fixture::check;
// Consecutive value rows within a head share exactly the operands the hardware
// shares. Include early/late heads and the final eight rows of the state bank.
struct Group {unsigned head,first_row;};
static constexpr std::array<Group,3> groups={{{0,0},{7,56},{15,128-vector_rows}}};
static void run(const fixture::Reference&reference,b2::StatePrecision precision,FILE*f,unsigned&tag){
    const auto&qkv=reference.stages[size_t(b2::Stage::qk_l2)];
    const auto&alpha=reference.stages[size_t(b2::Stage::gate_activation)];
    const auto&raw_beta=reference.stages[size_t(b2::Stage::beta_projection)];
    check(qkv.size()==256*6144 && alpha.size()==256*16 && raw_beta.size()==alpha.size(),"actual GDN stage geometry");
    std::array<std::array<Words,vector_rows>,3> carried{};
    std::array<std::array<Floats,vector_rows>,3> cpu{};
    fixture::Error state_error,attention_error,official_attention;
    for(unsigned token=0;token<256;++token)for(unsigned g=0;g<groups.size();++g){
        const auto group=groups[g];const float*q=qkv.data()+size_t(token)*6144+group.head*128,*k=q+2048,*v=k+2048;
        Tile c{};c.tag=++tag;c.decay=bits(std::exp(alpha[token*16+group.head]));c.beta=bits(arithmetic::beta(raw_beta[token*16+group.head]));c.scale=bits(1/std::sqrt(128.0f));
        for(unsigned i=0;i<128;++i){c.q[i]=bits(q[i]);c.k[i]=bits(k[i]);}c.state=carried[g];
        for(unsigned row=0;row<vector_rows;++row)c.values[row]=bits(v[group.first_row+row]);evaluate(c);
        for(unsigned row=0;row<vector_rows;++row){
            float cpu_answer=arithmetic::recurrentRow(cpu[g][row].data(),q,k,value(c.values[row]),value(c.decay),value(c.beta),value(c.scale));
            float leaf_answer=value(c.answers[row]),native=reference.attention()[token*2048+group.head*128+group.first_row+row];
            attention_error.add(&leaf_answer,&cpu_answer,1);official_attention.add(&leaf_answer,&native,1);
            Floats decoded{};for(unsigned i=0;i<128;++i)decoded[i]=value(c.expected[row][i]);
            // This per-token encode/decode is the persistence boundary. The
            // emitted F32 state/attention remain the pre-rounding results.
            check(b2::roundStateRow(decoded.data(),precision),"leaf persistence failed");
            check(b2::roundStateRow(cpu[g][row].data(),precision),"CPU persistence failed");
            state_error.add(decoded.data(),cpu[g][row].data(),128);
            for(unsigned i=0;i<128;++i)carried[g][row][i]=bits(decoded[i]);
        }
        emit(f,c);
    }
    std::printf("{\"layer\":%u,\"precision\":\"%s\",\"tokens\":256,\"tiles_per_token\":3,\"rows_per_token\":%u,\"leaf_vs_scalar_state\":",reference.layer,precision==b2::StatePrecision::f16?"f16_rne":"f32",vector_rows*3);fixture::print_metric(state_error);
    std::printf(",\"leaf_vs_scalar_attention\":");fixture::print_metric(attention_error);std::printf(",\"leaf_vs_official_attention\":");fixture::print_metric(official_attention);std::puts("}");std::fflush(stdout);
}
int main(int argc,char**argv){
    check(argc==3,"usage: real-vectors MODEL.gguf EVIDENCE_DIR");
    const std::filesystem::path evidence=argv[2];std::filesystem::create_directories(evidence);
    llama_backend_init();fixture::ModelWeights early(argv[1],0),late(argv[1],22);fixture::Reference first(0),second(22);
    fixture::capture_reference(argv[1],early,late,first,second,evidence);
    FILE*f=std::fopen((evidence/"vectors.hex").c_str(),"w");check(f,"cannot write vectors");std::fprintf(f,"%u\n",2*2*256*unsigned(groups.size()));unsigned tag=0;
    for(const auto*reference:{&first,&second})for(auto precision:{b2::StatePrecision::f32,b2::StatePrecision::f16})run(*reference,precision,f,tag);
    check(tag==3072,"real vector tile count");std::fclose(f);llama_backend_free();
    std::printf("{\"status\":\"pass\",\"rtl_tiles\":%u,\"rtl_rows\":%u,\"model_precision_accepted\":false,\"scope\":\"two isolated recurrent layers; actual upstream Q/K/V and gates; 256-token carried state, F16 rounded after every token; no full-model quality claim\"}\n",tag,tag*vector_rows);
}
