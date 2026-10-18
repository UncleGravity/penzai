#include "bonsai2_sequence_fixture.h"
#include "bonsai2_arithmetic.h"
#include "oracle.h"
#include <cstdint>
#include <cstdio>
#include <filesystem>

namespace fixture = bonsai2_sequence_fixture;
namespace b2 = penzai::experimental::bonsai2;
namespace arithmetic = b2::arithmetic;
using gdn_test::Words;
using gdn_test::Floats;
using gdn_test::bits;
using gdn_test::value;
using fixture::check;
using fixture::Error;

// These eight persistent rows span early/late heads and values. Numerical
// aggregation below still covers all2048 rows, for all256 actual-model tokens.
static constexpr std::array<unsigned,8> selected = {0,127,543,959,1088,1503,1920,2047};
static void emit(FILE *f,unsigned tag,const gdn_test::Case&c){
    std::fprintf(f,"%08x %08x %08x %08x %08x %08x %08x\n",tag,c.v,c.decay,c.beta,c.scale,c.answer,c.cpu_answer);
    for(unsigned i=0;i<128;++i)std::fprintf(f,"%08x %08x %08x %08x %08x\n",c.state[i],c.q[i],c.k[i],c.out[i],c.cpu[i]);
}
static void metric(const char*name,const Error&e){std::printf("\"%s\":",name);fixture::print_metric(e);}
static void run(const fixture::Reference&reference,b2::StatePrecision precision,FILE*f,unsigned&tag){
    const auto&qkv=reference.stages[size_t(b2::Stage::qk_l2)];
    const auto&alpha=reference.stages[size_t(b2::Stage::gate_activation)];
    const auto&raw_beta=reference.stages[size_t(b2::Stage::beta_projection)];
    check(qkv.size()==256*6144 && alpha.size()==256*16 && raw_beta.size()==alpha.size(),"actual GDN stage geometry");
    std::vector<uint32_t> leaf_state(b2::recurrent_state_elements,0);
    fixture::Vec cpu_state(b2::recurrent_state_elements,0);
    Error state_error,attention_error,cpu_native_attention,leaf_native_attention,cpu_native_state,leaf_native_state;
    std::array<Error,32> attention_windows;
    uint64_t zeroed=0,rounded=0;
    for(unsigned token=0;token<256;++token){
        for(unsigned head=0;head<16;++head){
            const float*q=qkv.data()+size_t(token)*6144+head*128;
            const float*k=q+2048,*v=k+2048;
            const float decay=std::exp(alpha[token*16+head]);
            const float beta=arithmetic::beta(raw_beta[token*16+head]);
            check(std::isfinite(decay) && decay>=0 && decay<=1 && std::isfinite(beta) && beta>=0 && beta<=1,"actual gate range");
            Words qw{},kw{};
            for(unsigned i=0;i<128;++i){qw[i]=bits(q[i]);kw[i]=bits(k[i]);}
            for(unsigned row=0;row<128;++row){
                const size_t ordinal=head*128+row,offset=ordinal*128;
                gdn_test::Case c{};c.q=qw;c.k=kw;c.v=bits(v[row]);c.decay=bits(decay);c.beta=bits(beta);c.scale=bits(1.0f/std::sqrt(128.0f));
                std::copy_n(leaf_state.data()+offset,128,c.state.begin());c.out=c.state;
                c.answer=gdn_test::row(c.out,c.q,c.k,c.v,c.decay,c.beta,c.scale);
                const float cpu_answer=arithmetic::recurrentRow(cpu_state.data()+offset,q,k,v[row],decay,beta,value(c.scale));
                c.cpu_answer=bits(cpu_answer);
                Floats decoded{};for(unsigned i=0;i<128;++i){decoded[i]=value(c.out[i]);c.cpu[i]=bits(cpu_state[offset+i]);}
                float leaf_answer=value(c.answer),native=reference.attention()[token*2048+ordinal];
                attention_error.add(&leaf_answer,&cpu_answer,1);attention_windows[token/8].add(&leaf_answer,&cpu_answer,1);
                cpu_native_attention.add(&cpu_answer,&native,1);leaf_native_attention.add(&leaf_answer,&native,1);
                if(std::find(selected.begin(),selected.end(),ordinal)!=selected.end()){
                    for(unsigned i=0;i<128;++i)for(uint32_t x:{c.state[i],c.q[i],c.k[i]})
                        check((x&0x7f800000)!=0x7f800000 && ((x&0x7f800000)!=0 || (x&0x7fffff)==0),"selected vector outside row RTL float contract");
                    emit(f,++tag,c);
                }
                // Output is computed from updated F32 state; persistence rounds
                // independently on each path before this row's next token.
                uint32_t count=0;
                check(b2::roundStateRow(decoded.data(),precision,&count),"leaf state persistence failed");zeroed+=count;
                check(b2::roundStateRow(cpu_state.data()+offset,precision),"CPU state persistence failed");++rounded;
                state_error.add(decoded.data(),cpu_state.data()+offset,128);
                for(unsigned i=0;i<128;++i)leaf_state[offset+i]=bits(decoded[i]);
            }
        }
        if((token+1)%8==0){
            const float*native=reference.recurrent.data()+size_t(token/8)*b2::recurrent_state_elements;
            cpu_native_state.add(cpu_state.data(),native,cpu_state.size());
            Floats decoded{};
            for(size_t offset=0;offset<leaf_state.size();offset+=128){for(unsigned i=0;i<128;++i)decoded[i]=value(leaf_state[offset+i]);leaf_native_state.add(decoded.data(),native+offset,128);}
        }
    }
    double worst=0;for(const auto&e:attention_windows)worst=std::max(worst,e.relative());
    std::printf("{\"layer\":%u,\"precision\":\"%s\",\"tokens\":256,\"rows_per_token\":2048,\"rtl_sampled_rows_per_token\":8,\"rounded_rows\":%llu,\"leaf_nonzero_to_zero\":%llu,\"worst_attention_8token_relative_l2\":%.9g,",reference.layer,precision==b2::StatePrecision::f16?"f16_rne":"f32",(unsigned long long)rounded,(unsigned long long)zeroed,worst);
    metric("leaf_vs_scalar_state",state_error);std::printf(",");metric("leaf_vs_scalar_attention",attention_error);std::printf(",");
    metric("scalar_vs_official_state_checkpoints",cpu_native_state);std::printf(",");metric("leaf_vs_official_state_checkpoints",leaf_native_state);std::printf(",");
    metric("scalar_vs_official_attention",cpu_native_attention);std::printf(",");metric("leaf_vs_official_attention",leaf_native_attention);std::puts("}");std::fflush(stdout);
}
int main(int argc,char**argv){
    check(argc==3,"usage: real-vectors MODEL.gguf EVIDENCE_DIR");
    const std::filesystem::path evidence=argv[2];std::filesystem::create_directories(evidence);
    llama_backend_init();fixture::ModelWeights early(argv[1],0),late(argv[1],22);
    fixture::Reference first(0),second(22);
    fixture::capture_reference(argv[1],early,late,first,second,evidence);
    FILE*f=std::fopen((evidence/"vectors.hex").c_str(),"w");check(f,"cannot write actual model vectors");
    std::fprintf(f,"%u\n",2*2*256*unsigned(selected.size()));unsigned tag=0;
    for(const auto*reference:{&first,&second})for(auto precision:{b2::StatePrecision::f32,b2::StatePrecision::f16})run(*reference,precision,f,tag);
    check(tag==8192,"real vector row count");std::fclose(f);llama_backend_free();
    std::printf("{\"status\":\"pass\",\"rtl_vectors\":%u,\"numeric_rows\":2097152,\"model_precision_accepted\":false,\"scope\":\"two isolated recurrent layers with fixed official upstream inputs; F16 rounding occurs after every token on both state paths; no full-model quality claim\"}\n",tag);
}
