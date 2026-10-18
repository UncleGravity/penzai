#include "ggml.h"
#include "gguf.h"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
static void check(bool b,const char*s){if(!b){std::fprintf(stderr,"%s\n",s);std::exit(1);}}
int main(int argc,char**argv){
    check(argc==3,"usage: capture model.gguf fixture.bin");
    auto *meta=gguf_init_from_file(argv[1],{true,nullptr});check(meta,"GGUF metadata");
    auto *ctx=ggml_init({32*ggml_tensor_overhead(),nullptr,true});check(ctx,"GGML initialization");
    const auto tensor=gguf_find_tensor(meta,"token_embd.weight");check(tensor>=0,"embedding weight");
    const auto*ne=gguf_get_tensor_ne(meta,tensor);
    check(gguf_get_tensor_type(meta,tensor)==GGML_TYPE_Q2_0&&ne[0]==2048&&ne[1]==248320&&ne[2]==1&&ne[3]==1,"finite embedding profile");
    const auto widths=gguf_find_key(meta,"prism.hadamard.sign_widths"),values=gguf_find_key(meta,"prism.hadamard.sign_values");
    check(widths>=0&&values>=0&&gguf_get_arr_type(meta,widths)==GGUF_TYPE_INT32&&gguf_get_arr_type(meta,values)==GGUF_TYPE_INT32&&gguf_get_arr_n(meta,widths)==2&&gguf_get_arr_n(meta,values)==8192,"Hadamard sign metadata");
    const auto*w=static_cast<const int32_t*>(gguf_get_arr_data(meta,widths));check(w[0]==2048&&w[1]==6144,"Hadamard sign widths");
    const auto*v=static_cast<const int32_t*>(gguf_get_arr_data(meta,values));std::array<float,2048>signs;for(unsigned i=0;i<2048;++i){check(v[i]==1||v[i]==-1,"Hadamard sign");signs[i]=float(v[i]);}
    FILE *source=std::fopen(argv[1],"rb"),*out=std::fopen(argv[2],"wb");check(source&&out,"fixture files");
    auto put=[&](const void*p,size_t n){check(std::fwrite(p,1,n,out)==n,"fixture write");};
    const uint32_t groups[]={0,1,100,1024,15519},header[]={0x45423230,1,5};put(header,sizeof(header));
    for(uint32_t group:groups){
        std::array<uint8_t,9216>raw;const auto offset=gguf_get_data_offset(meta)+gguf_get_tensor_offset(meta,tensor)+uint64_t(group)*16*576;
        check(std::fseek(source,long(offset),SEEK_SET)==0&&std::fread(raw.data(),1,raw.size(),source)==raw.size(),"embedding row read");put(&group,4);put(raw.data(),raw.size());
        std::vector<float> decoded(16*2048);ggml_get_type_traits(GGML_TYPE_Q2_0)->to_float(raw.data(),decoded.data(),decoded.size());put(decoded.data(),decoded.size()*4);
    }
    put(signs.data(),sizeof(signs));std::fclose(source);std::fclose(out);gguf_free(meta);ggml_free(ctx);
    std::puts("{\"embedding_fixture\":true,\"rows\":80,\"columns\":2048,\"vocab\":248320,\"official_dequantized_values\":163840,\"full_embedding_transform\":false}");
}
