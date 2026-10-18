#include "llama.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "../../../../../../host/llama/bonsai2_rope.h"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <map>
#include <vector>
namespace b2r=penzai::experimental::bonsai2_rope;
static void check(bool b,const char*s){if(!b){std::fprintf(stderr,"%s\n",s);std::exit(1);}}
static void quiet(enum ggml_log_level,const char*,void*){}
static void verify_coefficients(){
    auto *ctx=ggml_init({4*1024*1024,nullptr,false});check(ctx,"coefficient graph allocation");
    auto *x=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,256,1,8),*pos=ggml_new_tensor_1d(ctx,GGML_TYPE_I32,32);
    auto *data=static_cast<float*>(x->data);for(unsigned t=0;t<8;++t)for(unsigned d=0;d<256;++d)data[t*256+d]=d<32?1.f:0.f;
    int sections[]={11,11,10,0};auto *out=ggml_rope_multi(ctx,x,pos,nullptr,64,sections,40,262144,1e7f,1.f,0.f,1.f,32.f,1.f);
    auto *graph=ggml_new_graph(ctx);ggml_build_forward_expand(graph,out);
    for(unsigned first=0;first<512;first+=8){
        auto *p=static_cast<int32_t*>(pos->data);for(unsigned a=0;a<4;++a)for(unsigned t=0;t<8;++t)p[a*8+t]=a<3?first+t:0;
        check(ggml_graph_compute_with_ctx(ctx,graph,1)==GGML_STATUS_SUCCESS,"official coefficient graph");
        float coefficients[512];check(b2r::coefficients(first,8,coefficients,512),"coefficient setup");
        const auto *values=static_cast<const float*>(out->data);
        for(unsigned t=0;t<8;++t)for(unsigned p=0;p<32;++p){
            check(std::memcmp(coefficients+t*64+p*2,values+t*256+p,4)==0,"cos coefficient differs from official IMRoPE");
            check(std::memcmp(coefficients+t*64+p*2+1,values+t*256+p+32,4)==0,"sin coefficient differs from official IMRoPE");
        }
    }
    ggml_free(ctx);
    std::puts("{\"coefficient_positions\":512,\"exact_official_coefficients\":32768,\"parameters\":\"IMRoPE40,nrot64,sections11/11/10/0,base1e7,text positions\"}");
}
struct Capture {
    FILE *file;unsigned tokens=0,position=0,cases=0;
    explicit Capture(FILE *value):file(value){}
    struct Input {const ggml_tensor *identity;std::vector<float> values;};
    std::map<unsigned,Input> inputs;
    static std::vector<float> copy(const ggml_tensor *a){
        std::vector<float> result;result.reserve(ggml_nelements(a));
        for(int64_t token=0;token<a->ne[2];++token)for(int64_t head=0;head<a->ne[1];++head)for(int64_t d=0;d<a->ne[0];++d){
            float v;std::memcpy(&v,(char*)a->data+token*a->nb[2]+head*a->nb[1]+d*a->nb[0],4);result.push_back(v);
        }
        return result;
    }
    static unsigned norm_layer(const ggml_tensor*t){
        std::string n=t->name;for(unsigned l:{3u,23u})if(n=="Qcur_normed-"+std::to_string(l)||n=="Kcur_normed-"+std::to_string(l))return l;
        return 999;
    }
    void put(const void*p,size_t n){check(std::fwrite(p,1,n,file)==n,"write fixture");}
    static unsigned layer(const ggml_tensor*t){
        if(t->op!=GGML_OP_ROPE)return 999;
        std::string n=t->name;
        for(unsigned l:{3u,23u})if(n=="Qcur-"+std::to_string(l)||n=="k_cache_in-"+std::to_string(l))return l;
        return 999;
    }
    static bool eval(ggml_tensor *t,bool ask,void *user){
        const unsigned l=layer(t),nl=norm_layer(t);if(ask)return l!=999||nl!=999;auto&s=*static_cast<Capture*>(user);
        if(nl!=999){check(t->type==GGML_TYPE_F32&&t->ne[0]==256&&(t->ne[1]==2||t->ne[1]==8)&&t->ne[2]==s.tokens,"norm capture shape");s.inputs[nl*16+unsigned(t->ne[1])]={t,copy(t)};return true;}
        check(l!=999,"unexpected capture");
        const auto*x=t->src[0],*pos=t->src[1];const auto heads=unsigned(x->ne[1]);
        check(x->type==GGML_TYPE_F32&&x->ne[0]==256&&(heads==2||heads==8)&&x->ne[2]==s.tokens&&!t->src[2]&&pos->type==GGML_TYPE_I32,"actual RoPE shape");
        const int32_t expected[]={0,64,40,0,262144,0x4b189680,0x3f800000,0,0x3f800000,0x42000000,0x3f800000,11,11,10,0,0};
        check(std::memcmp(expected,t->op_params,sizeof(expected))==0,"actual RoPE parameters");
        const auto*p=static_cast<const int32_t*>(pos->data);for(unsigned a=0;a<4;++a)for(unsigned token=0;token<s.tokens;++token)check(p[a*s.tokens+token]==int(a<3?s.position+token:0),"actual RoPE positions");
        uint32_t header[]={l,heads,s.tokens,s.position};s.put(header,sizeof(header));
        std::vector<float>coeff(s.tokens*64);check(b2r::coefficients(s.position,s.tokens,coeff.data(),coeff.size()),"bound coefficients");s.put(coeff.data(),coeff.size()*4);
        // The allocator may legally alias ROPE output onto its dead input.
        // Snapshot the actual preceding norm output before ROPE executes.
        auto it=s.inputs.find(l*16+heads);check(it!=s.inputs.end()&&it->second.identity==x,"RoPE input capture edge");
        s.put(it->second.values.data(),it->second.values.size()*4);auto output=copy(t);s.put(output.data(),output.size()*4);s.inputs.erase(it);
        ++s.cases;return true;
    }
};
int main(int argc,char**argv){
    check(argc==3,"usage: capture model.gguf fixture.bin");llama_log_set(quiet,nullptr);llama_backend_init();verify_coefficients();
    auto mp=llama_model_default_params();mp.n_gpu_layers=0;mp.use_extra_bufts=false;auto *model=llama_model_load_from_file(argv[1],mp);check(model,"model load");
    Capture cap{std::fopen(argv[2],"wb")};check(cap.file,"fixture open");uint32_t header[]={0x52303634,1,12};cap.put(header,sizeof(header));
    auto cp=llama_context_default_params();cp.n_ctx=512;cp.n_batch=cp.n_ubatch=8;cp.n_seq_max=1;cp.n_threads=cp.n_threads_batch=1;
    cp.op_offload=false;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;cp.cb_eval=Capture::eval;cp.cb_eval_user_data=&cap;
    auto *ctx=llama_init_from_model(model,cp);check(ctx,"context create");
    const std::string text="A small observatory records the sky each night. Mira counted 17 meteors, then checked the temperature: -3.25 degrees.";
    std::vector<llama_token>tokens(128);check(llama_tokenize(llama_model_get_vocab(model),text.data(),int(text.size()),tokens.data(),128,true,false)>=17,"token fixture");
    for(unsigned n:{8u,1u,8u}){
        cap.tokens=n;cap.inputs.clear();auto b=llama_batch_init(n,0,1);b.n_tokens=n;
        for(unsigned i=0;i<n;++i){b.token[i]=tokens[cap.position+i];b.pos[i]=cap.position+i;b.n_seq_id[i]=1;b.seq_id[i][0]=0;b.logits[i]=0;}
        check(llama_decode(ctx,b)==0&&cap.inputs.empty(),"actual RoPE capture");llama_batch_free(b);cap.position+=n;
    }
    check(cap.cases==12,"missing model RoPE operations");std::fclose(cap.file);llama_free(ctx);llama_model_free(model);llama_backend_free();
    std::puts("{\"rope_reference\":true,\"layers\":[3,23],\"requests\":[8,1,8],\"captured_operations\":12}");
}
