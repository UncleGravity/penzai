// Test-only snapshots at the actual official CPU FLASH_ATTN_EXT operation.
// This captures the exact post-RoPE Q and populated F16 cache, not a duplicate
// attention graph. The binary fixture is little-endian, like the simulation host.
#include "llama.h"
#include "ggml.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
static void check(bool v,const char *s){if(!v){std::fprintf(stderr,"%s\n",s);std::exit(1);}}
static void quiet(enum ggml_log_level,const char*,void*){}
struct Capture {
    FILE *file; uint32_t tokens=0,history=0,ordinal=0,cases=0;
    void put(const void *p,size_t n){check(std::fwrite(p,1,n,file)==n,"fixture write");}
    template<class T> T at(const ggml_tensor *t,size_t d,size_t position,size_t head){
        T v;std::memcpy(&v,(const char*)t->data+d*t->nb[0]+position*t->nb[1]+head*t->nb[2],sizeof(v));return v;
    }
    static bool eval(ggml_tensor *t,bool ask,void *p){
        auto &s=*static_cast<Capture*>(p);
        if(ask)return t->op==GGML_OP_FLASH_ATTN_EXT;
        check(t->op==GGML_OP_FLASH_ATTN_EXT,"callback opcode");
        const auto ordinal=s.ordinal++;
        if(ordinal!=0 && ordinal!=5)return true;
        const auto *q=t->src[0],*k=t->src[1],*v=t->src[2],*mask=t->src[3];
        check(q && k && v && mask && !t->src[4] && q->type==GGML_TYPE_F32 && k->type==GGML_TYPE_F16 &&
              v->type==GGML_TYPE_F16 && t->type==GGML_TYPE_F32 && q->ne[0]==256 && q->ne[1]==s.tokens && q->ne[2]==8 &&
              k->ne[0]==256 && k->ne[1]>=s.history+s.tokens && k->ne[2]==2 &&
              v->ne[0]==256 && v->ne[1]==k->ne[1] && v->ne[2]==2 &&
              t->ne[0]==256 && t->ne[1]==8 && t->ne[2]==s.tokens,"unexpected actual attention geometry");
        float scale;std::memcpy(&scale,t->op_params,4);check(scale==0.0625f,"attention scale");
        for(size_t token=0;token<s.tokens;++token)
            for(size_t pos=0;pos<size_t(k->ne[1]);++pos)
                check(s.at<uint16_t>(mask,pos,token,0)==(pos<=s.history+token?0:0xfc00),"actual causal mask");
        uint32_t header[]={3+4*ordinal,s.tokens,s.history};s.put(header,sizeof(header));
        for(size_t token=0;token<s.tokens;++token)for(size_t head=0;head<8;++head)for(size_t d=0;d<256;++d){
            auto x=s.at<float>(q,d,token,head);s.put(&x,4);
        }
        for(const auto *a:{k,v})for(size_t pos=0;pos<s.history+s.tokens;++pos)for(size_t head=0;head<2;++head)for(size_t d=0;d<256;++d){
            auto x=s.at<uint16_t>(a,d,pos,head);s.put(&x,2);
        }
        for(size_t token=0;token<s.tokens;++token)for(size_t head=0;head<8;++head)for(size_t d=0;d<256;++d){
            auto x=s.at<float>(t,d,head,token);s.put(&x,4);
        }
        ++s.cases;return true;
    }
};
int main(int argc,char **argv){
    check(argc==3,"usage: capture model.gguf fixture.bin");llama_log_set(quiet,nullptr);llama_backend_init();
    auto mp=llama_model_default_params();mp.n_gpu_layers=0;mp.use_extra_bufts=false;
    auto *model=llama_model_load_from_file(argv[1],mp);check(model,"model load");
    Capture capture{std::fopen(argv[2],"wb")};check(capture.file,"fixture create");
    const uint32_t header[]={0x41323536,1,6};capture.put(header,sizeof(header));
    auto cp=llama_context_default_params();cp.n_ctx=512;cp.n_batch=cp.n_ubatch=8;
    cp.n_seq_max=1;cp.n_threads=cp.n_threads_batch=1;cp.op_offload=false;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;cp.cb_eval=Capture::eval;cp.cb_eval_user_data=&capture;
    auto *ctx=llama_init_from_model(model,cp);check(ctx,"context create");
    std::string text="A small observatory records the sky each night. Mira counted 17 meteors, then checked the temperature: -3.25 degrees.";
    std::vector<llama_token> tokens(128);
    int n=llama_tokenize(llama_model_get_vocab(model),text.data(),int(text.size()),tokens.data(),int(tokens.size()),true,false);
    check(n>=17,"token fixture");
    for(uint32_t count:{8u,1u,8u}){
        capture.tokens=count;capture.ordinal=0;
        auto batch=llama_batch_init(int(count),0,1);batch.n_tokens=int(count);
        for(uint32_t i=0;i<count;++i){batch.token[i]=tokens[capture.history+i];batch.pos[i]=int(capture.history+i);
            batch.n_seq_id[i]=1;batch.seq_id[i][0]=0;batch.logits[i]=0;}
        check(llama_decode(ctx,batch)==0 && capture.ordinal==6,"actual attention capture");
        llama_batch_free(batch);capture.history+=count;
    }
    check(capture.cases==6,"case count");std::fclose(capture.file);llama_free(ctx);llama_model_free(model);llama_backend_free();
    std::puts("{\"attention_reference\":true,\"layers\":[3,23],\"requests\":[8,1,8],\"captured_operations\":6}");
}
