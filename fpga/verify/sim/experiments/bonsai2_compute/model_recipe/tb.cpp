#include "../recipe_fixture.h"
#include "bonsai2_model.h"
#include "ggml-backend.h"
#include <map>
namespace bm=penzai::experimental::bonsai2_model;
namespace bg=penzai::experimental::bonsai2_graph;
static void quiet(ggml_log_level,const char*,void*){}
struct Reference{
    std::map<std::string,std::vector<float>>values;
    static bool capture(ggml_tensor*t,bool ask,void*user){auto&s=*static_cast<Reference*>(user);std::string name=ggml_get_name(t);
        bool wanted=name=="model.input_embed"||name.rfind("l_out-",0)==0;
        if(ask)return wanted;if(!wanted)return true;
        require(t->type==GGML_TYPE_F32&&ggml_is_contiguous(t),"CPU checkpoint representation");
        auto&v=s.values[name];v.resize(ggml_nelements(t));ggml_backend_tensor_get(t,v.data(),0,v.size()*4);return true;
    }
};
static void compare(const std::vector<float>&actual,const std::vector<float>&expected,const char*name,unsigned position){
    require(actual.size()==expected.size()&&!actual.empty(),"full model checkpoint extent");
    double error=0,power=0,product=0,actual_power=0,maximum=0;
    for(size_t i=0;i<actual.size();++i){require(std::isfinite(actual[i])&&std::isfinite(expected[i]),"finite full model value");
        double e=double(actual[i])-expected[i];error+=e*e;power+=double(expected[i])*expected[i];actual_power+=double(actual[i])*actual[i];product+=double(actual[i])*expected[i];maximum=std::max(maximum,std::abs(e));}
    double relative=std::sqrt(error/std::max(power,1e-30)),cosine=product/std::sqrt(std::max(power*actual_power,1e-30));
    std::printf("{\"checkpoint\":\"%s\",\"position\":%u,\"values\":%zu,\"relative_l2\":%.9g,\"cosine\":%.9g,\"max_abs\":%.9g}\n",name,position,actual.size(),relative,cosine,maximum);std::fflush(stdout);
    require(relative<.05,"full model gross numerical regression"); // Characterization guard; greedy/logits checked separately.
}
struct Backend{
    Device device;Pool pool;Reference&reference;
    uint32_t position=0,tokens=0,residual_adds=0;uint64_t installed=0;std::vector<float>logits;
    explicit Backend(Reference&r):reference(r){}
    static recipe::Asset install(void*user,const char*name,const void*data,size_t bytes,bm::Role role){auto&s=*static_cast<Backend*>(user);++s.installed;return s.pool.add(name,data,bytes,role!=bm::Role::immutable);}
    static void release(void*user,recipe::Asset a)noexcept{auto&s=*static_cast<Backend*>(user);require(!s.pool.buffers.empty()&&s.pool.buffers.back().asset.address==a.address,"installation reverse ownership");s.pool.buffers.pop_back();}
    static bool execute(void*user,const recipe::Plan&plan,uint32_t position,uint32_t tokens){auto&s=*static_cast<Backend*>(user);
        require(position==s.position,"RTL session position");s.tokens=tokens;s.residual_adds=0;
        s.device.checkpoint=[&](Device&d,const c::Record&r){const auto&w=r.words;
            // The embedding inverse transform ends with one MUL per token.
            if((w[0]&255)==8&&w[10]==1&&((w[5]>>17)&3)==1&&(w[5]&131071)==(tokens-1)*8192){
                compare(d.output(tokens),s.reference.values.at("model.input_embed"),"embedding",position);
            }
            if((w[0]&255)==8&&w[10]==0&&w[5]==(1u<<17)){
                if(++s.residual_adds%2==0){unsigned layer=s.residual_adds/2-1;std::string name="l_out-"+std::to_string(layer);auto output=d.output(tokens);auto&expected=s.reference.values.at(name);
                    if(expected.size()==2048&&output.size()>2048)output=std::vector<float>(output.end()-2048,output.end());compare(output,expected,name.c_str(),position);
                }
            }
        };
        uint64_t start=s.device.cycle;s.device.execute(plan,s.pool);s.device.checkpoint={};require(s.residual_adds==48,"complete24layer execution");s.position+=tokens;
        std::printf("{\"full_model_rtl_batch\":true,\"position\":%u,\"tokens\":%u,\"commands\":%zu,\"cycles_including_checkpoint_readback\":%llu,\"projection_weight_bytes\":%llu,\"dma_load_bytes\":%llu,\"dma_store_bytes\":%llu}\n",position,tokens,plan.commands.size(),(unsigned long long)(s.device.cycle-start),(unsigned long long)plan.weight_bytes,(unsigned long long)plan.load_bytes,(unsigned long long)plan.store_bytes);std::fflush(stdout);return true;
    }
    static bool read(void*user,recipe::Asset a,size_t offset,void*out,size_t bytes){auto&s=*static_cast<Backend*>(user);auto&b=s.pool.find(a.address+offset,bytes);require(b.name=="work.logits"&&bytes==248320*4&&offset==0,"logits readback only");std::memcpy(out,b.data.data()+offset,bytes);s.logits.resize(bytes/4);std::memcpy(s.logits.data(),out,bytes);return true;}
};
static bool noCPU(ggml_tensor*,bool ask,void*user){if(ask)++*static_cast<unsigned*>(user);return false;}
static llama_context*context(llama_model*m,ggml_backend_sched_eval_callback cb,void*user){auto p=llama_context_default_params();p.n_ctx=512;p.n_batch=p.n_ubatch=8;p.n_seq_max=1;p.n_rs_seq=0;p.n_threads=p.n_threads_batch=4;p.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;p.op_offload=false;p.cb_eval=cb;p.cb_eval_user_data=user;auto*ctx=llama_init_from_model(m,p);require(ctx,"model context");return ctx;}
static int decode(llama_context*ctx,llama_token token,unsigned position){auto b=llama_batch_init(1,0,1);b.n_tokens=1;b.token[0]=token;b.pos[0]=position;b.n_seq_id[0]=1;b.seq_id[0][0]=0;b.logits[0]=1;int status=llama_decode(ctx,b);llama_batch_free(b);return status;}
int main(int argc,char**argv){
    Verilated::commandArgs(argc,argv);require(argc==2||argc==3,"usage: model-recipe MODEL [STEPS1..8]");unsigned steps=argc==3?unsigned(std::stoul(argv[2])):2;require(steps>=1&&steps<=8,"model test steps");
    llama_log_set(quiet,nullptr);llama_backend_init();bg::Profile profile(argv[1]);auto mp=llama_model_default_params();ggml_backend_dev_t devices[]={nullptr};mp.devices=devices;mp.n_gpu_layers=0;mp.use_extra_bufts=false;auto*model=llama_model_load_from_file(argv[1],mp);require(model,"model load");
    Reference reference;auto*cpu=context(model,Reference::capture,&reference);unsigned cpu_graph_calls=0;auto*hardware=context(model,noCPU,&cpu_graph_calls);
    Backend backend(reference);
    {
        bm::Session session(profile,{&backend,Backend::install,Backend::release},{&backend,Backend::execute,Backend::read});require(penzai_llama_set_graph_executor(hardware,512,bm::Session::intercept,&session),"install finite graph executor");
        llama_token token=123;
        for(unsigned position=0;position<steps;++position){reference.values.clear();require(decode(cpu,token,position)==0,"CPU model reference");const float*p=llama_get_logits(cpu);require(p,"CPU logits");std::vector<float>expected(p,p+248320);
            int status=decode(hardware,token,position);if(status)std::fprintf(stderr,"RTL graph error: %s\n",session.error().c_str());require(status==0&&!session.poisoned(),"RTL whole model decode");
            compare(backend.logits,expected,"logits",position);uint32_t cpu_winner=unsigned(std::max_element(expected.begin(),expected.end())-expected.begin()),rtl_winner=unsigned(std::max_element(backend.logits.begin(),backend.logits.end())-backend.logits.begin());
            unsigned cpu_rank=0;for(float x:expected)cpu_rank+=x>expected[rtl_winner];
            penzai_graph_result result{};result.struct_size=sizeof(result);require(penzai_llama_get_graph_result(hardware,&result)&&result.token==int(rtl_winner)&&result.committed_tokens==position+1,"published RTL winner");
            std::printf("{\"position\":%u,\"input_token\":%d,\"cpu_winner\":%u,\"rtl_winner\":%u,\"rtl_winner_cpu_rank\":%u,\"cpu_winning_logit\":%.9g,\"rtl_winning_logit\":%.9g,\"cpu_graph_calls_in_device_session\":%u}\n",position,token,cpu_winner,rtl_winner,cpu_rank,expected[cpu_winner],backend.logits[rtl_winner],cpu_graph_calls);std::fflush(stdout);
            require(cpu_winner==rtl_winner,"full model greedy mismatch");require(cpu_graph_calls==0&&session.position()==position+1&&llama_get_logits(hardware)==nullptr,"device graph isolation");token=int(cpu_winner);
        }
        require(backend.installed==373,"model installed once");
        llama_free(hardware);
    }
    require(backend.pool.buffers.empty(),"model allocation cleanup");llama_free(cpu);llama_model_free(model);llama_backend_free();
    std::printf("PASS actual complete model RTL steps=%u commands=%llu cycles=%llu cpu_graph_calls=0\n",steps,(unsigned long long)backend.device.recipe_commands,(unsigned long long)backend.device.cycle);
}
