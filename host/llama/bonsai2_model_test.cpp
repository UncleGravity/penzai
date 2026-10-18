#include "bonsai2_model.h"
#include "bonsai2_rope.h"
#include "bonsai2_projection_fixture.h"
#include "../engine/experimental/bonsai2_weights.h"
#include "ggml.h"
#include "llama.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
namespace bm=penzai::experimental::bonsai2_model;
namespace bg=penzai::experimental::bonsai2_graph;
namespace b2=penzai::experimental::bonsai2;
namespace bp=bonsai2_projection_fixture;
#define CHECK(x)do{if(!(x)){std::fprintf(stderr,"model test line%d: %s\n",__LINE__,#x);std::exit(1);}}while(0)
static void quiet(ggml_log_level,const char*,void*){}
static bool cpu_eval(ggml_tensor*,bool ask,void*user){if(ask)++*static_cast<unsigned*>(user);return false;}
struct Capture{
    bg::Profile&profile;bg::Recognized bindings;
    static int32_t run(void*user,const penzai_graph_request*r,penzai_graph_result*out){auto&s=*static_cast<Capture*>(user);
        auto*c=penzai_graph_capture_create(1<<20);CHECK(c);
        for(int i=0;i<ggml_graph_n_nodes(r->graph);++i)penzai_graph_capture_eval(ggml_graph_node(r->graph,i),true,c);
        s.bindings=s.profile.recognize(*r,*c);penzai_graph_capture_free(c);
        *out={sizeof(*out),r->first_position+r->token_count,0,0,0};return 0;
    }
};
struct Mock{
    struct Allocation{b2::recipes::Asset asset;std::string name;bm::Role role;};
    const bg::Recognized&bindings;std::map<std::string,const bg::Binding*>sources;
    std::vector<Allocation>live;uint64_t next=0x100000,bytes=0,mutable_bytes=0;
    unsigned installed=0,released=0,fail_install=0,bad_install=0,executions=0,reads=0,committed=0;
    unsigned q2_tiles=0,gate_values=0,raw_images=0,zero_images=0,fail_execute=0,fail_read=0,nonfinite_read=0;
    bool negative_logits=false,inspect=true;
    explicit Mock(const bg::Recognized&r):bindings(r){for(const auto&w:r.weights)sources.emplace(w.name,&w);for(const auto&w:r.transforms)sources.emplace(w.name,&w);}
    template<size_t N>void tile(const bg::Binding&w,unsigned columns,unsigned rows,unsigned first,const uint8_t*image){
        std::array<bp::Beat,N>expected;CHECK(bp::pack(b2::Matrix{b2::Format::q2_0_g64,w.data,size_t(w.bytes),columns,rows},first,expected));
        const size_t port_bytes=N*16;const uint8_t*actual=image+size_t(first/16)*N*64;
        for(unsigned port=0;port<4;++port)for(size_t beat=0;beat<N;++beat)CHECK(!std::memcmp(actual+port*port_bytes+beat*16,expected[beat].data()+port*16,16));++q2_tiles;
    }
    void verify(const std::string&name,const void*data,size_t size,bm::Role role){
        if(role!=bm::Role::immutable){for(size_t i=0;i<size;++i)CHECK(static_cast<const uint8_t*>(data)[i]==0);++zero_images;return;}
        if(name=="constant.ones512"){CHECK(size==2048);for(unsigned i=0;i<512;++i)CHECK(static_cast<const float*>(data)[i]==1);return;}
        if(name=="constant.rope512"){CHECK(size==512*256);std::array<float,512>expected;
            for(unsigned p=0;p<512;p+=8){CHECK(penzai::experimental::bonsai2_rope::coefficients(p,8,expected.data(),expected.size()));CHECK(!std::memcmp(static_cast<const uint8_t*>(data)+p*256,expected.data(),sizeof(expected)));}return;}
        auto it=sources.find(name);CHECK(it!=sources.end()&&it->second->bytes==size);const auto&w=*it->second;
        bool gate=name.find("ssm_alpha.weight")!=std::string::npos||name.find("ssm_beta.weight")!=std::string::npos;
        bool q2=name=="token_embd.weight"||name.find("ffn_gate.weight")!=std::string::npos||name.find("ffn_up.weight")!=std::string::npos||name.find("ffn_down.weight")!=std::string::npos||
            name.find("attn_q.weight")!=std::string::npos||name.find("attn_k.weight")!=std::string::npos||name.find("attn_v.weight")!=std::string::npos||name.find("attn_output.weight")!=std::string::npos||
            name.find("attn_qkv.weight")!=std::string::npos||name.find("attn_gate.weight")!=std::string::npos||name.find("ssm_out.weight")!=std::string::npos;
        if(gate){CHECK(size==131072);for(unsigned group=0;group<4;++group)for(unsigned x=0;x<2048;++x)for(unsigned lane=0;lane<4;++lane){
            CHECK(!std::memcmp(static_cast<const uint8_t*>(data)+((group*2048+x)*4+lane)*4,static_cast<const uint8_t*>(w.data)+((group*4+lane)*2048+x)*4,4));++gate_values;}}
        else if(q2){unsigned columns=name.find("ffn_down.weight")!=std::string::npos?6144:2048,rows=unsigned(size/(columns/64*18));
            for(unsigned first:{0u,(rows/32)*16,rows-16})if(columns==2048)tile<144>(w,columns,rows,first,static_cast<const uint8_t*>(data));else tile<432>(w,columns,rows,first,static_cast<const uint8_t*>(data));}
        else{CHECK(!std::memcmp(data,w.data,size));++raw_images;}
    }
    static b2::recipes::Asset install(void*user,const char*name,const void*data,size_t size,bm::Role role){auto&s=*static_cast<Mock*>(user);
        ++s.installed;if(s.installed==s.fail_install)throw std::runtime_error("injected installation failure");
        if(s.inspect)s.verify(name,data,size,role);b2::recipes::Asset asset{s.next,size};s.next+=(size+63)&~uint64_t(63);s.next+=64;
        if(s.installed==s.bad_install)asset.address+=1;
        s.live.push_back({asset,name,role});s.bytes+=size;if(role!=bm::Role::immutable)s.mutable_bytes+=size;return asset;
    }
    static void release(void*user,b2::recipes::Asset a)noexcept{auto&s=*static_cast<Mock*>(user);CHECK(!s.live.empty());
        const auto&last=s.live.back();CHECK(last.asset.address==a.address&&last.asset.bytes==a.bytes);s.live.pop_back();++s.released;}
    static bool execute(void*user,const b2::recipes::Plan&plan,uint32_t position,uint32_t tokens){auto&s=*static_cast<Mock*>(user);++s.executions;
        CHECK(position==s.committed&&tokens>=1&&tokens<=8&&!plan.commands.empty());
        for(size_t i=0;i<plan.commands.size();++i){const auto&r=plan.commands[i];CHECK(r.words[1]==i+1&&(r.words[0]>>16)==1&&(r.words[0]&255)<=12);
            for(unsigned a=0;a<4;++a){uint64_t address=uint64_t(r.words[18+2*a])|(uint64_t(r.words[19+2*a])<<32);if(!address)continue;bool bound=false;
                for(const auto&allocation:s.live)bound|=address>=allocation.asset.address&&address<allocation.asset.address+allocation.asset.bytes;CHECK(bound);}}
        if(s.executions==s.fail_execute)return false;s.committed+=tokens;return true;
    }
    static bool read(void*user,b2::recipes::Asset a,size_t offset,void*out,size_t bytes){auto&s=*static_cast<Mock*>(user);++s.reads;
        bool found=false;for(const auto&x:s.live)found|=x.name=="work.logits"&&x.asset.address==a.address&&x.asset.bytes==a.bytes;
        CHECK(found&&offset==0&&bytes==248320*4&&a.bytes==bytes);if(s.reads==s.fail_read)return false;
        auto*f=static_cast<float*>(out);std::fill(f,f+248320,s.negative_logits?-3.f:1.f);
        if(s.negative_logits)f[0]=-2;else f[123]=f[456]=7;
        if(s.reads==s.nonfinite_read)f[248319]=INFINITY;return true;
    }
    bm::InstallCallbacks installer(){return {this,install,release};}
    bm::ExecuteCallbacks executor(){return {this,execute,read};}
};
static llama_context*context(llama_model*model,unsigned&cpu_calls){auto p=llama_context_default_params();p.n_ctx=512;p.n_batch=8;p.n_ubatch=8;p.n_seq_max=1;
    p.n_threads=p.n_threads_batch=1;p.n_rs_seq=0;p.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;p.op_offload=false;p.cb_eval=cpu_eval;p.cb_eval_user_data=&cpu_calls;
    auto*c=llama_init_from_model(model,p);CHECK(c);return c;}
static int decode(llama_context*ctx,unsigned n,unsigned position,bool emit){auto b=llama_batch_init(n,0,1);b.n_tokens=n;
    for(unsigned i=0;i<n;++i){b.token[i]=123+((position+i)*17)%1000;b.pos[i]=position+i;b.n_seq_id[i]=1;b.seq_id[i][0]=0;b.logits[i]=emit&&i+1==n;}
    int status=llama_decode(ctx,b);llama_batch_free(b);return status;}
int main(int argc,char**argv){CHECK(argc==2);llama_log_set(quiet,nullptr);llama_backend_init();bg::Profile profile(argv[1]);auto mp=llama_model_default_params();
    ggml_backend_dev_t devices[]={nullptr};mp.devices=devices;mp.n_gpu_layers=0;mp.use_extra_bufts=false;auto*model=llama_model_load_from_file(argv[1],mp);CHECK(model);
    unsigned cpu_calls=0;Capture capture{profile,{}};auto*probe=context(model,cpu_calls);CHECK(penzai_llama_set_graph_executor(probe,512,Capture::run,&capture));CHECK(decode(probe,1,0,false)==0);
    unsigned negatives=0,sessions=0;bm::InstallationStats stats{};Mock oracle(capture.bindings);
    {
        bm::InstalledModel installed(capture.bindings,oracle.installer());stats=installed.statistics();CHECK(stats.images==373&&oracle.zero_images==49);
        CHECK(stats.immutable_bytes+stats.mutable_bytes==oracle.bytes&&stats.mutable_bytes==oracle.mutable_bytes);
        const auto&m=installed.assets();CHECK(m.embedding.tied_matrix.address==m.output.tied_matrix.address&&m.embedding.signs2048.address==m.output.signs2048.address);
        CHECK(std::count_if(oracle.live.begin(),oracle.live.end(),[](const auto&a){return a.name=="token_embd.weight";})==1);
        installed.validateBindings(capture.bindings);
        for(unsigned list=0;list<3;++list)for(unsigned mutation=0;mutation<5;++mutation){auto changed=capture.bindings;auto&v=list==0?changed.weights:list==1?changed.states:changed.transforms;
            if(mutation==0)v[0].name+="!";else if(mutation==1)++v[0].tensor_identity;else if(mutation==2)v[0].data=nullptr;else if(mutation==3)++v[0].bytes;else v.pop_back();
            bool rejected=false;try{installed.validateBindings(changed);}catch(const std::exception&){rejected=true;}CHECK(rejected);++negatives;
        }
    }CHECK(oracle.live.empty()&&oracle.released==oracle.installed);
    for(unsigned fail:{1u,4u,7u}){Mock m(capture.bindings);m.fail_install=fail;bool rejected=false;try{bm::InstalledModel x(capture.bindings,m.installer());}catch(const std::exception&){rejected=true;}
        CHECK(rejected&&m.live.empty()&&m.released+1==m.installed);++negatives;}
    {Mock m(capture.bindings);m.bad_install=3;bool rejected=false;try{bm::InstalledModel x(capture.bindings,m.installer());}catch(const std::exception&){rejected=true;}CHECK(rejected&&m.live.empty()&&m.released==m.installed);++negatives;}
    // Packing failure is explicit for reserved codes, nonfinite scales and bad geometry.
    {const auto&i=*std::find_if(capture.bindings.weights.begin(),capture.bindings.weights.end(),[](const auto&w){return w.name=="blk.0.attn_qkv.weight";});
        std::vector<uint8_t>raw(static_cast<const uint8_t*>(i.data),static_cast<const uint8_t*>(i.data)+9216),packed(9216);
        CHECK(b2::weights::packQ2Tile(raw.data(),raw.size(),2048,16,0,packed.data(),packed.size()));
        auto old=raw[2];raw[2]|=3;CHECK(!b2::weights::packQ2Tile(raw.data(),raw.size(),2048,16,0,packed.data(),packed.size()));raw[2]=old;
        raw[0]=0;raw[1]=0x7c;CHECK(!b2::weights::packQ2Tile(raw.data(),raw.size(),2048,16,0,packed.data(),packed.size()));
        CHECK(!b2::weights::packQ2Tile(raw.data(),raw.size(),2048,16,1,packed.data(),packed.size()));negatives+=3;
    }
    for(unsigned mode=0;mode<4;++mode){Mock transport(capture.bindings);transport.inspect=false;
        {bm::Session session(profile,transport.installer(),transport.executor());auto*ctx=context(model,cpu_calls);
            CHECK(penzai_llama_set_graph_executor(ctx,512,bm::Session::intercept,&session));CHECK(decode(ctx,3,0,false)==0);
            CHECK(session.position()==3&&!session.poisoned()&&transport.reads==0&&transport.installed==373);
            penzai_graph_result result{};result.struct_size=sizeof(result);CHECK(!penzai_llama_get_graph_result(ctx,&result));
            if(mode==1)transport.fail_read=1;if(mode==2)transport.nonfinite_read=1;
            int status=decode(ctx,5,3,true);
            if(mode==1||mode==2){CHECK(status!=0&&session.poisoned()&&session.position()==3&&transport.committed==8);}
            else{if(status)std::fprintf(stderr,"session error: %s\n",session.error().c_str());CHECK(status==0&&session.position()==8&&transport.committed==8);
                CHECK(penzai_llama_get_graph_result(ctx,&result)&&result.token==123&&result.winning_logit==7&&llama_get_logits(ctx)==nullptr);
                transport.negative_logits=true;CHECK(decode(ctx,1,8,true)==0);CHECK(penzai_llama_get_graph_result(ctx,&result)&&result.token==0&&result.winning_logit==-2);
                if(mode==0){transport.fail_execute=transport.executions+1;CHECK(decode(ctx,1,9,false)!=0&&session.poisoned()&&session.position()==9&&transport.committed==9);}
            }
            if(mode!=3){unsigned executions=transport.executions,reads=transport.reads;CHECK(!penzai_llama_get_graph_result(ctx,&result));
                CHECK(decode(ctx,1,session.position(),false)!=0&&transport.executions==executions&&transport.reads==reads);CHECK(!session.error().empty());++negatives;
            }else CHECK(!session.poisoned());
            llama_free(ctx);++sessions;
        }CHECK(transport.live.empty()&&transport.released==transport.installed);
    }
    CHECK(cpu_calls==0);llama_free(probe);llama_model_free(model);llama_backend_free();
    std::printf("{\"bonsai2_model_installer\":true,\"passed\":true,\"images\":%u,\"immutable_bytes\":%llu,\"mutable_bytes\":%llu,\"sampled_q2_tiles\":%u,\"gate_values\":%u,\"zero_images\":%u,\"binding_and_lifecycle_rejections\":%u,\"hook_sessions\":%u,\"cpu_graph_calls\":%u,\"device_execution\":\"mock transport only\",\"full_model_numerical_validation\":false}\n",stats.images,(unsigned long long)stats.immutable_bytes,(unsigned long long)stats.mutable_bytes,oracle.q2_tiles,oracle.gate_values,oracle.zero_images,negatives,sessions,cpu_calls);
}
