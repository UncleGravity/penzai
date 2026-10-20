#include "bonsai2_model.h"
#include "bonsai2_model_c.h"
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
    unsigned plan_installs=0,plan_runs=0;
    struct Template {std::vector<uint8_t>bytes;uint32_t tokens;};
    std::map<uint64_t,Template>templates;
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
static void patchTemplate(b2::command::Record&record,b2::recipes::PatchKind kind,const uint32_t*ids,uint32_t position,uint32_t tokens){
    auto&r=record.words;
    switch(kind){
        case b2::recipes::PatchKind::none:break;
        case b2::recipes::PatchKind::embedding_tokens:for(unsigned i=0;i<tokens;++i)r[10+i]=ids[i];break;
        case b2::recipes::PatchKind::rope_position:r[11]=position;break;
        case b2::recipes::PatchKind::attention_position:r[10]=position;break;
        case b2::recipes::PatchKind::coefficient_address:
        case b2::recipes::PatchKind::cache_append_address:{
            uint64_t a=uint64_t(r[18])|(uint64_t(r[19])<<32);
            a+=uint64_t(position)*(kind==b2::recipes::PatchKind::coefficient_address?256:1024);
            r[18]=uint32_t(a);r[19]=uint32_t(a>>32);break;}
        default:CHECK(false);
    }
}
static unsigned plan_tests(const b2::recipes::Model&model){
    bm::Plans plans(model);unsigned checks=0;
    auto compare=[&](unsigned n,unsigned position,bool emit,bool reuse){
        std::array<uint32_t,8>ids{};for(unsigned i=0;i<n;++i)ids[i]=(position*127+i*19)%248320;
        ids[n-1]=248319;bool hit;
        const auto&cached=plans.get(ids.data(),n,position,emit,reuse,hit);
        auto fresh=b2::recipes::wholeModel(model,ids.data(),n,position,emit);
        CHECK(cached.weight_bytes==fresh.weight_bytes&&cached.load_bytes==fresh.load_bytes&&cached.store_bytes==fresh.store_bytes&&cached.commands.size()==fresh.commands.size());
        for(size_t i=0;i<fresh.commands.size();++i)CHECK(cached.commands[i].words==fresh.commands[i].words);
        ++checks;return hit;
    };
    for(unsigned n=1;n<=8;++n)for(bool emit:{false,true}){
        CHECK(!compare(n,0,emit,true));
        for(unsigned position:{1u,255u,256u,512-n})CHECK(compare(n,position,emit,true));
        CHECK(!compare(n,17,emit,false));
    }
    // Two entries retain both growth/shrink shapes; a third evicts the oldest.
    compare(8,0,false,true);compare(1,8,true,true);CHECK(compare(8,9,false,true));CHECK(compare(1,17,true,true));
    CHECK(!compare(3,18,true,true));CHECK(!compare(8,21,false,true));
    std::array<uint32_t,8>ids{};bool hit;
    const auto&before=plans.get(ids.data(),8,24,false,true,hit);const auto saved=before;
    auto rejected=[&](auto call){bool failed=false;try{call();}catch(const std::exception&){failed=true;}CHECK(failed);++checks;};
    rejected([&]{plans.get(nullptr,8,24,false,true,hit);});
    rejected([&]{plans.get(ids.data(),0,24,false,true,hit);});
    rejected([&]{plans.get(ids.data(),9,24,false,true,hit);});
    rejected([&]{plans.get(ids.data(),8,505,false,true,hit);});
    ids[7]=248320;rejected([&]{plans.get(ids.data(),8,24,false,true,hit);});ids[7]=0;
    const auto&after=plans.get(ids.data(),8,24,false,true,hit);CHECK(hit&&after.commands.size()==saved.commands.size());
    for(size_t i=0;i<after.commands.size();++i)CHECK(after.commands[i].words==saved.commands[i].words);
    for(unsigned n=1;n<=8;++n)for(bool emit:{false,true}){
        const auto origin=plans.getTemplate(n,emit,hit);CHECK(origin.template_id&&origin.template_tokens==n&&!origin.template_patches.empty()&&!origin.overlaps.empty());
        CHECK(plans.getTemplate(n,emit,hit).template_id==origin.template_id&&hit);
        for(unsigned position:{0u,255u,512-n}){
            std::array<uint32_t,8>tokens{};for(unsigned i=0;i<n;++i)tokens[i]=(position*127+i*19)%248320;
            auto patched=origin;
            for(const auto&patch:origin.template_patches)patchTemplate(patched.commands.at(patch.record),patch.kind,tokens.data(),position,n);
            const auto fresh=b2::recipes::wholeModel(model,tokens.data(),n,position,emit);
            CHECK(patched.commands.size()==fresh.commands.size()&&patched.overlaps.size()==fresh.overlaps.size());
            for(size_t i=0;i<fresh.commands.size();++i)CHECK(patched.commands[i].words==fresh.commands[i].words);
            for(size_t i=0;i<fresh.overlaps.size();++i)CHECK(patched.overlaps[i].record==fresh.overlaps[i].record&&patched.overlaps[i].dma_followers==fresh.overlaps[i].dma_followers);
            ++checks;
        }
    }
    return checks;
}
static unsigned c_api_tests(const char*path,llama_model*model,bg::Recognized&bindings,unsigned&cpu_calls,bool resident=false){
    Mock transport(bindings);transport.inspect=false;unsigned checks=0;
    penzai_bonsai2_callbacks callbacks{&transport,
        [](void*u,const char*n,const void*d,size_t bytes,uint32_t role,penzai_bonsai2_asset*out)->bool{
            try{auto a=Mock::install(u,n,d,bytes,bm::Role(role));*out={a.address,a.bytes};return true;}catch(...){return false;}},
        [](void*u,penzai_bonsai2_asset a){Mock::release(u,{a.address,a.bytes});},
        [](void*u,const uint8_t*bytes,size_t count,uint32_t position,uint32_t tokens)->bool{
            b2::recipes::Plan plan;for(size_t i=0;i<count;++i){b2::command::Record record(b2::command::Op::norm);
                for(unsigned w=0;w<32;++w){uint32_t value=0;for(unsigned b=0;b<4;++b)value|=uint32_t(bytes[i*128+w*4+b])<<(b*8);record.words[w]=value;}plan.commands.push_back(record);}
            return Mock::execute(u,plan,position,tokens);},
        [](void*u,penzai_bonsai2_asset a,size_t offset,void*out,size_t bytes)->bool{return Mock::read(u,{a.address,a.bytes},offset,out,bytes);}};
    if(resident){
        callbacks.install_plan=[](void*u,uint64_t id,const uint8_t*bytes,size_t count,uint32_t tokens)->bool{
            auto&s=*static_cast<Mock*>(u);CHECK(id&&!s.templates.count(id)&&count&&tokens);++s.plan_installs;
            s.templates.emplace(id,Mock::Template{std::vector<uint8_t>(bytes,bytes+count*128),tokens});return true;};
        callbacks.run_plan=[](void*u,uint64_t id,const uint32_t*ids,uint32_t position,uint32_t tokens)->bool{
            auto&s=*static_cast<Mock*>(u);const auto&t=s.templates.at(id);CHECK(t.tokens==tokens);++s.plan_runs;
            b2::recipes::Plan plan;size_t patches=0,groups=0;
            for(size_t i=0;i<t.bytes.size()/128;++i){b2::command::Record r(b2::command::Op::norm);
                for(unsigned w=0;w<32;++w){uint32_t v=0;for(unsigned b=0;b<4;++b)v|=uint32_t(t.bytes[i*128+w*4+b])<<(8*b);r.words[w]=v;}
                const auto kind=b2::recipes::PatchKind(r.words[26]);patches+=kind!=b2::recipes::PatchKind::none;
                if(r.words[27]){CHECK((r.words[0]&255)==7&&r.words[27]<=2);++groups;}
                r.words[26]=r.words[27]=0;patchTemplate(r,kind,ids,position,tokens);plan.commands.push_back(r);
            }
            CHECK(patches&&groups);return Mock::execute(u,plan,position,tokens);};
    }
    char error[256];
    if(resident){auto bad=callbacks;bad.run_plan=nullptr;CHECK(!penzai_bonsai2_create(path,&bad,error,sizeof(error)));++checks;}
    auto*s=penzai_bonsai2_create(path,&callbacks,error,sizeof(error));CHECK(s&&error[0]==0);
    penzai_bonsai2_stats stats{};stats.struct_size=sizeof(stats);stats.version=PENZAI_BONSAI2_STATS_VERSION;
    CHECK(penzai_bonsai2_get_stats(s,&stats)&&stats.requests==0&&stats.serialize_ns==0);++checks;
    CHECK(!penzai_bonsai2_get_stats(nullptr,&stats)&&!penzai_bonsai2_get_stats(s,nullptr));checks+=2;
    --stats.struct_size;CHECK(!penzai_bonsai2_get_stats(s,&stats));++stats.struct_size;++stats.version;CHECK(!penzai_bonsai2_get_stats(s,&stats));--stats.version;checks+=2;
    penzai_bonsai2_options options{sizeof(options),PENZAI_BONSAI2_OPTIONS_VERSION,0,0};
    for(uint32_t flags=0;flags<4;++flags){options.flags=flags;CHECK(penzai_bonsai2_set_options(s,&options));++checks;}
    options.flags=4;CHECK(!penzai_bonsai2_set_options(s,&options));options.flags=0;options.reserved=1;CHECK(!penzai_bonsai2_set_options(s,&options));options.reserved=0;checks+=2;
    --options.struct_size;CHECK(!penzai_bonsai2_set_options(s,&options));++options.struct_size;++options.version;CHECK(!penzai_bonsai2_set_options(s,&options));--options.version;checks+=2;
    CHECK(!penzai_bonsai2_set_options(nullptr,&options)&&!penzai_bonsai2_set_options(s,nullptr));checks+=2;
    CHECK(penzai_bonsai2_set_options(s,&options));auto*ctx=context(model,cpu_calls);CHECK(penzai_bonsai2_attach(s,ctx,512));
    CHECK(decode(ctx,1,0,false)==0&&decode(ctx,1,1,true)==0);
    CHECK(penzai_bonsai2_get_stats(s,&stats));const auto serialized=stats.serialize_ns;
    CHECK(decode(ctx,1,2,true)==0&&decode(ctx,1,3,true)==0);
    if(resident){CHECK(penzai_bonsai2_get_stats(s,&stats)&&stats.serialize_ns==serialized&&transport.plan_installs==2&&transport.plan_runs==4);++checks;}
    CHECK(!penzai_bonsai2_set_options(s,&options)&&!penzai_bonsai2_attach(s,ctx,512));checks+=2;
    CHECK(penzai_bonsai2_get_stats(s,&stats)&&stats.requests==4&&stats.graph_hits>0&&stats.graph_hits+stats.graph_misses==4&&stats.plan_hits==2&&stats.plan_misses==2);
    CHECK(stats.capture_ns&&stats.recognize_ns&&stats.plan_ns&&stats.install_ns&&stats.execute_ns&&stats.readback_ns&&stats.serialize_ns&&stats.serialize_ns<=stats.execute_ns);++checks;
    CHECK(penzai_bonsai2_position(s)==4&&!penzai_bonsai2_poisoned(s));
    if(resident){transport.fail_execute=transport.executions+1;CHECK(decode(ctx,1,4,false)!=0&&penzai_bonsai2_poisoned(s)&&penzai_bonsai2_position(s)==4&&transport.committed==4);++checks;}
    llama_free(ctx);penzai_bonsai2_destroy(s);CHECK(transport.live.empty());return checks;
}
int main(int argc,char**argv){CHECK(argc==2);llama_log_set(quiet,nullptr);llama_backend_init();bg::Profile profile(argv[1]);auto mp=llama_model_default_params();
    ggml_backend_dev_t devices[]={nullptr};mp.devices=devices;mp.n_gpu_layers=0;mp.use_extra_bufts=false;auto*model=llama_model_load_from_file(argv[1],mp);CHECK(model);
    unsigned cpu_calls=0;Capture capture{profile,{}};auto*probe=context(model,cpu_calls);CHECK(penzai_llama_set_graph_executor(probe,512,Capture::run,&capture));CHECK(decode(probe,1,0,false)==0);
    unsigned negatives=0,sessions=0,plan_checks=0;bm::InstallationStats stats{};Mock oracle(capture.bindings);
    {
        bm::InstalledModel installed(capture.bindings,oracle.installer());stats=installed.statistics();CHECK(stats.images==373&&oracle.zero_images==49);
        CHECK(stats.immutable_bytes+stats.mutable_bytes==oracle.bytes&&stats.mutable_bytes==oracle.mutable_bytes);
        const auto&m=installed.assets();CHECK(m.embedding.tied_matrix.address==m.output.tied_matrix.address&&m.embedding.signs2048.address==m.output.signs2048.address);
        plan_checks=plan_tests(m);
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
    for(unsigned mode=0;mode<5;++mode){Mock transport(capture.bindings);transport.inspect=false;
        {bm::Session session(profile,transport.installer(),transport.executor());auto*ctx=context(model,cpu_calls);
            CHECK(session.setOptions({mode!=4,mode!=4}));
            CHECK(penzai_llama_set_graph_executor(ctx,512,bm::Session::intercept,&session));CHECK(decode(ctx,3,0,false)==0);
            CHECK(!session.setOptions({}));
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
            if(mode<3){unsigned executions=transport.executions,reads=transport.reads;CHECK(!penzai_llama_get_graph_result(ctx,&result));
                CHECK(decode(ctx,1,session.position(),false)!=0&&transport.executions==executions&&transport.reads==reads);CHECK(!session.error().empty());++negatives;
            }else{
                for(unsigned position=9;position<13;++position)CHECK(decode(ctx,1,position,true)==0);
                CHECK(!session.poisoned());const auto&s=session.statistics();
                CHECK(s.requests==7&&s.graph_hits+s.graph_misses==7&&s.plan_hits+s.plan_misses==7);
                CHECK(s.capture_ns&&s.recognize_ns&&s.plan_ns&&s.install_ns&&s.execute_ns&&s.readback_ns);
                if(mode==3)CHECK(s.graph_hits>=3&&s.plan_hits==4&&s.plan_misses==3);
                else CHECK(s.graph_hits==0&&s.plan_hits==0&&s.graph_misses==7&&s.plan_misses==7);
            }
            llama_free(ctx);++sessions;
        }CHECK(transport.live.empty()&&transport.released==transport.installed);
    }
    const unsigned c_checks=c_api_tests(argv[1],model,capture.bindings,cpu_calls)+c_api_tests(argv[1],model,capture.bindings,cpu_calls,true);
    CHECK(cpu_calls==0);llama_free(probe);llama_model_free(model);llama_backend_free();
    std::printf("{\"bonsai2_model_installer\":true,\"passed\":true,\"images\":%u,\"immutable_bytes\":%llu,\"mutable_bytes\":%llu,\"sampled_q2_tiles\":%u,\"gate_values\":%u,\"zero_images\":%u,\"binding_and_lifecycle_rejections\":%u,\"hook_sessions\":%u,\"plan_checks\":%u,\"c_abi_checks\":%u,\"cpu_graph_calls\":%u,\"device_execution\":\"mock transport only\",\"full_model_numerical_validation\":false}\n",stats.images,(unsigned long long)stats.immutable_bytes,(unsigned long long)stats.mutable_bytes,oracle.q2_tiles,oracle.gate_values,oracle.zero_images,negatives,sessions,plan_checks,c_checks,cpu_calls);
}
