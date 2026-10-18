#include "bonsai2_model.h"
#include "bonsai2_rope.h"
#include "../engine/experimental/bonsai2_weights.h"
#include "ggml.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <vector>

namespace penzai::experimental::bonsai2_model {
namespace {
using Binding=bonsai2_graph::Binding;
void require(bool ok,const char*message){if(!ok)throw std::invalid_argument(message);}
std::string name(unsigned layer,const char*role){return "blk."+std::to_string(layer)+"."+role;}
void equal(const std::vector<Binding>&a,const std::vector<Binding>&b){
    require(a.size()==b.size(),"Bonsai2 binding count changed");
    for(size_t i=0;i<a.size();++i)require(a[i].name==b[i].name&&a[i].tensor_identity==b[i].tensor_identity&&
        a[i].data==b[i].data&&a[i].bytes==b[i].bytes,"Bonsai2 binding changed");
}
}
struct InstalledModel::Impl {
    InstallCallbacks callbacks;
    bonsai2_graph::Recognized bindings;
    recipes::Model model;
    InstallationStats stats;
    std::vector<recipes::Asset>owned;
    std::map<std::string,const Binding*>weights;
    Impl(const bonsai2_graph::Recognized&r,InstallCallbacks cb):callbacks(cb),bindings(r){
        require(cb.install&&cb.release,"Bonsai2 installer callbacks missing");
        require(r.weights.size()==320&&r.states.size()==48&&r.transforms.size()==3,"Bonsai2 recognized profile required");
        for(const auto&w:bindings.weights){require(w.data&&w.bytes&&w.tensor_identity,"Bonsai2 invalid weight binding");
            require(weights.emplace(w.name,&w).second,"Bonsai2 duplicate weight");}
    }
    ~Impl(){for(auto i=owned.rbegin();i!=owned.rend();++i)callbacks.release(callbacks.user,*i);}
    recipes::Asset image(const std::string&label,const void*data,size_t bytes,Role role=Role::immutable){
        auto a=callbacks.install(callbacks.user,label.c_str(),data,bytes,role);
        if(a.address||a.bytes)owned.push_back(a);
        require(a.address&&a.bytes==bytes&&(a.address%64)==0&&a.address<(uint64_t(1)<<40)&&
            a.bytes<=(uint64_t(1)<<40)-a.address,"Bonsai2 invalid installed asset");
        for(size_t i=0;i+1<owned.size();++i){auto b=owned[i];require(a.address+a.bytes<=b.address||b.address+b.bytes<=a.address,"Bonsai2 installed assets overlap");}
        ++stats.images;if(role!=Role::immutable)stats.mutable_bytes+=bytes;else stats.immutable_bytes+=bytes;return a;
    }
    const Binding&weight(const std::string&label,size_t bytes){auto i=weights.find(label);
        require(i!=weights.end()&&i->second->bytes==bytes,"Bonsai2 weight shape/name mismatch");return *i->second;}
    recipes::Asset raw(const std::string&label,size_t floats){const auto&w=weight(label,floats*4);
        for(size_t i=0;i<floats;++i){float x;std::memcpy(&x,static_cast<const uint8_t*>(w.data)+i*4,4);require(std::isfinite(x),"Bonsai2 nonfinite F32 weight");}
        return image(label,w.data,w.bytes);
    }
    recipes::Asset q2(const std::string&label,unsigned columns,unsigned rows){
        const auto&w=weight(label,size_t(columns/64)*18*rows);std::vector<uint8_t>packed(w.bytes);
        const size_t tile_bytes=size_t(columns/128)*9*64;
        for(unsigned first=0;first<rows;first+=16)require(bonsai2::weights::packQ2Tile(w.data,w.bytes,columns,rows,first,
            packed.data()+size_t(first/16)*tile_bytes,tile_bytes),"Bonsai2 malformed Q2 weight");
        return image(label,packed.data(),packed.size());
    }
    recipes::Asset gate(const std::string&label){const auto&w=weight(label,2048*16*4);std::vector<uint8_t>packed(w.bytes);
        for(unsigned group=0;group<4;++group)for(unsigned column=0;column<2048;++column)for(unsigned lane=0;lane<4;++lane){
            const auto*source=static_cast<const uint8_t*>(w.data)+((group*4+lane)*2048+column)*4;float value;std::memcpy(&value,source,4);
            require(std::isfinite(value),"Bonsai2 nonfinite gate weight");std::memcpy(packed.data()+((group*2048+column)*4+lane)*4,source,4);
        }
        return image(label,packed.data(),packed.size());
    }
    recipes::Asset zero(const std::string&label,size_t bytes,Role role=Role::state){std::vector<uint8_t>data(bytes,0);return image(label,data.data(),bytes,role);}
    void install(){
        // Generated transforms were checked by Profile against GGUF metadata
        // and the complete H512 basis. Only signs and an all-ones vector need
        // installing; the Hadamard itself is the device's arithmetic schedule.
        const auto&s2=bindings.transforms[1];const auto&s6=bindings.transforms[2];
        require(s2.name=="prism.hadamard.signs.2048"&&s2.bytes==8192&&s2.data&&
            s6.name=="prism.hadamard.signs.6144"&&s6.bytes==24576&&s6.data,"Bonsai2 transform binding mismatch");
        for(const auto*s:{&s2,&s6})for(size_t i=0;i<s->bytes/4;++i){float x;std::memcpy(&x,static_cast<const uint8_t*>(s->data)+i*4,4);require(x==1||x==-1,"Bonsai2 invalid transform sign");}
        auto signs2048=image(s2.name,s2.data,s2.bytes),signs6144=image(s6.name,s6.data,s6.bytes);
        std::array<float,512>ones;ones.fill(1);auto all_ones=image("constant.ones512",ones.data(),sizeof(ones));
        std::vector<float>rope(512*64);
        for(unsigned position=0;position<512;position+=8)require(bonsai2_rope::coefficients(position,8,rope.data()+position*64,8*64),"Bonsai2 coefficient setup failed");
        auto coefficients=image("constant.rope512",rope.data(),rope.size()*4);
        auto tied=q2("token_embd.weight",2048,248320);
        model.embedding={tied,all_ones,signs2048};
        model.output={raw("output_norm.weight",2048),tied,signs2048,zero("work.logits",248320*4,Role::work)};
        for(unsigned layer=0;layer<24;++layer){auto&out=model.layers[layer];
            auto input_norm=raw(name(layer,"attn_norm.weight"),2048);
            out.feed_forward={raw(name(layer,"post_attention_norm.weight"),2048),q2(name(layer,"ffn_gate.weight"),2048,6144),
                q2(name(layer,"ffn_up.weight"),2048,6144),q2(name(layer,"ffn_down.weight"),6144,2048),signs2048,signs6144};
            if(layer%4==3){out.attention={input_norm,q2(name(layer,"attn_q.weight"),2048,4096),q2(name(layer,"attn_k.weight"),2048,512),
                q2(name(layer,"attn_v.weight"),2048,512),q2(name(layer,"attn_output.weight"),2048,2048),
                raw(name(layer,"attn_q_norm.weight"),256),raw(name(layer,"attn_k_norm.weight"),256),signs2048,coefficients,
                zero(name(layer,"state.k"),512*1024),zero(name(layer,"state.v"),512*1024)};
            }else{out.recurrent={input_norm,raw(name(layer,"ssm_norm.weight"),128),raw(name(layer,"ssm_conv1d.weight"),6144*4),
                gate(name(layer,"ssm_alpha.weight")),gate(name(layer,"ssm_beta.weight")),raw(name(layer,"ssm_dt.bias"),16),raw(name(layer,"ssm_a"),16),
                q2(name(layer,"attn_qkv.weight"),2048,6144),q2(name(layer,"attn_gate.weight"),2048,2048),q2(name(layer,"ssm_out.weight"),2048,2048),signs2048,
                zero(name(layer,"state.conv"),73728),zero(name(layer,"state.recurrent"),524288)};
            }
        }
    }
};
InstalledModel::InstalledModel(const bonsai2_graph::Recognized&r,InstallCallbacks cb):impl(std::make_unique<Impl>(r,cb)){impl->install();}
InstalledModel::~InstalledModel()=default;
const recipes::Model&InstalledModel::assets()const noexcept{return impl->model;}
const InstallationStats&InstalledModel::statistics()const noexcept{return impl->stats;}
void InstalledModel::validateBindings(const bonsai2_graph::Recognized&r)const{
    equal(impl->bindings.weights,r.weights);equal(impl->bindings.states,r.states);equal(impl->bindings.transforms,r.transforms);
}

struct Session::Impl{
    bonsai2_graph::Profile&profile;InstallCallbacks install;ExecuteCallbacks execute;
    penzai_graph_capture*capture=nullptr;std::unique_ptr<InstalledModel>model;
    uint32_t position=0;bool poisoned=false;std::string error;
    Impl(bonsai2_graph::Profile&p,InstallCallbacks i,ExecuteCallbacks e):profile(p),install(i),execute(e){
        require(i.install&&i.release&&e.execute&&e.read,"Bonsai2 session callbacks missing");
        capture=penzai_graph_capture_create(1<<20);if(!capture)throw std::bad_alloc();
    }
    ~Impl(){penzai_graph_capture_free(capture);}
    void run(const penzai_graph_request&r,penzai_graph_result&result){
        require(!poisoned,"Bonsai2 session poisoned");
        require(r.struct_size==sizeof(r)&&r.reserved==0&&r.graph&&r.generation,"Bonsai2 request ABI mismatch");
        require(r.first_position==position,"Bonsai2 position discontinuity");
        penzai_graph_capture_reset(capture);
        for(int i=0;i<ggml_graph_n_nodes(r.graph);++i)penzai_graph_capture_eval(ggml_graph_node(r.graph,i),true,capture);
        auto recognized=profile.recognize(r,*capture);
        if(!model)model=std::make_unique<InstalledModel>(recognized,install);else model->validateBindings(recognized);
        std::array<uint32_t,8>tokens{};for(unsigned i=0;i<r.token_count;++i)tokens[i]=uint32_t(r.tokens[i]);
        const bool emit=r.output_index!=UINT32_MAX;
        auto plan=recipes::wholeModel(model->assets(),tokens.data(),r.token_count,position,emit);
        require(execute.execute(execute.user,plan,position,r.token_count),"Bonsai2 device execution failed");
        uint32_t winner=0;float winning_logit=0;
        if(emit){std::vector<float>logits(248320);
            require(execute.read(execute.user,model->assets().output.logits_work,0,logits.data(),logits.size()*4),"Bonsai2 logits readback failed");
            for(uint32_t i=0;i<logits.size();++i){require(std::isfinite(logits[i]),"Bonsai2 nonfinite logits");
                if(i==0||logits[i]>winning_logit){winner=i;winning_logit=logits[i];}}
        }
        position+=r.token_count;result={sizeof(result),position,emit?PENZAI_GRAPH_RESULT_HAS_WINNER:0u,llama_token(winner),winning_logit};
    }
};
Session::Session(bonsai2_graph::Profile&p,InstallCallbacks i,ExecuteCallbacks e):impl(std::make_unique<Impl>(p,i,e)){}
Session::~Session()=default;
int32_t Session::intercept(void*user,const penzai_graph_request*request,penzai_graph_result*result)noexcept{
    if(!user)return -1;auto&s=*static_cast<Session*>(user)->impl;
    if(s.poisoned)return -1;
    try{require(request&&result,"Bonsai2 missing graph request/result");s.run(*request,*result);return 0;}
    catch(const std::exception&e){s.error=e.what();}catch(...){s.error="Bonsai2 unexpected execution failure";}
    s.poisoned=true;return -1;
}
uint32_t Session::position()const noexcept{return impl->position;}
bool Session::poisoned()const noexcept{return impl->poisoned;}
const std::string&Session::error()const noexcept{return impl->error;}
const InstalledModel*Session::model()const noexcept{return impl->model.get();}
} // namespace penzai::experimental::bonsai2_model
