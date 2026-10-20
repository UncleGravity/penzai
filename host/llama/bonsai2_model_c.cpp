#include "bonsai2_model_c.h"
#include "bonsai2_model.h"
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <chrono>
namespace bm=penzai::experimental::bonsai2_model;
namespace bg=penzai::experimental::bonsai2_graph;
namespace recipes=penzai::experimental::bonsai2::recipes;
struct penzai_bonsai2_session {
    penzai_bonsai2_callbacks callbacks;
    bg::Profile profile;
    bm::Session session;
    bool attached=false;
    uint64_t serialize_ns=0,plan_serial=0;
    struct Resident {uint64_t id=0,used=0;};
    std::array<Resident,2>resident{};
    static recipes::Asset install(void*user,const char*name,const void*data,size_t bytes,bm::Role role){
        auto&s=*static_cast<penzai_bonsai2_session*>(user);penzai_bonsai2_asset result{};
        if(!s.callbacks.install(s.callbacks.user,name,data,bytes,uint32_t(role),&result))throw std::runtime_error("Bonsai2 bridge installation failed");
        return {result.address,result.bytes};
    }
    static void release(void*user,recipes::Asset a)noexcept{auto&s=*static_cast<penzai_bonsai2_session*>(user);s.callbacks.release(s.callbacks.user,{a.address,a.bytes});}
    static bool execute(void*user,const recipes::Plan&plan,uint32_t position,uint32_t tokens){
        auto&s=*static_cast<penzai_bonsai2_session*>(user);const auto start=std::chrono::steady_clock::now();
        std::vector<uint8_t>records(plan.commands.size()*128);
        for(size_t i=0;i<plan.commands.size();++i){auto encoded=plan.commands[i].encode();std::memcpy(records.data()+i*128,encoded.data(),128);}
        s.serialize_ns+=uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count());
        return s.callbacks.execute(s.callbacks.user,records.data(),plan.commands.size(),position,tokens);
    }
    static bool executeTemplate(void*user,const recipes::Plan&plan,const uint32_t*ids,uint32_t position,uint32_t tokens){
        auto&s=*static_cast<penzai_bonsai2_session*>(user);
        if(!plan.template_id||plan.template_tokens!=tokens)return false;
        auto entry=std::find_if(s.resident.begin(),s.resident.end(),[&](const auto&e){return e.id==plan.template_id;});
        if(entry==s.resident.end()){
            const auto start=std::chrono::steady_clock::now();
            std::vector<uint8_t>records(plan.commands.size()*128);
            for(size_t i=0;i<plan.commands.size();++i){auto encoded=plan.commands[i].encode();std::memcpy(records.data()+i*128,encoded.data(),128);}
            for(const auto&patch:plan.template_patches){
                if(patch.record>=plan.commands.size())return false;
                const uint32_t kind=uint32_t(patch.kind);for(unsigned byte=0;byte<4;++byte)records[size_t(patch.record)*128+104+byte]=uint8_t(kind>>(byte*8));
            }
            for(const auto&group:plan.overlaps){
                if(group.record>=plan.commands.size()||group.dma_followers<1||group.dma_followers>2)return false;
                for(unsigned byte=0;byte<4;++byte)records[size_t(group.record)*128+108+byte]=uint8_t(group.dma_followers>>(byte*8));
            }
            s.serialize_ns+=uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count());
            if(!s.callbacks.install_plan(s.callbacks.user,plan.template_id,records.data(),plan.commands.size(),tokens))return false;
            entry=std::min_element(s.resident.begin(),s.resident.end(),[](const auto&a,const auto&b){return a.used<b.used;});entry->id=plan.template_id;
        }
        entry->used=++s.plan_serial;
        return s.callbacks.run_plan(s.callbacks.user,plan.template_id,ids,position,tokens);
    }
    static bool read(void*user,recipes::Asset a,size_t offset,void*out,size_t bytes){auto&s=*static_cast<penzai_bonsai2_session*>(user);return s.callbacks.read(s.callbacks.user,{a.address,a.bytes},offset,out,bytes);}
    penzai_bonsai2_session(const char*path,penzai_bonsai2_callbacks cb):callbacks(cb),profile(path),
        session(profile,{this,install,release},{this,execute,read,cb.install_plan&&cb.run_plan?executeTemplate:nullptr}){}
};
extern "C" penzai_bonsai2_session*penzai_bonsai2_create(const char*path,const penzai_bonsai2_callbacks*callbacks,char*error,size_t capacity){
    auto report=[&](const char*message){if(error&&capacity){size_t n=std::min(capacity-1,std::strlen(message));std::memcpy(error,message,n);error[n]=0;}};
    try{if(!path||!callbacks||!callbacks->install||!callbacks->release||!callbacks->execute||!callbacks->read||bool(callbacks->install_plan)!=bool(callbacks->run_plan))throw std::invalid_argument("Bonsai2 callbacks/path missing");
        auto*result=new penzai_bonsai2_session(path,*callbacks);report("");return result;
    }catch(const std::exception&e){report(e.what());}catch(...){report("Bonsai2 session creation failed");}return nullptr;
}
extern "C" bool penzai_bonsai2_attach(penzai_bonsai2_session*s,llama_context*ctx,uint32_t capacity){
    if(!s||!ctx||s->attached)return false;
    if(!penzai_llama_set_graph_executor(ctx,capacity,bm::Session::intercept,&s->session))return false;
    s->attached=true;
    return true;
}
extern "C" void penzai_bonsai2_destroy(penzai_bonsai2_session*s){delete s;}
extern "C" const char*penzai_bonsai2_error(const penzai_bonsai2_session*s){return s?s->session.error().c_str():"Bonsai2 null session";}
extern "C" uint32_t penzai_bonsai2_position(const penzai_bonsai2_session*s){return s?s->session.position():0;}
extern "C" bool penzai_bonsai2_poisoned(const penzai_bonsai2_session*s){return !s||s->session.poisoned();}
extern "C" bool penzai_bonsai2_set_options(penzai_bonsai2_session*s,const penzai_bonsai2_options*o){
    if(!s||!o||o->struct_size!=sizeof(*o)||o->version!=PENZAI_BONSAI2_OPTIONS_VERSION||o->reserved||
        (o->flags&~uint32_t(PENZAI_BONSAI2_DISABLE_GRAPH_CACHE|PENZAI_BONSAI2_DISABLE_PLAN_CACHE)))return false;
    return s->session.setOptions({!(o->flags&PENZAI_BONSAI2_DISABLE_GRAPH_CACHE),!(o->flags&PENZAI_BONSAI2_DISABLE_PLAN_CACHE)});
}
extern "C" bool penzai_bonsai2_get_stats(const penzai_bonsai2_session*s,penzai_bonsai2_stats*out){
    if(!s||!out||out->struct_size!=sizeof(*out)||out->version!=PENZAI_BONSAI2_STATS_VERSION)return false;
    const auto&v=s->session.statistics();
    *out={sizeof(*out),PENZAI_BONSAI2_STATS_VERSION,v.requests,v.graph_hits,v.graph_misses,v.plan_hits,v.plan_misses,
        v.capture_ns,v.recognize_ns,v.plan_ns,v.install_ns,v.execute_ns,v.readback_ns,s->serialize_ns};return true;
}
