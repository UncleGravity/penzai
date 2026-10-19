#pragma once
#include "system/fixture.h"
#include "bonsai2_test_fixture.h"
#include "bonsai2_projection_fixture.h"
#include "../engine/experimental/bonsai2_arithmetic.h"
#include "../engine/experimental/bonsai2_recipe.h"
#include <filesystem>
#include <fstream>
#include <string>
#include <functional>
namespace bf=bonsai2_fixture;
namespace bp=bonsai2_projection_fixture;
namespace b2=penzai::experimental::bonsai2;
namespace c=b2::command;
namespace recipe=b2::recipes;

struct Pool{
    struct Buffer{recipe::Asset asset;std::vector<uint8_t>data;std::string name;bool writable;};
    std::vector<Buffer>buffers;uint64_t next=0x100000;
    recipe::Asset add(const std::string&name,const void*data,size_t bytes,bool writable=false){
        recipe::Asset a{next,bytes};next+=(bytes+4095)&~uint64_t(4095);Buffer b{a,std::vector<uint8_t>(bytes),name,writable};
        if(data)std::memcpy(b.data.data(),data,bytes);buffers.push_back(std::move(b));return a;
    }
    Buffer&find(uint64_t address,size_t bytes){for(auto&b:buffers)if(address>=b.asset.address&&address-b.asset.address<=b.asset.bytes&&bytes<=b.asset.bytes-(address-b.asset.address))return b;require(false,"recipe external address has no installed asset");std::abort();}
    recipe::Asset floats(bf::ModelWeights&w,const char*role){auto f=w.floatsRole(role);return add(role,f.data,f.count*4);}
    template<size_t N>recipe::Asset matrix(const char*name,const b2::Matrix&m){
        std::vector<uint8_t>image(m.bytes);for(unsigned row=0;row<m.output_width;row+=16){std::array<bp::Beat,N> tile;require(bp::pack(m,row,tile),"install raw Q2 matrix");
            for(unsigned port=0;port<4;++port)for(unsigned beat=0;beat<N;++beat)std::memcpy(image.data()+(row/16*N*4+port*N+beat)*16,tile[beat].data()+port*16,16);
        }return add(name,image.data(),image.size());
    }
    recipe::Asset matrix(bf::ModelWeights&w,const char*role){auto m=w.matrixRole(role);return m.input_width==2048?matrix<144>(role,m):matrix<432>(role,m);}
    recipe::Asset gates(bf::ModelWeights&w,const char*role){auto m=w.matrixRole(role);require(m.format==b2::Format::f32&&m.input_width==2048&&m.output_width==16,"install gate geometry");
        std::vector<float>image(2048*16);auto*input=static_cast<const float*>(m.data);for(unsigned g=0;g<4;++g)for(unsigned k=0;k<2048;++k)for(unsigned lane=0;lane<4;++lane)image[g*8192+k*4+lane]=input[(g*4+lane)*2048+k];return add(role,image.data(),image.size()*4);
    }
    recipe::Recurrent recurrent(bf::ModelWeights&w){return {floats(w,"attn_norm.weight"),floats(w,"ssm_norm.weight"),floats(w,"ssm_conv1d.weight"),gates(w,"ssm_alpha.weight"),gates(w,"ssm_beta.weight"),floats(w,"ssm_dt.bias"),floats(w,"ssm_a"),matrix(w,"attn_qkv.weight"),matrix(w,"attn_gate.weight"),matrix(w,"ssm_out.weight"),add("signs2048",w.signs.data(),8192),add("convolution-state",nullptr,73728,true),add("recurrent-state",nullptr,524288,true)};}
    recipe::FeedForward ffn(bf::ModelWeights&w){auto id=gguf_find_key(w.meta,"prism.hadamard.sign_values");require(id>=0,"FFN signs");auto*values=static_cast<const int32_t*>(gguf_get_arr_data(w.meta,id));std::vector<float>wide(values+2048,values+8192);
        return {floats(w,"post_attention_norm.weight"),matrix(w,"ffn_gate.weight"),matrix(w,"ffn_up.weight"),matrix(w,"ffn_down.weight"),add("signs2048",w.signs.data(),8192),add("signs6144",wide.data(),wide.size()*4)};
    }
};
struct Device:Sim{
    uint64_t recipe_commands=0;unsigned last_op=0;
    std::function<void(Device&,const c::Record&)> checkpoint;
    template<class T>static void field(T&v,unsigned shift,unsigned width,uint64_t value){for(unsigned i=0;i<width;++i){const unsigned word=(shift+i)/32,bit=(shift+i)%32;v[word]=(v[word]&~(1u<<bit))|(uint32_t((value>>i)&1)<<bit);}}
    void execute(const recipe::Plan&plan,Pool&pool){
        for(const auto&r:plan.commands){const auto&w=r.words;const unsigned op=w[0]&255;last_op=op;const uint64_t address=uint64_t(w[18])|(uint64_t(w[19])<<32);Pool::Buffer*transfer=nullptr;
            if(op==3){columns=w[2]>>16;const unsigned rows=w[11];require(rows>=16&&rows<=16384&&rows%16==0,"recipe projection row range");const size_t bytes=size_t(columns/128)*9*64*(rows/16);auto&asset=pool.find(address,bytes);require(weightIdle(),"recipe weight ownership");random_weight_reads=true;projection_weight_rows=rows;weight_base=address;weight_memory.assign(asset.data.begin()+(address-asset.asset.address),asset.data.begin()+(address-asset.asset.address)+bytes);for(auto&reader:reader)reader.index=0;}
            if(op==10){auto&asset=pool.find(address,143032320);require(weightIdle(),"embedding reader ownership");random_weight_reads=true;projection_weight_rows=0;weight_base=asset.asset.address;weight_memory=asset.data;for(auto&reader:reader)reader.index=0;}
            if(op==11){const uint64_t value_address=uint64_t(w[20])|(uint64_t(w[21])<<32);const unsigned bytes=(w[10]+(w[2]&255))*1024;
                auto&keys=pool.find(address,bytes);auto&values=pool.find(value_address,bytes);require(weightIdle(),"attention reader ownership");random_weight_reads=true;projection_weight_rows=0;
                weight_base=std::min(address,value_address);const uint64_t end=std::max(address,value_address)+bytes;require(end-weight_base<=2*1024*1024,"attention fixture cache adjacency");weight_memory.assign(end-weight_base,0);
                std::copy_n(keys.data.begin()+(address-keys.asset.address),bytes,weight_memory.begin()+(address-weight_base));std::copy_n(values.data.begin()+(value_address-values.asset.address),bytes,weight_memory.begin()+(value_address-weight_base));for(auto&reader:reader)reader.index=0;
            }
            if(op==4||op==5){transfer=&pool.find(address,w[3]);require(op==4||transfer->writable,"recipe tried to overwrite immutable weight");ddr_base=address;auto first=transfer->data.begin()+(address-transfer->asset.address);ddr.assign(first,first+w[3]);read_index=0;}
            defaults();d.cfg_tokens=w[2]&255;d.cfg_first_token=(w[2]>>8)&255;d.cfg_columns=w[2]>>16;d.cfg_l2=(w[0]>>8)&1;
            d.cfg_epsilon=op==0?w[10]:0;d.cfg_output_stride=op==3?w[10]:0;d.cfg_first_block=op==2?w[10]:0;
            d.cfg_source_region=(w[4]>>17)&3;d.cfg_source_offset=w[4]&131071;d.cfg_destination_region=(w[5]>>17)&3;d.cfg_destination_offset=w[5]&131071;d.cfg_aux_region=(w[6]>>17)&3;d.cfg_aux_offset=w[6]&131071;
            for(unsigned i=0;i<6;++i){d.cfg_regions|=((w[4+i]>>17)&3)<<(i*2);field(d.cfg_offsets,i*17,17,w[4+i]&131071);}for(unsigned i=0;i<8;++i)d.cfg_parameters[i]=w[10+i];for(unsigned i=0;i<8;++i)d.cfg_addresses[i]=w[18+i];d.cfg_external_address=address;d.cfg_byte_count=w[3];
            tag=w[1];start(op);wait([&]{return d.done_valid;},"layer command completion");if(d.done_status)std::fprintf(stderr,"recipe command%llu tag%u op%u status%u views=%x,%x,%x,%x,%x,%x col%u p0%u\n",(unsigned long long)recipe_commands,w[1],op,d.done_status,w[4],w[5],w[6],w[7],w[8],w[9],w[2]>>16,w[10]);finish();++recipe_commands;
            if(op==5)std::copy(ddr.begin(),ddr.end(),transfer->data.begin()+(address-transfer->asset.address));else if(op==4)require(std::equal(ddr.begin(),ddr.end(),transfer->data.begin()+(address-transfer->asset.address)),"recipe load modified external weights");
            if(checkpoint)checkpoint(*this,r);
        }
    }
    void input(const float*data,unsigned tokens){for(unsigned offset=0;offset<tokens*8192;offset+=16){Record value{};std::memcpy(value.data(),reinterpret_cast<const uint8_t*>(data)+offset,16);host(true,1,offset,0,0,value);}}
    std::vector<float>output(unsigned tokens){std::vector<float>result(tokens*2048);for(unsigned offset=0;offset<tokens*8192;offset+=16){auto value=host(false,1,offset,0,0);std::memcpy(reinterpret_cast<uint8_t*>(result.data())+offset,value.data(),16);}return result;}
};
