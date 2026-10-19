#pragma once

// Experimental finite command ABI. This is separate from the production
// Qwen3 installed-program ABI. Words are serialized little-endian explicitly.
#include <array>
#include <cstdint>
#include <stdexcept>

namespace penzai::experimental::bonsai2::command {
constexpr uint32_t identity=0xb05a4200,interface_version=0x00010001,scratch_version=2;
constexpr uint64_t layout=0xcf3665728429749full;
enum class Op:uint8_t{norm,fwht,pack,project,load,store,vector,gdn,elementwise,rope,embedding,attention,convert_f16};
enum class Elementwise:uint8_t{add,multiply,silu,swiglu,sigmoid_multiply};
enum class Vector:uint8_t{convolution,gemv4,gates16};
struct View{uint32_t region=0,offset=0;};
constexpr View query(uint32_t offset=0){return {0,offset};}
constexpr View residual(uint32_t offset=0){return {1,offset};}
constexpr View q8(uint32_t index){return {2+index,0};}
inline void ensure(bool ok){if(!ok)throw std::invalid_argument("Bonsai2 command operand cannot be represented");}
struct Record{
    std::array<uint32_t,32> words{};
    explicit Record(Op op,uint32_t tag=0){words[0]=(1u<<16)|uint8_t(op);words[1]=tag;}
    void geometry(uint32_t columns,uint32_t tokens=1,uint32_t first=0){ensure(columns<65536&&tokens<256&&first<256);words[2]=(columns<<16)|(first<<8)|tokens;}
    void view(unsigned index,View v){ensure(index<6&&v.region<4&&v.offset<131072);words[4+index]=(v.region<<17)|v.offset;}
    void parameter(unsigned index,uint32_t value){ensure(index<8);words[10+index]=value;}
    void address(unsigned index,uint64_t value){ensure(index<4);words[18+index*2]=uint32_t(value);words[19+index*2]=uint32_t(value>>32);}
    std::array<uint8_t,128> encode()const{std::array<uint8_t,128> out{};for(unsigned i=0;i<32;++i)for(unsigned b=0;b<4;++b)out[i*4+b]=uint8_t(words[i]>>(b*8));return out;}
};
inline Record norm(View source,View destination,View gamma,uint32_t columns,uint32_t tokens,bool l2=false){
    Record r(Op::norm);r.words[0]|=uint32_t(l2)<<8;r.geometry(columns,tokens);r.view(0,source);r.view(1,destination);if(!l2)r.view(2,gamma);
    r.parameter(0,l2?0x2b8cbcccu:0x358637bdu);return r; // 1e-12 L2 floor;1e-6 RMS epsilon.
}
inline Record fwht(View source,View destination,View signs){Record r(Op::fwht);r.geometry(512);r.view(0,source);r.view(1,destination);r.view(2,signs);return r;}
inline Record pack(View source,View destination,uint32_t columns,uint32_t tokens,uint32_t first_token=0,uint32_t first_block=0){
    ensure(first_block<256);Record r(Op::pack);r.geometry(columns,tokens,first_token);r.view(0,source);r.view(1,destination);r.parameter(0,first_block);return r;
}
inline Record project(View source,View destination,uint32_t columns,uint32_t tokens,uint32_t stride,uint64_t weights,uint32_t rows=16){
    ensure(rows>=16&&rows<=16384&&rows%16==0);
    Record r(Op::project);r.geometry(columns,tokens);r.view(0,source);r.view(1,destination);r.parameter(0,stride);r.parameter(1,rows);r.address(0,weights);return r;
}
inline Record transfer(bool store,View local,uint64_t external,uint32_t bytes){
    Record r(store?Op::store:Op::load);r.view(store?0:1,local);r.address(0,external);r.words[3]=bytes;return r;
}
inline Record vector(Vector op,const std::array<View,6>&views,uint32_t channels=0){
    Record r(Op::vector);r.geometry(channels);r.parameter(0,uint8_t(op));for(unsigned i=0;i<6;++i)r.view(i,views[i]);return r;
}
inline Record gdn(const std::array<View,6>&views,uint32_t head){
    Record r(Op::gdn);r.geometry(0);r.parameter(0,head);for(unsigned i=0;i<6;++i)r.view(i,views[i]);return r;
}
inline Record elementwise(Elementwise op,View source,View auxiliary,View destination,uint32_t count){
    Record r(Op::elementwise);r.geometry(count);r.parameter(0,uint8_t(op));r.view(0,source);r.view(1,destination);if(op!=Elementwise::silu)r.view(2,auxiliary);return r;
}
inline Record rope(View source,View destination,View coefficients,uint32_t tokens,uint32_t heads,uint32_t position){
    Record r(Op::rope);r.geometry(256,tokens);r.view(0,source);r.view(1,destination);r.view(2,coefficients);r.parameter(0,heads);r.parameter(1,position);return r;
}
inline Record embedding(View destination,uint64_t table,const uint32_t*ids,uint32_t tokens){
    ensure(ids&&tokens>=1&&tokens<=8);Record r(Op::embedding);r.geometry(2048,tokens);r.view(1,destination);r.address(0,table);for(unsigned i=0;i<tokens;++i)r.parameter(i,ids[i]);return r;
}
inline Record attention(View source,View destination,uint64_t keys,uint64_t values,uint32_t tokens,uint32_t history){
    Record r(Op::attention);r.geometry(256,tokens);r.view(0,source);r.view(1,destination);r.address(0,keys);r.address(1,values);r.parameter(0,history);return r;
}
inline Record convertF16(View source,View destination,uint32_t count){Record r(Op::convert_f16);r.geometry(count);r.view(0,source);r.view(1,destination);return r;}
} // namespace penzai::experimental::bonsai2::command
