#include "bonsai2_recipe.h"
#include <algorithm>
#include <initializer_list>
#include <limits>

namespace penzai::experimental::bonsai2::recipes {
namespace {
namespace c=command;
void asset(Asset a,uint64_t expected){c::ensure(a.bytes==expected && a.address!=0 && a.address%16==0 && a.address<(uint64_t(1)<<40) && a.bytes<=(uint64_t(1)<<40)-a.address);}
void mutableSeparate(Asset state,std::initializer_list<Asset> assets){for(auto a:assets)c::ensure(state.address+state.bytes<=a.address || a.address+a.bytes<=state.address);}
constexpr uint64_t matrixBytes(unsigned columns,unsigned rows){return uint64_t(columns)/64*18*rows;}
struct Builder{
    Plan plan;unsigned tokens;
    explicit Builder(unsigned n):tokens(n){c::ensure(n>=1&&n<=8);}
    void add(c::Record r){c::ensure(plan.commands.size()<UINT32_MAX);r.words[1]=uint32_t(plan.commands.size()+1);plan.commands.push_back(r);}
    void load(c::View dst,Asset src,uint64_t offset,unsigned bytes){c::ensure(offset<=src.bytes && bytes<=src.bytes-offset);add(c::transfer(false,dst,src.address+offset,bytes));plan.load_bytes+=bytes;}
    void store(c::View src,Asset dst,uint64_t offset,unsigned bytes){c::ensure(offset<=dst.bytes && bytes<=dst.bytes-offset);add(c::transfer(true,src,dst.address+offset,bytes));plan.store_bytes+=bytes;}
    void project(Asset weights,unsigned columns,unsigned first,unsigned rows,c::View src,unsigned destination,unsigned stride){
        const unsigned tile_bytes=columns/128*9*64;c::ensure(first%16==0&&rows%16==0&&uint64_t(first+rows)/16*tile_bytes<=weights.bytes);
        // The service walks its M16 arithmetic tiles internally. Recipe chunks
        // retain the existing scratch lifetimes and the installed weight image.
        for(unsigned row=0;row<rows;){const unsigned count=std::min(16384u,rows-row);
            add(c::project(src,c::query(destination+row*4),columns,tokens,stride,weights.address+uint64_t((first+row)/16)*tile_bytes,count));
            plan.weight_bytes+=uint64_t(count/16)*tile_bytes;row+=count;}
    }
};
}

Plan recurrent(const Recurrent&w,uint32_t tokens){
    Builder b(tokens);
    asset(w.input_norm,8192);asset(w.output_norm,512);asset(w.convolution_kernel,98304);
    asset(w.alpha,131072);asset(w.beta,131072);asset(w.bias,64);asset(w.a,64);asset(w.signs,8192);
    asset(w.qkv,matrixBytes(2048,6144));asset(w.z,matrixBytes(2048,2048));asset(w.output,matrixBytes(2048,2048));
    asset(w.convolution_state,73728);asset(w.recurrent_state,524288);
    mutableSeparate(w.convolution_state,{w.input_norm,w.output_norm,w.convolution_kernel,w.alpha,w.beta,w.bias,w.a,w.signs,w.qkv,w.z,w.output,w.recurrent_state});
    mutableSeparate(w.recurrent_state,{w.input_norm,w.output_norm,w.convolution_kernel,w.alpha,w.beta,w.bias,w.a,w.signs,w.qkv,w.z,w.output});
    constexpr unsigned gates=94208,raw_alpha=49152,raw_beta=49216,bias=49280,a=49344;
    b.load(c::query(40960),w.input_norm,0,8192);b.load(c::query(bias),w.bias,0,64);b.load(c::query(a),w.a,0,64);
    for(unsigned t=0;t<tokens;++t){
        b.add(c::norm(c::residual(t*8192),c::query(),c::query(40960),2048,1));
        for(unsigned which=0;which<2;++which)for(unsigned group=0;group<4;++group){
            b.load(c::query(8192),which?w.beta:w.alpha,group*32768,32768);
            b.add(c::vector(c::Vector::gemv4,{c::query(),c::query(8192),{},{},c::query((which?raw_beta:raw_alpha)+group*16),{}}));
        }
        b.add(c::vector(c::Vector::gates16,{c::query(raw_alpha),c::query(raw_beta),c::query(bias),c::query(a),c::query(gates+t*128),c::query(gates+t*128+64)}));
        b.load(c::query(8192),w.signs,0,8192);
        for(unsigned group=0;group<4;++group)b.add(c::fwht(c::query(group*2048),c::query(group*2048),c::query(8192+group*2048)));
        b.add(c::pack(c::query(),c::q8(0),2048,1,t));
    }
    for(unsigned group=0;group<4;++group){
        const unsigned first=group*512;
        for(unsigned plane=0;plane<3;++plane)b.project(w.qkv,2048,plane*2048+first,512,c::q8(0),plane*2048,6144);
        b.project(w.z,2048,first,512,c::q8(0),49152,2048);
        for(unsigned plane=0;plane<3;++plane){
            const unsigned channel=plane*2048+first;
            b.load(c::query(65536),w.convolution_state,channel*12,6144);b.load(c::query(71680),w.convolution_kernel,channel*16,8192);
            for(unsigned t=0;t<tokens;++t){auto current=c::query(t*6144+plane*2048);b.add(c::vector(c::Vector::convolution,{c::query(65536),current,c::query(71680),{},current,{}},512));}
            b.store(c::query(65536),w.convolution_state,channel*12,6144);
        }
        b.add(c::elementwise(c::Elementwise::silu,c::query(),{},c::query(),tokens*1536));
        for(unsigned t=0;t<tokens;++t)for(unsigned head=0;head<8;++head){auto qk=c::query(t*6144+head*512);b.add(c::norm(qk,qk,{},128,1,true));}
        // Two4KiB state buffers alternate. Each token still rounds state to
        // F16 before the next token uses it. Only the first token of a tile
        // overlaps independent DMA; the other tokens keep their exact order.
        for(unsigned h=0;h<4;++h){
            const unsigned global_head=group*4+h;
            auto stateOffset=[&](unsigned tile){return (global_head*16384+tile*16*128)*2;};
            auto stateBuffer=[&](unsigned tile){return c::query(81920+(tile&1)*4096);};
            b.load(stateBuffer(0),w.recurrent_state,stateOffset(0),4096);
            for(unsigned tile=0;tile<8;++tile)for(unsigned t=0;t<tokens;++t){
                const unsigned row=tile*16;
                const uint32_t record=uint32_t(b.plan.commands.size());
                b.add(c::gdn({c::query(t*6144+h*512),c::query(t*6144+2048+h*512),c::query(t*6144+4096+h*512+row*4),stateBuffer(tile),c::query(65536+t*2048+h*512+row*4),c::query(gates+t*128)},global_head));
                if(t==0){
                    const uint32_t followers=(tile>0)+(tile+1<8);
                    b.plan.overlaps.push_back({record,followers});
                    if(tile>0)b.store(stateBuffer(tile-1),w.recurrent_state,stateOffset(tile-1),4096);
                    if(tile+1<8)b.load(stateBuffer(tile+1),w.recurrent_state,stateOffset(tile+1),4096);
                }
            }
            b.store(stateBuffer(7),w.recurrent_state,stateOffset(7),4096);
        }
        b.load(c::query(83968),w.output_norm,0,512);b.load(c::query(84480),w.signs,first*4,2048);
        for(unsigned t=0;t<tokens;++t){
            for(unsigned h=0;h<4;++h){auto output=c::query(65536+t*2048+h*512);b.add(c::norm(output,output,c::query(83968),128,1));b.add(c::elementwise(c::Elementwise::swiglu,c::query(49152+t*2048+h*512),output,output,128));}
            auto output=c::query(65536+t*2048);b.add(c::fwht(output,output,c::query(84480)));
        }
        b.add(c::pack(c::query(65536),c::q8(1),512,tokens,0,group*16));
    }
    b.project(w.output,2048,0,2048,c::q8(1),0,8192);
    b.add(c::elementwise(c::Elementwise::add,c::query(),c::residual(),c::residual(),tokens*2048));
    return std::move(b.plan);
}

Plan feedForward(const FeedForward&w,uint32_t tokens,uint32_t first_token){
    Builder b(tokens);c::ensure(first_token<8&&tokens<=8-first_token);
    const auto residual=c::residual(first_token*8192);
    asset(w.norm,8192);asset(w.signs2048,8192);asset(w.signs6144,24576);
    asset(w.gate,matrixBytes(2048,6144));asset(w.up,matrixBytes(2048,6144));asset(w.down,matrixBytes(6144,2048));
    b.load(c::query(65536),w.norm,0,8192);b.load(c::query(73728),w.signs2048,0,8192);
    b.add(c::norm(residual,c::query(),c::query(65536),2048,tokens));
    for(unsigned t=0;t<tokens;++t)for(unsigned g=0;g<4;++g){auto x=c::query(t*8192+g*2048);b.add(c::fwht(x,x,c::query(73728+g*2048)));}
    b.add(c::pack(c::query(),c::q8(0),2048,tokens));
    for(unsigned g=0;g<12;++g){
        b.project(w.gate,2048,g*512,512,c::q8(0),0,2048);b.project(w.up,2048,g*512,512,c::q8(0),16384,2048);
        b.add(c::elementwise(c::Elementwise::swiglu,c::query(),c::query(16384),c::query(),tokens*512));
        b.load(c::query(32768),w.signs6144,g*2048,2048);
        for(unsigned t=0;t<tokens;++t){auto x=c::query(t*2048);b.add(c::fwht(x,x,c::query(32768)));}
        b.add(c::pack(c::query(),c::q8(1),512,tokens,0,g*16));
    }
    b.project(w.down,6144,0,2048,c::q8(1),0,8192);
    b.add(c::elementwise(c::Elementwise::add,c::query(),residual,residual,tokens*2048));
    return std::move(b.plan);
}

Plan attention(const Attention&w,uint32_t tokens,uint32_t position){
    Builder b(tokens);c::ensure(position<=512-tokens);
    asset(w.input_norm,8192);asset(w.q_norm,1024);asset(w.k_norm,1024);asset(w.signs,8192);asset(w.rope_table,131072);
    asset(w.q,matrixBytes(2048,4096));asset(w.k,matrixBytes(2048,512));asset(w.v,matrixBytes(2048,512));asset(w.output,matrixBytes(2048,2048));
    asset(w.k_cache,524288);asset(w.v_cache,524288);
    mutableSeparate(w.k_cache,{w.input_norm,w.q_norm,w.k_norm,w.signs,w.rope_table,w.q,w.k,w.v,w.output,w.v_cache});
    mutableSeparate(w.v_cache,{w.input_norm,w.q_norm,w.k_norm,w.signs,w.rope_table,w.q,w.k,w.v,w.output});
    b.load(c::query(65536),w.input_norm,0,8192);b.load(c::query(73728),w.signs,0,8192);
    b.add(c::norm(c::residual(),c::query(),c::query(65536),2048,tokens));
    for(unsigned t=0;t<tokens;++t)for(unsigned g=0;g<4;++g){auto x=c::query(t*8192+g*2048);b.add(c::fwht(x,x,c::query(73728+g*2048)));}
    b.add(c::pack(c::query(),c::q8(0),2048,tokens));
    // Q and its output gate are interleaved by256-channel head in the matrix.
    // Retain Q8 input until attention completes, then project each gate head.
    for(unsigned h=0;h<8;++h)b.project(w.q,2048,h*512,256,c::q8(0),h*1024,8192);
    b.load(c::query(65536),w.q_norm,0,1024);b.load(c::query(66560),w.rope_table,position*256,tokens*256);
    for(unsigned t=0;t<tokens;++t){auto q=c::query(t*8192);b.add(c::norm(q,q,c::query(65536),256,8));}
    b.add(c::rope(c::query(),c::query(),c::query(66560),tokens,8,position));
    b.project(w.k,2048,0,512,c::q8(0),65536,2048);
    b.load(c::query(81920),w.k_norm,0,1024);b.load(c::query(82944),w.rope_table,position*256,tokens*256);
    for(unsigned first=0;first<tokens*2;first+=8){auto k=c::query(65536+first*1024);b.add(c::norm(k,k,c::query(81920),256,std::min(8u,tokens*2-first)));}
    b.add(c::rope(c::query(65536),c::query(65536),c::query(82944),tokens,2,position));
    b.add(c::convertF16(c::query(65536),c::query(81920),tokens*512));b.store(c::query(81920),w.k_cache,position*1024,tokens*1024);
    b.project(w.v,2048,0,512,c::q8(0),65536,2048);
    b.add(c::convertF16(c::query(65536),c::query(81920),tokens*512));b.store(c::query(81920),w.v_cache,position*1024,tokens*1024);
    b.add(c::attention(c::query(),c::query(),w.k_cache.address,w.v_cache.address,tokens,position));
    for(unsigned h=0;h<8;++h){
        b.project(w.q,2048,h*512+256,256,c::q8(0),65536,1024);
        for(unsigned t=0;t<tokens;++t){auto result=c::query(t*8192+h*1024);b.add(c::elementwise(c::Elementwise::sigmoid_multiply,c::query(65536+t*1024),result,result,256));}
    }
    b.load(c::query(65536),w.signs,0,8192);
    for(unsigned t=0;t<tokens;++t)for(unsigned g=0;g<4;++g){auto x=c::query(t*8192+g*2048);b.add(c::fwht(x,x,c::query(65536+g*2048)));}
    b.add(c::pack(c::query(),c::q8(1),2048,tokens));b.project(w.output,2048,0,2048,c::q8(1),0,8192);
    b.add(c::elementwise(c::Elementwise::add,c::query(),c::residual(),c::residual(),tokens*2048));return std::move(b.plan);
}

Plan embedding(const Embedding&w,const uint32_t*ids,uint32_t tokens){
    Builder b(tokens);c::ensure(ids);for(unsigned i=0;i<tokens;++i)c::ensure(ids[i]<248320);
    asset(w.tied_matrix,matrixBytes(2048,248320));c::ensure(w.tied_matrix.address%64==0);asset(w.ones512,2048);asset(w.signs2048,8192);
    b.add(c::embedding(c::residual(),w.tied_matrix.address,ids,tokens));b.load(c::query(),w.ones512,0,2048);
    // Inverse basis order is H then signs. The FWHT primitive itself performs
    // H(signs*x), so an all-ones setup vector gives H without the sign stage.
    for(unsigned t=0;t<tokens;++t)for(unsigned g=0;g<4;++g){auto x=c::residual(t*8192+g*2048);b.add(c::fwht(x,x,c::query()));}
    b.load(c::query(),w.signs2048,0,8192);
    for(unsigned t=0;t<tokens;++t){auto x=c::residual(t*8192);b.add(c::elementwise(c::Elementwise::multiply,x,c::query(),x,2048));}
    return std::move(b.plan);
}

Plan output(const Output&w,uint32_t tokens){
    c::ensure(tokens>=1&&tokens<=8);Builder b(1);asset(w.output_norm,8192);asset(w.tied_matrix,matrixBytes(2048,248320));asset(w.signs2048,8192);asset(w.logits_work,248320*4);
    mutableSeparate(w.logits_work,{w.output_norm,w.tied_matrix,w.signs2048});
    b.load(c::query(65536),w.output_norm,0,8192);b.load(c::query(73728),w.signs2048,0,8192);
    b.add(c::norm(c::residual((tokens-1)*8192),c::query(),c::query(65536),2048,1));
    for(unsigned g=0;g<4;++g){auto x=c::query(g*2048);b.add(c::fwht(x,x,c::query(73728+g*2048)));}
    b.add(c::pack(c::query(),c::q8(0),2048,1));
    for(unsigned first=0;first<248320;first+=16384){const unsigned rows=std::min(16384u,248320-first);b.project(w.tied_matrix,2048,first,rows,c::q8(0),0,64);b.store(c::query(),w.logits_work,first*4,rows*4);}
    return std::move(b.plan);
}

Plan wholeModel(const Model&m,const uint32_t*ids,uint32_t tokens,uint32_t position,bool emit){
    c::ensure(tokens>=1&&tokens<=8&&position<=512-tokens);Plan plan;
    auto append=[&](Plan part){c::ensure(plan.commands.size()+part.commands.size()<=262144);for(auto group:part.overlaps){group.record+=uint32_t(plan.commands.size());plan.overlaps.push_back(group);}for(auto&r:part.commands){r.words[1]=uint32_t(plan.commands.size()+1);plan.commands.push_back(r);}plan.weight_bytes+=part.weight_bytes;plan.load_bytes+=part.load_bytes;plan.store_bytes+=part.store_bytes;};
    append(embedding(m.embedding,ids,tokens));
    for(unsigned layer=0;layer<24;++layer){
        append(layer%4==3?attention(m.layers[layer].attention,tokens,position):recurrent(m.layers[layer].recurrent,tokens));
        if(layer+1<24)append(feedForward(m.layers[layer].feed_forward,tokens));
        else if(emit)append(feedForward(m.layers[layer].feed_forward,1,tokens-1));
    }
    if(emit)append(output(m.output,tokens));return plan;
}
} // namespace penzai::experimental::bonsai2::recipes
