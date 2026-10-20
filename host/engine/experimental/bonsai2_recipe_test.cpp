#include "bonsai2_recipe.h"
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <vector>
namespace c=penzai::experimental::bonsai2::command;
namespace r=penzai::experimental::bonsai2::recipes;
static void check(bool ok,const char*message){if(!ok)throw std::runtime_error(message);}
struct Assets{uint64_t next=0x100000;r::Asset add(uint64_t bytes){r::Asset a{next,bytes};next+=(bytes+4095)&~uint64_t(4095);return a;}};
struct Ledger{
    std::array<std::vector<bool>,2> raw{{std::vector<bool>(98304/16),std::vector<bool>(65536/16)}};
    std::array<bool,65536/16> residual_reads{},residual_writes{};
    bool q8[2][8][256]{};uint64_t reads=0,writes=0;
    explicit Ledger(unsigned tokens,unsigned first=0){check(first<=8&&tokens<=8-first,"ledger input range");std::fill_n(raw[1].begin()+first*8192/16,tokens*8192/16,true);}
    void access(uint32_t view,unsigned bytes,bool write){unsigned region=(view>>17)&3,offset=view&131071;check(region<2&&offset%16==0&&bytes%16==0&&offset/16+bytes/16<=raw[region].size(),"recipe raw view bounds/alignment");
        for(unsigned i=offset/16;i<(offset+bytes)/16;++i){if(write)raw[region][i]=true;else check(raw[region][i],"recipe reads raw storage without a producer");if(region==1)(write?residual_writes:residual_reads)[i]=true;}if(write)writes+=bytes;else reads+=bytes;
    }
    void run(const r::Plan&plan){
        uint32_t previous_end=0;
        for(auto group:plan.overlaps){
            check(group.dma_followers>=1&&group.dma_followers<=2&&group.record>=previous_end&&group.record+group.dma_followers<plan.commands.size(),"bounded nonnested parallel group");
            const auto&g=plan.commands[group.record].words;check((g[0]&255)==7,"parallel compute must be GDN");
            const unsigned sizes[]={512,512,64,4096,64,128};
            for(unsigned j=1;j<=group.dma_followers;++j){const auto&d=plan.commands[group.record+j].words;unsigned op=d[0]&255;check(op==4||op==5,"parallel follower must be DMA");
                unsigned local=d[op==4?5:4],region=local>>17,offset=local&131071;
                for(unsigned view=0;view<6;++view){if(op==5&&view!=3&&view!=4)continue;unsigned gv=g[4+view];
                    check(region!=(gv>>17)||offset+ d[3]<=(gv&131071)||(gv&131071)+sizes[view]<=offset,"parallel DMA conflicts with live GDN footprint");
                }
            }
            previous_end=group.record+group.dma_followers+1;
        }
        unsigned tag=0;for(const auto&record:plan.commands){auto&w=record.words;check(w[1]==++tag,"recipe local tag order");unsigned op=w[0]&255,n=w[2]&255,cols=w[2]>>16;auto rd=[&](unsigned i,unsigned size){access(w[4+i],size,false);};auto wr=[&](unsigned i,unsigned size){access(w[4+i],size,true);};
        if(op==0){rd(0,n*cols*4);if(!(w[0]&256))rd(2,cols*4);wr(1,n*cols*4);}
        else if(op==1){rd(0,2048);rd(2,2048);wr(1,2048);}
        else if(op==2){rd(0,n*cols*4);unsigned view=(w[5]>>17)-2,first=(w[2]>>8)&255,block=w[10];check(view<2&&first+n<=8&&block+cols/32<=256,"recipe Q8 producer bounds");for(unsigned t=first;t<first+n;++t)for(unsigned b=block;b<block+cols/32;++b)q8[view][t][b]=true;}
        else if(op==3){unsigned view=(w[4]>>17)-2;check(view<2,"recipe Q8 source");check(w[11]>=16&&w[11]<=16384&&w[11]%16==0,"recipe projection row range");check(n==1||w[10]>=w[11]*4,"recipe projection token overlap");for(unsigned t=0;t<n;++t){for(unsigned b=0;b<cols/32;++b)check(q8[view][t][b],"recipe Q8 reads without a producer");access(w[5]+t*w[10],w[11]*4,true);}}
        else if(op==4)wr(1,w[3]);else if(op==5)rd(0,w[3]);
        else if(op==6){if(w[10]==0){rd(0,cols*12);rd(1,cols*4);rd(2,cols*16);wr(0,cols*12);wr(4,cols*4);}else if(w[10]==1){rd(0,8192);rd(1,32768);wr(4,16);}else{for(unsigned i=0;i<4;++i)rd(i,64);wr(4,64);wr(5,64);}}
        else if(op==7){rd(0,512);rd(1,512);rd(2,64);rd(3,4096);rd(5,128);wr(3,4096);wr(4,64);}
        else if(op==8){rd(0,cols*4);if(w[10]!=2)rd(2,cols*4);wr(1,cols*4);}
        else if(op==9){rd(0,n*w[10]*1024);rd(2,n*256);wr(1,n*w[10]*1024);}
        else if(op==10)wr(1,n*8192);
        else if(op==11){rd(0,n*8192);wr(1,n*8192);}
        else if(op==12){rd(0,cols*4);wr(1,cols*2);}
        else check(false,"unexpected recipe opcode");
    }}
};
static unsigned invalid_cases=0;
template<class F>static void rejected(F f){bool threw=false;try{f();}catch(const std::invalid_argument&){threw=true;}check(threw,"invalid recipe accepted");++invalid_cases;}
static uint64_t matrix(unsigned columns,unsigned rows){return uint64_t(columns)/64*18*rows;}
static r::Recurrent recurrentAssets(Assets&a){return {a.add(8192),a.add(512),a.add(98304),a.add(131072),a.add(131072),a.add(64),a.add(64),a.add(matrix(2048,6144)),a.add(matrix(2048,2048)),a.add(matrix(2048,2048)),a.add(8192),a.add(73728),a.add(524288)};}
static r::FeedForward ffnAssets(Assets&a){return {a.add(8192),a.add(matrix(2048,6144)),a.add(matrix(2048,6144)),a.add(matrix(6144,2048)),a.add(8192),a.add(24576)};}
static r::Attention attentionAssets(Assets&a){return {a.add(8192),a.add(matrix(2048,4096)),a.add(matrix(2048,512)),a.add(matrix(2048,512)),a.add(matrix(2048,2048)),a.add(1024),a.add(1024),a.add(8192),a.add(131072),a.add(524288),a.add(524288)};}
static void append(r::Plan&plan,const r::Plan&part){for(auto group:part.overlaps){group.record+=uint32_t(plan.commands.size());plan.overlaps.push_back(group);}for(auto record:part.commands){record.words[1]=uint32_t(plan.commands.size()+1);plan.commands.push_back(record);}plan.weight_bytes+=part.weight_bytes;plan.load_bytes+=part.load_bytes;plan.store_bytes+=part.store_bytes;}
static void samePlan(const r::Plan&a,const r::Plan&b){check(a.commands.size()==b.commands.size(),"plan command count differs");check(a.overlaps.size()==b.overlaps.size(),"plan overlap count differs");for(size_t i=0;i<a.overlaps.size();++i)check(a.overlaps[i].record==b.overlaps[i].record&&a.overlaps[i].dma_followers==b.overlaps[i].dma_followers,"plan overlap rebasing differs");for(size_t i=0;i<a.commands.size();++i)check(a.commands[i].words==b.commands[i].words,"plan command differs");check(a.weight_bytes==b.weight_bytes&&a.load_bytes==b.load_bytes&&a.store_bytes==b.store_bytes,"plan byte accounting differs");}
// Reconstruct the previously qualified full-token path only in this test.
// Saving its prefix before the final FFN makes skipped state updates visible.
static r::Plan legacyModel(const r::Model&m,const uint32_t*ids,unsigned tokens,unsigned position,r::Plan&stateful_prefix){
    r::Plan plan;append(plan,r::embedding(m.embedding,ids,tokens));
    for(unsigned layer=0;layer<24;++layer){append(plan,layer%4==3?r::attention(m.layers[layer].attention,tokens,position):r::recurrent(m.layers[layer].recurrent,tokens));if(layer==23)stateful_prefix=plan;append(plan,r::feedForward(m.layers[layer].feed_forward,tokens));}
    return plan;
}
int main(int argc,char**argv){
    check(argc<=2,"usage: recipe-test [records.bin]");Assets a;
    auto recurrent=recurrentAssets(a);auto ffn=ffnAssets(a);auto attention=attentionAssets(a);
    r::Embedding embedding{a.add(matrix(2048,248320)),a.add(2048),a.add(8192)};
    r::Output final{a.add(8192),embedding.tied_matrix,embedding.signs2048,a.add(248320*4)};
    uint32_t ids[8]={0,1,15,16,255,256,248318,248319};
    uint64_t commands=0,reads=0,writes=0;std::ofstream output;
    if(argc==2){output.open(argv[1],std::ios::binary);check(bool(output),"records output");}
    auto run=[&](Ledger&ledger,const r::Plan&plan){
        ledger.run(plan);commands+=plan.commands.size();
        if(output.is_open())for(auto&record:plan.commands){auto bytes=record.encode();output.write(reinterpret_cast<const char*>(bytes.data()),bytes.size());}
    };
    for(unsigned tokens=1;tokens<=8;++tokens){
        Ledger ledger(0);run(ledger,r::embedding(embedding,ids,tokens));
        run(ledger,r::recurrent(recurrent,tokens));run(ledger,r::feedForward(ffn,tokens));
        run(ledger,r::attention(attention,tokens,0));run(ledger,r::attention(attention,tokens,512-tokens));
        run(ledger,r::output(final,tokens));reads+=ledger.reads;writes+=ledger.writes;
    }
    unsigned selected_ranges=0;
    for(unsigned first=0;first<8;++first)for(unsigned tokens=1;tokens<=8-first;++tokens){
        Ledger ledger(tokens,first);const auto plan=r::feedForward(ffn,tokens,first);run(ledger,plan);
        for(unsigned beat=0;beat<65536/16;++beat){const bool selected=beat>=first*8192/16&&beat<(first+tokens)*8192/16;check(ledger.residual_reads[beat]==selected&&ledger.residual_writes[beat]==selected,"FFN accessed an unselected residual row");}
        if(first==0)samePlan(plan,r::feedForward(ffn,tokens));
        reads+=ledger.reads;writes+=ledger.writes;++selected_ranges;
    }
    r::Model model{};model.embedding=embedding;model.output=final;
    for(unsigned layer=0;layer<24;++layer){auto&l=model.layers[layer];l.feed_forward=ffnAssets(a);if(layer%4==3)l.attention=attentionAssets(a);else l.recurrent=recurrentAssets(a);}
    for(unsigned tokens=1;tokens<=8;++tokens){
        r::Plan prefix;const auto legacy=legacyModel(model,ids,tokens,512-tokens,prefix);
        const auto full_ffn=r::feedForward(model.layers.back().feed_forward,tokens);
        const auto selected_ffn=r::feedForward(model.layers.back().feed_forward,1,tokens-1);
        for(bool emit:{false,true}){
            auto plan=r::wholeModel(model,ids,tokens,512-tokens,emit);auto expected=prefix;
            if(emit){append(expected,selected_ffn);append(expected,r::output(final,tokens));}
            samePlan(plan,expected);
            check(prefix.commands.size()+full_ffn.commands.size()==legacy.commands.size(),"legacy final FFN boundary");
            check(plan.store_bytes==legacy.store_bytes+(emit?final.logits_work.bytes:0),"persistent writes changed by FFN pruning");
            if(tokens==1&&emit){auto original=legacy;append(original,r::output(final,tokens));samePlan(plan,original);}
            if(tokens==1||tokens==3||tokens==8){Ledger ledger(0);run(ledger,plan);reads+=ledger.reads;writes+=ledger.writes;}
            std::printf("whole_model tokens=%u emit=%u commands=%zu removed_commands=%zu projection_weight_bytes=%llu load_bytes=%llu store_bytes=%llu\n",tokens,unsigned(emit),plan.commands.size(),full_ffn.commands.size()-(emit?selected_ffn.commands.size():0),(unsigned long long)plan.weight_bytes,(unsigned long long)plan.load_bytes,(unsigned long long)plan.store_bytes);
        }
    }
    for(unsigned tokens:{0u,9u,UINT32_MAX}){
        rejected([&]{r::recurrent(recurrent,tokens);});rejected([&]{r::feedForward(ffn,tokens);});rejected([&]{r::attention(attention,tokens,0);});rejected([&]{r::embedding(embedding,ids,tokens);});rejected([&]{r::output(final,tokens);});rejected([&]{r::wholeModel(model,ids,tokens,0,true);});
    }
    auto bad=recurrent;bad.qkv.address=0;rejected([&]{r::recurrent(bad,8);});bad=recurrent;bad.output.address=(uint64_t(1)<<40)-16;rejected([&]{r::recurrent(bad,8);});bad=recurrent;bad.alpha.bytes-=16;rejected([&]{r::recurrent(bad,8);});bad=recurrent;bad.convolution_state.address=recurrent.input_norm.address;rejected([&]{r::recurrent(bad,8);});bad=recurrent;bad.recurrent_state.address=recurrent.convolution_state.address;rejected([&]{r::recurrent(bad,8);});
    auto badffn=ffn;badffn.down.bytes-=16;rejected([&]{r::feedForward(badffn,8);});
    for(unsigned rows:{0u,1u,17u,16385u,UINT32_MAX})rejected([&]{c::project(c::q8(0),c::query(),2048,1,64,0x100000,rows);});
    for(unsigned first:{1u,7u,8u,UINT32_MAX})rejected([&]{r::feedForward(ffn,8,first);});
    rejected([&]{r::feedForward(ffn,2,7);});rejected([&]{r::feedForward(ffn,1,8);});rejected([&]{r::feedForward(ffn,UINT32_MAX,1);});
    auto badatt=attention;badatt.v_cache.address=badatt.k_cache.address;rejected([&]{r::attention(badatt,8,0);});
    rejected([&]{r::attention(attention,8,505);});rejected([&]{r::attention(attention,1,UINT32_MAX);});
    auto bademb=embedding;bademb.tied_matrix.address+=16;rejected([&]{r::embedding(bademb,ids,8);});
    rejected([&]{r::embedding(embedding,nullptr,1);});uint32_t badid=248320;rejected([&]{r::embedding(embedding,&badid,1);});
    auto badout=final;badout.logits_work.address=final.tied_matrix.address;rejected([&]{r::output(badout,1);});
    rejected([&]{r::wholeModel(model,ids,8,505,true);});
    rejected([]{c::Record record(c::Op::pack);record.view(0,{4,0});});rejected([]{c::Record record(c::Op::pack);record.view(0,{0,131072});});rejected([]{c::Record record(c::Op::pack);record.geometry(65536);});
    // Verify the independent producer check actually detects missing input.
    bool missing=false;try{Ledger empty(0);empty.run(r::output(final,1));}catch(const std::runtime_error&){missing=true;}check(missing,"ledger accepted missing activation producer");
    if(output.is_open())check(bool(output),"record write failed");
    std::printf("PASS finite full model recipes token_counts=8 selected_ffn_ranges=%u commands=%llu checked_raw_reads=%llu checked_raw_writes=%llu invalid_cases=%u missing_producer_rejected=1\n",selected_ranges,(unsigned long long)commands,(unsigned long long)reads,(unsigned long long)writes,invalid_cases);
}
