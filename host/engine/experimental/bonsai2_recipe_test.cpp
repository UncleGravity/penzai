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
    bool q8[2][8][256]{};uint64_t reads=0,writes=0;
    explicit Ledger(unsigned tokens){std::fill_n(raw[1].begin(),tokens*8192/16,true);}
    void access(uint32_t view,unsigned bytes,bool write){unsigned region=(view>>17)&3,offset=view&131071;check(region<2&&offset%16==0&&bytes%16==0&&offset/16+bytes/16<=raw[region].size(),"recipe raw view bounds/alignment");
        for(unsigned i=offset/16;i<(offset+bytes)/16;++i){if(write)raw[region][i]=true;else check(raw[region][i],"recipe reads raw storage without a producer");}if(write)writes+=bytes;else reads+=bytes;
    }
    void run(const r::Plan&plan){unsigned tag=0;for(const auto&record:plan.commands){auto&w=record.words;check(w[1]==++tag,"recipe local tag order");unsigned op=w[0]&255,n=w[2]&255,cols=w[2]>>16;auto rd=[&](unsigned i,unsigned size){access(w[4+i],size,false);};auto wr=[&](unsigned i,unsigned size){access(w[4+i],size,true);};
        if(op==0){rd(0,n*cols*4);if(!(w[0]&256))rd(2,cols*4);wr(1,n*cols*4);}
        else if(op==1){rd(0,2048);rd(2,2048);wr(1,2048);}
        else if(op==2){rd(0,n*cols*4);unsigned view=(w[5]>>17)-2,first=(w[2]>>8)&255,block=w[10];check(view<2&&first+n<=8&&block+cols/32<=256,"recipe Q8 producer bounds");for(unsigned t=first;t<first+n;++t)for(unsigned b=block;b<block+cols/32;++b)q8[view][t][b]=true;}
        else if(op==3){unsigned view=(w[4]>>17)-2;check(view<2,"recipe Q8 source");for(unsigned t=0;t<n;++t){for(unsigned b=0;b<cols/32;++b)check(q8[view][t][b],"recipe Q8 reads without a producer");access(w[5]+t*w[10],64,true);}}
        else if(op==4)wr(1,w[3]);else if(op==5)rd(0,w[3]);
        else if(op==6){if(w[10]==0){rd(0,cols*12);rd(1,cols*4);rd(2,cols*16);wr(0,cols*12);wr(4,cols*4);}else if(w[10]==1){rd(0,8192);rd(1,32768);wr(4,16);}else{for(unsigned i=0;i<4;++i)rd(i,64);wr(4,64);wr(5,64);}}
        else if(op==7){rd(0,512);rd(1,512);rd(2,32);rd(3,2048);rd(5,128);wr(3,2048);wr(4,32);}
        else if(op==8){rd(0,cols*4);if(w[10]!=2)rd(2,cols*4);wr(1,cols*4);}
        else if(op==9){rd(0,n*w[10]*1024);rd(2,n*256);wr(1,n*w[10]*1024);}
        else if(op==10)wr(1,n*8192);
        else if(op==11){rd(0,n*8192);wr(1,n*8192);}
        else if(op==12){rd(0,cols*4);wr(1,cols*2);}
        else check(false,"unexpected recipe opcode");
    }}
};
template<class F>static void rejected(F f){bool threw=false;try{f();}catch(const std::invalid_argument&){threw=true;}check(threw,"invalid recipe accepted");}
static uint64_t matrix(unsigned columns,unsigned rows){return uint64_t(columns)/64*18*rows;}
static r::Recurrent recurrentAssets(Assets&a){return {a.add(8192),a.add(512),a.add(98304),a.add(131072),a.add(131072),a.add(64),a.add(64),a.add(matrix(2048,6144)),a.add(matrix(2048,2048)),a.add(matrix(2048,2048)),a.add(8192),a.add(73728),a.add(524288)};}
static r::FeedForward ffnAssets(Assets&a){return {a.add(8192),a.add(matrix(2048,6144)),a.add(matrix(2048,6144)),a.add(matrix(6144,2048)),a.add(8192),a.add(24576)};}
static r::Attention attentionAssets(Assets&a){return {a.add(8192),a.add(matrix(2048,4096)),a.add(matrix(2048,512)),a.add(matrix(2048,512)),a.add(matrix(2048,2048)),a.add(1024),a.add(1024),a.add(8192),a.add(131072),a.add(524288),a.add(524288)};}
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
    r::Model model{};model.embedding=embedding;model.output=final;
    for(unsigned layer=0;layer<24;++layer){auto&l=model.layers[layer];l.feed_forward=ffnAssets(a);if(layer%4==3)l.attention=attentionAssets(a);else l.recurrent=recurrentAssets(a);}
    for(unsigned tokens:{1u,8u})for(bool emit:{false,true}){
        Ledger ledger(0);auto plan=r::wholeModel(model,ids,tokens,512-tokens,emit);
        run(ledger,plan);reads+=ledger.reads;writes+=ledger.writes;
        std::printf("whole_model tokens=%u emit=%u commands=%zu projection_weight_bytes=%llu load_bytes=%llu store_bytes=%llu\n",tokens,unsigned(emit),plan.commands.size(),(unsigned long long)plan.weight_bytes,(unsigned long long)plan.load_bytes,(unsigned long long)plan.store_bytes);
    }
    for(unsigned tokens:{0u,9u,UINT32_MAX}){
        rejected([&]{r::recurrent(recurrent,tokens);});rejected([&]{r::feedForward(ffn,tokens);});rejected([&]{r::attention(attention,tokens,0);});rejected([&]{r::embedding(embedding,ids,tokens);});rejected([&]{r::output(final,tokens);});rejected([&]{r::wholeModel(model,ids,tokens,0,true);});
    }
    auto bad=recurrent;bad.qkv.address=0;rejected([&]{r::recurrent(bad,8);});bad=recurrent;bad.output.address=(uint64_t(1)<<40)-16;rejected([&]{r::recurrent(bad,8);});bad=recurrent;bad.alpha.bytes-=16;rejected([&]{r::recurrent(bad,8);});bad=recurrent;bad.convolution_state.address=recurrent.input_norm.address;rejected([&]{r::recurrent(bad,8);});bad=recurrent;bad.recurrent_state.address=recurrent.convolution_state.address;rejected([&]{r::recurrent(bad,8);});
    auto badffn=ffn;badffn.down.bytes-=16;rejected([&]{r::feedForward(badffn,8);});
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
    std::printf("PASS finite full model recipes token_counts=8 commands=%llu checked_raw_reads=%llu checked_raw_writes=%llu invalid_cases=35 missing_producer_rejected=1\n",(unsigned long long)commands,(unsigned long long)reads,(unsigned long long)writes);
}
