#pragma once
#include "Vbonsai2_system.h"
#include "verilated.h"
#include "../dma/axi_fixture.h"
#include <cstring>
#include <cmath>

// Optional test-only observation at the settled pre-edge boundary. The normal
// fixture has no hook; specialized suites can score handshakes without changing
// DUT routing or the independent AXI slave model.
#ifndef BONSAI2_SYSTEM_OBSERVE
#define BONSAI2_SYSTEM_OBSERVE(device) ((void)0)
#endif

// Independent byte-addressed DDR models: one DMA master and four asynchronous
// read-only weight ports. No arithmetic output is supplied by a model.
struct DmaPins {
    Vbonsai2_system &d;
    CData &rst_n,&m_axi_arready,&m_axi_arvalid,&m_axi_arlen,&m_axi_arsize,&m_axi_arburst;
    QData &m_axi_araddr;
    VlWide<4> &m_axi_rdata;
    CData &m_axi_rresp,&m_axi_rlast,&m_axi_rvalid,&m_axi_rready;
    CData &m_axi_awready,&m_axi_awvalid,&m_axi_awlen,&m_axi_awsize,&m_axi_awburst;
    QData &m_axi_awaddr;
    VlWide<4> &m_axi_wdata;
    SData &m_axi_wstrb;
    CData &m_axi_wlast,&m_axi_wvalid,&m_axi_wready,&m_axi_bresp,&m_axi_bvalid,&m_axi_bready;
    explicit DmaPins(Vbonsai2_system &x):d(x),rst_n(x.rst_n),
        m_axi_arready(x.m_axi_dma_arready),m_axi_arvalid(x.m_axi_dma_arvalid),m_axi_arlen(x.m_axi_dma_arlen),m_axi_arsize(x.m_axi_dma_arsize),m_axi_arburst(x.m_axi_dma_arburst),m_axi_araddr(x.m_axi_dma_araddr),m_axi_rdata(x.m_axi_dma_rdata),m_axi_rresp(x.m_axi_dma_rresp),m_axi_rlast(x.m_axi_dma_rlast),m_axi_rvalid(x.m_axi_dma_rvalid),m_axi_rready(x.m_axi_dma_rready),
        m_axi_awready(x.m_axi_dma_awready),m_axi_awvalid(x.m_axi_dma_awvalid),m_axi_awlen(x.m_axi_dma_awlen),m_axi_awsize(x.m_axi_dma_awsize),m_axi_awburst(x.m_axi_dma_awburst),m_axi_awaddr(x.m_axi_dma_awaddr),m_axi_wdata(x.m_axi_dma_wdata),m_axi_wstrb(x.m_axi_dma_wstrb),m_axi_wlast(x.m_axi_dma_wlast),m_axi_wvalid(x.m_axi_dma_wvalid),m_axi_wready(x.m_axi_dma_wready),m_axi_bresp(x.m_axi_dma_bresp),m_axi_bvalid(x.m_axi_dma_bvalid),m_axi_bready(x.m_axi_dma_bready){}
};
static uint32_t bits(float f){uint32_t x;std::memcpy(&x,&f,4);return x;}
template<class T>static uint64_t field(const T &x,unsigned shift,unsigned width){
    uint64_t result=uint64_t(x[shift/32])>>(shift%32);
    if(shift%32+width>32)result|=uint64_t(x[shift/32+1])<<(32-shift%32);
    return result&((uint64_t(1)<<width)-1);
}
struct Sim : AxiFixture {
    Vbonsai2_system d;DmaPins dma{d};
    std::array<std::vector<uint8_t>,2> raw{{std::vector<uint8_t>(98304),std::vector<uint8_t>(65536)}};
    using Record=std::array<uint8_t,34>;
    Record q8[2][8][256]{};
    std::vector<uint8_t> weight_memory;
    uint64_t weight_base=0x5000,weight_ar=0,weight_reads=0,host_commands=0,checked_bytes=0;
    uint64_t active_tag=0;uint32_t tag=1;
    unsigned cases=0,cancellations=0,columns=2048;
    bool active=false,random_weight_reads=false;unsigned projection_weight_rows=0,hold_weight_ar=0,hold_weight_r=0;
    int fault_port=-1,fault_beat=-1,early_port=-1,early_beat=-1;
    struct Reader {bool active=false,held=false,fire=false,last=false;unsigned left=0,index=0;uint64_t address=0,saved_address=0;unsigned saved_length=0;}reader[4];
    Sim(){d.rst_n=0;for(unsigned i=0;i<4;++i)tick();d.rst_n=1;tick();require(d.protocol_version==2,"system protocol version");seed();}
    template<class P>void wait(P p,const char *message,unsigned max=1000000){for(unsigned i=0;!p();++i){if(i==max)std::fprintf(stderr,"timeout atcycle%llu cases%u status%u busy%u\n",(unsigned long long)cycle,cases,d.done_status,d.busy);require(i<max,message);tick();}}
    void prepare(){
        d.clk=0;driveAxi(dma);d.m_axi_weight_arready=0;
        for(unsigned p=0;p<4;++p){auto &r=reader[p];const unsigned bit=1u<<p;
            if(!(hold_weight_ar&bit)&&!r.active&&!(d.m_axi_weight_rvalid&bit)&&(!stalls||(cycle+p*3)%11>=3))d.m_axi_weight_arready|=bit;
            if(r.active&&!(hold_weight_r&bit)&&!(d.m_axi_weight_rvalid&bit)&&(!stalls||(cycle+p*5)%13>=4)){
                require(r.address>=weight_base&&r.address-weight_base+16<=weight_memory.size(),"weight DDR address outside tile");
                for(unsigned w=0;w<4;++w){uint32_t data=0;for(unsigned b=0;b<4;++b)data|=uint32_t(weight_memory[r.address-weight_base+w*4+b])<<(b*8);d.m_axi_weight_rdata[p*4+w]=data;}
                d.m_axi_weight_rresp=(d.m_axi_weight_rresp&~(3u<<(2*p)))|((int(p)==fault_port&&int(r.index)==fault_beat?2:0)<<(2*p));
                d.m_axi_weight_rlast=(d.m_axi_weight_rlast&~bit)|((r.left==1||(int(p)==early_port&&int(r.index)==early_beat))?bit:0);
                d.m_axi_weight_rvalid|=bit;
            }
        }
        d.eval();
    }
    void tick(){
        prepare();BONSAI2_SYSTEM_OBSERVE(d);sampleAxi(dma);
        if(active&&!d.clear)require(!d.cfg_ready&&!d.host_req_ready&&!d.host_rsp_valid,"owner admitted host/config during command");
        for(unsigned p=0;p<4;++p){auto &r=reader[p];const unsigned bit=1u<<p;
            const uint64_t address=field(d.m_axi_weight_araddr,p*40,40);const unsigned length=(d.m_axi_weight_arlen>>(p*8))&255;
            if(d.rst_n)require(!r.held||((d.m_axi_weight_arvalid&bit)&&address==r.saved_address&&length==r.saved_length),"weight AR changed under stall");
            r.held=(d.m_axi_weight_arvalid&bit)&&!(d.m_axi_weight_arready&bit);r.saved_address=address;r.saved_length=length;
            r.fire=(d.m_axi_weight_rvalid&d.m_axi_weight_rready&bit)!=0;r.last=(d.m_axi_weight_rlast&bit)!=0;
            if(d.m_axi_weight_arvalid&d.m_axi_weight_arready&bit){
                require(!r.active&&((d.m_axi_weight_arsize>>(3*p))&7)==4&&((d.m_axi_weight_arburst>>(2*p))&3)==1,"weight AXI attributes/ownership");
                const uint64_t first=weight_base+p*(columns/128*9)*16;
                if(random_weight_reads){
                    require(address>=weight_base&&address-weight_base+16*(length+1)<=weight_memory.size(),"random reader extent");
                    if(projection_weight_rows){
                        const unsigned beats=columns/128*9;
                        const uint64_t tile=r.index/beats,within=r.index%beats;
                        require(tile<projection_weight_rows/16 && address==weight_base+(tile*4+p)*beats*16+within*16,"range projection port/tile/order");
                        require(within+length+1<=beats,"range projection burst crossed port slice");
                    }else require(p==0,"embedding/attention reader port");
                }else{
                    require(address==first+uint64_t(r.index)*16,"port-major weight address/order");
                    require(r.index+length+1<=columns/128*9,"weight exact bounded burst");
                }
                require((address&15)==0&&(address&4095)+16*(length+1)<=4096,"weight aligned page-bounded burst");
                r.address=address;r.left=length+1;r.active=true;++weight_ar;
            }
        }
        d.clk=1;d.eval();retireAxi(dma);
        for(unsigned p=0;p<4;++p){auto &r=reader[p];if(r.fire){d.m_axi_weight_rvalid&=~(1u<<p);++r.index;++weight_reads;r.address+=16;if(r.last){r.active=false;r.left=0;}else --r.left;}}
        d.clk=0;d.eval();++cycle;
    }
    bool weightIdle()const{for(auto &r:reader)if(r.active||r.held)return false;return !d.m_axi_weight_rvalid;}
    Record host(bool writing,unsigned region,unsigned offset,unsigned token,unsigned block,const Record &data={}){
        require(!active,"host during command");d.host_req_control=tag++|(uint64_t(offset)<<32)|(uint64_t(block%64)<<49)|(uint64_t(token)<<55)|(uint64_t(region)<<58)|(uint64_t(writing)<<60)|(uint64_t(block/64)<<61);
        put(d.host_req_data,data.data(),34);d.host_req_valid=1;d.host_rsp_ready=0;prepare();wait([&]{return d.host_req_ready;},"host request");tick();d.host_req_valid=0;
        wait([&]{return d.host_rsp_valid;},"host response");require(d.host_rsp_tag==uint32_t(d.host_req_control)&&d.host_rsp_status==0,"host response identity");
        Record result{};for(unsigned i=0;i<34;++i)result[i]=uint8_t(d.host_rsp_data[i/4]>>(8*(i%4)));
        if(writing)require(result==Record{},"host write ack payload");
        if(host_commands%127==0){
            d.cfg_valid=1;
            for(unsigned i=0;i<4;++i){tick();require(!d.cfg_ready&&!d.host_req_ready&&d.host_rsp_valid&&d.host_rsp_tag==uint32_t(d.host_req_control),"held host reply lost ownership");
                for(unsigned b=0;b<34;++b)require(uint8_t(d.host_rsp_data[b/4]>>(8*(b%4)))==result[b],"held host payload changed");}
            d.cfg_valid=0;
        }
        d.host_rsp_ready=1;tick();d.host_rsp_ready=0;++host_commands;return result;
    }
    void seed(){
        for(unsigned region=0;region<2;++region)for(unsigned offset=0;offset<raw[region].size();offset+=16){Record data{};for(unsigned i=0;i<16;++i)data[i]=uint8_t((offset+i)*37^region*59^(offset>>8));host(true,region,offset,0,0,data);std::copy_n(data.begin(),16,raw[region].begin()+offset);}
        for(unsigned view=0;view<2;++view)for(unsigned t=0;t<8;++t)for(unsigned b=0;b<256;++b){auto &data=q8[view][t][b];for(unsigned i=0;i<34;++i)data[i]=uint8_t(view*89+t*43+b*11+i);host(true,view+2,0,t,b,data);}
    }
    void verify(){
        for(unsigned region=0;region<2;++region)for(unsigned offset=0;offset<raw[region].size();offset+=16){auto data=host(false,region,offset,0,0);require(std::equal(data.begin(),data.begin()+16,raw[region].begin()+offset),"raw payload/neighbor canary");for(unsigned i=16;i<34;++i)require(data[i]==0,"raw padding");checked_bytes+=16;}
        for(unsigned view=0;view<2;++view)for(unsigned t=0;t<8;++t)for(unsigned b=0;b<256;++b){require(host(false,view+2,0,t,b)==q8[view][t][b],"Q8 cross-view/token/block canary");checked_bytes+=34;}
    }
    void weights(unsigned cols){
        require(weightIdle(),"replace live weight tile");random_weight_reads=false;projection_weight_rows=0;columns=cols;const unsigned beats=cols/128*9;weight_memory.assign(beats*64,0);
        for(auto &r:reader)r.index=0;
        for(unsigned beat=0;beat<beats;++beat)for(unsigned row=0;row<16;++row){
            const uint32_t value=beat%9==0?0x3c003c00u:((row+beat/9)%3==0?0u:(row+beat/9)%3==1?0x55555555u:0xaaaaaaaau);
            const unsigned offset=(row/4*beats+beat)*16+(row%4)*4;
            for(unsigned b=0;b<4;++b)weight_memory[offset+b]=uint8_t(value>>(b*8));
        }
    }
    void inputs(unsigned cols,unsigned tokens,unsigned view){
        for(unsigned t=0;t<tokens;++t)for(unsigned b=0;b<cols/32;++b){auto &data=q8[view][t][b];data.fill(uint8_t(int(t+1)*(b/4%2?-1:1)));data[0]=0;data[1]=0x3c;host(true,view+2,0,t,b,data);}
    }
    void defaults(){std::fill_n(d.cfg_addresses.data(),8,0u);d.cfg_first_block=0;d.cfg_regions=0;std::fill_n(d.cfg_offsets.data(),4,0u);std::fill_n(d.cfg_parameters.data(),8,0u);d.cfg_parameters[1]=16;d.cfg_tokens=1;d.cfg_columns=2048;d.cfg_l2=0;d.cfg_epsilon=bits(1e-6f);d.cfg_source_region=2;d.cfg_destination_region=0;d.cfg_aux_region=0;d.cfg_source_offset=0;d.cfg_destination_offset=32;d.cfg_aux_offset=0;d.cfg_output_stride=96;d.cfg_first_token=0;d.cfg_external_address=weight_base;d.cfg_byte_count=12345;}
    void start(unsigned op){
        wait([&]{return d.cfg_ready;},"system ready");active_tag=tag++;d.cfg_tag=active_tag;d.cfg_op=op;d.cfg_valid=1;tick();d.cfg_valid=0;active=true;
        std::fill_n(d.cfg_addresses.data(),8,0xffffffffu);d.cfg_first_block=255;d.cfg_regions=4095;std::fill_n(d.cfg_offsets.data(),4,0xffffffffu);std::fill_n(d.cfg_parameters.data(),8,0xffffffffu);d.cfg_op=255;d.cfg_tag=~uint32_t(active_tag);d.cfg_tokens=15;d.cfg_columns=0;d.cfg_l2=!d.cfg_l2;d.cfg_epsilon=0;d.cfg_source_region=d.cfg_destination_region=d.cfg_aux_region=3;
        d.cfg_source_offset=d.cfg_destination_offset=d.cfg_aux_offset=d.cfg_output_stride=d.cfg_byte_count=131071;d.cfg_first_token=7;d.cfg_external_address=~uint64_t(0);
    }
    unsigned finish(int expected=0){
        wait([&]{return d.done_valid;},"joint completion");const unsigned status=d.done_status;
        if(d.done_tag!=active_tag || !(expected<0?status!=0:status==unsigned(expected)))std::fprintf(stderr,"completion case%u cycle%llu tag%llu got%u expected%d\n",cases,(unsigned long long)cycle,(unsigned long long)active_tag,status,expected);
        require(d.done_tag==active_tag&&(expected<0?status!=0:status==unsigned(expected)),"joint completion tag/status");
        require(weightIdle()&&!read_active&&!write_active&&!b_pending&&!d.m_axi_dma_bvalid,"joint completion before AXI drain");
        const uint64_t reads=weight_reads,ars=weight_ar,dars=ar_count,daws=aw_count,ws=w_count;
        // Attempt both admission paths while the result is held.
        d.cfg_valid=1;d.host_req_valid=1;d.host_req_control=0;std::fill_n(d.host_req_data.data(),9,0u);
        for(unsigned i=0;i<7;++i){tick();require(d.done_valid&&d.done_tag==active_tag&&d.done_status==status&&!d.cfg_ready&&!d.host_req_ready,"held result ownership");require(reads==weight_reads&&ars==weight_ar&&dars==ar_count&&daws==aw_count&&ws==w_count,"traffic after result");}
        d.cfg_valid=0;d.host_req_valid=0;d.done_ready=1;tick();d.done_ready=0;active=false;wait([&]{return d.cfg_ready;},"release joint result");++cases;return status;
    }
    void projection(unsigned cols,unsigned tokens,unsigned view){
        weights(cols);inputs(cols,tokens,view);defaults();d.cfg_columns=cols;d.cfg_tokens=tokens;d.cfg_source_region=view+2;
        const auto before=weight_reads;start(3);finish();require(weight_reads-before==4*(cols/128*9),"projection weight traffic exact");
        for(unsigned t=0;t<tokens;++t)for(unsigned packet=0;packet<4;++packet){auto result=host(false,0,32+t*96+packet*16,0,0);
            for(unsigned lane=0;lane<4;++lane){const unsigned row=packet*4+lane;int sum=0;for(unsigned k=0;k<cols;++k)sum+=(int((row+k/128)%3)-1)*int(t+1)*(k/128%2?-1:1);
                uint32_t actual=0;for(unsigned b=0;b<4;++b)actual|=uint32_t(result[lane*4+b])<<(8*b);require(actual==bits(float(sum)),"independent integer projection result");}
            std::copy_n(result.begin(),16,raw[0].begin()+32+t*96+packet*16);
        }
        verify();
    }
    void transfer(bool store,unsigned region,unsigned bytes){
        defaults();d.cfg_external_address=0xff0;d.cfg_byte_count=bytes;d.cfg_source_region=d.cfg_destination_region=region;d.cfg_source_offset=d.cfg_destination_offset=64;
        auto expected=ddr;if(store)std::copy_n(raw[region].begin()+64,bytes,expected.begin()+0xff0);
        start(store?5:4);finish();
        if(store)require(ddr==expected,"system DMA store footprint");else std::copy_n(ddr.begin()+0xff0,bytes,raw[region].begin()+64);
        verify();
    }
    void norm(unsigned width,unsigned tokens,bool l2){
        Record ones{},gamma{};for(unsigned i=0;i<4;++i){uint32_t a=bits(1.f),b=bits(2.f);std::memcpy(ones.data()+i*4,&a,4);std::memcpy(gamma.data()+i*4,&b,4);}
        for(unsigned i=0;i<width*tokens*4;i+=16){host(true,1,i,0,0,ones);std::copy_n(ones.begin(),16,raw[1].begin()+i);}
        for(unsigned i=0;i<width*4;i+=16){host(true,0,80000+i,0,0,gamma);std::copy_n(gamma.begin(),16,raw[0].begin()+80000+i);}
        defaults();d.cfg_tokens=tokens;d.cfg_columns=width;d.cfg_l2=l2;d.cfg_source_region=1;d.cfg_destination_offset=0;
        d.cfg_aux_offset=l2?131071:80000;d.cfg_aux_region=l2?3:0;d.cfg_epsilon=bits(l2?1e-12f:1e-6f);
        const auto ar=weight_ar;start(0);finish();require(ar==weight_ar,"normalization emitted weight requests");
        const float reference=l2?1.f/std::sqrt(float(width)):2.f/std::sqrt(1.f+1e-6f);
        for(unsigned offset=0;offset<width*tokens*4;offset+=16){const auto result=host(false,0,offset,0,0);
            for(unsigned lane=0;lane<4;++lane){float actual;std::memcpy(&actual,result.data()+lane*4,4);require(std::isfinite(actual)&&std::abs(actual-reference)<1e-4f*reference,"system captured RMS/L2 mode/width");}
            std::copy_n(result.begin(),16,raw[0].begin()+offset);
        }
        verify();
    }
    void cancel(){
        d.clear=1;tick();d.clear=0;
        d.host_req_valid=1;d.host_req_control=0;std::fill_n(d.host_req_data.data(),9,0u);d.cfg_valid=1;
        for(unsigned i=0;i<7;++i){tick();require(!d.cfg_ready&&!d.host_req_ready&&!d.done_valid,"clear quarantine admitted new owner");}
        d.host_req_valid=0;d.cfg_valid=0;hold_weight_ar=hold_weight_r=0;hold_ar=hold_aw=hold_w=hold_b=false;
        active=false;wait([&]{require(!d.done_valid,"stale canceled completion");return d.cfg_ready;},"clear drained");require(weightIdle()&&!read_active&&!write_active&&!b_pending,"clear AXI ownership remains");++cancellations;verify();projection(2048,1,0);
    }
};
