#pragma once
// Shared independent AXI slave model for focused and actual-arena DMA tests.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
static void require(bool v,const char *message){if(!v){std::fprintf(stderr,"FAIL: %s\n",message);std::abort();}}
template<class T> static void put(T &v,const uint8_t *p,size_t n){
    std::fill_n(v.data(),(n+3)/4,0u);
    for(size_t i=0;i<n;++i)v[i/4]|=uint32_t(p[i])<<(8*(i%4));
}
template<class T> static std::array<uint8_t,16> get(const T &v){
    std::array<uint8_t,16>b{};for(size_t i=0;i<b.size();++i)b[i]=uint8_t(v[i/4]>>(8*(i%4)));return b;
}
struct AxiFixture {
    std::vector<uint8_t> ddr=std::vector<uint8_t>(256*1024);
    uint64_t cycle=0,ar_count=0,aw_count=0,w_count=0,b_count=0;
    uint64_t read_addr=0,write_addr=0,ddr_base=0;
    unsigned read_left=0,write_left=0,read_index=0;
    bool read_active=false,write_active=false,b_pending=false;
    bool stalls=true,hold_ar=false,hold_aw=false,hold_w=false,hold_b=false;
    int read_fault=-1,early_last=-1,late_last=-1;
    bool write_fault=false;
    bool ar_held=false,aw_held=false,w_held=false,rf=false,bf=false,rlast=false;
    uint64_t saved_ar=0,saved_aw=0;
    uint32_t saved_arlen=0,saved_awlen=0,saved_strb=0;
    bool saved_last=false;std::array<uint8_t,16>saved_w{};
    AxiFixture(){for(size_t i=0;i<ddr.size();++i)ddr[i]=uint8_t((i*37u)^(i>>7)^0x5a);}
    size_t ddrOffset(uint64_t address,size_t bytes=16)const{
        require(bytes<=ddr.size()&&address>=ddr_base&&address-ddr_base<=ddr.size()-bytes,"outside modeled DDR window");
        return size_t(address-ddr_base);
    }
    bool allow(unsigned period,unsigned blocked)const{return !stalls||cycle%period>=blocked;}
    template<class D>void driveAxi(D &d){
        d.m_axi_arready=!hold_ar&&!read_active&&!d.m_axi_rvalid&&allow(7,2);
        d.m_axi_awready=!hold_aw&&!write_active&&!b_pending&&!d.m_axi_bvalid&&allow(11,3);
        d.m_axi_wready=!hold_w&&write_active&&allow(5,2);
        if(read_active&&!d.m_axi_rvalid&&allow(13,4)){
            put(d.m_axi_rdata,ddr.data()+ddrOffset(read_addr),16);
            d.m_axi_rresp=int(read_index)==read_fault?2:0;
            d.m_axi_rlast=int(read_index)==early_last||(read_left==1&&int(read_index)!=late_last);d.m_axi_rvalid=1;
        }
        if(b_pending&&!d.m_axi_bvalid&&!hold_b&&allow(13,4)){d.m_axi_bvalid=1;d.m_axi_bresp=write_fault?2:0;b_pending=false;}
    }
    template<class D>void sampleAxi(D &d){
        if(d.rst_n){
            require(!ar_held||(d.m_axi_arvalid&&d.m_axi_araddr==saved_ar&&d.m_axi_arlen==saved_arlen),"AR withdrawn/changed under stall");
            require(!aw_held||(d.m_axi_awvalid&&d.m_axi_awaddr==saved_aw&&d.m_axi_awlen==saved_awlen),"AW withdrawn/changed under stall");
            require(!w_held||(d.m_axi_wvalid&&get(d.m_axi_wdata)==saved_w&&d.m_axi_wstrb==saved_strb&&bool(d.m_axi_wlast)==saved_last),"W changed under stall");
        }
        ar_held=d.m_axi_arvalid&&!d.m_axi_arready;saved_ar=d.m_axi_araddr;saved_arlen=d.m_axi_arlen;
        aw_held=d.m_axi_awvalid&&!d.m_axi_awready;saved_aw=d.m_axi_awaddr;saved_awlen=d.m_axi_awlen;
        w_held=d.m_axi_wvalid&&!d.m_axi_wready;saved_w=get(d.m_axi_wdata);saved_strb=d.m_axi_wstrb;saved_last=d.m_axi_wlast;
        rf=d.m_axi_rvalid&&d.m_axi_rready;bf=d.m_axi_bvalid&&d.m_axi_bready;rlast=d.m_axi_rlast;
        if(d.m_axi_arvalid&&d.m_axi_arready){
            require(!read_active,"multiple outstanding reads");
            require(d.m_axi_arsize==4&&d.m_axi_arburst==1,"read attributes");
            require((d.m_axi_araddr&4095)+16*(unsigned(d.m_axi_arlen)+1)<=4096,"read crossed4KiB");
            read_active=true;read_addr=d.m_axi_araddr;read_left=d.m_axi_arlen+1;++ar_count;
        }
        if(d.m_axi_awvalid&&d.m_axi_awready){
            require(!write_active,"multiple outstanding writes");
            require(d.m_axi_awsize==4&&d.m_axi_awburst==1,"write attributes");
            require((d.m_axi_awaddr&4095)+16*(unsigned(d.m_axi_awlen)+1)<=4096,"write crossed4KiB");
            write_active=true;write_addr=d.m_axi_awaddr;write_left=d.m_axi_awlen+1;++aw_count;
        }
        if(d.m_axi_wvalid&&d.m_axi_wready){
            require(write_active&&write_left,"W without AW");require(bool(d.m_axi_wlast)==(write_left==1),"bad WLAST");
            auto bytes=get(d.m_axi_wdata);const size_t address=ddrOffset(write_addr);
            for(unsigned i=0;i<16;++i)if((d.m_axi_wstrb>>i)&1)ddr[address+i]=bytes[i];
            write_addr+=16;--write_left;++w_count;if(!write_left){write_active=false;b_pending=true;}
        }
    }
    template<class D>void retireAxi(D &d){
        if(rf){d.m_axi_rvalid=0;read_addr+=16;++read_index;if(rlast){read_left=0;read_active=false;}else if(read_left>1)--read_left;}
        if(bf){d.m_axi_bvalid=0;++b_count;}
    }
};
