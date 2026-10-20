#include "Vbonsai2_command_sim.h"
#include "verilated.h"
#include "../axi_lite.h"
#include "../../gdn/oracle.h"
#include "../../../../../../../host/llama/bonsai2_rope.h"
#include <cmath>
#include <cstring>
static uint32_t fbits(float f){uint32_t b;std::memcpy(&b,&f,4);return b;}
static float floating(uint32_t b){float f;std::memcpy(&f,&b,4);return f;}
struct Sim:AxiFixture{
    Vbonsai2_command_sim d;Lite<Sim> bus{*this};uint32_t tag=100;unsigned cases=0,cancellations=0;uint64_t host_commands=0,checked_bytes=0;
    std::array<std::vector<uint8_t>,2> raw{{std::vector<uint8_t>(98304),std::vector<uint8_t>(65536)}};
    using Record=std::array<uint8_t,34>;std::array<Record,4096> q8{};
    // The late services use physical reader port 0. Serve stored DDR bytes;
    // never supply an arithmetic result. Other ports remain forbidden here.
    std::vector<Command> program;
    uint64_t plan_base=0x1200011f80ull,plan_address=0,plan_reads=0;
    unsigned plan_left=0;bool hold_plan_ar=false;
    std::vector<uint8_t> weights;
    uint64_t weight_base=0,weight_address=0,weight_ar=0,weight_beats=0,saved_weight_address=0;
    unsigned weight_left=0,saved_weight_length=0,late_cases=0;
    bool weight_enabled=false,weight_held=false;
    Sim(){d.rst_n=0;for(unsigned i=0;i<4;++i)tick();d.rst_n=1;tick();seed();}
    void prepare(){d.clk=0;driveAxi(d);
        d.m_axi_plan_arready=!hold_plan_ar&&!plan_left&&!d.m_axi_plan_rvalid&&allow(7,2);
        if(plan_left&&!d.m_axi_plan_rvalid&&allow(11,3)){
            require(plan_address>=plan_base&&plan_address-plan_base+16<=program.size()*128,"resident fetch bound");
            const unsigned word=unsigned((plan_address-plan_base)/4);
            for(unsigned i=0;i<4;++i)d.m_axi_plan_rdata[i]=program[(word+i)/32][(word+i)%32];
            d.m_axi_plan_rlast=plan_left==1;d.m_axi_plan_rresp=0;d.m_axi_plan_rvalid=1;
        }
        d.m_axi_weight_arready=weight_enabled&&!weight_left&&!d.m_axi_weight_rvalid&&allow(11,3)?1:0;
        if(weight_left&&!d.m_axi_weight_rvalid&&allow(13,4)){
            require(weight_address>=weight_base&&weight_address-weight_base+16<=weights.size(),"late reader outside DDR image");
            for(unsigned i=0;i<4;++i){uint32_t v;std::memcpy(&v,weights.data()+weight_address-weight_base+i*4,4);d.m_axi_weight_rdata[i]=v;}
            d.m_axi_weight_rlast=weight_left==1;d.m_axi_weight_rresp=0;d.m_axi_weight_rvalid=1;
        }d.eval();}
    void tick(){prepare();require(!(d.debug_weight_arvalid&14)&&(!d.debug_weight_arvalid||weight_enabled),"unexpected weight reader owner");
        const uint64_t address=uint64_t(d.m_axi_weight_araddr[0])|(uint64_t(d.m_axi_weight_araddr[1]&255)<<32);
        const unsigned length=d.m_axi_weight_arlen&255;
        require(!weight_held||((d.debug_weight_arvalid&1)&&address==saved_weight_address&&length==saved_weight_length),"late reader AR changed under stall");
        weight_held=(d.debug_weight_arvalid&1)&&!(d.m_axi_weight_arready&1);saved_weight_address=address;saved_weight_length=length;
        const bool read=d.m_axi_weight_rvalid&d.m_axi_weight_rready&1;
        if(d.debug_weight_arvalid&d.m_axi_weight_arready&1){
            require(!weight_left&&(d.m_axi_weight_arsize&7)==4&&(d.m_axi_weight_arburst&3)==1,"late reader attributes/ownership");
            require(!(address&15)&&(address&4095)+16*(length+1)<=4096&&address>=weight_base&&address-weight_base+16*(length+1)<=weights.size(),"late reader burst bounds");
            weight_address=address;weight_left=length+1;++weight_ar;
        }
        const bool plan_r=d.m_axi_plan_rvalid&&d.m_axi_plan_rready;
        if(d.m_axi_plan_arvalid&&d.m_axi_plan_arready){require(!plan_left&&d.m_axi_plan_arsize==4&&d.m_axi_plan_arburst==1,"resident read attributes");
            plan_address=d.m_axi_plan_araddr;plan_left=d.m_axi_plan_arlen+1;require((plan_address&4095)+plan_left*16<=4096,"resident4K bound");++plan_reads;
        }
        sampleAxi(d);d.clk=1;d.eval();retireAxi(d);
        if(read){require(weight_left!=0,"late reader response without request");--weight_left;weight_address+=16;++weight_beats;d.m_axi_weight_rvalid=0;}
        if(plan_r){d.m_axi_plan_rvalid=0;--plan_left;plan_address+=16;}
        d.clk=0;d.eval();++cycle;}
    Record host(bool write,unsigned region,unsigned offset,unsigned token=0,unsigned block=0,const Record &data={}){
        d.host_req_control=tag++|(uint64_t(offset)<<32)|(uint64_t(block%64)<<49)|(uint64_t(token)<<55)|(uint64_t(region)<<58)|(uint64_t(write)<<60)|(uint64_t(block/64)<<61);
        put(d.host_req_data,data.data(),34);d.host_req_valid=1;d.host_rsp_ready=0;prepare();bus.wait([&]{return d.host_req_ready;},"host request");tick();d.host_req_valid=0;
        bus.wait([&]{return d.host_rsp_valid;},"host reply");require(d.host_rsp_tag==uint32_t(d.host_req_control)&&d.host_rsp_status==0,"host reply fields");Record result{};for(unsigned b=0;b<34;++b)result[b]=uint8_t(d.host_rsp_data[b/4]>>(8*(b%4)));if(write)require(result==Record{},"write ack payload");
        d.host_rsp_ready=1;tick();d.host_rsp_ready=0;++host_commands;return result;
    }
    void seed(){for(unsigned r=0;r<2;++r)for(unsigned o=0;o<raw[r].size();o+=16){Record b{};for(unsigned i=0;i<16;++i)raw[r][o+i]=b[i]=uint8_t((o+i)*37+(r+1)*59+((o+i)>>8));host(true,r,o,0,0,b);}for(unsigned i=0;i<q8.size();++i){for(unsigned b=0;b<34;++b)q8[i][b]=uint8_t(i*13+b*19+0x51);host(true,2+i/2048,0,(i/256)%8,i%256,q8[i]);}}
    void verify(){for(unsigned r=0;r<2;++r)for(unsigned o=0;o<raw[r].size();o+=16){auto b=host(false,r,o);require(std::equal(b.begin(),b.begin()+16,raw[r].begin()+o),"raw arena content/canary");checked_bytes+=16;}for(unsigned i=0;i<q8.size();++i){require(host(false,2+i/2048,0,(i/256)%8,i%256)==q8[i],"Q8 arena content/canary");checked_bytes+=34;}}
    void f32(unsigned region,unsigned offset,unsigned count,float x){Record b{};for(unsigned lane=0;lane<4;++lane){uint32_t v=fbits(x);std::memcpy(b.data()+lane*4,&v,4);}for(unsigned i=0;i<count*4;i+=16){host(true,region,offset+i,0,0,b);std::copy_n(b.begin(),16,raw[region].begin()+offset+i);}}
    void adopt(unsigned region,unsigned offset,unsigned bytes){for(unsigned i=0;i<bytes;i+=16){auto b=host(false,region,offset+i);std::copy_n(b.begin(),16,raw[region].begin()+offset+i);}}
    void expect(unsigned region,unsigned offset,unsigned count,float x,float tolerance=0){for(unsigned i=0;i<count*4;i+=16){auto b=host(false,region,offset+i);for(unsigned lane=0;lane<4;++lane){uint32_t v;std::memcpy(&v,b.data()+lane*4,4);require(std::isfinite(floating(v))&&std::abs(floating(v)-x)<=tolerance,"numeric command result");}std::copy_n(b.begin(),16,raw[region].begin()+offset+i);}}
    void execute(Command r,unsigned status=0){r[1]=tag++;const auto count=d.debug_commands;bus.submit(r);bus.finish(r[1],status);require(d.debug_commands==count+(status>=0xa0?0:1),"record dispatch count");bus.frozen(r);++cases;}
    void dma(bool store,unsigned region,unsigned offset,unsigned bytes,uint64_t address){auto r=command(store?5:4);r[3]=bytes;r[store?4:5]=view(region,offset);r[18]=uint32_t(address);r[19]=uint32_t(address>>32);execute(r);if(store)require(std::equal(raw[region].begin()+offset,raw[region].begin()+offset+bytes,ddr.begin()+ddrOffset(address,bytes)),"DMA store bytes");else std::copy_n(ddr.begin()+ddrOffset(address,bytes),bytes,raw[region].begin()+offset);verify();}
    void words(unsigned region,unsigned offset,const std::vector<uint32_t>&values){require(values.size()%4==0,"whole source beats");for(unsigned i=0;i<values.size();i+=4){Record data{};std::memcpy(data.data(),values.data()+i,16);host(true,region,offset+i*4,0,0,data);std::copy_n(data.begin(),16,raw[region].begin()+offset+i*4);}}
    void expectedWords(unsigned region,unsigned offset,const std::vector<uint32_t>&values,float tolerance=0){
        for(unsigned i=0;i<values.size();i+=4){auto data=host(false,region,offset+i*4);for(unsigned lane=0;lane<4;++lane){uint32_t actual;std::memcpy(&actual,data.data()+lane*4,4);require(tolerance?std::isfinite(floating(actual))&&std::abs(floating(actual)-floating(values[i+lane]))<=tolerance:actual==values[i+lane],"late command numeric result");}std::copy_n(data.begin(),16,raw[region].begin()+offset+i*4);}verify();}
    void endReader(uint64_t before,unsigned expected){require(weight_beats-before==expected&&!weight_left&&!weight_held&&!d.m_axi_weight_rvalid,"late reader exact transfer/drain");weight_enabled=false;}
    void resident(){
        f32(0,0,128,0);f32(0,512,128,0);f32(0,1024,16,0);f32(0,4096,32,.5f);f32(0,81920,1024,0);
        std::fill_n(ddr.begin(),12288,0);
        auto g=command(7);g[4]=view(0,0);g[5]=view(0,512);g[6]=view(0,1024);g[7]=view(0,81920);g[8]=view(0,6144);g[9]=view(0,4096);g[27]=1;
        auto load=command(4);load[3]=4096;load[5]=view(0,86016);load[18]=0;
        auto second=g;second[7]=view(0,86016);second[8]=view(0,6208);
        auto store=command(5);store[3]=4096;store[4]=view(0,81920);store[18]=4096;
        auto final=store;final[4]=view(0,86016);final[18]=8192;
        program={g,load,second,store,final};for(unsigned i=0;i<program.size();++i)program[i][1]=i+1;
        auto setup=[&]{require(bus.write(0x40,uint32_t(plan_base))==0&&bus.write(0x44,uint32_t(plan_base>>32))==0,"resident address");
            require(bus.write(0x48,program.size())==0&&bus.write(0x4c,0xfeed)==0&&bus.write(0x50,0)==0&&bus.write(0x54,1)==0,"resident parameters");};
        setup();auto before=d.debug_commands;require(bus.write(0x1c,8)==0,"resident start");
        bus.wait([&]{return bus.read(0x18)&4;},"resident integrated completion");
        require(bus.read(0x24)==0&&bus.read(0x30)==5&&bus.read(0x34)==0xffffffff,"resident success prefix");
        require(d.debug_commands==before+5&&plan_reads>=2,"resident physical commands/fetch");
        require(bus.write(0x1c,2)==0,"resident ack");bus.wait([&]{return bus.read(0x18)==1;},"resident idle");
        expect(0,6144,32,0);expect(0,81920,2048,0);verify();++cases;
        // Direct MMIO bypasses software preflight: hardware must still protect
        // the entire live GDN footprint from a conflicting side DMA load.
        program[1][5]=view(0,81920);setup();auto reads=ar_count;require(bus.write(0x1c,8)==0,"resident conflicting start");
        bus.wait([&]{return bus.read(0x18)&4;},"resident conflicting completion");
        require(bus.read(0x24)==0x83&&bus.read(0x30)==1&&bus.read(0x34)==1&&ar_count==reads,"resident conflict containment");
        require(bus.write(0x1c,2)==0,"resident failed ack");bus.wait([&]{return bus.read(0x18)==1;},"resident failed idle");++cases;
        program[1]=load;program[1][1]=2;setup();hold_plan_ar=true;require(bus.write(0x1c,8)==0,"resident cancel start");
        bus.wait([&]{return d.m_axi_plan_arvalid;},"resident held AR");const auto address=d.m_axi_plan_araddr;const auto len=d.m_axi_plan_arlen;
        require(bus.write(0x1c,4)==0,"resident clear");for(unsigned i=0;i<20;++i){tick();require(d.m_axi_plan_arvalid&&d.m_axi_plan_araddr==address&&d.m_axi_plan_arlen==len&&!d.host_req_ready,"resident canceled AR quarantine");}
        require(bus.write(0x1c,8)==2,"resident canceled admission");hold_plan_ar=false;bus.wait([&]{return bus.read(0x18)==1;},"resident canceled drain");require(!plan_left&&!d.m_axi_plan_rvalid,"resident drained read");++cancellations;
    }
    void lateCommands(){
        // Distinct views, nonzero offsets and high parameter bits traverse the
        // actual record decoder, mailbox, device wrapper and shared services.
        std::vector<uint32_t> input(2*2*256),expected,coeff(2*64);std::vector<float> cf(2*64);
        require(penzai::experimental::bonsai2_rope::coefficients(510,2,cf.data(),cf.size()),"late RoPE coefficients");std::memcpy(coeff.data(),cf.data(),coeff.size()*4);
        for(unsigned i=0;i<input.size();++i)input[i]=fbits(float(int(i%127)-63)/64);expected=input;
        for(unsigned t=0;t<2;++t)for(unsigned h=0;h<2;++h)for(unsigned j=0;j<32;++j){const unsigned i=(t*2+h)*256+j;expected[i]=gdn_test::add(gdn_test::multiply(input[i],coeff[t*64+j*2]),gdn_test::multiply(input[i+32],coeff[t*64+j*2+1])^0x80000000u);expected[i+32]=gdn_test::add(gdn_test::multiply(input[i],coeff[t*64+j*2+1]),gdn_test::multiply(input[i+32],coeff[t*64+j*2]));}
        words(1,16384,input);words(0,90000,coeff);auto r=command(9);r[2]=256u<<16|2;r[4]=view(1,16384);r[5]=view(0,4096);r[6]=view(0,90000);r[10]=2;r[11]=510;execute(r);expectedWords(0,4096,expected);++late_cases;
        const unsigned ids[]={0,1,15,16,17,31,32,248319};weights.assign(143032320,0);weight_base=0x1200100000ull;
        for(unsigned id:ids)for(unsigned beat=0;beat<144;++beat){const unsigned at=(id/16*4+(id%16)/4)*2304+beat*16+(id%4)*4;const uint32_t x=beat%9==0?0x3c003c00u:(id%3==0?0u:id%3==1?0x55555555u:0xaaaaaaaau);std::memcpy(weights.data()+at,&x,4);}
        r=command(10);r[2]=2048u<<16|8;r[18]=uint32_t(weight_base);r[19]=uint32_t(weight_base>>32);for(unsigned t=0;t<8;++t)r[10+t]=ids[t];
        expected.resize(8*2048);for(unsigned t=0;t<8;++t)std::fill_n(expected.begin()+t*2048,2048,fbits(float(int(ids[t]%3)-1)));auto before=weight_beats;weight_enabled=true;execute(r);endReader(before,8*144);expectedWords(1,0,expected);++late_cases;
        weights.assign(2*512*1024,0);weight_base=0x3400003ff0ull;
        for(unsigned p=0;p<5;++p)for(unsigned h=0;h<2;++h)for(unsigned k=0;k<256;++k){const uint16_t x=uint16_t(0x2800+(p+h)*0x400);const unsigned at=512*1024+p*1024+(h*256+k)*2;std::memcpy(weights.data()+at,&x,2);}
        // V values are powers of two (1,2,4,8,16)/32 for head0 and
        // (2,4,8,16,32)/32 for head1. Zero Q/K gives a uniform causal mean.
        words(0,16384,std::vector<uint32_t>(2*2048));r=command(11);r[2]=256u<<16|2;r[4]=view(0,16384);r[5]=view(1,8192);r[10]=3;r[18]=uint32_t(weight_base);r[19]=uint32_t(weight_base>>32);const auto vb=weight_base+512*1024;r[20]=uint32_t(vb);r[21]=uint32_t(vb>>32);
        expected.resize(2*2048);for(unsigned t=0;t<2;++t)for(unsigned h=0;h<8;++h)std::fill_n(expected.begin()+t*2048+h*256,256,fbits(float((1u<<(4+t))-1)*(h/4+1)/float(32*(4+t))));before=weight_beats;weight_enabled=true;execute(r);endReader(before,128*5);expectedWords(1,8192,expected,.00003f);++late_cases;
        const float values[]={0.f,-0.f,1.f,-1.f,.5f,-2.f,2.f,.25f};const uint16_t halves[]={0,0x8000,0x3c00,0xbc00,0x3800,0xc000,0x4000,0x3400};input.resize(264);expected.resize(132);
        for(unsigned i=0;i<264;++i)input[i]=fbits(values[i%8]);for(unsigned i=0;i<264;i+=2)expected[i/2]=halves[i%8]|(uint32_t(halves[(i+1)%8])<<16);
        words(1,16384,input);r=command(12);r[2]=264u<<16|1;r[4]=view(1,16384);r[5]=view(0,97008);execute(r);expectedWords(0,97008,expected);++late_cases;
    }
};
int main(int argc,char **argv){Verilated::commandArgs(argc,argv);Sim s;
    require(s.bus.read(0)==0xb05a4200&&s.bus.read(4)==0x10002&&s.bus.read(8)==0x1c480857&&s.bus.read(12)==0x57553fb3&&s.bus.read(16)==2,"canonical device row ABI identity");
    for(bool stalled:{false,true}){s.stalls=stalled;for(unsigned region=0;region<2;++region){s.dma(false,region,0,unsigned(s.raw[region].size()),0xff0);s.dma(true,region,0,unsigned(s.raw[region].size()),0x1fff0);}}
    // Production leaf span checks still run after schema decoding, with no I/O.
    for(unsigned op:{0u,1u,2u,3u,4u,5u}){auto r=command(op);if(op==3)r[18]=0;else r[op==4?5:4]|=1;auto before=s.d.debug_scratch;auto ar=s.ar_count,aw=s.aw_count;s.execute(r,op==3?0x81:op>=4?0x11:1);require(before==s.d.debug_scratch&&ar==s.ar_count&&aw==s.aw_count,"bad child descriptor caused traffic");}
    for(unsigned op:{0u,2u,6u,7u,8u}){auto r=command(op);r[31]=1;auto before=s.d.debug_scratch;s.execute(r,0xa1);require(before==s.d.debug_scratch,"reserved record caused scratch access");}
    for(unsigned rows:{0u,17u,16385u,0xffffffffu}){auto r=command(3);r[11]=rows;auto before=s.d.debug_scratch;auto ar=s.weight_ar;s.execute(r,0xa3);require(before==s.d.debug_scratch&&ar==s.weight_ar,"invalid row count reached native services");}
    s.f32(1,0,512,1);s.f32(0,80000,512,2);auto r=command(0);r[2]=128u<<16|1;s.execute(r);s.expect(0,0,128,2/std::sqrt(1.f+1e-6f),1e-4f);s.verify();
    r=command(0);r[0]|=256;r[2]=128u<<16|1;r[6]=0;r[10]=fbits(1e-12f);s.execute(r);s.expect(0,0,128,1/std::sqrt(128.f),1e-5f);s.verify();
    s.f32(0,80000,512,1);r=command(1);s.execute(r);auto b=s.host(false,0,0);uint32_t v;std::memcpy(&v,b.data(),4);require(std::abs(floating(v)-std::sqrt(512.f))<1e-4f,"FWHT DC");for(unsigned i=4;i<2048;i+=4){auto x=i%16?b:s.host(false,0,i);if(i%16==0)b=x;std::memcpy(&v,b.data()+i%16,4);require((v&0x7fffffff)==0,"FWHT other coefficients");}s.adopt(0,0,2048);s.verify();
    r=command(2);r[2]=512u<<16|7u<<8|1;r[5]=view(3);r[10]=240;s.execute(r);for(unsigned block=240;block<256;++block){b=s.host(false,3,0,7,block);require(b[0]==0x08&&b[1]==0x20,"pack half scale");for(unsigned i=2;i<34;++i)require(b[i]==127,"pack codes");s.q8[2048+7*256+block]=b;}s.verify();
    // Router's shared raw services, all reached through the actual mailbox.
    r=command(6);s.f32(0,0,12,0);s.f32(0,256,4,1);s.f32(0,512,16,1);s.execute(r);s.expect(0,768,4,1);s.adopt(0,0,48);for(unsigned c=0;c<4;++c){uint32_t history[3];std::memcpy(history,s.raw[0].data()+c*12,12);require(history[0]==0&&history[1]==0&&history[2]==fbits(1),"CONV history order");}s.verify();
    r=command(7);s.f32(0,0,128,0);s.f32(0,512,128,0);s.f32(0,1024,16,0);s.f32(0,2048,1024,0);r[8]=view(0,6144);s.f32(0,8192,32,.5f);r[10]=15;s.execute(r);s.expect(0,6144,16,0);s.expect(0,2048,1024,0);s.verify();
    r=command(8);r[4]=view(1);r[6]=view(1,256);s.f32(1,0,4,2);s.f32(1,256,4,3);s.execute(r);s.expect(0,256,4,5);s.verify();
    s.lateCommands();
    s.resident();
    // A reader error retires through the real DMA drain; the explicit ACK then
    // admits an exact retry. Destination bytes already committed are retained.
    s.read_fault=int(s.read_index)+4;r=command(4);r[1]=s.tag++;r[3]=4112;r[18]=0xff0;s.bus.submit(r);s.bus.finish(r[1],0x12);s.read_fault=-1;s.adopt(0,0,4112);s.verify();++s.cases;s.dma(false,0,0,4112,0xff0);
    // CLEAR while physical AR or AW remains held. Control write response is
    // preserved, local completion disappears, and fresh SUBMIT is rejected
    // until the original accepted AXI request drains.
    for(bool store:{false,true}){r=command(store?5:4);r[1]=s.tag++;r[3]=16;s.hold_ar=!store;s.hold_aw=store;s.bus.submit(r);s.bus.wait([&]{return store?s.d.m_axi_awvalid:s.d.m_axi_arvalid;},"held physical address");
        require(s.bus.write(0x1c,4,15,0,4)==0,"AXIL clear");require(s.bus.write(0x1c,1)==2,"clear bypassed AXI quarantine");for(unsigned i=0;i<5;++i){s.tick();require(!s.d.host_req_ready,"clear admitted host during AXI drain");}
        s.hold_ar=s.hold_aw=false;s.bus.wait([&]{return s.bus.read(0x18)&1;},"clear quarantine drain");require(!(s.bus.read(0x18)&4),"canceled completion");s.adopt(store?1:0,0,16);s.verify();++s.cancellations;s.dma(false,0,0,16,0x3000);}
    std::printf("{\"status\":\"PASS\",\"cases\":%u,\"late_opcode_transactions\":%u,\"cancellations\":%u,\"command_dispatches\":%u,\"axi_lite_transactions\":%u,\"scratch_transactions\":%u,\"host_commands\":%llu,\"dma_AR\":%llu,\"dma_AW\":%llu,\"weight_AR\":%llu,\"weight_beats\":%llu,\"checked_bytes\":%llu,\"cycles\":%llu,\"actual_resident_arenas\":true}\n",s.cases,s.late_cases,s.cancellations,s.d.debug_commands,s.bus.transactions,s.d.debug_scratch,(unsigned long long)s.host_commands,(unsigned long long)s.ar_count,(unsigned long long)s.aw_count,(unsigned long long)s.weight_ar,(unsigned long long)s.weight_beats,(unsigned long long)s.checked_bytes,(unsigned long long)s.cycle);
}
