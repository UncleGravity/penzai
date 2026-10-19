#include "../system/fixture.h"
#include "../gdn/oracle.h"

// Actual arena/registered-adapter composition. The host only initializes and
// checks data; every result below is computed by the selected RTL service.
struct Services:Sim {
    uint64_t numeric_values=0;
    template<class T>void setField(T &target,unsigned shift,unsigned width,uint32_t value){
        for(unsigned b=0;b<width;++b){const unsigned bit=shift+b;target[bit/32]=(target[bit/32]&~(1u<<(bit%32)))|(((value>>b)&1u)<<(bit%32));}
    }
    void view(unsigned role,unsigned region,unsigned offset){d.cfg_regions=(d.cfg_regions&~(3u<<(2*role)))|(region<<(2*role));setField(d.cfg_offsets,role*17,17,offset);}
    void extra(unsigned columns=0,unsigned subop=0){defaults();d.cfg_columns=columns;d.cfg_epsilon=0;d.cfg_output_stride=0;d.cfg_external_address=0;d.cfg_byte_count=0;d.cfg_parameters[0]=subop;d.cfg_parameters[1]=0;}
    void bytes(unsigned region,unsigned offset,const std::vector<uint8_t>&payload){
        require(payload.size()%16==0,"fixture beat size");
        for(unsigned i=0;i<payload.size();i+=16){Record r{};std::copy_n(payload.begin()+i,16,r.begin());host(true,region,offset+i,0,0,r);}
        std::copy(payload.begin(),payload.end(),raw[region].begin()+offset);
    }
    void words(unsigned region,unsigned offset,const std::vector<uint32_t>&payload){std::vector<uint8_t> b(payload.size()*4);for(unsigned i=0;i<payload.size();++i)for(unsigned j=0;j<4;++j)b[i*4+j]=uint8_t(payload[i]>>(j*8));bytes(region,offset,b);}
    void expectWords(unsigned region,unsigned offset,const std::vector<uint32_t>&expected,double tolerance=0){
        for(unsigned i=0;i<expected.size();i+=4){auto r=host(false,region,offset+i*4,0,0);
            for(unsigned lane=0;lane<4;++lane){uint32_t actual=0;for(unsigned j=0;j<4;++j)actual|=uint32_t(r[lane*4+j])<<(j*8);
                if(tolerance==0)require(actual==expected[i+lane],"service exact arithmetic");
                else require(std::isfinite(gdn_test::value(actual))&&std::abs(double(gdn_test::value(actual))-gdn_test::value(expected[i+lane]))<tolerance,"service approximation bound");++numeric_values;}
            std::copy_n(r.begin(),16,raw[region].begin()+offset+i*4);
        }
    }
    void noAxi(uint64_t before){require(before==weight_ar+ar_count+aw_count,"scratch arithmetic issued DDR command");}
    uint64_t axi()const{return weight_ar+ar_count+aw_count;}
    void conv(unsigned channels=32){
        std::vector<uint32_t> history(channels*3),current(channels),kernel(channels*4),out(channels),next(history.size());
        for(unsigned c=0;c<channels;++c){current[c]=bits(float(c+1)/16);out[c]=0;for(unsigned t=0;t<4;++t){kernel[c*4+t]=bits(float(t+1)/8);uint32_t x=t==3?current[c]:(history[c*3+t]=bits(float(int(c)-int(t))/32));out[c]=gdn_test::add(out[c],gdn_test::multiply(x,kernel[c*4+t]));}next[c*3]=history[c*3+1];next[c*3+1]=history[c*3+2];next[c*3+2]=current[c];}
        words(0,0,history);words(0,4096,current);words(1,0,kernel);
        extra(channels,0);view(0,0,0);view(1,0,4096);view(2,1,0);view(4,0,4096);auto before=axi();start(6);finish();noAxi(before);
        expectWords(0,0,next);expectWords(0,4096,out);verify();
    }
    void gemv(){
        std::vector<uint32_t> input(2048),weight(8192),out(4);
        for(unsigned k=0;k<2048;++k){input[k]=bits(float(int(k%11)-5)/128);for(unsigned r=0;r<4;++r){weight[k*4+r]=bits(float(int((k+r)%7)-3)/64);out[r]=gdn_test::add(out[r],gdn_test::multiply(input[k],weight[k*4+r]));}}
        words(0,0,input);words(1,0,weight);extra(0,1);view(0,0,0);view(1,1,0);view(4,0,8192);auto before=axi();start(6);finish();noAxi(before);expectWords(0,8192,out);verify();
    }
    void gates(){
        std::vector<uint32_t> alpha(16),beta(16),bias(16),a(16),decay(16),beta_out(16);
        for(unsigned h=0;h<16;++h){float x=float(int(h)-8)/4,b=float(int(h)-7)/8,z=.125f,aa=-.5f;alpha[h]=bits(x);beta[h]=bits(b);bias[h]=bits(z);a[h]=bits(aa);decay[h]=bits(std::exp(aa*std::log1p(std::exp(x+z))));beta_out[h]=bits(1.f/(1.f+std::exp(-b)));}
        words(0,0,alpha);words(0,64,beta);words(0,128,bias);words(0,192,a);
        extra(0,2);for(unsigned r=0;r<4;++r)view(r,0,r*64);view(4,1,0);view(5,1,64);auto before=axi();start(6);finish();noAxi(before);
        expectWords(1,0,decay,3e-5);expectWords(1,64,beta_out,3e-5);verify();
    }
    static uint16_t half(uint32_t x){
        const uint16_t sign=uint16_t(x>>16)&0x8000;const int e=int((x>>23)&255)-127;uint32_t m=x&0x7fffff;
        if(e<-24)return sign;
        if(e<-14){m|=0x800000;const unsigned shift=unsigned(-e-1);uint32_t base=m>>shift,rem=m&((1u<<shift)-1),mid=1u<<(shift-1);return sign|uint16_t(base+(rem>mid||(rem==mid&&(base&1))));}
        uint32_t base=uint32_t(e+15)*1024+(m>>13),rem=m&8191;return sign|uint16_t(base+(rem>4096||(rem==4096&&(base&1))));
    }
    static uint32_t unhalf(uint16_t h){
        if((h&0x7fff)==0)return uint32_t(h&0x8000)<<16;
        return bits(std::ldexp(float((h&1023)+((h&0x7c00)?1024:0)),(h&0x7c00)?int((h>>10)&31)-25:-24)*(h&0x8000?-1.f:1.f));
    }
    void gdn(unsigned head,bool initialize=true){
        std::vector<uint32_t> q(128,bits(.0625f)),k(128,bits(.0625f)),v(8),out(8);
        for(unsigned r=0;r<8;++r)v[r]=bits(float(r+1)/4);
        words(0,16384,q);words(0,16896,k);words(0,17408,v);
        if(initialize)bytes(0,18432,std::vector<uint8_t>(2048));
        uint32_t decay=0,beta=0;std::memcpy(&decay,raw[1].data()+head*4,4);std::memcpy(&beta,raw[1].data()+64+head*4,4);
        std::vector<uint8_t> expected(2048);
        for(unsigned r=0;r<8;++r){gdn_test::Words qq{},kk{},ss{};for(unsigned key=0;key<128;++key){qq[key]=q[key];kk[key]=k[key];unsigned offset=18432+r*256+key*2;ss[key]=unhalf(uint16_t(raw[0][offset])|(uint16_t(raw[0][offset+1])<<8));}
            out[r]=gdn_test::row(ss,qq,kk,v[r],decay,beta,0x3db504f3);
            for(unsigned key=0;key<128;++key){const uint16_t h=half(ss[key]);expected[r*256+key*2]=uint8_t(h);expected[r*256+key*2+1]=uint8_t(h>>8);}}
        extra(0,head);view(0,0,16384);view(1,0,16896);view(2,0,17408);view(3,0,18432);view(4,0,17440);view(5,1,0);
        auto before=axi();start(7);finish();noAxi(before);
        for(unsigned i=0;i<2048;i+=16){auto data=host(false,0,18432+i,0,0);require(std::equal(data.begin(),data.begin()+16,expected.begin()+i),"packed state exact after scratch-gate GDN");}
        std::copy(expected.begin(),expected.end(),raw[0].begin()+18432);expectWords(0,17440,out);verify();
    }
    void element(unsigned op){
        constexpr unsigned count=128;std::vector<uint32_t>a(count),b(count),out(count);
        for(unsigned i=0;i<count;++i){float x=float(int(i)-64)/16,y=float(int(i%13)-6)/8;a[i]=bits(x);b[i]=bits(y);out[i]=op==0?gdn_test::add(a[i],b[i]):op==1?gdn_test::multiply(a[i],b[i]):bits(op==2?x/(1+std::exp(-x)):op==3?x*y/(1+std::exp(-x)):y/(1+std::exp(-x)));}
        words(0,32768,a);words(1,4096,b);extra(count,op);view(0,0,32768);view(1,0,32768);if(op!=2)view(2,1,4096);
        auto before=axi();start(8);finish();noAxi(before);expectWords(0,32768,out,op<2?0:.0003);verify();
    }
    void rejected(unsigned op,unsigned status){auto before=axi();auto snapshot=raw;start(op);finish(status);noAxi(before);require(snapshot==raw,"fixture changed on reject");verify();}
    void cancelledGdn(unsigned age,bool reset){
        extra(0,0);view(0,0,16384);view(1,0,16896);view(2,0,17408);view(3,0,18432);view(4,0,17440);view(5,1,0);start(7);
        for(unsigned i=0;i<age;++i)tick();require(!d.done_valid,"cancel after completion");
        if(reset)d.rst_n=0;else d.clear=1;tick();d.rst_n=1;d.clear=0;active=false;
        wait([&]{return d.cfg_ready;},"service cancel release");for(unsigned i=0;i<30;++i){tick();require(!d.done_valid,"stale service completion");}
        ++cancellations;verify();gdn(15,false);
    }
};
int main(int argc,char**argv){
    Verilated::commandArgs(argc,argv);Services s;
    for(bool stalled:{false,true}){s.stalls=stalled;s.conv();s.gemv();s.gates();for(unsigned head:{0u,3u,4u,15u})s.gdn(head,head==0);for(unsigned op=0;op<5;++op)s.element(op);
        // Switch between all three ownership classes and exercise held host replies.
        s.transfer(true,0,4112);s.transfer(false,0,4112);s.projection(2048,1,0);s.gates();s.gdn(7);}
    for(unsigned op:{6u,7u,8u}){
        s.extra(0);s.d.cfg_parameters[7]=1;s.rejected(op,3);
        s.extra(0);s.d.cfg_external_address=16;s.rejected(op,3);
        s.extra(0);s.d.cfg_first_block=1;s.rejected(op,3);
    }
    s.extra(0,16);s.rejected(7,3);s.extra(0,0);s.view(0,0,16384);s.view(1,0,16896);s.view(2,0,17408);s.view(3,0,18432);s.view(4,0,17440);s.view(5,1,65520);s.rejected(7,2);
    s.extra(0,0);s.view(0,0,16384);s.view(1,0,16896);s.view(2,0,17408);s.view(3,0,18432);s.view(4,0,17440);s.view(5,0,18432);s.rejected(7,3);
    // Invalid selected gates fail before any state/output publication; neighboring
    // heads are deliberately valid to verify the selected lane, not the whole beat.
    for(unsigned head:{0u,3u,4u,15u})for(unsigned plane=0;plane<2;++plane){
        s.gates();std::vector<uint32_t> gate(16);for(unsigned i=0;i<16;++i)std::memcpy(&gate[i],s.raw[1].data()+plane*64+i*4,4);gate[head]=0x7fc00001;s.words(1,plane*64,gate);
        s.extra(0,head);s.view(0,0,16384);s.view(1,0,16896);s.view(2,0,17408);s.view(3,0,18432);s.view(4,0,17440);s.view(5,1,0);s.rejected(7,4);
    }
    s.gates();for(unsigned age:{1u,20u,1000u})for(bool reset:{false,true})s.cancelledGdn(age,reset);
    std::printf("PASS shared services cases=%u cancellations=%u values=%llu cycles=%llu host_commands=%llu checked_bytes=%llu one_compute_one_memory_one_dma=true\n",s.cases,s.cancellations,(unsigned long long)s.numeric_values,(unsigned long long)s.cycle,(unsigned long long)s.host_commands,(unsigned long long)s.checked_bytes);
}
