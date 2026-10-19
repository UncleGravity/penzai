#include "../system/fixture.h"
#include "../gdn/oracle.h"
#include "../../../../../../host/llama/bonsai2_rope.h"

// Real shared arenas and real AXI readers. The DDR model serves only input
// bytes; arithmetic and all destination writes are performed by the RTL.
struct Extended:Sim {
    uint64_t numeric_values=0,quarantine_cycles=0;
    void view(unsigned role,unsigned region,unsigned offset){
        d.cfg_regions=(d.cfg_regions&~(3u<<(role*2)))|(region<<(role*2));
        for(unsigned i=0;i<17;++i){unsigned b=role*17+i;d.cfg_offsets[b/32]=(d.cfg_offsets[b/32]&~(1u<<(b%32)))|(((offset>>i)&1u)<<(b%32));}
    }
    void extra(unsigned width,unsigned tokens=1){defaults();d.cfg_columns=width;d.cfg_tokens=tokens;d.cfg_epsilon=0;d.cfg_output_stride=0;d.cfg_external_address=0;d.cfg_byte_count=0;d.cfg_parameters[1]=0;}
    void address(unsigned role,uint64_t x){d.cfg_addresses[role*2]=uint32_t(x);d.cfg_addresses[role*2+1]=uint32_t(x>>32);}
    void words(unsigned region,unsigned offset,const std::vector<uint32_t>&data){
        require(data.size()%4==0,"whole fixture beat");for(unsigned i=0;i<data.size();i+=4){Record r{};std::memcpy(r.data(),data.data()+i,16);host(true,region,offset+i*4,0,0,r);std::copy_n(r.begin(),16,raw[region].begin()+offset+i*4);}
    }
    void expect(unsigned region,unsigned offset,const std::vector<uint32_t>&data,double tolerance=0){
        for(unsigned i=0;i<data.size();i+=4){auto r=host(false,region,offset+i*4,0,0);for(unsigned lane=0;lane<4;++lane){uint32_t actual;std::memcpy(&actual,r.data()+lane*4,4);
            if(tolerance==0)require(actual==data[i+lane],"exact service result");else require(std::isfinite(gdn_test::value(actual))&&std::abs(double(gdn_test::value(actual))-gdn_test::value(data[i+lane]))<=tolerance,"bounded service result");++numeric_values;}
            std::copy_n(r.begin(),16,raw[region].begin()+offset+i*4);}
    }
    uint64_t axi()const{return weight_ar+ar_count+aw_count;}
    void rope(unsigned tokens,unsigned heads,unsigned position,bool inplace){
        std::vector<uint32_t> input(tokens*heads*256),expected;std::vector<float> coeff(tokens*64);require(penzai::experimental::bonsai2_rope::coefficients(position,tokens,coeff.data(),coeff.size()),"RoPE coefficients");
        for(unsigned i=0;i<input.size();++i)input[i]=bits(float(int((i*53)%1025)-512)/128);expected=input;
        std::vector<uint32_t> c(coeff.size());std::memcpy(c.data(),coeff.data(),c.size()*4);
        for(unsigned t=0;t<tokens;++t)for(unsigned h=0;h<heads;++h)for(unsigned j=0;j<32;++j){unsigned i=(t*heads+h)*256+j;expected[i]=gdn_test::add(gdn_test::multiply(input[i],c[t*64+j*2]),gdn_test::multiply(input[i+32],c[t*64+j*2+1])^0x80000000u);expected[i+32]=gdn_test::add(gdn_test::multiply(input[i],c[t*64+j*2+1]),gdn_test::multiply(input[i+32],c[t*64+j*2]));}
        words(1,0,input);words(0,80000,c);extra(256,tokens);view(0,1,0);view(1,inplace?1:0,0);view(2,0,80000);d.cfg_parameters[0]=heads;d.cfg_parameters[1]=position;auto before=axi();start(9);finish();require(before==axi(),"RoPE emitted DDR");expect(inplace?1:0,0,expected);verify();
    }
    static uint16_t half(uint32_t x){
        const uint16_t sign=uint16_t(x>>16)&0x8000;int e=int((x>>23)&255)-127;uint32_t m=x&0x7fffff;
        if(e<-25)return sign;
        if(e<-14){m|=0x800000;unsigned shift=unsigned(-e-1);uint32_t base=m>>shift,rem=m&((1u<<shift)-1),mid=1u<<(shift-1);return sign|uint16_t(base+(rem>mid||(rem==mid&&(base&1))));}
        uint32_t base=uint32_t(e+15)*1024+(m>>13),rem=m&8191;return sign|uint16_t(base+(rem>4096||(rem==4096&&(base&1))));
    }
    void convert(unsigned count,bool inplace){
        std::vector<uint32_t> input(count);const uint32_t special[]={0,0x80000000,0x33800000,0x387fc000,0x38800000,0x3f801000,0x3f803000,0xc77fe000};
        for(unsigned i=0;i<count;++i)input[i]=i<8?special[i]:bits(float(int(i%113)-56)/64);words(1,0,input);
        std::vector<uint32_t> packed(count/2);for(unsigned i=0;i<count;i+=2)packed[i/2]=uint32_t(half(input[i]))|(uint32_t(half(input[i+1]))<<16);
        extra(count);view(0,1,0);view(1,inplace?1:0,0);auto before=axi();start(12);finish();require(before==axi(),"conversion emitted DDR");expect(inplace?1:0,0,packed);verify();
    }
    void embeddingSetup(unsigned tokens){
        require(weightIdle(),"replace live external image");random_weight_reads=true;weight_base=0x100000;weight_memory.assign(143032320,0);for(auto&r:reader)r.index=0;
        const unsigned ids[]={0,1,15,16,17,31,32,248319};
        for(unsigned t=0;t<tokens;++t){unsigned id=ids[t],tile=id/16,lane=id%16;for(unsigned b=0;b<144;++b){unsigned at=(tile*4+lane/4)*2304+b*16+(lane%4)*4;uint32_t x=b%9==0?0x3c003c00u:(id%3==0?0u:id%3==1?0x55555555u:0xaaaaaaaau);std::memcpy(weight_memory.data()+at,&x,4);}}
        extra(2048,tokens);view(1,1,0);address(0,weight_base);for(unsigned t=0;t<tokens;++t)d.cfg_parameters[t]=ids[t];
    }
    void embedding(unsigned tokens){
        embeddingSetup(tokens);std::vector<uint32_t> expected(tokens*2048);for(unsigned t=0;t<tokens;++t)std::fill_n(expected.begin()+t*2048,2048,bits(float(int(d.cfg_parameters[t]%3)-1)));
        auto before=weight_reads,other=ar_count+aw_count;start(10);finish();require(weight_reads-before==144*tokens&&other==ar_count+aw_count,"embedding exact shared-reader traffic");expect(1,0,expected);verify();
    }
    void attentionSetup(unsigned tokens,unsigned history,bool inplace){
        require(weightIdle(),"replace live KV image");random_weight_reads=true;weight_base=0x3ff0;weight_memory.assign(2*512*1024,0);for(auto&r:reader)r.index=0;
        for(unsigned p=0;p<history+tokens;++p)for(unsigned h=0;h<2;++h)for(unsigned k=0;k<256;++k){uint16_t x=half(bits(float(p+h+1)/32));unsigned at=512*1024+p*1024+(h*256+k)*2;weight_memory[at]=uint8_t(x);weight_memory[at+1]=uint8_t(x>>8);}
        words(1,0,std::vector<uint32_t>(tokens*2048));extra(256,tokens);d.cfg_parameters[0]=history;view(0,1,0);view(1,inplace?1:0,0);address(0,weight_base);address(1,weight_base+512*1024);
    }
    void attention(unsigned tokens,unsigned history,bool inplace){
        attentionSetup(tokens,history,inplace);std::vector<uint32_t> expected(tokens*2048);for(unsigned t=0;t<tokens;++t)for(unsigned h=0;h<8;++h)std::fill_n(expected.begin()+t*2048+h*256,256,bits((float(history+t)/2+float(h/4+1))/32));
        auto before=weight_reads,other=ar_count+aw_count;start(11);finish();require(weight_reads-before==128*(history+tokens)&&other==ar_count+aw_count,"attention exact shared-reader traffic");expect(inplace?1:0,0,expected,.00003);verify();
    }
    void reject(unsigned op){auto before=axi();start(op);finish(-1);require(before==axi(),"rejected command issued DDR");verify();}
    void cancelledReader(unsigned op,bool held_ar){
        if(op==10)embeddingSetup(1);else attentionSetup(1,3,false);
        if(held_ar)hold_weight_ar=1;else hold_weight_r=1;start(op);
        wait([&]{return held_ar?bool(d.m_axi_weight_arvalid&1):reader[0].active;},"shared reader held operation");
        d.clear=1;tick();d.clear=0;d.cfg_valid=1;d.host_req_valid=1;d.host_req_control=0;std::fill_n(d.host_req_data.data(),9,0u);
        for(unsigned i=0;i<15;++i){tick();require(!d.cfg_ready&&!d.host_req_ready&&!d.done_valid,"reader clear admitted before physical drain");++quarantine_cycles;}
        d.cfg_valid=0;d.host_req_valid=0;hold_weight_ar=hold_weight_r=0;active=false;
        wait([&]{require(!d.done_valid,"canceled reader completion");return d.cfg_ready;},"shared reader cancel drained");require(weightIdle(),"cancel retained AXI ownership");++cancellations;verify();projection(2048,1,0);
    }
};
int main(int argc,char**argv){
    Verilated::commandArgs(argc,argv);Extended s;
    for(bool stalled:{false,true}){s.stalls=stalled;s.rope(1,2,511,false);s.rope(8,8,504,true);s.convert(8,false);s.convert(16384,true);s.embedding(8);s.attention(1,3,false);s.attention(8,9,true);s.projection(2048,1,0);s.transfer(false,0,4112);}
    for(unsigned op:{9u,10u,11u,12u}){s.extra(256);s.d.cfg_first_block=1;s.reject(op);s.extra(256);s.d.cfg_addresses[7]=1;s.reject(op);}
    s.embeddingSetup(1);s.d.cfg_parameters[0]=248320;s.reject(10);s.embeddingSetup(1);s.address(0,(uint64_t(1)<<40)-16);s.reject(10);
    s.attentionSetup(8,9,false);s.d.cfg_parameters[0]=505;s.reject(11);s.attentionSetup(1,3,false);s.address(1,0);s.reject(11);
    // A first-response failure occurs before any destination publication. The
    // next projection must own all four physical reader ports afresh.
    for(unsigned op:{10u,11u})for(bool malformed:{false,true}){
        if(op==10)s.embeddingSetup(1);else s.attentionSetup(1,3,false);
        if(malformed){s.early_port=0;s.early_beat=1;}else{s.fault_port=0;s.fault_beat=0;}
        // A one-beat embedding request naturally has RLAST; use a response
        // error for both embedding paths, while attention tests early RLAST.
        if(op==10&&malformed){s.early_port=s.early_beat=-1;s.fault_port=0;s.fault_beat=0;}
        s.start(op);s.finish(-1);s.fault_port=s.fault_beat=s.early_port=s.early_beat=-1;s.verify();s.projection(2048,1,0);
    }
    for(unsigned op:{10u,11u})for(bool held_ar:{false,true})s.cancelledReader(op,held_ar);
    std::printf("PASS extended shared services cases=%u cancellations=%u values=%llu cycles=%llu host_commands=%llu checked_bytes=%llu quarantine_cycles=%llu one_reader=true\n",s.cases,s.cancellations,(unsigned long long)s.numeric_values,(unsigned long long)s.cycle,(unsigned long long)s.host_commands,(unsigned long long)s.checked_bytes,(unsigned long long)s.quarantine_cycles);
}
