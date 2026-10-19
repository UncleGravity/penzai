#define BONSAI2_NO_MAIN
#include "tb.cpp"

struct Range:Native {
    unsigned rejected=0,late_faults=0;
    void poisonOutput(){
        for(unsigned t=0;t<monitor.tokens;++t)for(unsigned row=0;row<active_rows;row+=4){
            Record value{};for(unsigned b=0;b<16;++b)value[b]=uint8_t(0x80+(row*7+t*13+b)%64);
            unsigned offset=output_base+t*output_stride+row*4;host(true,0,offset,0,0,value);
            std::copy_n(value.begin(),16,raw[0].begin()+offset);
        }
    }
    void partial(unsigned allowed_rows){
        unsigned committed=0;
        for(unsigned t=0;t<monitor.tokens;++t)for(unsigned row=0;row<allowed_rows;row+=4){
            unsigned offset=output_base+t*output_stride+row*4;auto value=host(false,0,offset,0,0);
            if(!std::equal(value.begin(),value.begin()+16,raw[0].begin()+offset)){
                for(unsigned lane=0;lane<4;++lane){uint32_t got;std::memcpy(&got,value.data()+lane*4,4);require(got==oracle(row+lane,t,columns),"late fault committed wrong row/value");++exact;}
                std::copy_n(value.begin(),16,raw[0].begin()+offset);++committed;
            }
        }
        // Some first-tile stores may still be canceled by clear. Any committed
        // packet must be the exact oracle value; all other scratch is canaried.
        verify();std::printf("{\"kind\":\"partial_prefix\",\"committed_packets\":%u}\n",committed);
    }
    void reject(uint32_t rows,unsigned tokens,unsigned base,unsigned stride,uint64_t address=0x5000){
        setup(2048,1,0);d.cfg_parameters[1]=rows;d.cfg_tokens=tokens;d.cfg_destination_offset=base;d.cfg_output_stride=stride;d.cfg_external_address=address;
        const auto ar=weight_ar,reads=weight_reads;start(3);finish(-1);monitor.enabled=false;
        require(weight_ar==ar&&weight_reads==reads&&monitor.requests==0&&monitor.engine_requests==0,"invalid range emitted traffic");verify();++rejected;
    }
    void lateFault(unsigned kind){
        stalls=true;setup(6144,3,1,48,256,256);poisonOutput();const unsigned beats=6144/128*9;
        if(kind==0){fault_port=2;fault_beat=beats+1;}
        else if(kind==1){weight_memory[beats*64]=0;weight_memory[beats*64+1]=0x7e;}
        else if(kind==2)weight_memory[beats*64+16]|=3;
        else {early_port=2;early_beat=beats+8;}
        monitor.error=true;start(3);finish((kind==0||kind==3)?-1:4);monitor.enabled=false;
        require(reader[0].index>beats,"fault did not reach second tile");fault_port=fault_beat=early_port=early_beat=-1;partial(16);++late_faults;
        std::printf("{\"kind\":\"late_tile_fault\",\"fault\":%u,\"status\":\"PASS\"}\n",kind);
        positive(2048,3,0,false,32,64,160);
    }
    void clearTransition(){
        stalls=false;setup(2048,4,0,48,256,256);poisonOutput();const unsigned beats=2048/128*9;start(3);
        wait([&]{for(auto&r:reader)if(r.index<beats)return false;return true;},"first tile DDR completion");
        hold_weight_ar=15;wait([&]{return d.m_axi_weight_arvalid!=0;},"second tile held AR");
        for(unsigned i=0;i<30;++i){tick();require(!d.done_valid&&!d.cfg_ready&&!d.host_req_ready,"tile transition lost owner");}
        d.clear=1;tick();d.clear=0;active=false;
        for(unsigned i=0;i<10;++i){tick();require(!d.cfg_ready&&!d.done_valid,"clear skipped held AXI quarantine");}
        hold_weight_ar=0;wait([&]{require(!d.done_valid,"canceled range completion");return bool(d.cfg_ready);},"range clear drained");
        monitor.enabled=false;require(weightIdle(),"range clear retained AXI");partial(16);++cancellations;
        std::printf("{\"kind\":\"clear_tile_transition\",\"status\":\"PASS\"}\n");positive(2048,8,1,true,32,64,160);
    }
};
int main(int argc,char**argv){Verilated::commandArgs(argc,argv);Range s;
    // Preserve M16 coverage in this exact new row ABI, including partial waves.
    for(unsigned k:{2048u,6144u})for(unsigned t:{1u,3u,4u,8u})s.positive(k,t,t%2,t==3,16);
    for(bool stalled:{false,true}){
        s.positive(2048,1,0,stalled,32,64,128);
        s.positive(6144,3,1,stalled,48,256,256);
        s.positive(2048,4,1,stalled,48,256,256);
        s.positive(6144,8,0,stalled,32,64,160);
    }
    s.positive(2048,1,1,false,16384,32768,64);
    s.positive(2048,8,0,true,2048,32768,8192);
    // Exact forty-bit endpoint, including all restarted port-major tile spans.
    s.weight_base=(uint64_t(1)<<40)-uint64_t(6144/128*9)*64*3;
    s.positive(6144,3,1,true,48,256,256);s.weight_base=0x5000;
    for(uint32_t rows:{0u,1u,15u,17u,16385u,16400u,0x1000010u})s.reject(rows,1,0,64);
    s.reject(32,2,0,64);s.reject(16384,2,0,65536);s.reject(2048,8,32784,8192);
    s.reject(16,8,131056,65536);s.reject(16,8,131056,131056);
    const uint64_t end=(uint64_t(1)<<40)-9216*3;
    s.reject(48,1,0,192,end+1);s.reject(48,1,0,192,end+16);
    s.reject(48,1,0,192,uint64_t(1)<<40);
    for(unsigned kind=0;kind<4;++kind)s.lateFault(kind);s.clearTransition();
    // Re-run the native lifetime/scale suite against the final row-capable RTL.
    for(bool response:{false,true})for(unsigned cancel_mode:{0u,1u,2u})s.held(response,cancel_mode);
    for(bool response:{false,true})s.memoryError(response);
    s.badScale(1,0);s.badScale(3,2);s.badScale(8,3);
    std::printf("{\"status\":\"PASS\",\"cases\":%u,\"rejects\":%u,\"late_faults\":%u,\"cancellations\":%u,\"exact_outputs\":%llu,\"checked_bytes\":%llu,\"actual_arena_and_AXI\":true}\n",s.cases,s.rejected,s.late_faults,s.cancellations,(unsigned long long)s.exact,(unsigned long long)s.checked_bytes);
}
