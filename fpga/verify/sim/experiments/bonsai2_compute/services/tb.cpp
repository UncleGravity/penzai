#include "Vbonsai2_services.h"
#include "Vbonsai2_services___024root.h"
#include "verilated.h"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// Real children, with their external memory/read interfaces controlled here.
// Observe start only to distinguish router rejection from child rejection.
struct Sim {
    Vbonsai2_services d;
    uint64_t cycles=0;
    unsigned rejected=0,starts=0,successful=0,stalled=0,cancelled=0;
    void require(bool ok,const char* why){if(!ok){std::fprintf(stderr,"FAIL cycle=%llu op=%u: %s\n",(unsigned long long)cycles,unsigned(d.cfg_op),why);std::exit(1);}}
    template<class T> static void zero(T& value){std::memset(&value,0,sizeof value);}
    void eval(){d.clk=0;d.eval();}
    void tick(){eval();d.clk=1;d.eval();++cycles;d.clk=0;d.eval();}
    unsigned startMask(){eval();return d.rootp->bonsai2_services__DOT__start;}
    void quiet(){eval();require(!d.mem_req_valid&&!d.read_cmd_valid&&!d.stream_cfg_valid&&!d.stream_wvalid&&!d.q8_rd_req_valid,"rejection/wait issued child traffic");}
    void config(unsigned op){
        d.cfg_valid=0;d.cfg_op=op;d.cfg_tag=0xabc00000u+cycles;d.cfg_tokens=1;d.cfg_columns=0;d.cfg_l2=0;d.cfg_epsilon=0;
        d.cfg_source_region=0;d.cfg_destination_region=0;d.cfg_aux_region=0;
        d.cfg_source_offset=0;d.cfg_destination_offset=0;d.cfg_aux_offset=0;d.cfg_output_stride=0;d.cfg_first_token=0;d.cfg_first_block=0;
        d.cfg_regions=0;zero(d.cfg_offsets);zero(d.cfg_parameters);zero(d.cfg_addresses);
        if(op==3)d.cfg_parameters[1]=16;
        if(op==9||op==11)d.cfg_columns=256;
        if(op==10)d.cfg_columns=2048;
        eval();
    }
    Sim(){
        d.rst_n=0;d.clear=0;d.done_ready=0;d.weight_valid=0;d.weight_last=0;d.weight_error=0;zero(d.weight_data);
        d.read_cmd_ready=1;d.read_valid=0;d.read_last=0;d.read_error=0;d.read_busy=0;d.read_done_valid=0;d.read_done_error=0;d.read_done_status=0;zero(d.read_data);
        d.host_req_valid=0;d.host_req_control=0;d.host_rsp_ready=0;zero(d.host_req_data);
        d.mem_req_ready=0;d.mem_rsp_valid=0;d.mem_rsp_tag=0;d.mem_rsp_status=0;zero(d.mem_rsp_data);
        d.stream_cfg_ready=1;d.stream_wready=1;d.stream_rvalid=0;d.stream_rlast=0;zero(d.stream_rdata);
        d.stream_done_valid=0;d.stream_done_tag=0;d.stream_done_status=0;d.stream_done_bytes=0;d.stream_busy=0;
        d.q8_rd_req_ready=0;d.q8_rd_rsp_valid=0;zero(d.q8_rd_rsp_data);
        config(0);tick();tick();d.rst_n=1;eval();
    }
    void clear(){
        d.clear=1;d.cfg_valid=0;tick();d.clear=0;
        for(unsigned i=0;i<4;++i)tick();
        require(!d.busy&&!d.done_valid,"CLEAR did not flush service");quiet();
    }
    void awaitReady(){
        for(unsigned i=0;i<32;++i){
            eval();if(d.cfg_ready)return;
            require(d.cfg_valid,"producer dropped valid before acceptance");
            require(startMask()==0&&!d.done_valid,"child started before acceptance");quiet();tick();
        }
        require(false,"service did not accept held descriptor");
    }
    void finishReject(){
        const auto tag=d.cfg_tag;d.cfg_valid=1;awaitReady();require(d.cfg_ready,"invalid descriptor not admitted while child ready");require(startMask()==0,"invalid descriptor started a child");quiet();tick();d.cfg_valid=0;
        for(unsigned i=0;i<4;++i){eval();require(d.done_valid&&d.done_tag==tag&&d.done_status==3,"held router rejection changed");require(!d.cfg_ready&&startMask()==0,"rejection released ownership early");quiet();tick();}
        d.done_ready=1;tick();d.done_ready=0;eval();require(!d.done_valid&&!d.busy,"rejection did not retire");++rejected;
    }
    void unknowns(){
        // In particular op21/22 alias reader owners5/6 through low opcode bits.
        d.read_cmd_ready=0;
        for(unsigned op=0;op<256;++op)if(!(op<=3||(op>=6&&op<=12))){config(op);finishReject();}
        d.read_cmd_ready=1;
    }
    void malformed(){
        for(unsigned op:{3u,6u,7u,8u,9u,10u,11u,12u}){
            if(op==3){for(unsigned rows:{0u,15u,17u,16385u,0xffffffffu}){config(op);d.cfg_parameters[1]=rows;finishReject();}continue;}
            // Embedding uses all eight parameter words for token IDs.
            if(op!=10){config(op);d.cfg_parameters[7]=1;finishReject();}
            config(op);d.cfg_addresses[7]=1;finishReject();
            config(op);d.cfg_first_block=1;finishReject();
            config(op);d.cfg_first_token=1;finishReject();
            config(op);d.cfg_l2=1;finishReject();
            config(op);d.cfg_epsilon=1;finishReject();
            config(op);d.cfg_output_stride=1;finishReject();
        }
        for(unsigned bit:{2u,31u}){config(6);d.cfg_parameters[0]=1u<<bit;finishReject();}
        config(6);d.cfg_parameters[2]=1u<<9;finishReject(); // Placed path source bit73.
        config(6);d.cfg_columns=2048;finishReject();
        config(7);d.cfg_parameters[0]=16;finishReject();
        config(8);d.cfg_parameters[0]=5;finishReject();
        config(9);d.cfg_columns=128;finishReject();
        config(10);d.cfg_columns=256;finishReject();
        config(11);d.cfg_columns=128;finishReject();
        config(12);d.cfg_parameters[0]=1;finishReject();
    }
    void selectedAvailability(){
        // Reader availability is a real external stall while the children idle.
        for(unsigned op:{10u,11u})for(bool invalid:{false,true}){
            config(op);if(invalid)d.cfg_addresses[7]=1;d.read_cmd_ready=0;d.cfg_valid=1;
            for(unsigned i=0;i<5;++i){eval();require(!d.cfg_ready&&startMask()==0&&!d.done_valid,"known command bypassed unavailable child");quiet();tick();}
            ++stalled;d.read_cmd_ready=1;awaitReady();require(d.cfg_ready,"selected child never became available");
            if(invalid)finishReject();
            else {require(startMask()==(1u<<(op-5)),"valid descriptor did not select reader child");tick();++starts;clear();}
        }
        // Other owners must not wait on unrelated reader readiness.
        d.read_cmd_ready=0;
        for(unsigned op:{0u,1u,2u,3u,6u,7u,8u,9u,12u}){config(op);d.cfg_valid=1;awaitReady();require(d.cfg_ready,"unrelated reader blocked selected child");require(startMask()==(1u<<(op<=3?0:op-5)),"valid owner decode");tick();++starts;clear();}
        d.read_cmd_ready=1;
    }
    void hostAndCancel(){
        config(6);d.cfg_parameters[7]=1;d.cfg_valid=1;d.host_req_valid=1;
        for(unsigned i=0;i<3;++i){eval();require(!d.cfg_ready&&startMask()==0,"host arbitration bypass");tick();}
        d.host_req_valid=0;awaitReady();require(d.cfg_ready,"host stall did not release");d.clear=1;tick();d.clear=0;d.cfg_valid=0;
        for(unsigned i=0;i<4;++i){tick();require(!d.done_valid,"CLEAR published pending rejection");quiet();}++cancelled;
        config(6);d.cfg_parameters[7]=1;d.cfg_valid=1;awaitReady();tick();d.cfg_valid=0;require(d.done_valid,"missing rejection before CLEAR");clear();++cancelled;
    }
    uint64_t convert(bool backpressure){
        config(12);d.cfg_columns=8;d.cfg_regions=4;d.cfg_valid=1;const auto tag=d.cfg_tag;const auto begin=cycles;awaitReady();require(d.cfg_ready&&startMask()==128,"convert admission");tick();d.cfg_valid=0;
        // After acceptance the producer may replace every descriptor field.
        config(6);d.cfg_parameters[7]=0xffffffff;d.cfg_regions=0xfff;d.cfg_tag=0xdeadcafe;
        const std::array<uint32_t,8> input={0x00000000,0x3f800000,0xbf800000,0x40000000,0x38000000,0x80000000,0x3f000000,0x40800000};
        const std::array<uint32_t,4> expected={0x3c000000,0x4000bc00,0x80000200,0x44003800};
        unsigned reads=0,writes=0;bool pending=false;unsigned response_age=0;
        for(unsigned guard=0;guard<200&&!d.done_valid;++guard){
            d.mem_req_ready=!pending&&(!backpressure||guard%3!=0);d.mem_rsp_valid=pending&&(!backpressure||response_age>=3);eval();
            const bool request=d.mem_req_valid&&d.mem_req_ready,response=d.mem_rsp_valid&&d.mem_rsp_ready;const auto control=d.mem_req_control;
            if(request){
                require(uint32_t(control)==tag,"raw request tag");const unsigned region=(control>>58)&3,offset=(control>>32)&0x1ffff;const bool write=(control>>60)&1;
                if(write){require(region==1&&offset==0&&writes==0&&reads==2,"convert write framing");for(unsigned i=0;i<4;++i)require(d.mem_req_data[i]==expected[i],"convert numeric result");for(unsigned i=4;i<9;++i)require(d.mem_req_data[i]==0,"convert write upper payload");++writes;}
                else {require(region==0&&offset==reads*16&&reads<2,"convert read framing");++reads;}
            }
            tick();
            if(response){pending=false;d.mem_rsp_valid=0;}
            if(request){pending=true;response_age=0;d.mem_rsp_tag=tag;d.mem_rsp_status=0;zero(d.mem_rsp_data);if(!((control>>60)&1))for(unsigned i=0;i<4;++i)d.mem_rsp_data[i]=input[(reads-1)*4+i];}
            if(pending)++response_age;
            require(!d.read_cmd_valid&&!d.stream_cfg_valid&&!d.q8_rd_req_valid,"convert used unrelated port");
        }
        eval();require(d.done_valid&&d.done_tag==tag&&d.done_status==0&&reads==2&&writes==1&&!pending,"convert completion");const auto elapsed=cycles-begin;
        for(unsigned i=0;i<4;++i){require(d.done_valid&&d.done_tag==tag&&d.done_status==0&&!d.cfg_ready,"held success changed");quiet();tick();}
        d.done_ready=1;tick();d.done_ready=0;d.mem_req_ready=0;d.mem_rsp_valid=0;eval();require(!d.busy,"success ownership release");++successful;return elapsed;
    }
};
int main(int argc,char**argv){
    Verilated::commandArgs(argc,argv);const bool baseline=argc>1&&std::strcmp(argv[1],"--baseline")==0;Sim s;
    s.unknowns();s.malformed();s.hostAndCancel();if(!baseline)s.selectedAvailability();
    const auto direct=s.convert(false),stalled=s.convert(true);
    std::printf("PASS services admission rejected=%u selected_starts=%u stalled=%u cancelled=%u successful=%u direct_cycles=%llu stalled_cycles=%llu cycles=%llu baseline=%s\n",s.rejected,s.starts,s.stalled,s.cancelled,s.successful,(unsigned long long)direct,(unsigned long long)stalled,(unsigned long long)s.cycles,baseline?"true":"false");
}
