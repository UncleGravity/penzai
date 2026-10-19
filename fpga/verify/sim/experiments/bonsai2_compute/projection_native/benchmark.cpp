#define BONSAI2_NO_MAIN
#include "tb.cpp"

// Measure identical data/physical spans using one range command or M16
// commands. Both include actual done acknowledgement and return-to-ready;
// neither includes the fixture's intentional seven-cycle held-result test.
struct Bench:Native {
    struct Result{uint64_t cycles,reads,requests,commands;};
    Result measure(unsigned k,unsigned n,unsigned rows,bool stalled,bool grouped){
        const unsigned view=1,base=32768,stride=rows*4;
        stalls=stalled;setup(k,n,view,rows,base,stride);monitor.enabled=false;
        while(stalled&&cycle%143)tick();
        const uint64_t begin=cycle,reads=weight_reads,ars=weight_ar;uint64_t requests=0,responses=0,command_count=0;
        const unsigned command_rows=grouped?rows:16;
        for(unsigned first=0;first<rows;first+=command_rows){
            defaults();d.cfg_columns=k;d.cfg_tokens=n;d.cfg_source_region=view+2;
            d.cfg_parameters[1]=command_rows;d.cfg_destination_offset=base+first*4;
            d.cfg_output_stride=stride;d.cfg_external_address=weight_base+uint64_t(first/16)*(k/128*9)*64;
            monitor.begin(*this,k,n,view,command_rows);start(3);wait([&]{return d.done_valid;},"benchmark projection completion");
            require(d.done_status==0&&d.done_tag==active_tag&&weightIdle(),"benchmark status/tag/drain");
            const uint64_t expected=uint64_t(k/32)*((n+3)/4)*(command_rows/16);
            require(monitor.requests==expected&&monitor.responses==expected&&monitor.engine_responses==expected,"benchmark native transfer count");
            require(monitor.admitted.empty()&&monitor.physical.empty()&&monitor.returned.empty(),"benchmark retained native work");
            requests+=monitor.requests;responses+=monitor.responses;monitor.enabled=false;
            d.done_ready=1;tick();d.done_ready=0;active=false;wait([&]{return d.cfg_ready;} ,"benchmark return to ready");++command_count;++cases;
        }
        const uint64_t elapsed=cycle-begin,bytes=(weight_reads-reads)*16;
        require(bytes==uint64_t(k/128*9)*64*(rows/16),"benchmark exact complete weight image");
        checkOutput(k,n);verify();
        std::printf("{\"kind\":\"row_autonomy\",\"columns\":%u,\"rows\":%u,\"tokens\":%u,\"stalls\":%u,\"grouped\":%u,\"commands\":%llu,\"cycles\":%llu,\"weight_bytes\":%llu,\"weight_bursts\":%llu,\"native_requests\":%llu,\"native_responses\":%llu,\"exact_outputs\":%u}\n",k,rows,n,stalled,grouped,(unsigned long long)command_count,(unsigned long long)elapsed,(unsigned long long)bytes,(unsigned long long)(weight_ar-ars),(unsigned long long)requests,(unsigned long long)responses,rows*n);std::fflush(stdout);
        return {elapsed,bytes,requests,command_count};
    }
    void pair(unsigned k,unsigned n,unsigned rows,bool stalled){
        auto full=measure(k,n,rows,stalled,false),grouped=measure(k,n,rows,stalled,true);
        require(full.reads==grouped.reads&&full.requests==grouped.requests&&full.commands==rows/16&&grouped.commands==1,"paired work/traffic equality");
    }
};
int main(int argc,char**argv){Verilated::commandArgs(argc,argv);Bench s;
    for(bool stalled:{false,true}){
        for(unsigned rows:{512u,2048u})for(unsigned k:{2048u,6144u})for(unsigned n:{1u,8u})s.pair(k,n,rows,stalled);
        s.pair(2048,1,16384,stalled);
    }
    std::printf("{\"status\":\"PASS\",\"pairs\":18,\"exact_outputs\":%llu,\"checked_bytes\":%llu}\n",(unsigned long long)s.exact,(unsigned long long)s.checked_bytes);
}
