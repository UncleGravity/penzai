#pragma once
// Shared test-only scratch transport and legacy RMS checks.
#include "Vbonsai2_norm.h"
#include <verilated.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void require(bool value, const char *what) {
    if (!value) { std::fprintf(stderr,"norm test: %s\n",what); std::abort(); }
}
static uint32_t bits(float x) { uint32_t r; std::memcpy(&r,&x,4); return r; }
static float value(uint32_t x) { float r; std::memcpy(&r,&x,4); return r; }

struct Bench {
    Vbonsai2_norm dut;
    std::array<std::vector<uint32_t>,2> memory={std::vector<uint32_t>(98304/4),std::vector<uint32_t>(65536/4)};
    uint64_t cycle=0, requests=0, writes=0, ready_cycle=0;
    uint32_t rng=0x7b190251, response_tag=0,active_tag=0;
    uint8_t response_status=0;
    std::array<uint32_t,9> response{};
    bool pending=false, held=false;
    uint64_t held_control=0;
    std::array<uint32_t,9> held_data{};
    unsigned fault=0;
    uint64_t fault_request=0;
    uint32_t random() { rng^=rng<<13; rng^=rng>>17; rng^=rng<<5; return rng; }
    void tick() {
        dut.clk=0;
        dut.mem_req_ready=!pending && (random()%4!=0);
        dut.mem_rsp_valid=pending && cycle>=ready_cycle;
        dut.mem_rsp_tag=response_tag; dut.mem_rsp_status=response_status;
        for(unsigned i=0;i<9;i++) dut.mem_rsp_data[i]=response[i];
        dut.eval();
        if(held && dut.rst_n && !dut.clear) {
            require(dut.mem_req_valid && dut.mem_req_control==held_control,"request changed under backpressure");
            for(unsigned i=0;i<9;i++) require(dut.mem_req_data[i]==held_data[i],"request payload changed under backpressure");
        }
        held=dut.mem_req_valid && !dut.mem_req_ready;
        held_control=dut.mem_req_control;
        for(unsigned i=0;i<9;i++) held_data[i]=dut.mem_req_data[i];
        const bool req=dut.mem_req_valid && dut.mem_req_ready;
        const bool rsp=dut.mem_rsp_valid && dut.mem_rsp_ready;
        const uint64_t control=dut.mem_req_control;
        std::array<uint32_t,9> data{};
        for(unsigned i=0;i<9;i++) data[i]=dut.mem_req_data[i];
        dut.clk=1; dut.eval();
        if(!dut.rst_n || dut.clear) { pending=false; held=false; }
        else {
            if(rsp) pending=false;
            if(req) {
                require(!pending,"more than one scratch request outstanding");
                requests++;
                const unsigned region=(control>>58)&3;
                const unsigned offset=(control>>32)&0x1ffff;
                const bool write=(control>>60)&1;
                require(region<2 && (control>>61)==0 && ((control>>49)&0x1ff)==0,"invalid generated operands");
                require(offset%16==0 && offset/4+4<=memory[region].size(),"invalid generated extent");
                response.fill(0); response_tag=uint32_t(control); response_status=0;
                require(response_tag==active_tag,"scratch request tag");
                for(unsigned i=4;i<9;i++) require(data[i]==0,"noncanonical payload padding");
                if(write) {
                    writes++;
                    for(unsigned i=0;i<4;i++) memory[region][offset/4+i]=data[i];
                } else {
                    for(unsigned i=0;i<9;i++) require(data[i]==0,"read request payload");
                    for(unsigned i=0;i<4;i++) response[i]=memory[region][offset/4+i];
                }
                if(requests==fault_request) {
                    if(fault==1) response_status=2;
                    if(fault==2) response_tag^=1;
                    if(fault==3) response[8]=1;
                    if(fault==4) response[0]=1; // Illegal nonzero write acknowledgement.
                }
                ready_cycle=cycle+1+random()%5; pending=true;
            }
        }
        cycle++;
    }
    void reset() {
        dut.cfg_valid=0; dut.done_ready=0; dut.clear=0; dut.rst_n=0;
        tick(); tick(); dut.rst_n=1; tick();
    }
    void configure(unsigned tokens=1,bool inplace=false) {
        dut.cfg_tag=0x45a91c23; dut.cfg_tokens=tokens; dut.cfg_epsilon=bits(1e-6f);
        dut.cfg_columns=2048;dut.cfg_l2=0;
        dut.cfg_source_region=1; dut.cfg_source_offset=0;
        dut.cfg_destination_region=inplace?1:0; dut.cfg_destination_offset=0;
        dut.cfg_gamma_region=0; dut.cfg_gamma_offset=65536;
    }
    void start() {
        require(dut.cfg_ready,"configuration not ready");
        active_tag=dut.cfg_tag;
        dut.cfg_valid=1; tick(); dut.cfg_valid=0;
    }
    unsigned finish() {
        for(unsigned i=0;i<1000000 && !dut.done_valid;i++) tick();
        require(dut.done_valid,"completion timeout");
        const unsigned status=dut.done_status;
        const uint64_t count=requests;
        for(unsigned i=0;i<11;i++) {
            tick(); require(dut.done_valid && dut.done_status==status && dut.done_tag==active_tag,"completion not held");
            require(requests==count && !dut.cfg_ready,"I/O while completion held");
        }
        dut.done_ready=1; tick(); dut.done_ready=0; tick();
        require(dut.cfg_ready && !dut.busy,"completion did not retire");
        return status;
    }
    void populate(unsigned tokens) {
        for(auto &region:memory) std::fill(region.begin(),region.end(),0x7fc051a7);
        for(unsigned t=0;t<tokens;t++) for(unsigned i=0;i<2048;i++) {
            const float f=float(int((i*37+t*71)%509)-254)/131.0f;
            memory[1][t*2048+i]=bits(f*float(t+1));
        }
        for(unsigned i=0;i<2048;i++) memory[0][65536/4+i]=bits(float((i*13)%127+1)/65.0f);
    }
    void good(unsigned tokens,bool inplace) {
        configure(tokens,inplace); populate(tokens);
        const auto before=memory;
        const uint64_t initial_requests=requests, initial_writes=writes;
        start(); require(finish()==0,"valid command failed");
        require(requests-initial_requests==2560*tokens,"source cache/read traffic count");
        require(writes-initial_writes==512*tokens,"output beat count");
        double max_abs=0,error_sum=0,reference_sum=0;
        const unsigned out=inplace?1:0;
        for(unsigned t=0;t<tokens;t++) {
            double sum=0;
            for(unsigned i=0;i<2048;i++) { const float x=value(before[1][t*2048+i]); sum+=float(x*x); }
            const float inv=1.0f/std::sqrt(float(sum/2048.0)+1e-6f);
            for(unsigned i=0;i<2048;i++) {
                const float expected=(value(before[1][t*2048+i])*inv)*value(before[0][65536/4+i]);
                const float actual=value(memory[out][t*2048+i]);
                require(std::isfinite(actual),"nonfinite valid output");
                const double error=double(actual)-expected;
                max_abs=std::max(max_abs,std::abs(error)); error_sum+=error*error; reference_sum+=double(expected)*expected;
            }
        }
        for(unsigned r=0;r<2;r++) for(unsigned i=0;i<memory[r].size();i++)
            if(r!=out || i>=tokens*2048) require(memory[r][i]==before[r][i],"out-of-span memory modification");
        const double relative=std::sqrt(error_sum/reference_sum);
        require(relative<0.0002 && max_abs<0.001,"RMS numerical error exceeded experimental bound");
        std::printf("norm tokens=%u inplace=%u max_abs=%.9g relative_rms=%.9g cycles=%llu\n",
            tokens,inplace,max_abs,relative,(unsigned long long)cycle);
    }
    void rejected(unsigned expected) {
        const auto before=memory; const uint64_t count=requests;
        start(); require(finish()==expected,"descriptor status");
        require(requests==count && memory==before,"invalid descriptor performed I/O");
    }
};
