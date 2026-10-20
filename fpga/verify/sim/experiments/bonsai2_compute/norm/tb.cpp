#include "fixture.h"

int main(int argc,char **argv) {
    Verilated::commandArgs(argc,argv);
    Bench b; b.reset();
    b.good(1,false);
    // The legacy specialization still ignores extended width/L2 inputs.
    const auto legacy_expected=b.memory;b.configure();b.populate(1);
    b.dut.cfg_columns=65535;b.dut.cfg_l2=1;b.start();
    require(!b.dut.mem_req_valid&&!b.dut.done_valid,"legacy CHECK fence");
    b.dut.cfg_columns=0;b.dut.cfg_l2=0;
    require(b.finish()==0&&b.memory==legacy_expected,"legacy width/L2 semantics changed");
    for(bool invalid:{false,true}){
        b.configure();if(invalid)b.dut.cfg_tokens=0;const auto requests=b.requests;b.start();
        b.dut.clear=1;b.tick();b.dut.clear=0;
        for(unsigned i=0;i<4;++i){b.tick();require(b.dut.cfg_ready&&!b.dut.done_valid&&b.requests==requests,"legacy CHECK cancellation");}
    }
    b.good(3,false); b.good(8,false); b.good(8,true);
    b.configure(); b.dut.cfg_tokens=0; b.rejected(3);
    b.configure(); b.dut.cfg_tokens=9; b.rejected(3);
    b.configure(); b.dut.cfg_epsilon=bits(-1.0f); b.rejected(3);
    b.configure(); b.dut.cfg_source_region=2; b.rejected(3);
    b.configure(); b.dut.cfg_source_offset=4; b.rejected(1);
    b.configure(); b.dut.cfg_source_offset=65536-16; b.rejected(2);
    b.configure(); b.dut.cfg_destination_offset=65536-16; b.rejected(3); // Overlaps gamma.
    b.configure(1,true); b.dut.cfg_destination_offset=16; b.rejected(3);
    b.configure(); b.dut.cfg_gamma_offset=0; b.rejected(3);
    for(unsigned fault=1;fault<=3;fault++) {
        b.configure(); b.populate(1); b.fault=fault; b.fault_request=b.requests+3;
        b.start(); require(b.finish()==5,"scratch fault not rejected");
    }
    // First write is after1024 reduction reads and two apply reads.
    b.configure(); b.populate(1); b.fault=4; b.fault_request=b.requests+1027;
    b.start(); require(b.finish()==5,"nonzero write acknowledgement not rejected");
    b.fault=0;
    b.configure(); b.populate(1); b.memory[1][1500]=0x7f800000;
    b.start(); require(b.finish()==6,"nonfinite source not rejected by reducer");
    b.configure(); b.populate(1); b.memory[1][1500]=1;
    b.start(); require(b.finish()==6,"subnormal source not rejected by reducer");
    b.configure(); b.populate(1); b.memory[0][65536/4]=0x7fc00000;
    b.start(); require(b.finish()==4,"nonfinite gamma not rejected");
    b.configure(); b.populate(1); b.start();
    while(!b.pending) b.tick();
    b.dut.clear=1; b.tick(); b.dut.clear=0; b.tick();
    require(b.dut.cfg_ready && !b.dut.done_valid && !b.pending,"clear did not cancel pending response");
    b.good(1,false);
    std::puts("norm PASS: arithmetic, token bounds, aliasing, backpressure, faults, clear and recovery");
}
