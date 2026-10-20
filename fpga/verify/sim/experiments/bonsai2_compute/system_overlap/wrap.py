from pathlib import Path
import sys
s=Path(sys.argv[1]).read_text();ports=s[s.index('    input wire clk'):s.index('\n);')]
ports+=',\n output wire [1:0] physical_valid,\n output wire [33:0] physical_offset,\n output wire [255:0] physical_data,\n output wire [3:0] gdn_state,\n output wire [2:0] gdn_phase,\n output wire [1:0] local_busy,\n output wire compute_schema,\n output wire [7:0] gdn_status,\n input wire check_canaries\n'
body='''
 bonsai2_system #(.LOCAL_STREAM(1)) dut(.*);
 assign physical_valid={dut.memory.arenas.r_wr_valid_q,dut.memory.arenas.query_wr_valid_q};
 assign physical_offset={dut.memory.arenas.r_wr_addr_q,dut.memory.arenas.r_wr_wave_q,4'd0,dut.memory.arenas.query_wr_addr_q,dut.memory.arenas.query_wr_wave_q,4'd0};
 assign physical_data={dut.memory.arenas.r_wr_data_q,dut.memory.arenas.query_wr_data_q};
 assign gdn_state=dut.compute.stream_gdn.gdn.state;
 assign gdn_phase=dut.compute.stream_gdn.gdn.phase;
 assign local_busy=dut.stream_busy;
 assign compute_schema=dut.compute.descriptor_ok;assign gdn_status=dut.compute.stream_gdn.gdn.done_status;
'''
canary=(Path(__file__).parent/'../gdn_service/integration/sim.sv').read_text();canary=canary[canary.index('    // Distinct nonzero physical canaries'):].replace('memory.arenas','dut.memory.arenas')
Path(sys.argv[2]).write_text('`default_nettype none\nmodule bonsai2_system_overlap_sim #(parameter ADDR_W=40)(\n'+ports+'\n);\n'+body+canary)
