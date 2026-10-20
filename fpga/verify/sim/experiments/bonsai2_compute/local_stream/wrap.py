from pathlib import Path
import sys

source = Path(sys.argv[1]).read_text()
ports = source[source.index('    input wire clk'):source.index('\n);')]
ports += ''',
    output wire [1:0] physical_valid,
    output wire [33:0] physical_offset,
    output wire [255:0] physical_data,
    output wire [1:0] read_issue,write_issue
'''
body = '''
    bonsai2_memory #(.NATIVE_Q8(1),.LOCAL_STREAM(1)) dut(.*);
    assign physical_valid={dut.arenas.r_wr_valid_q,dut.arenas.query_wr_valid_q};
    assign physical_offset={dut.arenas.r_wr_addr_q,dut.arenas.r_wr_wave_q,4'd0,
                            dut.arenas.query_wr_addr_q,dut.arenas.query_wr_wave_q,4'd0};
    assign physical_data={dut.arenas.r_wr_data_q,dut.arenas.query_wr_data_q};
    assign read_issue={dut.arena_r_rd_req_valid&&dut.arena_r_rd_req_ready,
                       dut.arena_query_rd_req_valid&&dut.arena_query_rd_req_ready};
    assign write_issue={dut.arena_r_wr_valid&&dut.arena_r_wr_ready,
                        dut.arena_query_wr_valid&&dut.arena_query_wr_ready};
'''
Path(sys.argv[2]).write_text('`default_nettype none\nmodule bonsai2_local_stream_sim(\n' + ports + '\n);\n' + body + '\nendmodule\n`default_nettype wire\n')
