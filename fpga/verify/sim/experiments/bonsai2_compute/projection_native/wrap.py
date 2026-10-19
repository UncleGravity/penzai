#!/usr/bin/env python3
"""Insert a test-only native handshake shim at the frozen real system memory.

The generated top is the original system text with only its name, diagnostic
ports and memory-side native connections changed. Compute, memory and arenas
remain the actual production modules. No arithmetic or response is modeled.
"""
from pathlib import Path
import re,sys
source,output=map(Path,sys.argv[1:]); text=source.read_text()
assert text.count('module bonsai2_system #')==1
text=text.replace('module bonsai2_system #','module bonsai2_projection_native_sim #',1)
ports='''
    input wire test_hold_request,test_hold_response,
    input wire [3:0] test_bad_scale_lanes,
    output wire test_request_valid,test_request_ready,test_request_wave,
    output wire [8:0] test_request_addr,
    output wire test_response_valid,test_response_ready,
    output wire [1087:0] test_response_data,
    output wire test_physical_request,test_physical_response,
    output wire test_engine_request,test_engine_request_ready,test_engine_wave,
    output wire [8:0] test_engine_addr,
    output wire test_engine_response,test_engine_response_ready,
    output wire [1087:0] test_engine_data,
    output wire test_failed,
'''
text=text.replace('    input wire clk,rst_n,clear,',ports+'    input wire clk,rst_n,clear,',1)
match=re.search(r'    bonsai2_memory\b.*?\);',text,re.S)
assert match,'memory instance missing'
inst=match.group()
changes={
 'q8_rd_req_valid':'native_q8_req_valid && !test_hold_request',
 'q8_rd_req_ready':'test_memory_req_ready',
 'q8_rd_rsp_valid':'test_memory_rsp_valid',
 'q8_rd_rsp_ready':'native_q8_rsp_ready && !test_hold_response',
 'q8_rd_rsp_data':'test_memory_rsp_data',
}
for port,expr in changes.items():
 inst,n=re.subn(r'\.'+port+r'\([^)]*\)',f'.{port}({expr})',inst)
 assert n==1,(port,n)
shim='''
    wire test_memory_req_ready,test_memory_rsp_valid;
    wire [1087:0] test_memory_rsp_data;
    assign native_q8_req_ready=test_memory_req_ready && !test_hold_request;
    assign native_q8_rsp_valid=test_memory_rsp_valid && !test_hold_response;
    genvar test_lane;
    generate for(test_lane=0;test_lane<4;test_lane=test_lane+1)begin:test_fault
        assign native_q8_rsp_data[test_lane*272+:272]=
            test_bad_scale_lanes[test_lane]?{test_memory_rsp_data[test_lane*272+16+:256],16'h7e00}:
            test_memory_rsp_data[test_lane*272+:272];
    end endgenerate
    assign test_request_valid=native_q8_req_valid;
    assign test_request_ready=native_q8_req_ready;
    assign test_request_wave=native_q8_req_wave;
    assign test_request_addr=native_q8_req_addr;
    assign test_response_valid=test_memory_rsp_valid;
    assign test_response_ready=native_q8_rsp_ready && !test_hold_response;
    assign test_response_data=test_memory_rsp_data;
    assign test_physical_request=native_q8_req_valid && !test_hold_request && test_memory_req_ready;
    assign test_physical_response=test_memory_rsp_valid && test_response_ready;
    assign test_engine_request=compute.core.projection.u_engine.act_req_valid;
    assign test_engine_request_ready=compute.core.projection.u_engine.act_req_ready;
    assign test_engine_wave=compute.core.projection.u_engine.act_req_wave;
    assign test_engine_addr=compute.core.projection.u_engine.act_req_addr;
    assign test_engine_response=compute.core.projection.u_engine.act_rsp_valid;
    assign test_engine_response_ready=compute.core.projection.u_engine.act_rsp_ready;
    assign test_engine_data=compute.core.projection.u_engine.act_rsp_data;
    assign test_failed=compute.core.projection.failed_q;
'''
text=text[:match.start()]+shim+inst+text[match.end():]
output.write_text(text)
