`default_nettype none
// Simulation-only wiring: real compute services, scratch adapter and arena RAMs.
module bonsai2_compute_sim #(
    parameter FWHT_TILE = 0,
    parameter EXTENDED_Q8 = 0,
    parameter EXTENDED_NORM = 0
) (
    input wire clk, rst_n, clear,
    input wire cfg_valid, output wire cfg_ready,
    input wire [1:0] cfg_op, input wire [31:0] cfg_tag,
    input wire [3:0] cfg_tokens, input wire [31:0] cfg_epsilon,
    input wire [15:0] cfg_columns,
    input wire [7:0] cfg_first_block,
    input wire cfg_l2,
    input wire [1:0] cfg_source_region, cfg_destination_region, cfg_aux_region,
    input wire [16:0] cfg_source_offset, cfg_destination_offset, cfg_aux_offset,
    input wire [16:0] cfg_output_stride, input wire [2:0] cfg_first_token,
    output wire busy, done_valid, input wire done_ready,
    output wire [31:0] done_tag, output wire [7:0] done_status,
    input wire weight_valid, output wire weight_ready,
    input wire [511:0] weight_data, input wire weight_last, weight_error,
    input wire host_req_valid, output wire host_req_ready,
    input wire [63:0] host_req_control, input wire [271:0] host_req_data,
    output wire host_rsp_valid, input wire host_rsp_ready,
    output wire [31:0] host_rsp_tag, output wire [7:0] host_rsp_status,
    output wire [271:0] host_rsp_data,
    input wire allow_request, allow_response, inject_tag_error,
    input wire [7:0] inject_status,
    output wire trace_request, trace_response,
    output wire [63:0] trace_control,
    // Simulation-only counters observe the real handshakes, never add storage
    // or logic to a synthesizable compute service.
    output wire variant_tile, variant_fast,
    output wire trace_pending, trace_request_blocked, trace_response_blocked,
    output wire trace_native_read, trace_native_write, trace_native_blocked
);
    wire mem_req_valid,mem_req_ready,mem_rsp_valid,mem_rsp_ready;
    wire [63:0] mem_req_control;
    wire [271:0] mem_req_data,mem_rsp_data;
    wire [31:0] mem_rsp_tag;
    wire [7:0] mem_rsp_status;
    wire adapter_ready,adapter_valid,adapter_rsp_ready;
    wire [31:0] adapter_tag;
    wire [7:0] adapter_status;
    assign mem_req_ready=adapter_ready && allow_request;
    assign mem_rsp_valid=adapter_valid && allow_response;
    assign adapter_rsp_ready=mem_rsp_ready && allow_response;
    assign mem_rsp_tag=adapter_tag ^ (inject_tag_error ? 32'h80000000 : 32'd0);
    assign mem_rsp_status=adapter_status | inject_status;
    assign trace_request=mem_req_valid && mem_req_ready;
    assign trace_response=mem_rsp_valid && mem_rsp_ready;
    assign trace_control=mem_req_control;
    assign variant_tile=(FWHT_TILE != 0);
`ifdef BONSAI2_FAST_SCRATCH
    assign variant_fast=1'b1;
`else
    assign variant_fast=1'b0;
`endif
    assign trace_pending=mem_req_valid;
    assign trace_request_blocked=mem_req_valid && !mem_req_ready;
    assign trace_response_blocked=adapter_valid && !adapter_rsp_ready;
    bonsai2_compute #(.FWHT_TILE(FWHT_TILE),.EXTENDED_Q8(EXTENDED_Q8),.EXTENDED_NORM(EXTENDED_NORM)) engine (.*,.cfg_rows(15'd16),
        .q8_rd_req_valid(),.q8_rd_req_ready(1'b0),.q8_rd_req_wave(),.q8_rd_req_addr(),
        .q8_rd_rsp_valid(1'b0),.q8_rd_rsp_ready(),.q8_rd_rsp_data(1088'd0));
    wire  r_wr_valid;
    wire  r_wr_ready;
    wire  r_wr_wave;
    wire [11:0] r_wr_addr;
    wire [3:0] r_wr_lane_mask;
    wire [127:0] r_wr_data;
    wire  r_rd_req_valid;
    wire  r_rd_req_ready;
    wire  r_rd_req_wave;
    wire [11:0] r_rd_req_addr;
    wire  r_rd_rsp_valid;
    wire  r_rd_rsp_ready;
    wire [127:0] r_rd_rsp_data;
    wire  query_wr_valid;
    wire  query_wr_ready;
    wire  query_wr_wave;
    wire [11:0] query_wr_addr;
    wire [3:0] query_wr_lane_mask;
    wire [127:0] query_wr_data;
    wire  query_rd_req_valid;
    wire  query_rd_req_ready;
    wire  query_rd_req_wave;
    wire [11:0] query_rd_req_addr;
    wire  query_rd_rsp_valid;
    wire  query_rd_rsp_ready;
    wire [127:0] query_rd_rsp_data;
    wire  q8_wr_valid;
    wire  q8_wr_ready;
    wire  q8_wr_wave;
    wire [8:0] q8_wr_addr;
    wire [3:0] q8_wr_lane_mask;
    wire [1087:0] q8_wr_data;
    wire  q8_rd_req_valid;
    wire  q8_rd_req_ready;
    wire  q8_rd_req_wave;
    wire [8:0] q8_rd_req_addr;
    wire  q8_rd_rsp_valid;
    wire  q8_rd_rsp_ready;
    wire [1087:0] q8_rd_rsp_data;
    assign trace_native_read=(r_rd_req_valid && r_rd_req_ready) ||
        (query_rd_req_valid && query_rd_req_ready) || (q8_rd_req_valid && q8_rd_req_ready);
    assign trace_native_write=(r_wr_valid && r_wr_ready) ||
        (query_wr_valid && query_wr_ready) || (q8_wr_valid && q8_wr_ready);
    assign trace_native_blocked=(r_rd_req_valid && !r_rd_req_ready) ||
        (query_rd_req_valid && !query_rd_req_ready) || (q8_rd_req_valid && !q8_rd_req_ready) ||
        (r_wr_valid && !r_wr_ready) || (query_wr_valid && !query_wr_ready) || (q8_wr_valid && !q8_wr_ready);
`ifdef BONSAI2_FAST_SCRATCH
    bonsai2_scratch_adapter_fast adapter (
`else
    bonsai2_scratch_adapter #(.EXTENDED_Q8(EXTENDED_Q8)) adapter (
`endif
        .clk(clk),.rst_n(rst_n),.clear(clear),
        .req_valid(mem_req_valid && allow_request),.req_ready(adapter_ready),
        .req_control(mem_req_control),.req_data(mem_req_data),
        .rsp_valid(adapter_valid),.rsp_ready(adapter_rsp_ready),
        .rsp_tag(adapter_tag),.rsp_status(adapter_status),.rsp_data(mem_rsp_data),
        .r_wr_valid(r_wr_valid),
        .r_wr_ready(r_wr_ready),
        .r_wr_wave(r_wr_wave),
        .r_wr_addr(r_wr_addr),
        .r_wr_lane_mask(r_wr_lane_mask),
        .r_wr_data(r_wr_data),
        .r_rd_req_valid(r_rd_req_valid),
        .r_rd_req_ready(r_rd_req_ready),
        .r_rd_req_wave(r_rd_req_wave),
        .r_rd_req_addr(r_rd_req_addr),
        .r_rd_rsp_valid(r_rd_rsp_valid),
        .r_rd_rsp_ready(r_rd_rsp_ready),
        .r_rd_rsp_data(r_rd_rsp_data),
        .query_wr_valid(query_wr_valid),
        .query_wr_ready(query_wr_ready),
        .query_wr_wave(query_wr_wave),
        .query_wr_addr(query_wr_addr),
        .query_wr_lane_mask(query_wr_lane_mask),
        .query_wr_data(query_wr_data),
        .query_rd_req_valid(query_rd_req_valid),
        .query_rd_req_ready(query_rd_req_ready),
        .query_rd_req_wave(query_rd_req_wave),
        .query_rd_req_addr(query_rd_req_addr),
        .query_rd_rsp_valid(query_rd_rsp_valid),
        .query_rd_rsp_ready(query_rd_rsp_ready),
        .query_rd_rsp_data(query_rd_rsp_data),
        .q8_wr_valid(q8_wr_valid),
        .q8_wr_ready(q8_wr_ready),
        .q8_wr_wave(q8_wr_wave),
        .q8_wr_addr(q8_wr_addr),
        .q8_wr_lane_mask(q8_wr_lane_mask),
        .q8_wr_data(q8_wr_data),
        .q8_rd_req_valid(q8_rd_req_valid),
        .q8_rd_req_ready(q8_rd_req_ready),
        .q8_rd_req_wave(q8_rd_req_wave),
        .q8_rd_req_addr(q8_rd_req_addr),
        .q8_rd_rsp_valid(q8_rd_rsp_valid),
        .q8_rd_rsp_ready(q8_rd_rsp_ready),
        .q8_rd_rsp_data(q8_rd_rsp_data)
    );
    resident_arenas arenas (
        .clk(clk),.rst_n(rst_n),.clear(clear),
        .r_wr_valid(r_wr_valid),
        .r_wr_ready(r_wr_ready),
        .r_wr_wave(r_wr_wave),
        .r_wr_addr(r_wr_addr),
        .r_wr_lane_mask(r_wr_lane_mask),
        .r_wr_data(r_wr_data),
        .r_rd_req_valid(r_rd_req_valid),
        .r_rd_req_ready(r_rd_req_ready),
        .r_rd_req_wave(r_rd_req_wave),
        .r_rd_req_addr(r_rd_req_addr),
        .r_rd_rsp_valid(r_rd_rsp_valid),
        .r_rd_rsp_ready(r_rd_rsp_ready),
        .r_rd_rsp_data(r_rd_rsp_data),
        .query_wr_valid(query_wr_valid),
        .query_wr_ready(query_wr_ready),
        .query_wr_wave(query_wr_wave),
        .query_wr_addr(query_wr_addr),
        .query_wr_lane_mask(query_wr_lane_mask),
        .query_wr_data(query_wr_data),
        .query_rd_req_valid(query_rd_req_valid),
        .query_rd_req_ready(query_rd_req_ready),
        .query_rd_req_wave(query_rd_req_wave),
        .query_rd_req_addr(query_rd_req_addr),
        .query_rd_rsp_valid(query_rd_rsp_valid),
        .query_rd_rsp_ready(query_rd_rsp_ready),
        .query_rd_rsp_data(query_rd_rsp_data),
        .q8_wr_valid(q8_wr_valid),
        .q8_wr_ready(q8_wr_ready),
        .q8_wr_wave(q8_wr_wave),
        .q8_wr_addr(q8_wr_addr),
        .q8_wr_lane_mask(q8_wr_lane_mask),
        .q8_wr_data(q8_wr_data),
        .q8_rd_req_valid(q8_rd_req_valid),
        .q8_rd_req_ready(q8_rd_req_ready),
        .q8_rd_req_wave(q8_rd_req_wave),
        .q8_rd_req_addr(q8_rd_req_addr),
        .q8_rd_rsp_valid(q8_rd_rsp_valid),
        .q8_rd_rsp_ready(q8_rd_rsp_ready),
        .q8_rd_rsp_data(q8_rd_rsp_data),
        .newkv_wr_valid(1'b0),.newkv_wr_ready(),.newkv_wr_wave(1'b0),.newkv_wr_addr(11'b0),
        .newkv_wr_lane_mask(4'b0),.newkv_wr_data(64'b0),
        .newkv_rd_req_valid(1'b0),.newkv_rd_req_ready(),.newkv_rd_req_wave(1'b0),.newkv_rd_req_addr(11'b0),
        .newkv_rd_rsp_valid(),.newkv_rd_rsp_ready(1'b1),.newkv_rd_rsp_data()
    );
endmodule
`default_nettype wire
