`default_nettype none
// Experimental exclusive scratch owner: registered v2 adapter and one set of
// production resident arenas. NewKV is unused. All payload RAM persists across
// clear; adapter and arena response state always share reset/clear.
module bonsai2_memory #(parameter NATIVE_Q8 = 0) (
    input wire clk,rst_n,clear,
    input wire req_valid, output wire req_ready,
    input wire [63:0] req_control, input wire [271:0] req_data,
    output wire rsp_valid, input wire rsp_ready,
    output wire [31:0] rsp_tag, output wire [7:0] rsp_status,
    output wire [271:0] rsp_data,
    // Captured system ownership remains asserted until all native reads drain.
    input wire native_q8_owner,
    input wire q8_rd_req_valid, output wire q8_rd_req_ready,
    input wire q8_rd_req_wave, input wire [8:0] q8_rd_req_addr,
    output wire q8_rd_rsp_valid, input wire q8_rd_rsp_ready,
    output wire [1087:0] q8_rd_rsp_data
);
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
    wire  adapter_q8_wr_valid;
    wire  adapter_q8_wr_ready;
    wire  adapter_q8_wr_wave;
    wire [8:0] adapter_q8_wr_addr;
    wire [3:0] adapter_q8_wr_lane_mask;
    wire [1087:0] adapter_q8_wr_data;
    wire  adapter_q8_rd_req_valid;
    wire  adapter_q8_rd_req_ready;
    wire  adapter_q8_rd_req_wave;
    wire [8:0] adapter_q8_rd_req_addr;
    wire  adapter_q8_rd_rsp_valid;
    wire  adapter_q8_rd_rsp_ready;
    wire [1087:0] adapter_q8_rd_rsp_data;
    wire native_owner=NATIVE_Q8 && native_q8_owner;
    wire adapter_req_ready;
    // Native projection may write Query while reading Q8. It never shares Q8
    // with a raw read/write; a host cannot enter while system ownership is held.
    wire raw_allowed=!native_owner || !req_control[59];
    assign req_ready=raw_allowed && adapter_req_ready;
    wire arena_q8_req_ready,arena_q8_rsp_valid,arena_q8_wr_ready;
    wire [1087:0] arena_q8_rsp_data;
    assign q8_rd_req_ready=native_owner && arena_q8_req_ready;
    assign q8_rd_rsp_valid=native_owner && arena_q8_rsp_valid;
    assign q8_rd_rsp_data=arena_q8_rsp_data;
    assign adapter_q8_rd_req_ready=!native_owner && arena_q8_req_ready;
    assign adapter_q8_rd_rsp_valid=!native_owner && arena_q8_rsp_valid;
    assign adapter_q8_rd_rsp_data=arena_q8_rsp_data;
    assign adapter_q8_wr_ready=!native_owner && arena_q8_wr_ready;
    bonsai2_scratch_adapter #(.EXTENDED_Q8(1)) adapter (
        .clk(clk),.rst_n(rst_n),.clear(clear),
        .req_valid(req_valid && raw_allowed),.req_ready(adapter_req_ready),
        .req_control(req_control),.req_data(req_data),
        .rsp_valid(rsp_valid),.rsp_ready(rsp_ready),
        .rsp_tag(rsp_tag),.rsp_status(rsp_status),.rsp_data(rsp_data),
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
        .q8_wr_valid(adapter_q8_wr_valid),
        .q8_wr_ready(adapter_q8_wr_ready),
        .q8_wr_wave(adapter_q8_wr_wave),
        .q8_wr_addr(adapter_q8_wr_addr),
        .q8_wr_lane_mask(adapter_q8_wr_lane_mask),
        .q8_wr_data(adapter_q8_wr_data),
        .q8_rd_req_valid(adapter_q8_rd_req_valid),
        .q8_rd_req_ready(adapter_q8_rd_req_ready),
        .q8_rd_req_wave(adapter_q8_rd_req_wave),
        .q8_rd_req_addr(adapter_q8_rd_req_addr),
        .q8_rd_rsp_valid(adapter_q8_rd_rsp_valid),
        .q8_rd_rsp_ready(adapter_q8_rd_rsp_ready),
        .q8_rd_rsp_data(adapter_q8_rd_rsp_data)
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
        .q8_wr_valid(adapter_q8_wr_valid && !native_owner),
        .q8_wr_ready(arena_q8_wr_ready),
        .q8_wr_wave(adapter_q8_wr_wave),
        .q8_wr_addr(adapter_q8_wr_addr),
        .q8_wr_lane_mask(adapter_q8_wr_lane_mask),
        .q8_wr_data(adapter_q8_wr_data),
        .q8_rd_req_valid(native_owner ? q8_rd_req_valid : adapter_q8_rd_req_valid),
        .q8_rd_req_ready(arena_q8_req_ready),
        .q8_rd_req_wave(native_owner ? q8_rd_req_wave : adapter_q8_rd_req_wave),
        .q8_rd_req_addr(native_owner ? q8_rd_req_addr : adapter_q8_rd_req_addr),
        .q8_rd_rsp_valid(arena_q8_rsp_valid),
        .q8_rd_rsp_ready(native_owner ? q8_rd_rsp_ready : adapter_q8_rd_rsp_ready),
        .q8_rd_rsp_data(arena_q8_rsp_data),
        .newkv_wr_valid(1'b0),.newkv_wr_ready(),.newkv_wr_wave(1'b0),.newkv_wr_addr(11'b0),
        .newkv_wr_lane_mask(4'b0),.newkv_wr_data(64'b0),
        .newkv_rd_req_valid(1'b0),.newkv_rd_req_ready(),.newkv_rd_req_wave(1'b0),.newkv_rd_req_addr(11'b0),
        .newkv_rd_rsp_valid(),.newkv_rd_rsp_ready(1'b1),.newkv_rd_rsp_data()
    );
endmodule
`default_nettype wire
