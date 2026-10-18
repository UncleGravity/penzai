`default_nettype none
// Measurement-only composition. Exposes the experimental scratch protocol;
// NewKV is deliberately inactive and may be pruned. Full resident_arenas is
// measured independently with every native port observable, for comparison.
module bonsai2_scratch_memory (
    input wire clk,rst_n,clear,
    input wire req_valid, output wire req_ready,
    input wire [63:0] req_control, input wire [271:0] req_data,
    output wire rsp_valid, input wire rsp_ready,
    output wire [31:0] rsp_tag, output wire [7:0] rsp_status,
    output wire [271:0] rsp_data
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
`ifdef BONSAI2_FAST_SCRATCH
    bonsai2_scratch_adapter_fast adapter (
`else
    bonsai2_scratch_adapter adapter (
`endif
        .clk(clk),.rst_n(rst_n),.clear(clear),
        .req_valid(req_valid),.req_ready(req_ready),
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
