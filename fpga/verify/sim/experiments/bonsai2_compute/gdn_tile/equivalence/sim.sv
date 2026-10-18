`default_nettype none
// Verification-only miter. Both implementations receive the same accepted
// command/data stream and stalls. Compare every public signal on every edge,
// including invalid-cycle payloads, reset/clear and held completion.
module bonsai2_gdn_tile #(parameter integer LANES=8)(
    input wire clk,rst_n,clear,
    input wire cfg_valid,output wire cfg_ready,
    input wire [31:0] cfg_tag,cfg_decay,cfg_beta,cfg_scale,
    input wire [LANES*32-1:0] cfg_values,
    output wire busy,
    input wire input_valid,output wire input_ready,
    input wire [127:0] input_data,input wire input_last,
    output wire output_valid,input wire output_ready,
    output wire [2:0] output_row,output wire [4:0] output_beat,
    output wire [127:0] output_data,output wire output_last,
    output wire done_valid,input wire done_ready,
    output wire [31:0] done_tag,output wire [7:0] done_status,
    output wire [LANES*32-1:0] done_attention
);
    wire old_cfg_ready,old_busy,old_input_ready,old_output_valid,old_output_last,old_done_valid;
    wire [2:0] old_output_row;
    wire [4:0] old_output_beat;
    wire [127:0] old_output_data;
    wire [31:0] old_done_tag;
    wire [7:0] old_done_status;
    wire [LANES*32-1:0] old_done_attention;
`define SHARED_INPUTS \
    .clk(clk),.rst_n(rst_n),.clear(clear),.cfg_valid(cfg_valid), \
    .cfg_tag(cfg_tag),.cfg_decay(cfg_decay),.cfg_beta(cfg_beta),.cfg_scale(cfg_scale),.cfg_values(cfg_values), \
    .input_valid(input_valid),.input_data(input_data),.input_last(input_last), \
    .output_ready(output_ready),.done_ready(done_ready)
    bonsai2_gdn_tile_candidate #(.LANES(LANES)) candidate(
        `SHARED_INPUTS,
        .cfg_ready(cfg_ready),.busy(busy),.input_ready(input_ready),
        .output_valid(output_valid),.output_row(output_row),.output_beat(output_beat),
        .output_data(output_data),.output_last(output_last),
        .done_valid(done_valid),.done_tag(done_tag),.done_status(done_status),.done_attention(done_attention));
    bonsai2_gdn_tile_baseline #(.LANES(LANES)) baseline(
        `SHARED_INPUTS,
        .cfg_ready(old_cfg_ready),.busy(old_busy),.input_ready(old_input_ready),
        .output_valid(old_output_valid),.output_row(old_output_row),.output_beat(old_output_beat),
        .output_data(old_output_data),.output_last(old_output_last),
        .done_valid(old_done_valid),.done_tag(old_done_tag),.done_status(old_done_status),.done_attention(old_done_attention));
`undef SHARED_INPUTS
    always @(posedge clk) begin
        if({cfg_ready,busy,input_ready,output_valid,output_last,done_valid} !==
           {old_cfg_ready,old_busy,old_input_ready,old_output_valid,old_output_last,old_done_valid})
            $fatal(1,"GDN storage equivalence: handshake/cycle mismatch");
        if({output_row,output_beat,output_data} !== {old_output_row,old_output_beat,old_output_data})
            $fatal(1,"GDN storage equivalence: state output bits/order mismatch");
        if({done_tag,done_status,done_attention} !== {old_done_tag,old_done_status,old_done_attention})
            $fatal(1,"GDN storage equivalence: completion/attention mismatch");
    end
endmodule
`default_nettype wire
