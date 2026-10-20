`default_nettype none
// Verification-only observation of the unchanged public tile interface.
module bonsai2_gdn_tile_sim #(
    parameter integer LANES=8,
    parameter integer CONTEXTS=1
) (
    input wire clk,rst_n,clear,
    input wire cfg_valid,output wire cfg_ready,
    input wire [31:0] cfg_tag,cfg_decay,cfg_beta,cfg_scale,
    input wire [LANES*CONTEXTS*32-1:0] cfg_values,
    output wire busy,
    input wire input_valid,output wire input_ready,
    input wire [127:0] input_data,input wire input_last,
    output wire output_valid,input wire output_ready,
    output wire [(LANES*CONTEXTS>8?4:3)-1:0] output_row,output wire [4:0] output_beat,
    output wire [127:0] output_data,output wire output_last,
    output wire done_valid,input wire done_ready,
    output wire [31:0] done_tag,output wire [7:0] done_status,
    output wire [LANES*CONTEXTS*32-1:0] done_attention,
    output wire probe_arithmetic,probe_mul_issue,probe_add_issue,
    output wire probe_mul_return,probe_add_return,probe_fault,
    output wire probe_fault_pending,probe_state_write,probe_publication_fence,
    output wire [3:0] probe_inflight
);
    bonsai2_gdn_tile #(.LANES(LANES),.CONTEXTS(CONTEXTS)) dut (
        .clk(clk),
        .rst_n(rst_n),
        .clear(clear),
        .cfg_valid(cfg_valid),
        .cfg_ready(cfg_ready),
        .cfg_tag(cfg_tag),
        .cfg_decay(cfg_decay),
        .cfg_beta(cfg_beta),
        .cfg_scale(cfg_scale),
        .cfg_values(cfg_values),
        .busy(busy),
        .input_valid(input_valid),
        .input_ready(input_ready),
        .input_data(input_data),
        .input_last(input_last),
        .output_valid(output_valid),
        .output_ready(output_ready),
        .output_row(output_row),
        .output_beat(output_beat),
        .output_data(output_data),
        .output_last(output_last),
        .done_valid(done_valid),
        .done_ready(done_ready),
        .done_tag(done_tag),
        .done_status(done_status),
        .done_attention(done_attention)
    );
    assign probe_arithmetic=dut.state==dut.FIRST || dut.state==dut.DELTA || dut.state==dut.SECOND || dut.state==dut.FINAL;
    assign probe_mul_issue=dut.mul_issue && !dut.arithmetic_fault_q;
    assign probe_add_issue=dut.add_issue && !dut.arithmetic_fault_q;
    assign probe_mul_return=dut.mul_return;
    assign probe_add_return=dut.add_return;
    assign probe_fault=dut.arithmetic_fault;
    assign probe_fault_pending=dut.arithmetic_fault_q;
    assign probe_state_write=dut.load_state || dut.store_decay || dut.store_update;
    assign probe_publication_fence=dut.state==dut.EMIT_READ;
    assign probe_inflight=dut.inflight;
endmodule
`default_nettype wire
