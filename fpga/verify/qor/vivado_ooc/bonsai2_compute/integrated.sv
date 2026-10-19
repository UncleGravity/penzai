`default_nettype none

// Measurement-only registered boundary around the unchanged functional
// compute -> scratch-adapter -> resident-arenas path. There are no pipeline
// cuts inside that path. FWHT_TILE selects the existing alternative; the
// BONSAI2_FAST_SCRATCH define selects the existing memory adapter.
//
// This shell is NOT a transparent ready/valid transport. At each rising edge,
// all drive_* inputs (including ready) are sampled; the core sees those values
// on the following cycle. observe_* outputs sample the core on each edge.
// An *_accepted observation reports the corresponding core handshake on that
// edge, with matching sampled output data for done/host_rsp. A test driver may
// pulse input valid for one drive cycle, wait for its acceptance observation,
// and retry only if it was not accepted. Delayed observe_ready alone must not
// be used as a transparent handshake. No queue/scheduler is implied.
//
// Reset and clear are also sampled, then shared by compute and memory. Hold
// reset low for multiple clocks at startup. Clear cancels work when its sampled
// value reaches the core; accepted writes may remain committed. Boundary data
// registers need no reset: every register is overwritten every clock, while
// the sampled core reset establishes valid state. The same core clock drives
// all boundary, compute, adapter and arena registers.
module bonsai2_compute_integrated #(
    parameter FWHT_TILE = 0
) (
    input wire clk,
    input wire rst_n,
    input wire clear,
    input wire drive_cfg_valid,
    input wire [1:0] drive_cfg_op,
    input wire [31:0] drive_cfg_tag,
    input wire [3:0] drive_cfg_tokens,
    input wire [31:0] drive_cfg_epsilon,
    input wire [1:0] drive_cfg_source_region,
    input wire [1:0] drive_cfg_destination_region,
    input wire [1:0] drive_cfg_aux_region,
    input wire [16:0] drive_cfg_source_offset,
    input wire [16:0] drive_cfg_destination_offset,
    input wire [16:0] drive_cfg_aux_offset,
    input wire [16:0] drive_cfg_output_stride,
    input wire [2:0] drive_cfg_first_token,
    input wire drive_done_ready,
    input wire drive_weight_valid,
    input wire [511:0] drive_weight_data,
    input wire drive_weight_last,
    input wire drive_weight_error,
    input wire drive_host_req_valid,
    input wire [63:0] drive_host_req_control,
    input wire [271:0] drive_host_req_data,
    input wire drive_host_rsp_ready,
    output wire observe_cfg_ready,
    output wire observe_busy,
    output wire observe_done_valid,
    output wire [31:0] observe_done_tag,
    output wire [7:0] observe_done_status,
    output wire observe_weight_ready,
    output wire observe_host_req_ready,
    output wire observe_host_rsp_valid,
    output wire [31:0] observe_host_rsp_tag,
    output wire [7:0] observe_host_rsp_status,
    output wire [271:0] observe_host_rsp_data,
    output wire observe_cfg_accepted,
    output wire observe_host_req_accepted,
    output wire observe_host_rsp_accepted,
    output wire observe_weight_accepted,
    output wire observe_done_accepted
);
    wire core_clk;
`ifdef BONSAI2_OOC_BUFGCE
    // Route harness places this real global buffer at a valid target site.
    (* DONT_TOUCH = "TRUE" *) BUFGCE u_clock (.I(clk),.CE(1'b1),.O(core_clk));
`else
    // Portable simulation only; synthesis/route driver requires the define.
    assign core_clk=clk;
`endif

    (* keep = "true" *) reg boundary_in_rst_n;
    (* keep = "true" *) reg boundary_in_clear;
    (* keep = "true" *) reg boundary_in_cfg_valid;
    (* keep = "true" *) reg [1:0] boundary_in_cfg_op;
    (* keep = "true" *) reg [31:0] boundary_in_cfg_tag;
    (* keep = "true" *) reg [3:0] boundary_in_cfg_tokens;
    (* keep = "true" *) reg [31:0] boundary_in_cfg_epsilon;
    (* keep = "true" *) reg [1:0] boundary_in_cfg_source_region;
    (* keep = "true" *) reg [1:0] boundary_in_cfg_destination_region;
    (* keep = "true" *) reg [1:0] boundary_in_cfg_aux_region;
    (* keep = "true" *) reg [16:0] boundary_in_cfg_source_offset;
    (* keep = "true" *) reg [16:0] boundary_in_cfg_destination_offset;
    (* keep = "true" *) reg [16:0] boundary_in_cfg_aux_offset;
    (* keep = "true" *) reg [16:0] boundary_in_cfg_output_stride;
    (* keep = "true" *) reg [2:0] boundary_in_cfg_first_token;
    (* keep = "true" *) reg boundary_in_done_ready;
    (* keep = "true" *) reg boundary_in_weight_valid;
    (* keep = "true" *) reg [511:0] boundary_in_weight_data;
    (* keep = "true" *) reg boundary_in_weight_last;
    (* keep = "true" *) reg boundary_in_weight_error;
    (* keep = "true" *) reg boundary_in_host_req_valid;
    (* keep = "true" *) reg [63:0] boundary_in_host_req_control;
    (* keep = "true" *) reg [271:0] boundary_in_host_req_data;
    (* keep = "true" *) reg boundary_in_host_rsp_ready;
    (* keep = "true" *) reg boundary_out_cfg_ready;
    assign observe_cfg_ready=boundary_out_cfg_ready;
    (* keep = "true" *) reg boundary_out_busy;
    assign observe_busy=boundary_out_busy;
    (* keep = "true" *) reg boundary_out_done_valid;
    assign observe_done_valid=boundary_out_done_valid;
    (* keep = "true" *) reg [31:0] boundary_out_done_tag;
    assign observe_done_tag=boundary_out_done_tag;
    (* keep = "true" *) reg [7:0] boundary_out_done_status;
    assign observe_done_status=boundary_out_done_status;
    (* keep = "true" *) reg boundary_out_weight_ready;
    assign observe_weight_ready=boundary_out_weight_ready;
    (* keep = "true" *) reg boundary_out_host_req_ready;
    assign observe_host_req_ready=boundary_out_host_req_ready;
    (* keep = "true" *) reg boundary_out_host_rsp_valid;
    assign observe_host_rsp_valid=boundary_out_host_rsp_valid;
    (* keep = "true" *) reg [31:0] boundary_out_host_rsp_tag;
    assign observe_host_rsp_tag=boundary_out_host_rsp_tag;
    (* keep = "true" *) reg [7:0] boundary_out_host_rsp_status;
    assign observe_host_rsp_status=boundary_out_host_rsp_status;
    (* keep = "true" *) reg [271:0] boundary_out_host_rsp_data;
    assign observe_host_rsp_data=boundary_out_host_rsp_data;
    (* keep = "true" *) reg boundary_out_cfg_accepted;
    assign observe_cfg_accepted=boundary_out_cfg_accepted;
    (* keep = "true" *) reg boundary_out_host_req_accepted;
    assign observe_host_req_accepted=boundary_out_host_req_accepted;
    (* keep = "true" *) reg boundary_out_host_rsp_accepted;
    assign observe_host_rsp_accepted=boundary_out_host_rsp_accepted;
    (* keep = "true" *) reg boundary_out_weight_accepted;
    assign observe_weight_accepted=boundary_out_weight_accepted;
    (* keep = "true" *) reg boundary_out_done_accepted;
    assign observe_done_accepted=boundary_out_done_accepted;

    wire core_cfg_ready;
    wire core_busy;
    wire core_done_valid;
    wire [31:0] core_done_tag;
    wire [7:0] core_done_status;
    wire core_weight_ready;
    wire core_host_req_ready;
    wire core_host_rsp_valid;
    wire [31:0] core_host_rsp_tag;
    wire [7:0] core_host_rsp_status;
    wire [271:0] core_host_rsp_data;

    always @(posedge core_clk) begin
        boundary_in_rst_n<=rst_n;
        boundary_in_clear<=clear;
        boundary_in_cfg_valid<=drive_cfg_valid;
        boundary_in_cfg_op<=drive_cfg_op;
        boundary_in_cfg_tag<=drive_cfg_tag;
        boundary_in_cfg_tokens<=drive_cfg_tokens;
        boundary_in_cfg_epsilon<=drive_cfg_epsilon;
        boundary_in_cfg_source_region<=drive_cfg_source_region;
        boundary_in_cfg_destination_region<=drive_cfg_destination_region;
        boundary_in_cfg_aux_region<=drive_cfg_aux_region;
        boundary_in_cfg_source_offset<=drive_cfg_source_offset;
        boundary_in_cfg_destination_offset<=drive_cfg_destination_offset;
        boundary_in_cfg_aux_offset<=drive_cfg_aux_offset;
        boundary_in_cfg_output_stride<=drive_cfg_output_stride;
        boundary_in_cfg_first_token<=drive_cfg_first_token;
        boundary_in_done_ready<=drive_done_ready;
        boundary_in_weight_valid<=drive_weight_valid;
        boundary_in_weight_data<=drive_weight_data;
        boundary_in_weight_last<=drive_weight_last;
        boundary_in_weight_error<=drive_weight_error;
        boundary_in_host_req_valid<=drive_host_req_valid;
        boundary_in_host_req_control<=drive_host_req_control;
        boundary_in_host_req_data<=drive_host_req_data;
        boundary_in_host_rsp_ready<=drive_host_rsp_ready;
        boundary_out_cfg_ready<=core_cfg_ready;
        boundary_out_busy<=core_busy;
        boundary_out_done_valid<=core_done_valid;
        boundary_out_done_tag<=core_done_tag;
        boundary_out_done_status<=core_done_status;
        boundary_out_weight_ready<=core_weight_ready;
        boundary_out_host_req_ready<=core_host_req_ready;
        boundary_out_host_rsp_valid<=core_host_rsp_valid;
        boundary_out_host_rsp_tag<=core_host_rsp_tag;
        boundary_out_host_rsp_status<=core_host_rsp_status;
        boundary_out_host_rsp_data<=core_host_rsp_data;
        boundary_out_cfg_accepted<=boundary_in_cfg_valid && core_cfg_ready;
        boundary_out_host_req_accepted<=boundary_in_host_req_valid && core_host_req_ready;
        boundary_out_host_rsp_accepted<=core_host_rsp_valid && boundary_in_host_rsp_ready;
        boundary_out_weight_accepted<=boundary_in_weight_valid && core_weight_ready;
        boundary_out_done_accepted<=core_done_valid && boundary_in_done_ready;
    end

    // These named, preserved buses are timing-report anchors. They connect
    // the functional modules directly; keep does not add any storage here.
    (* keep = "true" *) wire scratch_req_valid;
    wire scratch_req_ready;
    (* keep = "true" *) wire [63:0] scratch_req_control;
    (* keep = "true" *) wire [271:0] scratch_req_data;
    (* keep = "true" *) wire scratch_rsp_valid;
    wire scratch_rsp_ready;
    wire [31:0] scratch_rsp_tag;
    wire [7:0] scratch_rsp_status;
    (* keep = "true" *) wire [271:0] scratch_rsp_data;

    bonsai2_compute #(.FWHT_TILE(FWHT_TILE)) compute (
        .q8_rd_req_valid(),.q8_rd_req_ready(1'b0),.q8_rd_req_wave(),.q8_rd_req_addr(),
        .q8_rd_rsp_valid(1'b0),.q8_rd_rsp_ready(),.q8_rd_rsp_data(1088'd0),
        .clk(core_clk),.rst_n(boundary_in_rst_n),.clear(boundary_in_clear),
        .cfg_valid(boundary_in_cfg_valid),
        .cfg_op(boundary_in_cfg_op),
        .cfg_tag(boundary_in_cfg_tag),
        .cfg_tokens(boundary_in_cfg_tokens),
        .cfg_columns(16'd2048),.cfg_rows(15'd16),
        .cfg_first_block(8'd0),
        .cfg_l2(1'b0),
        .cfg_epsilon(boundary_in_cfg_epsilon),
        .cfg_source_region(boundary_in_cfg_source_region),
        .cfg_destination_region(boundary_in_cfg_destination_region),
        .cfg_aux_region(boundary_in_cfg_aux_region),
        .cfg_source_offset(boundary_in_cfg_source_offset),
        .cfg_destination_offset(boundary_in_cfg_destination_offset),
        .cfg_aux_offset(boundary_in_cfg_aux_offset),
        .cfg_output_stride(boundary_in_cfg_output_stride),
        .cfg_first_token(boundary_in_cfg_first_token),
        .done_ready(boundary_in_done_ready),
        .weight_valid(boundary_in_weight_valid),
        .weight_data(boundary_in_weight_data),
        .weight_last(boundary_in_weight_last),
        .weight_error(boundary_in_weight_error),
        .host_req_valid(boundary_in_host_req_valid),
        .host_req_control(boundary_in_host_req_control),
        .host_req_data(boundary_in_host_req_data),
        .host_rsp_ready(boundary_in_host_rsp_ready),
        .cfg_ready(core_cfg_ready),
        .busy(core_busy),
        .done_valid(core_done_valid),
        .done_tag(core_done_tag),
        .done_status(core_done_status),
        .weight_ready(core_weight_ready),
        .host_req_ready(core_host_req_ready),
        .host_rsp_valid(core_host_rsp_valid),
        .host_rsp_tag(core_host_rsp_tag),
        .host_rsp_status(core_host_rsp_status),
        .host_rsp_data(core_host_rsp_data),
        .mem_req_valid(scratch_req_valid),
        .mem_req_ready(scratch_req_ready),
        .mem_req_control(scratch_req_control),
        .mem_req_data(scratch_req_data),
        .mem_rsp_valid(scratch_rsp_valid),
        .mem_rsp_ready(scratch_rsp_ready),
        .mem_rsp_tag(scratch_rsp_tag),
        .mem_rsp_status(scratch_rsp_status),
        .mem_rsp_data(scratch_rsp_data)
    );
    bonsai2_scratch_memory memory (
        .clk(core_clk),.rst_n(boundary_in_rst_n),.clear(boundary_in_clear),
        .req_valid(scratch_req_valid),
        .req_ready(scratch_req_ready),
        .req_control(scratch_req_control),
        .req_data(scratch_req_data),
        .rsp_valid(scratch_rsp_valid),
        .rsp_ready(scratch_rsp_ready),
        .rsp_tag(scratch_rsp_tag),
        .rsp_status(scratch_rsp_status),
        .rsp_data(scratch_rsp_data)
    );
endmodule
`default_nettype wire
