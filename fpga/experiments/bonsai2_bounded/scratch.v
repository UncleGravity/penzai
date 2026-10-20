`default_nettype none

// Experimental protocol v1 (default) or opt-in v2, exclusive arena ownership.
// This raw byte layout is NOT the production token-major arithmetic layout:
// consecutive 16B R/Query beats alternate wave, then advance the native row.
// Q8 uses complete 34B records: v1 has 64-block views at bases0/64; v2 has
// 256-block views at bases0/256. V2 block high2 bits occupy control[62:61].
// The selected version is a static interface contract, never inferred from data.
// One command is outstanding. A write response follows the registered native
// write's commit edge. Clear/reset cancels completion, but cannot roll back a
// native write already accepted by resident_arenas. Neither erases RAM contents.
// The attached arenas MUST share this reset and clear, including their pending
// read responses; resetting this adapter alone does not drain native responses.
module bonsai2_scratch_adapter #(
    parameter EXTENDED_Q8 = 0
) (
    input wire clk,
    input wire rst_n,
    input wire clear,
    input wire req_valid,
    output wire req_ready,
    input wire [63:0] req_control,
    input wire [271:0] req_data,
    output wire rsp_valid,
    input wire rsp_ready,
    output reg [31:0] rsp_tag,
    output reg [7:0] rsp_status,
    output reg [271:0] rsp_data,
    output wire r_wr_valid,
    input wire r_wr_ready,
    output wire r_wr_wave,
    output wire [11:0] r_wr_addr,
    output wire [3:0] r_wr_lane_mask,
    output wire [127:0] r_wr_data,
    output wire r_rd_req_valid,
    input wire r_rd_req_ready,
    output wire r_rd_req_wave,
    output wire [11:0] r_rd_req_addr,
    input wire r_rd_rsp_valid,
    output wire r_rd_rsp_ready,
    input wire [127:0] r_rd_rsp_data,
    output wire query_wr_valid,
    input wire query_wr_ready,
    output wire query_wr_wave,
    output wire [11:0] query_wr_addr,
    output wire [3:0] query_wr_lane_mask,
    output wire [127:0] query_wr_data,
    output wire query_rd_req_valid,
    input wire query_rd_req_ready,
    output wire query_rd_req_wave,
    output wire [11:0] query_rd_req_addr,
    input wire query_rd_rsp_valid,
    output wire query_rd_rsp_ready,
    input wire [127:0] query_rd_rsp_data,
    output wire q8_wr_valid,
    input wire q8_wr_ready,
    output wire q8_wr_wave,
    output wire [8:0] q8_wr_addr,
    output wire [3:0] q8_wr_lane_mask,
    output wire [1087:0] q8_wr_data,
    output wire q8_rd_req_valid,
    input wire q8_rd_req_ready,
    output wire q8_rd_req_wave,
    output wire [8:0] q8_rd_req_addr,
    input wire q8_rd_rsp_valid,
    output wire q8_rd_rsp_ready,
    input wire [1087:0] q8_rd_rsp_data
);
    localparam [2:0] IDLE=0, WRITE=1, DRAIN=2, READ_REQ=3, READ_RSP=4, RESP=5, CHECK=6;
    localparam [7:0] OK=0, BAD_ALIGNMENT=1, OUT_OF_BOUNDS=2, BAD_OPERANDS=3;
    reg [2:0] state;
    reg [63:0] control_q;
    reg [271:0] data_q;
    wire enabled = rst_n && !clear;
    wire [1:0] region = control_q[59:58];
    wire raw = !region[1];
    wire [1:0] q8_lane = control_q[56:55];
    wire [8:0] q8_block = EXTENDED_Q8 ?
        {region[0],control_q[62:61],control_q[54:49]} :
        {2'b00,region[0],control_q[54:49]};
    wire raw_wave = control_q[36]; // byte offset bit 4
    wire [11:0] raw_addr = control_q[48:37]; // byte offset bits 16:5
    // Validate the accepted copy in CHECK. Address generation and payload
    // reduction in callers must not extend through this adapter's state mux.
    // No native request is visible until the captured descriptor passes.
    wire command_raw = !control_q[59];
    wire command_write = control_q[60];
    wire [16:0] command_offset = control_q[48:32];
    wire bad_operands = control_q[63] ||
        ((command_raw || !EXTENDED_Q8) && (|control_q[62:61])) ||
        (!command_write && (|data_q)) ||
        (command_raw && ((|control_q[57:49]) || (|data_q[271:128]))) ||
        (!command_raw && (|command_offset));
    wire bad_alignment = command_raw && (|command_offset[3:0]);
    wire out_of_bounds = command_raw &&
        (control_q[58] ? command_offset >= 17'd65536 :
                           command_offset >= 17'd98304);
    wire [7:0] command_status = bad_operands ? BAD_OPERANDS :
        bad_alignment ? BAD_ALIGNMENT : out_of_bounds ? OUT_OF_BOUNDS : OK;
    wire write_ready = raw ? (region[0] ? r_wr_ready : query_wr_ready) : q8_wr_ready;
    wire read_ready = raw ? (region[0] ? r_rd_req_ready : query_rd_req_ready) : q8_rd_req_ready;
    wire read_valid = raw ? (region[0] ? r_rd_rsp_valid : query_rd_rsp_valid) : q8_rd_rsp_valid;
    wire [271:0] read_data = raw ? {144'b0,region[0] ? r_rd_rsp_data : query_rd_rsp_data} :
        q8_rd_rsp_data[q8_lane*272 +: 272];
    assign req_ready = enabled && state == IDLE;
    assign rsp_valid = enabled && state == RESP;
    assign r_wr_valid = enabled && state == WRITE && (region == 2'd1);
    assign r_rd_req_valid = enabled && state == READ_REQ && (region == 2'd1);
    assign r_rd_rsp_ready = enabled && state == READ_RSP && (region == 2'd1);
    assign r_wr_wave = raw_wave;
    assign r_rd_req_wave = raw_wave;
    assign r_wr_addr = raw_addr;
    assign r_rd_req_addr = raw_addr;
    assign r_wr_lane_mask = 4'b1111;
    assign r_wr_data = data_q[127:0];
    assign query_wr_valid = enabled && state == WRITE && (region == 2'd0);
    assign query_rd_req_valid = enabled && state == READ_REQ && (region == 2'd0);
    assign query_rd_rsp_ready = enabled && state == READ_RSP && (region == 2'd0);
    assign query_wr_wave = raw_wave;
    assign query_rd_req_wave = raw_wave;
    assign query_wr_addr = raw_addr;
    assign query_rd_req_addr = raw_addr;
    assign query_wr_lane_mask = 4'b1111;
    assign query_wr_data = data_q[127:0];
    assign q8_wr_valid = enabled && state == WRITE && (!raw);
    assign q8_rd_req_valid = enabled && state == READ_REQ && (!raw);
    assign q8_rd_rsp_ready = enabled && state == READ_RSP && (!raw);
    assign q8_wr_wave = control_q[57];
    assign q8_rd_req_wave = control_q[57];
    assign q8_wr_addr = q8_block;
    assign q8_rd_req_addr = q8_block;
    assign q8_wr_lane_mask = 4'b0001 << q8_lane;
    assign q8_wr_data = {816'b0,data_q} << (q8_lane*272);

    always @(posedge clk) begin
        if (!rst_n || clear) begin
            state <= IDLE;
            control_q <= 0;
            data_q <= 0;
            rsp_tag <= 0;
            rsp_status <= OK;
            rsp_data <= 0;
        end else begin
            case (state)
                IDLE: if (req_valid) begin
                    control_q <= req_control;
                    data_q <= req_data;
                    rsp_tag <= req_control[31:0];
                    rsp_status <= OK;
                    rsp_data <= 0;
                    state <= CHECK;
                end
                CHECK: begin
                    rsp_status <= command_status;
                    state <= command_status != OK ? RESP :
                        command_write ? WRITE : READ_REQ;
                end
                WRITE: if (write_ready) state <= DRAIN;
                DRAIN: state <= RESP;
                READ_REQ: if (read_ready) state <= READ_RSP;
                READ_RSP: if (read_valid) begin
                    rsp_data <= read_data;
                    state <= RESP;
                end
                RESP: if (rsp_ready) state <= IDLE;
                default: state <= IDLE;
            endcase
        end
    end
endmodule

`default_nettype wire
