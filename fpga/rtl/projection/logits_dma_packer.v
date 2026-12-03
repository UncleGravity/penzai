// SPDX-License-Identifier: Apache-2.0
// Packs 32-bit streaming FP32 logits from logits_sink into 128-bit AXI beats
// (4 logits/beat, zero-padding any partial trailing beat) and streams them to
// DDR through the shared axi_write128 master (idle during STAGE_LM_HEAD).
// Completion (`done_valid`) waits for axi_write128 BRESP so all logits are
// guaranteed committed in DDR before EXEC_TILE commits.

`default_nettype none

module logits_dma_packer (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         clear,

    input  wire         start_valid,
    output wire         start_ready,
    input  wire [63:0]  base_addr,
    input  wire [17:0]  vocab_rows,

    input  wire         in_valid,
    output wire         in_ready,
    input  wire [31:0]  in_data,
    input  wire         in_last,

    output wire         wr_cmd_valid,
    input  wire         wr_cmd_ready,
    output wire [63:0]  wr_cmd_addr,
    output wire [31:0]  wr_cmd_segment_beats,
    output wire [31:0]  wr_cmd_stride_bytes,
    output wire [16:0]  wr_cmd_repeats,

    output wire [127:0] wr_data,
    output wire         wr_valid,
    input  wire         wr_ready,
    output wire         wr_last,
    output wire         wr_error,
    input  wire         wr_busy,
    input  wire         wr_done_valid,
    output wire         wr_done_ready,
    input  wire         wr_done_error,
    input  wire [7:0]   wr_done_status,

    output wire         busy,
    output wire         done_valid,
    input  wire         done_ready,
    output wire         done_error,
    output wire [7:0]   done_status
);
    localparam [2:0] ST_IDLE    = 3'd0;
    localparam [2:0] ST_CMD     = 3'd1;
    localparam [2:0] ST_STREAM  = 3'd2;
    localparam [2:0] ST_WAIT_WR = 3'd3;
    localparam [2:0] ST_DONE    = 3'd4;

    localparam [7:0] STATUS_OK       = 8'h00;
    localparam [7:0] STATUS_BAD_CMD  = 8'h01;
    localparam [7:0] STATUS_BAD_LAST = 8'h02;

    reg [2:0]   state_q;
    reg [63:0]  base_addr_q;
    reg [17:0]  rows_left_q;
    reg [31:0]  beats_total_q;
    reg [127:0] pack_q;
    reg [1:0]   lane_q;
    reg         beat_valid_q;
    reg         beat_last_q;
    reg         beat_error_q;
    reg         done_error_q;
    reg [7:0]   done_status_q;

    wire _unused_wr_busy = wr_busy;

    wire start_shape_ok = (vocab_rows != 18'd0) &&
                          (base_addr != 64'd0) &&
                          (base_addr[5:0] == 6'd0);
    wire [31:0] start_beats = ({14'd0, vocab_rows} + 32'd3) >> 2;

    assign start_ready = rst_n && !clear && (state_q == ST_IDLE);
    assign wr_cmd_valid = (state_q == ST_CMD);
    assign wr_cmd_addr = base_addr_q;
    assign wr_cmd_segment_beats = beats_total_q;
    assign wr_cmd_stride_bytes = 32'd0;
    assign wr_cmd_repeats = 17'd1;

    assign in_ready = (state_q == ST_STREAM) && !beat_valid_q;
    assign wr_valid = (state_q == ST_STREAM) && beat_valid_q;
    assign wr_data = pack_q;
    assign wr_last = beat_last_q;
    assign wr_error = beat_error_q;
    assign wr_done_ready = (state_q == ST_WAIT_WR);

    assign busy = (state_q != ST_IDLE) && (state_q != ST_DONE);
    assign done_valid = (state_q == ST_DONE);
    assign done_error = done_error_q;
    assign done_status = done_status_q;

    wire in_fire = in_valid && in_ready;
    wire wr_fire = wr_valid && wr_ready;
    wire expected_last = (rows_left_q == 18'd1);

    always @(posedge clk) begin
        if (!rst_n || clear) begin
            state_q <= ST_IDLE;
            base_addr_q <= 64'd0;
            rows_left_q <= 18'd0;
            beats_total_q <= 32'd0;
            pack_q <= 128'd0;
            lane_q <= 2'd0;
            beat_valid_q <= 1'b0;
            beat_last_q <= 1'b0;
            beat_error_q <= 1'b0;
            done_error_q <= 1'b0;
            done_status_q <= STATUS_OK;
        end else begin
            case (state_q)
                ST_IDLE: begin
                    if (start_valid && start_ready) begin
                        base_addr_q <= base_addr;
                        rows_left_q <= vocab_rows;
                        beats_total_q <= start_beats;
                        pack_q <= 128'd0;
                        lane_q <= 2'd0;
                        beat_valid_q <= 1'b0;
                        beat_last_q <= 1'b0;
                        beat_error_q <= 1'b0;
                        if (start_shape_ok) begin
                            done_error_q <= 1'b0;
                            done_status_q <= STATUS_OK;
                            state_q <= ST_CMD;
                        end else begin
                            done_error_q <= 1'b1;
                            done_status_q <= STATUS_BAD_CMD;
                            state_q <= ST_DONE;
                        end
                    end
                end

                ST_CMD: begin
                    if (wr_cmd_valid && wr_cmd_ready)
                        state_q <= ST_STREAM;
                end

                ST_STREAM: begin
                    if (wr_fire) begin
                        beat_valid_q <= 1'b0;
                        if (beat_last_q)
                            state_q <= ST_WAIT_WR;
                    end else if (in_fire) begin
                        case (lane_q)
                            2'd0: pack_q <= {96'd0, in_data};
                            2'd1: pack_q[63:32] <= in_data;
                            2'd2: pack_q[95:64] <= in_data;
                            default: pack_q[127:96] <= in_data;
                        endcase
                        rows_left_q <= rows_left_q - 18'd1;
                        if (in_last || expected_last || (lane_q == 2'd3)) begin
                            beat_valid_q <= 1'b1;
                            beat_last_q <= in_last || expected_last;
                            beat_error_q <= (in_last != expected_last);
                            lane_q <= 2'd0;
                        end else begin
                            lane_q <= lane_q + 2'd1;
                        end
                    end
                end

                ST_WAIT_WR: begin
                    if (wr_done_valid) begin
                        done_error_q <= wr_done_error || beat_error_q;
                        done_status_q <= beat_error_q ? STATUS_BAD_LAST :
                                         wr_done_error ? wr_done_status :
                                         STATUS_OK;
                        state_q <= ST_DONE;
                    end
                end

                ST_DONE: begin
                    if (done_ready)
                        state_q <= ST_IDLE;
                end

                default: state_q <= ST_IDLE;
            endcase
        end
    end
endmodule

`default_nettype wire
