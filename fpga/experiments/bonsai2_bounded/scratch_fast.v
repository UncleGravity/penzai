`default_nettype none

// Experimental latency alternative for the SAME raw scratch protocol. Exactly
// one command remains outstanding; there is no prefetch, cache or command FIFO.
// An idle request falls through to the native arena port. If that port stalls,
// the accepted command is retained in the same one-entry registers as baseline.
// Native read responses fall through to the host and are captured only when the
// host stalls. Write completion still follows the registered RAM commit edge.
//
// This trades registers in the common path for combinational command->native
// valid/address/data and native-response->host valid/data paths. Simulation
// cycle savings are NOT evidence of a routed frequency or throughput increase.
// The attached arenas MUST share reset and clear, including pending responses.
// Accepted native writes can commit on cancellation; this is not rollback.
module bonsai2_scratch_adapter_fast (
    input wire clk,
    input wire rst_n,
    input wire clear,
    input wire req_valid,
    output wire req_ready,
    input wire [63:0] req_control,
    input wire [271:0] req_data,
    output wire rsp_valid,
    input wire rsp_ready,
    output wire [31:0] rsp_tag,
    output wire [7:0] rsp_status,
    output wire [271:0] rsp_data,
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
    localparam [2:0] IDLE=0, WRITE=1, DRAIN=2, READ_REQ=3, READ_RSP=4, RESP=5;
    localparam [7:0] OK=0, BAD_ALIGNMENT=1, OUT_OF_BOUNDS=2, BAD_OPERANDS=3;
    reg [2:0] state;
    reg [63:0] control_q;
    reg [271:0] data_q;
    wire enabled = rst_n && !clear;
    reg [31:0] response_tag_q;
    reg [7:0] response_status_q;
    reg [271:0] response_data_q;
    wire idle = state == IDLE;
    wire [63:0] command = idle ? req_control : control_q;
    wire [271:0] payload = idle ? req_data : data_q;
    wire [1:0] region = command[59:58];
    wire raw = !region[1];
    wire [1:0] q8_lane = command[56:55];
    wire [8:0] q8_block = {2'b00,region[0],command[54:49]};
    wire raw_wave = command[36]; // byte offset bit 4
    wire [11:0] raw_addr = command[48:37]; // byte offset bits 16:5
    wire command_raw = !req_control[59];
    wire command_write = req_control[60];
    wire [16:0] command_offset = req_control[48:32];
    wire bad_operands = (|req_control[63:61]) ||
        (!command_write && (|req_data)) ||
        (command_raw && ((|req_control[57:49]) || (|req_data[271:128]))) ||
        (!command_raw && (|command_offset));
    wire bad_alignment = command_raw && (|command_offset[3:0]);
    wire out_of_bounds = command_raw &&
        (req_control[58] ? command_offset >= 17'd65536 :
                           command_offset >= 17'd98304);
    wire [7:0] command_status = bad_operands ? BAD_OPERANDS :
        bad_alignment ? BAD_ALIGNMENT : out_of_bounds ? OUT_OF_BOUNDS : OK;
    wire write_ready = raw ? (region[0] ? r_wr_ready : query_wr_ready) : q8_wr_ready;
    wire read_ready = raw ? (region[0] ? r_rd_req_ready : query_rd_req_ready) : q8_rd_req_ready;
    wire read_valid = raw ? (region[0] ? r_rd_rsp_valid : query_rd_rsp_valid) : q8_rd_rsp_valid;
    wire [271:0] read_data = raw ? {144'b0,region[0] ? r_rd_rsp_data : query_rd_rsp_data} :
        q8_rd_rsp_data[q8_lane*272 +: 272];
    wire issue_write = state == WRITE || (idle && req_valid && command_status == OK && command_write);
    wire issue_read = state == READ_REQ || (idle && req_valid && command_status == OK && !command_write);
    wire forwarded_response = state == READ_RSP && read_valid;
    assign req_ready = enabled && idle;
    assign rsp_valid = enabled && (state == RESP || forwarded_response);
    assign rsp_tag = response_tag_q;
    assign rsp_status = response_status_q;
    assign rsp_data = state == READ_RSP ? read_data : response_data_q;
    assign r_wr_valid = enabled && issue_write && (region == 2'd1);
    assign r_rd_req_valid = enabled && issue_read && (region == 2'd1);
    assign r_rd_rsp_ready = enabled && state == READ_RSP && (region == 2'd1);
    assign r_wr_wave = raw_wave;
    assign r_rd_req_wave = raw_wave;
    assign r_wr_addr = raw_addr;
    assign r_rd_req_addr = raw_addr;
    assign r_wr_lane_mask = 4'b1111;
    assign r_wr_data = payload[127:0];
    assign query_wr_valid = enabled && issue_write && (region == 2'd0);
    assign query_rd_req_valid = enabled && issue_read && (region == 2'd0);
    assign query_rd_rsp_ready = enabled && state == READ_RSP && (region == 2'd0);
    assign query_wr_wave = raw_wave;
    assign query_rd_req_wave = raw_wave;
    assign query_wr_addr = raw_addr;
    assign query_rd_req_addr = raw_addr;
    assign query_wr_lane_mask = 4'b1111;
    assign query_wr_data = payload[127:0];
    assign q8_wr_valid = enabled && issue_write && (!raw);
    assign q8_rd_req_valid = enabled && issue_read && (!raw);
    assign q8_rd_rsp_ready = enabled && state == READ_RSP && (!raw);
    assign q8_wr_wave = command[57];
    assign q8_rd_req_wave = command[57];
    assign q8_wr_addr = q8_block;
    assign q8_rd_req_addr = q8_block;
    assign q8_wr_lane_mask = 4'b0001 << q8_lane;
    assign q8_wr_data = {816'b0,payload} << (q8_lane*272);

    always @(posedge clk) begin
        if (!rst_n || clear) begin
            state <= IDLE;
            control_q <= 0;
            data_q <= 0;
            response_tag_q <= 0;
            response_status_q <= OK;
            response_data_q <= 0;
        end else begin
            case (state)
                IDLE: if (req_valid) begin
                    control_q <= req_control;
                    data_q <= req_data;
                    response_tag_q <= req_control[31:0];
                    response_status_q <= command_status;
                    response_data_q <= 0;
                    if (command_status != OK) state <= RESP;
                    else if (command_write) state <= write_ready ? DRAIN : WRITE;
                    else state <= read_ready ? READ_RSP : READ_REQ;
                end
                WRITE: if (write_ready) state <= DRAIN;
                DRAIN: state <= RESP;
                READ_REQ: if (read_ready) state <= READ_RSP;
                READ_RSP: if (read_valid) begin
                    // Consume native response even if the host stalls, then
                    // hold exactly those same bits in our one response slot.
                    response_data_q <= read_data;
                    state <= rsp_ready ? IDLE : RESP;
                end
                RESP: if (rsp_ready) state <= IDLE;
                default: state <= IDLE;
            endcase
        end
    end
endmodule

`default_nettype wire
