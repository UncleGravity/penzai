`default_nettype none
`include "vector_defs.vh"

// Simulation pilot: a four-word host-authored recipe over the production
// normalization arithmetic and shared Q8 packer. R is preserved; Query is a
// caller-owned FP32 temporary, and Q8 has an explicit block destination.
// This command format is experimental, not the installed-model wire ABI.
module scratch_fusion_engine (
    input wire clk, input wire rst_n, input wire clear,
    input wire load_valid, output wire load_ready,
    input wire [1:0] load_index, input wire [31:0] load_data,
    input wire start_valid, output wire start_ready,
    input wire [7:0] start_hidden_blocks, input wire [7:0] start_token_mask,
    input wire [63:0] start_gamma_addr, input wire [31:0] start_epsilon,
    output wire done_valid, input wire done_ready, output wire done_error,
    output wire [15:0] done_status, output wire [31:0] done_cycles,
    output wire busy,

    output wire gamma_req_valid, input wire gamma_req_ready,
    output wire [63:0] gamma_req_addr, output wire [10:0] gamma_req_words,
    input wire gamma_rsp_valid, output wire gamma_rsp_ready,
    input wire [127:0] gamma_rsp_data,
    input wire gamma_rsp_last, input wire gamma_rsp_error,

    output wire r_rd_req_valid, input wire r_rd_req_ready,
    output wire r_rd_req_wave, output wire [11:0] r_rd_req_addr,
    input wire r_rd_rsp_valid, output wire r_rd_rsp_ready,
    input wire [127:0] r_rd_rsp_data, input wire r_rd_rsp_error,

    output wire query_wr_valid, input wire query_wr_ready,
    output wire query_wr_wave, output wire [11:0] query_wr_addr,
    output wire [3:0] query_wr_lane_mask, output wire [127:0] query_wr_data,
    output wire query_rd_req_valid, input wire query_rd_req_ready,
    output wire query_rd_req_wave, output wire [11:0] query_rd_req_addr,
    input wire query_rd_rsp_valid, output wire query_rd_rsp_ready,
    input wire [127:0] query_rd_rsp_data,

    output wire q8_wr_valid, input wire q8_wr_ready,
    output wire q8_wr_wave, output wire [8:0] q8_wr_addr,
    output wire [3:0] q8_wr_lane_mask, output wire [1087:0] q8_wr_data,

    // The enclosing runner reuses the same physical packer for Gate/Up.
    // Normalization and standalone packing own clients 0 and 1; this is client 2.
    input wire aux_q8_cfg_valid, output wire aux_q8_cfg_ready,
    input wire [14:0] aux_q8_cfg_rows, input wire [3:0] aux_q8_cfg_lane_mask,
    output wire aux_q8_busy, input wire aux_q8_abort,
    input wire aux_q8_in_valid, output wire aux_q8_in_ready,
    input wire [127:0] aux_q8_in_data,
    output wire aux_q8_out_valid, input wire aux_q8_out_ready,
    output wire [8:0] aux_q8_out_block, output wire [1087:0] aux_q8_out_data,
    output wire [7:0] aux_q8_out_status, output wire aux_q8_out_last
);
    localparam [2:0] OP_END = 3'd0, OP_NORM_Q8 = 3'd1,
                     OP_NORM_F32 = 3'd2, OP_PACK_Q8 = 3'd3;
    localparam [2:0] IDLE = 3'd0, FETCH = 3'd1, NORM_CMD = 3'd2,
                     NORM_WAIT = 3'd3, PACK_CFG = 3'd4,
                     PACK_STREAM = 3'd5, DONE = 3'd6;
    reg [31:0] program_words [0:3];
    reg [3:0] loaded_q;
    reg [2:0] state_q;
    reg [1:0] pc_q;
    reg [2:0] op_q;
    reg [11:0] query_base_q;
    reg [8:0] q8_base_q;
    reg [7:0] blocks_q, mask_q;
    reg [63:0] gamma_addr_q;
    reg [31:0] epsilon_q;
    reg [31:0] cycles_q;
    reg [15:0] status_q;
    reg pack_wave_q;
    reg [12:0] pack_issued_q;
    reg [7:0] pack_status_q;

    wire [12:0] launch_rows = {start_hidden_blocks, 5'd0};
    wire [12:0] rows = {blocks_q, 5'd0};
    wire [31:0] instruction = program_words[pc_q];
    wire shape_ok = ((start_hidden_blocks == 8'd64) ||
                     (start_hidden_blocks == 8'd80) ||
                     (start_hidden_blocks == 8'd128)) &&
                    (start_token_mask != 0) &&
                    (start_gamma_addr != 0) &&
                    (start_gamma_addr[5:0] == 0) &&
                    !start_epsilon[31] &&
                    (start_epsilon[30:23] != 0) &&
                    (start_epsilon[30:23] != 8'hff);

    function word_ok;
        input [31:0] word;
        input [12:0] extent;
        input [7:0] blocks;
        reg [12:0] query_end;
        reg [9:0] q8_end;
        begin
            query_end = {1'b0, word[14:3]} + extent;
            q8_end = {1'b0, word[23:15]} + {2'd0, blocks};
            word_ok = word[31:24] == 0;
            case (word[2:0])
                OP_END: word_ok = word == 0;
                OP_NORM_Q8: word_ok = word_ok && word[14:3] == 0 && q8_end <= 512;
                OP_NORM_F32: word_ok = word_ok && word[23:15] == 0 && query_end <= 4096;
                OP_PACK_Q8: word_ok = word_ok && query_end <= 4096 && q8_end <= 512;
                default: word_ok = 1'b0;
            endcase
        end
    endfunction

    // Validate the complete bounded recipe before any arithmetic or memory
    // activity. The split form can only read the temporary it just produced.
    wire fused_recipe = program_words[0][2:0] == OP_NORM_Q8 &&
                        program_words[1] == 0 && program_words[2] == 0;
    wire split_recipe = program_words[0][2:0] == OP_NORM_F32 &&
                        program_words[1][2:0] == OP_PACK_Q8 &&
                        program_words[0][14:3] == program_words[1][14:3] &&
                        program_words[2] == 0;
    wire recipe_ok = (&loaded_q) && (fused_recipe || split_recipe) &&
        program_words[3] == 0 &&
        word_ok(program_words[0], launch_rows, start_hidden_blocks) &&
        word_ok(program_words[1], launch_rows, start_hidden_blocks);

    assign load_ready = rst_n && !clear && state_q == IDLE && !start_valid;
    assign start_ready = rst_n && !clear && state_q == IDLE && !load_valid;
    assign busy = state_q != IDLE;
    assign done_valid = rst_n && !clear && state_q == DONE;
    assign done_error = |status_q;
    assign done_status = status_q;
    assign done_cycles = cycles_q;

    wire n_cmd_ready, n_done_valid, n_done_error;
    wire [15:0] n_done_status;
    wire n_q8_wr_valid, n_q8_wr_wave;
    wire [8:0] n_q8_wr_addr;
    wire [3:0] n_q8_wr_lane_mask;
    wire [1087:0] n_q8_wr_data;
    wire [11:0] n_fp32_wr_addr;
    wire n_cfg_valid, n_cfg_ready;
    wire [14:0] n_cfg_rows;
    wire [3:0] n_cfg_mask;
    wire n_in_valid, n_in_ready;
    wire [127:0] n_in_data;
    wire n_out_valid, n_out_ready, n_out_last;
    wire [8:0] n_out_block;
    wire [1087:0] n_out_data;
    wire [7:0] n_out_status;
    wire q8_busy, q8_collision;
    assign aux_q8_busy = q8_busy;

    vector_service u_norm (
        .clk(clk), .rst_n(rst_n), .clear(clear), .abort_run(1'b0),
        .cmd_valid(state_q == NORM_CMD && !clear), .cmd_ready(n_cmd_ready),
        .cmd_op(op_q == OP_NORM_F32 ? `VECTOR_OP_NORM_F32 : `VECTOR_OP_ATTN_NORM),
        .cmd_token_mask(mask_q), .cmd_hidden_blocks(blocks_q),
        .cmd_gamma_addr(gamma_addr_q), .cmd_epsilon(epsilon_q),
        .done_valid(n_done_valid), .done_ready(state_q == NORM_WAIT && !clear),
        .done_error(n_done_error), .done_status(n_done_status),
        .done_cycles(), .busy(), .debug_state(),
        .gamma_req_valid(gamma_req_valid), .gamma_req_ready(gamma_req_ready),
        .gamma_req_addr(gamma_req_addr), .gamma_req_words(gamma_req_words),
        .gamma_rsp_valid(gamma_rsp_valid), .gamma_rsp_ready(gamma_rsp_ready),
        .gamma_rsp_data(gamma_rsp_data), .gamma_rsp_last(gamma_rsp_last),
        .gamma_rsp_error(gamma_rsp_error),
        .r_rd_req_valid(r_rd_req_valid), .r_rd_req_ready(r_rd_req_ready),
        .r_rd_req_wave(r_rd_req_wave), .r_rd_req_addr(r_rd_req_addr),
        .r_rd_rsp_valid(r_rd_rsp_valid), .r_rd_rsp_ready(r_rd_rsp_ready),
        .r_rd_rsp_data(r_rd_rsp_data), .r_rd_rsp_error(r_rd_rsp_error),
        .fp32_wr_valid(query_wr_valid), .fp32_wr_ready(query_wr_ready),
        .fp32_wr_wave(query_wr_wave), .fp32_wr_addr(n_fp32_wr_addr),
        .fp32_wr_lane_mask(query_wr_lane_mask), .fp32_wr_data(query_wr_data),
        .q8_wr_valid(n_q8_wr_valid), .q8_wr_ready(q8_wr_ready),
        .q8_wr_wave(n_q8_wr_wave), .q8_wr_addr(n_q8_wr_addr),
        .q8_wr_lane_mask(n_q8_wr_lane_mask), .q8_wr_data(n_q8_wr_data),
        .leaf_q8_cfg_valid(n_cfg_valid), .leaf_q8_cfg_ready(n_cfg_ready),
        .leaf_q8_cfg_rows(n_cfg_rows), .leaf_q8_cfg_lane_mask(n_cfg_mask),
        .leaf_q8_busy(q8_busy), .leaf_q8_in_valid(n_in_valid),
        .leaf_q8_in_ready(n_in_ready), .leaf_q8_in_data(n_in_data),
        .leaf_q8_out_valid(n_out_valid), .leaf_q8_out_ready(n_out_ready),
        .leaf_q8_out_block(n_out_block), .leaf_q8_out_data(n_out_data),
        .leaf_q8_out_status(n_out_status), .leaf_q8_out_last(n_out_last)
    );
    assign query_wr_addr = query_base_q + n_fp32_wr_addr;

    wire p_cfg_ready, p_in_ready, p_out_valid, p_out_last;
    wire [8:0] p_out_block;
    wire [1087:0] p_out_data;
    wire [7:0] p_out_status;
    wire [3:0] pack_mask = pack_wave_q ? mask_q[7:4] : mask_q[3:0];
    wire packing = state_q == PACK_STREAM && !clear;
    wire p_out_fire = packing && p_out_valid && q8_wr_ready;
    assign query_rd_req_valid = packing && pack_issued_q < rows;
    assign query_rd_req_wave = pack_wave_q;
    assign query_rd_req_addr = query_base_q + pack_issued_q[11:0];
    assign query_rd_rsp_ready = packing && p_in_ready;
    assign q8_wr_valid = packing ? p_out_valid : n_q8_wr_valid;
    assign q8_wr_wave = packing ? pack_wave_q : n_q8_wr_wave;
    assign q8_wr_addr = q8_base_q + (packing ? p_out_block : n_q8_wr_addr);
    assign q8_wr_lane_mask = packing ? pack_mask : n_q8_wr_lane_mask;
    assign q8_wr_data = packing ? p_out_data : n_q8_wr_data;

    shared_q8 u_q8 (
        .clk(clk), .rst_n(rst_n), .abort_run(clear),
        .busy(q8_busy), .collision_error(q8_collision),
        .c0_cfg_valid(n_cfg_valid), .c0_cfg_ready(n_cfg_ready),
        .c0_cfg_rows(n_cfg_rows), .c0_cfg_lane_mask(n_cfg_mask),
        .c0_in_valid(n_in_valid), .c0_in_ready(n_in_ready), .c0_in_data(n_in_data),
        .c0_out_valid(n_out_valid), .c0_out_ready(n_out_ready),
        .c0_out_block(n_out_block), .c0_out_data(n_out_data),
        .c0_out_status(n_out_status), .c0_out_last(n_out_last), .c0_abort(1'b0),
        .c1_cfg_valid(state_q == PACK_CFG && !clear), .c1_cfg_ready(p_cfg_ready),
        .c1_cfg_rows({2'd0, rows}), .c1_cfg_lane_mask(pack_mask),
        .c1_in_valid(packing && query_rd_rsp_valid), .c1_in_ready(p_in_ready),
        .c1_in_data(query_rd_rsp_data), .c1_out_valid(p_out_valid),
        .c1_out_ready(packing && q8_wr_ready), .c1_out_block(p_out_block),
        .c1_out_data(p_out_data), .c1_out_status(p_out_status),
        .c1_out_last(p_out_last), .c1_abort(1'b0),
        .c2_cfg_valid(aux_q8_cfg_valid), .c2_cfg_ready(aux_q8_cfg_ready),
        .c2_cfg_rows(aux_q8_cfg_rows), .c2_cfg_lane_mask(aux_q8_cfg_lane_mask),
        .c2_in_valid(aux_q8_in_valid), .c2_in_ready(aux_q8_in_ready),
        .c2_in_data(aux_q8_in_data), .c2_out_valid(aux_q8_out_valid),
        .c2_out_ready(aux_q8_out_ready), .c2_out_block(aux_q8_out_block),
        .c2_out_data(aux_q8_out_data), .c2_out_status(aux_q8_out_status),
        .c2_out_last(aux_q8_out_last), .c2_abort(aux_q8_abort)
    );

    // The program survives a run clear, just like the installed-model engine.
    always @(posedge clk) begin
        if (!rst_n) loaded_q <= 4'd0;
        else if (load_valid && load_ready) begin
            program_words[load_index] <= load_data;
            loaded_q[load_index] <= 1'b1;
        end
    end

    always @(posedge clk) begin
        if (!rst_n || clear) begin
            state_q <= IDLE;
            pc_q <= 0;
            op_q <= OP_END;
            query_base_q <= 0;
            q8_base_q <= 0;
            blocks_q <= 0;
            mask_q <= 0;
            gamma_addr_q <= 0;
            epsilon_q <= 0;
            cycles_q <= 0;
            status_q <= 0;
            pack_wave_q <= 0;
            pack_issued_q <= 0;
            pack_status_q <= 0;
        end else begin
            if (state_q != IDLE && state_q != DONE) cycles_q <= cycles_q + 1'b1;
            case (state_q)
                IDLE: if (start_valid && start_ready) begin
                    blocks_q <= start_hidden_blocks;
                    mask_q <= start_token_mask;
                    gamma_addr_q <= start_gamma_addr;
                    epsilon_q <= start_epsilon;
                    pc_q <= 0;
                    cycles_q <= 0;
                    status_q <= (shape_ok && recipe_ok) ? 16'd0 : 16'h8001;
                    state_q <= (shape_ok && recipe_ok) ? FETCH : DONE;
                end
                FETCH: begin
                    op_q <= instruction[2:0];
                    query_base_q <= instruction[14:3];
                    q8_base_q <= instruction[23:15];
                    if (instruction[2:0] == OP_END) state_q <= DONE;
                    else if (instruction[2:0] == OP_PACK_Q8) begin
                        pack_wave_q <= !(|mask_q[3:0]);
                        pack_status_q <= 0;
                        state_q <= PACK_CFG;
                    end else state_q <= NORM_CMD;
                end
                NORM_CMD: if (n_cmd_ready) state_q <= NORM_WAIT;
                NORM_WAIT: if (n_done_valid) begin
                    if (n_done_error) begin
                        status_q <= n_done_status;
                        state_q <= DONE;
                    end else begin
                        pc_q <= pc_q + 1'b1;
                        state_q <= FETCH;
                    end
                end
                PACK_CFG: if (p_cfg_ready) begin
                    pack_issued_q <= 0;
                    state_q <= PACK_STREAM;
                end
                PACK_STREAM: begin
                    if (query_rd_req_valid && query_rd_req_ready)
                        pack_issued_q <= pack_issued_q + 1'b1;
                    if (p_out_fire) begin
                        pack_status_q <= pack_status_q | p_out_status;
                        if (p_out_last) begin
                            if (!pack_wave_q && (|mask_q[7:4])) begin
                                pack_wave_q <= 1'b1;
                                state_q <= PACK_CFG;
                            end else if (|(pack_status_q | p_out_status)) begin
                                status_q <= {8'd0, pack_status_q | p_out_status};
                                state_q <= DONE;
                            end else begin
                                pc_q <= pc_q + 1'b1;
                                state_q <= FETCH;
                            end
                        end
                    end
                end
                DONE: if (done_ready) state_q <= IDLE;
                default: state_q <= IDLE;
            endcase
        end
    end
`ifndef SYNTHESIS
    always @(posedge clk)
        if (rst_n && !clear && q8_collision)
            $fatal(1, "scratch experiment Q8 ownership collision");
`endif
endmodule
`default_nettype wire
