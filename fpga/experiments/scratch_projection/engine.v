`default_nettype none
`include "engine_defs.vh"

// Bounded handwritten runner pilot, outside the installed-model ABI.
// Each group normalizes R into selected scratch, then performs a square O
// projection or a full Gate/Up -> SwiGLU/Q8 -> Down feed-forward block.
// The next group consumes the new R. Gate/Up's input and output are disjoint
// live views of the same Q8 arena; the shared packer serves every producer.
// Commands retire serially: a scratch view is reusable only after its consumer
// and residual writes complete. There is no allocator or dependency scheduler.
module scratch_projection_engine (
    input wire clk, input wire rst_n, input wire clear,
    input wire load_valid, output wire load_ready,
    input wire [3:0] load_index, input wire [31:0] load_data,
    input wire start_valid, output wire start_ready,
    input wire [7:0] start_hidden_blocks,
    input wire [9:0] start_ffn_blocks,
    input wire [3:0] start_token_count,
    input wire [63:0] start_gamma_addr, input wire [63:0] start_weight_addr,
    input wire [63:0] start_gate_up_addr, input wire [63:0] start_down_addr,
    input wire [31:0] start_epsilon,
    output wire done_valid, input wire done_ready, output wire done_error,
    output wire [15:0] done_status, output wire [31:0] done_cycles,
    output wire busy,
    output wire [3:0] debug_state, output wire [3:0] debug_pc,
    output wire [3:0] completed_projections,
    // Launch trace: NORM_F32 includes its immediately following PACK_Q8.
    output wire trace_valid, output wire [3:0] trace_pc,
    output wire [2:0] trace_op,

    output wire gamma_req_valid, input wire gamma_req_ready,
    output wire [63:0] gamma_req_addr, output wire [10:0] gamma_req_words,
    input wire gamma_rsp_valid, output wire gamma_rsp_ready,
    input wire [127:0] gamma_rsp_data,
    input wire gamma_rsp_last, input wire gamma_rsp_error,

    output wire read_cmd_valid, input wire read_cmd_ready,
    output wire [63:0] read_cmd_base_addr,
    output wire [31:0] read_cmd_port_beats,
    output wire [3:0] read_cmd_port_mask, output wire read_abort,
    input wire [511:0] read_data, input wire read_valid,
    output wire read_ready, input wire read_last, input wire read_error,
    input wire read_busy, input wire read_done_valid,
    output wire read_done_ready, input wire read_done_error,
    input wire [7:0] read_done_status,

    output wire r_rd_req_valid, input wire r_rd_req_ready,
    output wire r_rd_req_wave, output wire [11:0] r_rd_req_addr,
    input wire r_rd_rsp_valid, output wire r_rd_rsp_ready,
    input wire [127:0] r_rd_rsp_data, input wire r_rd_rsp_error,
    output wire r_wr_valid, input wire r_wr_ready,
    output wire r_wr_wave, output wire [11:0] r_wr_addr,
    output wire [3:0] r_wr_lane_mask, output wire [127:0] r_wr_data,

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
    output wire q8_rd_req_valid, input wire q8_rd_req_ready,
    output wire q8_rd_req_wave, output wire [8:0] q8_rd_req_addr,
    input wire q8_rd_rsp_valid, output wire q8_rd_rsp_ready,
    input wire [1087:0] q8_rd_rsp_data
);
    localparam [2:0] OP_END = 0, OP_NORM_Q8 = 1, OP_NORM_F32 = 2,
                     OP_PACK_Q8 = 3, OP_PROJECT = 4, OP_GATE_UP = 5, OP_DOWN = 6;
    localparam [3:0] IDLE = 0, VALIDATE = 1, FETCH = 2, NORM_LOAD = 3,
                     NORM_START = 4, NORM_WAIT = 5, PROJ_START = 6,
                     PROJ_WAIT = 7, DONE = 8;
    localparam [2:0] NEED_NORM = 0, NEED_PACK = 1, NEED_PROJ = 2,
                     ENDED = 3, NEED_DOWN = 4;
    reg [31:0] program_words [0:15];
    reg [15:0] loaded_q;
    reg [3:0] state_q, pc_q, completed_q;
    reg [2:0] validation_phase_q;
    reg validated_projection_q;
    reg [11:0] validation_query_q;
    reg [8:0] validation_q8_q;
    reg [7:0] blocks_q, mask_q;
    reg [9:0] ffn_blocks_q;
    reg [3:0] count_q;
    reg [63:0] gamma_addr_q, weight_addr_q;
    reg [63:0] gate_up_addr_q, down_addr_q;
    reg [31:0] epsilon_q, cycles_q;
    reg [15:0] status_q;
    reg [1:0] norm_load_index_q;
    reg norm_split_q;
    reg [31:0] norm_word0_q, norm_word1_q;
    reg [8:0] projection_base_q;
    reg [8:0] projection_dest_q;
    reg [2:0] projection_opcode_q;
    wire [31:0] instruction = program_words[pc_q];
    wire [2:0] opcode = instruction[2:0];
    wire [12:0] query_end = {1'b0, instruction[14:3]} + {blocks_q, 5'd0};
    wire [10:0] q8_end = {2'd0, instruction[23:15]} + {3'd0, blocks_q};
    wire [10:0] ffn_source_end = {2'd0, instruction[23:15]} + {1'b0, ffn_blocks_q};
    wire [10:0] ffn_dest_end = {2'd0, instruction[11:3]} + {1'b0, ffn_blocks_q};
    wire gate_views_disjoint = q8_end <= {2'd0, instruction[11:3]} ||
                               {2'd0, instruction[23:15]} >= ffn_dest_end;
    wire shape_ok = ((start_hidden_blocks == 64) || (start_hidden_blocks == 80) ||
                     (start_hidden_blocks == 128)) &&
        ((start_ffn_blocks == 192) || (start_ffn_blocks == 304) || (start_ffn_blocks == 384)) &&
        start_token_count >= 1 && start_token_count <= 8 &&
        start_gamma_addr != 0 && start_gamma_addr[5:0] == 0 &&
        !start_epsilon[31] && start_epsilon[30:23] != 0 &&
        start_epsilon[30:23] != 8'hff;

    // Validate all 16 words before issuing anything. Canonical groups make
    // initialization and consumption explicit, including after buffer reuse.
    reg instruction_ok;
    always @(*) begin
        instruction_ok = instruction[31:24] == 0;
        case (validation_phase_q)
            NEED_NORM: case (opcode)
                OP_END: instruction_ok = instruction == 0 && validated_projection_q;
                OP_NORM_Q8: instruction_ok = instruction_ok &&
                    instruction[14:3] == 0 && q8_end <= 512;
                OP_NORM_F32: instruction_ok = instruction_ok &&
                    instruction[23:15] == 0 && query_end <= 4096;
                default: instruction_ok = 1'b0;
            endcase
            NEED_PACK: instruction_ok = instruction_ok && opcode == OP_PACK_Q8 &&
                instruction[14:3] == validation_query_q &&
                query_end <= 4096 && q8_end <= 512;
            NEED_PROJ: begin
                instruction_ok = instruction_ok && instruction[23:15] == validation_q8_q && q8_end <= 512;
                if (opcode == OP_PROJECT)
                    instruction_ok = instruction_ok && instruction[14:3] == 0 &&
                        blocks_q != 80 && weight_addr_q != 0 && weight_addr_q[5:0] == 0;
                else if (opcode == OP_GATE_UP)
                    instruction_ok = instruction_ok && instruction[14:12] == 0 &&
                        ffn_dest_end <= 512 && gate_views_disjoint &&
                        gate_up_addr_q != 0 && gate_up_addr_q[5:0] == 0;
                else instruction_ok = 1'b0;
            end
            NEED_DOWN: instruction_ok = instruction_ok && opcode == OP_DOWN &&
                instruction[14:3] == 0 && instruction[23:15] == validation_q8_q &&
                ffn_source_end <= 512 && down_addr_q != 0 && down_addr_q[5:0] == 0;
            ENDED: instruction_ok = instruction == 0;
            default: instruction_ok = 1'b0;
        endcase
    end

    assign load_ready = rst_n && !clear && state_q == IDLE && !start_valid;
    assign start_ready = rst_n && !clear && state_q == IDLE && !load_valid;
    assign done_valid = rst_n && !clear && state_q == DONE;
    assign done_error = |status_q;
    assign done_status = status_q;
    assign done_cycles = cycles_q;
    assign busy = state_q != IDLE;
    assign debug_state = state_q;
    assign debug_pc = pc_q;
    assign completed_projections = completed_q;

    wire n_load_ready, n_start_ready, n_done_valid, n_done_error;
    wire [15:0] n_done_status;
    wire n_r_req_valid, n_r_req_ready, n_r_req_wave, n_r_rsp_ready;
    wire [11:0] n_r_req_addr;
    wire s_r_req_valid, s_r_req_ready, s_r_req_wave, s_r_rsp_ready;
    wire [11:0] s_r_req_addr;
    wire n_q8_wr_valid, n_q8_wr_wave, s_q8_wr_valid, s_q8_wr_wave;
    wire [8:0] n_q8_wr_addr, s_q8_wr_addr;
    wire [3:0] n_q8_wr_lane_mask, s_q8_wr_lane_mask;
    wire [1087:0] n_q8_wr_data, s_q8_wr_data;
    wire s_q8_cfg_valid, s_q8_cfg_ready, s_q8_busy;
    wire [14:0] s_q8_cfg_rows;
    wire [3:0] s_q8_cfg_lane_mask;
    wire s_q8_in_valid, s_q8_in_ready, s_q8_out_valid, s_q8_out_ready, s_q8_out_last;
    wire [127:0] s_q8_in_data;
    wire [8:0] s_q8_out_block;
    wire [1087:0] s_q8_out_data;
    wire [7:0] s_q8_out_status;
    wire projection_owner = state_q == PROJ_START || state_q == PROJ_WAIT;
    assign r_rd_req_valid = projection_owner ? s_r_req_valid : n_r_req_valid;
    assign r_rd_req_wave = projection_owner ? s_r_req_wave : n_r_req_wave;
    assign r_rd_req_addr = projection_owner ? s_r_req_addr : n_r_req_addr;
    assign r_rd_rsp_ready = projection_owner ? s_r_rsp_ready : n_r_rsp_ready;
    assign s_r_req_ready = projection_owner && r_rd_req_ready;
    assign n_r_req_ready = !projection_owner && r_rd_req_ready;
    assign q8_wr_valid = projection_owner ? s_q8_wr_valid : n_q8_wr_valid;
    assign q8_wr_wave = projection_owner ? s_q8_wr_wave : n_q8_wr_wave;
    assign q8_wr_addr = projection_owner ? s_q8_wr_addr : n_q8_wr_addr;
    assign q8_wr_lane_mask = projection_owner ? s_q8_wr_lane_mask : n_q8_wr_lane_mask;
    assign q8_wr_data = projection_owner ? s_q8_wr_data : n_q8_wr_data;

    scratch_fusion_engine u_norm (
        .clk(clk), .rst_n(rst_n), .clear(clear),
        .load_valid(state_q == NORM_LOAD && !clear), .load_ready(n_load_ready),
        .load_index(norm_load_index_q),
        .load_data(norm_load_index_q == 0 ? norm_word0_q :
                   norm_load_index_q == 1 ? norm_word1_q : 32'd0),
        .start_valid(state_q == NORM_START && !clear), .start_ready(n_start_ready),
        .start_hidden_blocks(blocks_q), .start_token_mask(mask_q),
        .start_gamma_addr(gamma_addr_q), .start_epsilon(epsilon_q),
        .done_valid(n_done_valid), .done_ready(state_q == NORM_WAIT && !clear),
        .done_error(n_done_error), .done_status(n_done_status), .done_cycles(), .busy(),
        .gamma_req_valid(gamma_req_valid), .gamma_req_ready(gamma_req_ready),
        .gamma_req_addr(gamma_req_addr), .gamma_req_words(gamma_req_words),
        .gamma_rsp_valid(gamma_rsp_valid), .gamma_rsp_ready(gamma_rsp_ready),
        .gamma_rsp_data(gamma_rsp_data), .gamma_rsp_last(gamma_rsp_last),
        .gamma_rsp_error(gamma_rsp_error),
        .r_rd_req_valid(n_r_req_valid), .r_rd_req_ready(n_r_req_ready),
        .r_rd_req_wave(n_r_req_wave), .r_rd_req_addr(n_r_req_addr),
        .r_rd_rsp_valid(r_rd_rsp_valid && !projection_owner),
        .r_rd_rsp_ready(n_r_rsp_ready), .r_rd_rsp_data(r_rd_rsp_data),
        .r_rd_rsp_error(r_rd_rsp_error),
        .query_wr_valid(query_wr_valid), .query_wr_ready(query_wr_ready),
        .query_wr_wave(query_wr_wave), .query_wr_addr(query_wr_addr),
        .query_wr_lane_mask(query_wr_lane_mask), .query_wr_data(query_wr_data),
        .query_rd_req_valid(query_rd_req_valid), .query_rd_req_ready(query_rd_req_ready),
        .query_rd_req_wave(query_rd_req_wave), .query_rd_req_addr(query_rd_req_addr),
        .query_rd_rsp_valid(query_rd_rsp_valid), .query_rd_rsp_ready(query_rd_rsp_ready),
        .query_rd_rsp_data(query_rd_rsp_data),
        .q8_wr_valid(n_q8_wr_valid), .q8_wr_ready(!projection_owner && q8_wr_ready),
        .q8_wr_wave(n_q8_wr_wave), .q8_wr_addr(n_q8_wr_addr),
        .q8_wr_lane_mask(n_q8_wr_lane_mask), .q8_wr_data(n_q8_wr_data),
        .aux_q8_cfg_valid(s_q8_cfg_valid), .aux_q8_cfg_ready(s_q8_cfg_ready),
        .aux_q8_cfg_rows(s_q8_cfg_rows), .aux_q8_cfg_lane_mask(s_q8_cfg_lane_mask),
        .aux_q8_busy(s_q8_busy), .aux_q8_abort(sink_abort_run),
        .aux_q8_in_valid(s_q8_in_valid), .aux_q8_in_ready(s_q8_in_ready),
        .aux_q8_in_data(s_q8_in_data), .aux_q8_out_valid(s_q8_out_valid),
        .aux_q8_out_ready(s_q8_out_ready), .aux_q8_out_block(s_q8_out_block),
        .aux_q8_out_data(s_q8_out_data), .aux_q8_out_status(s_q8_out_status),
        .aux_q8_out_last(s_q8_out_last)
    );

    wire p_cmd_ready, p_done_valid, p_done_error;
    wire [7:0] p_done_status;
    wire sink_cfg_valid, sink_cfg_ready;
    wire [1:0] sink_cfg_mode;
    wire [7:0] sink_cfg_token_mask;
    wire [12:0] sink_cfg_hidden_dim;
    wire [14:0] sink_cfg_ffn_dim;
    wire [8:0] sink_cfg_q8_dest_base;
    wire [5:0] sink_cfg_q_heads;
    wire [3:0] sink_cfg_kv_heads;
    wire [16:0] sink_cfg_position_base;
    wire [31:0] sink_cfg_epsilon;
    wire [63:0] sink_cfg_q_gamma_addr, sink_cfg_k_gamma_addr, sink_cfg_rope_addr;
    wire sink_abort_run, sink_projection_armed;
    wire sink_proj_valid, sink_proj_ready, sink_proj_last;
    wire [2:0] sink_proj_token;
    wire [17:0] sink_proj_row;
    wire [31:0] sink_proj_data_f32;
    wire sink_done_valid, sink_done_ready, sink_done_error;
    wire [15:0] sink_done_status;
    // A reader failure can retire the projection service before the semantic
    // sink has drained its outstanding R response. Keep its arena ownership
    // until the sink is idle, including on errors, before allowing any retry.
    wire projection_retire_ready = state_q == PROJ_WAIT && !clear && sink_cfg_ready;

    projection_service u_projection (
        .clk(clk), .rst_n(rst_n), .clear(clear), .abort_run(1'b0),
        .cmd_valid(state_q == PROJ_START && !clear), .cmd_ready(p_cmd_ready),
        .cmd_op(projection_opcode_q == OP_GATE_UP ? `PROJECTION_OP_GATE_UP :
                projection_opcode_q == OP_DOWN ? `PROJECTION_OP_DOWN : `PROJECTION_OP_O),
        .cmd_token_count(count_q), .cmd_token_mask(mask_q),
        .cmd_addr0(projection_opcode_q == OP_GATE_UP ? gate_up_addr_q :
                   projection_opcode_q == OP_DOWN ? down_addr_q : weight_addr_q),
        .cmd_addr1(64'd0), .cmd_addr2(64'd0), .cmd_addr3(64'd0),
        .cmd_hidden_blocks(blocks_q), .cmd_ffn_blocks(ffn_blocks_q),
        .cmd_q_heads(blocks_q == 64 ? 6'd16 : 6'd32),
        .cmd_kv_heads(4'd8), .cmd_head_dim(8'd128), .cmd_position_base(17'd0),
        .cmd_epsilon(epsilon_q), .cmd_vocab_rows(18'd0), .cmd_weight_fmt(2'd1),
        .cmd_emit_full_logits(1'b0), .cmd_q8_source_base(projection_base_q),
        .cmd_q8_dest_base(projection_dest_q),
        .read_cmd_valid(read_cmd_valid), .read_cmd_ready(read_cmd_ready),
        .read_cmd_base_addr(read_cmd_base_addr), .read_cmd_port_beats(read_cmd_port_beats),
        .read_cmd_port_mask(read_cmd_port_mask), .read_abort(read_abort),
        .read_data(read_data), .read_valid(read_valid), .read_ready(read_ready),
        .read_last(read_last), .read_error(read_error), .read_busy(read_busy),
        .read_done_valid(read_done_valid), .read_done_ready(read_done_ready),
        .read_done_error(read_done_error), .read_done_status(read_done_status),
        .q8_rd_req_valid(q8_rd_req_valid), .q8_rd_req_ready(q8_rd_req_ready),
        .q8_rd_req_wave(q8_rd_req_wave), .q8_rd_req_addr(q8_rd_req_addr),
        .q8_rd_rsp_valid(q8_rd_rsp_valid), .q8_rd_rsp_ready(q8_rd_rsp_ready),
        .q8_rd_rsp_data(q8_rd_rsp_data),
        .sink_cfg_valid(sink_cfg_valid), .sink_cfg_ready(sink_cfg_ready),
        .sink_cfg_mode(sink_cfg_mode), .sink_cfg_token_mask(sink_cfg_token_mask),
        .sink_cfg_hidden_dim(sink_cfg_hidden_dim), .sink_cfg_ffn_dim(sink_cfg_ffn_dim),
        .sink_cfg_q8_dest_base(sink_cfg_q8_dest_base),
        .sink_cfg_q_heads(sink_cfg_q_heads), .sink_cfg_kv_heads(sink_cfg_kv_heads),
        .sink_cfg_position_base(sink_cfg_position_base), .sink_cfg_epsilon(sink_cfg_epsilon),
        .sink_cfg_q_gamma_addr(sink_cfg_q_gamma_addr), .sink_cfg_k_gamma_addr(sink_cfg_k_gamma_addr),
        .sink_cfg_rope_addr(sink_cfg_rope_addr), .sink_abort_run(sink_abort_run),
        .sink_projection_armed(sink_projection_armed), .sink_proj_valid(sink_proj_valid),
        .sink_proj_ready(sink_proj_ready), .sink_proj_token(sink_proj_token),
        .sink_proj_row(sink_proj_row), .sink_proj_data_f32(sink_proj_data_f32),
        .sink_proj_last(sink_proj_last), .sink_done_valid(sink_done_valid),
        .sink_done_ready(sink_done_ready), .sink_done_error(sink_done_error),
        .sink_done_status(sink_done_status),
        .logits_valid(), .logits_ready(1'b1), .logits_row(), .logits_data(), .logits_last(),
        .result_valid(), .result_ready(1'b1), .result_token(), .result_logit(),
        .result_error(), .result_status(), .busy(), .done_valid(p_done_valid),
        .done_ready(projection_retire_ready), .done_error(p_done_error),
        .done_status(p_done_status), .derived_k(), .derived_m(), .derived_rowblocks(),
        .accepted_weight_beats(), .activation_wave_issues(), .metrics_probe()
    );

    projection_sink u_sink (
        .clk(clk), .rst_n(rst_n), .clear(clear),
        .cfg_valid(sink_cfg_valid), .cfg_ready(sink_cfg_ready), .cfg_mode(sink_cfg_mode),
        .cfg_token_mask(sink_cfg_token_mask), .cfg_hidden_dim(sink_cfg_hidden_dim),
        .cfg_ffn_dim(sink_cfg_ffn_dim), .cfg_q_heads(sink_cfg_q_heads),
        .cfg_q8_dest_base(sink_cfg_q8_dest_base),
        .cfg_kv_heads(sink_cfg_kv_heads), .cfg_position_base(sink_cfg_position_base),
        .cfg_epsilon(sink_cfg_epsilon), .cfg_q_gamma_addr(sink_cfg_q_gamma_addr),
        .cfg_k_gamma_addr(sink_cfg_k_gamma_addr), .cfg_rope_addr(sink_cfg_rope_addr),
        .abort_run(sink_abort_run), .projection_armed(sink_projection_armed), .busy(),
        .done_valid(sink_done_valid), .done_ready(sink_done_ready),
        .done_error(sink_done_error), .done_status(sink_done_status), .done_cycles(), .debug_state(),
        .gamma_req_valid(), .gamma_req_ready(1'b0), .gamma_req_addr(), .gamma_req_words(),
        .gamma_rsp_valid(1'b0), .gamma_rsp_ready(), .gamma_rsp_data(128'd0),
        .gamma_rsp_last(1'b0), .gamma_rsp_error(1'b0),
        .rope_req_valid(), .rope_req_ready(1'b0), .rope_req_addr(), .rope_req_position_base(),
        .rope_req_token_mask(), .rope_req_records(), .rope_rsp_valid(1'b0), .rope_rsp_ready(),
        .rope_rsp_data(256'd0), .rope_rsp_last(1'b0), .rope_rsp_error(1'b0),
        .proj_valid(sink_proj_valid), .proj_ready(sink_proj_ready), .proj_token(sink_proj_token),
        .proj_row(sink_proj_row), .proj_data_f32(sink_proj_data_f32), .proj_last(sink_proj_last),
        .query_wr_valid(), .query_wr_ready(1'b0), .query_wr_wave(), .query_wr_addr(),
        .query_wr_lane_mask(), .query_wr_data(),
        .newkv_wr_valid(), .newkv_wr_ready(1'b0), .newkv_wr_wave(), .newkv_wr_addr(),
        .newkv_wr_lane_mask(), .newkv_wr_data(),
        .q8_wr_valid(s_q8_wr_valid), .q8_wr_ready(projection_owner && q8_wr_ready),
        .q8_wr_wave(s_q8_wr_wave), .q8_wr_addr(s_q8_wr_addr),
        .q8_wr_lane_mask(s_q8_wr_lane_mask), .q8_wr_data(s_q8_wr_data),
        .leaf_q8_cfg_valid(s_q8_cfg_valid), .leaf_q8_cfg_ready(s_q8_cfg_ready),
        .leaf_q8_cfg_rows(s_q8_cfg_rows), .leaf_q8_cfg_lane_mask(s_q8_cfg_lane_mask),
        .leaf_q8_busy(s_q8_busy), .leaf_q8_in_valid(s_q8_in_valid),
        .leaf_q8_in_ready(s_q8_in_ready), .leaf_q8_in_data(s_q8_in_data),
        .leaf_q8_out_valid(s_q8_out_valid), .leaf_q8_out_ready(s_q8_out_ready),
        .leaf_q8_out_block(s_q8_out_block), .leaf_q8_out_data(s_q8_out_data),
        .leaf_q8_out_status(s_q8_out_status), .leaf_q8_out_last(s_q8_out_last),
        .r_rd_req_valid(s_r_req_valid), .r_rd_req_ready(s_r_req_ready),
        .r_rd_req_wave(s_r_req_wave), .r_rd_req_addr(s_r_req_addr),
        .r_rd_rsp_valid(r_rd_rsp_valid && projection_owner), .r_rd_rsp_ready(s_r_rsp_ready),
        .r_rd_rsp_data(r_rd_rsp_data), .r_rd_rsp_error(r_rd_rsp_error),
        .r_wr_valid(r_wr_valid), .r_wr_ready(r_wr_ready), .r_wr_wave(r_wr_wave),
        .r_wr_addr(r_wr_addr), .r_wr_lane_mask(r_wr_lane_mask), .r_wr_data(r_wr_data)
    );

    assign trace_valid = !clear && ((state_q == NORM_START && n_start_ready) ||
                                    (state_q == PROJ_START && p_cmd_ready));
    assign trace_pc = pc_q;
    assign trace_op = state_q == PROJ_START ? projection_opcode_q : norm_word0_q[2:0];

    // Clear cancels execution but retains the loaded recipe, as in production.
    always @(posedge clk) begin
        if (!rst_n) loaded_q <= 0;
        else if (load_valid && load_ready) begin
            program_words[load_index] <= load_data;
            loaded_q[load_index] <= 1'b1;
        end
    end
    always @(posedge clk) begin
        if (!rst_n || clear) begin
            state_q <= IDLE;
            pc_q <= 0;
            completed_q <= 0;
            validation_phase_q <= NEED_NORM;
            validated_projection_q <= 0;
            validation_query_q <= 0;
            validation_q8_q <= 0;
            blocks_q <= 0;
            ffn_blocks_q <= 0;
            mask_q <= 0;
            count_q <= 0;
            gamma_addr_q <= 0;
            weight_addr_q <= 0;
            gate_up_addr_q <= 0;
            down_addr_q <= 0;
            epsilon_q <= 0;
            cycles_q <= 0;
            status_q <= 0;
            norm_load_index_q <= 0;
            norm_split_q <= 0;
            norm_word0_q <= 0;
            norm_word1_q <= 0;
            projection_base_q <= 0;
            projection_dest_q <= 0;
            projection_opcode_q <= OP_END;
        end else begin
            if (state_q != IDLE && state_q != DONE) cycles_q <= cycles_q + 1'b1;
            case (state_q)
                IDLE: if (start_valid && start_ready) begin
                    blocks_q <= start_hidden_blocks;
                    ffn_blocks_q <= start_ffn_blocks;
                    mask_q <= 8'hff >> (4'd8 - start_token_count);
                    count_q <= start_token_count;
                    gamma_addr_q <= start_gamma_addr;
                    weight_addr_q <= start_weight_addr;
                    gate_up_addr_q <= start_gate_up_addr;
                    down_addr_q <= start_down_addr;
                    epsilon_q <= start_epsilon;
                    pc_q <= 0;
                    completed_q <= 0;
                    cycles_q <= 0;
                    validation_phase_q <= NEED_NORM;
                    validated_projection_q <= 0;
                    status_q <= shape_ok && (&loaded_q) ? 16'd0 : 16'h8001;
                    state_q <= shape_ok && (&loaded_q) ? VALIDATE : DONE;
                end
                VALIDATE: begin
                    if (!instruction_ok || (pc_q == 15 && instruction != 0)) begin
                        status_q <= 16'h8002;
                        state_q <= DONE;
                    end else begin
                        case (opcode)
                            OP_END: validation_phase_q <= ENDED;
                            OP_NORM_Q8, OP_PACK_Q8: begin
                                validation_phase_q <= NEED_PROJ;
                                validation_q8_q <= instruction[23:15];
                            end
                            OP_NORM_F32: begin
                                validation_phase_q <= NEED_PACK;
                                validation_query_q <= instruction[14:3];
                            end
                            OP_PROJECT, OP_DOWN: begin
                                validation_phase_q <= NEED_NORM;
                                validated_projection_q <= 1'b1;
                            end
                            OP_GATE_UP: begin
                                validation_phase_q <= NEED_DOWN;
                                validation_q8_q <= instruction[11:3];
                            end
                            default: ;
                        endcase
                        if (pc_q == 15) begin
                            pc_q <= 0;
                            state_q <= FETCH;
                        end else pc_q <= pc_q + 1'b1;
                    end
                end
                FETCH: begin
                    if (opcode == OP_END) state_q <= DONE;
                    else if (opcode == OP_PROJECT || opcode == OP_GATE_UP || opcode == OP_DOWN) begin
                        projection_base_q <= instruction[23:15];
                        projection_dest_q <= instruction[11:3];
                        projection_opcode_q <= opcode;
                        state_q <= PROJ_START;
                    end else begin
                        norm_word0_q <= instruction;
                        norm_word1_q <= opcode == OP_NORM_F32 ? program_words[pc_q + 4'd1] : 32'd0;
                        norm_split_q <= opcode == OP_NORM_F32;
                        norm_load_index_q <= 0;
                        state_q <= NORM_LOAD;
                    end
                end
                NORM_LOAD: if (n_load_ready) begin
                    if (norm_load_index_q == 3) state_q <= NORM_START;
                    else norm_load_index_q <= norm_load_index_q + 1'b1;
                end
                NORM_START: if (n_start_ready) state_q <= NORM_WAIT;
                NORM_WAIT: if (n_done_valid) begin
                    if (n_done_error) begin
                        status_q <= n_done_status;
                        state_q <= DONE;
                    end else begin
                        pc_q <= pc_q + (norm_split_q ? 4'd2 : 4'd1);
                        state_q <= FETCH;
                    end
                end
                PROJ_START: if (p_cmd_ready) state_q <= PROJ_WAIT;
                PROJ_WAIT: if (p_done_valid && projection_retire_ready) begin
                    if (p_done_error) begin
                        status_q <= 16'h4000 | {8'd0, p_done_status};
                        state_q <= DONE;
                    end else begin
                        if (projection_opcode_q != OP_GATE_UP)
                            completed_q <= completed_q + 1'b1;
                        pc_q <= pc_q + 1'b1;
                        state_q <= FETCH;
                    end
                end
                DONE: if (done_ready) state_q <= IDLE;
                default: state_q <= IDLE;
            endcase
        end
    end
endmodule
`default_nettype wire
