`timescale 1ns/1ps
`default_nettype none

// Real normalization, Q8 consumption, projection and residual feedback.
// Programs choose routing; this bench only supplies memory and checks results.
module scratch_projection_tb;
    reg clk = 0;
    always #1 clk = ~clk;
    reg rst_n = 0, clear = 0;
    reg load_valid = 0;
    wire load_ready;
    reg [3:0] load_index = 0;
    reg [31:0] load_data = 0;
    reg start_valid = 0;
    wire start_ready;
    reg [7:0] start_hidden_blocks = 64;
    reg [3:0] start_token_count = 1;
    wire [7:0] start_token_mask = 8'((1 << start_token_count) - 1);
    reg [63:0] start_weight_addr = 64'h8000;
    reg [9:0] start_ffn_blocks = 192;
    reg [63:0] start_gate_up_addr = 64'h100000, start_down_addr = 64'h200000;
    reg ffn_mode = 0;
    wire [3:0] debug_state, debug_pc, completed_projections, trace_pc;
    wire [2:0] trace_op;
    wire trace_valid;
    reg [63:0] start_gamma_addr = 64'h1000;
    reg [31:0] start_epsilon = 32'h3727c5ac;
    wire done_valid, done_error, busy;
    reg done_ready = 0;
    wire [15:0] done_status;
    wire [31:0] done_cycles;
    wire gamma_req_valid, gamma_req_ready, gamma_rsp_valid, gamma_rsp_ready;
    wire [63:0] gamma_req_addr;
    wire [10:0] gamma_req_words;
    wire [127:0] gamma_rsp_data;
    wire gamma_rsp_last;
    wire gamma_rsp_error = 0;
    wire r_rd_req_valid, r_rd_req_ready, r_rd_req_wave;
    wire [11:0] r_rd_req_addr;
    wire r_rd_rsp_valid, r_rd_rsp_ready;
    wire [127:0] r_rd_rsp_data;
    wire r_rd_rsp_error = 0;
    wire query_wr_valid, query_wr_ready, query_wr_wave;
    wire [11:0] query_wr_addr;
    wire [3:0] query_wr_lane_mask;
    wire [127:0] query_wr_data;
    wire query_rd_req_valid, query_rd_req_ready, query_rd_req_wave;
    wire [11:0] query_rd_req_addr;
    wire query_rd_rsp_valid, query_rd_rsp_ready;
    wire [127:0] query_rd_rsp_data;
    wire q8_wr_valid, q8_wr_ready, q8_wr_wave;
    wire [8:0] q8_wr_addr;
    wire [3:0] q8_wr_lane_mask;
    wire [1087:0] q8_wr_data;

    wire r_wr_valid, r_wr_ready, r_wr_wave;
    wire [11:0] r_wr_addr;
    wire [3:0] r_wr_lane_mask;
    wire [127:0] r_wr_data;
    wire q8_rd_req_valid, q8_rd_req_ready, q8_rd_req_wave;
    wire [8:0] q8_rd_req_addr;
    wire q8_rd_rsp_valid, q8_rd_rsp_ready;
    wire [1087:0] q8_rd_rsp_data;
    wire read_cmd_valid, read_cmd_ready, read_abort;
    wire [63:0] read_cmd_base_addr;
    wire [31:0] read_cmd_port_beats;
    wire [3:0] read_cmd_port_mask;
    wire [511:0] read_data;
    wire read_valid, read_ready, read_last, read_busy, read_done_valid, read_done_ready;
    reg read_error = 0;
    wire read_done_error = 0;
    wire [7:0] read_done_status = 0;

    scratch_projection_engine dut (.*);

    reg initializing = 0;
    reg init_valid = 0, init_wave = 0;
    reg [11:0] init_addr = 0;
    reg [127:0] init_r_data = 0;
    localparam [31:0] QUERY_CANARY = 32'h4a123abc;
    localparam [271:0] Q8_CANARY = {16'h3555, {32{8'h5a}}};
    wire arena_r_req_ready, arena_r_rsp_valid;
    wire arena_query_wr_ready, arena_query_req_ready, arena_query_rsp_valid;
    wire arena_q8_wr_ready, arena_q8_req_ready, arena_q8_rsp_valid, arena_r_wr_ready;
    reg stalls = 0, run_active = 0;
    integer phase = 0;
    wire r_req_gate = !stalls || (phase % 7 != 2);
    reg hold_r_responses = 0;
    wire r_rsp_gate = !hold_r_responses && (!stalls || (phase % 5 != 1));
    integer last_row_stalls [0:1];
    wire hold_last_query_row = stalls && query_wr_valid &&
        integer'(query_wr_addr) == query_base + rows - 1 &&
        last_row_stalls[integer'(query_wr_wave)] < 4;
    wire query_wr_gate = (!stalls || (phase % 5 != 3)) && !hold_last_query_row;
    wire query_req_gate = !stalls || (phase % 7 != 4);
    wire query_rsp_gate = !stalls || (phase % 5 != 2);
    reg hold_q8_responses = 0;
    wire q8_req_gate = !stalls || phase % 7 != 4;
    wire q8_rsp_gate = !hold_q8_responses && (!stalls || phase % 5 != 2);
    wire r_wr_gate = !stalls || phase % 7 != 3;
    assign r_wr_ready = arena_r_wr_ready && r_wr_gate;
    assign q8_rd_req_ready = arena_q8_req_ready && q8_req_gate;
    assign q8_rd_rsp_valid = arena_q8_rsp_valid && q8_rsp_gate;
    wire q8_wr_gate = !stalls || (phase % 7 != 1);
    assign r_rd_req_ready = arena_r_req_ready && r_req_gate;
    assign r_rd_rsp_valid = arena_r_rsp_valid && r_rsp_gate;
    assign query_wr_ready = arena_query_wr_ready && query_wr_gate;
    assign query_rd_req_ready = arena_query_req_ready && query_req_gate;
    assign query_rd_rsp_valid = arena_query_rsp_valid && query_rsp_gate;
    assign q8_wr_ready = arena_q8_wr_ready && q8_wr_gate;

    resident_arenas arenas (
        .clk(clk), .rst_n(rst_n), .clear(clear),
        .r_wr_valid(initializing ? init_valid : r_wr_valid && r_wr_gate), .r_wr_ready(arena_r_wr_ready),
        .r_wr_wave(initializing ? init_wave : r_wr_wave),
        .r_wr_addr(initializing ? init_addr : r_wr_addr),
        .r_wr_lane_mask(initializing ? 4'hf : r_wr_lane_mask),
        .r_wr_data(initializing ? init_r_data : r_wr_data),
        .r_rd_req_valid(r_rd_req_valid && r_req_gate),
        .r_rd_req_ready(arena_r_req_ready), .r_rd_req_wave(r_rd_req_wave),
        .r_rd_req_addr(r_rd_req_addr), .r_rd_rsp_valid(arena_r_rsp_valid),
        .r_rd_rsp_ready(r_rd_rsp_ready && r_rsp_gate), .r_rd_rsp_data(r_rd_rsp_data),
        .query_wr_valid(initializing ? init_valid : query_wr_valid && query_wr_gate),
        .query_wr_ready(arena_query_wr_ready),
        .query_wr_wave(initializing ? init_wave : query_wr_wave),
        .query_wr_addr(initializing ? init_addr : query_wr_addr),
        .query_wr_lane_mask(initializing ? 4'hf : query_wr_lane_mask),
        .query_wr_data(initializing ? {4{QUERY_CANARY}} : query_wr_data),
        .query_rd_req_valid(query_rd_req_valid && query_req_gate),
        .query_rd_req_ready(arena_query_req_ready), .query_rd_req_wave(query_rd_req_wave),
        .query_rd_req_addr(query_rd_req_addr), .query_rd_rsp_valid(arena_query_rsp_valid),
        .query_rd_rsp_ready(query_rd_rsp_ready && query_rsp_gate),
        .query_rd_rsp_data(query_rd_rsp_data),
        .q8_wr_valid(initializing ? init_valid && (init_addr < 512) : q8_wr_valid && q8_wr_gate),
        .q8_wr_ready(arena_q8_wr_ready),
        .q8_wr_wave(initializing ? init_wave : q8_wr_wave),
        .q8_wr_addr(initializing ? init_addr[8:0] : q8_wr_addr),
        .q8_wr_lane_mask(initializing ? 4'hf : q8_wr_lane_mask),
        .q8_wr_data(initializing ? {4{Q8_CANARY}} : q8_wr_data),
        .q8_rd_req_valid(q8_rd_req_valid && q8_req_gate), .q8_rd_req_ready(arena_q8_req_ready),
        .q8_rd_req_wave(q8_rd_req_wave), .q8_rd_req_addr(q8_rd_req_addr),
        .q8_rd_rsp_valid(arena_q8_rsp_valid), .q8_rd_rsp_ready(q8_rd_rsp_ready && q8_rsp_gate),
        .q8_rd_rsp_data(q8_rd_rsp_data),
        .newkv_wr_valid(1'b0), .newkv_wr_ready(), .newkv_wr_wave(1'b0),
        .newkv_wr_addr(11'd0), .newkv_wr_lane_mask(4'd0), .newkv_wr_data(64'd0),
        .newkv_rd_req_valid(1'b0), .newkv_rd_req_ready(), .newkv_rd_req_wave(1'b0),
        .newkv_rd_req_addr(11'd0), .newkv_rd_rsp_valid(),
        .newkv_rd_rsp_ready(1'b1), .newkv_rd_rsp_data()
    );

    integer seed = 0;
    function automatic [31:0] source_value(input integer row, lane, wave, fixture);
        reg [31:0] magnitude;
        integer n;
        begin
            n = row + row / 32 + lane * 3 + wave * 5 + fixture;
            case (n % 8)
                0: magnitude = 32'h3e800000; // .25
                1: magnitude = 32'h3f000000; // .5
                2: magnitude = 32'h3f400000; // .75
                3: magnitude = 32'h3f800000; // 1
                4: magnitude = 32'h3fa00000; // 1.25
                5: magnitude = 32'h3fc00000; // 1.5
                6: magnitude = 32'h3fe00000; // 1.75
                default: magnitude = 32'h40000000; // 2
            endcase
            source_value = magnitude | (((row + lane + wave + fixture) % 3 == 0) ? 32'h80000000 : 0);
        end
    endfunction
    function automatic [31:0] gamma_value(input integer row, fixture);
        reg [31:0] magnitude;
        begin
            case ((row / 3 + fixture) % 4)
                0: magnitude = 32'h3f000000;
                1: magnitude = 32'h3f800000;
                2: magnitude = 32'h3fc00000;
                default: magnitude = 32'h40000000;
            endcase
            gamma_value = magnitude | (((row + fixture) % 5 == 0) ? 32'h80000000 : 0);
        end
    endfunction
    function automatic integer waves(input [7:0] mask);
        waves = ((|mask[3:0]) ? 1 : 0) + ((|mask[7:4]) ? 1 : 0);
    endfunction
    function automatic integer tokens(input [7:0] mask);
        integer i;
        begin
            tokens = 0;
            for (i = 0; i < 8; i = i + 1) tokens = tokens + integer'(mask[i]);
        end
    endfunction

    reg gamma_active = 0;
    integer gamma_index = 0, gamma_words = 0;
    assign gamma_req_ready = !gamma_active && (!stalls || phase % 3 != 1);
    assign gamma_rsp_valid = gamma_active && (!stalls || phase % 5 != 3);
    assign gamma_rsp_data = {
        gamma_value(gamma_index*4+3, seed), gamma_value(gamma_index*4+2, seed),
        gamma_value(gamma_index*4+1, seed), gamma_value(gamma_index*4, seed)};
    assign gamma_rsp_last = gamma_active && (gamma_index + 1 == gamma_words);
    always @(posedge clk) begin
        if (!rst_n || clear) begin
            gamma_active <= 0;
            gamma_index <= 0;
            gamma_words <= 0;
        end else begin
            if (gamma_req_valid && gamma_req_ready) begin
                gamma_active <= 1;
                gamma_index <= 0;
                gamma_words <= integer'(gamma_req_words);
                if (gamma_req_addr != 64'h1000 || integer'(gamma_req_words) != integer'(start_hidden_blocks)*8)
                    $fatal(1, "gamma transfer geometry mismatch");
            end
            if (gamma_rsp_valid && gamma_rsp_ready) begin
                gamma_index <= gamma_index + 1;
                if (gamma_rsp_last) gamma_active <= 0;
            end
        end
    end

    reg [31:0] recipes [0:255];
    reg [31:0] loaded_program [0:15];
    reg [127:0] golden_norm [0:2][0:1][0:4095];
    reg [1087:0] golden_q8 [0:2][0:1][0:127];
    reg [127:0] golden_residual [0:2][0:1][0:4095];
    reg [31:0] golden_projection [0:2][0:7][0:4095];
    reg [31:0] golden_gate_projection [0:2][0:7][0:24575];
    reg [127:0] golden_swiglu [0:2][0:1][0:12287];
    reg [1087:0] golden_ffn_q8 [0:2][0:1][0:383];
    reg [127:0] expected_r [0:1][0:4095];
    reg [127:0] expected_query [0:1][0:4095];
    reg [1087:0] expected_q8 [0:1][0:511];
    integer rows = 2048, blocks = 64, passes = 2;
    integer ffn_rows = 6144, ffn_blocks = 192;
    integer projection_opcode = 4, matrix_k = 2048, matrix_m = 2048;
    integer ffn_base = 128, normalized_base = 0;
    integer query_base = 0, q8_base = 0, trace_next_pc = 0, trace_count = 0;
    wire [3:0] current_round = completed_projections;
    reg split_mode = 0, projection_active = 0, capture_golden = 0;
    reg checking_numeric = 0, skip_reload = 0;
    integer gamma_requests = 0, gamma_beats = 0, weight_commands = 0, weight_beats = 0;
    integer r_norm_reads [0:2], r_residual_reads [0:2], r_writes [0:2];
    integer query_writes [0:2], query_reads [0:2], q8_writes [0:2], q8_reads [0:2];
    integer norm_next [0:2][0:1], query_next_write [0:2][0:1], query_next_read [0:2][0:1];
    integer q8_next_write [0:2][0:1], projection_outputs [0:2];
    integer ffn_next_write [0:2][0:1], swiglu_next [0:2][0:1];
    integer gate_outputs [0:2], gate_q8_reads [0:2], ffn_q8_writes [0:2];
    integer live_input_writes [0:2], simultaneous_q8 [0:2];
    integer peak_live_blocks = 0, peak_q8_address = 0;

    // Deterministic nonzero Q1 matrix. Signs depend on absolute row and K
    // coordinate; scales vary by row and128-coordinate packed weight block.
    function automatic bit weight_positive(input integer row, k);
        weight_positive = (((row*37) ^ (k*19) ^ ((k/32)*7) ^ ((row/16)*13) ^
            (projection_opcode == 6 ? 113 : 0)) % 17) < 8;
    endfunction
    function automatic [15:0] weight_scale(input integer row, kblock);
        case ((row + kblock + (projection_opcode == 6 ? 1 : 0)) % 3)
            0: weight_scale = 16'h2000; // 1/128
            1: weight_scale = 16'h2400; // 1/64
            default: weight_scale = 16'h2800; // 1/32
        endcase
    endfunction
    function automatic [511:0] weight_payload(input integer index);
        integer rowblock, kblock, part, lane, element;
        reg [511:0] value;
        begin
            rowblock = index / ((matrix_k/128)*5);
            kblock = (index/5) % (matrix_k/128);
            part = index % 5;
            value = 0;
            for (lane = 0; lane < 16; lane = lane + 1) begin
                if (part == 0) begin
                    value[lane*32 +: 16] = weight_scale(rowblock*16+lane, kblock);
                    value[lane*32+16 +: 16] = weight_scale(rowblock*16+lane, kblock);
                end else for (element = 0; element < 32; element = element + 1)
                    value[lane*32+element] = weight_positive(rowblock*16+lane, kblock*128+(part-1)*32+element);
            end
            weight_payload = value;
        end
    endfunction

    // Independent integer oracle: exact FP16 decomposition and dot products,
    // one104-bit sum at2^-48, then truncation into FP32. No DUT arithmetic or
    // host floating-point quantizer participates in this expected result.
    function automatic [31:0] projection_oracle(input integer pass, row, token);
        integer qb, element, dot, quant, a_sig, w_sig, a_exp, w_exp, shift, msb, exponent;
        reg [15:0] a_scale, w_scale;
        reg [271:0] activation_record;
        reg signed [103:0] accumulator, term;
        reg [103:0] magnitude, normalized;
        reg sign;
        begin
            accumulator = 0;
            for (qb = 0; qb < matrix_k/32; qb = qb + 1) begin
                activation_record = projection_opcode == 6 ?
                    golden_ffn_q8[pass][token/4][qb][(token%4)*272 +: 272] :
                    golden_q8[pass][token/4][qb][(token%4)*272 +: 272];
                dot = 0;
                for (element = 0; element < 32; element = element + 1) begin
                    quant = integer'($signed(activation_record[element*8 +: 8]));
                    dot = dot + (weight_positive(row, qb*32+element) ? quant : -quant);
                end
                a_scale = activation_record[256 +: 16];
                w_scale = weight_scale(row, qb/4);
                a_sig = integer'(a_scale[9:0]) + (a_scale[14:10] == 0 ? 0 : 1024);
                w_sig = integer'(w_scale[9:0]) + (w_scale[14:10] == 0 ? 0 : 1024);
                if (a_scale[15]) a_sig = -a_sig;
                if (w_scale[15]) w_sig = -w_sig;
                a_exp = a_scale[14:10] == 0 ? -24 : integer'(a_scale[14:10])-25;
                w_exp = w_scale[14:10] == 0 ? -24 : integer'(w_scale[14:10])-25;
                shift = a_exp + w_exp + 48;
                term = 104'(dot);
                term = term * a_sig * w_sig;
                accumulator = accumulator + (term <<< shift);
            end
            sign = accumulator[103];
            magnitude = sign ? -accumulator : accumulator;
            msb = 0;
            for (element = 0; element < 104; element = element + 1)
                if (magnitude[element]) msb = element;
            normalized = msb >= 23 ? magnitude >> (msb-23) : magnitude << (23-msb);
            exponent = msb - 48 + 127;
            if (magnitude == 0) projection_oracle = 0;
            else if (exponent <= 0) projection_oracle = {sign, 31'd0};
            else if (exponent >= 255) projection_oracle = {sign, 8'hfe, 23'h7fffff};
            else projection_oracle = {sign, 8'(exponent), normalized[22:0]};
        end
    endfunction

    reg reader_active = 0, reader_done = 0;
    integer reader_index = 0, reader_length = 0;
    assign read_cmd_ready = !reader_active && !reader_done && (!stalls || phase % 5 != 2);
    assign read_valid = reader_active && (!stalls || phase % 7 != 5);
    assign read_data = weight_payload(reader_index);
    assign read_last = reader_active && reader_index+1 == reader_length;
    assign read_busy = reader_active;
    assign read_done_valid = reader_done;
    always @(posedge clk) begin
        if (!rst_n || clear || read_abort) begin
            reader_active <= 0; reader_done <= 0; reader_index <= 0; reader_length <= 0;
        end else begin
            if (read_cmd_valid && read_cmd_ready) begin
                if (read_cmd_base_addr != (projection_opcode == 5 ? start_gate_up_addr :
                    projection_opcode == 6 ? start_down_addr : start_weight_addr) || read_cmd_port_mask != 4'hf ||
                    integer'(read_cmd_port_beats) != (matrix_m/16)*(matrix_k/128)*5)
                    $fatal(1, "packed reader command mismatch");
                reader_active <= 1; reader_index <= 0; reader_length <= integer'(read_cmd_port_beats);
            end
            if (read_valid && read_ready) begin
                reader_index <= reader_index + 1;
                if (read_last) begin reader_active <= 0; reader_done <= 1; end
            end
            if (read_done_valid && read_done_ready) reader_done <= 0;
        end
    end

    reg [127:0] r_response_expected [0:15];
    reg [1087:0] q8_response_expected [0:15];
    integer r_request_count = 0, r_response_count = 0, q8_request_count = 0, q8_response_count = 0;
    integer p, w, lane, index, expected_addr, expected_wave, expected_token;
    reg [31:0] expected_projection_value;
    always @(posedge clk) begin
        if (run_active && !clear) begin
            phase <= phase + 1;
            p = integer'(current_round);
            if (trace_valid) begin
                if (integer'(trace_pc) != trace_next_pc || trace_op != loaded_program[integer'(trace_pc)][2:0] || p >= passes)
                    $fatal(1, "program launch trace mismatch pc=%0d expected=%0d op=%0d", trace_pc, trace_next_pc, trace_op);
                trace_count = trace_count + 1;
                if (trace_op == 1 || trace_op == 2) begin
                    if (p != 0 && (r_writes[p-1] != rows*waves(start_token_mask) ||
                        projection_outputs[p-1] != rows*integer'(start_token_count)))
                        $fatal(1, "scratch reuse started before prior projection/residual completion");
                    if (q8_request_count != q8_response_count || r_request_count != r_response_count)
                        $fatal(1, "scratch owner changed with outstanding read responses");
                    projection_active = 0;
                    projection_opcode = 0;
                    split_mode = trace_op == 2;
                    query_base = integer'(loaded_program[integer'(trace_pc)][14:3]);
                    q8_base = integer'(loaded_program[integer'(trace_pc)+(split_mode ? 1 : 0)][23:15]);
                    normalized_base = q8_base;
                    trace_next_pc = integer'(trace_pc) + (split_mode ? 2 : 1);
                    last_row_stalls[0] = 0; last_row_stalls[1] = 0;
                end else if (trace_op == 4 || trace_op == 5) begin
                    if (q8_writes[p] != blocks*waves(start_token_mask) ||
                        query_writes[p] != (split_mode ? rows*waves(start_token_mask) : 0) ||
                        query_reads[p] != query_writes[p])
                        $fatal(1, "projection started before full Q8 production");
                    if (integer'(loaded_program[integer'(trace_pc)][23:15]) != q8_base)
                        $fatal(1, "projection source does not match produced Q8 view");
                    projection_active = 1;
                    projection_opcode = integer'(trace_op);
                    matrix_k = rows;
                    matrix_m = trace_op == 5 ? 2*ffn_rows : rows;
                    if (trace_op == 5) begin
                        if (!ffn_mode) $fatal(1, "unexpected FFN opcode in O experiment");
                        ffn_base = integer'(loaded_program[integer'(trace_pc)][11:3]);
                        if (!(normalized_base+blocks <= ffn_base || ffn_base+ffn_blocks <= normalized_base))
                            $fatal(1, "overlapping live GateUp input/output admitted");
                        peak_live_blocks = blocks+ffn_blocks;
                        if (normalized_base+blocks > peak_q8_address) peak_q8_address = normalized_base+blocks;
                        if (ffn_base+ffn_blocks > peak_q8_address) peak_q8_address = ffn_base+ffn_blocks;
                    end
                    trace_next_pc = integer'(trace_pc) + 1;
                end else if (trace_op == 6) begin
                    if (!ffn_mode || projection_opcode != 5 ||
                        gate_outputs[p] != 2*ffn_rows*integer'(start_token_count) ||
                        ffn_q8_writes[p] != ffn_blocks*waves(start_token_mask) ||
                        q8_request_count != q8_response_count ||
                        integer'(loaded_program[integer'(trace_pc)][23:15]) != ffn_base)
                        $fatal(1, "Down started before GateUp output was complete and drained");
                    projection_opcode = 6;
                    q8_base = ffn_base;
                    matrix_k = ffn_rows; matrix_m = rows;
                    trace_next_pc = integer'(trace_pc)+1;
                end else $fatal(1, "unexpected trace opcode");
            end
            if (gamma_req_valid && gamma_req_ready) gamma_requests = gamma_requests + 1;
            if (gamma_rsp_valid && gamma_rsp_ready) gamma_beats = gamma_beats + 1;
            if (read_cmd_valid && read_cmd_ready) weight_commands = weight_commands + 1;
            if (read_valid && read_ready) weight_beats = weight_beats + 1;
            if (hold_last_query_row) last_row_stalls[integer'(query_wr_wave)] = last_row_stalls[integer'(query_wr_wave)] + 1;

            if (r_rd_req_valid && r_rd_req_ready) begin
                if (p >= passes) $fatal(1, "R read after last pass");
                if (projection_active) begin
                    if (projection_opcode == 5) $fatal(1, "GateUp unexpectedly read residual");
                    index = r_residual_reads[p];
                    expected_addr = (index/(16*waves(start_token_mask)))*16 + index%16;
                    expected_wave = (index/16) % waves(start_token_mask);
                    r_residual_reads[p] = r_residual_reads[p] + 1;
                end else begin
                    index = r_norm_reads[p];
                    expected_addr = index % rows;
                    expected_wave = index/(3*rows);
                    r_norm_reads[p] = r_norm_reads[p] + 1;
                end
                if (integer'(r_rd_req_addr) != expected_addr || integer'(r_rd_req_wave) != expected_wave)
                    $fatal(1, "R source order mismatch projection=%0d round=%0d addr=%0d/%0d wave=%0d/%0d", projection_active, p, r_rd_req_addr, expected_addr, r_rd_req_wave, expected_wave);
                r_response_expected[r_request_count%16] = expected_r[integer'(r_rd_req_wave)][integer'(r_rd_req_addr)];
                r_request_count = r_request_count + 1;
            end
            if (r_rd_rsp_valid && r_rd_rsp_ready) begin
                if (r_response_count >= r_request_count || r_rd_rsp_data !== r_response_expected[r_response_count%16])
                    $fatal(1, "R response differs from latest committed residual");
                r_response_count = r_response_count + 1;
            end
            if (checking_numeric && dut.u_norm.u_norm.leaf_q8_in_valid && dut.u_norm.u_norm.leaf_q8_in_ready) begin
                w = integer'(dut.u_norm.n_q8_wr_wave);
                if (split_mode || projection_active || norm_next[p][w] >= rows) $fatal(1, "unexpected normalized leaf");
                if (capture_golden) golden_norm[p][w][norm_next[p][w]] = dut.u_norm.u_norm.leaf_q8_in_data;
                else if (dut.u_norm.u_norm.leaf_q8_in_data !== golden_norm[p][w][norm_next[p][w]])
                    $fatal(1, "fused normalized FP32 mismatch pass=%0d wave=%0d row=%0d", p, w, norm_next[p][w]);
                norm_next[p][w] = norm_next[p][w] + 1;
            end
            if (query_wr_valid && query_wr_ready) begin
                w = integer'(query_wr_wave); index = query_next_write[p][w];
                if (!split_mode || projection_active || integer'(query_wr_addr) != query_base+index || index >= rows ||
                    query_wr_lane_mask != (query_wr_wave ? start_token_mask[7:4] : start_token_mask[3:0]))
                    $fatal(1, "Query scratch write order/view mismatch");
                if (checking_numeric && query_wr_data !== golden_norm[p][w][index]) $fatal(1, "split FP32 materialization mismatch");
                for (lane = 0; lane < 4; lane = lane + 1)
                    if (query_wr_lane_mask[lane]) expected_query[w][query_base+index][lane*32 +: 32] = query_wr_data[lane*32 +: 32];
                query_next_write[p][w] = index+1; query_writes[p] = query_writes[p]+1;
            end
            if (query_rd_req_valid && query_rd_req_ready) begin
                w = integer'(query_rd_req_wave); index = query_next_read[p][w];
                if (!split_mode || projection_active || integer'(query_rd_req_addr) != query_base+index || index >= rows ||
                    query_writes[p] != rows*waves(start_token_mask)) $fatal(1, "Query full-vector barrier/read view mismatch");
                query_next_read[p][w] = index+1; query_reads[p] = query_reads[p]+1;
            end
            if (q8_wr_valid && q8_wr_ready) begin
                w = integer'(q8_wr_wave);
                index = projection_opcode == 5 ? ffn_next_write[p][w] : q8_next_write[p][w];
                if ((projection_active && projection_opcode != 5) ||
                    integer'(q8_wr_addr) != (projection_opcode == 5 ? ffn_base : q8_base)+index ||
                    index >= (projection_opcode == 5 ? ffn_blocks : blocks) ||
                    q8_wr_lane_mask != (q8_wr_wave ? start_token_mask[7:4] : start_token_mask[3:0]))
                    $fatal(1, "Q8 producer destination/ownership mismatch");
                if (projection_opcode == 5) begin
                    if (integer'(q8_wr_addr) >= normalized_base && integer'(q8_wr_addr) < normalized_base+blocks)
                        $fatal(1, "GateUp overwrote its live normalized input");
                    if (gate_q8_reads[p] < (2*ffn_rows/16)*blocks*waves(start_token_mask))
                        live_input_writes[p] = live_input_writes[p]+1;
                    if (q8_rd_req_valid && q8_rd_req_ready) simultaneous_q8[p] = simultaneous_q8[p]+1;
                end
                if (checking_numeric) begin
                    if (projection_opcode == 5) begin
                        if (capture_golden) golden_ffn_q8[p][w][index] = q8_wr_data;
                        else if (q8_wr_data !== golden_ffn_q8[p][w][index]) $fatal(1, "SwiGLU Q8 placement mismatch pass=%0d block=%0d", p,index);
                    end else begin
                        if (capture_golden) golden_q8[p][w][index] = q8_wr_data;
                        else if (q8_wr_data !== golden_q8[p][w][index]) $fatal(1, "Q8 numeric mismatch pass=%0d", p);
                    end
                end
                for (lane = 0; lane < 4; lane = lane + 1) begin
                    if (q8_wr_lane_mask[lane]) begin
                        if (checking_numeric && q8_wr_data[lane*272+256 +: 16] == 0) $fatal(1, "nonzero fixture became zero Q8");
                        expected_q8[w][integer'(q8_wr_addr)][lane*272 +: 272] = q8_wr_data[lane*272 +: 272];
                    end else if (q8_wr_data[lane*272 +: 272] !== 0) $fatal(1, "inactive Q8 lane nonzero");
                end
                if (projection_opcode == 5) begin ffn_next_write[p][w] = index+1; ffn_q8_writes[p] = ffn_q8_writes[p]+1; end
                else begin q8_next_write[p][w] = index+1; q8_writes[p] = q8_writes[p]+1; end
            end
            // The production fused SwiGLU-to-Q8 boundary is compared separately
            // so quantization cannot conceal FP32 changes when views move.
            if (ffn_mode && dut.u_sink.leaf_q8_in_valid && dut.u_sink.leaf_q8_in_ready) begin
                w = integer'(dut.u_sink.wave_q); index = swiglu_next[p][w];
                if (projection_opcode != 5 || index >= ffn_rows) $fatal(1, "unexpected SwiGLU stream");
                for (lane = 0; lane < 4; lane = lane+1) if (start_token_mask[w*4+lane] && checking_numeric) begin
                    if (capture_golden) golden_swiglu[p][w][index][lane*32 +: 32] = dut.u_sink.leaf_q8_in_data[lane*32 +: 32];
                    else if (dut.u_sink.leaf_q8_in_data[lane*32 +: 32] !== golden_swiglu[p][w][index][lane*32 +: 32])
                        $fatal(1, "SwiGLU FP32 placement mismatch");
                end
                swiglu_next[p][w] = index+1;
            end
            if (q8_rd_req_valid && q8_rd_req_ready) begin
                index = projection_opcode == 5 ? gate_q8_reads[p] : q8_reads[p];
                expected_addr = q8_base + (index/waves(start_token_mask))%(matrix_k/32);
                expected_wave = index%waves(start_token_mask);
                if (!projection_active || integer'(q8_rd_req_addr) != expected_addr || integer'(q8_rd_req_wave) != expected_wave)
                    $fatal(1, "projection Q8 source/order mismatch pass=%0d got=%0d/%0d expected=%0d/%0d", p, q8_rd_req_addr, q8_rd_req_wave, expected_addr, expected_wave);
                q8_response_expected[q8_request_count%16] = expected_q8[expected_wave][expected_addr];
                q8_request_count = q8_request_count+1;
                if (projection_opcode == 5) gate_q8_reads[p] = gate_q8_reads[p]+1;
                else q8_reads[p] = q8_reads[p]+1;
            end
            if (q8_rd_rsp_valid && q8_rd_rsp_ready) begin
                if (q8_response_count >= q8_request_count || q8_rd_rsp_data !== q8_response_expected[q8_response_count%16])
                    $fatal(1, "Q8 response differs from current scratch generation");
                q8_response_count = q8_response_count+1;
            end
            if (dut.sink_proj_valid && dut.sink_proj_ready) begin
                index = projection_opcode == 5 ? gate_outputs[p] : projection_outputs[p];
                expected_addr = (index/(16*integer'(start_token_count)))*16 + index%16;
                expected_token = (index/16)%integer'(start_token_count);
                if (!projection_active || integer'(dut.sink_proj_row) != expected_addr ||
                    integer'(dut.sink_proj_token) != expected_token ||
                    dut.sink_proj_last != (index+1 == matrix_m*integer'(start_token_count)))
                    $fatal(1, "projection output order/frame mismatch");
                if (checking_numeric) begin
                    if (capture_golden) begin
                        expected_projection_value = projection_oracle(p, expected_addr, expected_token);
                        if (projection_opcode == 5) golden_gate_projection[p][expected_token][expected_addr] = expected_projection_value;
                        else golden_projection[p][expected_token][expected_addr] = expected_projection_value;
                    end else expected_projection_value = projection_opcode == 5 ?
                        golden_gate_projection[p][expected_token][expected_addr] : golden_projection[p][expected_token][expected_addr];
                    if (dut.sink_proj_data_f32 !== expected_projection_value)
                        $fatal(1, "independent projection oracle mismatch pass=%0d row=%0d token=%0d got=%h want=%h", p, expected_addr, expected_token, dut.sink_proj_data_f32, expected_projection_value);
                end
                if (projection_opcode == 5) gate_outputs[p] = index+1;
                else projection_outputs[p] = index+1;
            end
            if (r_wr_valid && r_wr_ready) begin
                index = r_writes[p];
                expected_addr = (index/(16*waves(start_token_mask)))*16 + index%16;
                expected_wave = (index/16)%waves(start_token_mask);
                if (!projection_active || projection_opcode == 5 || integer'(r_wr_addr) != expected_addr || integer'(r_wr_wave) != expected_wave ||
                    r_wr_lane_mask != (r_wr_wave ? start_token_mask[7:4] : start_token_mask[3:0]))
                    $fatal(1, "residual write order/view mismatch");
                if (checking_numeric) begin
                    if (capture_golden) golden_residual[p][expected_wave][expected_addr] = r_wr_data;
                    else if (r_wr_data !== golden_residual[p][expected_wave][expected_addr])
                        $fatal(1, "residual feedback differs from fused baseline pass=%0d row=%0d", p, expected_addr);
                end
                for (lane = 0; lane < 4; lane = lane + 1)
                    if (r_wr_lane_mask[lane]) expected_r[expected_wave][expected_addr][lane*32 +: 32] = r_wr_data[lane*32 +: 32];
                    else if (r_wr_data[lane*32 +: 32] !== 0) $fatal(1, "inactive residual wire lane nonzero");
                r_writes[p] = index+1;
            end
            if (r_request_count-r_response_count > 2 || q8_request_count-q8_response_count > 2)
                $fatal(1, "real arena outstanding capacity exceeded");
        end
    end

    reg check_memory = 0;
    genvar memory_lane;
    generate for (memory_lane = 0; memory_lane < 4; memory_lane = memory_lane+1) begin : memory_checks
        integer address, wave;
        always @(posedge clk) if (check_memory) begin
            for (wave = 0; wave < 2; wave = wave+1) begin
                for (address = 0; address < 4096; address = address+1) begin
                    if (arenas.g_lane[memory_lane].u_r.mem[address][wave*32 +: 32] !== expected_r[wave][address][memory_lane*32 +: 32])
                        $fatal(1, "residual RAM/canary mismatch");
                    if (arenas.g_lane[memory_lane].u_query.mem[address][wave*32 +: 32] !== expected_query[wave][address][memory_lane*32 +: 32])
                        $fatal(1, "Query RAM/canary mismatch");
                end
                for (address = 0; address < 512; address = address+1)
                    if (arenas.g_lane[memory_lane].u_q8.mem[wave*512+address] !== expected_q8[wave][address][memory_lane*272 +: 272])
                        $fatal(1, "Q8 RAM/canary mismatch");
            end
        end
    end endgenerate

    reg r_was_blocked = 0, q8_was_blocked = 0, query_was_blocked = 0;
    reg [144:0] held_r, held_query;
    reg [1101:0] held_q8;
    always @(posedge clk) begin
        if (!rst_n || clear || !run_active) begin
            r_was_blocked <= 0; q8_was_blocked <= 0; query_was_blocked <= 0;
        end else begin
            if (r_was_blocked && (!r_wr_valid || {r_wr_wave,r_wr_addr,r_wr_lane_mask,r_wr_data} !== held_r)) $fatal(1, "residual changed under backpressure");
            if (query_was_blocked && (!query_wr_valid || {query_wr_wave,query_wr_addr,query_wr_lane_mask,query_wr_data} !== held_query)) $fatal(1, "Query changed under backpressure");
            if (q8_was_blocked && (!q8_wr_valid || {q8_wr_wave,q8_wr_addr,q8_wr_lane_mask,q8_wr_data} !== held_q8)) $fatal(1, "Q8 changed under backpressure");
            r_was_blocked <= r_wr_valid && !r_wr_ready;
            query_was_blocked <= query_wr_valid && !query_wr_ready;
            q8_was_blocked <= q8_wr_valid && !q8_wr_ready;
            held_r <= {r_wr_wave,r_wr_addr,r_wr_lane_mask,r_wr_data};
            held_query <= {query_wr_wave,query_wr_addr,query_wr_lane_mask,query_wr_data};
            held_q8 <= {q8_wr_wave,q8_wr_addr,q8_wr_lane_mask,q8_wr_data};
        end
    end

    task automatic initialize_memory;
        integer wave, address, bank;
        begin
            @(negedge clk); initializing = 1; init_valid = 1;
            for (wave = 0; wave < 2; wave = wave+1) begin
                for (address = 0; address < 4096; address = address+1) begin
                    init_wave = 1'(wave); init_addr = 12'(address);
                    for (bank = 0; bank < 4; bank = bank+1) init_r_data[bank*32 +: 32] = source_value(address, bank, wave, seed);
                    expected_r[wave][address] = init_r_data;
                    expected_query[wave][address] = {4{QUERY_CANARY}};
                    if (address < 512) expected_q8[wave][address] = {4{Q8_CANARY}};
                    @(negedge clk);
                end
            end
            init_valid = 0; repeat (2) @(negedge clk); initializing = 0;
        end
    endtask
    task automatic load_word(input integer at, input [31:0] word);
        begin
            @(negedge clk); load_index = 4'(at); load_data = word; load_valid = 1;
            do @(posedge clk); while (!load_ready);
            loaded_program[at] = word;
            @(negedge clk); load_valid = 0;
        end
    endtask
    task automatic load_recipe(input integer recipe);
        integer i;
        begin for (i = 0; i < 16; i = i+1) load_word(i, recipes[recipe*16+i]); end
    endtask
    task automatic reset_counts;
        integer pass, wave;
        begin
            phase = 0; trace_next_pc = 0; trace_count = 0; projection_active = 0;
            projection_opcode = 0; matrix_k = rows; matrix_m = rows;
            peak_live_blocks = 0; peak_q8_address = 0;
            gamma_requests = 0; gamma_beats = 0; weight_commands = 0; weight_beats = 0;
            r_request_count = 0; r_response_count = 0; q8_request_count = 0; q8_response_count = 0;
            last_row_stalls[0] = 0; last_row_stalls[1] = 0;
            for (pass = 0; pass < 3; pass = pass+1) begin
                r_norm_reads[pass] = 0; r_residual_reads[pass] = 0; r_writes[pass] = 0;
                query_writes[pass] = 0; query_reads[pass] = 0; q8_writes[pass] = 0; q8_reads[pass] = 0;
                projection_outputs[pass] = 0;
                gate_outputs[pass] = 0; gate_q8_reads[pass] = 0; ffn_q8_writes[pass] = 0;
                live_input_writes[pass] = 0; simultaneous_q8[pass] = 0;
                for (wave = 0; wave < 2; wave = wave+1) begin
                    norm_next[pass][wave] = 0; query_next_write[pass][wave] = 0; query_next_read[pass][wave] = 0; q8_next_write[pass][wave] = 0;
                    ffn_next_write[pass][wave] = 0; swiglu_next[pass][wave] = 0;
                end
            end
        end
    endtask
    task automatic launch;
        begin
            @(negedge clk); reset_counts(); run_active = 1; start_valid = 1;
            do @(posedge clk); while (!start_ready);
            @(negedge clk); start_valid = 0;
        end
    endtask
    task automatic await_done;
        integer timeout;
        begin
            timeout = 0;
            while (!done_valid && timeout < 5000000) begin @(negedge clk); timeout = timeout+1; end
            if (!done_valid) $fatal(1, "projection experiment timeout state=%0d pc=%0d completed=%0d", debug_state, debug_pc, completed_projections);
        end
    endtask
    task automatic acknowledge;
        begin
            @(negedge clk); done_ready = 1;
            @(negedge clk); done_ready = 0; run_active = 0;
            while (!start_ready) @(negedge clk);
        end
    endtask
    integer measured_cycles [0:15];
    task automatic run_recipe(input integer recipe, input bit golden);
        integer pass, total_query, total_r, held_cycles, changed, changed_q8, wave, block;
        integer expected_weight_beats, total_live_writes, total_simultaneous, total_ffn_writes, total_gate_reads;
        begin
            passes = recipe >= 5 ? 3 : 2;
            if (ffn_mode) begin
                passes = 0;
                for (pass = 0; pass < 16; pass = pass+1)
                    if (recipes[recipe*16+pass][2:0] == 6) passes = passes+1;
            end
            capture_golden = golden; checking_numeric = 1;
            initialize_memory();
            if (!skip_reload) load_recipe(recipe);
            launch();
            @(negedge clk); load_valid = 1; load_index = 15; load_data = 32'hffffffff;
            repeat (3) begin @(negedge clk); if (load_ready) $fatal(1, "busy recipe mutation accepted"); end
            load_valid = 0;
            await_done();
            if (done_error || done_status != 0 || integer'(completed_projections) != passes || trace_count != passes*(ffn_mode ? 3 : 2))
                $fatal(1, "program completion failed status=%h complete=%0d trace=%0d", done_status, completed_projections, trace_count);
            total_query = 0; total_r = 0;
            total_live_writes = 0; total_simultaneous = 0; total_ffn_writes = 0; total_gate_reads = 0;
            for (pass = 0; pass < passes; pass = pass+1) begin
                if (r_norm_reads[pass] != 3*rows*waves(start_token_mask) ||
                    r_residual_reads[pass] != rows*waves(start_token_mask) || r_writes[pass] != rows*waves(start_token_mask) ||
                    q8_writes[pass] != blocks*waves(start_token_mask) ||
                    q8_reads[pass] != (rows/16)*(ffn_mode ? ffn_blocks : blocks)*waves(start_token_mask) ||
                    projection_outputs[pass] != rows*integer'(start_token_count) || query_reads[pass] != query_writes[pass])
                    $fatal(1, "per-pass traffic count mismatch pass=%0d norm=%0d residual=%0d/%0d q8=%0d/%0d", pass, r_norm_reads[pass], r_residual_reads[pass], r_writes[pass], q8_writes[pass], q8_reads[pass]);
                if (ffn_mode && (gate_outputs[pass] != 2*ffn_rows*integer'(start_token_count) ||
                    gate_q8_reads[pass] != (2*ffn_rows/16)*blocks*waves(start_token_mask) ||
                    ffn_q8_writes[pass] != ffn_blocks*waves(start_token_mask) ||
                    swiglu_next[pass][0]+swiglu_next[pass][1] != ffn_rows*waves(start_token_mask) ||
                    live_input_writes[pass] == 0 || query_writes[pass] != 0))
                    $fatal(1, "FFN traffic/concurrent live-view mismatch pass=%0d", pass);
                total_live_writes = total_live_writes+live_input_writes[pass];
                total_simultaneous = total_simultaneous+simultaneous_q8[pass];
                total_ffn_writes = total_ffn_writes+ffn_q8_writes[pass];
                total_gate_reads = total_gate_reads+gate_q8_reads[pass];
                total_query = total_query + query_writes[pass];
                total_r = total_r + r_norm_reads[pass] + r_residual_reads[pass];
                if (pass != 0) begin
                    changed_q8 = 0;
                    for (wave = 0; wave < waves(start_token_mask); wave = wave+1)
                        for (block = 0; block < blocks; block = block+1)
                            if (golden_q8[pass][wave][block] !== golden_q8[pass-1][wave][block]) changed_q8 = changed_q8+1;
                    if (changed_q8 == 0) $fatal(1, "reused Q8 generation did not change after residual feedback");
                    if (ffn_mode) begin
                        changed_q8 = 0;
                        for (wave = 0; wave < waves(start_token_mask); wave = wave+1)
                            for (block = 0; block < ffn_blocks; block = block+1)
                                if (golden_ffn_q8[pass][wave][block] !== golden_ffn_q8[pass-1][wave][block]) changed_q8 = changed_q8+1;
                        if (changed_q8 == 0) $fatal(1, "reused intermediate Q8 generation did not change");
                    end
                end
            end
            expected_weight_beats = ffn_mode ? passes*((2*ffn_rows/16)*(rows/128)+(rows/16)*(ffn_rows/128))*5 : passes*(rows/16)*(rows/128)*5;
            if (gamma_requests != passes || gamma_beats != passes*rows/4 || weight_commands != passes*(ffn_mode ? 2 : 1) ||
                weight_beats != expected_weight_beats || r_request_count != r_response_count || q8_request_count != q8_response_count)
                $fatal(1, "external transfer counts or outstanding drain mismatch");
            changed = 0;
            for (pass = 0; pass < rows; pass = pass+1)
                if (golden_residual[0][0][pass][31:0] != source_value(pass,0,0,seed)) changed = changed+1;
            if (changed < rows/2) $fatal(1, "projection fixture failed to materially update residual");
            held_cycles = integer'(done_cycles); measured_cycles[recipe] = held_cycles;
            repeat (4) begin @(negedge clk); if (!done_valid || done_error || integer'(done_cycles) != held_cycles) $fatal(1, "completion changed under backpressure"); end
            check_memory = 1; @(negedge clk); check_memory = 0;
            // DDR numbers are accepted external gamma/packed-reader payloads;
            // no activation DDR interface exists in this bounded pilot.
            $display("METRIC recipe=%0d rows=%0d tokens=%0d passes=%0d stalls=%0d cycles=%0d gamma_ddr_bytes=%0d weight_ddr_bytes=%0d intermediate_ddr_bytes=0 R_read_records=%0d R_write_records=%0d Query_writes=%0d Query_reads=%0d Q8_write_records=%0d Q8_read_records=%0d Query_interface_bytes_each=%0d Query_active_bytes_each=%0d projection_outputs=%0d", recipe, rows, start_token_count, passes, stalls, held_cycles, gamma_beats*16, weight_beats*64, total_r, passes*rows*waves(start_token_mask), total_query, total_query, passes*blocks*waves(start_token_mask)+total_ffn_writes, q8_request_count, total_query*16, total_query/waves(start_token_mask)*integer'(start_token_count)*4, passes*(rows+(ffn_mode ? 2*ffn_rows : 0))*integer'(start_token_count));
            // Peak views/bytes describe full reserved spans that must coexist
            // during GateUp, not initialized-byte occupancy or physical RAM
            // savings. The same fixed 512-block-per-token arena backs every run.
            if (ffn_mode) $display("FFN_METRIC recipe=%0d hidden=%0d ffn=%0d tokens=%0d passes=%0d stalls=%0d cycles=%0d normalized_q8_writes=%0d intermediate_q8_writes=%0d gateup_q8_reads=%0d down_q8_reads=%0d same_cycle_q8_read_write=%0d writes_while_input_live=%0d peak_q8_live_views=2 peak_q8_live_blocks_per_token=%0d peak_q8_address_exclusive=%0d arena_capacity_blocks_per_token=512 peak_q8_interface_bytes=%0d peak_q8_active_bytes=%0d", recipe,rows,ffn_rows,start_token_count,passes,stalls,held_cycles,passes*blocks*waves(start_token_mask),total_ffn_writes,total_gate_reads,q8_request_count-total_gate_reads,total_simultaneous,total_live_writes,peak_live_blocks,peak_q8_address,peak_live_blocks*waves(start_token_mask)*136,peak_live_blocks*integer'(start_token_count)*34);
            acknowledge();
        end
    endtask

    task automatic set_ffn_case(input integer dimension, inner_dimension, count, fixture, input bit delayed);
        begin
            set_case(dimension,count,fixture,delayed);
            ffn_rows = inner_dimension; ffn_blocks = inner_dimension/32;
            start_ffn_blocks = 10'(ffn_blocks);
        end
    endtask
    task automatic ffn_packer_failures;
        integer timeout;
        begin
            set_ffn_case(2048,6144,1,9,1);
            run_recipe(0,1);
            checking_numeric = 0; passes = 1;
            initialize_memory(); load_recipe(1); launch();
            timeout = 0;
            while (!(projection_opcode == 5 && dut.u_sink.leaf_q8_busy && ffn_q8_writes[0] != 0) && timeout < 1000000) begin
                @(negedge clk); timeout = timeout+1;
            end
            if (!dut.u_sink.leaf_q8_busy || projection_opcode != 5) $fatal(1, "clear did not reach GateUp shared packer ownership");
            clear = 1; @(negedge clk); clear = 0; run_active = 0;
            repeat (12) begin
                @(negedge clk);
                if (done_valid || gamma_req_valid || read_cmd_valid || read_busy || read_done_valid ||
                    r_rd_req_valid || r_wr_valid || query_wr_valid || q8_wr_valid || q8_rd_req_valid ||
                    arena_q8_rsp_valid || arena_r_rsp_valid || dut.u_sink.leaf_q8_busy)
                    $fatal(1, "stale GateUp work or packer ownership after clear");
            end
            if (!start_ready) $fatal(1, "FFN clear did not release runner");
            skip_reload = 1; run_recipe(1,0); skip_reload = 0;
            $display("PASS FFN clear during shared packer client2 ownership; retained-program retry");

            checking_numeric = 0; initialize_memory(); launch();
            timeout = 0;
            while (!(projection_opcode == 5 && dut.u_sink.leaf_q8_busy && read_valid && ffn_q8_writes[0] != 0) && timeout < 1000000) begin
                @(negedge clk); timeout = timeout+1;
            end
            if (!dut.u_sink.leaf_q8_busy || !read_valid || projection_opcode != 5)
                $fatal(1, "reader error did not reach concurrent GateUp/packer work");
            read_error = 1; @(negedge clk); read_error = 0;
            await_done();
            if (!done_error || done_status != 16'h4010 || completed_projections != 0 ||
                r_request_count != r_response_count || q8_request_count != q8_response_count ||
                !dut.sink_cfg_ready || dut.u_sink.leaf_q8_busy)
                $fatal(1, "GateUp reader error failed to drain shared ownership status=%h",done_status);
            acknowledge();
            // This retry uses no global clear and no reload. The next norm must
            // reacquire the same physical Q8 packer formerly owned by GateUp.
            skip_reload = 1; run_recipe(1,0); skip_reload = 0;
            $display("PASS FFN reader error during shared packer client2 ownership; retry without clear");
        end
    endtask
    task automatic run_ffn_suite;
        begin
            set_ffn_case(2048,6144,1,1,0);
            expect_bad();
            load_recipe(0); load_word(15,32'h80000000); expect_bad();
            load_recipe(0); load_word(1,32'd5); load_word(2,32'd6); expect_bad();
            load_recipe(0); load_word(1,32'd5 | (32'd321 << 3)); load_word(2,32'd6 | (32'd321 << 15)); expect_bad();
            load_recipe(0); load_word(2,32'd6 | (32'd129 << 15)); expect_bad();
            load_recipe(0); load_word(1,recipes[1] | (32'd1 << 15)); expect_bad();
            load_recipe(0); load_word(1,recipes[1] | (32'd1 << 12)); expect_bad();
            load_recipe(0); load_word(2,32'd0); expect_bad();
            load_recipe(3); load_word(5,32'd6 | (32'd129 << 15)); expect_bad();
            load_recipe(0); start_ffn_blocks = 0; expect_bad(); start_ffn_blocks = 192;
            start_gate_up_addr = 64'h100001; expect_bad(); start_gate_up_addr = 64'h100000;
            start_down_addr = 64'h200001; expect_bad(); start_down_addr = 64'h200000;
            run_recipe(0,1); run_recipe(1,0); run_recipe(2,0);
            if (measured_cycles[0] != measured_cycles[1] || measured_cycles[0] != measured_cycles[2])
                $fatal(1, "FFN endpoint/source relocation changed cycles");
            $display("FFN_PAIR hidden=2048 ffn=6144 tokens=1 stalls=0 legacy=%0d relocated=%0d boundary=%0d",measured_cycles[0],measured_cycles[1],measured_cycles[2]);
            set_ffn_case(2048,6144,8,2,0); run_recipe(0,1); run_recipe(1,0);
            if (measured_cycles[0] != measured_cycles[1]) $fatal(1, "tile8 FFN relocation changed cycles");
            $display("FFN_PAIR hidden=2048 ffn=6144 tokens=8 stalls=0 legacy=%0d relocated=%0d",measured_cycles[0],measured_cycles[1]);
            set_ffn_case(2560,9728,5,3,1); run_recipe(0,1); run_recipe(1,0);
            if (measured_cycles[0] != measured_cycles[1]) $fatal(1, "masked FFN relocation changed cycles");
            $display("FFN_PAIR hidden=2560 ffn=9728 tokens=5 stalls=1 legacy=%0d relocated=%0d",measured_cycles[0],measured_cycles[1]);
            set_ffn_case(4096,12288,1,4,0); run_recipe(0,1); run_recipe(1,0);
            if (measured_cycles[0] != measured_cycles[1]) $fatal(1, "full-capacity FFN relocation changed cycles");
            $display("FFN_PAIR hidden=4096 ffn=12288 tokens=1 stalls=0 legacy=%0d relocated=%0d",measured_cycles[0],measured_cycles[1]);
            set_ffn_case(2048,6144,1,5,1); run_recipe(3,1); run_recipe(4,0);
            if (measured_cycles[3] != measured_cycles[4]) $fatal(1, "repeated FFN relocation changed cycles");
            $display("FFN_REUSE hidden=2048 ffn=6144 tokens=1 passes=2 stalls=1 legacy=%0d alternating=%0d",measured_cycles[3],measured_cycles[4]);
            ffn_packer_failures();
            $display("PASS scratch_ffn: real GateUp/SwiGLU/Q8/Down, both projection oracles, disjoint live spans, exact relocated results, repeated reuse, counters/canaries, invalid overlap, clear/error retry");
        end
    endtask

    task automatic reader_error_and_retry;
        integer timeout, residual_responses_before;
        begin
            // Reuse the golden pair from abort_and_retry's identical fixture.
            set_case(2048,5,9,1); passes = 2; checking_numeric = 0;
            initialize_memory(); load_recipe(3); launch();
            timeout = 0;
            while (!projection_active && timeout < 1000000) begin @(negedge clk); timeout = timeout+1; end
            if (!projection_active) $fatal(1, "error injection never reached projection");
            hold_r_responses = 1;
            while ((r_request_count == r_response_count || !read_valid) && timeout < 1000000) begin @(negedge clk); timeout = timeout+1; end
            if (r_request_count == r_response_count || !read_valid) $fatal(1, "error injection lacks delayed residual response");
            residual_responses_before = r_response_count;
            read_error = 1; @(negedge clk); read_error = 0;
            while (!dut.p_done_valid && timeout < 1000000) begin
                @(negedge clk); timeout = timeout+1;
                if (done_valid) $fatal(1, "runner released error before sink drained R");
                if (query_wr_valid || q8_wr_valid) $fatal(1, "producer ran during failed consumer drain");
            end
            if (!dut.p_done_valid || !dut.p_done_error || dut.sink_cfg_ready)
                $fatal(1, "reader error did not expose pending sink drain");
            repeat (8) begin
                @(negedge clk);
                if (done_valid || debug_state != 7 || r_response_count != residual_responses_before ||
                    query_wr_valid || q8_wr_valid || r_wr_valid)
                    $fatal(1, "projection ownership lost before delayed residual drained");
            end
            hold_r_responses = 0;
            await_done();
            if (!done_error || done_status != 16'h4010 || completed_projections != 0 ||
                r_request_count != r_response_count || q8_request_count != q8_response_count || !dut.sink_cfg_ready)
                $fatal(1, "reader error completion failed to drain status=%h", done_status);
            acknowledge();
            // No clear and no recipe reload. Restore the explicitly owned R
            // input, then verify the full retained program can run again.
            skip_reload = 1; run_recipe(3,0); skip_reload = 0;
            $display("PASS reader error held until delayed residual response drained; retained-program retry without clear");
        end
    endtask
    task automatic set_case(input integer dimension, count, fixture, input bit delayed);
        begin rows = dimension; blocks = dimension/32; start_hidden_blocks = 8'(blocks); start_token_count = 4'(count); seed = fixture; stalls = delayed; end
    endtask
    task automatic expect_bad;
        begin
            checking_numeric = 0; launch(); await_done();
            if (!done_error || done_status == 0 || trace_count != 0 || gamma_requests != 0 || weight_commands != 0 ||
                r_request_count != 0 || q8_request_count != 0 || r_writes[0] != 0 || query_writes[0] != 0 || q8_writes[0] != 0)
                $fatal(1, "invalid program admitted work before full validation");
            acknowledge();
        end
    endtask
    task automatic abort_and_retry;
        integer timeout;
        begin
            set_case(2048, 5, 9, 1); run_recipe(0, 1);
            passes = 2; checking_numeric = 0;
            initialize_memory(); load_recipe(3); launch();
            timeout = 0;
            while (completed_projections != 1 && timeout < 3000000) begin @(negedge clk); timeout = timeout+1; end
            if (completed_projections != 1) $fatal(1, "abort never reached repeated projection");
            hold_q8_responses = 1;
            while ((q8_request_count-q8_response_count < 2 || !read_busy) && timeout < 3000000) begin @(negedge clk); timeout = timeout+1; end
            if (q8_request_count-q8_response_count < 2 || !read_busy) $fatal(1, "abort lacks outstanding activation/weight work");
            clear = 1; @(negedge clk); clear = 0; run_active = 0; hold_q8_responses = 0;
            repeat (12) begin
                @(negedge clk);
                if (done_valid || gamma_req_valid || read_cmd_valid || read_busy || read_done_valid ||
                    r_rd_req_valid || r_wr_valid || query_wr_valid || query_rd_req_valid || q8_wr_valid || q8_rd_req_valid || arena_q8_rsp_valid || arena_r_rsp_valid)
                    $fatal(1, "stale traffic after projection clear");
            end
            if (!start_ready) $fatal(1, "clear did not release runner");
            // Clear cancels commands, not committed R writes. Explicitly reseed
            // through ports before retry; the16-word program itself survives.
            skip_reload = 1; run_recipe(3, 0); skip_reload = 0;
            $display("PASS abort during second projection with two Q8 responses outstanding; explicit R reseed and retained-program retry");
        end
    endtask

    string recipe_path;
    initial begin
        ffn_mode = $test$plusargs("ffn");
        if (!$value$plusargs("recipes=%s", recipe_path)) $fatal(1, "missing generated recipes");
        $readmemh(recipe_path, recipes,0,ffn_mode ? 79 : 111);
        repeat (4) @(negedge clk); rst_n = 1;
        if (ffn_mode) begin run_ffn_suite(); $finish; end
        expect_bad();
        load_recipe(0); load_word(15, 32'h80000000); expect_bad();
        load_recipe(0); load_word(3, 32'd4 | (32'd256 << 15)); expect_bad();
        load_recipe(1); load_word(1, 32'd3 | (32'd1 << 3)); expect_bad();
        load_recipe(0); load_word(2, 32'd0); expect_bad();
        load_recipe(0); start_token_count = 0; expect_bad(); start_token_count = 1;
        start_weight_addr = 64'h8001; expect_bad(); start_weight_addr = 64'h8000;
        start_hidden_blocks = 80; expect_bad(); start_hidden_blocks = 64;
        load_recipe(4); start_hidden_blocks = 128; expect_bad(); start_hidden_blocks = 64;
        load_recipe(0); load_word(0,32'd1 | (32'd449 << 15)); load_word(1,32'd4 | (32'd449 << 15)); expect_bad();
        set_case(2048,1,1,0); run_recipe(0,1); run_recipe(1,0); run_recipe(4,0);
        if (measured_cycles[1] != measured_cycles[4]) $fatal(1, "boundary relocation changed cycle count");
        $display("PAIR rows=2048 tokens=1 passes=2 stalls=0 fused=%0d split=%0d placement_delta=0", measured_cycles[0], measured_cycles[1]);
        set_case(2048,5,2,1); run_recipe(0,1); run_recipe(1,0); run_recipe(2,0); run_recipe(3,0);
        if (measured_cycles[0] != measured_cycles[2] || measured_cycles[1] != measured_cycles[3]) $fatal(1, "placement changed cycles");
        $display("PAIR rows=2048 tokens=5 passes=2 stalls=1 fused=%0d split=%0d placement_delta=0", measured_cycles[0], measured_cycles[1]);
        set_case(2048,8,3,0); run_recipe(0,1); run_recipe(1,0);
        $display("PAIR rows=2048 tokens=8 passes=2 stalls=0 fused=%0d split=%0d", measured_cycles[0], measured_cycles[1]);
        set_case(2048,5,4,1); run_recipe(6,1); run_recipe(5,0);
        $display("REUSE rows=2048 tokens=5 passes=3 fused=%0d alternating_split=%0d", measured_cycles[6], measured_cycles[5]);
        set_case(4096,1,5,0); run_recipe(0,1); run_recipe(1,0);
        $display("PAIR rows=4096 tokens=1 passes=2 stalls=0 fused=%0d split=%0d", measured_cycles[0], measured_cycles[1]);
        abort_and_retry();
        reader_error_and_retry();
        $display("PASS scratch_projection: real projection oracle, residual feedback, repeated scratch reuse, placement, canaries, traffic, invalid late recipes, abort/error drain/retry");
        $finish;
    end
endmodule
`default_nettype wire
