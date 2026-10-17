`timescale 1ns/1ps
`default_nettype none

// Bounded simulation experiment. The recipe alone selects fusion and placement;
// the testbench supplies memory, delays, and scoreboards, never service routing.
module scratch_fusion_tb;
    reg clk = 0;
    always #1 clk = ~clk;
    reg rst_n = 0, clear = 0;
    reg load_valid = 0;
    wire load_ready;
    reg [1:0] load_index = 0;
    reg [31:0] load_data = 0;
    reg start_valid = 0;
    wire start_ready;
    reg [7:0] start_hidden_blocks = 64, start_token_mask = 1;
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

    scratch_fusion_engine dut (
        .aux_q8_cfg_valid(1'b0), .aux_q8_cfg_ready(), .aux_q8_cfg_rows(15'd0),
        .aux_q8_cfg_lane_mask(4'd0), .aux_q8_busy(), .aux_q8_abort(1'b0),
        .aux_q8_in_valid(1'b0), .aux_q8_in_ready(), .aux_q8_in_data(128'd0),
        .aux_q8_out_valid(), .aux_q8_out_ready(1'b0), .aux_q8_out_block(),
        .aux_q8_out_data(), .aux_q8_out_status(), .aux_q8_out_last(), .*
    );

    reg initializing = 0;
    reg init_valid = 0, init_wave = 0;
    reg [11:0] init_addr = 0;
    reg [127:0] init_r_data = 0;
    localparam [31:0] QUERY_CANARY = 32'h4a123abc;
    localparam [271:0] Q8_CANARY = {16'h3555, {32{8'h5a}}};
    wire arena_r_req_ready, arena_r_rsp_valid;
    wire arena_query_wr_ready, arena_query_req_ready, arena_query_rsp_valid;
    wire arena_q8_wr_ready;
    reg stalls = 0, run_active = 0;
    integer phase = 0;
    wire r_req_gate = !stalls || (phase % 7 != 2);
    wire r_rsp_gate = !stalls || (phase % 5 != 1);
    integer last_row_stalls [0:1];
    wire hold_last_query_row = stalls && query_wr_valid &&
        integer'(query_wr_addr) == query_base + rows - 1 &&
        last_row_stalls[integer'(query_wr_wave)] < 4;
    wire query_wr_gate = (!stalls || (phase % 5 != 3)) && !hold_last_query_row;
    wire query_req_gate = !stalls || (phase % 7 != 4);
    wire query_rsp_gate = !stalls || (phase % 5 != 2);
    wire q8_wr_gate = !stalls || (phase % 7 != 1);
    assign r_rd_req_ready = arena_r_req_ready && r_req_gate;
    assign r_rd_rsp_valid = arena_r_rsp_valid && r_rsp_gate;
    assign query_wr_ready = arena_query_wr_ready && query_wr_gate;
    assign query_rd_req_ready = arena_query_req_ready && query_req_gate;
    assign query_rd_rsp_valid = arena_query_rsp_valid && query_rsp_gate;
    assign q8_wr_ready = arena_q8_wr_ready && q8_wr_gate;

    resident_arenas arenas (
        .clk(clk), .rst_n(rst_n), .clear(clear),
        .r_wr_valid(initializing && init_valid), .r_wr_ready(),
        .r_wr_wave(init_wave), .r_wr_addr(init_addr), .r_wr_lane_mask(4'hf),
        .r_wr_data(init_r_data),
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
        .q8_rd_req_valid(1'b0), .q8_rd_req_ready(), .q8_rd_req_wave(1'b0),
        .q8_rd_req_addr(9'd0), .q8_rd_rsp_valid(), .q8_rd_rsp_ready(1'b1), .q8_rd_rsp_data(),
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

    reg [31:0] recipes [0:23];
    reg [1087:0] golden_q8 [0:1][0:127];
    reg [127:0] golden_norm [0:1][0:4095];
    reg [127:0] expected_query [0:1][0:4095];
    integer gamma_requests = 0, gamma_beats = 0, r_reads = 0;
    integer query_writes = 0, query_reads = 0, q8_writes = 0;
    integer q8_next [0:1];
    integer norm_next [0:1];
    integer query_next_write [0:1], query_next_read [0:1];
    integer rows = 2048, blocks = 64, query_base = 0, q8_base = 0;
    reg split_mode = 0, capture_golden = 0, checking_numeric = 1;
    reg skip_reload = 0;
    integer score_lane, score_index, score_block, score_wave;
    integer quant, max_quant, first_quant;
    reg [31:0] x_bits, g_bits;
    reg quant_varied;
    always @(posedge clk) begin
        if (run_active && !clear) begin
            phase <= phase + 1;
            if (hold_last_query_row)
                last_row_stalls[integer'(query_wr_wave)] <= last_row_stalls[integer'(query_wr_wave)] + 1;
            if (gamma_req_valid && gamma_req_ready) gamma_requests <= gamma_requests + 1;
            if (gamma_rsp_valid && gamma_rsp_ready) gamma_beats <= gamma_beats + 1;
            if (r_rd_req_valid && r_rd_req_ready) begin
                if (integer'(r_rd_req_addr) != r_reads % rows ||
                    r_rd_req_wave != ((|start_token_mask[3:0]) && r_reads < 3*rows ? 1'b0 : 1'b1))
                    $fatal(1, "R source order/wave mismatch");
                r_reads <= r_reads + 1;
            end
            // Observe the production service's public leaf interface. This
            // scoreboard never feeds or selects a datapath. Q8 alone would
            // hide low-bit FP32 errors at the materialization boundary.
            if (checking_numeric && dut.u_norm.leaf_q8_in_valid && dut.u_norm.leaf_q8_in_ready) begin
                score_wave = integer'(dut.n_q8_wr_wave);
                if (split_mode || norm_next[score_wave] >= rows)
                    $fatal(1, "unexpected normalized leaf stream");
                for (score_lane = 0; score_lane < 4; score_lane = score_lane + 1)
                    if (!start_token_mask[score_wave*4+score_lane] &&
                        dut.u_norm.leaf_q8_in_data[score_lane*32 +: 32] !== 32'd0)
                        $fatal(1, "inactive normalized FP32 lane is not zero");
                if (capture_golden) golden_norm[score_wave][norm_next[score_wave]] = dut.u_norm.leaf_q8_in_data;
                else if (dut.u_norm.leaf_q8_in_data !== golden_norm[score_wave][norm_next[score_wave]])
                    $fatal(1, "relocated fused FP32 boundary mismatch");
                norm_next[score_wave] = norm_next[score_wave] + 1;
            end
            if (query_wr_valid && query_wr_ready) begin
                score_wave = integer'(query_wr_wave);
                if (!split_mode || integer'(query_wr_addr) != query_base + query_next_write[score_wave] ||
                    query_next_write[score_wave] >= rows || query_wr_lane_mask != (query_wr_wave ? start_token_mask[7:4] : start_token_mask[3:0]))
                    $fatal(1, "Query write view/order/mask mismatch");
                if (checking_numeric && query_wr_data !== golden_norm[score_wave][query_next_write[score_wave]])
                    $fatal(1, "bit-exact FP32 materialization mismatch wave=%0d row=%0d", score_wave, query_next_write[score_wave]);
                expected_query[score_wave][integer'(query_wr_addr)] = query_wr_data;
                query_next_write[score_wave] = query_next_write[score_wave] + 1;
                query_writes <= query_writes + 1;
            end
            if (query_rd_req_valid && query_rd_req_ready) begin
                score_wave = integer'(query_rd_req_wave);
                if (!split_mode || integer'(query_rd_req_addr) != query_base + query_next_read[score_wave] ||
                    query_next_read[score_wave] >= rows || query_writes != rows*waves(start_token_mask))
                    $fatal(1, "Query replay escaped view/order or full-vector materialization barrier");
                query_next_read[score_wave] = query_next_read[score_wave] + 1;
                query_reads <= query_reads + 1;
            end
            if (q8_wr_valid && q8_wr_ready) begin
                score_wave = integer'(q8_wr_wave);
                score_block = integer'(q8_wr_addr) - q8_base;
                if (score_block != q8_next[score_wave] || score_block < 0 || score_block >= blocks ||
                    q8_wr_lane_mask != (q8_wr_wave ? start_token_mask[7:4] : start_token_mask[3:0]))
                    $fatal(1, "Q8 view/order/mask mismatch wave=%0d addr=%0d base=%0d", score_wave, q8_wr_addr, q8_base);
                q8_next[score_wave] = q8_next[score_wave] + 1;
                q8_writes <= q8_writes + 1;
                if (checking_numeric) begin
                    if (capture_golden) golden_q8[score_wave][score_block] = q8_wr_data;
                    else if (q8_wr_data !== golden_q8[score_wave][score_block])
                        $fatal(1, "bit-exact Q8 mismatch wave=%0d block=%0d", score_wave, score_block);
                    for (score_lane = 0; score_lane < 4; score_lane = score_lane + 1) begin
                        if (q8_wr_lane_mask[score_lane]) begin
                            if (q8_wr_data[score_lane*272+256 +: 16] == 0)
                                $fatal(1, "active Q8 scale is zero");
                            max_quant = 0;
                            quant_varied = 0;
                            first_quant = integer'($signed(q8_wr_data[score_lane*272 +: 8]));
                            for (score_index = 0; score_index < 32; score_index = score_index + 1) begin
                                quant = integer'($signed(q8_wr_data[score_lane*272+score_index*8 +: 8]));
                                x_bits = source_value(score_block*32+score_index, score_lane, score_wave, seed);
                                g_bits = gamma_value(score_block*32+score_index, seed);
                                if (quant == 0 || (quant < 0) != (x_bits[31] ^ g_bits[31]))
                                    $fatal(1, "independent Q8 sign/nonzero check failed");
                                if (quant != first_quant) quant_varied = 1;
                                if ((quant < 0 ? -quant : quant) > max_quant) max_quant = quant < 0 ? -quant : quant;
                            end
                            if (!quant_varied || max_quant != 127)
                                $fatal(1, "Q8 fixture lost variation or exact maximum");
                        end else if (q8_wr_data[score_lane*272 +: 272] !== 0)
                            $fatal(1, "inactive Q8 wire lane is not zero");
                    end
                end
            end
        end
    end

    reg query_was_blocked = 0, q8_was_blocked = 0;
    reg [144:0] held_query;
    reg [1101:0] held_q8;
    always @(posedge clk) begin
        if (!rst_n || clear || !run_active) begin
            query_was_blocked <= 0;
            q8_was_blocked <= 0;
        end else begin
            if (query_was_blocked && (!query_wr_valid ||
                {query_wr_wave, query_wr_addr, query_wr_lane_mask, query_wr_data} !== held_query))
                $fatal(1, "FP32 payload changed under scratch backpressure");
            if (q8_was_blocked && (!q8_wr_valid ||
                {q8_wr_wave, q8_wr_addr, q8_wr_lane_mask, q8_wr_data} !== held_q8))
                $fatal(1, "Q8 payload changed under arena backpressure");
            query_was_blocked <= query_wr_valid && !query_wr_ready;
            q8_was_blocked <= q8_wr_valid && !q8_wr_ready;
            held_query <= {query_wr_wave, query_wr_addr, query_wr_lane_mask, query_wr_data};
            held_q8 <= {q8_wr_wave, q8_wr_addr, q8_wr_lane_mask, q8_wr_data};
        end
    end

    // Inspect actual RAM payload, not only accepted bus writes. Every R word is
    // preserved, including inactive tokens. Non-target Query/Q8 lanes and rows
    // retain canaries. Memory is observed here, never initialized hierarchically.
    reg check_memory = 0;
    genvar memory_lane;
    generate for (memory_lane = 0; memory_lane < 4; memory_lane = memory_lane + 1) begin : memory_checks
        integer address, wave;
        reg [31:0] expected_f32;
        reg [271:0] expected_record;
        always @(posedge clk) if (check_memory) begin
            for (wave = 0; wave < 2; wave = wave + 1) begin
                for (address = 0; address < 4096; address = address + 1) begin
                    if (arenas.g_lane[memory_lane].u_r.mem[address][wave*32 +: 32] !== source_value(address, memory_lane, wave, seed))
                        $fatal(1, "R modified lane=%0d wave=%0d row=%0d", memory_lane, wave, address);
                    expected_f32 = QUERY_CANARY;
                    if (split_mode && start_token_mask[wave*4+memory_lane] && address >= query_base && address < query_base+rows)
                        expected_f32 = expected_query[wave][address][memory_lane*32 +: 32];
                    if (arenas.g_lane[memory_lane].u_query.mem[address][wave*32 +: 32] !== expected_f32)
                        $fatal(1, "Query memory/canary mismatch lane=%0d wave=%0d row=%0d", memory_lane, wave, address);
                end
                for (address = 0; address < 512; address = address + 1) begin
                    expected_record = Q8_CANARY;
                    if (start_token_mask[wave*4+memory_lane] && address >= q8_base && address < q8_base+blocks)
                        expected_record = golden_q8[wave][address-q8_base][memory_lane*272 +: 272];
                    if (arenas.g_lane[memory_lane].u_q8.mem[wave*512+address] !== expected_record)
                        $fatal(1, "Q8 memory/canary mismatch lane=%0d wave=%0d block=%0d", memory_lane, wave, address);
                end
            end
        end
    end endgenerate

    task automatic initialize_memory;
        integer wave, address, lane;
        begin
            @(negedge clk);
            initializing = 1;
            init_valid = 1;
            for (wave = 0; wave < 2; wave = wave + 1) begin
                for (address = 0; address < 4096; address = address + 1) begin
                    init_wave = 1'(wave);
                    init_addr = 12'(address);
                    for (lane = 0; lane < 4; lane = lane + 1)
                        init_r_data[lane*32 +: 32] = source_value(address, lane, wave, seed);
                    @(negedge clk);
                end
            end
            init_valid = 0;
            repeat (2) @(negedge clk);
            initializing = 0;
        end
    endtask
    task automatic load_word(input integer index, input [31:0] data);
        begin
            @(negedge clk);
            load_index = 2'(index);
            load_data = data;
            load_valid = 1;
            do @(posedge clk); while (!load_ready);
            @(negedge clk);
            load_valid = 0;
        end
    endtask
    task automatic load_recipe(input integer recipe);
        integer i;
        begin
            for (i = 0; i < 4; i = i + 1) load_word(i, recipes[recipe*4+i]);
        end
    endtask
    task automatic reset_counts;
        integer i;
        begin
            phase = 0;
            gamma_requests = 0; gamma_beats = 0; r_reads = 0;
            query_writes = 0; query_reads = 0; q8_writes = 0;
            for (i = 0; i < 2; i = i + 1) begin
                q8_next[i] = 0; query_next_write[i] = 0; query_next_read[i] = 0;
                norm_next[i] = 0;
                last_row_stalls[i] = 0;
            end
        end
    endtask
    task automatic launch;
        begin
            @(negedge clk);
            reset_counts();
            run_active = 1;
            start_valid = 1;
            do @(posedge clk); while (!start_ready);
            @(negedge clk);
            start_valid = 0;
        end
    endtask
    task automatic await_done;
        integer timeout;
        begin
            timeout = 0;
            while (!done_valid && timeout < 1000000) begin
                @(negedge clk);
                timeout = timeout + 1;
            end
            if (!done_valid) $fatal(1, "experiment timed out");
        end
    endtask
    task automatic acknowledge;
        begin
            @(negedge clk);
            done_ready = 1;
            @(negedge clk);
            done_ready = 0;
            run_active = 0;
            while (!start_ready) @(negedge clk);
        end
    endtask
    integer measured_cycles [0:5];
    task automatic run_recipe(input integer recipe, input bit golden);
        integer held_cycles;
        begin
            split_mode = recipe >= 2;
            query_base = recipe >= 4 ? 2048 : 0;
            q8_base = recipe == 0 || recipe == 2 ? 0 : (recipe == 5 ? 448 : 256);
            capture_golden = golden;
            checking_numeric = 1;
            initialize_memory();
            if (!skip_reload) load_recipe(recipe);
            launch();
            // A loader cannot mutate a running recipe. Attempt an invalid word
            // while busy, then use the accepted program's normal scoreboard.
            @(negedge clk);
            load_valid = 1; load_index = 0; load_data = 32'hffffffff;
            repeat (3) begin
                @(negedge clk);
                if (load_ready) $fatal(1, "recipe write accepted while busy");
            end
            load_valid = 0;
            await_done();
            if (done_error || done_status != 0) $fatal(1, "successful recipe failed status=%h", done_status);
            if (gamma_requests != 1 || gamma_beats != rows/4 || r_reads != 3*rows*waves(start_token_mask) ||
                query_writes != (split_mode ? rows*waves(start_token_mask) : 0) ||
                query_reads != query_writes || q8_writes != blocks*waves(start_token_mask) ||
                norm_next[0] + norm_next[1] != (split_mode ? 0 : rows*waves(start_token_mask)))
                $fatal(1, "traffic count mismatch gamma=%0d/%0d R=%0d Qw/r=%0d/%0d Q8=%0d", gamma_requests, gamma_beats, r_reads, query_writes, query_reads, q8_writes);
            measured_cycles[recipe] = integer'(done_cycles);
            held_cycles = integer'(done_cycles);
            repeat (4) begin
                @(negedge clk);
                if (!done_valid || done_error || integer'(done_cycles) != held_cycles)
                    $fatal(1, "completion not held stable");
            end
            check_memory = 1;
            @(negedge clk);
            check_memory = 0;
            // Gamma bytes count accepted payload beats. Intermediate DDR is
            // architecturally zero: this pilot has no activation DDR port.
            // These are arena-interface and active-lane bytes, not a whole-
            // system DRAM measurement or internal arithmetic/FIFO RAM traffic.
            $display("METRIC recipe=%0d rows=%0d mask=%02h stalls=%0d cycles=%0d gamma_ddr_bytes=%0d intermediate_ddr_bytes=0 R_records=%0d R_interface_bytes=%0d R_active_bytes=%0d Query_writes=%0d Query_reads=%0d Query_interface_bytes_each=%0d Query_active_bytes_each=%0d Q8_records=%0d Q8_interface_bytes=%0d Q8_active_bytes=%0d", recipe, rows, start_token_mask, stalls, held_cycles, gamma_beats*16, r_reads, r_reads*16, 3*rows*tokens(start_token_mask)*4, query_writes, query_reads, query_writes*16, split_mode ? rows*tokens(start_token_mask)*4 : 0, q8_writes, q8_writes*136, blocks*tokens(start_token_mask)*34);
            acknowledge();
        end
    endtask
    task automatic compare_case(input integer dimension, input [7:0] mask, input bit delayed, input integer fixture);
        begin
            rows = dimension; blocks = dimension/32;
            start_hidden_blocks = 8'(blocks); start_token_mask = mask;
            stalls = delayed; seed = fixture;
            run_recipe(0, 1);
            run_recipe(1, 0);
            run_recipe(2, 0);
            run_recipe(3, 0);
            if (measured_cycles[0] != measured_cycles[1] || measured_cycles[2] != measured_cycles[3])
                $fatal(1, "placement changed cycles under identical command-relative stalls");
            if (dimension == 2048) begin
                run_recipe(4, 0);
                if (measured_cycles[3] != measured_cycles[4]) $fatal(1, "Query relocation changed cycles");
                if (mask == 8'hff && !delayed) begin
                    run_recipe(5, 0);
                    if (measured_cycles[4] != measured_cycles[5]) $fatal(1, "end-of-Q8 placement changed cycles");
                end
            end
            $display("PAIR rows=%0d mask=%02h stalls=%0d fusion_extra_cycles=%0d placement_extra_cycles=0", rows, mask, delayed, measured_cycles[2]-measured_cycles[0]);
        end
    endtask
    task automatic expect_bad;
        begin
            checking_numeric = 0;
            launch();
            await_done();
            if (!done_error || done_status == 0) $fatal(1, "invalid launch accepted");
            if (gamma_requests != 0 || gamma_beats != 0 || r_reads != 0 || query_writes != 0 || query_reads != 0 || q8_writes != 0)
                $fatal(1, "invalid launch produced memory traffic");
            acknowledge();
        end
    endtask
    task automatic abort_and_retry(input integer abort_phase);
        integer timeout;
        begin
            rows = 2048; blocks = 64; start_hidden_blocks = 64;
            stalls = 1; start_token_mask = 8'h05; seed = 11 + abort_phase;
            run_recipe(0, 1);
            start_token_mask = 8'h81; seed = 7;
            split_mode = 1; query_base = 2048; q8_base = 256;
            checking_numeric = 0;
            initialize_memory(); load_recipe(4); launch();
            timeout = 0;
            while (((abort_phase == 0 && r_reads < 32) ||
                    (abort_phase == 1 && query_writes < 37) ||
                    (abort_phase == 2 && query_reads < 37)) && timeout < 1000000) begin
                @(negedge clk);
                timeout = timeout + 1;
            end
            if (timeout == 1000000) $fatal(1, "abort phase never reached");
            clear = 1;
            @(negedge clk);
            clear = 0; run_active = 0;
            repeat (12) begin
                @(negedge clk);
                if (done_valid || gamma_req_valid || r_rd_req_valid || query_wr_valid || query_rd_req_valid || q8_wr_valid)
                    $fatal(1, "stale traffic/completion after clear");
            end
            if (!start_ready) $fatal(1, "clear did not release executor");
            // Changed values/mask catch stale wave, partial block, and response state.
            // No reload: clear must retain the accepted recipe.
            start_token_mask = 8'h05; seed = 11 + abort_phase;
            skip_reload = 1;
            run_recipe(4, 0);
            skip_reload = 0;
            $display("abort/retry phase=%0d passed", abort_phase);
        end
    endtask

    string recipe_path;
    integer i;
    initial begin
        if (!$value$plusargs("recipes=%s", recipe_path)) $fatal(1, "missing generated recipes");
        $readmemh(recipe_path, recipes);
        repeat (4) @(negedge clk);
        rst_n = 1;
        // Empty/unloaded, malformed, mismatched views, overflow, and bad shape
        // must fail before the first gamma or arena request.
        expect_bad();
        load_recipe(0); load_word(0, recipes[0] | 32'h80000000); expect_bad();
        load_recipe(0); load_word(0, 32'd7); expect_bad();
        load_recipe(2); load_word(1, recipes[9] | (32'd1 << 3)); expect_bad();
        load_recipe(0); load_word(0, 32'd1 | (32'd500 << 15)); expect_bad();
        load_recipe(0); load_word(0, 32'd1 | (32'd449 << 15)); expect_bad();
        load_recipe(4); load_word(0, 32'd2 | (32'd2049 << 3));
        load_word(1, 32'd3 | (32'd2049 << 3) | (32'd256 << 15)); expect_bad();
        load_recipe(4); start_hidden_blocks = 80; expect_bad();
        load_recipe(0); start_hidden_blocks = 1; expect_bad();
        start_hidden_blocks = 64; start_token_mask = 0; expect_bad();
        start_token_mask = 1; start_gamma_addr = 64'h1001; expect_bad();
        start_gamma_addr = 64'h1000; start_epsilon = 32'hbf800000; expect_bad();
        start_epsilon = 32'h3727c5ac;
        compare_case(2048, 8'h01, 0, 1);
        compare_case(2048, 8'hff, 0, 2);
        compare_case(2048, 8'h81, 1, 3);
        compare_case(2560, 8'ha5, 1, 4);
        compare_case(4096, 8'h80, 0, 5);
        compare_case(4096, 8'hff, 1, 6);
        for (i = 0; i < 3; i = i + 1) abort_and_retry(i);
        $display("PASS scratch_fusion: bit-exact arithmetic, placement, materialization, counters, canaries, invalid recipes, clear/retry");
        $finish;
    end
endmodule
`default_nettype wire
