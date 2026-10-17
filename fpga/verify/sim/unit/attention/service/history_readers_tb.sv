`timescale 1ns/1ps
`default_nettype none

// Real strided AXI readers feeding the real history/local-KV join. The checked
// consumer stands in for FlashAttention's independently stalled K/V inputs.
// Arithmetic and service orchestration remain covered by the adjacent bench.
module history_readers_tb;
    reg clk = 0;
    always #1 clk = ~clk;
    reg rst_n = 0;
    reg abort_run = 0;
    reg start = 0;
    reg case_start = 0;
    reg [3:0] head_base = 2;
    reg [39:0] layer_base = 40'h00100000;
    integer inject_port = -1;
    integer cycle = 0;
    reg [1:0] release_consumer = 0;
    reg patterned_stalls = 0;
    wire [1:0] consumer_ready = release_consumer & {2{!abort_run}} &
        {(!patterned_stalls || cycle % 7 >= 3),
         (!patterned_stalls || cycle % 5 >= 2)};
    wire [1:0] reader_ready, reader_busy, reader_done, reader_error;
    wire [7:0] reader_status [2];
    wire [127:0] history_data [2];
    wire [1:0] history_valid, history_ready, history_last, history_error;
    wire [1:0] buffer_full;
    wire [127:0] joined_data [2];
    wire [1:0] joined_valid, joined_last;
    wire join_ready, join_busy, join_done, join_error;
    wire [7:0] join_status;
    reg join_done_ready = 0;
    wire arena_req_valid, arena_req_ready, arena_req_wave, arena_rsp_ready;
    wire [10:0] arena_req_addr;
    reg arena_rsp_valid = 0;
    reg [63:0] arena_rsp_data = 0;
    integer history_count [2];
    integer output_count [2];
    integer reader_done_count [2];
    integer ar_count [2];
    reg [1:0] saw_full = 0;
    reg [1:0] held_output = 0;
    reg [128:0] held_record [2];

    function automatic [39:0] history_address(input integer kind, ordinal);
        integer byte_offset;
        begin
            byte_offset = integer'(head_base) * 256 + kind * 2048 +
                          (ordinal / 32) * 4096 + (ordinal % 32) * 16;
            history_address = layer_base + 40'(byte_offset);
        end
    endfunction

    function automatic [127:0] memory_record(input [39:0] addr);
        memory_record = {24'hc0ffee, addr, 24'h5aa55a, addr};
    endfunction

    function automatic [15:0] local_scalar(input [10:0] addr);
        local_scalar = 16'h4000 + (addr[10] ? 16'h2000 : 16'd0) +
                       {6'd0, addr[9:0]};
    endfunction

    function automatic [127:0] expected_output(input integer kind, ordinal);
        integer scalar, local_ordinal, head, beat;
        reg [10:0] addr;
        begin
            if (ordinal < 64) begin
                expected_output = memory_record(history_address(kind, ordinal));
            end else begin
                local_ordinal = ordinal - 64;
                head = integer'(head_base) + local_ordinal / 16;
                beat = local_ordinal % 16;
                for (scalar = 0; scalar < 8; scalar = scalar + 1) begin
                    addr = {1'(kind), 3'(head), 4'(beat), 3'(scalar)};
                    expected_output[scalar*16 +: 16] = local_scalar(addr);
                end
            end
        end
    endfunction

    kv_join8 joiner (
        .clk(clk), .rst_n(rst_n), .clear(1'b0), .abort_run(abort_run),
        .cmd_valid(start), .cmd_ready(join_ready), .cmd_history_len(17'd2),
        .cmd_token_count(4'd1), .cmd_kv_head_base(head_base),
        .cmd_kv_head_count(3'd2),
        .hist_k_data(history_data[0]), .hist_k_valid(history_valid[0]),
        .hist_k_ready(history_ready[0]), .hist_k_last(history_last[0]),
        .hist_k_error(history_error[0]),
        .hist_v_data(history_data[1]), .hist_v_valid(history_valid[1]),
        .hist_v_ready(history_ready[1]), .hist_v_last(history_last[1]),
        .hist_v_error(history_error[1]),
        .newkv_rd_req_valid(arena_req_valid), .newkv_rd_req_ready(arena_req_ready),
        .newkv_rd_req_wave(arena_req_wave), .newkv_rd_req_addr(arena_req_addr),
        .newkv_rd_rsp_valid(arena_rsp_valid), .newkv_rd_rsp_ready(arena_rsp_ready),
        .newkv_rd_rsp_data(arena_rsp_data), .newkv_rd_rsp_error(1'b0),
        .k_data(joined_data[0]), .k_valid(joined_valid[0]),
        .k_ready(consumer_ready[0]), .k_last(joined_last[0]),
        .v_data(joined_data[1]), .v_valid(joined_valid[1]),
        .v_ready(consumer_ready[1]), .v_last(joined_last[1]),
        .busy(join_busy), .done_valid(join_done), .done_ready(join_done_ready),
        .done_error(join_error), .done_status(join_status)
    );

    assign arena_req_ready = !arena_rsp_valid && cycle % 3 != 0;
    always @(posedge clk) begin
        if (!rst_n) begin
            arena_rsp_valid <= 0;
        end else begin
            if (arena_rsp_valid && arena_rsp_ready)
                arena_rsp_valid <= 0;
            if (arena_req_valid && arena_req_ready) begin
                if (arena_req_wave || arena_req_addr[9:7] < head_base[2:0] ||
                    arena_req_addr[9:7] >= head_base[2:0] + 3'd2)
                    $fatal(1, "unexpected local KV request addr=%h", arena_req_addr);
                arena_rsp_valid <= 1;
                arena_rsp_data <= {4{local_scalar(arena_req_addr)}};
            end
        end
    end

    genvar port;
    generate for (port = 0; port < 2; port = port + 1) begin : g_history
        wire [39:0] araddr;
        wire [7:0] arlen;
        wire [2:0] arsize;
        wire [1:0] arburst;
        wire arvalid, rready;
        reg active = 0;
        reg [39:0] next_addr = 0;
        integer remaining = 0;
        integer response_ordinal = 0;
        reg [127:0] rdata = 0;
        reg [1:0] rresp = 0;
        reg rlast = 0;
        reg rvalid = 0;
        wire arready = !active && !rvalid;
        wire [63:0] command_address = {24'd0, layer_base} +
            64'(integer'(head_base) * 256 + port * 2048);
        assign buffer_full[port] = reader.spill_valid_q;

        axi_read128 reader (
            .clk(clk), .rst_n(rst_n), .clear(1'b0), .abort_run(abort_run),
            .cmd_valid(start), .cmd_ready(reader_ready[port]),
            .cmd_addr(command_address), .cmd_segment_beats(32'd32),
            .cmd_stride_bytes(32'd4096), .cmd_repeats(17'd2),
            .out_data(history_data[port]), .out_valid(history_valid[port]),
            .out_ready(history_ready[port]), .out_last(history_last[port]),
            .out_error(history_error[port]), .busy(reader_busy[port]),
            .done_valid(reader_done[port]), .done_ready(1'b1),
            .done_error(reader_error[port]), .done_status(reader_status[port]),
            .m_axi_araddr(araddr), .m_axi_arlen(arlen), .m_axi_arsize(arsize),
            .m_axi_arburst(arburst), .m_axi_arvalid(arvalid), .m_axi_arready(arready),
            .m_axi_rdata(rdata), .m_axi_rresp(rresp), .m_axi_rlast(rlast),
            .m_axi_rvalid(rvalid), .m_axi_rready(rready)
        );

        // Each slave holds its payload until RREADY. Abort does not reset the
        // slave: the real reader must drain the outstanding AXI transaction.
        always @(posedge clk) begin
            if (!rst_n) begin
                active <= 0;
                rvalid <= 0;
                ar_count[port] <= 0;
                response_ordinal <= 0;
            end else begin
                if (case_start) begin
                    ar_count[port] <= 0;
                    response_ordinal <= 0;
                    if (active || rvalid)
                        $fatal(1, "new history command escaped before AXI drain");
                end
                if (arvalid && arready) begin
                    if (ar_count[port] >= 2 ||
                        araddr != history_address(port, ar_count[port] * 32) ||
                        arlen != 8'd31 || arsize != 3'd4 || arburst != 2'b01)
                        $fatal(1, "history repeat/head address mismatch port=%0d addr=%h", port, araddr);
                    active <= 1;
                    next_addr <= araddr;
                    remaining <= 32;
                    ar_count[port] <= ar_count[port] + 1;
                end
                if (active && !rvalid) begin
                    rvalid <= 1;
                    rdata <= memory_record(next_addr);
                    rresp <= inject_port == port && response_ordinal == 2 ? 2'b10 : 2'b00;
                    rlast <= remaining == 1;
                end
                if (rvalid && rready) begin
                    response_ordinal <= response_ordinal + 1;
                    if (remaining == 1) begin
                        active <= 0;
                        rvalid <= 0;
                        rlast <= 0;
                    end else begin
                        remaining <= remaining - 1;
                        next_addr <= next_addr + 40'd16;
                        rdata <= memory_record(next_addr + 40'd16);
                        rresp <= inject_port == port && response_ordinal + 1 == 2 ? 2'b10 : 2'b00;
                        rlast <= remaining == 2;
                    end
                end
            end
        end
    end endgenerate

    integer kind;
    always @(posedge clk) begin
        cycle <= cycle + 1;
        if (!rst_n || case_start) begin
            saw_full <= 0;
            held_output <= 0;
            for (kind = 0; kind < 2; kind = kind + 1) begin
                history_count[kind] <= 0;
                output_count[kind] <= 0;
                reader_done_count[kind] <= 0;
            end
        end else if (!abort_run) begin
            saw_full <= saw_full | buffer_full;
            for (kind = 0; kind < 2; kind = kind + 1) begin
                if (history_valid[kind] && history_ready[kind]) begin
                    if (history_data[kind] !== memory_record(history_address(kind, history_count[kind])) ||
                        history_last[kind] !== (history_count[kind] == 63) ||
                        history_error[kind] !== (inject_port == kind && history_count[kind] == 2))
                        $fatal(1, "history payload/last/error mismatch port=%0d index=%0d", kind, history_count[kind]);
                    history_count[kind] <= history_count[kind] + 1;
                end
                if (joined_valid[kind] && consumer_ready[kind]) begin
                    if (output_count[kind] >= 96 ||
                        joined_data[kind] !== expected_output(kind, output_count[kind]) ||
                        joined_last[kind] !== (output_count[kind] == 95))
                        $fatal(1, "joined KV ordering mismatch port=%0d index=%0d", kind, output_count[kind]);
                    output_count[kind] <= output_count[kind] + 1;
                end
                if (held_output[kind] && !join_error &&
                    (!joined_valid[kind] || {joined_last[kind], joined_data[kind]} !== held_record[kind]))
                    $fatal(1, "joined KV changed under consumer stall port=%0d", kind);
                held_output[kind] <= joined_valid[kind] && !consumer_ready[kind];
                held_record[kind] <= {joined_last[kind], joined_data[kind]};
                if (reader_done[kind]) begin
                    if (history_count[kind] != 64 || history_valid[kind] || buffer_full[kind] || reader_error[kind])
                        $fatal(1, "history reader retired before its output drained port=%0d", kind);
                    reader_done_count[kind] <= reader_done_count[kind] + 1;
                end
            end
            if (join_done && !join_error && (output_count[0] != 96 || output_count[1] != 96))
                $fatal(1, "join completed before both consumers accepted all records");
        end else begin
            held_output <= 0;
        end
    end

    task automatic launch(input [3:0] group_base, input integer fault_port);
        begin
            @(negedge clk);
            if (!join_ready || reader_ready != 2'b11)
                $fatal(1, "history pair was not idle before launch");
            head_base = group_base;
            layer_base = layer_base + 40'h10000;
            inject_port = fault_port;
            release_consumer = 0;
            patterned_stalls = 0;
            case_start = 1;
            @(negedge clk);
            case_start = 0;
            start = 1;
            @(negedge clk);
            start = 0;
            wait (buffer_full == 2'b11);
            @(negedge clk);
            if (!reader_busy[0] || !reader_busy[1] || joined_valid != 2'b11)
                $fatal(1, "history pair did not fill behind stalled join consumers");
        end
    endtask

    task automatic cancel_and_drain;
        integer deadline;
        begin
            abort_run = 1;
            release_consumer = 0;
            @(negedge clk);
            if (history_valid != 0 || buffer_full != 0 || joined_valid != 0 || join_done)
                $fatal(1, "canceled history retained records or completion");
            deadline = cycle + 200;
            while (reader_busy != 0 && cycle < deadline) begin
                @(negedge clk);
                if (history_valid != 0 || joined_valid != 0 || reader_done != 0 || join_done)
                    $fatal(1, "history drain published canceled work");
            end
            if (reader_busy != 0 || g_history[0].active || g_history[1].active)
                $fatal(1, "history AXI cancellation did not drain");
            abort_run = 0;
            repeat (3) @(negedge clk);
            if (!join_ready || reader_ready != 2'b11 || join_busy || join_done)
                $fatal(1, "history pair did not release ownership after drain");
        end
    endtask

    task automatic finish_good;
        begin
            // Different readiness schedules exercise independent K/V cursors.
            release_consumer = 2'b01;
            repeat (9) @(negedge clk);
            if (!buffer_full[1] || output_count[0] == 0 || output_count[1] != 0)
                $fatal(1, "independent K/V consumer stalls were not exercised");
            release_consumer = 2'b11;
            patterned_stalls = 1;
            wait (join_done);
            @(negedge clk);
            if (join_error || join_status != 0 || saw_full != 2'b11 ||
                output_count[0] != 96 || output_count[1] != 96 ||
                history_count[0] != 64 || history_count[1] != 64 ||
                ar_count[0] != 2 || ar_count[1] != 2 ||
                reader_done_count[0] != 1 || reader_done_count[1] != 1)
                $fatal(1, "history/local completion coverage mismatch");
            repeat (3) @(negedge clk);
            join_done_ready = 1;
            @(negedge clk);
            join_done_ready = 0;
        end
    endtask

    initial begin
        repeat (4) @(negedge clk);
        rst_n = 1;
        launch(4'd2, -1);
        cancel_and_drain();
        launch(4'd2, -1);
        finish_good();

        // K's error is queued behind its first good record while V is full.
        // The service's parent abort policy is applied after the join reports
        // that error; both real movers must quarantine their unfinished bursts.
        launch(4'd4, 0);
        release_consumer = 2'b01;
        wait (join_done);
        @(negedge clk);
        if (!join_error || join_status != 8'h02 || !buffer_full[1] ||
            output_count[1] != 0 || output_count[0] >= 64)
            $fatal(1, "one-sided K error did not preserve the stalled V sibling");
        cancel_and_drain();
        launch(4'd4, -1);
        finish_good();
        $display("PASS real history readers/join: tagged K/V, two repeats, independent full buffers, abort/error drain and retry");
        $finish;
    end

    initial begin
        #200000;
        $fatal(1, "real history reader integration timeout");
    end
endmodule

`default_nettype wire
