`timescale 1ns/1ps

// Exercise the production four-reader zipper, including command admission as
// one transaction: no selected port may start if any selected range is invalid.
module quad_tb;
    reg clk = 0;
    always #2 clk = ~clk;
    reg rst_n = 0;
    reg clear = 0;
    reg abort_run = 0;
    reg cmd_valid = 0;
    wire cmd_ready;
    reg [63:0] cmd_base_addr = 0;
    reg [31:0] cmd_port_beats = 0;
    reg [3:0] cmd_port_mask = 0;
    wire [511:0] weight_data;
    wire weight_valid, weight_last, weight_error;
    reg weight_ready = 1;
    wire busy, done_valid, done_error;
    wire [7:0] done_status;
    reg done_ready = 1;
    wire [159:0] araddr;
    wire [31:0] arlen;
    wire [11:0] arsize;
    wire [7:0] arburst;
    wire [3:0] arvalid;
    reg [3:0] arready = 0;
    reg [511:0] rdata = 0;
    reg [7:0] rresp = 0;
    reg [3:0] rlast = 0;
    reg [3:0] rvalid = 0;
    wire [3:0] rready;

    weight_quad128 dut (
        .clk(clk), .rst_n(rst_n), .clear(clear), .abort_run(abort_run),
        .cmd_valid(cmd_valid), .cmd_ready(cmd_ready),
        .cmd_base_addr(cmd_base_addr), .cmd_port_beats(cmd_port_beats),
        .cmd_port_mask(cmd_port_mask), .weight_data(weight_data),
        .weight_valid(weight_valid), .weight_ready(weight_ready),
        .weight_last(weight_last), .weight_error(weight_error),
        .busy(busy), .done_valid(done_valid), .done_ready(done_ready),
        .done_error(done_error), .done_status(done_status),
        .m_axi_araddr(araddr), .m_axi_arlen(arlen), .m_axi_arsize(arsize),
        .m_axi_arburst(arburst), .m_axi_arvalid(arvalid), .m_axi_arready(arready),
        .m_axi_rdata(rdata), .m_axi_rresp(rresp), .m_axi_rlast(rlast),
        .m_axi_rvalid(rvalid), .m_axi_rready(rready),
        .metrics_axi_r_beats(), .metrics_axi_r_gap_ports(), .metrics_zip_skew()
    );

    function automatic [127:0] data_for(input [39:0] addr);
        data_for = {8'ha5, addr, addr, addr};
    endfunction

    integer cycles = 0;
    integer command_cycle = 0;
    integer output_count = 0;
    integer total_ars = 0;
    integer child_commands = 0;
    integer left_q [4];
    integer ordinal_q [4];
    reg [39:0] addr_q [4];
    reg [3:0] active = 0;
    reg [3:0] ar_stall = 0;
    reg stagger = 0;
    integer inject_port = -1;
    integer inject_beat = -1;
    reg [63:0] expected_base;
    integer expected_beats;
    reg [3:0] expected_mask;
    reg check_output = 0;
    reg streaming = 0;
    integer last_output_cycle = -1;
    reg held = 0;
    reg [513:0] held_record;

    always @(posedge clk) begin
        cycles <= cycles + 1;
        if (!rst_n) begin
            arready <= 0;
            rvalid <= 0;
            active <= 0;
        end else begin
            if (held && !clear && !abort_run &&
                (!weight_valid || {weight_error, weight_last, weight_data} !== held_record))
                $fatal(1, "quad output changed under stall");
            held <= weight_valid && !weight_ready && !clear && !abort_run;
            held_record <= {weight_error, weight_last, weight_data};
            for (integer p = 0; p < 4; p = p + 1) begin
                arready[p] <= !active[p] && !rvalid[p] && !ar_stall[p];
                if (dut.reader_cmd_valid[p] && dut.reader_cmd_ready[p]) begin
                    child_commands = child_commands + 1;
                    if (cycles - command_cycle != 2)
                        $fatal(1, "quad command preparation latency changed: %0d", cycles - command_cycle);
                end
                if (arvalid[p] && arready[p]) begin
                    if (!expected_mask[p] || araddr[p*40 +: 40] !=
                        expected_base + p * expected_beats * 16 ||
                        {1'b0, arlen[p*8 +: 8]} + 9'd1 != expected_beats)
                        $fatal(1, "port %0d address/count mismatch", p);
                    if (arsize[p*3 +: 3] != 4 || arburst[p*2 +: 2] != 1)
                        $fatal(1, "port %0d AXI attributes mismatch", p);
                    total_ars = total_ars + 1;
                    active[p] <= 1;
                    left_q[p] <= expected_beats;
                    ordinal_q[p] <= 0;
                    addr_q[p] <= araddr[p*40 +: 40];
                end
                if (active[p] && !rvalid[p] && (!stagger || cycles % (p+2) == 0)) begin
                    rvalid[p] <= 1;
                    rdata[p*128 +: 128] <= data_for(addr_q[p]);
                    rlast[p] <= left_q[p] == 1;
                    rresp[p*2 +: 2] <= (p == inject_port && ordinal_q[p] == inject_beat) ? 2 : 0;
                end else if (rvalid[p] && rready[p]) begin
                    if (rlast[p]) begin
                        rvalid[p] <= 0;
                        rlast[p] <= 0;
                        active[p] <= 0;
                    end else begin
                        addr_q[p] <= addr_q[p] + 16;
                        left_q[p] <= left_q[p] - 1;
                        ordinal_q[p] <= ordinal_q[p] + 1;
                        rdata[p*128 +: 128] <= data_for(addr_q[p] + 16);
                        rlast[p] <= left_q[p] == 2;
                        rresp[p*2 +: 2] <= (p == inject_port && ordinal_q[p]+1 == inject_beat) ? 2 : 0;
                        if (stagger) rvalid[p] <= 0;
                    end
                end
            end
            if (weight_valid && weight_ready) begin
                if (!check_output) $fatal(1, "unexpected quad output");
                for (integer p = 0; p < 4; p = p + 1) begin
                    if (weight_data[p*128 +: 128] !== (expected_mask[p] ?
                        data_for(40'(expected_base + (p * expected_beats + output_count) * 16)) : 128'd0))
                        $fatal(1, "quad data mismatch port=%0d ordinal=%0d", p, output_count);
                end
                if (weight_last != (output_count == expected_beats-1) ||
                    weight_error != (inject_port >= 0 && output_count == inject_beat))
                    $fatal(1, "quad last/error mismatch ordinal=%0d", output_count);
                if (streaming && output_count != 0 && cycles != last_output_cycle+1)
                    $fatal(1, "quad stream failed one record/cycle");
                output_count <= output_count + 1;
                last_output_cycle <= cycles;
            end
        end
    end

    task automatic launch(input [63:0] base, input [31:0] beats, input [3:0] mask);
        while (!cmd_ready) @(negedge clk);
        @(negedge clk);
        expected_base = base;
        expected_beats = int'(beats);
        expected_mask = mask;
        output_count = 0;
        cmd_base_addr = base;
        cmd_port_beats = beats;
        cmd_port_mask = mask;
        cmd_valid = 1;
        @(posedge clk);
        command_cycle = cycles;
        @(negedge clk);
        cmd_valid = 0;
        // Mutate live inputs immediately: admission must use the capture.
        cmd_base_addr = 64'hffffffffffffffff;
        cmd_port_beats = 0;
        cmd_port_mask = 0;
    endtask

    task automatic finish_command(input bit error_expected, input [7:0] status_expected);
        while (!done_valid) @(negedge clk);
        if (done_error != error_expected || done_status != status_expected)
            $fatal(1, "quad completion mismatch: %0d/%0d status=%0d/%0d",
                   done_error, error_expected, done_status, status_expected);
        if (check_output && output_count != expected_beats)
            $fatal(1, "quad completion before outputs drained");
        @(negedge clk);
    endtask

    task automatic reject(input [63:0] base, input [31:0] beats, input [3:0] mask);
        integer before_ars, before_children;
        before_ars = total_ars;
        before_children = child_commands;
        check_output = 0;
        launch(base, beats, mask);
        finish_command(1, 1);
        if (total_ars != before_ars || child_commands != before_children)
            $fatal(1, "invalid quad command caused reader side effects");
    endtask

    initial begin
        repeat (4) @(negedge clk);
        rst_n = 1;
        check_output = 1;
        streaming = 1;
        launch(64'h10000, 64, 4'b1111);
        finish_command(0, 0);
        streaming = 0;

        // Independent reader skew plus output backpressure must keep ordering.
        stagger = 1;
        launch(64'h20000, 17, 4'b1111);
        while (!done_valid) begin
            @(negedge clk);
            weight_ready = ($urandom_range(0, 3) != 0);
        end
        weight_ready = 1;
        finish_command(0, 0);
        stagger = 0;
        launch(64'h30000, 7, 4'b0101);
        finish_command(0, 0);
        inject_port = 2;
        inject_beat = 3;
        launch(64'h40000, 8, 4'b1111);
        finish_command(1, 2);
        inject_port = -1;
        inject_beat = -1;

        reject(0, 8, 4'b1111);
        reject(64'h10003, 8, 4'b1111);
        reject(64'h10000, 0, 4'b1111);
        reject(64'h10000, 8, 0);
        reject(64'h0000010000000000, 1, 4'b0001); // 40-bit overflow
        reject(64'h000000fffffffff0, 1, 4'b0011); // mixed good/bad starts
        reject(64'h000000fffffffff0, 2, 4'b0001); // good start, bad last byte
        reject(64'hfffffffffffffff0, 1, 4'b0011); // 64-bit wrap
        reject(64'hf000000000, 32'hffffffff, 4'b1000); // large range overflow

        // Inactive port ranges are irrelevant. Port 0 may end at address
        // 2^40-1 even though ports 1..3 would begin outside the address space.
        // An earlier error on an inactive reader must not poison this retry.
        check_output = 1;
        launch(64'h000000fffffffff0, 1, 4'b0001);
        finish_command(0, 0);
        launch(64'h50000, 8, 4'b1111);
        finish_command(0, 0);

        // Cancellation before child admission has no AXI side effects.
        begin
            integer before_children;
            before_children = child_commands;
            check_output = 0;
            launch(64'h60000, 8, 4'b1111);
            abort_run = 1;
            @(negedge clk);
            abort_run = 0;
            while (!cmd_ready) @(negedge clk);
            if (child_commands != before_children)
                $fatal(1, "quad preparation cancellation issued children");
        end

        // All four accepted AXI bursts are quarantined when clear/abort
        // discards two buffered records per reader.
        for (integer use_clear = 0; use_clear < 2; use_clear = use_clear + 1) begin
            weight_ready = 0;
            launch(64'h70000, 16, 4'b1111);
            wait(dut.g_reader[0].u_reader.spill_valid_q &&
                 dut.g_reader[1].u_reader.spill_valid_q &&
                 dut.g_reader[2].u_reader.spill_valid_q &&
                 dut.g_reader[3].u_reader.spill_valid_q);
            @(negedge clk);
            clear = use_clear != 0;
            abort_run = use_clear == 0;
            @(negedge clk);
            clear = 0;
            abort_run = 0;
            while (!cmd_ready) begin
                @(negedge clk);
                if (weight_valid || done_valid)
                    $fatal(1, "quad cancellation leaked stale records/completion");
            end
        end

        // A partially accepted group must retain the final stalled AR, then
        // drain it too before allowing a new command.
        begin
            integer before_ars;
            before_ars = total_ars;
            ar_stall = 4'b1000;
            @(negedge clk);
            launch(64'h80000, 8, 4'b1111);
            wait(total_ars == before_ars + 3);
            @(negedge clk);
            abort_run = 1;
            repeat (3) begin
                @(negedge clk);
                if (!arvalid[3]) $fatal(1, "quad abort withdrew stalled AR");
            end
            abort_run = 0;
            ar_stall = 0;
            while (!cmd_ready) @(negedge clk);
            if (total_ars != before_ars+4 || weight_valid || done_valid)
                $fatal(1, "quad abort failed to drain every accepted burst");
        end
        weight_ready = 1;
        check_output = 1;
        launch(64'h90000, 8, 4'b1111);
        finish_command(0, 0);
        $display(" weight_quad128: 64-record-1-per-cycle/skew/masks/error-retry/9-invalid/clear/abort PASS prep_cycles=1 cycles=%0d", cycles);
        $finish;
    end

    initial begin
        #200000;
        $fatal(1, "quad timeout state=%0d active=%b outputs=%0d", dut.state_q, active, output_count);
    end
endmodule
