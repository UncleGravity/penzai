// SPDX-License-Identifier: Apache-2.0
// Run from Penzai with a sibling penzai-silicon checkout.
//   host=../penzai-silicon/hardware/targets/kr260-host/rtl
//   iverilog -g2012 -s kr260_bridge_pins_tb -DHOST_PHASE_SWEEP -DHOST_DELAYED_CLOCK \
//     -DHOST_DUTY_CLOCK -o /tmp/bridge_pins.vvp tests/kr260_bridge_pins_tb.sv \
//     fpga/bridge/kr260_asic_bridge_top.v fpga/bridge/axi_asic_bridge.sv \
//     "$host"/kr260_sample_clock.sv "$host"/stream_link_host.sv
//   vvp /tmp/bridge_pins.vvp
`timescale 1ps/1ps
`default_nettype none

// Ideal digital clocks and phase acknowledgments. Physical margins require Vivado.
module BUFG(input wire I, output wire O);
    assign O = I;
endmodule

module MMCME4_ADV #(
    parameter real CLKIN1_PERIOD = 10.0, CLKFBOUT_MULT_F = 10.0, CLKOUT0_DIVIDE_F = 10.0,
    parameter integer DIVCLK_DIVIDE = 1, CLKOUT1_DIVIDE = 10, CLKOUT2_DIVIDE = 10,
    parameter real CLKOUT0_PHASE = 0.0, CLKOUT1_PHASE = 0.0, CLKOUT2_PHASE = 0.0,
    parameter real CLKOUT0_DUTY_CYCLE = 0.5, CLKOUT1_DUTY_CYCLE = 0.5, CLKOUT2_DUTY_CYCLE = 0.5,
    parameter CLKOUT0_USE_FINE_PS = "FALSE", CLKOUT1_USE_FINE_PS = "FALSE",
    parameter CLKOUT2_USE_FINE_PS = "FALSE", CLKFBOUT_USE_FINE_PS = "FALSE",
    parameter COMPENSATION = "AUTO", STARTUP_WAIT = "FALSE"
) (
    input wire CLKIN1, CLKIN2, CLKINSEL, CLKFBIN, PSCLK, PSEN, PSINCDEC,
    input wire [6:0] DADDR,
    input wire DCLK, DEN, DWE, PWRDWN, RST,
    input wire [15:0] DI,
    output wire CLKFBOUT, CLKOUT1, CLKOUT2,
    output reg CLKOUT0 = 0, LOCKED = 0, PSDONE = 0
);
    integer pending = 0, shifts = 0;
    initial begin
        if (CLKIN1_PERIOD != 10 || DIVCLK_DIVIDE != 1 || CLKFBOUT_MULT_F != 10 ||
            CLKOUT0_DIVIDE_F != 10 || CLKOUT1_DIVIDE != 10 || CLKOUT2_DIVIDE != 10 ||
            CLKOUT0_PHASE != 0 || CLKOUT0_USE_FINE_PS != "TRUE" ||
            CLKOUT1_USE_FINE_PS != "FALSE" || CLKOUT2_USE_FINE_PS != "FALSE" ||
            CLKFBOUT_USE_FINE_PS != "FALSE" || CLKOUT0_DUTY_CYCLE != 0.5 ||
            CLKOUT1_DUTY_CYCLE != 0.5 || CLKOUT2_DUTY_CYCLE != 0.5)
            $fatal(1, "Unexpected MMCM configuration");
    end
    assign CLKFBOUT = CLKIN1;
    assign #(10000.0 * CLKOUT1_PHASE / 360.0) CLKOUT1 = CLKIN1;
    assign #(10000.0 * CLKOUT2_PHASE / 360.0) CLKOUT2 = CLKIN1;
    always @(CLKIN1) CLKOUT0 <= #(shifts * 1000.0 / 56.0) CLKIN1;
    always @(posedge PSCLK or posedge RST) begin
        PSDONE <= 0;
        if (RST) begin
            LOCKED <= 0;
            pending <= 0;
            shifts <= 0;
        end else begin
            LOCKED <= kr260_bridge_pins_tb.allow_lock;
            if (PSEN) begin
                if (!LOCKED || pending != 0 || !PSINCDEC) $fatal(1, "Invalid phase request");
                pending <= 4;
            end else if (pending != 0) begin
                pending <= pending - 1;
                if (pending == 1) begin
                    shifts <= shifts + 1;
                    PSDONE <= 1;
                end
            end
        end
    end
endmodule

module kr260_bridge_pins_tb;
    reg aclk = 0, aresetn = 0, allow_lock = 0, if_power_good_n = 0;
    always #5000 aclk = !aclk;
    reg [7:0] addr = 0;
    reg [31:0] wr_data = 0;
    reg wr = 0, rd = 0;
`ifdef POWERED_BRIDGE
    wire [7:0] c2h_data, chip_data;
    wire h2c_ready, c2h_valid, chip_ready, chip_valid, chip_irq;
`else
    reg [7:0] c2h_data = 0;
    reg h2c_ready = 0, c2h_valid = 0;
`endif
    wire awready, wready, bvalid, arready, rvalid, if_enable, link_clk, reset_n;
    wire [1:0] bresp, rresp;
    wire [31:0] rd_data, h2c_data;
    wire h2c_valid, c2h_ready, irq_guard;

    // The ASIC IRQ is isolated on the board. Check the FPGA side even during reset.
    always @(posedge aclk)
        if (irq_guard !== 1'b0 || dut.u_bridge.asic_irq !== 1'b0)
            $fatal(1, "Expected AB14 and polling-only status input to stay low");

    kr260_asic_bridge_top dut (
        .aclk(aclk), .aresetn(aresetn),
        .s_axi_awaddr(addr), .s_axi_awvalid(wr), .s_axi_awready(awready),
        .s_axi_wdata(wr_data), .s_axi_wstrb(4'hf), .s_axi_wvalid(wr), .s_axi_wready(wready),
        .s_axi_bready(1'b1), .s_axi_bvalid(bvalid), .s_axi_bresp(bresp),
        .s_axi_araddr(addr), .s_axi_arvalid(rd), .s_axi_arready(arready),
        .s_axi_rready(1'b1), .s_axi_rvalid(rvalid), .s_axi_rdata(rd_data), .s_axi_rresp(rresp),
        .if_enable(if_enable), .if_power_good_n(if_power_good_n),
        .h2c_data(h2c_data), .h2c_valid(h2c_valid), .h2c_ready(h2c_ready),
        .c2h_data(c2h_data), .c2h_valid(c2h_valid), .c2h_ready(c2h_ready),
        .link_clk(link_clk), .reset_n(reset_n),
        .irq(irq_guard), .c2h_clk(1'b0), .spi_miso(1'b0), .spi_cs_n(), .spi_sclk(), .spi_mosi()
    );

`ifdef POWERED_BRIDGE
    // Functional transport delays keep the returned PRE-edge state at the
    // sampler. Physical delay bounds come from the separate timing replay.
    wire #8000 chip_clk = link_clk;
    wire #8000 chip_reset_n = reset_n;
    wire [31:0] #8000 chip_tx = h2c_data;
    wire #8000 chip_tx_valid = h2c_valid;
    wire #8000 chip_rx_ready = c2h_ready;
    assign #8000 c2h_data = chip_data;
    assign #8000 c2h_valid = chip_valid;
    assign #8000 h2c_ready = chip_ready;
    matmul_chip_tb package_dut (
        .clk(chip_clk), .rst_n(chip_reset_n), .h2c_data(chip_tx),
        .h2c_valid(chip_tx_valid), .h2c_ready(chip_ready),
        .c2h_data(chip_data), .c2h_valid(chip_valid), .c2h_ready(chip_rx_ready), .irq(chip_irq)
    );
    integer fd, tx_count = 0, rx_count = 0, loss_stage;
    reg [15:0] op;
    reg [31:0] value;
    string vectors;
`endif

    task automatic write(input [7:0] regaddr, input [31:0] data);
        @(negedge aclk);
        wr = 1; addr = regaddr; wr_data = data;
        do @(posedge aclk); while (!(awready && wready));
        @(negedge aclk);
        wr = 0;
        if ({bvalid,bresp} !== 3'b100) $fatal(1, "AXI write failed at %h", regaddr);
    endtask

    task automatic check_read(input [7:0] regaddr, input [31:0] mask, expected);
        @(negedge aclk);
        rd = 1; addr = regaddr;
        do @(posedge aclk); while (!arready);
        @(negedge aclk);
        rd = 0;
        if ({rvalid,rresp} !== 3'b100 || (rd_data & mask) !== expected)
            $fatal(1, "AXI %h read %h, expected %h with mask %h", regaddr, rd_data, expected, mask);
    endtask

    task automatic check_off;
        if ({if_enable,reset_n,link_clk,h2c_valid,c2h_ready} !== 5'b0)
            $fatal(1, "Socket is not quiescent");
    endtask

    // Compare the return sampling edge to the PS clock, not to the forwarded rise.
    always @(negedge dut.sample_clk)
        if (if_enable && $time % 10000 != 2500) $fatal(1, "Expected base +7.5 ns sample");
    always @(posedge if_enable)
        if (dut.sampling_clock.mmcm.shifts !== 140 ||
            {dut.locked,dut.settled,dut.fault,dut.power_good,dut.enable_req} !== 5'b11011)
            $fatal(1, "Armed without 140 completed fine shifts and stable lock");

    task automatic startup;
        for (int edges = 0; edges < 8; edges++) begin
            @(posedge link_clk);
            if ($time % 10000 != 6000) $fatal(1, "Expected base +1 ns launch");
            if (reset_n !== (edges >= 4)) $fatal(1, "Wrong reset interval");
            @(negedge link_clk);
            if ($time % 10000 != 9000) $fatal(1, "Expected base +4 ns fall");
        end
        check_read('h08, 'hff, 'hc9);
    endtask
    time last_rise = 0, last_fall = 0;
    always @(posedge link_clk) begin
        if (last_fall != 0 && $time - last_fall != 17000) $fatal(1, "Expected 17 ns low");
        last_rise = $time;
    end
    always @(negedge link_clk or negedge if_enable) begin
        if (!if_enable) last_fall = 0;
        else begin
            if ($time - last_rise != 23000) $fatal(1, "Expected 23 ns high");
            last_fall = $time;
        end
    end

    // Measure from qualified pin enable, or from an accepted warm reset.
    // This catches an early ARM running down the guard while PG/lock is absent.
    time guard_start = 0, first_rise = 0;
    integer enable_count = 0;
    always @(posedge if_enable) begin
        guard_start = $time;
        enable_count++;
    end
    always @(posedge aclk)
        if (if_enable && wr && awready && wready && addr == 'h04 && wr_data[1:0] == 3)
            guard_start = $time;
    always @(posedge link_clk) if (guard_start != 0) begin
        if ($time - guard_start != 111000)
            $fatal(1, "First rise at +%0d ps, expected 111 ns", $time - guard_start);
        first_rise = $time;
        guard_start = 0;
    end
    always @(posedge reset_n)
        if ($time - first_rise != 139000) $fatal(1, "Incorrect reset release");
    always @(posedge dut.link_active)
        if ($time - first_rise != 299000) $fatal(1, "Incorrect settling interval");

    // Start and finish online. In powered mode, +startup_loss=N selects an
    // interruption immediately before the full INFO and known-answer replay.
    task automatic interrupt_startup(input integer stage);
        integer arms;
        if (stage != 3) begin
            write('h04, 1);
            check_off();
        end
        if (stage == 0) begin
            // PG fails at the first sample after OE. It returns one cycle
            // later, just as another CTRL request is accepted. Loss wins.
            fork
                write('h04, 3);
                begin @(negedge aclk); if_power_good_n = 1; end
            join
            if (if_enable !== 1) $fatal(1, "Missed one-cycle enable");
            arms = enable_count;
            if_power_good_n = 0;
            write('h04, 3);
        end else begin
            write('h04, 3);
            if (if_enable !== 1) $fatal(1, "Expected enabled socket");
            arms = enable_count;
            case (stage)
                1: @(negedge link_clk); // Clocking in reset
                2, 4: @(posedge reset_n); // Released, still settling
                3: begin // Warm reset, before the first new rise
                    last_fall = 0;
                    repeat (2) @(negedge aclk);
                    if (reset_n !== 0 || link_clk !== 0) $fatal(1, "Missed warm reset");
                end
                default: $fatal(1, "Unknown startup loss stage");
            endcase
            if (dut.link_active !== 0) $fatal(1, "Expected incomplete startup");
            if (stage == 4) allow_lock = 0;
            else if_power_good_n = 1;
        end
        repeat (5) @(negedge aclk);
        check_off();
        check_read('h08, '1, 'h80);
        if_power_good_n = 0;
        allow_lock = 1;
        repeat (60) @(negedge aclk);
        check_off();
        check_read('h08, '1, 'h80);
        if (enable_count != arms) $fatal(1, "Uncommanded rearm");
        if (stage == 4) begin
            if ({dut.fault,dut.locked} !== 2'b11) $fatal(1, "Expected latched lock fault");
            aresetn = 0;
            repeat (5) @(negedge aclk);
            aresetn = 1;
            wait (dut.settled && dut.steps == 56);
            check_off();
        end
        write('h04, 3);
        startup();
        check_read('h08, '1, 'h004000c9);
        $display("PASS startup loss stage %0d, fresh ARM, 111 ns guard, 4+4 clocks", stage);
    endtask

    initial begin
        #500000000;
        $fatal(1, "Bridge startup or transaction timed out");
    end
    initial begin
        repeat (5) @(negedge aclk);
        aresetn = 1;
        repeat (30) @(negedge aclk);
        check_off();
        check_read('h08, 'hff, 'h80);
        write('h04, 3); // Pending enable while the MMCM is unlocked.
        repeat (20) @(negedge aclk);
        check_off();
        check_read('h08, 'hff, 'he0);
        allow_lock = 1;
        startup();

`ifdef POWERED_BRIDGE
        if ($value$plusargs("startup_loss=%d", loss_stage)) interrupt_startup(loss_stage);
        if (!$value$plusargs("vectors=%s", vectors)) $fatal(1, "Missing +vectors");
        fd = $fopen(vectors, "r");
        if (fd == 0) $fatal(1, "Cannot open vectors");
        while ($fscanf(fd, "%s %h", op, value) == 2) begin
            if (op == "TX") begin
                do check_read('h08, 'hc8, 'hc8); while (!rd_data[0]);
                write('h0c, value);
                tx_count++;
            end else if (op == "RX") begin
                do check_read('h08, 'hc8, 'hc8); while (!rd_data[1]);
                check_read('h10, '1, value);
                rx_count++;
            end else $fatal(1, "Bad vector");
        end
        if (!$feof(fd) || tx_count == 0 || rx_count == 0) $fatal(1, "Incomplete vectors");
        $fclose(fd);
        repeat (8) @(posedge link_clk);
        check_read('h08, 'hcb, 'hc9);
        write('h04, 1);
        check_off();
        $display("PASS powered Rev 3 bridge replay: %0d TX words, %0d RX bytes", tx_count, rx_count);
        $finish;
`else
        write('h0c, 32'hdeadc0de);
        repeat (3) begin
            @(posedge link_clk);
            if ({h2c_valid,h2c_data,c2h_ready} !== {1'b1,32'hdeadc0de,1'b1})
                $fatal(1, "TX data did not survive backpressure");
        end
        // Narrow marker around base +7.5 ns checks where the actual sampler reads.
        #6400; h2c_ready = 1; c2h_valid = 1; c2h_data = 'ha5;
        #200; h2c_ready = 0; c2h_valid = 0; c2h_data = 0;
        @(posedge link_clk);
        if (h2c_valid !== 0) $fatal(1, "TX handshake lost");
        check_read('h08, 'hffff, 'h01cb);
        check_read('h10, '1, 'ha5);
        check_read('h08, 'hffff, 'hc9);

        write('h04, 1);
        check_off();
        repeat (15) @(negedge aclk);
        check_read('h08, 'hff, 'h80);
        write('h04, 3);
        startup();
        if_power_good_n = 1;
        repeat (4) @(negedge aclk);
        check_off();
        if_power_good_n = 0;
        repeat (15) @(negedge aclk);
        check_off();
        check_read('h08, 'hff, 'h80); // A fresh request is required after power loss.
        write('h04, 3);
        startup();
        allow_lock = 0;
        repeat (5) @(negedge aclk);
        check_off();
        allow_lock = 1;
        repeat (15) @(negedge aclk);
        check_off();
        check_read('h08, 'hff, 'h80);
        // Rehome under PS reset, with clocks and power present. Enabling
        // requires software even when all hardware prerequisites are met.
        aresetn = 0;
        repeat (5) @(negedge aclk);
        aresetn = 1;
        wait (dut.settled && dut.steps == 56);
        repeat (15) @(negedge aclk);
        check_off();
        check_read('h08, 'hff, 'h80);
        if_power_good_n = 1;
        repeat (4) @(negedge aclk);
        write('h04, 3);
        repeat (15) @(negedge aclk);
        check_off();
        check_read('h08, '1, 'he0);
        if_power_good_n = 0;
        startup();
        for (int stage = 0; stage < 5; stage++) interrupt_startup(stage);
        $display("PASS KR260 startup, lock, 140 shifts, 23/17 ns, +7.5 ns sampling, TX/RX, disarm and fault shutdown");
        $finish;
`endif
    end
endmodule
`default_nettype wire
