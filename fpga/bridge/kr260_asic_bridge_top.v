// SPDX-License-Identifier: Apache-2.0
`default_nettype none

// Physical KR260 top-level module for Vivado BD integration of the GF180 Profile-2 Rev 3
// ASIC bridge. Connects PS AXI4-Lite (0xA0010000) -> axi_asic_bridge -> stream_link_host
// (25 MHz physical link at 100 MHz aclk, QUARTER_CYCLES=1) -> all 54
// physical KR260 motherboard LVCMOS33 pins.
module kr260_asic_bridge_top #(
    parameter integer QUARTER_CYCLES = 1
) (
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF s_axi, ASSOCIATED_RESET aresetn" *)
    input  wire        aclk,
    input  wire        aresetn,

    // AXI4-Lite slave interface (connected to ZynqMP PS M_AXI_HPM0_FPD)
    input  wire [7:0]  s_axi_awaddr,
    input  wire        s_axi_awvalid,
    output wire        s_axi_awready,
    input  wire [31:0] s_axi_wdata,
    input  wire [3:0]  s_axi_wstrb,
    input  wire        s_axi_wvalid,
    output wire        s_axi_wready,
    output wire [1:0]  s_axi_bresp,
    output wire        s_axi_bvalid,
    input  wire        s_axi_bready,
    input  wire [7:0]  s_axi_araddr,
    input  wire        s_axi_arvalid,
    output wire        s_axi_arready,
    output wire [31:0] s_axi_rdata,
    output wire [1:0]  s_axi_rresp,
    output wire        s_axi_rvalid,
    input  wire        s_axi_rready,

    // 54 physical KR260 -> motherboard LVCMOS33 pins (constrained by kr260_asic_bridge.xdc)
    output wire [31:0] h2c_data,
    output wire        h2c_valid,
    input  wire        h2c_ready,
    input  wire [7:0]  c2h_data,
    input  wire        c2h_valid,
    output wire        c2h_ready,
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 link_clk CLK" *)
    (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME link_clk, FREQ_HZ 25000000" *)
    output wire        link_clk,
    output wire        reset_n,
    output wire        if_enable,
    input  wire        if_power_good_n,
    output wire        spi_cs_n,
    output wire        spi_sclk,
    output wire        spi_mosi,
    input  wire        spi_miso,
    output wire        irq,
    input  wire        c2h_clk
);
    wire [31:0] tx_data;
    wire        tx_valid;
    wire        tx_ready;
    wire [7:0]  rx_data;
    wire        rx_valid;
    wire        rx_ready;
    wire        link_active;
    wire        asic_rst_n;

    // Synchronize active-low power-good monitor (if_power_good_n == 0 when rails are valid)
    (* ASYNC_REG = "TRUE" *) reg [1:0] pg_n_sync;
    always @(posedge aclk) begin
        if (!aresetn) pg_n_sync <= 2'b11;
        else          pg_n_sync <= {pg_n_sync[0], if_power_good_n};
    end
    // Drive OE from a single permit flop. A synchronized PG failure clears
    // it immediately. PG recovery cannot reopen OE on the same edge that
    // revokes the old request, even for a single bad sample.
    reg power_good;
    always @(posedge aclk or posedge pg_n_sync[1]) begin
        if (pg_n_sync[1]) power_good <= 1'b0;
        else              power_good <= aresetn;
    end
    // Use the same +1/+4 ns paired launch as the reviewed exerciser.
    // Home the falling-edge sampler at +6.5 ns, then advance 56/56 ns.
    // A pending ARM cannot enable the socket during either phase walk.
    wire enable_req, sample_clk, launch_clk, late_launch_clk;
    wire locked, settled, busy, fault;
    wire signed [8:0] steps;
    wire at_target = locked && settled && !busy && !fault && steps == 9'sd56;
    kr260_sample_clock sampling_clock (
        .clk(aclk), .rst_n(aresetn), .disarmed(!if_enable),
        .apply(settled && steps == 0), .target_steps(9'sd56),
        .sample_clk(sample_clk), .launch_clk(launch_clk),
        .late_launch_clk(late_launch_clk), .locked(locked),
        .settled(settled), .busy(busy), .fault(fault), .phase_steps(steps)
    );
    assign if_enable = aresetn && enable_req && power_good && at_target;
    wire link_rst_n = if_enable && asic_rst_n;

    // Unused reserved physical inputs
    wire _unused_ok = &{1'b0, spi_miso, c2h_clk};

    // Polling-only motherboard. AB14 is a quiet wire between data lines.
    // R80 must be absent and U2 isolated even when the bridge is disarmed.
    assign irq = 1'b0;

    // CTRL may clear both launch registers asynchronously. Accept a live
    // software write only after the normal falling edge, with both low.
    // The bridge accepts AW and W together. Fault isolation stays immediate.
    wire stop_ready;
    wire ctrl_ok = !link_rst_n || stop_ready;

    axi_asic_bridge u_bridge (
        .aclk          (aclk),
        .aresetn       (aresetn),
        .s_axi_awaddr  (s_axi_awaddr),
        .s_axi_awvalid (s_axi_awvalid),
        .ctrl_ready    (ctrl_ok),
        .s_axi_awready (s_axi_awready),
        .s_axi_wdata   (s_axi_wdata),
        .s_axi_wstrb   (s_axi_wstrb),
        .s_axi_wvalid  (s_axi_wvalid),
        .s_axi_wready  (s_axi_wready),
        .s_axi_bresp   (s_axi_bresp),
        .s_axi_bvalid  (s_axi_bvalid),
        .s_axi_bready  (s_axi_bready),
        .s_axi_araddr  (s_axi_araddr),
        .s_axi_arvalid (s_axi_arvalid),
        .s_axi_arready (s_axi_arready),
        .s_axi_rdata   (s_axi_rdata),
        .s_axi_rresp   (s_axi_rresp),
        .s_axi_rvalid  (s_axi_rvalid),
        .s_axi_rready  (s_axi_rready),
        .h2c_data      (tx_data),
        .h2c_valid     (tx_valid),
        .h2c_ready     (tx_ready),
        .c2h_data      (rx_data),
        .c2h_valid     (rx_valid),
        .c2h_ready     (rx_ready),
        .asic_irq      (1'b0),
        .if_enabled    (if_enable),
        .link_up       (link_active && link_rst_n),
        .if_enable_req (enable_req),
        .asic_rst_n    (asic_rst_n)
    );

    stream_link_host #(.QUARTER_CYCLES(QUARTER_CYCLES)) u_host (
        .clk        (aclk),
        .rst_n      (link_rst_n),
        .pin_enable (if_enable),
        .sample_clk (sample_clk),
        .launch_clk (launch_clk),
        .late_launch_clk (late_launch_clk),
        .tx_data    (tx_data),
        .tx_valid   (tx_valid),
        .tx_ready   (tx_ready),
        .rx_data    (rx_data),
        .rx_valid   (rx_valid),
        .rx_ready   (rx_ready),
        .active     (link_active),
        .stop_ready (stop_ready),
        .link_clk   (link_clk),
        .link_rst_n (reset_n),
        .h2c_data   (h2c_data),
        .h2c_valid  (h2c_valid),
        .h2c_ready  (h2c_ready),
        .c2h_data   (c2h_data),
        .c2h_valid  (c2h_valid),
        .c2h_ready  (c2h_ready)
    );

    assign spi_cs_n  = 1'b1;
    assign spi_sclk  = 1'b0;
    assign spi_mosi  = 1'b0;
endmodule

`default_nettype wire
