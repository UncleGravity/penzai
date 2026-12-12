// SPDX-License-Identifier: Apache-2.0
`default_nettype none

// End-to-end Verilator co-simulation top connecting the KR260 AXI4-Lite FIFO bridge
// (fpga/bridge/axi_asic_bridge.sv) directly to the GF180 Profile-2 ASIC endpoint
// (penzai-silicon/hardware/ip/accelerator/platform/fp32_matmul_endpoint.sv).
module asic_bridge_cosim_top (
    input  wire        aclk,
    input  wire        aresetn,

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

    input  wire        link_available,
    output wire        if_enable_req,
    output wire        asic_irq,
    output wire        core_rst_n
);
    wire [31:0] h2c_data;
    wire        h2c_valid, h2c_ready;
    wire [7:0]  c2h_data;
    wire        c2h_valid, c2h_ready;
    wire        asic_rst_n;

    axi_asic_bridge u_bridge (
        .aclk(aclk),
        .ctrl_ready(1'b1), // No forwarded clock in the standalone AXI fixture.
        .aresetn(aresetn),
        .s_axi_awaddr(s_axi_awaddr),
        .s_axi_awvalid(s_axi_awvalid),
        .s_axi_awready(s_axi_awready),
        .s_axi_wdata(s_axi_wdata),
        .s_axi_wstrb(s_axi_wstrb),
        .s_axi_wvalid(s_axi_wvalid),
        .s_axi_wready(s_axi_wready),
        .s_axi_bresp(s_axi_bresp),
        .s_axi_bvalid(s_axi_bvalid),
        .s_axi_bready(s_axi_bready),
        .s_axi_araddr(s_axi_araddr),
        .s_axi_arvalid(s_axi_arvalid),
        .s_axi_arready(s_axi_arready),
        .s_axi_rdata(s_axi_rdata),
        .s_axi_rresp(s_axi_rresp),
        .s_axi_rvalid(s_axi_rvalid),
        .s_axi_rready(s_axi_rready),
        .h2c_data(h2c_data),
        .h2c_valid(h2c_valid),
        .h2c_ready(h2c_ready),
        .c2h_data(c2h_data),
        .c2h_valid(c2h_valid),
        .c2h_ready(c2h_ready),
        .asic_irq(1'b0), // The socket interrupt is physically isolated from the FPGA.
        .if_enabled(if_enable_req && link_available),
        .link_up(link_available && asic_rst_n),
        .if_enable_req(if_enable_req),
        .asic_rst_n(asic_rst_n)
    );

    fp32_matmul_endpoint #(
        .MAX_TRANSFER_BYTES(4096)
    ) u_asic (
        .clk(aclk),
        .rst_n(asic_rst_n && link_available),
        .h2c_data(h2c_data),
        .h2c_valid(h2c_valid),
        .h2c_ready(h2c_ready),
        .c2h_data(c2h_data),
        .c2h_valid(c2h_valid),
        .c2h_ready(c2h_ready),
        .irq(asic_irq),
        .core_rst_n(core_rst_n)
    );
endmodule

`default_nettype wire
