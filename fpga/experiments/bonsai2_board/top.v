`default_nettype none
// Explicit opt-in KR260 shell for the experimental canonical command engine.
// AXI-Lite identity/version/layout are supplied by its distinct mailbox. This
// shell shares the established PS/clock/reset/fan wiring, not the old compute
// datapath. It cannot be used with the production installed-program ABI.
module bonsai2_top #(parameter integer ADDR_W=40) (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 s_axi_aclk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF S_AXI:M_AXI_W0:M_AXI_W1:M_AXI_W2:M_AXI_W3:M_AXI_DMA:M_AXI_PLAN, ASSOCIATED_RESET s_axi_aresetn" *)
    input  wire                 s_axi_aclk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 s_axi_aresetn RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    input  wire                 s_axi_aresetn,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI AWADDR" *)
    input  wire [11:0]          s_axi_awaddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI AWPROT" *)
    input  wire [2:0]           s_axi_awprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI AWVALID" *)
    input  wire                 s_axi_awvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI AWREADY" *)
    output wire                 s_axi_awready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI WDATA" *)
    input  wire [31:0]          s_axi_wdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI WSTRB" *)
    input  wire [3:0]           s_axi_wstrb,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI WVALID" *)
    input  wire                 s_axi_wvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI WREADY" *)
    output wire                 s_axi_wready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI BRESP" *)
    output wire [1:0]           s_axi_bresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI BVALID" *)
    output wire                 s_axi_bvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI BREADY" *)
    input  wire                 s_axi_bready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI ARADDR" *)
    input  wire [11:0]          s_axi_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI ARPROT" *)
    input  wire [2:0]           s_axi_arprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI ARVALID" *)
    input  wire                 s_axi_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI ARREADY" *)
    output wire                 s_axi_arready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI RDATA" *)
    output wire [31:0]          s_axi_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI RRESP" *)
    output wire [1:0]           s_axi_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI RVALID" *)
    output wire                 s_axi_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI RREADY" *)
    input  wire                 s_axi_rready,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W0 ARADDR" *)
    (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME M_AXI_W0, PROTOCOL AXI4, DATA_WIDTH 128, ADDR_WIDTH 40, READ_WRITE_MODE READ_ONLY" *)
    output wire [ADDR_W-1:0]    m_axi_w0_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W0 ARLEN" *)
    output wire [7:0]           m_axi_w0_arlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W0 ARSIZE" *)
    output wire [2:0]           m_axi_w0_arsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W0 ARBURST" *)
    output wire [1:0]           m_axi_w0_arburst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W0 ARVALID" *)
    output wire                 m_axi_w0_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W0 ARREADY" *)
    input  wire                 m_axi_w0_arready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W0 RDATA" *)
    input  wire [127:0]         m_axi_w0_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W0 RRESP" *)
    input  wire [1:0]           m_axi_w0_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W0 RLAST" *)
    input  wire                 m_axi_w0_rlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W0 RVALID" *)
    input  wire                 m_axi_w0_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W0 RREADY" *)
    output wire                 m_axi_w0_rready,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W1 ARADDR" *)
    (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME M_AXI_W1, PROTOCOL AXI4, DATA_WIDTH 128, ADDR_WIDTH 40, READ_WRITE_MODE READ_ONLY" *)
    output wire [ADDR_W-1:0]    m_axi_w1_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W1 ARLEN" *)
    output wire [7:0]           m_axi_w1_arlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W1 ARSIZE" *)
    output wire [2:0]           m_axi_w1_arsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W1 ARBURST" *)
    output wire [1:0]           m_axi_w1_arburst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W1 ARVALID" *)
    output wire                 m_axi_w1_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W1 ARREADY" *)
    input  wire                 m_axi_w1_arready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W1 RDATA" *)
    input  wire [127:0]         m_axi_w1_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W1 RRESP" *)
    input  wire [1:0]           m_axi_w1_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W1 RLAST" *)
    input  wire                 m_axi_w1_rlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W1 RVALID" *)
    input  wire                 m_axi_w1_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W1 RREADY" *)
    output wire                 m_axi_w1_rready,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W2 ARADDR" *)
    (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME M_AXI_W2, PROTOCOL AXI4, DATA_WIDTH 128, ADDR_WIDTH 40, READ_WRITE_MODE READ_ONLY" *)
    output wire [ADDR_W-1:0]    m_axi_w2_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W2 ARLEN" *)
    output wire [7:0]           m_axi_w2_arlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W2 ARSIZE" *)
    output wire [2:0]           m_axi_w2_arsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W2 ARBURST" *)
    output wire [1:0]           m_axi_w2_arburst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W2 ARVALID" *)
    output wire                 m_axi_w2_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W2 ARREADY" *)
    input  wire                 m_axi_w2_arready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W2 RDATA" *)
    input  wire [127:0]         m_axi_w2_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W2 RRESP" *)
    input  wire [1:0]           m_axi_w2_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W2 RLAST" *)
    input  wire                 m_axi_w2_rlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W2 RVALID" *)
    input  wire                 m_axi_w2_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W2 RREADY" *)
    output wire                 m_axi_w2_rready,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W3 ARADDR" *)
    (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME M_AXI_W3, PROTOCOL AXI4, DATA_WIDTH 128, ADDR_WIDTH 40, READ_WRITE_MODE READ_ONLY" *)
    output wire [ADDR_W-1:0]    m_axi_w3_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W3 ARLEN" *)
    output wire [7:0]           m_axi_w3_arlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W3 ARSIZE" *)
    output wire [2:0]           m_axi_w3_arsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W3 ARBURST" *)
    output wire [1:0]           m_axi_w3_arburst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W3 ARVALID" *)
    output wire                 m_axi_w3_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W3 ARREADY" *)
    input  wire                 m_axi_w3_arready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W3 RDATA" *)
    input  wire [127:0]         m_axi_w3_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W3 RRESP" *)
    input  wire [1:0]           m_axi_w3_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W3 RLAST" *)
    input  wire                 m_axi_w3_rlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W3 RVALID" *)
    input  wire                 m_axi_w3_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_W3 RREADY" *)
    output wire                 m_axi_w3_rready,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_PLAN ARADDR" *)
    (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME M_AXI_PLAN, PROTOCOL AXI4, DATA_WIDTH 128, ADDR_WIDTH 40, READ_WRITE_MODE READ_ONLY" *)
    output wire [ADDR_W-1:0]    m_axi_plan_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_PLAN ARLEN" *)
    output wire [7:0]           m_axi_plan_arlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_PLAN ARSIZE" *)
    output wire [2:0]           m_axi_plan_arsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_PLAN ARBURST" *)
    output wire [1:0]           m_axi_plan_arburst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_PLAN ARVALID" *)
    output wire                 m_axi_plan_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_PLAN ARREADY" *)
    input  wire                 m_axi_plan_arready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_PLAN RDATA" *)
    input  wire [127:0]         m_axi_plan_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_PLAN RRESP" *)
    input  wire [1:0]           m_axi_plan_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_PLAN RLAST" *)
    input  wire                 m_axi_plan_rlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_PLAN RVALID" *)
    input  wire                 m_axi_plan_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_PLAN RREADY" *)
    output wire                 m_axi_plan_rready,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_DMA ARADDR" *)
    (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME M_AXI_DMA, PROTOCOL AXI4, DATA_WIDTH 128, ADDR_WIDTH 40, READ_WRITE_MODE READ_WRITE" *)
    output wire [ADDR_W-1:0] m_axi_dma_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_DMA ARLEN" *)
    output wire [7:0] m_axi_dma_arlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_DMA ARSIZE" *)
    output wire [2:0] m_axi_dma_arsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_DMA ARBURST" *)
    output wire [1:0] m_axi_dma_arburst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_DMA ARVALID" *)
    output wire m_axi_dma_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_DMA ARREADY" *)
    input wire m_axi_dma_arready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_DMA RDATA" *)
    input wire [127:0] m_axi_dma_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_DMA RRESP" *)
    input wire [1:0] m_axi_dma_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_DMA RLAST" *)
    input wire m_axi_dma_rlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_DMA RVALID" *)
    input wire m_axi_dma_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_DMA RREADY" *)
    output wire m_axi_dma_rready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_DMA AWADDR" *)
    output wire [ADDR_W-1:0] m_axi_dma_awaddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_DMA AWLEN" *)
    output wire [7:0] m_axi_dma_awlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_DMA AWSIZE" *)
    output wire [2:0] m_axi_dma_awsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_DMA AWBURST" *)
    output wire [1:0] m_axi_dma_awburst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_DMA AWVALID" *)
    output wire m_axi_dma_awvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_DMA AWREADY" *)
    input wire m_axi_dma_awready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_DMA WDATA" *)
    output wire [127:0] m_axi_dma_wdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_DMA WSTRB" *)
    output wire [15:0] m_axi_dma_wstrb,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_DMA WLAST" *)
    output wire m_axi_dma_wlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_DMA WVALID" *)
    output wire m_axi_dma_wvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_DMA WREADY" *)
    input wire m_axi_dma_wready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_DMA BRESP" *)
    input wire [1:0] m_axi_dma_bresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_DMA BVALID" *)
    input wire m_axi_dma_bvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_DMA BREADY" *)
    output wire m_axi_dma_bready
);
    // The production Qwen3 shell is deliberately not instantiated here.
    // Four weight lanes remain independent HP masters. All other bulk traffic
    // is the shared DMA read/write master on HPC0 in the opt-in board design.
    bonsai2_device #(.ADDR_W(ADDR_W),.LOCAL_STREAM(1)) device(
        .clk(s_axi_aclk),.rst_n(s_axi_aresetn),.clear(1'b0),.busy(),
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
        .host_req_valid(1'b0),.host_req_ready(),.host_req_control(64'd0),.host_req_data(272'd0),
        .host_rsp_valid(),.host_rsp_ready(1'b1),.host_rsp_tag(),.host_rsp_status(),.host_rsp_data(),
        .m_axi_weight_araddr({m_axi_w3_araddr,m_axi_w2_araddr,m_axi_w1_araddr,m_axi_w0_araddr}),
        .m_axi_weight_arlen({m_axi_w3_arlen,m_axi_w2_arlen,m_axi_w1_arlen,m_axi_w0_arlen}),
        .m_axi_weight_arsize({m_axi_w3_arsize,m_axi_w2_arsize,m_axi_w1_arsize,m_axi_w0_arsize}),
        .m_axi_weight_arburst({m_axi_w3_arburst,m_axi_w2_arburst,m_axi_w1_arburst,m_axi_w0_arburst}),
        .m_axi_weight_arvalid({m_axi_w3_arvalid,m_axi_w2_arvalid,m_axi_w1_arvalid,m_axi_w0_arvalid}),
        .m_axi_weight_arready({m_axi_w3_arready,m_axi_w2_arready,m_axi_w1_arready,m_axi_w0_arready}),
        .m_axi_weight_rdata({m_axi_w3_rdata,m_axi_w2_rdata,m_axi_w1_rdata,m_axi_w0_rdata}),
        .m_axi_weight_rresp({m_axi_w3_rresp,m_axi_w2_rresp,m_axi_w1_rresp,m_axi_w0_rresp}),
        .m_axi_weight_rlast({m_axi_w3_rlast,m_axi_w2_rlast,m_axi_w1_rlast,m_axi_w0_rlast}),
        .m_axi_weight_rvalid({m_axi_w3_rvalid,m_axi_w2_rvalid,m_axi_w1_rvalid,m_axi_w0_rvalid}),
        .m_axi_weight_rready({m_axi_w3_rready,m_axi_w2_rready,m_axi_w1_rready,m_axi_w0_rready}),
        .m_axi_plan_araddr(m_axi_plan_araddr),
.m_axi_plan_arlen(m_axi_plan_arlen),
.m_axi_plan_arsize(m_axi_plan_arsize),
.m_axi_plan_arburst(m_axi_plan_arburst),
.m_axi_plan_arvalid(m_axi_plan_arvalid),
.m_axi_plan_arready(m_axi_plan_arready),
.m_axi_plan_rdata(m_axi_plan_rdata),
.m_axi_plan_rresp(m_axi_plan_rresp),
.m_axi_plan_rlast(m_axi_plan_rlast),
.m_axi_plan_rvalid(m_axi_plan_rvalid),
.m_axi_plan_rready(m_axi_plan_rready),
.m_axi_dma_araddr(m_axi_dma_araddr),
        .m_axi_dma_arlen(m_axi_dma_arlen),
        .m_axi_dma_arsize(m_axi_dma_arsize),
        .m_axi_dma_arburst(m_axi_dma_arburst),
        .m_axi_dma_arvalid(m_axi_dma_arvalid),
        .m_axi_dma_arready(m_axi_dma_arready),
        .m_axi_dma_rdata(m_axi_dma_rdata),
        .m_axi_dma_rresp(m_axi_dma_rresp),
        .m_axi_dma_rlast(m_axi_dma_rlast),
        .m_axi_dma_rvalid(m_axi_dma_rvalid),
        .m_axi_dma_rready(m_axi_dma_rready),
        .m_axi_dma_awaddr(m_axi_dma_awaddr),
        .m_axi_dma_awlen(m_axi_dma_awlen),
        .m_axi_dma_awsize(m_axi_dma_awsize),
        .m_axi_dma_awburst(m_axi_dma_awburst),
        .m_axi_dma_awvalid(m_axi_dma_awvalid),
        .m_axi_dma_awready(m_axi_dma_awready),
        .m_axi_dma_wdata(m_axi_dma_wdata),
        .m_axi_dma_wstrb(m_axi_dma_wstrb),
        .m_axi_dma_wlast(m_axi_dma_wlast),
        .m_axi_dma_wvalid(m_axi_dma_wvalid),
        .m_axi_dma_wready(m_axi_dma_wready),
        .m_axi_dma_bresp(m_axi_dma_bresp),
        .m_axi_dma_bvalid(m_axi_dma_bvalid),
        .m_axi_dma_bready(m_axi_dma_bready));
endmodule
`default_nettype wire
