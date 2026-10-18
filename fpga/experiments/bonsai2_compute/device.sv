`default_nettype none
// Canonical experimental device boundary: 128-byte records through one AXI-Lite
// mailbox and one shared compute/memory/DDR system. Diagnostic scratch ports
// exist for simulation only; the board shell ties them inactive. They cannot
// overlap an accepted command or a held completion. CLEAR keeps external AXI
// quarantine active until outstanding transactions drain.
module bonsai2_device #(parameter integer ADDR_W=40) (
    input wire clk,rst_n,clear,output wire busy,
input wire [11:0] s_axi_awaddr,input wire s_axi_awvalid,output wire s_axi_awready,
    input wire [31:0] s_axi_wdata,input wire [3:0] s_axi_wstrb,
    input wire s_axi_wvalid,output wire s_axi_wready,
    output wire [1:0] s_axi_bresp,output wire s_axi_bvalid,input wire s_axi_bready,
    input wire [11:0] s_axi_araddr,input wire s_axi_arvalid,output wire s_axi_arready,
    output wire [31:0] s_axi_rdata,output wire [1:0] s_axi_rresp,
    output wire s_axi_rvalid,input wire s_axi_rready,
    input wire host_req_valid,output wire host_req_ready,
    input wire [63:0] host_req_control,input wire [271:0] host_req_data,
    output wire host_rsp_valid,input wire host_rsp_ready,
    output wire [31:0] host_rsp_tag,output wire [7:0] host_rsp_status,
    output wire [271:0] host_rsp_data,
    output wire [4*ADDR_W-1:0] m_axi_weight_araddr,
    output wire [31:0] m_axi_weight_arlen,output wire [11:0] m_axi_weight_arsize,
    output wire [7:0] m_axi_weight_arburst,
    output wire [3:0] m_axi_weight_arvalid,input wire [3:0] m_axi_weight_arready,
    input wire [511:0] m_axi_weight_rdata,input wire [7:0] m_axi_weight_rresp,
    input wire [3:0] m_axi_weight_rlast,m_axi_weight_rvalid,
    output wire [3:0] m_axi_weight_rready,
    output wire [ADDR_W-1:0] m_axi_dma_araddr,
    output wire [7:0] m_axi_dma_arlen,output wire [2:0] m_axi_dma_arsize,
    output wire [1:0] m_axi_dma_arburst,
    output wire m_axi_dma_arvalid,input wire m_axi_dma_arready,
    input wire [127:0] m_axi_dma_rdata,input wire [1:0] m_axi_dma_rresp,
    input wire m_axi_dma_rlast,m_axi_dma_rvalid,output wire m_axi_dma_rready,
    output wire [ADDR_W-1:0] m_axi_dma_awaddr,
    output wire [7:0] m_axi_dma_awlen,output wire [2:0] m_axi_dma_awsize,
    output wire [1:0] m_axi_dma_awburst,
    output wire m_axi_dma_awvalid,input wire m_axi_dma_awready,
    output wire [127:0] m_axi_dma_wdata,output wire [15:0] m_axi_dma_wstrb,
    output wire m_axi_dma_wlast,m_axi_dma_wvalid,input wire m_axi_dma_wready,
    input wire [1:0] m_axi_dma_bresp,input wire m_axi_dma_bvalid,
    output wire m_axi_dma_bready
);
    wire cfg_valid;
    wire cfg_ready;
    wire [7:0] cfg_op;
    wire [31:0] cfg_tag;
    wire [3:0] cfg_tokens;
    wire [15:0] cfg_columns;
    wire cfg_l2;
    wire [31:0] cfg_epsilon;
    wire [1:0] cfg_source_region,cfg_destination_region,cfg_aux_region;
    wire [16:0] cfg_source_offset,cfg_destination_offset,cfg_aux_offset;
    wire [16:0] cfg_output_stride;
    wire [2:0] cfg_first_token;
    wire [7:0] cfg_first_block;
    wire [11:0] cfg_regions;
    wire [101:0] cfg_offsets;
    wire [255:0] cfg_parameters,cfg_addresses;
    wire [63:0] cfg_external_address;
    wire [16:0] cfg_byte_count;
    
    wire done_valid;
    wire done_ready;
    wire [31:0] done_tag;
    wire [7:0] done_status;
wire system_clear,command_busy,system_busy;
assign busy=command_busy || system_busy;
wire core_host_ready,core_host_response;
assign host_req_ready=!command_busy&&core_host_ready;
assign host_rsp_valid=!command_busy&&core_host_response;
wire [31:0] protocol_version;
bonsai2_system #(.ADDR_W(ADDR_W)) core(.clk(clk),
.rst_n(rst_n),
.clear(system_clear),
.protocol_version(protocol_version),
.cfg_valid(cfg_valid),
.cfg_ready(cfg_ready),
.cfg_op(cfg_op),
.cfg_tag(cfg_tag),
.cfg_tokens(cfg_tokens),
.cfg_columns(cfg_columns),
.cfg_l2(cfg_l2),
.cfg_epsilon(cfg_epsilon),
.cfg_source_region(cfg_source_region),
.cfg_destination_region(cfg_destination_region),
.cfg_aux_region(cfg_aux_region),
.cfg_source_offset(cfg_source_offset),
.cfg_destination_offset(cfg_destination_offset),
.cfg_aux_offset(cfg_aux_offset),
.cfg_output_stride(cfg_output_stride),
.cfg_first_token(cfg_first_token),
.cfg_first_block(cfg_first_block),
.cfg_regions(cfg_regions),
.cfg_offsets(cfg_offsets),
.cfg_parameters(cfg_parameters),
.cfg_addresses(cfg_addresses),
.cfg_external_address(cfg_external_address),
.cfg_byte_count(cfg_byte_count),
.busy(system_busy),
.done_valid(done_valid),
.done_ready(done_ready),
.done_tag(done_tag),
.done_status(done_status),
.host_req_valid(!command_busy&&host_req_valid),
.host_req_ready(core_host_ready),
.host_req_control(host_req_control),
.host_req_data(host_req_data),
.host_rsp_valid(core_host_response),
.host_rsp_ready(!command_busy&&host_rsp_ready),
.host_rsp_tag(host_rsp_tag),
.host_rsp_status(host_rsp_status),
.host_rsp_data(host_rsp_data),
.m_axi_weight_araddr(m_axi_weight_araddr),
.m_axi_weight_arlen(m_axi_weight_arlen),
.m_axi_weight_arsize(m_axi_weight_arsize),
.m_axi_weight_arburst(m_axi_weight_arburst),
.m_axi_weight_arvalid(m_axi_weight_arvalid),
.m_axi_weight_arready(m_axi_weight_arready),
.m_axi_weight_rdata(m_axi_weight_rdata),
.m_axi_weight_rresp(m_axi_weight_rresp),
.m_axi_weight_rlast(m_axi_weight_rlast),
.m_axi_weight_rvalid(m_axi_weight_rvalid),
.m_axi_weight_rready(m_axi_weight_rready),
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
bonsai2_command_mailbox front(.clk(clk),
.rst_n(rst_n),
.clear(clear),
.system_clear(system_clear),.command_busy(command_busy),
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
.cfg_valid(cfg_valid),
.cfg_ready(cfg_ready),
.system_busy(system_busy),
.cfg_op(cfg_op),
.cfg_tag(cfg_tag),
.cfg_tokens(cfg_tokens),
.cfg_columns(cfg_columns),
.cfg_l2(cfg_l2),
.cfg_epsilon(cfg_epsilon),
.cfg_source_region(cfg_source_region),
.cfg_destination_region(cfg_destination_region),
.cfg_aux_region(cfg_aux_region),
.cfg_source_offset(cfg_source_offset),
.cfg_destination_offset(cfg_destination_offset),
.cfg_aux_offset(cfg_aux_offset),
.cfg_output_stride(cfg_output_stride),
.cfg_first_token(cfg_first_token),
.cfg_external_address(cfg_external_address),
.cfg_byte_count(cfg_byte_count),
.cfg_first_block(cfg_first_block),
.cfg_regions(cfg_regions),
.cfg_offsets(cfg_offsets),
.cfg_parameters(cfg_parameters),
.cfg_addresses(cfg_addresses),
.done_valid(done_valid),
.done_ready(done_ready),
.done_tag(done_tag),
.done_status(done_status));
endmodule
`default_nettype wire
