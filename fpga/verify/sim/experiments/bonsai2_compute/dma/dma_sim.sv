`default_nettype none
// Simulation-only host/DMA arbitration over the real registered adapter/RAMs.
module bonsai2_dma_sim #(parameter integer ADDR_W=40)(
    input wire clk, rst_n, clear,
    input wire cfg_valid, output wire cfg_ready,
    input wire [31:0] cfg_tag,
    input wire cfg_store,
    input wire [1:0] cfg_region,
    input wire [63:0] cfg_external_address,
    input wire [16:0] cfg_scratch_offset, cfg_byte_count,
    output wire busy,
    output wire done_valid, input wire done_ready,
    output wire [31:0] done_tag, output wire [7:0] done_status,
    output wire mem_req_valid, output wire mem_req_ready,
    output wire [63:0] mem_req_control, output wire [271:0] mem_req_data,
    output wire mem_rsp_valid, output wire mem_rsp_ready,
    output wire [31:0] mem_rsp_tag, output wire [7:0] mem_rsp_status,
    output wire [271:0] mem_rsp_data,
    output wire [ADDR_W-1:0] m_axi_araddr,
    output wire [7:0] m_axi_arlen, output wire [2:0] m_axi_arsize,
    output wire [1:0] m_axi_arburst,
    output wire m_axi_arvalid, input wire m_axi_arready,
    input wire [127:0] m_axi_rdata, input wire [1:0] m_axi_rresp,
    input wire m_axi_rlast, m_axi_rvalid, output wire m_axi_rready,
    output wire [ADDR_W-1:0] m_axi_awaddr,
    output wire [7:0] m_axi_awlen, output wire [2:0] m_axi_awsize,
    output wire [1:0] m_axi_awburst,
    output wire m_axi_awvalid, input wire m_axi_awready,
    output wire [127:0] m_axi_wdata, output wire [15:0] m_axi_wstrb,
    output wire m_axi_wlast, m_axi_wvalid, input wire m_axi_wready,
    input wire [1:0] m_axi_bresp, input wire m_axi_bvalid,
    output wire m_axi_bready,
    input wire allow_mem_request, allow_mem_response,
    input wire [7:0] inject_status, input wire inject_tag,
    input wire host_req_valid, output wire host_req_ready,
    input wire [63:0] host_req_control, input wire [271:0] host_req_data,
    output wire host_rsp_valid, input wire host_rsp_ready,
    output wire [31:0] host_rsp_tag, output wire [7:0] host_rsp_status,
    output wire [271:0] host_rsp_data,
    output wire native_commit, native_region, native_wave,
    output wire [11:0] native_row, output wire [3:0] native_mask,
    output wire [127:0] native_data,
    input wire check_canaries
);

    wire dma_ready,dma_busy;
    reg host_active;
    wire enabled=rst_n&&!clear;
    assign cfg_ready=enabled&&dma_ready&&!host_active&&!host_req_valid;
    assign busy=dma_busy||host_active;
    // This bench exercises legacy raw-scratch DMA. The optional native span
    // interface stays inactive; spell it out so wildcard wiring cannot leave
    // new wrapper ports unresolved.
    bonsai2_dma #(.LOCAL_STREAM(0)) dma(
        .cfg_valid(cfg_valid&&cfg_ready),.cfg_ready(dma_ready),.busy(dma_busy),
        .stream_cfg_valid(),.stream_cfg_ready(1'b0),.stream_cfg_write(),.stream_cfg_region(),
        .stream_cfg_offset(),.stream_cfg_bytes(),.stream_cfg_tag(),.stream_abort(),
        .stream_wvalid(),.stream_wlast(),.stream_wready(1'b0),.stream_wdata(),
        .stream_rvalid(1'b0),.stream_rlast(1'b0),.stream_rready(),.stream_rdata(128'd0),
        .stream_done_valid(1'b0),.stream_done_ready(),.stream_done_tag(32'd0),
        .stream_done_status(8'd0),.stream_done_bytes(17'd0),.stream_busy(1'b0),.*);
    wire adapter_ready,adapter_valid,adapter_response_ready;
    wire [31:0] adapter_tag;
    wire [7:0] adapter_status;
    wire [271:0] adapter_data;
    assign host_req_ready=enabled&&!dma_busy&&!host_active&&adapter_ready;
    assign host_rsp_valid=enabled&&host_active&&adapter_valid;
    assign host_rsp_tag=adapter_tag;
    assign host_rsp_status=adapter_status;
    assign host_rsp_data=adapter_data;
    assign mem_req_ready=enabled&&dma_busy&&allow_mem_request&&adapter_ready;
    assign mem_rsp_valid=enabled&&dma_busy&&allow_mem_response&&adapter_valid;
    assign mem_rsp_tag=adapter_tag ^ (inject_tag?32'h80000000:32'd0);
    assign mem_rsp_status=adapter_status|inject_status;
    assign mem_rsp_data=adapter_data;
    assign adapter_response_ready=enabled&&(dma_busy?(mem_rsp_ready&&allow_mem_response):(host_active&&host_rsp_ready));
    bonsai2_scratch_memory memory(
        .clk(clk),.rst_n(rst_n),.clear(clear),
        .req_valid(enabled&&(dma_busy?(mem_req_valid&&allow_mem_request):(!host_active&&host_req_valid))),
        .req_ready(adapter_ready),.req_control(dma_busy?mem_req_control:host_req_control),
        .req_data(dma_busy?mem_req_data:host_req_data),
        .rsp_valid(adapter_valid),.rsp_ready(adapter_response_ready),
        .rsp_tag(adapter_tag),.rsp_status(adapter_status),.rsp_data(adapter_data));
    always @(posedge clk) begin
        if(!rst_n||clear)host_active<=0;
        else if(host_req_valid&&host_req_ready)host_active<=1;
        else if(host_rsp_valid&&host_rsp_ready)host_active<=0;
    end
    // Observe physical RAM commit intent, including the edge shared with clear.
    // This never supplies data or changes production routing.
    assign native_commit=memory.arenas.r_wr_valid_q||memory.arenas.query_wr_valid_q;
    assign native_region=memory.arenas.r_wr_valid_q;
    assign native_wave=native_region?memory.arenas.r_wr_wave_q:memory.arenas.query_wr_wave_q;
    assign native_row=native_region?memory.arenas.r_wr_addr_q:memory.arenas.query_wr_addr_q;
    assign native_mask=native_region?memory.arenas.r_wr_lane_mask_q:memory.arenas.query_wr_lane_mask_q;
    assign native_data=native_region?memory.arenas.r_wr_data_q:memory.arenas.query_wr_data_q;
    // Distinct nonzero physical canaries cover inaccessible rows and all Q8/
    // NewKV storage. Initialization is test-only and is never replayed on clear.
    genvar lane;
    generate for(lane=0;lane<4;lane=lane+1)begin:canaries
        initial begin
            for(integer j=0;j<4096;j=j+1)begin
                memory.arenas.g_lane[lane].u_r.mem[j]=64'h91ec008012340000 ^ 64'(j) ^ (64'(lane)<<40);
                memory.arenas.g_lane[lane].u_query.mem[j]=64'h0cc1008067890000 ^ 64'(j) ^ (64'(lane)<<40);
                memory.arenas.g_lane[lane].u_newkv.mem[j]=16'hac00 ^ 16'(j) ^ 16'(lane);
            end
            for(integer j=0;j<1024;j=j+1)
                memory.arenas.g_lane[lane].u_q8.mem[j]={16'h1da3,{8{32'hd1470081}}} ^ 272'(j+lane*1024);
        end
        always @(posedge clk)if(check_canaries)begin
            for(integer j=2048;j<4096;j=j+1)
                if(memory.arenas.g_lane[lane].u_r.mem[j] !== (64'h91ec008012340000 ^ 64'(j) ^ (64'(lane)<<40)))$fatal(1,"DMA R unused physical row");
            for(integer j=3072;j<4096;j=j+1)
                if(memory.arenas.g_lane[lane].u_query.mem[j] !== (64'h0cc1008067890000 ^ 64'(j) ^ (64'(lane)<<40)))$fatal(1,"DMA Query unused physical row");
            for(integer j=0;j<4096;j=j+1)
                if(memory.arenas.g_lane[lane].u_newkv.mem[j] !== (16'hac00 ^ 16'(j) ^ 16'(lane)))$fatal(1,"DMA NewKV canary");
            for(integer j=0;j<1024;j=j+1)
                if(memory.arenas.g_lane[lane].u_q8.mem[j] !== ({16'h1da3,{8{32'hd1470081}}} ^ 272'(j+lane*1024)))$fatal(1,"DMA Q8 canary");
        end
    end endgenerate
endmodule
`default_nettype wire
