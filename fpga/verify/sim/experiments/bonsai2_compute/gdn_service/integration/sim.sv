`default_nettype none
// Simulation-only host/service arbitration over the real registered adapter.
module bonsai2_gdn_service_sim(
    input wire clk,rst_n,clear,
    input wire cfg_valid,output wire cfg_ready,
    input wire [31:0] cfg_tag,cfg_decay,cfg_beta,
    input wire [1:0] cfg_q_region,cfg_k_region,cfg_values_region,cfg_state_region,cfg_attention_region,
    input wire [16:0] cfg_q_offset,cfg_k_offset,cfg_values_offset,cfg_state_offset,cfg_attention_offset,
    output wire busy,
    output wire done_valid,input wire done_ready,
    output wire [31:0] done_tag,output wire [7:0] done_status,
    input wire allow_mem_request,allow_mem_response,
    output wire mem_req_valid,mem_req_ready,
    output wire [63:0] mem_req_control,output wire [271:0] mem_req_data,
    output wire mem_rsp_valid,mem_rsp_ready,
    output wire [31:0] mem_rsp_tag,output wire [7:0] mem_rsp_status,output wire [271:0] mem_rsp_data,
    input wire host_req_valid,output wire host_req_ready,
    input wire [63:0] host_req_control,input wire [271:0] host_req_data,
    output wire host_rsp_valid,input wire host_rsp_ready,
    output wire [31:0] host_rsp_tag,output wire [7:0] host_rsp_status,output wire [271:0] host_rsp_data,
    output wire native_commit,native_region,native_wave,
    output wire [11:0] native_row,output wire [3:0] native_mask,output wire [127:0] native_data,
    input wire check_canaries
);
    wire service_ready,service_busy;
    reg host_active;
    wire enabled=rst_n&&!clear;
    assign cfg_ready=enabled&&service_ready&&!host_active&&!host_req_valid;
    assign busy=service_busy||host_active;
    bonsai2_gdn_service service(.cfg_valid(cfg_valid&&cfg_ready),.cfg_ready(service_ready),.busy(service_busy),
        .cfg_gates_region(2'b0),.cfg_gates_offset(17'b0),.cfg_gate_head(4'b0),.*);
    wire adapter_ready,adapter_valid,adapter_response_ready;
    wire [31:0] adapter_tag;
    wire [7:0] adapter_status;
    wire [271:0] adapter_data;
    assign host_req_ready=enabled&&!service_busy&&!host_active&&adapter_ready;
    assign host_rsp_valid=enabled&&host_active&&adapter_valid;
    assign host_rsp_tag=adapter_tag;
    assign host_rsp_status=adapter_status;
    assign host_rsp_data=adapter_data;
    assign mem_req_ready=enabled&&service_busy&&allow_mem_request&&adapter_ready;
    assign mem_rsp_valid=enabled&&service_busy&&allow_mem_response&&adapter_valid;
    assign mem_rsp_tag=adapter_tag;
    assign mem_rsp_status=adapter_status;
    assign mem_rsp_data=adapter_data;
    assign adapter_response_ready=enabled&&(service_busy?(mem_rsp_ready&&allow_mem_response):(host_active&&host_rsp_ready));
    bonsai2_scratch_memory memory(
        .clk(clk),.rst_n(rst_n),.clear(clear),
        .req_valid(enabled&&(service_busy?(mem_req_valid&&allow_mem_request):(!host_active&&host_req_valid))),
        .req_ready(adapter_ready),.req_control(service_busy?mem_req_control:host_req_control),
        .req_data(service_busy?mem_req_data:host_req_data),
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
                if(memory.arenas.g_lane[lane].u_r.mem[j] !== (64'h91ec008012340000 ^ 64'(j) ^ (64'(lane)<<40)))$fatal(1,"GDN R unused physical row");
            for(integer j=3072;j<4096;j=j+1)
                if(memory.arenas.g_lane[lane].u_query.mem[j] !== (64'h0cc1008067890000 ^ 64'(j) ^ (64'(lane)<<40)))$fatal(1,"GDN Query unused physical row");
            for(integer j=0;j<4096;j=j+1)
                if(memory.arenas.g_lane[lane].u_newkv.mem[j] !== (16'hac00 ^ 16'(j) ^ 16'(lane)))$fatal(1,"GDN NewKV canary");
            for(integer j=0;j<1024;j=j+1)
                if(memory.arenas.g_lane[lane].u_q8.mem[j] !== ({16'h1da3,{8{32'hd1470081}}} ^ 272'(j+lane*1024)))$fatal(1,"GDN Q8 canary");
        end
    end endgenerate
endmodule
`default_nettype wire
