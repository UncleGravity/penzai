`default_nettype none
module bonsai2_gdn_stream_sim #(parameter integer ELASTIC=1)(
 input wire clk,rst_n,clear,cfg_valid,output wire cfg_ready,input wire [31:0] cfg_tag,
 input wire [11:0] cfg_regions,input wire [101:0] cfg_offsets,input wire [3:0] cfg_head,
 output wire busy,done_valid,input wire done_ready,output wire [31:0] done_tag,output wire [7:0] done_status,
 input wire allow_cfg,allow_data,allow_done,input wire [3:0] inject,input wire [2:0] inject_phase,
 input wire host_req_valid,output wire host_req_ready,input wire [63:0] host_req_control,input wire [271:0] host_req_data,
 output wire host_rsp_valid,input wire host_rsp_ready,output wire [31:0] host_rsp_tag,output wire [7:0] host_rsp_status,output wire [271:0] host_rsp_data,
 output wire [3:0] service_state,output wire [2:0] service_phase,
 output wire span_cfg_fire,span_cfg_write,output wire [1:0] span_cfg_region,output wire [16:0] span_cfg_offset,span_cfg_bytes,
 output wire span_wfire,span_rfire,span_donefire,output wire [127:0] span_wdata,
 output wire [1:0] physical_valid,output wire [33:0] physical_offset,output wire [255:0] physical_data,
 input wire check_canaries
);
 wire enabled=rst_n&&!clear;reg host_active;
 wire service_ready,service_busy;
 wire stream_cfg_valid,stream_cfg_ready,stream_cfg_write;wire [1:0] stream_cfg_region;wire [16:0] stream_cfg_offset,stream_cfg_bytes;wire [31:0] stream_cfg_tag;
 wire stream_abort,stream_wvalid,stream_wready,stream_wlast;wire [127:0] stream_wdata;
 wire stream_rvalid,stream_rready,stream_rlast;wire [127:0] stream_rdata;
 wire stream_done_valid,stream_done_ready,stream_busy;wire [31:0] stream_done_tag;wire [7:0] stream_done_status;wire [16:0] stream_done_bytes;
 assign cfg_ready=enabled&&service_ready&&!host_active&&!host_req_valid;
 assign busy=service_busy||host_active;
 bonsai2_gdn_stream_service service(.cfg_valid(cfg_valid&&cfg_ready),.cfg_ready(service_ready),.busy(service_busy),.*);
 assign service_state=service.state;assign service_phase=service.phase;
 wire [1:0] mem_cfg_ready,mem_wready,mem_rvalid,mem_rlast,mem_done_valid,mem_busy;
 wire [255:0] mem_rdata;wire [63:0] mem_done_tag;wire [15:0] mem_done_status;wire [33:0] mem_done_bytes;
 reg read_valid,read_last,write_valid,write_last,done_visible;
 reg [127:0] read_data,write_data;
 wire read_pop=stream_rvalid&&stream_rready,write_pop=write_valid&&mem_wready[0];
 wire read_ready=enabled&&(!read_valid||read_pop)&&allow_data;
 assign stream_rvalid=enabled&&(ELASTIC?read_valid:mem_rvalid[0]);
 assign stream_rdata=ELASTIC?read_data:mem_rdata[127:0];
 assign stream_rlast=(ELASTIC?read_last:mem_rlast[0])^(inject==4&&service_phase==inject_phase);
 assign stream_wready=enabled&&(ELASTIC?((!write_valid||write_pop)&&allow_data):mem_wready[0]);
 assign stream_done_valid=mem_done_valid[0]&&(!ELASTIC||done_visible);
 assign stream_done_tag=mem_done_tag[31:0]^{31'd0,inject==1&&service_phase==inject_phase};
 assign stream_done_status=(inject==2&&service_phase==inject_phase)?8'd7:mem_done_status[7:0];
 assign stream_done_bytes=mem_done_bytes[16:0]^{12'd0,(inject==3&&service_phase==inject_phase),4'd0};
 assign stream_busy=mem_busy[0]||(ELASTIC&&(read_valid||write_valid));
 assign stream_cfg_ready=mem_cfg_ready[0]&&allow_cfg;
 assign span_cfg_fire=stream_cfg_valid&&stream_cfg_ready;
 assign span_cfg_write=stream_cfg_write;assign span_cfg_region=stream_cfg_region;assign span_cfg_offset=stream_cfg_offset;assign span_cfg_bytes=stream_cfg_bytes;
 assign span_wfire=stream_wvalid&&stream_wready;assign span_wdata=stream_wdata;
 assign span_rfire=read_pop;assign span_donefire=stream_done_valid&&stream_done_ready;
 wire adapter_ready,adapter_valid;wire [31:0] adapter_tag;wire [7:0] adapter_status;wire [271:0] adapter_data;
 assign host_req_ready=enabled&&!service_busy&&!host_active&&adapter_ready;
 assign host_rsp_valid=enabled&&host_active&&adapter_valid;
 assign host_rsp_tag=adapter_tag;assign host_rsp_status=adapter_status;assign host_rsp_data=adapter_data;
 bonsai2_memory #(.NATIVE_Q8(1),.LOCAL_STREAM(1)) memory(
 .clk(clk),.rst_n(rst_n),.clear(clear),.req_valid(enabled&&!service_busy&&!host_active&&host_req_valid),.req_ready(adapter_ready),.req_control(host_req_control),.req_data(host_req_data),
 .rsp_valid(adapter_valid),.rsp_ready(host_active&&host_rsp_ready),.rsp_tag(adapter_tag),.rsp_status(adapter_status),.rsp_data(adapter_data),
 .native_q8_owner(1'b0),.q8_rd_req_valid(1'b0),.q8_rd_req_ready(),.q8_rd_req_wave(1'b0),.q8_rd_req_addr(9'd0),.q8_rd_rsp_valid(),.q8_rd_rsp_ready(1'b0),.q8_rd_rsp_data(),
 .stream_cfg_valid({1'b0,stream_cfg_valid&&allow_cfg}),.stream_cfg_ready(mem_cfg_ready),.stream_cfg_write({1'b0,stream_cfg_write}),.stream_cfg_region({2'd0,stream_cfg_region}),.stream_cfg_offset({17'd0,stream_cfg_offset}),.stream_cfg_bytes({17'd0,stream_cfg_bytes}),.stream_cfg_tag({32'd0,stream_cfg_tag}),
 .stream_abort({1'b0,stream_abort&&(!ELASTIC||!write_valid)}),.stream_wvalid({1'b0,ELASTIC?write_valid:stream_wvalid}),.stream_wready(mem_wready),.stream_wlast({1'b0,ELASTIC?write_last:stream_wlast}),.stream_wdata({128'd0,ELASTIC?write_data:stream_wdata}),
 .stream_rvalid(mem_rvalid),.stream_rready({1'b0,ELASTIC?(read_ready||stream_abort):stream_rready}),.stream_rlast(mem_rlast),.stream_rdata(mem_rdata),
 .stream_done_valid(mem_done_valid),.stream_done_ready({1'b0,stream_done_ready&&(!ELASTIC||done_visible)}),.stream_done_tag(mem_done_tag),.stream_done_status(mem_done_status),.stream_done_bytes(mem_done_bytes),.stream_busy(mem_busy));
 always @(posedge clk)begin
  if(!rst_n||clear)begin host_active<=0;read_valid<=0;read_last<=0;read_data<=0;write_valid<=0;write_last<=0;write_data<=0;done_visible<=0;end
  else begin
   if(host_req_valid&&host_req_ready)host_active<=1;else if(host_rsp_valid&&host_rsp_ready)host_active<=0;
   if(read_pop)read_valid<=0;
   if(mem_rvalid[0]&&read_ready)begin read_valid<=1;read_data<=mem_rdata[127:0];read_last<=mem_rlast[0];end
   if(stream_abort)read_valid<=0;
   if(write_pop)write_valid<=0;
   if(span_wfire)begin write_valid<=1;write_data<=stream_wdata;write_last<=stream_wlast;end
   // Accepted write payload is drained even if service aborts.
   if(!mem_done_valid[0])done_visible<=0;else if(allow_done)done_visible<=1;
  end
 end
 reg held_service_write,held_service_cfg;reg [127:0] held_service_data;reg held_service_last;reg [68:0] held_service_descriptor;
 always @(posedge clk)begin
  if(!rst_n||clear)begin held_service_write<=0;held_service_cfg<=0;held_service_data<=0;held_service_last<=0;held_service_descriptor<=0;end
  else begin
   if(held_service_write&&!stream_abort&&(!stream_wvalid||stream_wdata!=held_service_data||stream_wlast!=held_service_last))$fatal(1,"held GDN stream write changed");
   if(held_service_cfg&&!stream_abort&&(!stream_cfg_valid||{stream_cfg_write,stream_cfg_region,stream_cfg_offset,stream_cfg_bytes,stream_cfg_tag}!=held_service_descriptor))$fatal(1,"held GDN span descriptor changed");
   held_service_write<=stream_wvalid&&!stream_wready;held_service_data<=stream_wdata;held_service_last<=stream_wlast;
   held_service_cfg<=stream_cfg_valid&&!stream_cfg_ready;held_service_descriptor<={stream_cfg_write,stream_cfg_region,stream_cfg_offset,stream_cfg_bytes,stream_cfg_tag};
  end
 end
 assign physical_valid={memory.arenas.r_wr_valid_q,memory.arenas.query_wr_valid_q};
 assign physical_offset={memory.arenas.r_wr_addr_q,memory.arenas.r_wr_wave_q,4'd0,memory.arenas.query_wr_addr_q,memory.arenas.query_wr_wave_q,4'd0};
 assign physical_data={memory.arenas.r_wr_data_q,memory.arenas.query_wr_data_q};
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
