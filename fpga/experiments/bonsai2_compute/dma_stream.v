`default_nettype none
// Bounded DDR/local stream DMA. Reuses the existing one-outstanding-burst AXI
// engines and their cancellation quarantine. No per-beat scratch RPC exists on
// this path. Local completion includes physical RAM commits; DDR stores include
// the terminal B response. Failure poisons partial output and drains both sides.
module bonsai2_dma_stream #(parameter integer ADDR_W=40)(
    input wire clk,rst_n,clear,cfg_valid,output wire cfg_ready,
    input wire [31:0] cfg_tag,input wire cfg_store,input wire [1:0] cfg_region,
    input wire [63:0] cfg_external_address,input wire [16:0] cfg_scratch_offset,cfg_byte_count,
    output wire busy,done_valid,input wire done_ready,output wire [31:0] done_tag,output wire [7:0] done_status,
    output wire stream_cfg_valid,input wire stream_cfg_ready,
    output wire stream_cfg_write,output wire [1:0] stream_cfg_region,
    output wire [16:0] stream_cfg_offset,stream_cfg_bytes,output wire [31:0] stream_cfg_tag,
    output wire stream_abort,
    output wire stream_wvalid,stream_wlast,input wire stream_wready,output wire [127:0] stream_wdata,
    input wire stream_rvalid,stream_rlast,output wire stream_rready,input wire [127:0] stream_rdata,
    input wire stream_done_valid,output wire stream_done_ready,input wire [31:0] stream_done_tag,
    input wire [7:0] stream_done_status,input wire [16:0] stream_done_bytes,input wire stream_busy,
    output wire [ADDR_W-1:0] m_axi_araddr,output wire [7:0] m_axi_arlen,output wire [2:0] m_axi_arsize,
    output wire [1:0] m_axi_arburst,output wire m_axi_arvalid,input wire m_axi_arready,
    input wire [127:0] m_axi_rdata,input wire [1:0] m_axi_rresp,input wire m_axi_rlast,m_axi_rvalid,output wire m_axi_rready,
    output wire [ADDR_W-1:0] m_axi_awaddr,output wire [7:0] m_axi_awlen,output wire [2:0] m_axi_awsize,
    output wire [1:0] m_axi_awburst,output wire m_axi_awvalid,input wire m_axi_awready,
    output wire [127:0] m_axi_wdata,output wire [15:0] m_axi_wstrb,output wire m_axi_wlast,m_axi_wvalid,input wire m_axi_wready,
    input wire [1:0] m_axi_bresp,input wire m_axi_bvalid,output wire m_axi_bready
);
    localparam [1:0] IDLE=0,START=1,RUN=2,DONE=3;
    reg [1:0] state;
    reg store_q;reg [1:0] region_q;
    reg [31:0] tag_q;reg [63:0] address_q;reg [16:0] offset_q,bytes_q;
    reg [12:0] beats_q,received_q,sent_q;
    reg [7:0] status_q;
    reg local_started_q,local_done_q,axi_started_q,axi_done_q;
    wire enabled=rst_n&&!clear;
    wire [17:0] scratch_end={1'b0,cfg_scratch_offset}+{1'b0,cfg_byte_count};
    wire [64:0] external_end={1'b0,cfg_external_address}+{48'b0,cfg_byte_count};
    wire cfg_ok=!cfg_region[1] && cfg_byte_count!=0 && cfg_byte_count[3:0]==0 && cfg_scratch_offset[3:0]==0 &&
        cfg_external_address[3:0]==0 && (cfg_external_address>>ADDR_W)==0 && external_end<=(65'd1<<ADDR_W) &&
        scratch_end<=(cfg_region[0]?18'd65536:18'd98304);
    wire read_ready,write_ready,read_busy,write_busy,read_done,write_done,read_error,write_error;
    wire [127:0] read_data;wire read_valid,read_last,read_beat_error,read_accept,write_accept;
    wire running=enabled&&(state==START||state==RUN);
    wire live=running&&status_q==0;
    wire local_finish=stream_done_valid&&stream_done_ready;
    wire local_bad=stream_done_tag!=tag_q || stream_done_status!=0 || stream_done_bytes!=bytes_q;
    wire begin_axi=live&&state==START&&local_started_q&&!axi_started_q&&!(local_finish&&local_bad);
    wire read_bad=read_beat_error||read_last!=(received_q+13'd1==beats_q);
    wire write_bad=stream_rlast!=(sent_q+13'd1==beats_q);
    wire read_fire=read_valid&&read_accept;
    wire write_fire=stream_rvalid&&stream_rready;
    wire abort_axi=running&&status_q!=0;
    assign cfg_ready=enabled&&state==IDLE&&read_ready&&write_ready&&!stream_busy;
    assign busy=state!=IDLE||read_busy||write_busy||stream_busy;
    assign done_valid=enabled&&state==DONE;assign done_tag=tag_q;assign done_status=status_q;
    assign stream_cfg_valid=live&&state==START&&!local_started_q;
    assign stream_cfg_write=!store_q;assign stream_cfg_region=region_q;
    assign stream_cfg_offset=offset_q;assign stream_cfg_bytes=bytes_q;assign stream_cfg_tag=tag_q;
    assign stream_abort=running&&local_started_q&&!local_done_q&&status_q!=0;
    assign stream_done_ready=running&&local_started_q&&!local_done_q;
    assign stream_wvalid=live&&axi_started_q&&!store_q&&read_valid&&!read_bad;
    assign stream_wlast=read_last;assign stream_wdata=read_data;
    assign read_accept=live&&axi_started_q&&!store_q&&(read_bad||stream_wready);
    assign stream_rready=live&&axi_started_q&&store_q&&write_accept;
    axi_read128 #(.ADDR_W(ADDR_W)) reader(
        .clk(clk),.rst_n(rst_n),.clear(clear),.abort_run(abort_axi),
        .cmd_valid(begin_axi&&!store_q),.cmd_ready(read_ready),.cmd_addr(address_q),
        .cmd_segment_beats({19'd0,beats_q}),.cmd_stride_bytes(32'd0),.cmd_repeats(17'd1),
        .out_data(read_data),.out_valid(read_valid),.out_ready(read_accept),.out_last(read_last),.out_error(read_beat_error),
        .busy(read_busy),.done_valid(read_done),.done_ready(1'b1),.done_error(read_error),.done_status(),
        .m_axi_araddr(m_axi_araddr),.m_axi_arlen(m_axi_arlen),.m_axi_arsize(m_axi_arsize),.m_axi_arburst(m_axi_arburst),
        .m_axi_arvalid(m_axi_arvalid),.m_axi_arready(m_axi_arready),.m_axi_rdata(m_axi_rdata),.m_axi_rresp(m_axi_rresp),.m_axi_rlast(m_axi_rlast),.m_axi_rvalid(m_axi_rvalid),.m_axi_rready(m_axi_rready));
    axi_write128 #(.ADDR_W(ADDR_W)) writer(
        .clk(clk),.rst_n(rst_n),.clear(clear),.abort_run(abort_axi),
        .cmd_valid(begin_axi&&store_q),.cmd_ready(write_ready),.cmd_addr(address_q),
        .cmd_segment_beats({19'd0,beats_q}),.cmd_stride_bytes(32'd0),.cmd_repeats(17'd1),
        .in_data(stream_rdata),.in_valid(live&&axi_started_q&&store_q&&stream_rvalid),.in_ready(write_accept),
        .in_last(stream_rlast),.in_error(write_bad),.busy(write_busy),.done_valid(write_done),.done_ready(1'b1),.done_error(write_error),.done_status(),
        .m_axi_awaddr(m_axi_awaddr),.m_axi_awlen(m_axi_awlen),.m_axi_awsize(m_axi_awsize),.m_axi_awburst(m_axi_awburst),
        .m_axi_awvalid(m_axi_awvalid),.m_axi_awready(m_axi_awready),.m_axi_wdata(m_axi_wdata),.m_axi_wstrb(m_axi_wstrb),.m_axi_wlast(m_axi_wlast),.m_axi_wvalid(m_axi_wvalid),.m_axi_wready(m_axi_wready),.m_axi_bresp(m_axi_bresp),.m_axi_bvalid(m_axi_bvalid),.m_axi_bready(m_axi_bready));
    always @(posedge clk)begin
        if(!rst_n||clear)begin
            state<=IDLE;store_q<=0;region_q<=0;tag_q<=0;address_q<=0;offset_q<=0;bytes_q<=0;beats_q<=0;
            received_q<=0;sent_q<=0;status_q<=0;local_started_q<=0;local_done_q<=0;axi_started_q<=0;axi_done_q<=0;
        end else begin
            if(running)begin
                if(stream_cfg_valid&&stream_cfg_ready)local_started_q<=1;
                if(local_finish)begin local_done_q<=1;if(status_q==0&&local_bad)status_q<=3;end
                if(begin_axi&&(store_q?write_ready:read_ready))axi_started_q<=1;
                if((store_q&&write_done)||(!store_q&&read_done))begin
                    axi_done_q<=1;if(status_q==0&&(store_q?write_error:read_error))status_q<=2;
                end
                if(read_fire)begin received_q<=received_q+1'b1;if(read_bad&&status_q==0)status_q<=2;end
                if(write_fire)begin sent_q<=sent_q+1'b1;if(write_bad&&status_q==0)status_q<=3;end
            end
            case(state)
                IDLE:if(cfg_valid&&cfg_ready)begin
                    store_q<=cfg_store;region_q<=cfg_region;tag_q<=cfg_tag;address_q<=cfg_external_address;
                    offset_q<=cfg_scratch_offset;bytes_q<=cfg_byte_count;beats_q<=cfg_byte_count[16:4];status_q<=cfg_ok?0:1;
                    received_q<=0;sent_q<=0;local_started_q<=0;local_done_q<=0;axi_started_q<=0;axi_done_q<=0;
                    state<=cfg_ok?START:DONE;
                end
                START:if(axi_started_q||status_q!=0)state<=RUN;
                RUN:if(local_done_q&&!stream_busy&&!read_busy&&!write_busy&&
                    (status_q!=0 || (axi_done_q&&(store_q?sent_q:received_q)==beats_q)))state<=DONE;
                DONE:if(done_ready)state<=IDLE;
                default:state<=IDLE;
            endcase
        end
    end
endmodule
`default_nettype wire
