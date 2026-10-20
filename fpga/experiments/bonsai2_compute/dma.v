`default_nettype none

// Serial raw-scratch/DDR transfer service. Reuses the production AXI engines,
// including their 4KiB/256-beat splitting and cancellation quarantine. Query
// and Residual use the experimental flat 16B layout; Q8 records are excluded.
// Clear MUST also cancel the attached scratch adapter/arenas. Accepted AXI
// transactions still drain, and cfg_ready stays low until both engines idle.
// Errors drain owned scratch and AXI transactions before completion. Earlier
// writes are not rolled back; the owning recipe must poison/reset its state.
module bonsai2_dma #(
    parameter integer ADDR_W = 40, parameter LOCAL_STREAM = 0
) (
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
    output wire mem_req_valid, input wire mem_req_ready,
    output wire [63:0] mem_req_control, output wire [271:0] mem_req_data,
    input wire mem_rsp_valid, output wire mem_rsp_ready,
    input wire [31:0] mem_rsp_tag, input wire [7:0] mem_rsp_status,
    input wire [271:0] mem_rsp_data,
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
    output wire stream_cfg_valid,input wire stream_cfg_ready,
    output wire stream_cfg_write,output wire [1:0] stream_cfg_region,
    output wire [16:0] stream_cfg_offset,stream_cfg_bytes,output wire [31:0] stream_cfg_tag,
    output wire stream_abort,
    output wire stream_wvalid,stream_wlast,input wire stream_wready,output wire [127:0] stream_wdata,
    input wire stream_rvalid,stream_rlast,output wire stream_rready,input wire [127:0] stream_rdata,
    input wire stream_done_valid,output wire stream_done_ready,input wire [31:0] stream_done_tag,
    input wire [7:0] stream_done_status,input wire [16:0] stream_done_bytes,input wire stream_busy
);
    generate if(LOCAL_STREAM)begin:streaming
        bonsai2_dma_stream #(.ADDR_W(ADDR_W)) dma(.*);
        assign mem_req_valid=0;assign mem_req_control=0;assign mem_req_data=0;assign mem_rsp_ready=0;
    end else begin:legacy
        bonsai2_dma_legacy #(.ADDR_W(ADDR_W)) dma(.*);
        assign stream_cfg_valid=0;assign stream_cfg_write=0;assign stream_cfg_region=0;
        assign stream_cfg_offset=0;assign stream_cfg_bytes=0;assign stream_cfg_tag=0;assign stream_abort=0;
        assign stream_wvalid=0;assign stream_wlast=0;assign stream_wdata=0;assign stream_rready=0;assign stream_done_ready=0;
    end endgenerate
endmodule

module bonsai2_dma_legacy #(
    parameter integer ADDR_W = 40
) (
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
    output wire mem_req_valid, input wire mem_req_ready,
    output wire [63:0] mem_req_control, output wire [271:0] mem_req_data,
    input wire mem_rsp_valid, output wire mem_rsp_ready,
    input wire [31:0] mem_rsp_tag, input wire [7:0] mem_rsp_status,
    input wire [271:0] mem_rsp_data,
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
    output wire m_axi_bready
);
    localparam [1:0] IDLE=0, START=1, RUN=2, DONE=3;
    localparam [1:0] MEM_IDLE=0, MEM_REQ=1, MEM_RSP=2;
    // Status:1 invalid descriptor,2 AXI/framing,3 scratch identity/status/data.
    reg [1:0] state, mem_state;
    reg [31:0] tag_q;
    reg store_q, region_q;
    reg [63:0] address_q;
    reg [16:0] offset_q;
    reg [12:0] beats_q, received_q, committed_q, sent_q;
    reg [7:0] status_q;
    reg [127:0] payload_q;
    reg payload_valid_q, axi_done_q;
    wire enabled=rst_n && !clear;
    wire [17:0] scratch_end={1'b0,cfg_scratch_offset}+{1'b0,cfg_byte_count};
    wire [64:0] external_end={1'b0,cfg_external_address}+{48'b0,cfg_byte_count};
    wire cfg_ok=!cfg_region[1] && cfg_byte_count!=0 &&
        cfg_byte_count[3:0]==0 && cfg_scratch_offset[3:0]==0 &&
        cfg_external_address[3:0]==0 && (cfg_external_address >> ADDR_W)==0 &&
        external_end<=(65'd1 << ADDR_W) &&
        scratch_end<=(cfg_region[0] ? 18'd65536 : 18'd98304);
    wire read_ready, write_ready, read_busy, write_busy;
    wire read_done, write_done, read_error, write_error;
    wire [127:0] read_data;
    wire read_valid, read_last, read_beat_error, read_accept;
    wire write_accept;
    wire live=enabled && state==RUN && status_q==0;
    wire abort_transfer=state==RUN && status_q!=0;
    assign cfg_ready=enabled && state==IDLE && read_ready && write_ready;
    assign busy=state!=IDLE || read_busy || write_busy;
    assign done_valid=enabled && state==DONE;
    assign done_tag=tag_q;
    assign done_status=status_q;
    assign read_accept=live && !store_q && mem_state==MEM_IDLE;
    wire read_fire=read_valid && read_accept;
    wire write_valid=live && store_q && payload_valid_q;
    wire write_fire=write_valid && write_accept;
    wire mem_fire=mem_rsp_valid && mem_rsp_ready;
    wire scratch_bad=mem_rsp_tag!=tag_q || mem_rsp_status!=0 ||
        (store_q ? (|mem_rsp_data[271:128]) : (|mem_rsp_data));
    wire read_bad=read_beat_error || read_last!=(received_q+13'd1==beats_q);

    // Request fields stay registered/stable until accepted, even after an AXI
    // error. An already-owned scratch request must be drained, not withdrawn.
    assign mem_req_valid=enabled && mem_state==MEM_REQ;
    assign mem_req_control={3'b0,!store_q,1'b0,region_q,9'b0,offset_q,tag_q};
    assign mem_req_data=store_q ? 272'd0 : {144'd0,payload_q};
    assign mem_rsp_ready=enabled && mem_state==MEM_RSP;

    axi_read128 #(.ADDR_W(ADDR_W)) reader (
        .clk(clk),.rst_n(rst_n),.clear(clear),.abort_run(abort_transfer),
        .cmd_valid(enabled && state==START && !store_q),.cmd_ready(read_ready),
        .cmd_addr(address_q),.cmd_segment_beats({19'd0,beats_q}),
        .cmd_stride_bytes(32'd0),.cmd_repeats(17'd1),
        .out_data(read_data),.out_valid(read_valid),.out_ready(read_accept),
        .out_last(read_last),.out_error(read_beat_error),.busy(read_busy),
        .done_valid(read_done),.done_ready(1'b1),.done_error(read_error),.done_status(),
        .m_axi_araddr(m_axi_araddr),.m_axi_arlen(m_axi_arlen),
        .m_axi_arsize(m_axi_arsize),.m_axi_arburst(m_axi_arburst),
        .m_axi_arvalid(m_axi_arvalid),.m_axi_arready(m_axi_arready),
        .m_axi_rdata(m_axi_rdata),.m_axi_rresp(m_axi_rresp),
        .m_axi_rlast(m_axi_rlast),.m_axi_rvalid(m_axi_rvalid),.m_axi_rready(m_axi_rready)
    );
    axi_write128 #(.ADDR_W(ADDR_W)) writer (
        .clk(clk),.rst_n(rst_n),.clear(clear),.abort_run(abort_transfer),
        .cmd_valid(enabled && state==START && store_q),.cmd_ready(write_ready),
        .cmd_addr(address_q),.cmd_segment_beats({19'd0,beats_q}),
        .cmd_stride_bytes(32'd0),.cmd_repeats(17'd1),
        .in_data(payload_q),.in_valid(write_valid),.in_ready(write_accept),
        .in_last(sent_q+13'd1==beats_q),.in_error(1'b0),.busy(write_busy),
        .done_valid(write_done),.done_ready(1'b1),.done_error(write_error),.done_status(),
        .m_axi_awaddr(m_axi_awaddr),.m_axi_awlen(m_axi_awlen),
        .m_axi_awsize(m_axi_awsize),.m_axi_awburst(m_axi_awburst),
        .m_axi_awvalid(m_axi_awvalid),.m_axi_awready(m_axi_awready),
        .m_axi_wdata(m_axi_wdata),.m_axi_wstrb(m_axi_wstrb),
        .m_axi_wlast(m_axi_wlast),.m_axi_wvalid(m_axi_wvalid),.m_axi_wready(m_axi_wready),
        .m_axi_bresp(m_axi_bresp),.m_axi_bvalid(m_axi_bvalid),.m_axi_bready(m_axi_bready)
    );

    always @(posedge clk) begin
        if(!rst_n || clear) begin
            state<=IDLE;mem_state<=MEM_IDLE;tag_q<=0;store_q<=0;region_q<=0;
            address_q<=0;offset_q<=0;beats_q<=0;received_q<=0;committed_q<=0;sent_q<=0;
            status_q<=0;payload_q<=0;payload_valid_q<=0;axi_done_q<=0;
        end else begin
            case(state)
                IDLE: if(cfg_valid && cfg_ready) begin
                    tag_q<=cfg_tag;store_q<=cfg_store;region_q<=cfg_region[0];
                    address_q<=cfg_external_address;offset_q<=cfg_scratch_offset;
                    beats_q<=cfg_byte_count[16:4];received_q<=0;committed_q<=0;sent_q<=0;
                    status_q<=cfg_ok?0:1;payload_valid_q<=0;axi_done_q<=0;
                    state<=cfg_ok?START:DONE;
                end
                START: if(store_q ? write_ready : read_ready) state<=RUN;
                RUN: begin
                    if((store_q && write_done) || (!store_q && read_done)) begin
                        axi_done_q<=1;
                        if(status_q==0 && (store_q ? write_error : read_error)) status_q<=2;
                    end
                    if(live && read_fire) begin
                        received_q<=received_q+13'd1;
                        if(read_bad) status_q<=2;
                        else begin payload_q<=read_data;mem_state<=MEM_REQ;end
                    end
                    if(live && store_q && mem_state==MEM_IDLE && !payload_valid_q &&
                        committed_q<beats_q) mem_state<=MEM_REQ;
                    if(mem_state==MEM_REQ && mem_req_ready) mem_state<=MEM_RSP;
                    if(mem_fire) begin
                        mem_state<=MEM_IDLE;
                        if(status_q==0 && scratch_bad) status_q<=3;
                        else if(live) begin
                            committed_q<=committed_q+13'd1;
                            offset_q<=offset_q+17'd16;
                            if(store_q) begin payload_q<=mem_rsp_data[127:0];payload_valid_q<=1;end
                        end
                    end
                    if(write_fire) begin payload_valid_q<=0;sent_q<=sent_q+13'd1;end
                    if(status_q!=0) begin
                        payload_valid_q<=0;
                        if(!read_busy && !write_busy && mem_state==MEM_IDLE) state<=DONE;
                    end else if(axi_done_q && committed_q==beats_q && mem_state==MEM_IDLE &&
                        (!store_q || (sent_q==beats_q && !payload_valid_q))) state<=DONE;
                end
                DONE: if(done_ready) state<=IDLE;
                default: state<=IDLE;
            endcase
        end
    end
endmodule
`default_nettype wire
