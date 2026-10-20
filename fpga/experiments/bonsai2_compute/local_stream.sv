`default_nettype none

// Two bounded local-memory streams. Query/Residual share their existing native
// ports; this fabric adds no arena and permits no unbounded outstanding work.
// A span owns its captured descriptor until completion is consumed. The caller
// must additionally retain a multi-span kernel's complete footprint ownership.
// Read credits cover request slots, native requests and buffered responses.
// Writes complete only after the registered arena write physically commits.
// Abort drains held native requests and accepted write payloads; it cannot undo
// writes. Clear MUST reset this fabric and resident_arenas on the same edge.
module bonsai2_local_stream (
    input wire clk,rst_n,clear,admit_enable,
    input wire [1:0] stream_cfg_valid,output wire [1:0] stream_cfg_ready,
    input wire [1:0] stream_cfg_write,input wire [3:0] stream_cfg_region,
    input wire [33:0] stream_cfg_offset,stream_cfg_bytes,input wire [63:0] stream_cfg_tag,
    input wire [1:0] stream_abort,
    input wire [1:0] stream_wvalid,stream_wlast,output wire [1:0] stream_wready,
    input wire [255:0] stream_wdata,
    output wire [1:0] stream_rvalid,stream_rlast,input wire [1:0] stream_rready,
    output wire [255:0] stream_rdata,
    output wire [1:0] stream_done_valid,input wire [1:0] stream_done_ready,
    output wire [63:0] stream_done_tag,output wire [15:0] stream_done_status,
    output wire [33:0] stream_done_bytes,output wire [1:0] stream_busy,
    // Native port index0=Query, index1=Residual. Both writes commit one edge
    // after their acceptance by resident_arenas. Native reads remain ordered.
    output wire [1:0] native_rd_valid,input wire [1:0] native_rd_ready,
    output wire [1:0] native_rd_wave,output wire [23:0] native_rd_addr,
    input wire [1:0] native_rsp_valid,output wire [1:0] native_rsp_ready,
    input wire [255:0] native_rsp_data,
    output wire [1:0] native_wr_valid,input wire [1:0] native_wr_ready,
    output wire [1:0] native_wr_wave,output wire [23:0] native_wr_addr,
    output wire [7:0] native_wr_mask,output wire [255:0] native_wr_data
);
    wire enabled=rst_n&&!clear;
    reg cfg_turn;
    reg [1:0] held_region,held_write;
    reg [16:0] held_offset[0:1],held_bytes[0:1];
    wire [1:0] span_ready,span_cfg,span_rd_valid,span_rd_ready,span_rd_region,span_rd_last;
    wire [33:0] span_rd_offset;
    wire [1:0] span_rsp_valid,span_rsp_ready,span_rsp_last;
    wire [255:0] span_rsp_data;
    wire [1:0] span_wr_valid,span_wr_ready,span_wr_region,span_commit;
    wire [33:0] span_wr_offset;
    wire [255:0] span_wr_data;
    genvar c;
    generate for(c=0;c<2;c=c+1)begin:clients
        localparam integer OTHER=1-c;
        wire [16:0] offset=stream_cfg_offset[c*17+:17],bytes=stream_cfg_bytes[c*17+:17];
        wire [1:0] region=stream_cfg_region[c*2+:2];
        wire conflict=stream_busy[OTHER] && !region[1] && region[0]==held_region[OTHER] &&
            (stream_cfg_write[c]||held_write[OTHER]) &&
            {1'b0,offset}<({1'b0,held_offset[OTHER]}+{1'b0,held_bytes[OTHER]}) &&
            {1'b0,held_offset[OTHER]}<({1'b0,offset}+{1'b0,bytes});
        // At most one admission per edge, so simultaneous overlapping spans
        // cannot evade the captured-footprint check.
        assign stream_cfg_ready[c]=enabled && admit_enable && span_ready[c] &&
            (!stream_cfg_valid[OTHER] || !span_ready[OTHER] || cfg_turn==c);
        assign span_cfg[c]=stream_cfg_valid[c]&&stream_cfg_ready[c];
        bonsai2_local_span span(
            .clk(clk),.rst_n(rst_n),.clear(clear),.cfg_valid(span_cfg[c]),.cfg_ready(span_ready[c]),
            .cfg_write(stream_cfg_write[c]),.cfg_region(region),.cfg_offset(offset),.cfg_bytes(bytes),
            .cfg_tag(stream_cfg_tag[c*32+:32]),.cfg_conflict(conflict),.abort_span(stream_abort[c]),
            .wvalid(stream_wvalid[c]),.wready(stream_wready[c]),.wlast(stream_wlast[c]),.wdata(stream_wdata[c*128+:128]),
            .rvalid(stream_rvalid[c]),.rready(stream_rready[c]),.rlast(stream_rlast[c]),.rdata(stream_rdata[c*128+:128]),
            .done_valid(stream_done_valid[c]),.done_ready(stream_done_ready[c]),.done_tag(stream_done_tag[c*32+:32]),
            .done_status(stream_done_status[c*8+:8]),.done_bytes(stream_done_bytes[c*17+:17]),.busy(stream_busy[c]),
            .rd_valid(span_rd_valid[c]),.rd_ready(span_rd_ready[c]),.rd_region(span_rd_region[c]),
            .rd_offset(span_rd_offset[c*17+:17]),.rd_last(span_rd_last[c]),
            .rsp_valid(span_rsp_valid[c]),.rsp_ready(span_rsp_ready[c]),.rsp_last(span_rsp_last[c]),.rsp_data(span_rsp_data[c*128+:128]),
            .wr_valid(span_wr_valid[c]),.wr_ready(span_wr_ready[c]),.wr_region(span_wr_region[c]),
            .wr_offset(span_wr_offset[c*17+:17]),.wr_data(span_wr_data[c*128+:128]),.wr_commit(span_commit[c]));
        always @(posedge clk)begin
            if(!rst_n||clear)begin held_region[c]<=0;held_write[c]<=0;held_offset[c]<=0;held_bytes[c]<=0;end
            else if(span_cfg[c])begin held_region[c]<=region[0];held_write[c]<=stream_cfg_write[c];held_offset[c]<=offset;held_bytes[c]<=bytes;end
        end
    end endgenerate
    always @(posedge clk)begin
        if(!rst_n||clear)cfg_turn<=0;
        else if(span_cfg[0])cfg_turn<=1;
        else if(span_cfg[1])cfg_turn<=0;
    end

    wire [1:0] read_grant[0:1],write_grant[0:1];
    wire [1:0] return_owner_valid[0:1],commit_owner[0:1];
    wire [1:0] return_last;
    genvar p;
    generate for(p=0;p<2;p=p+1)begin:ports
        reg rd_valid_q,rd_owner_q,rd_last_q,rd_turn;
        reg [16:0] rd_offset_q;
        reg wr_valid_q,wr_owner_q,wr_turn;
        reg [16:0] wr_offset_q;
        reg [127:0] wr_data_q;
        reg commit_valid_q,commit_owner_q;
        // Native request slots and at most eight credits per client bound this
        // ordered tag queue. Responses enter the owning client's private FIFO.
        reg [1:0] tags[0:15];
        reg [3:0] tag_read,tag_write;
        reg [4:0] tag_count;
        wire [1:0] wanted_rd=span_rd_valid & {span_rd_region[1]==p,span_rd_region[0]==p};
        wire [1:0] wanted_wr=span_wr_valid & {span_wr_region[1]==p,span_wr_region[0]==p};
        wire choose_rd=wanted_rd[1]&&(!wanted_rd[0]||rd_turn);
        wire choose_wr=wanted_wr[1]&&(!wanted_wr[0]||wr_turn);
        wire rd_fire=native_rd_valid[p]&&native_rd_ready[p];
        wire ret_valid=tag_count!=0;
        wire ret_owner=tags[tag_read][1];
        wire ret_fire=native_rsp_valid[p]&&native_rsp_ready[p];
        wire rd_room=(!rd_valid_q||native_rd_ready[p]) && (tag_count<15||ret_fire);
        wire wr_room=!wr_valid_q||native_wr_ready[p];
        wire take_rd=enabled&&rd_room&&(|wanted_rd);
        wire take_wr=enabled&&wr_room&&(|wanted_wr);
        assign read_grant[p]=take_rd?(choose_rd?2'b10:2'b01):2'b00;
        assign write_grant[p]=take_wr?(choose_wr?2'b10:2'b01):2'b00;
        assign native_rd_valid[p]=enabled&&rd_valid_q;
        assign native_rd_wave[p]=rd_offset_q[4];
        assign native_rd_addr[p*12+:12]=rd_offset_q[16:5];
        assign native_rsp_ready[p]=enabled&&ret_valid&&span_rsp_ready[ret_owner];
        assign return_owner_valid[p]=enabled&&ret_valid&&native_rsp_valid[p]?(ret_owner?2'b10:2'b01):2'b00;
        assign return_last[p]=tags[tag_read][0];
        assign native_wr_valid[p]=enabled&&wr_valid_q;
        assign native_wr_wave[p]=wr_offset_q[4];
        assign native_wr_addr[p*12+:12]=wr_offset_q[16:5];
        assign native_wr_mask[p*4+:4]=4'hf;
        assign native_wr_data[p*128+:128]=wr_data_q;
        assign commit_owner[p]=enabled&&commit_valid_q?(commit_owner_q?2'b10:2'b01):2'b00;
        always @(posedge clk)begin
            if(!rst_n||clear)begin
                rd_valid_q<=0;rd_owner_q<=0;rd_last_q<=0;rd_turn<=0;rd_offset_q<=0;
                wr_valid_q<=0;wr_owner_q<=0;wr_turn<=0;wr_offset_q<=0;wr_data_q<=0;
                commit_valid_q<=0;commit_owner_q<=0;tag_read<=0;tag_write<=0;tag_count<=0;
            end else begin
                if(rd_room)begin
                    rd_valid_q<=take_rd;
                    if(take_rd)begin rd_owner_q<=choose_rd;rd_last_q<=span_rd_last[choose_rd];rd_offset_q<=span_rd_offset[choose_rd*17+:17];rd_turn<=!choose_rd;end
                end else if(rd_fire)rd_valid_q<=0;
                if(wr_room)begin
                    wr_valid_q<=take_wr;
                    if(take_wr)begin wr_owner_q<=choose_wr;wr_offset_q<=span_wr_offset[choose_wr*17+:17];wr_data_q<=span_wr_data[choose_wr*128+:128];wr_turn<=!choose_wr;end
                end
                if(rd_fire)begin tags[tag_write]<={rd_owner_q,rd_last_q};tag_write<=tag_write+1'b1;end
                if(ret_fire)tag_read<=tag_read+1'b1;
                case({rd_fire,ret_fire})2'b10:tag_count<=tag_count+1'b1;2'b01:tag_count<=tag_count-1'b1;default:begin end endcase
                commit_valid_q<=native_wr_valid[p]&&native_wr_ready[p];
                if(native_wr_valid[p]&&native_wr_ready[p])commit_owner_q<=wr_owner_q;
`ifndef SYNTHESIS
                if(rd_fire&&tag_count==16&&!ret_fire)$fatal(1,"local stream tag overflow");
                if(native_rsp_valid[p]&&!ret_valid)$fatal(1,"local stream unowned native response");
`endif
            end
        end
    end endgenerate
    assign span_rd_ready=read_grant[0]|read_grant[1];
    assign span_wr_ready=write_grant[0]|write_grant[1];
    assign span_rsp_valid=return_owner_valid[0]|return_owner_valid[1];
    assign span_commit=commit_owner[0]|commit_owner[1];
    generate for(c=0;c<2;c=c+1)begin:return_mux
        assign span_rsp_data[c*128+:128]=return_owner_valid[1][c]?native_rsp_data[255:128]:native_rsp_data[127:0];
        assign span_rsp_last[c]=return_owner_valid[1][c]?return_last[1]:return_last[0];
`ifndef SYNTHESIS
        always @(posedge clk)if(enabled)begin
            if(return_owner_valid[0][c]&&return_owner_valid[1][c])$fatal(1,"local stream response alias");
            if(commit_owner[0][c]&&commit_owner[1][c])$fatal(1,"local stream commit alias");
        end
`endif
    end endgenerate
endmodule

module bonsai2_local_span (
    input wire clk,rst_n,clear,cfg_valid,output wire cfg_ready,
    input wire cfg_write,input wire [1:0] cfg_region,input wire [16:0] cfg_offset,cfg_bytes,
    input wire [31:0] cfg_tag,input wire cfg_conflict,abort_span,
    input wire wvalid,wlast,output wire wready,input wire [127:0] wdata,
    output wire rvalid,rlast,input wire rready,output wire [127:0] rdata,
    output wire done_valid,input wire done_ready,output reg [31:0] done_tag,
    output reg [7:0] done_status,output wire [16:0] done_bytes,output wire busy,
    output wire rd_valid,input wire rd_ready,output wire rd_region,output wire [16:0] rd_offset,output wire rd_last,
    input wire rsp_valid,output wire rsp_ready,input wire rsp_last,input wire [127:0] rsp_data,
    output wire wr_valid,input wire wr_ready,output wire wr_region,output wire [16:0] wr_offset,
    output wire [127:0] wr_data,input wire wr_commit
);
    localparam [1:0] IDLE=0,ACTIVE=1,DONE=2;
    // Status1 alignment,2 bounds,3 operands,7 frame,10 abort,11 conflict.
    reg [1:0] state;
    reg write_q,region_q,aborting;
    reg [16:0] offset_q;
    reg [12:0] beats_q,issued,received,delivered,write_sent,committed;
    reg [3:0] credit,r_count;
    reg [2:0] w_count;
    reg [2:0] r_head,r_tail;
    reg [1:0] w_head,w_tail;
    reg [127:0] r_fifo[0:7],w_fifo[0:3];
    reg r_last_fifo[0:7];
    reg read_slot_valid,read_slot_last;
    reg [16:0] read_slot_offset;
    wire enabled=rst_n&&!clear;
    wire live=enabled&&state==ACTIVE;
    wire stop=aborting||abort_span;
    wire [17:0] end_offset={1'b0,cfg_offset}+{1'b0,cfg_bytes};
    wire [7:0] cfg_status=cfg_region[1]||cfg_bytes==0?8'd3:
        (|cfg_offset[3:0])||(|cfg_bytes[3:0])?8'd1:
        end_offset>(cfg_region[0]?18'd65536:18'd98304)?8'd2:cfg_conflict?8'd11:8'd0;
    assign cfg_ready=enabled&&state==IDLE;
    assign busy=state!=IDLE;
    assign done_valid=enabled&&state==DONE;
    assign done_bytes={write_q?committed:delivered,4'd0};
    assign rvalid=live&&!write_q&&!stop&&r_count!=0;
    assign rdata=r_fifo[r_head];assign rlast=r_last_fifo[r_head];
    wire rpop=rvalid&&rready;
    assign rsp_ready=live&&!write_q&&(stop||r_count<8||rpop);
    wire response=rsp_valid&&rsp_ready;
    wire rpush=response&&!stop;
    wire flush=live&&!write_q&&stop;
    wire reserve=live&&!write_q&&!stop&&(!read_slot_valid||rd_ready)&&issued<beats_q&&(credit<8||rpop);
    assign rd_valid=live&&read_slot_valid;
    assign rd_region=region_q;assign rd_offset=read_slot_offset;assign rd_last=read_slot_last;
    assign wr_valid=live&&write_q&&w_count!=0;
    assign wr_region=region_q;
    assign wr_offset=offset_q+{write_sent,4'd0};
    assign wr_data=w_fifo[w_head];
    wire wpop=wr_valid&&wr_ready;
    // Capacity depends only on registered occupancy. A full FIFO resumes
    // producer acceptance one clock after its first drain, keeping native
    // arbitration out of the producer's ready/refill path.
    assign wready=live&&write_q&&!stop&&received<beats_q&&w_count<4;
    wire incoming=wvalid&&wready;
    wire bad_frame=incoming&&(wlast!=(received+13'd1==beats_q));
    wire wpush=incoming&&!bad_frame;
    always @(posedge clk)begin
        if(!rst_n||clear)begin
            state<=IDLE;done_tag<=0;done_status<=0;write_q<=0;region_q<=0;aborting<=0;offset_q<=0;beats_q<=0;
            issued<=0;received<=0;delivered<=0;write_sent<=0;committed<=0;credit<=0;r_count<=0;w_count<=0;
            r_head<=0;r_tail<=0;w_head<=0;w_tail<=0;read_slot_valid<=0;read_slot_last<=0;read_slot_offset<=0;
        end else case(state)
            IDLE:if(cfg_valid&&cfg_ready)begin
                done_tag<=cfg_tag;done_status<=cfg_status;write_q<=cfg_write;region_q<=cfg_region[0];offset_q<=cfg_offset;beats_q<=cfg_bytes[16:4];
                aborting<=0;issued<=0;received<=0;delivered<=0;write_sent<=0;committed<=0;credit<=0;r_count<=0;w_count<=0;
                r_head<=0;r_tail<=0;w_head<=0;w_tail<=0;read_slot_valid<=0;
                state<=cfg_status==0?ACTIVE:DONE;
            end
            ACTIVE:begin
                if(abort_span||bad_frame)begin aborting<=1;if(done_status==0)done_status<=bad_frame?8'd7:8'd10;end
                if(!write_q)begin
                    if(!read_slot_valid||rd_ready)begin
                        read_slot_valid<=reserve;
                        if(reserve)begin read_slot_offset<=offset_q+{issued,4'd0};read_slot_last<=issued+13'd1==beats_q;end
                    end
                    if(reserve)issued<=issued+1'b1;
                    // Credits include the registered issue slot, all accepted
                    // native reads and every buffered, unconsumed response.
                    if(flush)begin
                        credit<=credit-r_count-{3'd0,response};r_count<=0;r_head<=0;r_tail<=0;
                    end else begin
                        case({reserve,rpop})2'b10:credit<=credit+1'b1;2'b01:credit<=credit-1'b1;default:begin end endcase
                        if(rpush)begin r_fifo[r_tail]<=rsp_data;r_last_fifo[r_tail]<=rsp_last;r_tail<=r_tail+1'b1;end
                        if(rpop)begin r_head<=r_head+1'b1;delivered<=delivered+1'b1;end
                        case({rpush,rpop})2'b10:r_count<=r_count+1'b1;2'b01:r_count<=r_count-1'b1;default:begin end endcase
                    end
                    if((aborting||issued==beats_q)&&credit==0&&!read_slot_valid)state<=DONE;
                end else begin
                    if(wpush)begin w_fifo[w_tail]<=wdata;w_tail<=w_tail+1'b1;received<=received+1'b1;end
                    if(wpop)begin w_head<=w_head+1'b1;write_sent<=write_sent+1'b1;end
                    case({wpush,wpop})2'b10:w_count<=w_count+1'b1;2'b01:w_count<=w_count-1'b1;default:begin end endcase
                    if(wr_commit)committed<=committed+1'b1;
                    if((aborting||received==beats_q)&&committed==received&&w_count==0)state<=DONE;
                end
`ifndef SYNTHESIS
                if(credit>8||r_count>8||w_count>4)$fatal(1,"local span credit overflow");
                if(response&&credit==0)$fatal(1,"local span unowned response");
                if(wr_commit&&committed>=write_sent)$fatal(1,"local span unowned write commit");
`endif
            end
            DONE:if(done_ready)state<=IDLE;
            default:state<=IDLE;
        endcase
    end
endmodule
`default_nettype wire
