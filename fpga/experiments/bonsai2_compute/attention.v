`default_nettype none

// Finite Bonsai2 attention memory schedule: flat F32 Q/output in raw scratch,
// and contiguous F16 K/V prefixes in DDR (position, two heads, 256 channels).
// The arithmetic leaf owns Q and accumulators; this wrapper owns only one Q/
// output beat. All Q is accepted before any output write, permitting exact
// source/destination alias. Each DDR command reads one 1024-byte position row
// through shared quad-reader port0. Cache append, norm, RoPE, gate and output
// projection remain explicit recipe stages. No extra KV cache is allocated.
// Clear must also clear scratch and aborts/quarantines the shared reader.
// Ordinary errors drain an already accepted scratch request before completion;
// partial output is not rolled back and must be discarded by the session owner.
module bonsai2_attention #(parameter integer ADDR_W=40)(
    input wire clk,rst_n,clear,
    input wire cfg_valid,output wire cfg_ready,input wire [31:0] cfg_tag,
    input wire [3:0] cfg_tokens,input wire [16:0] cfg_history_tokens,
    input wire [1:0] cfg_source_region,cfg_destination_region,
    input wire [16:0] cfg_source_offset,cfg_destination_offset,
    input wire [63:0] cfg_k_address,cfg_v_address,
    output wire busy,output wire done_valid,input wire done_ready,
    output reg [31:0] done_tag,output reg [7:0] done_status,
    output wire mem_req_valid,input wire mem_req_ready,
    output wire [63:0] mem_req_control,output wire [271:0] mem_req_data,
    input wire mem_rsp_valid,output wire mem_rsp_ready,
    input wire [31:0] mem_rsp_tag,input wire [7:0] mem_rsp_status,input wire [271:0] mem_rsp_data,
    output wire read_cmd_valid,input wire read_cmd_ready,
    output wire [63:0] read_cmd_base_addr,output wire [31:0] read_cmd_port_beats,
    output wire [3:0] read_cmd_port_mask,output wire read_abort,
    input wire [511:0] read_data,input wire read_valid,output wire read_ready,
    input wire read_last,read_error,read_busy,read_done_valid,
    output wire read_done_ready,input wire read_done_error,input wire [7:0] read_done_status
);
    localparam [4:0] IDLE=0,START=1,Q_REQ_A=2,Q_WAIT_A=3,Q_REQ_B=4,Q_WAIT_B=5,Q_SEND=6,
        READ_CMD=7,READ_DATA=8,READ_DONE=9,OUT_CAPTURE=10,WRITE_A=11,WAIT_A=12,
        WRITE_B=13,WAIT_B=14,FINISH=15,FAIL=16,CANCEL=17,DONE=18;
    reg [4:0] state;
    reg [3:0] tokens_q;
    reg [16:0] history_q;
    reg [9:0] total_q,position_q;
    reg [11:0] q_count,out_count,packet_extent;
    reg [6:0] read_count;
    reg read_v,mem_pending,leaf_finished;
    reg [1:0] source_region_q,destination_region_q;
    reg [16:0] source_offset_q,destination_offset_q;
    reg [63:0] k_address_q,v_address_q;
    reg [255:0] q_packet,out_packet;
    wire enabled=rst_n&&!clear;
    wire [17:0] total={1'b0,cfg_history_tokens}+{14'b0,cfg_tokens};
    wire [17:0] extent={14'b0,cfg_tokens}<<13;
    wire [17:0] source_end={1'b0,cfg_source_offset}+extent;
    wire [17:0] destination_end={1'b0,cfg_destination_offset}+extent;
    wire [64:0] cache_extent={47'b0,total}<<10;
    wire [64:0] k_end={1'b0,cfg_k_address}+cache_extent;
    wire [64:0] v_end={1'b0,cfg_v_address}+cache_extent;
    wire overlap=cfg_source_region==cfg_destination_region&&
        {1'b0,cfg_source_offset}<destination_end&&{1'b0,cfg_destination_offset}<source_end&&
        cfg_source_offset!=cfg_destination_offset;
    wire cache_overlap={1'b0,cfg_k_address}<v_end&&{1'b0,cfg_v_address}<k_end;
    wire bad_operands=cfg_tokens==0||cfg_tokens>8||cfg_source_region[1]||cfg_destination_region[1]||
        total>512||cfg_k_address==0||cfg_v_address==0||overlap||cache_overlap;
    wire bad_alignment=|cfg_source_offset[3:0]|| |cfg_destination_offset[3:0]||
        |cfg_k_address[3:0]|| |cfg_v_address[3:0];
    wire bad_bounds=source_end>(cfg_source_region[0]?18'd65536:18'd98304)||
        destination_end>(cfg_destination_region[0]?18'd65536:18'd98304)||
        (cfg_k_address>>ADDR_W)!=0||(cfg_v_address>>ADDR_W)!=0||
        k_end>(65'd1<<ADDR_W)||v_end>(65'd1<<ADDR_W);
    wire [7:0] cfg_status=bad_operands?8'd3:bad_alignment?8'd1:bad_bounds?8'd2:8'd0;
    wire leaf_reset=enabled&&state!=IDLE&&state!=FAIL&&state!=CANCEL&&state!=DONE;
    wire leaf_cfg_ready,leaf_busy,leaf_done_valid,leaf_q_ready,leaf_k_ready,leaf_v_ready;
    wire [31:0] leaf_done_tag;
    wire [7:0] leaf_done_status;
    wire [255:0] leaf_output;
    wire leaf_output_valid,leaf_output_last;
    wire [2:0] leaf_output_token,leaf_output_head;
    wire [4:0] leaf_output_beat;
    wire row_data=enabled&&state==READ_DATA&&read_valid;
    wire reader_payload_bad=read_error||read_last!=(read_count==63)|| |read_data[511:128];
    wire leaf_output_ready=enabled&&state==OUT_CAPTURE;
    bonsai2_attention256 arithmetic(
        .clk(clk),.rst_n(leaf_reset),.clear(1'b0),
        .cfg_valid(enabled&&state==START),.cfg_ready(leaf_cfg_ready),.cfg_tag(done_tag),
        .cfg_tokens(tokens_q),.cfg_history_tokens(history_q),.busy(leaf_busy),
        .done_valid(leaf_done_valid),.done_ready(1'b0),.done_tag(leaf_done_tag),.done_status(leaf_done_status),
        .q_data(q_packet),.q_valid(enabled&&state==Q_SEND),.q_ready(leaf_q_ready),.q_last(q_count+1'b1==packet_extent),
        .k_data(read_data[127:0]),.k_valid(row_data&&!read_v),.k_ready(leaf_k_ready),
        .k_last(position_q+1'b1==total_q&&read_count==63),
        .v_data(read_data[127:0]),.v_valid(row_data&&read_v),.v_ready(leaf_v_ready),
        .v_last(position_q+1'b1==total_q&&read_count==63),
        .output_data(leaf_output),.output_valid(leaf_output_valid),.output_ready(leaf_output_ready),
        .output_token(leaf_output_token),.output_head(leaf_output_head),
        .output_beat(leaf_output_beat),.output_last(leaf_output_last));
    assign cfg_ready=enabled&&state==IDLE&&!read_busy&&read_cmd_ready;
    assign busy=state!=IDLE||read_busy;
    assign done_valid=enabled&&state==DONE;
    wire write_request=state==WRITE_A||state==WRITE_B;
    wire read_request=state==Q_REQ_A||state==Q_REQ_B;
    wire second_half=state==Q_REQ_B||state==WRITE_B;
    wire [16:0] request_offset=(write_request?destination_offset_q:source_offset_q)+
        (write_request?{out_count,5'b0}:{q_count,5'b0})+(second_half?17'd16:17'd0);
    assign mem_req_valid=enabled&&!mem_pending&&(write_request||read_request)&&
        !(leaf_done_valid&&leaf_done_status!=0);
    assign mem_req_control={3'b0,write_request,write_request?destination_region_q:source_region_q,
        3'b0,6'b0,request_offset,done_tag};
    assign mem_req_data=write_request?{144'b0,second_half?out_packet[255:128]:out_packet[127:0]}:272'b0;
    assign mem_rsp_ready=enabled&&mem_pending;
    wire memory_response=mem_rsp_valid&&mem_rsp_ready;
    wire write_response=state==WAIT_A||state==WAIT_B;
    wire memory_error=mem_rsp_status!=0||mem_rsp_tag!=done_tag||
        (write_response?mem_rsp_data!=0:|mem_rsp_data[271:128]);
    assign read_cmd_valid=enabled&&state==READ_CMD&&!(leaf_done_valid&&leaf_done_status!=0);
    assign read_cmd_base_addr=(read_v?v_address_q:k_address_q)+({54'b0,position_q}<<10);
    assign read_cmd_port_beats=64;
    assign read_cmd_port_mask=1;
    assign read_abort=clear||state==FAIL||state==CANCEL;
    assign read_ready=enabled&&state==READ_DATA&&(read_v?leaf_v_ready:leaf_k_ready);
    assign read_done_ready=enabled&&(state==READ_DATA||state==READ_DONE);
    wire data_fire=read_valid&&read_ready;
    wire terminal=read_done_valid&&read_done_ready;
    wire complete_row=read_count==64||(data_fire&&read_count==63);
    wire [7:0] terminal_status=8'h20|(read_done_error?(read_done_status==0?8'd1:read_done_status):8'd2);
    wire output_frame_bad=leaf_output_token!=out_count[10:8]||leaf_output_head!=out_count[7:5]||
        leaf_output_beat!=out_count[4:0]||leaf_output_last!=(out_count+1'b1==packet_extent)||out_count>=packet_extent;
    always @(posedge clk)begin
        if(!rst_n)begin
            state<=IDLE;tokens_q<=0;history_q<=0;total_q<=0;position_q<=0;
            q_count<=0;out_count<=0;packet_extent<=0;read_count<=0;read_v<=0;mem_pending<=0;leaf_finished<=0;
            source_region_q<=0;destination_region_q<=0;source_offset_q<=0;destination_offset_q<=0;
            k_address_q<=0;v_address_q<=0;q_packet<=0;out_packet<=0;done_tag<=0;done_status<=0;
        end else if(clear)begin
            state<=CANCEL;mem_pending<=0;leaf_finished<=0;done_status<=0;
        end else begin
            if(mem_req_valid&&mem_req_ready)mem_pending<=1;
            if(memory_response)mem_pending<=0;
            case(state)
                IDLE:if(cfg_valid&&cfg_ready)begin
                    tokens_q<=cfg_tokens;history_q<=cfg_history_tokens;total_q<=total[9:0];position_q<=0;
                    source_region_q<=cfg_source_region;destination_region_q<=cfg_destination_region;
                    source_offset_q<=cfg_source_offset;destination_offset_q<=cfg_destination_offset;
                    k_address_q<=cfg_k_address;v_address_q<=cfg_v_address;
                    q_count<=0;out_count<=0;packet_extent<={cfg_tokens,8'b0};read_count<=0;read_v<=0;
                    mem_pending<=0;leaf_finished<=0;done_tag<=cfg_tag;done_status<=cfg_status;
                    state<=cfg_status==0?START:DONE;
                end
                START:if(leaf_cfg_ready)state<=Q_REQ_A;
                Q_REQ_A:if(mem_req_valid&&mem_req_ready)state<=Q_WAIT_A;
                Q_WAIT_A:if(memory_response)begin q_packet[127:0]<=mem_rsp_data[127:0];state<=Q_REQ_B;end
                Q_REQ_B:if(mem_req_valid&&mem_req_ready)state<=Q_WAIT_B;
                Q_WAIT_B:if(memory_response)begin q_packet[255:128]<=mem_rsp_data[127:0];state<=Q_SEND;end
                Q_SEND:if(leaf_q_ready)begin
                    q_count<=q_count+1'b1;
                    state<=q_count+1'b1==packet_extent?READ_CMD:Q_REQ_A;
                end
                READ_CMD:if(read_cmd_valid&&read_cmd_ready)begin read_count<=0;state<=READ_DATA;end
                READ_DATA:if(data_fire)begin read_count<=read_count+1'b1;if(read_count==63)state<=READ_DONE;end
                READ_DONE:begin end
                OUT_CAPTURE:if(leaf_output_valid)begin out_packet<=leaf_output;state<=WRITE_A;end
                WRITE_A:if(mem_req_valid&&mem_req_ready)state<=WAIT_A;
                WAIT_A:if(memory_response)state<=WRITE_B;
                WRITE_B:if(mem_req_valid&&mem_req_ready)state<=WAIT_B;
                WAIT_B:if(memory_response)begin
                    out_count<=out_count+1'b1;
                    state<=out_count+1'b1==packet_extent?FINISH:OUT_CAPTURE;
                end
                FINISH:if(leaf_finished&&!read_busy&&!mem_pending)begin done_status<=0;state<=DONE;end
                FAIL:if(!read_busy&&!mem_pending)state<=DONE;
                CANCEL:if(!read_busy)state<=IDLE;
                DONE:if(done_ready)state<=IDLE;
                default:begin done_status<=6;state<=FAIL;end
            endcase
            if(terminal)begin
                if(read_done_error||!complete_row)begin done_status<=terminal_status;state<=FAIL;end
                else if(!read_v)begin read_v<=1;state<=READ_CMD;end
                else if(position_q+1'b1==total_q)state<=OUT_CAPTURE;
                else begin position_q<=position_q+1'b1;read_v<=0;state<=READ_CMD;end
            end
            // Deterministic simultaneous fault priority: reader terminal,
            // reader payload, arithmetic, then consumed scratch response.
            if(data_fire&&reader_payload_bad)begin done_status<=8'h23;state<=FAIL;end
            if(leaf_output_valid&&leaf_output_ready&&output_frame_bad)begin done_status<=6;state<=FAIL;end
            if(leaf_done_valid&&state!=FAIL&&state!=CANCEL&&state!=DONE&&state!=IDLE)begin
                if(leaf_done_status!=0||leaf_done_tag!=done_tag)begin done_status<=8'h10|leaf_done_status;state<=FAIL;end
                else leaf_finished<=1;
            end
            if(memory_response&&state!=FAIL&&memory_error)begin done_status<=5;state<=FAIL;end
        end
    end
endmodule
`default_nettype wire
