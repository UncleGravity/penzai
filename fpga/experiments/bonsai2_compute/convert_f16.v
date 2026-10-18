`default_nettype none

// Bounded raw scratch F32 -> IEEE binary16 RNE conversion for explicit KV
// append recipes. Existing DMA stores the resulting bytes to DDR. Four elastic
// codec lanes process eight floats per group: two raw128 reads, one raw128
// write, with no hidden array. Subnormals/signed zero follow state_f16 encoding;
// overflow and nonfinite inputs reject the command. Exact in-place compression
// is safe because both source beats are consumed before that group's store.
// Other overlap is rejected. Clear/reset must also clear scratch responses;
// errors may leave earlier accepted writes committed (no rollback).
module bonsai2_convert_f16(
    input wire clk,rst_n,clear,
    input wire cfg_valid,output wire cfg_ready,input wire [31:0] cfg_tag,
    input wire [15:0] cfg_count,
    input wire [1:0] cfg_source_region,cfg_destination_region,
    input wire [16:0] cfg_source_offset,cfg_destination_offset,
    output wire busy,output wire done_valid,input wire done_ready,
    output reg [31:0] done_tag,output reg [7:0] done_status,
    output wire mem_req_valid,input wire mem_req_ready,
    output wire [63:0] mem_req_control,output wire [271:0] mem_req_data,
    input wire mem_rsp_valid,output wire mem_rsp_ready,
    input wire [31:0] mem_rsp_tag,input wire [7:0] mem_rsp_status,input wire [271:0] mem_rsp_data
);
    localparam [3:0] IDLE=0,READ_A=1,LAUNCH_A=2,WAIT_A=3,READ_B=4,LAUNCH_B=5,WAIT_B=6,WRITE=7,DONE=8;
    reg [3:0] state;
    reg [11:0] group_q,groups_q;
    reg [1:0] source_region_q,destination_region_q;
    reg [16:0] source_offset_q,destination_offset_q;
    reg [127:0] input_q,packed_q;
    reg mem_wait;
    wire enabled=rst_n&&!clear;
    wire [17:0] source_extent={2'b0,cfg_count}<<2;
    wire [17:0] destination_extent={2'b0,cfg_count}<<1;
    wire [17:0] source_end={1'b0,cfg_source_offset}+source_extent;
    wire [17:0] destination_end={1'b0,cfg_destination_offset}+destination_extent;
    wire overlap=cfg_source_region==cfg_destination_region&&cfg_source_offset!=cfg_destination_offset&&
        {1'b0,cfg_source_offset}<destination_end&&{1'b0,cfg_destination_offset}<source_end;
    wire bad_operands=cfg_count<8||cfg_count>16384|| |cfg_count[2:0]||
        cfg_source_region[1]||cfg_destination_region[1]||overlap;
    wire bad_alignment=|cfg_source_offset[3:0]|| |cfg_destination_offset[3:0];
    wire bad_bounds=source_end>(cfg_source_region[0]?18'd65536:18'd98304)||
        destination_end>(cfg_destination_region[0]?18'd65536:18'd98304);
    wire [7:0] cfg_status=bad_operands?8'd3:bad_alignment?8'd1:bad_bounds?8'd2:8'd0;
    wire writing=state==WRITE;
    wire memory_state=state==READ_A||state==READ_B||writing;
    wire [16:0] offset=writing?(destination_offset_q+{1'b0,group_q,4'b0}):
        (source_offset_q+{group_q,5'b0}+(state==READ_B?17'd16:17'd0));
    assign cfg_ready=enabled&&state==IDLE;
    assign busy=state!=IDLE;
    assign done_valid=enabled&&state==DONE;
    assign mem_req_valid=enabled&&memory_state&&!mem_wait;
    assign mem_req_control={3'b0,writing,writing?destination_region_q:source_region_q,3'b0,6'b0,offset,done_tag};
    assign mem_req_data=writing?{144'b0,packed_q}:272'b0;
    assign mem_rsp_ready=enabled&&memory_state&&mem_wait;
    wire response=mem_rsp_valid&&mem_rsp_ready;
    wire bad_response=mem_rsp_status!=0||mem_rsp_tag!=done_tag||(writing?mem_rsp_data!=0:|mem_rsp_data[271:128]);
    wire [3:0] codec_ready,codec_valid,codec_error,codec_unpack;
    wire [127:0] codec_data;
    wire launching=state==LAUNCH_A||state==LAUNCH_B;
    wire waiting=state==WAIT_A||state==WAIT_B;
    genvar lane;
    generate for(lane=0;lane<4;lane=lane+1)begin: codecs
        bonsai2_state_f16 codec(.clk(clk),.rst_n(rst_n),.clear(clear),
            .input_valid(enabled&&launching&&(&codec_ready)),.input_ready(codec_ready[lane]),
            .input_unpack(1'b0),.input_data(input_q[lane*32+:32]),
            .output_valid(codec_valid[lane]),.output_ready(enabled&&waiting&&(&codec_valid)),
            .output_unpack(codec_unpack[lane]),.output_data(codec_data[lane*32+:32]),.output_error(codec_error[lane]));
    end endgenerate
    integer i;
    always @(posedge clk)begin
        if(!rst_n||clear)begin
            state<=IDLE;group_q<=0;groups_q<=0;source_region_q<=0;destination_region_q<=0;
            source_offset_q<=0;destination_offset_q<=0;input_q<=0;packed_q<=0;mem_wait<=0;done_tag<=0;done_status<=0;
        end else begin
            if(mem_req_valid&&mem_req_ready)mem_wait<=1;
            if(response)mem_wait<=0;
            case(state)
                IDLE:if(cfg_valid)begin
                    done_tag<=cfg_tag;done_status<=cfg_status;group_q<=0;groups_q<=cfg_count[14:3];
                    source_region_q<=cfg_source_region;destination_region_q<=cfg_destination_region;
                    source_offset_q<=cfg_source_offset;destination_offset_q<=cfg_destination_offset;
                    mem_wait<=0;state<=cfg_status==0?READ_A:DONE;
                end
                READ_A,READ_B:if(response)begin
                    if(bad_response)begin done_status<=5;state<=DONE;end
                    else begin input_q<=mem_rsp_data[127:0];state<=state==READ_A?LAUNCH_A:LAUNCH_B;end
                end
                LAUNCH_A,LAUNCH_B:if(&codec_ready)state<=state==LAUNCH_A?WAIT_A:WAIT_B;
                WAIT_A,WAIT_B:if(&codec_valid)begin
                    if(|codec_error|| |codec_unpack)begin done_status<=4;state<=DONE;end
                    else begin
                        for(i=0;i<4;i=i+1)packed_q[(state==WAIT_A?0:64)+i*16+:16]<=codec_data[i*32+:16];
                        state<=state==WAIT_A?READ_B:WRITE;
                    end
                end
                WRITE:if(response)begin
                    if(bad_response)begin done_status<=5;state<=DONE;end
                    else if(group_q+1'b1==groups_q)state<=DONE;
                    else begin group_q<=group_q+1'b1;state<=READ_A;end
                end
                DONE:if(done_ready)state<=IDLE;
                default:begin done_status<=3;state<=DONE;end
            endcase
        end
    end
endmodule
`default_nettype wire
