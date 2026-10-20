`default_nettype none
// Six captured scratch views, one head/token, sixteen value rows. The two row
// contexts share eight physical arithmetic lanes. Four elastic codecs feed a
// continuous F32 stream; encoded state remains private until every arithmetic
// and codec result has passed. The caller owns ALL six views until completion,
// including gaps between the individually bounded local-memory spans.
module bonsai2_gdn_stream_service (
    input wire clk,rst_n,clear,
    input wire cfg_valid,output wire cfg_ready,input wire [31:0] cfg_tag,
    input wire [11:0] cfg_regions,input wire [101:0] cfg_offsets,input wire [3:0] cfg_head,
    output wire busy,output wire done_valid,input wire done_ready,
    output reg [31:0] done_tag,output reg [7:0] done_status,
    output wire stream_cfg_valid,input wire stream_cfg_ready,
    output wire stream_cfg_write,output reg [1:0] stream_cfg_region,
    output reg [16:0] stream_cfg_offset,stream_cfg_bytes,output wire [31:0] stream_cfg_tag,
    output wire stream_abort,
    output wire stream_wvalid,stream_wlast,input wire stream_wready,output wire [127:0] stream_wdata,
    input wire stream_rvalid,stream_rlast,output wire stream_rready,input wire [127:0] stream_rdata,
    input wire stream_done_valid,output wire stream_done_ready,
    input wire [31:0] stream_done_tag,input wire [7:0] stream_done_status,
    input wire [16:0] stream_done_bytes,input wire stream_busy
);
    localparam [3:0] IDLE=0,CHECK=1,CONFIG=2,READ=3,TILE_START=4,UNPACK=5,
        WAIT_READ=6,OUTPUT=7,WAIT_TILE=8,WRITE=9,WAIT_WRITE=10,DRAIN=11,DONE=12;
    localparam [2:0] DECAY=0,BETA=1,VALUES=2,QUERY=3,KEY=4,STATE=5,STATE_OUT=6,ATTENTION=7;
    reg [3:0] state;
    reg [2:0] phase;
    reg [1:0] regions[0:5];reg [16:0] offsets[0:5];reg [3:0] head;
    reg [31:0] decay,beta;
    reg [511:0] values,attention;
    reg [8:0] beat;
    reg half;
    reg [9:0] input_count,output_count,encoded_count;
    // Phase-separated encoded-state storage: each codec result writes one
    // 64-bit bank; both banks synchronously read the next 128-bit write slot.
    // Ownership/valid bits fence the unreset RAM outputs after cancellation.
    (* ram_style="block" *) reg [63:0] encoded_lo[0:255];
    (* ram_style="block" *) reg [63:0] encoded_hi[0:255];
    reg [63:0] encoded_lo_q,encoded_hi_q;
    reg [127:0] write_data;
    reg write_valid,write_last;
    wire enabled=rst_n&&!clear;
    wire child_clear=clear||state==IDLE||state==DRAIN||state==DONE;
    function automatic [17:0] view_bytes(input integer view);
        case(view)
            0,1:view_bytes=512;
            2,4:view_bytes=64;
            3:view_bytes=4096;
            default:view_bytes=128;
        endcase
    endfunction
    function automatic unit_interval(input [31:0] x);
        unit_interval=x[30:23]!=8'hff&&!(x[30:23]==0&&|x[22:0])&&
            (!x[31]||x[30:0]==0)&&x[30:0]<=31'h3f800000;
    endfunction
    reg bad_region,bad_alignment,bad_bounds,bad_overlap;
    integer a,b;
    always @*begin
        bad_region=0;bad_alignment=0;bad_bounds=0;bad_overlap=0;
        for(a=0;a<6;a=a+1)begin
            if(regions[a][1])bad_region=1;
            if(offsets[a][3:0]!=0)bad_alignment=1;
            if({2'd0,offsets[a]}+{1'd0,view_bytes(a)}>(regions[a][0]?19'd65536:19'd98304))bad_bounds=1;
            for(b=0;b<a;b=b+1)if(regions[a]==regions[b]&&
                {2'd0,offsets[a]}<{2'd0,offsets[b]}+{1'd0,view_bytes(b)}&&
                {2'd0,offsets[b]}<{2'd0,offsets[a]}+{1'd0,view_bytes(a)})bad_overlap=1;
        end
    end
    wire [7:0] descriptor_status=bad_region||bad_overlap?8'd3:bad_alignment?8'd1:bad_bounds?8'd2:8'd0;
    assign cfg_ready=enabled&&state==IDLE&&!stream_busy;
    assign busy=state!=IDLE||stream_busy;
    assign done_valid=enabled&&state==DONE;
    assign stream_cfg_valid=enabled&&state==CONFIG;
    assign stream_cfg_write=phase>=STATE_OUT;
    assign stream_cfg_tag=done_tag;
    assign stream_abort=state==DRAIN;
    always @*begin
        stream_cfg_region=0;stream_cfg_offset=0;stream_cfg_bytes=0;
        case(phase)
            DECAY,BETA:begin stream_cfg_region=regions[5];stream_cfg_offset=offsets[5]+{10'd0,(phase==BETA),head[3:2],4'd0};stream_cfg_bytes=16;end
            VALUES:begin stream_cfg_region=regions[2];stream_cfg_offset=offsets[2];stream_cfg_bytes=64;end
            QUERY:begin stream_cfg_region=regions[0];stream_cfg_offset=offsets[0];stream_cfg_bytes=512;end
            KEY:begin stream_cfg_region=regions[1];stream_cfg_offset=offsets[1];stream_cfg_bytes=512;end
            STATE,STATE_OUT:begin stream_cfg_region=regions[3];stream_cfg_offset=offsets[3];stream_cfg_bytes=4096;end
            ATTENTION:begin stream_cfg_region=regions[4];stream_cfg_offset=offsets[4];stream_cfg_bytes=64;end
        endcase
    end
    wire [8:0] span_beats=stream_cfg_bytes[12:4];
    assign stream_wvalid=enabled&&state==WRITE&&write_valid;
    assign stream_wlast=write_last;
    assign stream_wdata=phase==STATE_OUT?{encoded_hi_q,encoded_lo_q}:write_data;
    assign stream_done_ready=enabled&&(state==WAIT_READ||state==WAIT_WRITE||state==DRAIN);
    wire span_done=stream_done_valid&&stream_done_ready;
    wire span_error=stream_done_valid&&(stream_done_status!=0||stream_done_tag!=done_tag||stream_done_bytes!=stream_cfg_bytes);

    wire tile_ready,tile_input_ready,tile_output_valid,tile_output_last,tile_done,tile_busy;
    wire [3:0] tile_output_row;wire [4:0] tile_output_beat;wire [127:0] tile_output_data;
    wire [31:0] tile_tag;wire [7:0] tile_status;wire [511:0] tile_attention;
    wire [3:0] codec_ready,codec_valid,codec_unpack,codec_error;
    wire [127:0] codec_data;
    wire unpacking=state==UNPACK;
    wire codec_input_valid=enabled&&((unpacking&&stream_rvalid)||(state==OUTPUT&&tile_output_valid));
    wire codec_output_ready=enabled&&((unpacking&&tile_input_ready)||state==OUTPUT);
    wire codec_input_fire=codec_input_valid&&(&codec_ready);
    wire codec_output_fire=(&codec_valid)&&codec_output_ready;
    genvar lane;generate for(lane=0;lane<4;lane=lane+1)begin:codecs
        wire [31:0] data_in=unpacking?{16'd0,stream_rdata[(half*4+lane)*16+:16]}:tile_output_data[lane*32+:32];
        bonsai2_state_f16 codec(.clk(clk),.rst_n(rst_n),.clear(child_clear),
            .input_valid(codec_input_valid),.input_ready(codec_ready[lane]),.input_unpack(unpacking),.input_data(data_in),
            .output_valid(codec_valid[lane]),.output_ready(codec_output_ready),.output_unpack(codec_unpack[lane]),
            .output_data(codec_data[lane*32+:32]),.output_error(codec_error[lane]));
    end endgenerate
    wire raw_read=state==READ&&(phase==QUERY||phase==KEY);
    assign stream_rready=enabled&&((state==READ&&(!raw_read||tile_input_ready))||(unpacking&&half&&(&codec_ready)));
    wire read_fire=stream_rvalid&&stream_rready;
    wire tile_input_valid=enabled&&((raw_read&&stream_rvalid)||(unpacking&&(&codec_valid)));
    bonsai2_gdn_tile #(.LANES(8),.CONTEXTS(2)) tile(
        .clk(clk),.rst_n(rst_n),.clear(child_clear),
        .cfg_valid(enabled&&state==TILE_START),.cfg_ready(tile_ready),.cfg_tag(done_tag),
        .cfg_decay(decay),.cfg_beta(beta),.cfg_scale(32'h3db504f3),.cfg_values(values),.busy(tile_busy),
        .input_valid(tile_input_valid),.input_ready(tile_input_ready),.input_data(unpacking?codec_data:stream_rdata),
        .input_last(unpacking&&input_count==511),
        .output_valid(tile_output_valid),.output_ready(enabled&&state==OUTPUT&&(&codec_ready)),
        .output_row(tile_output_row),.output_beat(tile_output_beat),.output_data(tile_output_data),.output_last(tile_output_last),
        .done_valid(tile_done),.done_ready(enabled&&state==WAIT_TILE),.done_tag(tile_tag),.done_status(tile_status),.done_attention(tile_attention));
    wire codec_bad=codec_output_fire&&((|codec_error)||codec_unpack!={4{unpacking}});
    wire output_bad=state==OUTPUT&&codec_input_fire&&
        (tile_output_row!=output_count[8:5]||tile_output_beat!=output_count[4:0]||tile_output_last!=(output_count==511));
    wire read_bad=read_fire&&stream_rlast!=(beat+1'b1==span_beats);
    wire tile_bad=tile_done&&(tile_status!=0||tile_tag!=done_tag);
    wire [63:0] packed_codec={codec_data[111:96],codec_data[79:64],codec_data[47:32],codec_data[15:0]};
    wire encoded_write=enabled&&state==OUTPUT&&codec_output_fire;
    wire encoded_read=enabled&&state==WRITE&&phase==STATE_OUT&&
        (!write_valid||stream_wready)&&beat<span_beats;
    // This is the same slot-fill edge used by write_valid/write_last below;
    // the existing empty-slot cycle supplies the first word without a bubble.
    // Encoding finishes before STATE_OUT, so active reads never collide with
    // writes. Separate bank enables avoid read/modify/write memory inference.
    always @(posedge clk)begin
        if(encoded_write&&!encoded_count[0])encoded_lo[encoded_count[8:1]]<=packed_codec;
        if(encoded_read)encoded_lo_q<=encoded_lo[beat[7:0]];
    end
    always @(posedge clk)begin
        if(encoded_write&&encoded_count[0])encoded_hi[encoded_count[8:1]]<=packed_codec;
        if(encoded_read)encoded_hi_q<=encoded_hi[beat[7:0]];
    end
    // Payload captures are private until the control machine authorizes the
    // write spans. Do not route tag/numeric/framing checks through every wide
    // payload enable: an error still enters DRAIN on this same edge, so these
    // speculative captures cannot become a new external transfer.
    always @(posedge clk)begin
        if(!rst_n||clear)begin
            decay<=0;beta<=0;values<=0;attention<=0;write_data<=0;write_last<=0;
        end else begin
            if(state==IDLE&&cfg_valid&&cfg_ready)begin values<=0;attention<=0;end
            if(state==READ&&read_fire)begin
                if(phase==DECAY)decay<=stream_rdata[head[1:0]*32+:32];
                if(phase==BETA)beta<=stream_rdata[head[1:0]*32+:32];
                if(phase==VALUES)values[beat[1:0]*128+:128]<=stream_rdata;
            end
            if(state==WAIT_TILE&&tile_done)attention<=tile_attention;
            if(state==CONFIG&&stream_cfg_ready)write_last<=0;
            if(state==WRITE&&(!write_valid||stream_wready)&&beat<span_beats)begin
                if(phase==ATTENTION)write_data<=attention[beat[1:0]*128+:128];
                write_last<=beat+1'b1==span_beats;
            end
        end
    end
    integer i;
    always @(posedge clk)begin
        if(!rst_n||clear)begin
            state<=IDLE;phase<=DECAY;done_tag<=0;done_status<=0;head<=0;
            for(i=0;i<6;i=i+1)begin regions[i]<=0;offsets[i]<=0;end
            beat<=0;half<=0;input_count<=0;output_count<=0;encoded_count<=0;
            write_valid<=0;
        end else if(state!=IDLE&&state!=DONE&&state!=DRAIN&&(span_error||codec_bad||output_bad||read_bad||tile_bad))begin
            done_status<=span_error?8'd5:codec_bad?8'd9:tile_bad?(tile_tag!=done_tag?8'd7:tile_status):8'd7;
            state<=DRAIN;write_valid<=0;
        end else case(state)
            IDLE:if(cfg_valid&&cfg_ready)begin
                for(i=0;i<6;i=i+1)begin regions[i]<=cfg_regions[i*2+:2];offsets[i]<=cfg_offsets[i*17+:17];end
                done_tag<=cfg_tag;done_status<=0;head<=cfg_head;phase<=DECAY;state<=CHECK;
                input_count<=0;output_count<=0;encoded_count<=0;
            end
            CHECK:if(descriptor_status!=0)begin done_status<=descriptor_status;state<=DONE;end else state<=CONFIG;
            CONFIG:if(stream_cfg_ready)begin
                beat<=0;half<=0;write_valid<=0;
                state<=phase>=STATE_OUT?WRITE:phase==STATE?UNPACK:READ;
            end
            READ:if(read_fire)begin
                beat<=beat+1'b1;
                if(phase==DECAY||phase==BETA)begin
                    if(!unit_interval(stream_rdata[head[1:0]*32+:32]))begin done_status<=4;state<=DRAIN;end
                    else begin
                        state<=WAIT_READ;
                    end
                end else begin
                    if(beat+1'b1==span_beats)state<=WAIT_READ;
                end
            end
            TILE_START:if(tile_ready)begin phase<=QUERY;state<=CONFIG;end
            UNPACK:begin
                if(codec_input_fire)half<=!half;
                if(read_fire)beat<=beat+1'b1;
                if(codec_output_fire)begin
                    input_count<=input_count+1'b1;
                    if(input_count==511)state<=WAIT_READ;
                end
            end
            WAIT_READ:if(span_done)begin
                if(phase==VALUES)state<=TILE_START;
                else if(phase==STATE)state<=OUTPUT;
                else begin phase<=phase+1'b1;state<=CONFIG;end
            end
            OUTPUT:begin
                if(codec_input_fire)output_count<=output_count+1'b1;
                if(codec_output_fire)begin
                    encoded_count<=encoded_count+1'b1;
                    if(encoded_count==511)state<=WAIT_TILE;
                end
            end
            WAIT_TILE:if(tile_done)begin phase<=STATE_OUT;state<=CONFIG;end
            WRITE:begin
                if(!write_valid||stream_wready)begin
                    write_valid<=beat<span_beats;
                    if(beat<span_beats)begin
                        beat<=beat+1'b1;
                    end
                end
                if(stream_wvalid&&stream_wready&&write_last)begin write_valid<=0;state<=WAIT_WRITE;end
            end
            WAIT_WRITE:if(span_done)begin
                if(phase==ATTENTION)state<=DONE;else begin phase<=ATTENTION;state<=CONFIG;end
            end
            DRAIN:if(!stream_busy&&!stream_done_valid)state<=DONE;
            DONE:if(done_ready)state<=IDLE;
            default:state<=IDLE;
        endcase
    end
endmodule
`default_nettype wire
