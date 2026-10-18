`default_nettype none

// One head, one token, eight value rows. Q/K are 128 F32 values each; values
// and attention are eight F32 values each. State is exactly 2048 little-endian
// FP16 bytes, row-major [8][128], overwritten in place. All five descriptors
// must be disjoint, 16-byte aligned raw Query/Residual spans. Scale is fixed to
// the model's F32 1/sqrt(128). With SCRATCH_GATES=1, the sixth view names
// [decay16,beta16] (128 F32 bytes) and cfg_gate_head selects a head. Two reads
// fetch activated gates on device before starting the tile. The default scalar
// interface remains useful for standalone arithmetic qualification.
//
// Four exact F16 codec lanes surround the existing GDN tile. Attention uses the
// updated F32 state before encoding. All 1024 state values encode into a private
// 2 KiB staging bank before ANY external write. Codec/arithmetic failure thus
// leaves external state unchanged. Scratch errors during state/attention writes
// may leave partial results: the owning recipe must poison/reset that session.
// One scratch request is outstanding; every accepted response is drained before
// completion. Clear/reset must also cancel the adapter/arena response pipeline;
// it cannot roll back memory writes already accepted. No full recurrent shadow.
module bonsai2_gdn_service #(parameter SCRATCH_GATES=0) (
    input wire clk,rst_n,clear,
    input wire cfg_valid,output wire cfg_ready,
    input wire [31:0] cfg_tag,cfg_decay,cfg_beta,
    input wire [1:0] cfg_q_region,cfg_k_region,cfg_values_region,cfg_state_region,cfg_attention_region,
    input wire [16:0] cfg_q_offset,cfg_k_offset,cfg_values_offset,cfg_state_offset,cfg_attention_offset,
    input wire [1:0] cfg_gates_region,input wire [16:0] cfg_gates_offset,
    input wire [3:0] cfg_gate_head,
    output wire busy,
    output wire done_valid,input wire done_ready,
    output reg [31:0] done_tag,output reg [7:0] done_status,
    output wire mem_req_valid,input wire mem_req_ready,
    output wire [63:0] mem_req_control,output wire [271:0] mem_req_data,
    input wire mem_rsp_valid,output wire mem_rsp_ready,
    input wire [31:0] mem_rsp_tag,input wire [7:0] mem_rsp_status,input wire [271:0] mem_rsp_data
);
    localparam [4:0] IDLE=0,VALUES_READ=1,TILE_START=2,Q_READ=3,K_READ=4,RAW_SEND=5,
        STATE_READ=6,UNPACK_START=7,UNPACK_WAIT=8,UNPACK_SEND=9,TAKE_OUTPUT=10,
        ENCODE_START=11,ENCODE_WAIT=12,WAIT_TILE=13,STAGING_READ=14,STATE_WRITE=15,
        ATTENTION_WRITE=16,DONE=17,DRAIN=18,GATES_READ=19;
    localparam [7:0] OK=0,BAD_ALIGNMENT=1,OUT_OF_BOUNDS=2,BAD_OPERANDS=3,
        BAD_VALUE=4,MEMORY_ERROR=5,BAD_FRAME=7,CODEC_ERROR=9;
    reg [4:0] state;
    reg [1:0] q_region,k_region,values_region,state_region,attention_region;
    reg [16:0] q_offset,k_offset,values_offset,state_offset,attention_offset;
    reg [1:0] gates_region;
    reg [16:0] gates_offset;
    reg [3:0] gate_head;
    reg gate_beta;
    reg [31:0] decay_q,beta_q;
    reg [255:0] values_q,attention_q;
    reg [127:0] cache_q,float_q,write_q;
    reg [7:0] beat_q,output_beat_q;
    reg half_q,raw_is_k,mem_wait_q;
    (* ram_style="distributed" *) reg [127:0] encoded [0:127];
    wire enabled=rst_n && !clear;
    function automatic span_valid(input [1:0] region,input [16:0] offset,input [17:0] count);
        span_valid=!region[1] && ({2'b0,offset}+{1'b0,count}<=(region[0]?19'd65536:19'd98304));
    endfunction
    function automatic overlap(input [1:0] ar,input [16:0] a,input [17:0] an,
        input [1:0] br,input [16:0] b,input [17:0] bn);
        overlap=ar==br && {2'b0,a}<{2'b0,b}+{1'b0,bn} && {2'b0,b}<{2'b0,a}+{1'b0,an};
    endfunction
    function automatic unit_interval(input [31:0] x);
        unit_interval=x[30:23]!=8'hff && !(x[30:23]==0 && |x[22:0]) &&
            (!x[31] || x[30:0]==0) && x[30:0]<=31'h3f800000;
    endfunction
    wire bad_operands=cfg_q_region[1] || cfg_k_region[1] || cfg_values_region[1] || cfg_state_region[1] || cfg_attention_region[1] ||
        overlap(cfg_q_region,cfg_q_offset,18'd512,cfg_k_region,cfg_k_offset,18'd512) ||
        overlap(cfg_q_region,cfg_q_offset,18'd512,cfg_values_region,cfg_values_offset,18'd32) ||
        overlap(cfg_q_region,cfg_q_offset,18'd512,cfg_state_region,cfg_state_offset,18'd2048) ||
        overlap(cfg_q_region,cfg_q_offset,18'd512,cfg_attention_region,cfg_attention_offset,18'd32) ||
        overlap(cfg_k_region,cfg_k_offset,18'd512,cfg_values_region,cfg_values_offset,18'd32) ||
        overlap(cfg_k_region,cfg_k_offset,18'd512,cfg_state_region,cfg_state_offset,18'd2048) ||
        overlap(cfg_k_region,cfg_k_offset,18'd512,cfg_attention_region,cfg_attention_offset,18'd32) ||
        overlap(cfg_values_region,cfg_values_offset,18'd32,cfg_state_region,cfg_state_offset,18'd2048) ||
        overlap(cfg_values_region,cfg_values_offset,18'd32,cfg_attention_region,cfg_attention_offset,18'd32) ||
        overlap(cfg_state_region,cfg_state_offset,18'd2048,cfg_attention_region,cfg_attention_offset,18'd32) ||
        (SCRATCH_GATES && (cfg_gates_region[1] ||
            overlap(cfg_gates_region,cfg_gates_offset,18'd128,cfg_q_region,cfg_q_offset,18'd512) ||
            overlap(cfg_gates_region,cfg_gates_offset,18'd128,cfg_k_region,cfg_k_offset,18'd512) ||
            overlap(cfg_gates_region,cfg_gates_offset,18'd128,cfg_values_region,cfg_values_offset,18'd32) ||
            overlap(cfg_gates_region,cfg_gates_offset,18'd128,cfg_state_region,cfg_state_offset,18'd2048) ||
            overlap(cfg_gates_region,cfg_gates_offset,18'd128,cfg_attention_region,cfg_attention_offset,18'd32)));
    wire bad_alignment=|{cfg_q_offset[3:0],cfg_k_offset[3:0],cfg_values_offset[3:0],cfg_state_offset[3:0],cfg_attention_offset[3:0]} ||
        (SCRATCH_GATES && |cfg_gates_offset[3:0]);
    wire bad_bounds=!span_valid(cfg_q_region,cfg_q_offset,18'd512) || !span_valid(cfg_k_region,cfg_k_offset,18'd512) ||
        !span_valid(cfg_values_region,cfg_values_offset,18'd32) || !span_valid(cfg_state_region,cfg_state_offset,18'd2048) ||
        !span_valid(cfg_attention_region,cfg_attention_offset,18'd32) ||
        (SCRATCH_GATES && !span_valid(cfg_gates_region,cfg_gates_offset,18'd128));
    wire [7:0] descriptor_status=bad_operands?BAD_OPERANDS:bad_alignment?BAD_ALIGNMENT:bad_bounds?OUT_OF_BOUNDS:
        (!SCRATCH_GATES && (!unit_interval(cfg_decay) || !unit_interval(cfg_beta)))?BAD_VALUE:OK;

    wire tile_cfg_ready,tile_input_ready,tile_output_valid,tile_output_last,tile_done_valid,tile_busy;
    wire [2:0] tile_output_row;
    wire [4:0] tile_output_beat;
    wire [127:0] tile_output_data;
    wire [31:0] tile_done_tag;
    wire [7:0] tile_done_status;
    wire [255:0] tile_attention;
    wire child_clear=clear || state==IDLE || state==DONE || state==DRAIN;
    wire tile_failure=tile_done_valid && tile_done_status!=0;
    bonsai2_gdn_tile #(.LANES(8)) tile (
        .clk(clk),.rst_n(rst_n),.clear(child_clear),
        .cfg_valid(enabled && state==TILE_START),.cfg_ready(tile_cfg_ready),
        .cfg_tag(done_tag),.cfg_decay(decay_q),.cfg_beta(beta_q),.cfg_scale(32'h3db504f3),.cfg_values(values_q),.busy(tile_busy),
        .input_valid(enabled && (state==RAW_SEND || state==UNPACK_SEND)),.input_ready(tile_input_ready),
        .input_data(state==RAW_SEND?cache_q:float_q),.input_last(state==UNPACK_SEND && beat_q==127 && half_q),
        .output_valid(tile_output_valid),.output_ready(enabled && state==TAKE_OUTPUT),
        .output_row(tile_output_row),.output_beat(tile_output_beat),.output_data(tile_output_data),.output_last(tile_output_last),
        .done_valid(tile_done_valid),.done_ready(enabled && state==WAIT_TILE),.done_tag(tile_done_tag),.done_status(tile_done_status),.done_attention(tile_attention)
    );
    wire [3:0] codec_input_ready,codec_output_valid,codec_output_unpack,codec_error;
    wire [127:0] codec_output;
    wire codec_unpack=state==UNPACK_START;
    wire codec_start=enabled && (state==UNPACK_START || state==ENCODE_START) && (&codec_input_ready);
    wire codec_take=enabled && (state==UNPACK_WAIT || state==ENCODE_WAIT);
    genvar lane;
    generate for(lane=0;lane<4;lane=lane+1) begin : codecs
        wire [31:0] data_in=codec_unpack?{16'd0,cache_q[(half_q*4+lane)*16+:16]}:float_q[lane*32+:32];
        bonsai2_state_f16 codec(.clk(clk),.rst_n(rst_n),.clear(child_clear),
            .input_valid(codec_start),.input_ready(codec_input_ready[lane]),.input_unpack(codec_unpack),.input_data(data_in),
            .output_valid(codec_output_valid[lane]),.output_ready(codec_take),.output_unpack(codec_output_unpack[lane]),
            .output_data(codec_output[lane*32+:32]),.output_error(codec_error[lane]));
    end endgenerate
    wire [63:0] codec_packed={codec_output[111:96],codec_output[79:64],codec_output[47:32],codec_output[15:0]};

    reg memory_state,memory_write;
    reg [1:0] memory_region;
    reg [16:0] memory_offset;
    always @* begin
        memory_state=1;memory_write=0;memory_region=0;memory_offset=0;
        case(state)
            GATES_READ:begin memory_region=gates_region;memory_offset=gates_offset+{10'd0,gate_beta,gate_head[3:2],4'd0};end
            VALUES_READ:begin memory_region=values_region;memory_offset=values_offset+{5'd0,beat_q,4'd0};end
            Q_READ:begin memory_region=q_region;memory_offset=q_offset+{5'd0,beat_q,4'd0};end
            K_READ:begin memory_region=k_region;memory_offset=k_offset+{5'd0,beat_q,4'd0};end
            STATE_READ:begin memory_region=state_region;memory_offset=state_offset+{5'd0,beat_q,4'd0};end
            STATE_WRITE:begin memory_write=1;memory_region=state_region;memory_offset=state_offset+{5'd0,beat_q,4'd0};end
            ATTENTION_WRITE:begin memory_write=1;memory_region=attention_region;memory_offset=attention_offset+{5'd0,beat_q,4'd0};end
            default:memory_state=0;
        endcase
    end
    assign cfg_ready=enabled && state==IDLE;
    assign busy=state!=IDLE;
    assign done_valid=enabled && state==DONE;
    assign mem_req_valid=enabled && memory_state && !mem_wait_q && !tile_failure;
    assign mem_req_control={3'd0,memory_write,memory_region,9'd0,memory_offset,done_tag};
    assign mem_req_data=memory_write?{144'd0,write_q}:272'd0;
    assign mem_rsp_ready=enabled && mem_wait_q && (memory_state || state==DRAIN);
    wire memory_complete=mem_rsp_valid && mem_rsp_ready;
    wire memory_bad=mem_rsp_status!=0 || mem_rsp_tag!=done_tag ||
        (memory_write? |mem_rsp_data : |mem_rsp_data[271:128]);
    wire [31:0] gate_value=mem_rsp_data[gate_head[1:0]*32+:32];
    always @(posedge clk) begin
        if(!rst_n || clear) begin
            state<=IDLE;done_tag<=0;done_status<=OK;decay_q<=0;beta_q<=0;
            q_region<=0;k_region<=0;values_region<=0;state_region<=0;attention_region<=0;
            q_offset<=0;k_offset<=0;values_offset<=0;state_offset<=0;attention_offset<=0;
            gates_region<=0;gates_offset<=0;gate_head<=0;gate_beta<=0;
            values_q<=0;attention_q<=0;cache_q<=0;float_q<=0;write_q<=0;beat_q<=0;output_beat_q<=0;
            half_q<=0;raw_is_k<=0;mem_wait_q<=0;
        end else begin
            if(mem_req_valid && mem_req_ready)mem_wait_q<=1;
            if(memory_complete)mem_wait_q<=0;
            if(tile_failure && state!=DONE && state!=IDLE && state!=DRAIN) begin
                done_status<=tile_done_tag==done_tag?tile_done_status:BAD_FRAME;
                state<=mem_wait_q && !memory_complete?DRAIN:DONE;
            end else if(memory_complete) begin
                if(state==DRAIN)state<=DONE;
                else if(memory_bad)begin done_status<=MEMORY_ERROR;state<=DONE;end
                else case(state)
                    GATES_READ:begin
                        if(!unit_interval(gate_value))begin done_status<=BAD_VALUE;state<=DONE;end
                        else if(!gate_beta)begin decay_q<=gate_value;gate_beta<=1;end
                        else begin beta_q<=gate_value;state<=VALUES_READ;end
                    end
                    VALUES_READ:begin
                        values_q[beat_q[0]*128+:128]<=mem_rsp_data[127:0];
                        if(beat_q==1)begin beat_q<=0;state<=TILE_START;end else beat_q<=1;
                    end
                    Q_READ,K_READ:begin cache_q<=mem_rsp_data[127:0];raw_is_k<=state==K_READ;state<=RAW_SEND;end
                    STATE_READ:begin cache_q<=mem_rsp_data[127:0];half_q<=0;state<=UNPACK_START;end
                    STATE_WRITE:begin
                        if(beat_q==127)begin beat_q<=0;write_q<=attention_q[127:0];state<=ATTENTION_WRITE;end
                        else begin beat_q<=beat_q+1'b1;state<=STAGING_READ;end
                    end
                    ATTENTION_WRITE:begin
                        if(beat_q==1)state<=DONE;else begin beat_q<=1;write_q<=attention_q[255:128];end
                    end
                    default:begin done_status<=MEMORY_ERROR;state<=DONE;end
                endcase
            end else case(state)
                IDLE:if(cfg_valid && cfg_ready)begin
                    done_tag<=cfg_tag;done_status<=descriptor_status;decay_q<=cfg_decay;beta_q<=cfg_beta;
                    q_region<=cfg_q_region;k_region<=cfg_k_region;values_region<=cfg_values_region;state_region<=cfg_state_region;attention_region<=cfg_attention_region;
                    q_offset<=cfg_q_offset;k_offset<=cfg_k_offset;values_offset<=cfg_values_offset;state_offset<=cfg_state_offset;attention_offset<=cfg_attention_offset;
                    gates_region<=cfg_gates_region;gates_offset<=cfg_gates_offset;gate_head<=cfg_gate_head;gate_beta<=0;
                    beat_q<=0;output_beat_q<=0;half_q<=0;mem_wait_q<=0;
                    state<=descriptor_status==OK?(SCRATCH_GATES?GATES_READ:VALUES_READ):DONE;
                end
                TILE_START:if(tile_cfg_ready)state<=Q_READ;
                RAW_SEND:if(tile_input_ready)begin
                    if(beat_q==31)begin beat_q<=0;state<=raw_is_k?STATE_READ:K_READ;end
                    else begin beat_q<=beat_q+1'b1;state<=raw_is_k?K_READ:Q_READ;end
                end
                UNPACK_START:if(codec_start)state<=UNPACK_WAIT;
                UNPACK_WAIT:if(|codec_output_valid)begin
                    if(!(&codec_output_valid) || !(&codec_output_unpack) || |codec_error)begin done_status<=CODEC_ERROR;state<=DONE;end
                    else begin float_q<=codec_output;state<=UNPACK_SEND;end
                end
                UNPACK_SEND:if(tile_input_ready)begin
                    if(!half_q)begin half_q<=1;state<=UNPACK_START;end
                    else if(beat_q==127)begin output_beat_q<=0;state<=TAKE_OUTPUT;end
                    else begin beat_q<=beat_q+1'b1;state<=STATE_READ;end
                end
                TAKE_OUTPUT:if(tile_output_valid)begin
                    if(tile_output_row!=output_beat_q[7:5] || tile_output_beat!=output_beat_q[4:0] || tile_output_last!=(output_beat_q==255))begin done_status<=BAD_FRAME;state<=DONE;end
                    else begin float_q<=tile_output_data;state<=ENCODE_START;end
                end
                ENCODE_START:if(codec_start)state<=ENCODE_WAIT;
                ENCODE_WAIT:if(|codec_output_valid)begin
                    if(!(&codec_output_valid) || |codec_output_unpack || |codec_error)begin done_status<=CODEC_ERROR;state<=DONE;end
                    else begin
                        encoded[output_beat_q[7:1]][output_beat_q[0]*64+:64]<=codec_packed;
                        if(output_beat_q==255)state<=WAIT_TILE;
                        else begin output_beat_q<=output_beat_q+1'b1;state<=TAKE_OUTPUT;end
                    end
                end
                WAIT_TILE:if(tile_done_valid)begin
                    if(tile_done_tag!=done_tag || tile_done_status!=OK)begin done_status<=BAD_FRAME;state<=DONE;end
                    else begin attention_q<=tile_attention;beat_q<=0;state<=STAGING_READ;end
                end
                STAGING_READ:begin write_q<=encoded[beat_q[6:0]];state<=STATE_WRITE;end
                DONE:if(done_ready)state<=IDLE;
                default:begin end
            endcase
        end
    end
endmodule
`default_nettype wire
