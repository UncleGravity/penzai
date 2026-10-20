`default_nettype none

// Finite raw-F32 vector service: ADD, MUL, SILU, SWIGLU, SIGMOID_MUL.
// One 16-byte beat is committed at a time. Exact in-place views are legal;
// partial destination overlap is rejected before I/O. A fault after earlier
// writes poisons the recipe; clear cancels transport, not committed memory.
module bonsai2_elementwise (
    input wire clk,rst_n,clear,
    input wire cfg_valid,output wire cfg_ready,
    input wire [31:0] cfg_tag,
    input wire [2:0] cfg_op,
    input wire [14:0] cfg_count,
    input wire [1:0] cfg_source_region,cfg_aux_region,cfg_destination_region,
    input wire [16:0] cfg_source_offset,cfg_aux_offset,cfg_destination_offset,
    output wire busy,
    output wire done_valid,input wire done_ready,
    output reg [31:0] done_tag,output reg [7:0] done_status,
    output wire mem_req_valid,input wire mem_req_ready,
    output wire [63:0] mem_req_control,output wire [271:0] mem_req_data,
    input wire mem_rsp_valid,output wire mem_rsp_ready,
    input wire [31:0] mem_rsp_tag,input wire [7:0] mem_rsp_status,input wire [271:0] mem_rsp_data
);
    localparam [2:0] ADD=0,MUL=1,SILU=2,SWIGLU=3,SIGMOID_MUL=4;
    localparam [3:0] IDLE=0,READ_A=1,READ_B=2,START=3,WAIT_ARITH=4,
        SWIGLU_RUN=5,SIGMOID_START=6,SIGMOID_WAIT=7,WRITE=8,DONE=9;
    reg [3:0] state;
    reg [2:0] op_q,scalar_in,scalar_out;
    reg [12:0] beats_q,beat_q;
    reg [1:0] source_region,aux_region,destination_region;
    reg [16:0] source_offset,aux_offset,destination_offset;
    reg [127:0] a_q,b_q,result_q,sigmoid_q;
    reg mem_wait_q;
    wire enabled=rst_n && !clear;
    wire child_clear=clear || state==IDLE || state==DONE;
    wire leaf_reset=rst_n && !child_clear;
    wire uses_aux=cfg_op!=SILU;
    wire [16:0] span={cfg_count,2'b0};
    function automatic fits(input [1:0] r,input [16:0] o,input [16:0] n);
        fits=!r[1] && {1'b0,o}+{1'b0,n}<=(r[0]?18'd65536:18'd98304);
    endfunction
    function automatic partial_overlap(input [1:0] ar,input [16:0] a,input [1:0] br,input [16:0] b,input [16:0] n);
        partial_overlap=ar==br && a!=b && {1'b0,a}<{1'b0,b}+{1'b0,n} && {1'b0,b}<{1'b0,a}+{1'b0,n};
    endfunction
    function automatic bad(input [31:0] x);
        bad=x[30:23]==255 || (x[30:23]==0 && |x[22:0]);
    endfunction
    function automatic bad_beat(input [127:0] x);
        bad_beat=bad(x[31:0]) || bad(x[63:32]) || bad(x[95:64]) || bad(x[127:96]);
    endfunction
    function automatic bad_result(input [127:0] x);
        bad_result=bad_beat(x) || x[30:0]==31'h7f7fffff || x[62:32]==31'h7f7fffff ||
            x[94:64]==31'h7f7fffff || x[126:96]==31'h7f7fffff;
    endfunction
    wire operands_bad=cfg_op>4 || cfg_count==0 || cfg_count>24576 || |cfg_count[1:0] ||
        cfg_source_region[1] || cfg_destination_region[1] ||
        (uses_aux?cfg_aux_region[1]:|{cfg_aux_region,cfg_aux_offset}) ||
        partial_overlap(cfg_source_region,cfg_source_offset,cfg_destination_region,cfg_destination_offset,span) ||
        (uses_aux && partial_overlap(cfg_aux_region,cfg_aux_offset,cfg_destination_region,cfg_destination_offset,span));
    wire alignment_bad=|{cfg_source_offset[3:0],cfg_destination_offset[3:0]} || (uses_aux && |cfg_aux_offset[3:0]);
    wire bounds_bad=!fits(cfg_source_region,cfg_source_offset,span) || !fits(cfg_destination_region,cfg_destination_offset,span) ||
        (uses_aux && !fits(cfg_aux_region,cfg_aux_offset,span));
    wire [7:0] descriptor_status=operands_bad?8'd3:alignment_bad?8'd1:bounds_bad?8'd2:8'd0;

    wire [3:0] add_valid,mul_valid;
    wire [127:0] sums,products;
    genvar lane;
    generate for(lane=0;lane<4;lane=lane+1) begin : arithmetic
        fadd addition(.clk(clk),.rst_n(leaf_reset),.valid_in(enabled && state==START && op_q==ADD),
            .a(a_q[lane*32+:32]),.b(b_q[lane*32+:32]),.valid_out(add_valid[lane]),.out(sums[lane*32+:32]));
        fmul #(.MUL_PIPE(1)) multiply(.clk(clk),.rst_n(leaf_reset),
            .valid_in(enabled && state==START && (op_q==MUL || op_q==SIGMOID_MUL)),
            .a(op_q==SIGMOID_MUL?sigmoid_q[lane*32+:32]:a_q[lane*32+:32]),.b(b_q[lane*32+:32]),
            .valid_out(mul_valid[lane]),.out(products[lane*32+:32]));
    end endgenerate
    wire sw_ready,sw_valid,sw_last;
    wire [31:0] sw_data;
    wire [1:0] sw_status;
    wire sw_input=enabled && state==SWIGLU_RUN && scalar_in<4;
    swiglu #(.RESERVE_DEPTH(8)) silu_leaf(.clk(clk),.rst_n(rst_n),.abort(child_clear),
        .in_valid(sw_input),.in_ready(sw_ready),.in_ready_core(),
        .in_gate(a_q[scalar_in[1:0]*32+:32]),.in_up(op_q==SILU?32'h3f800000:b_q[scalar_in[1:0]*32+:32]),
        .in_last(scalar_in==3),.out_valid(sw_valid),.out_ready(enabled && state==SWIGLU_RUN),
        .out_data(sw_data),.out_last(sw_last),.out_status(sw_status));
    wire sigmoid_ready,sigmoid_valid,sigmoid_error;
    wire [31:0] sigmoid_data;
    bonsai2_nonlinear sigmoid_leaf(.clk(clk),.rst_n(rst_n),.clear(child_clear),
        .input_valid(enabled && state==SIGMOID_START),.input_ready(sigmoid_ready),.input_softplus(1'b0),
        .input_data(a_q[scalar_in[1:0]*32+:32]),.output_valid(sigmoid_valid),
        .output_ready(enabled && state==SIGMOID_WAIT),.output_data(sigmoid_data),.output_error(sigmoid_error));

    wire memory_state=state==READ_A || state==READ_B || state==WRITE;
    wire memory_write=state==WRITE;
    wire [1:0] memory_region=memory_write?destination_region:state==READ_B?aux_region:source_region;
    wire [16:0] memory_offset=(memory_write?destination_offset:state==READ_B?aux_offset:source_offset)+{beat_q,4'd0};
    assign cfg_ready=enabled && state==IDLE;
    assign busy=state!=IDLE;
    assign done_valid=enabled && state==DONE;
    assign mem_req_valid=enabled && memory_state && !mem_wait_q;
    assign mem_req_control={3'd0,memory_write,memory_region,9'd0,memory_offset,done_tag};
    assign mem_req_data=memory_write?{144'd0,result_q}:272'd0;
    assign mem_rsp_ready=enabled && memory_state && mem_wait_q;
    wire memory_complete=mem_rsp_valid && mem_rsp_ready;
    wire memory_bad=mem_rsp_status!=0 || mem_rsp_tag!=done_tag || (memory_write? |mem_rsp_data:|mem_rsp_data[271:128]);
    wire [127:0] arithmetic_result=op_q==ADD?sums:products;
    wire arithmetic_valid=op_q==ADD?(&add_valid):(&mul_valid);
    // Results stay private until validation selects WRITE. Keep classification
    // off the payload clock enables; failed words cannot reach scratch, and
    // every subsequent successful beat replaces the complete result vector.
    always @(posedge clk) begin
        if(!rst_n || clear)result_q<=0;
        else begin
            if(state==WAIT_ARITH && arithmetic_valid)result_q<=arithmetic_result;
            if(state==SWIGLU_RUN && sw_valid)result_q[scalar_out[1:0]*32+:32]<=sw_data;
        end
    end
    always @(posedge clk) begin
        if(!rst_n || clear) begin
            state<=IDLE;op_q<=0;scalar_in<=0;scalar_out<=0;beats_q<=0;beat_q<=0;
            source_region<=0;aux_region<=0;destination_region<=0;source_offset<=0;aux_offset<=0;destination_offset<=0;
            a_q<=0;b_q<=0;sigmoid_q<=0;mem_wait_q<=0;done_tag<=0;done_status<=0;
        end else begin
            if(mem_req_valid && mem_req_ready)mem_wait_q<=1;
            if(memory_complete)mem_wait_q<=0;
            if(memory_complete) begin
                if(memory_bad)begin done_status<=5;state<=DONE;end
                else if(!memory_write && bad_beat(mem_rsp_data[127:0]))begin done_status<=4;state<=DONE;end
                else case(state)
                    READ_A:begin
                        a_q<=mem_rsp_data[127:0];scalar_in<=0;scalar_out<=0;
                        state<=op_q==SILU?SWIGLU_RUN:READ_B;
                    end
                    READ_B:begin
                        b_q<=mem_rsp_data[127:0];
                        state<=op_q==SWIGLU?SWIGLU_RUN:op_q==SIGMOID_MUL?SIGMOID_START:START;
                    end
                    WRITE:begin beat_q<=beat_q+1'b1;state<=beat_q+13'd1==beats_q?DONE:READ_A;end
                    default:begin done_status<=8;state<=DONE;end
                endcase
            end else case(state)
                IDLE:if(cfg_valid && cfg_ready)begin
                    op_q<=cfg_op;beats_q<=cfg_count[14:2];beat_q<=0;
                    source_region<=cfg_source_region;aux_region<=cfg_aux_region;destination_region<=cfg_destination_region;
                    source_offset<=cfg_source_offset;aux_offset<=cfg_aux_offset;destination_offset<=cfg_destination_offset;
                    done_tag<=cfg_tag;done_status<=descriptor_status;state<=descriptor_status==0?READ_A:DONE;
                end
                START:state<=WAIT_ARITH;
                WAIT_ARITH:if(arithmetic_valid)begin
                    if(bad_result(arithmetic_result))begin done_status<=8;state<=DONE;end
                    else state<=WRITE;
                end
                SWIGLU_RUN:begin
                    if(sw_input && sw_ready)scalar_in<=scalar_in+1'b1;
                    if(sw_valid)begin
                        if(|sw_status || bad(sw_data) || sw_data[30:0]==31'h7f7fffff)begin done_status<=8;state<=DONE;end
                        else if(sw_last!=(scalar_out==3))begin done_status<=7;state<=DONE;end
                        else begin
                            scalar_out<=scalar_out+1'b1;
                            if(scalar_out==3)state<=WRITE;
                        end
                    end
                end
                SIGMOID_START:if(sigmoid_ready)state<=SIGMOID_WAIT;
                SIGMOID_WAIT:if(sigmoid_valid)begin
                    if(sigmoid_error || bad(sigmoid_data))begin done_status<=8;state<=DONE;end
                    else begin
                        sigmoid_q[scalar_in[1:0]*32+:32]<=sigmoid_data;scalar_in<=scalar_in+1'b1;
                        state<=scalar_in==3?START:SIGMOID_START;
                    end
                end
                DONE:if(done_ready)state<=IDLE;
                default:begin end
            endcase
        end
    end
endmodule
`default_nettype wire
