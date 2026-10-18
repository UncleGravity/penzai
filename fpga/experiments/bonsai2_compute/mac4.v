`default_nettype none

// Four ordered F32 dot products, 1..8192 terms. This bounded streaming leaf is
// shared by short causal convolution and the small unquantized gate matrices.
// Each beat contains four independent {activation,weight} pairs. A projection
// producer may repeat one activation across lanes; convolution supplies four
// channels. The arithmetic order is sum=add(sum,mul(x,w)), starting at +0.
// One accepted beat owns the four shared fmul/fadd lanes until its accumulation
// completes. No partial result escapes. Nonfinite/subnormal operands, saturated
// intermediate values and early/late input_last fail the entire command.
module bonsai2_mac4 (
    input wire clk,rst_n,clear,
    input wire cfg_valid, output wire cfg_ready,
    input wire [31:0] cfg_tag,
    input wire [13:0] cfg_terms,
    input wire input_valid, output wire input_ready,
    input wire [127:0] input_data,input_weight,
    input wire input_last,
    output wire busy,
    output wire done_valid, input wire done_ready,
    output reg [31:0] done_tag,
    output reg [7:0] done_status,
    output wire [127:0] done_result
);
    localparam [2:0] IDLE=0, INPUT=1, MUL_START=2, MUL_WAIT=3,
        ADD_START=4, ADD_WAIT=5, DONE=6;
    reg [2:0] state;
    reg [13:0] terms_q,index_q;
    reg [127:0] data_q,weight_q,product_q,sum_q;
    wire enabled=rst_n && !clear;
    wire leaf_reset=enabled && state!=DONE;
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
    wire [3:0] mul_valid,add_valid;
    wire [127:0] products,sums;
    genvar lane;
    generate for(lane=0;lane<4;lane=lane+1) begin : arithmetic
        fmul #(.MUL_PIPE(1)) multiply(
            .clk(clk),.rst_n(leaf_reset),.valid_in(enabled && state==MUL_START),
            .a(data_q[lane*32+:32]),.b(weight_q[lane*32+:32]),
            .valid_out(mul_valid[lane]),.out(products[lane*32+:32]));
        fadd addition(
            .clk(clk),.rst_n(leaf_reset),.valid_in(enabled && state==ADD_START),
            .a(sum_q[lane*32+:32]),.b(product_q[lane*32+:32]),
            .valid_out(add_valid[lane]),.out(sums[lane*32+:32]));
    end endgenerate
    assign cfg_ready=enabled && state==IDLE;
    assign input_ready=enabled && state==INPUT;
    assign busy=state!=IDLE;
    assign done_valid=enabled && state==DONE;
    assign done_result=done_status==0?sum_q:128'd0;
    always @(posedge clk) begin
        if(!rst_n || clear) begin
            state<=IDLE;terms_q<=0;index_q<=0;data_q<=0;weight_q<=0;product_q<=0;sum_q<=0;
            done_tag<=0;done_status<=0;
        end else case(state)
            IDLE: if(cfg_valid && cfg_ready) begin
                terms_q<=cfg_terms;index_q<=0;sum_q<=0;done_tag<=cfg_tag;
                done_status<=(cfg_terms==0 || cfg_terms>8192)?8'd1:8'd0;
                state<=(cfg_terms==0 || cfg_terms>8192)?DONE:INPUT;
            end
            INPUT: if(input_valid && input_ready) begin
                if(input_last!=(index_q+14'd1==terms_q)) begin done_status<=7;state<=DONE;end
                else if(bad_beat(input_data) || bad_beat(input_weight)) begin done_status<=4;state<=DONE;end
                else begin data_q<=input_data;weight_q<=input_weight;state<=MUL_START;end
            end
            MUL_START: state<=MUL_WAIT;
            MUL_WAIT: if(&mul_valid) begin
                if(bad_result(products)) begin done_status<=8;state<=DONE;end
                else begin product_q<=products;state<=ADD_START;end
            end
            ADD_START: state<=ADD_WAIT;
            ADD_WAIT: if(&add_valid) begin
                if(bad_result(sums)) begin done_status<=8;state<=DONE;end
                else begin
                    sum_q<=sums;index_q<=index_q+1'b1;
                    state<=index_q+14'd1==terms_q?DONE:INPUT;
                end
            end
            DONE: if(done_ready) state<=IDLE;
            default: begin done_status<=8;state<=DONE;end
        endcase
    end
endmodule
`default_nettype wire
