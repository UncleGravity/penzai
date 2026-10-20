`default_nettype none

// Four ordered F32 dot products, 1..8192 terms. This bounded streaming leaf is
// shared by short causal convolution and the small unquantized gate matrices.
// Each beat contains four independent {activation,weight} pairs. A projection
// producer may repeat one activation across lanes; convolution supplies four
// channels. The arithmetic order is sum=add(sum,mul(x,w)), starting at +0.
// Four reservations bound all accepted-but-unretired terms, including the
// registered input slot. That slot can consume and refill on the same edge;
// operand/framing validation never extends the producer's input mux into the
// reservation counter. Multiplications overlap the ordered adder feedback;
// a four-entry product queue retains their
// order. The next add can consume the just-returned sum without an extra FSM
// round trip. No reassociation or fused multiply-add is used. No partial result
// escapes. Nonfinite/subnormal operands, saturated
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
    localparam [1:0] IDLE=0, RUN=1, DONE=2, PUBLISH=3;
    reg [1:0] state;
    reg [13:0] terms_q,accepted_q,retired_q;
    reg [127:0] sum_q;
    reg [127:0] product_q[0:3];
    reg [1:0] read_q,write_q;
    reg [2:0] count_q,reserved_q;
    reg add_busy_q;
    reg [7:0] input_fault_q;
    reg pending_q,input_last_q;
    reg [127:0] input_data_q,input_weight_q;
    reg arithmetic_fault_q;
    wire enabled=rst_n && !clear;
    wire leaf_reset=enabled && state==RUN;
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
    wire mul_return=&mul_valid;
    wire add_return=&add_valid;
    wire arithmetic_fault=(|mul_valid && (!mul_return || bad_result(products))) ||
        (|add_valid && (!add_return || bad_result(sums)));
    wire input_take=input_valid && input_ready;
    wire frame_bad=input_last_q!=(accepted_q==terms_q);
    wire operand_bad=bad_beat(input_data_q) || bad_beat(input_weight_q);
    wire pending_bad=pending_q && (frame_bad || operand_bad);
    wire multiply_start=enabled && state==RUN && pending_q && !pending_bad &&
        input_fault_q==0 && !arithmetic_fault_q;
    wire add_start=enabled && state==RUN && count_q!=0 &&
        (!add_busy_q || add_return) && !arithmetic_fault_q;
    wire [127:0] add_sum=add_return?sums:sum_q;
    genvar lane;
    generate for(lane=0;lane<4;lane=lane+1) begin : arithmetic
        fmul #(.MUL_PIPE(1)) multiply(
            .clk(clk),.rst_n(leaf_reset),.valid_in(multiply_start),
            .a(input_data_q[lane*32+:32]),.b(input_weight_q[lane*32+:32]),
            .valid_out(mul_valid[lane]),.out(products[lane*32+:32]));
        fadd addition(
            .clk(clk),.rst_n(leaf_reset),.valid_in(add_start),
            .a(add_sum[lane*32+:32]),.b(product_q[read_q][lane*32+:32]),
            .valid_out(add_valid[lane]),.out(sums[lane*32+:32]));
    end endgenerate
    assign cfg_ready=enabled && state==IDLE;
    assign input_ready=enabled && state==RUN && accepted_q<terms_q &&
        reserved_q<4 && !pending_bad && input_fault_q==0 && !arithmetic_fault_q;
    assign busy=state!=IDLE;
    assign done_valid=enabled && state==DONE;
    assign done_result=done_status==0?sum_q:128'd0;
    // Result classification ends at this register, not at every private RAM
    // write enable. One speculative private update is harmless: PUBLISH fences
    // the last return, and an error always produces a zero, tagged result.
    always @(posedge clk) begin
        if(!rst_n || clear)arithmetic_fault_q<=0;
        else arithmetic_fault_q<=(state==RUN || state==PUBLISH) && arithmetic_fault;
    end
    always @(posedge clk) begin
        if(!rst_n || clear) begin
            state<=IDLE;terms_q<=0;accepted_q<=0;retired_q<=0;sum_q<=0;
            read_q<=0;write_q<=0;count_q<=0;reserved_q<=0;add_busy_q<=0;input_fault_q<=0;
            pending_q<=0;input_last_q<=0;
            done_tag<=0;done_status<=0;
        end else case(state)
            IDLE: if(cfg_valid && cfg_ready) begin
                terms_q<=cfg_terms;accepted_q<=0;retired_q<=0;sum_q<=0;done_tag<=cfg_tag;
                read_q<=0;write_q<=0;count_q<=0;reserved_q<=0;add_busy_q<=0;input_fault_q<=0;
                pending_q<=0;input_last_q<=0;
                done_status<=(cfg_terms==0 || cfg_terms>8192)?8'd1:8'd0;
                state<=(cfg_terms==0 || cfg_terms>8192)?DONE:RUN;
            end
            RUN: begin
                if(arithmetic_fault_q)begin done_status<=8;pending_q<=0;state<=DONE;end
                else if(input_fault_q!=0 && reserved_q==0)begin done_status<=input_fault_q;state<=PUBLISH;end
                else begin
                    // Stop admission on malformed input, but let preceding
                    // terms retire first so their arithmetic faults retain
                    // the serial implementation's error precedence.
                    pending_q<=input_take;
                    if(input_take)begin
                        input_data_q<=input_data;input_weight_q<=input_weight;input_last_q<=input_last;
                        accepted_q<=accepted_q+14'd1;
                    end
                    if(pending_bad)input_fault_q<=frame_bad?8'd7:8'd4;
                    // The malformed pending term was reserved on acceptance,
                    // but is never multiplied. It and an older returning add
                    // can release two different reservations on the same edge.
                    case({input_take,add_return,pending_bad})
                        3'b100:reserved_q<=reserved_q+3'd1;
                        3'b001,3'b010:reserved_q<=reserved_q-3'd1;
                        3'b011:reserved_q<=reserved_q-3'd2;
                        default:begin end
                    endcase
                    if(mul_return)begin product_q[write_q]<=products;write_q<=write_q+1'b1;end
                    if(add_start)read_q<=read_q+1'b1;
                    case({mul_return,add_start})
                        2'b10:count_q<=count_q+1'b1;
                        2'b01:count_q<=count_q-1'b1;
                        default:begin end
                    endcase
                    if(add_start)add_busy_q<=1;
                    else if(add_return)add_busy_q<=0;
                    if(add_return)begin
                        sum_q<=sums;retired_q<=retired_q+1'b1;
                        if(retired_q+14'd1==terms_q)state<=PUBLISH;
                    end
                end
            end
            PUBLISH: begin
                if(arithmetic_fault_q)begin done_status<=8;state<=DONE;end
                else if(!pending_q && reserved_q==0 && count_q==0 && !add_busy_q &&
                    !(|mul_valid) && !(|add_valid))state<=DONE;
            end
            DONE: if(done_ready) state<=IDLE;
            default: begin done_status<=8;state<=DONE;end
        endcase
    end
endmodule
`default_nettype wire
