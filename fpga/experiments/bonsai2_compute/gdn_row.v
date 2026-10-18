`default_nettype none

// Experimental one-token, one-value-row GDN kernel, always 128 keys.
// cfg captures scalar operands; then exactly 128 state/Q/K triples are accepted
// in key order, with input_last on key127 only. No external state is changed
// until every arithmetic operation has succeeded. Output rows are held under
// backpressure; completion follows the final output handshake. Clear/reset
// cancels outstanding work and resets both arithmetic pipelines; previously
// accepted output words cannot be rolled back by this row-local service.
//
// Operation ordering matches arithmetic::recurrentRow. Existing fmul/fadd
// semantics are intentionally retained: truncated mantissas and flushed tiny
// results, NOT CPU round-to-nearest arithmetic. Nonfinite/subnormal inputs and
// saturated-max intermediates are rejected (the latter conservatively includes
// exact +/-max-F32). Decay/beta must be in [0,1], scale positive. State packing
// and its per-token rounding belong AFTER the F32 output boundary, elsewhere.
// One shared multiplier/adder and 3x128 F32 words; no full-state shadow.
module bonsai2_gdn_row (
    input wire clk, rst_n, clear,
    input wire cfg_valid, output wire cfg_ready,
    input wire [31:0] cfg_tag, cfg_value, cfg_decay, cfg_beta, cfg_scale,
    output wire busy,
    input wire input_valid, output wire input_ready,
    input wire [31:0] input_state, input_q, input_k,
    input wire input_last,
    output wire output_valid, input wire output_ready,
    output wire [6:0] output_key,
    output wire [31:0] output_state,
    output wire output_last,
    output wire done_valid, input wire done_ready,
    output reg [31:0] done_tag, done_attention,
    output reg [7:0] done_status
);
    localparam [3:0] IDLE=0, LOAD=1, READ_ROW=2, MUL_ISSUE=3,
        MUL_WAIT=4, ADD_ISSUE=5, ADD_WAIT=6, EMIT_READ=7, EMIT=8, DONE=9;
    localparam [3:0] DECAY=0, PREDICT=1, PREDICT_ADD=2, DELTA_SUB=3,
        DELTA_MUL=4, UPDATE_MUL=5, UPDATE_ADD=6, ANSWER_MUL=7,
        ANSWER_ADD=8, SCALE=9;
    localparam [7:0] OK=0, BAD_VALUE=4, BAD_FRAME=7, ARITHMETIC_ERROR=8;
    reg [3:0] state, phase;
    reg [6:0] key;
    reg [31:0] value_q, decay_q, beta_q, scale_q;
    reg [31:0] row_q, q_q, k_q, prediction, delta, answer;
    reg [31:0] mul_a, mul_b, add_a, add_b, emit_q;
    (* ram_style="distributed" *) reg [31:0] rows [0:127];
    (* ram_style="distributed" *) reg [31:0] queries [0:127];
    (* ram_style="distributed" *) reg [31:0] keys [0:127];
    wire enabled=rst_n && !clear;
    wire mul_valid, add_valid;
    wire [31:0] product, sum;
    // No command may carry stale arithmetic across clear or a completed fault.
    wire leaf_reset=enabled && state!=DONE;
    fmul #(.MUL_PIPE(1)) multiply (
        .clk(clk),.rst_n(leaf_reset),.valid_in(enabled && state==MUL_ISSUE),
        .a(mul_a),.b(mul_b),.valid_out(mul_valid),.out(product));
    fadd addition (
        .clk(clk),.rst_n(leaf_reset),.valid_in(enabled && state==ADD_ISSUE),
        .a(add_a),.b(add_b),.valid_out(add_valid),.out(sum));
    function automatic bad_float(input [31:0] x);
        bad_float=x[30:23]==8'hff || (x[30:23]==0 && |x[22:0]);
    endfunction
    function automatic bad_result(input [31:0] x);
        bad_result=bad_float(x) || x[30:0]==31'h7f7fffff;
    endfunction
    function automatic unit_interval(input [31:0] x);
        unit_interval=!bad_float(x) && (!x[31] || x[30:0]==0) && x[30:0]<=31'h3f800000;
    endfunction
    wire bad_config=bad_float(cfg_value) || !unit_interval(cfg_decay) ||
        !unit_interval(cfg_beta) || bad_float(cfg_scale) || cfg_scale[31] || cfg_scale[30:0]==0;
    assign cfg_ready=enabled && state==IDLE;
    assign busy=state!=IDLE;
    assign input_ready=enabled && state==LOAD;
    assign output_valid=enabled && state==EMIT;
    assign output_key=key;
    assign output_state=emit_q;
    assign output_last=key==127;
    assign done_valid=enabled && state==DONE;

    always @(posedge clk) begin
        if(!rst_n || clear) begin
            state<=IDLE; phase<=DECAY; key<=0;
            value_q<=0; decay_q<=0; beta_q<=0; scale_q<=0;
            row_q<=0; q_q<=0; k_q<=0; prediction<=0; delta<=0; answer<=0;
            mul_a<=0; mul_b<=0; add_a<=0; add_b<=0; emit_q<=0;
            done_tag<=0; done_attention<=0; done_status<=OK;
        end else case(state)
            IDLE: if(cfg_valid && cfg_ready) begin
                done_tag<=cfg_tag; done_attention<=0;
                done_status<=bad_config?BAD_VALUE:OK;
                value_q<=cfg_value; decay_q<=cfg_decay; beta_q<=cfg_beta; scale_q<=cfg_scale;
                key<=0; phase<=DECAY; prediction<=0; delta<=0; answer<=0;
                state<=bad_config?DONE:LOAD;
            end
            LOAD: if(input_valid && input_ready) begin
                if(input_last!=(key==127)) begin done_status<=BAD_FRAME; state<=DONE; end
                else if(bad_float(input_state) || bad_float(input_q) || bad_float(input_k)) begin
                    done_status<=BAD_VALUE; state<=DONE;
                end else begin
                    rows[key]<=input_state; queries[key]<=input_q; keys[key]<=input_k;
                    if(key==127) begin key<=0; state<=READ_ROW; end
                    else key<=key+1'b1;
                end
            end
            READ_ROW: begin
                row_q<=rows[key]; q_q<=queries[key]; k_q<=keys[key];
                // These are synchronous reads; launch uses captured operands.
                if(phase==DECAY) begin mul_a<=rows[key]; mul_b<=decay_q; end
                else begin mul_a<=delta; mul_b<=keys[key]; end
                state<=MUL_ISSUE;
            end
            MUL_ISSUE: state<=MUL_WAIT;
            MUL_WAIT: if(mul_valid) begin
                if(bad_result(product)) begin done_status<=ARITHMETIC_ERROR; state<=DONE; end
                else case(phase)
                    DECAY: begin
                        rows[key]<=product; row_q<=product;
                        mul_a<=product; mul_b<=k_q; phase<=PREDICT; state<=MUL_ISSUE;
                    end
                    PREDICT: begin
                        add_a<=prediction; add_b<=product; phase<=PREDICT_ADD; state<=ADD_ISSUE;
                    end
                    DELTA_MUL: begin
                        delta<=product; key<=0; phase<=UPDATE_MUL; state<=READ_ROW;
                    end
                    UPDATE_MUL: begin
                        add_a<=row_q; add_b<=product; phase<=UPDATE_ADD; state<=ADD_ISSUE;
                    end
                    ANSWER_MUL: begin
                        add_a<=answer; add_b<=product; phase<=ANSWER_ADD; state<=ADD_ISSUE;
                    end
                    SCALE: begin done_attention<=product; key<=0; state<=EMIT_READ; end
                    default: begin done_status<=ARITHMETIC_ERROR; state<=DONE; end
                endcase
            end
            ADD_ISSUE: state<=ADD_WAIT;
            ADD_WAIT: if(add_valid) begin
                if(bad_result(sum)) begin done_status<=ARITHMETIC_ERROR; state<=DONE; end
                else case(phase)
                    PREDICT_ADD: begin
                        prediction<=sum;
                        if(key==127) begin
                            add_a<=value_q; add_b<={~sum[31],sum[30:0]};
                            phase<=DELTA_SUB; state<=ADD_ISSUE;
                        end else begin key<=key+1'b1; phase<=DECAY; state<=READ_ROW; end
                    end
                    DELTA_SUB: begin
                        mul_a<=sum; mul_b<=beta_q; phase<=DELTA_MUL; state<=MUL_ISSUE;
                    end
                    UPDATE_ADD: begin
                        rows[key]<=sum; mul_a<=sum; mul_b<=q_q;
                        phase<=ANSWER_MUL; state<=MUL_ISSUE;
                    end
                    ANSWER_ADD: begin
                        answer<=sum;
                        if(key==127) begin
                            mul_a<=sum; mul_b<=scale_q; phase<=SCALE; state<=MUL_ISSUE;
                        end else begin key<=key+1'b1; phase<=UPDATE_MUL; state<=READ_ROW; end
                    end
                    default: begin done_status<=ARITHMETIC_ERROR; state<=DONE; end
                endcase
            end
            EMIT_READ: begin emit_q<=rows[key]; state<=EMIT; end
            EMIT: if(output_ready) begin
                if(key==127) state<=DONE;
                else begin key<=key+1'b1; state<=EMIT_READ; end
            end
            DONE: if(done_ready) state<=IDLE;
            default: begin done_status<=ARITHMETIC_ERROR; state<=DONE; end
        endcase
    end
endmodule

`default_nettype wire
