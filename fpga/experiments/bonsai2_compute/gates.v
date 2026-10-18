`default_nettype none

// Per-head recurrent gates: decay=exp(a*softplus(alpha+bias)), beta=sigmoid(beta).
// a must be nonpositive. One accepted head owns the shared nonlinear service
// and production exp pipeline until both results retire together. The caller
// supplies real raw F32 gate projections; no weights or state live in this leaf.
// Approximation and input restrictions follow nonlinear/fmul/fadd/exp. A fault
// publishes one zero error record, never a partial pair. Clear cancels all work.
module bonsai2_gates (
    input wire clk,rst_n,clear,
    input wire input_valid, output wire input_ready,
    input wire [31:0] input_alpha,input_beta,input_bias,input_a,
    output wire output_valid, input wire output_ready,
    output reg [31:0] output_decay,output_beta,
    output reg output_error
);
    localparam [3:0] IDLE=0, ADD_START=1, ADD_WAIT=2, SOFT_START=3,
        SOFT_WAIT=4, MUL_START=5, MUL_WAIT=6, EXP_START=7, EXP_WAIT=8,
        BETA_START=9, BETA_WAIT=10, OUTPUT=11;
    reg [3:0] state;
    reg [31:0] alpha_q,beta_q,bias_q,a_q,x_q,soft_q,log_decay_q;
    wire enabled=rst_n && !clear;
    wire leaf_reset=enabled && state!=OUTPUT;
    function automatic bad(input [31:0] x);
        bad=x[30:23]==255 || (x[30:23]==0 && |x[22:0]);
    endfunction
    function automatic saturated(input [31:0] x);
        saturated=bad(x) || x[30:0]==31'h7f7fffff;
    endfunction
    wire bad_input=bad(input_alpha) || bad(input_beta) || bad(input_bias) || bad(input_a) ||
        (!input_a[31] && |input_a[30:0]);
    wire add_valid,mul_valid,exp_valid;
    wire [31:0] sum,product,decay;
    fadd addition(.clk(clk),.rst_n(leaf_reset),.valid_in(enabled && state==ADD_START),
        .a(alpha_q),.b(bias_q),.valid_out(add_valid),.out(sum));
    fmul #(.MUL_PIPE(1)) multiply(.clk(clk),.rst_n(leaf_reset),.valid_in(enabled && state==MUL_START),
        .a(a_q),.b(soft_q),.valid_out(mul_valid),.out(product));
    exp exponential(.clk(clk),.rst_n(leaf_reset),.valid_in(enabled && state==EXP_START),
        .x(log_decay_q),.valid_out(exp_valid),.y(decay));
    wire nonlinear_ready,nonlinear_valid,nonlinear_error;
    wire [31:0] nonlinear_data;
    bonsai2_nonlinear nonlinear(
        .clk(clk),.rst_n(leaf_reset),.clear(1'b0),
        .input_valid(enabled && (state==SOFT_START || state==BETA_START)),.input_ready(nonlinear_ready),
        .input_softplus(state==SOFT_START),.input_data(state==SOFT_START?x_q:beta_q),
        .output_valid(nonlinear_valid),.output_ready(enabled && (state==SOFT_WAIT || state==BETA_WAIT)),
        .output_data(nonlinear_data),.output_error(nonlinear_error));
    assign input_ready=enabled && state==IDLE;
    assign output_valid=enabled && state==OUTPUT;
    task automatic fail;
        begin output_error<=1;output_decay<=0;output_beta<=0;state<=OUTPUT;end
    endtask
    always @(posedge clk) begin
        if(!rst_n || clear) begin
            state<=IDLE;alpha_q<=0;beta_q<=0;bias_q<=0;a_q<=0;x_q<=0;soft_q<=0;log_decay_q<=0;
            output_decay<=0;output_beta<=0;output_error<=0;
        end else case(state)
            IDLE: if(input_valid && input_ready) begin
                alpha_q<=input_alpha;beta_q<=input_beta;bias_q<=input_bias;a_q<=input_a;
                output_decay<=0;output_beta<=0;output_error<=0;
                if(bad_input) fail();else state<=ADD_START;
            end
            ADD_START: state<=ADD_WAIT;
            ADD_WAIT: if(add_valid) begin
                if(saturated(sum)) fail();else begin x_q<=sum;state<=SOFT_START;end
            end
            SOFT_START: if(nonlinear_ready) state<=SOFT_WAIT;
            SOFT_WAIT: if(nonlinear_valid) begin
                if(nonlinear_error || nonlinear_data[31] || saturated(nonlinear_data)) fail();
                else begin soft_q<=nonlinear_data;state<=MUL_START;end
            end
            MUL_START: state<=MUL_WAIT;
            MUL_WAIT: if(mul_valid) begin
                if(saturated(product) || (!product[31] && |product[30:0])) fail();
                else begin log_decay_q<=product;state<=EXP_START;end
            end
            EXP_START: state<=EXP_WAIT;
            EXP_WAIT: if(exp_valid) begin
                if(bad(decay) || decay[31] || decay>32'h3f800000) fail();
                else begin output_decay<=decay;state<=BETA_START;end
            end
            BETA_START: if(nonlinear_ready) state<=BETA_WAIT;
            BETA_WAIT: if(nonlinear_valid) begin
                if(nonlinear_error || nonlinear_data[31] || nonlinear_data>32'h3f800000) fail();
                else begin output_beta<=nonlinear_data;state<=OUTPUT;end
            end
            OUTPUT: if(output_ready) state<=IDLE;
            default: fail();
        endcase
    end
endmodule
`default_nettype wire
