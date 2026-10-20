`default_nettype none

// Small shared scalar activation leaf. Mode0 sigmoid; mode1 softplus.
// One operation owns the multiplier/adder and coefficient ROM until retirement.
// Interior: trunc_add(trunc_mul(x, slope), intercept), 1/32 grid on [-16,16).
// Tails: negative -> 0; positive -> 1 (sigmoid) or x (softplus).
// The tails' omitted real-function contribution is <= exp(-16); this is an
// explicit approximation, not bit-identical CPU math. Nonfinite/subnormal
// inputs are rejected. Clear/reset discards the operation and leaf pipelines.
module bonsai2_nonlinear (
    input wire clk,rst_n,clear,
    input wire input_valid, output wire input_ready,
    input wire input_softplus,
    input wire [31:0] input_data,
    output wire output_valid, input wire output_ready,
    output reg [31:0] output_data,
    output reg output_error
);
    localparam [2:0] IDLE=0, LOOKUP=1, MUL_START=2, MUL_WAIT=3,
        ADD_START=4, ADD_WAIT=5, OUTPUT=6, INDEX=7;
    reg [2:0] state;
    reg [31:0] x_q, slope_q, intercept_q, product_q;
    reg softplus_q;
    reg [10:0] address_q;
    (* rom_style="block" *) reg [63:0] coeff_rom [0:2047];
    `include "nonlinear_coeffs.vh"
    function automatic [9:0] segment(input [31:0] x);
        reg [8:0] magnitude;
        reg fraction;
        begin
            magnitude=0;
            fraction=|x[30:0];
            // Interior values use only nine exponents. Fixed slices produce
            // floor(abs(x)*32) and its fractional bit without two variable
            // shifts. Positive indexing is concatenation; negative indexing
            // is the complement plus one only at an exact grid boundary.
            case(x[30:23])
                122: begin magnitude=9'd1; fraction=|x[22:0]; end
                123: begin magnitude={7'd0,1'b1,x[22]}; fraction=|x[21:0]; end
                124: begin magnitude={6'd0,1'b1,x[22:21]}; fraction=|x[20:0]; end
                125: begin magnitude={5'd0,1'b1,x[22:20]}; fraction=|x[19:0]; end
                126: begin magnitude={4'd0,1'b1,x[22:19]}; fraction=|x[18:0]; end
                127: begin magnitude={3'd0,1'b1,x[22:18]}; fraction=|x[17:0]; end
                128: begin magnitude={2'd0,1'b1,x[22:17]}; fraction=|x[16:0]; end
                129: begin magnitude={1'b0,1'b1,x[22:16]}; fraction=|x[15:0]; end
                130: begin magnitude={1'b1,x[22:15]}; fraction=|x[14:0]; end
                default: begin end
            endcase
            segment=x[31] ? {1'b0,~magnitude}+{9'd0,!fraction} : {1'b1,magnitude};
        end
    endfunction
    wire enabled=rst_n && !clear;
    wire leaf_reset=enabled && state!=OUTPUT;
    wire bad_input=input_data[30:23]==255 ||
        (input_data[30:23]==0 && |input_data[22:0]);
    wire tail=input_data[30:0]>=31'h41800000;
    wire mul_valid,add_valid;
    wire [31:0] product,sum;
    fmul #(.MUL_PIPE(1)) multiply(
        .clk(clk),.rst_n(leaf_reset),.valid_in(enabled && state==MUL_START),
        .a(x_q),.b(slope_q),.valid_out(mul_valid),.out(product));
    fadd addition(
        .clk(clk),.rst_n(leaf_reset),.valid_in(enabled && state==ADD_START),
        .a(product_q),.b(intercept_q),.valid_out(add_valid),.out(sum));
    assign input_ready=enabled && state==IDLE;
    assign output_valid=enabled && state==OUTPUT;
    always @(posedge clk) begin
        if(!rst_n || clear) begin
            state<=IDLE; x_q<=0; slope_q<=0; intercept_q<=0; product_q<=0;
            address_q<=0; softplus_q<=0; output_data<=0; output_error<=0;
        end else case(state)
            IDLE: if(input_valid && input_ready) begin
                x_q<=input_data; softplus_q<=input_softplus;
                output_error<=bad_input;
                if(bad_input || tail) begin
                    output_data<=(bad_input || input_data[31]) ? 32'd0 :
                        (input_softplus ? input_data : 32'h3f800000);
                    state<=OUTPUT;
                end else state<=INDEX;
            end
            INDEX: begin address_q<={softplus_q,segment(x_q)}; state<=LOOKUP; end
            LOOKUP: begin
                {slope_q,intercept_q}<=coeff_rom[address_q]; state<=MUL_START;
            end
            MUL_START: state<=MUL_WAIT;
            MUL_WAIT: if(mul_valid) begin product_q<=product; state<=ADD_START; end
            ADD_START: state<=ADD_WAIT;
            ADD_WAIT: if(add_valid) begin output_data<=sum; state<=OUTPUT; end
            OUTPUT: if(output_ready) state<=IDLE;
            default: state<=IDLE;
        endcase
    end
endmodule
`default_nettype wire
