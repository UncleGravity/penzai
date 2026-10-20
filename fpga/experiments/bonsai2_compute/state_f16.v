`default_nettype none

// One elastic state-codec lane. Encoding reuses the production RNE converter;
// decoding preserves binary16 subnormals and signed zero (unlike Flash's FTZ
// read path). Packed input/output occupies bits15:0, upper bits must be zero.
// Error records carry zero payload. Nonfinite and encoding overflow are errors.
// This is a codec candidate, not model-wide qualification of F16 state storage.
module bonsai2_state_f16 (
    input wire clk,rst_n,clear,
    input wire input_valid, output wire input_ready,
    input wire input_unpack,
    input wire [31:0] input_data,
    output wire output_valid, input wire output_ready,
    output wire output_unpack,
    output wire [31:0] output_data,
    output wire output_error
);
    wire [15:0] encoded;
    f32_to_f16 encoder(.in(input_data),.out(encoded));
    reg [31:0] decoded;
    reg [7:0] exponent;
    reg [22:0] normalized;
    integer i, leading;
    always @(*) begin
        decoded={input_data[15],31'd0};
        exponent=0; normalized=0; leading=0;
        if(input_data[14:10]!=0) begin
            exponent={3'd0,input_data[14:10]}+8'd112;
            decoded={input_data[15],exponent,input_data[9:0],13'd0};
        end else if(|input_data[9:0]) begin
            for(i=0;i<10;i=i+1) if(input_data[i]) leading=i;
            exponent=8'd103+leading[7:0];
            normalized={13'd0,input_data[9:0]} << (23-leading);
            decoded={input_data[15],exponent,normalized};
        end
    end
    wire bad=input_unpack ? ((|input_data[31:16]) || input_data[14:10]==5'h1f) :
        encoded[14:10]==5'h1f;
    reg valid_q, unpack_q, error_q;
    reg [31:0] data_q;
    wire enabled=rst_n && !clear;
    assign input_ready=enabled && (!valid_q || output_ready);
    assign output_valid=enabled && valid_q;
    assign output_unpack=unpack_q;
    // The error flag is registered with its payload. Mask rejected values at
    // the boundary instead of routing conversion/classification into the wide
    // private payload register's synchronous reset/enable cone.
    assign output_data=error_q?32'd0:data_q;
    assign output_error=error_q;
    always @(posedge clk) begin
        if(!rst_n || clear) begin valid_q<=0;unpack_q<=0;error_q<=0;data_q<=0;end
        else if(input_ready) begin
            valid_q<=input_valid;
            if(input_valid) begin
                unpack_q<=input_unpack;error_q<=bad;
                data_q<=input_unpack?decoded:{16'd0,encoded};
            end
        end
    end
endmodule
`default_nettype wire
