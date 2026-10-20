// fmul - MANT_W-parameterized truncating float multiply.
//
// fp32 (MANT_W=23) and bf16 (MANT_W=7) use the same module with different
// parameters. The exponent stays 8-bit for both formats. The truncating
// (MANT_W+1)^2 mantissa product is forced into a DSP and runs register-to-register.
//
// Latency valid_in -> valid_out: 3 + MUL_PIPE. Format: { sign[1], exp[8], mant[MANT_W] }.
//
// MUL_PIPE adds extra register stage(s) on the mantissa product. At fp32 (MANT_W=23) the
// (24×24)=48-bit product exceeds one DSP48E2 (27×18), so Vivado infers a TWO-DSP cascade;
// at MUL_PIPE=0 both DSPs evaluate combinationally in one cycle. MUL_PIPE=1 lets
// retiming place a register in the cascade, one DSP per cycle, without changing the
// value. Wide-multiply consumers opt in; everything else keeps latency 3.

`default_nettype none

module fmul #(
    parameter integer MANT_W   = 23,              // FMT_FP32_MANT; 7 for bf16
    parameter integer MUL_PIPE = 0                // extra mantissa-product pipeline stages
) (
    input  wire                clk,
    input  wire                rst_n,
    input  wire                valid_in,
    input  wire [MANT_W+8:0]   a,
    input  wire [MANT_W+8:0]   b,
    output reg                 valid_out,
    output reg  [MANT_W+8:0]   out
);
    localparam integer OUT_W = MANT_W + 9;
    localparam integer SIG_W = MANT_W + 1;        // significand incl. hidden 1
    localparam integer PW    = 2 * SIG_W;         // product width

    wire              sa = a[OUT_W-1];
    wire [7:0]        ea = a[OUT_W-2 -: 8];
    wire [MANT_W-1:0] ma = a[MANT_W-1:0];
    wire              sb = b[OUT_W-1];
    wire [7:0]        eb = b[OUT_W-2 -: 8];
    wire [MANT_W-1:0] mb = b[MANT_W-1:0];
    wire        is_zero = (ea == 8'd0) || (eb == 8'd0);
    wire        sr = sa ^ sb;
    wire signed [9:0] er_pre = $signed({2'b00, ea}) + $signed({2'b00, eb}) - 10'sd127;

    // ---- input-register stage: capture decoded operands BEFORE the multiply so the
    // mantissa product runs register-to-register (operands pack into the DSP A/B regs). ----
    reg              valid_i;
    reg              zero_i;
    reg              sign_i;
    reg signed [9:0] exp_pre_i;
    reg [SIG_W-1:0]  mant_a_i, mant_b_i;
    always @(posedge clk) begin
        if (!rst_n) valid_i <= 1'b0;
        else valid_i <= valid_in;
    end
    always @(posedge clk) begin
        zero_i    <= is_zero;
        sign_i    <= sr;
        exp_pre_i <= er_pre;
        mant_a_i  <= {1'b1, ma};
        mant_b_i  <= {1'b1, mb};
    end

    // ---- product stage (DSP) + optional MUL_PIPE cascade-split registers ----
    // index 0 = raw mantissa product; indices 1..MUL_PIPE are extra pipeline registers
    // Vivado retimes into the multi-DSP cascade (fp32 → 2 DSPs). Metadata shifts alongside,
    // so the normalize below is unchanged. MUL_PIPE=0 ≡ the original single product reg.
    (* use_dsp = "yes" *) reg [PW-1:0] prod_sr  [0:MUL_PIPE];
    reg              valid_sr [0:MUL_PIPE];
    reg              zero_sr  [0:MUL_PIPE];
    reg              sign_sr  [0:MUL_PIPE];
    reg signed [9:0] exp_sr   [0:MUL_PIPE];
    integer p;
    always @(posedge clk) begin
        if (!rst_n) begin
            for (p = 0; p <= MUL_PIPE; p = p + 1) valid_sr[p] <= 1'b0;
        end else begin
            valid_sr[0] <= valid_i;
            for (p = 1; p <= MUL_PIPE; p = p + 1) valid_sr[p] <= valid_sr[p-1];
        end
    end
    integer d;
    always @(posedge clk) begin
        prod_sr[0] <= mant_a_i * mant_b_i;
        zero_sr[0] <= zero_i;
        sign_sr[0] <= sign_i;
        exp_sr[0] <= exp_pre_i;
        for (d = 1; d <= MUL_PIPE; d = d + 1) begin
            prod_sr[d] <= prod_sr[d-1];
            zero_sr[d] <= zero_sr[d-1];
            sign_sr[d] <= sign_sr[d-1];
            exp_sr[d] <= exp_sr[d-1];
        end
    end
    // tail of the multiply pipeline feeds the (unchanged) normalize.
    wire [PW-1:0]     prod_s0    = prod_sr[MUL_PIPE];
    wire              valid_s0   = valid_sr[MUL_PIPE];
    wire              zero_s0    = zero_sr[MUL_PIPE];
    wire              sign_s0    = sign_sr[MUL_PIPE];
    wire signed [9:0] exp_pre_s0 = exp_sr[MUL_PIPE];

    // ---- normalize (combinational) ----
    wire renorm_s0 = prod_s0[PW-1];
    wire [MANT_W-1:0] mant_s0 = renorm_s0 ? prod_s0[PW-2 -: MANT_W] : prod_s0[PW-3 -: MANT_W];
    wire signed [9:0] exp_s0 = exp_pre_s0 + (renorm_s0 ? 10'sd1 : 10'sd0);
    wire underflow_s0 = (exp_s0 <= 10'sd0);
    wire overflow_s0  = (exp_s0 >= 10'sd255);
    wire [OUT_W-1:0] out_comb_s0 =
        zero_s0      ? {OUT_W{1'b0}} :
        underflow_s0 ? {sign_s0, {(OUT_W-1){1'b0}}} :
        overflow_s0  ? {sign_s0, 8'hFE, {MANT_W{1'b1}}} :
                       {sign_s0, exp_s0[7:0], mant_s0};

    // Keep the public reset behavior without resetting the private DSP/data
    // pipeline. The marker follows the same number of private register stages.
    reg [MUL_PIPE+1:0] payload_ready;
    always @(posedge clk) begin
        if (!rst_n) payload_ready <= 0;
        else payload_ready <= {payload_ready[MUL_PIPE:0], 1'b1};
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            valid_out <= 1'b0;
            out       <= 0;
        end else begin
            valid_out <= valid_s0;
            out       <= payload_ready[MUL_PIPE+1] ? out_comb_s0 : 0;
        end
    end
endmodule
