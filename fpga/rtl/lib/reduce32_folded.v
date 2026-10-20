`default_nettype none

// Fixed 32-input F32 reduction with the exact adjacent-pair order of reduce(N=32).
// Four consecutive eight-input groups share one reduce(N=8); their four roots
// then enter a separate reduce(N=4). There are ten fadd leaves, not 31.
//
// One complete input is snapshotted on valid_in && ready_in. The snapshot is
// necessary because the attention dot-part array starts receiving the next head
// on that same edge. Results are ordered pulses, with no output backpressure.
// The measured acceptance interval is 31 clocks, so the fixed 256/8 attention
// stream's minimum interval of 32 clocks leaves one clock of admission slack.
// rst_n flushes private ownership and both trees; canceled work cannot publish.
module reduce32_folded (
    input wire clk,
    input wire rst_n,
    input wire valid_in,
    output wire ready_in,
    input wire [1023:0] in,
    output wire valid_out,
    output wire [31:0] sum
);
    reg busy;
    reg [1023:0] snapshot;
    reg [2:0] issue_count;
    reg [1:0] root_count;
    reg [127:0] roots;
    reg final_launch;
    wire sub_launch = rst_n && busy && issue_count < 4;
    wire [255:0] sub_data = snapshot[issue_count[1:0]*256 +: 256];
    wire sub_valid, final_valid;
    wire [31:0] sub_sum, final_sum;

    reduce #(.N(8)) subtree (
        .clk(clk), .rst_n(rst_n), .valid_in(sub_launch),
        .in(sub_data), .valid_out(sub_valid), .sum(sub_sum));
    reduce #(.N(4)) final_tree (
        .clk(clk), .rst_n(rst_n), .valid_in(final_launch),
        .in(roots), .valid_out(final_valid), .sum(final_sum));

    assign ready_in = rst_n && !busy;
    assign valid_out = rst_n && final_valid;
    assign sum = final_sum;

    // Private payload needs no reset: a complete accepted vector replaces it
    // before busy permits any subtree launch. A capture during reset is inert;
    // ownership and both arithmetic trees still flush below. Keep the reset
    // tree off this wide payload's clock enable.
    always @(posedge clk) begin
        if (valid_in && !busy) snapshot <= in;
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            busy <= 0;
            issue_count <= 0;
            root_count <= 0;
            roots <= 0;
            final_launch <= 0;
        end else begin
            final_launch <= 0;
            if (valid_in && ready_in) begin
                busy <= 1;
                issue_count <= 0;
                root_count <= 0;
            end
            if (sub_launch) issue_count <= issue_count + 1'b1;
            if (sub_valid) begin
                roots[root_count*32 +: 32] <= sub_sum;
                root_count <= root_count + 1'b1;
                if (root_count == 3) final_launch <= 1;
            end
            if (final_valid) busy <= 0;
        end
    end
endmodule
`default_nettype wire
