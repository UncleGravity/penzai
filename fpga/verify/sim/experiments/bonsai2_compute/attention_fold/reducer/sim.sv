`default_nettype none
// Observation ports belong to this verification wrapper, not the reducer ABI.
module sim (
    input wire clk,rst_n,clear,input_valid,
    input wire [1023:0] input_data,
    output wire input_ready,reference_valid,output_valid,
    output wire [31:0] reference_data,output_data,
    output wire probe_sub_issue,output wire [1:0] probe_sub_index,
    output wire [255:0] probe_sub_data,
    output wire probe_final_issue,output wire [127:0] probe_final_data,
    output wire reference_roots_valid,output wire [127:0] reference_roots
);
    wire enabled=rst_n && !clear;
    reduce #(.N(32)) reference(.clk(clk),.rst_n(enabled),
        .valid_in(input_valid && input_ready),.in(input_data),
        .valid_out(reference_valid),.sum(reference_data));
    reduce32_folded candidate(.clk(clk),.rst_n(enabled),.valid_in(input_valid),
        .ready_in(input_ready),.in(input_data),.valid_out(output_valid),.sum(output_data));
    assign probe_sub_issue=candidate.sub_launch;
    assign probe_sub_index=candidate.issue_count[1:0];
    assign probe_sub_data=candidate.sub_data;
    assign probe_final_issue=enabled && candidate.final_launch;
    assign probe_final_data=candidate.roots;
    assign reference_roots_valid=reference.nval[3][0];
    genvar i;
    generate for(i=0;i<4;i=i+1)begin
        assign reference_roots[i*32+:32]=reference.node[3][i];
    end endgenerate
endmodule
`default_nettype wire
