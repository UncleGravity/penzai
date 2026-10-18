`default_nettype none

// Experimental normalization over 1..8 token-major F32 rows in raw scratch.
// Legacy D=2048 RMSNorm; EXTENDED_NORM admits D=128/256/2048 RMS or L2.
// L2 ignores gamma and interprets epsilon as the squared norm floor, giving
// x / sqrt(max(sum(x*x), epsilon)). RMS keeps its existing epsilon convention.
// The existing reducer consumes lane 0; a one-beat cache converts consecutive
// F32 coordinates into that lane without transposing a complete activation.
// Apply uses (x * inverse_rms) * gamma, matching the model's operation order.
// The reused reducer and multipliers are approximate/truncating, not IEEE CPU
// equivalents. Subnormal and nonfinite inputs/gamma are rejected explicitly.
// One scratch command is outstanding. Source=destination exactly is allowed;
// partial overlap and any destination/gamma overlap are rejected before I/O.
// Runtime errors can leave partial output. Clear/reset must also reset the
// attached scratch adapter and arenas' pending responses; RAM is not erased.
module bonsai2_norm #(
    parameter EXTENDED_NORM = 0
) (
    input wire clk,
    input wire rst_n,
    input wire clear,
    input wire cfg_valid,
    output wire cfg_ready,
    input wire [31:0] cfg_tag,
    input wire [3:0] cfg_tokens,
    input wire [15:0] cfg_columns,
    input wire cfg_l2,
    input wire [31:0] cfg_epsilon,
    input wire [1:0] cfg_source_region,
    input wire [16:0] cfg_source_offset,
    input wire [1:0] cfg_destination_region,
    input wire [16:0] cfg_destination_offset,
    input wire [1:0] cfg_gamma_region,
    input wire [16:0] cfg_gamma_offset,
    output wire busy,
    output wire done_valid,
    input wire done_ready,
    output reg [31:0] done_tag,
    output reg [7:0] done_status,
    output wire mem_req_valid,
    input wire mem_req_ready,
    output wire [63:0] mem_req_control,
    output wire [271:0] mem_req_data,
    input wire mem_rsp_valid,
    output wire mem_rsp_ready,
    input wire [31:0] mem_rsp_tag,
    input wire [7:0] mem_rsp_status,
    input wire [271:0] mem_rsp_data
);
    localparam [3:0] IDLE=0, REDUCE_START=1, REDUCE_WAIT=2,
        REDUCE_READ=3, REDUCE_SEND=4, APPLY_READ=5, GAMMA_READ=6,
        MUL_LAUNCH=7, MUL_WAIT=8, APPLY_WRITE=9, DONE=10;
    localparam [7:0] OK=0, BAD_ALIGNMENT=1, OUT_OF_BOUNDS=2,
        BAD_OPERANDS=3, BAD_VALUE=4, MEMORY_ERROR=5, REDUCE_ERROR=6;
    reg [3:0] state;
    reg [3:0] tokens_q;
    reg [12:0] columns_q;
    reg [9:0] beats_q;
    reg [16:0] token_offset_q,row_bytes_q;
    reg l2_q;
    reg [2:0] token_q;
    reg [31:0] epsilon_q, inverse_q;
    reg [1:0] source_region_q,destination_region_q,gamma_region_q;
    reg [16:0] source_offset_q,destination_offset_q,gamma_offset_q;
    reg [8:0] apply_beat_q,cache_beat_q;
    reg cache_valid_q,mem_wait_q;
    reg [1:0] scalar_lane_q;
    reg [31:0] scalar_q;
    reg [127:0] cache_q,source_q,gamma_q,result_q;
    wire enabled=rst_n && !clear;

    function automatic span_valid(input [1:0] region,input [16:0] offset,input [21:0] count);
        span_valid=!region[1] && ({6'b0,offset}+{1'b0,count} <=
            (region[0]?23'd65536:23'd98304));
    endfunction
    function automatic overlap(input [1:0] ar,input [16:0] a,input [21:0] an,
        input [1:0] br,input [16:0] b,input [21:0] bn);
        overlap=ar==br && {6'b0,a} < {6'b0,b}+{1'b0,bn} &&
            {6'b0,b} < {6'b0,a}+{1'b0,an};
    endfunction
    function automatic bad_float(input [31:0] x);
        bad_float=x[30:23]==8'hff || (x[30:23]==0 && |x[22:0]);
    endfunction
    function automatic bad_beat(input [127:0] x);
        bad_beat=bad_float(x[31:0]) || bad_float(x[63:32]) ||
            bad_float(x[95:64]) || bad_float(x[127:96]);
    endfunction
    wire [15:0] columns=EXTENDED_NORM?cfg_columns:16'd2048;
    wire l2=EXTENDED_NORM && cfg_l2;
    wire [21:0] gamma_bytes={4'd0,columns,2'b0};
    wire [21:0] descriptor_bytes={18'd0,cfg_tokens}*gamma_bytes;
    wire descriptor_bad_operands=cfg_tokens==0 || cfg_tokens>8 ||
        (columns!=128 && columns!=256 && columns!=2048) ||
        cfg_source_region[1] || cfg_destination_region[1] || (!l2 && cfg_gamma_region[1]) ||
        cfg_epsilon[31] || cfg_epsilon[30:23]==0 || cfg_epsilon[30:23]==8'hff ||
        (overlap(cfg_source_region,cfg_source_offset,descriptor_bytes,
            cfg_destination_region,cfg_destination_offset,descriptor_bytes) &&
            cfg_source_offset!=cfg_destination_offset) ||
        (!l2 && overlap(cfg_gamma_region,cfg_gamma_offset,gamma_bytes,
            cfg_destination_region,cfg_destination_offset,descriptor_bytes));
    wire descriptor_bad_alignment=(|{cfg_source_offset[3:0],cfg_destination_offset[3:0]}) ||
        (!l2 && |cfg_gamma_offset[3:0]);
    wire descriptor_bad_bounds=!span_valid(cfg_source_region,cfg_source_offset,descriptor_bytes) ||
        !span_valid(cfg_destination_region,cfg_destination_offset,descriptor_bytes) ||
        (!l2 && !span_valid(cfg_gamma_region,cfg_gamma_offset,gamma_bytes));
    wire [7:0] descriptor_status=descriptor_bad_operands?BAD_OPERANDS:
        descriptor_bad_alignment?BAD_ALIGNMENT:descriptor_bad_bounds?OUT_OF_BOUNDS:OK;

    wire reduce_cfg_ready,reduce_req_valid,reduce_rsp_ready,reduce_result_valid,reduce_error;
    wire [11:0] reduce_addr;
    wire [127:0] reduce_inverse;
    wire reduce_req_ready=enabled && state==REDUCE_WAIT;
    rms_reduce4 #(.EXTENDED_NORM(EXTENDED_NORM)) reducer (
        // The wrapper owns the sole scalar response and can discard it after
        // a completed scratch error. Reset the private reducer on completion;
        // its abort/drain interface would otherwise wait for that discarded
        // scalar response indefinitely. Clear also resets the external port.
        .clk(clk),.rst_n(enabled && state!=DONE),.cfg_valid(enabled && state==REDUCE_START),
        .cfg_ready(reduce_cfg_ready),.cfg_rows(columns_q),.cfg_lane_mask(4'b0001),
        .cfg_epsilon(epsilon_q),.cfg_l2(l2_q),.abort_run(1'b0),.busy(),
        .src_req_valid(reduce_req_valid),.src_req_ready(reduce_req_ready),.src_req_addr(reduce_addr),
        .src_rsp_valid(enabled && state==REDUCE_SEND),.src_rsp_ready(reduce_rsp_ready),
        .src_rsp_data({96'b0,scalar_q}),.src_rsp_error(1'b0),
        .result_valid(reduce_result_valid),.result_ready(enabled && state==REDUCE_WAIT),
        .result_error(reduce_error),.result_status(),.result_inv_rms(reduce_inverse)
    );

    wire [127:0] product_first,product_final;
    wire [3:0] first_valid,final_valid;
    genvar lane;
    generate for(lane=0;lane<4;lane=lane+1) begin: multiply
        fmul first (.clk(clk),.rst_n(enabled),.valid_in(state==MUL_LAUNCH && enabled),
            .a(source_q[lane*32+:32]),.b(inverse_q),
            .valid_out(first_valid[lane]),.out(product_first[lane*32+:32]));
        fmul second (.clk(clk),.rst_n(enabled),.valid_in(first_valid[lane]),
            .a(product_first[lane*32+:32]),.b(gamma_q[lane*32+:32]),
            .valid_out(final_valid[lane]),.out(product_final[lane*32+:32]));
    end endgenerate

    reg memory_state,memory_write;
    reg [1:0] memory_region;
    reg [16:0] memory_offset;
    always @* begin
        memory_state=1;
        memory_write=0;
        memory_region=source_region_q;
        memory_offset=source_offset_q+token_offset_q+{4'b0,apply_beat_q,4'b0};
        case(state)
            REDUCE_READ: memory_offset=source_offset_q+token_offset_q+{4'b0,cache_beat_q,4'b0};
            APPLY_READ: begin end
            GAMMA_READ: begin memory_region=gamma_region_q; memory_offset=gamma_offset_q+{4'b0,apply_beat_q,4'b0}; end
            APPLY_WRITE: begin
                memory_write=1; memory_region=destination_region_q;
                memory_offset=destination_offset_q+token_offset_q+{4'b0,apply_beat_q,4'b0};
            end
            default: memory_state=0;
        endcase
    end
    assign cfg_ready=enabled && state==IDLE;
    assign busy=state!=IDLE;
    assign done_valid=enabled && state==DONE;
    assign mem_req_valid=enabled && memory_state && !mem_wait_q;
    assign mem_req_control={3'b0,memory_write,memory_region,9'b0,memory_offset,done_tag};
    assign mem_req_data=memory_write?{144'b0,result_q}:272'b0;
    assign mem_rsp_ready=enabled && memory_state && mem_wait_q;
    wire memory_complete=mem_rsp_valid && mem_rsp_ready;
    wire memory_bad=mem_rsp_status!=0 || mem_rsp_tag!=done_tag ||
        (memory_write ? |mem_rsp_data : |mem_rsp_data[271:128]);

    always @(posedge clk) begin
        if(!rst_n || clear) begin
            state<=IDLE; tokens_q<=0; token_q<=0; epsilon_q<=0; inverse_q<=0;
            columns_q<=0;beats_q<=0;token_offset_q<=0;row_bytes_q<=0;l2_q<=0;
            source_region_q<=0; destination_region_q<=0; gamma_region_q<=0;
            source_offset_q<=0; destination_offset_q<=0; gamma_offset_q<=0;
            apply_beat_q<=0; cache_beat_q<=0; cache_valid_q<=0; mem_wait_q<=0;
            scalar_lane_q<=0; scalar_q<=0; cache_q<=0; source_q<=0; gamma_q<=0; result_q<=0;
            done_tag<=0; done_status<=OK;
        end else begin
            if(mem_req_valid && mem_req_ready) mem_wait_q<=1;
            if(memory_complete) begin
                mem_wait_q<=0;
                if(memory_bad) begin state<=DONE; done_status<=MEMORY_ERROR; end
                else case(state)
                    REDUCE_READ: begin
                        cache_q<=mem_rsp_data[127:0]; cache_valid_q<=1;
                        scalar_q<=mem_rsp_data[scalar_lane_q*32+:32]; state<=REDUCE_SEND;
                    end
                    APPLY_READ: begin
                        source_q<=mem_rsp_data[127:0];
                        if(bad_beat(mem_rsp_data[127:0])) begin state<=DONE; done_status<=BAD_VALUE; end
                        else if(l2_q) begin gamma_q<={4{32'h3f800000}};state<=MUL_LAUNCH;end
                        else state<=GAMMA_READ;
                    end
                    GAMMA_READ: begin
                        gamma_q<=mem_rsp_data[127:0];
                        if(bad_beat(mem_rsp_data[127:0])) begin state<=DONE; done_status<=BAD_VALUE; end
                        else state<=MUL_LAUNCH;
                    end
                    APPLY_WRITE: begin
                        if({1'b0,apply_beat_q}+10'd1!=beats_q) begin apply_beat_q<=apply_beat_q+1'b1; state<=APPLY_READ; end
                        else if({1'b0,token_q}+4'd1<tokens_q) begin
                            token_q<=token_q+1'b1;token_offset_q<=token_offset_q+row_bytes_q;
                            cache_valid_q<=0; state<=REDUCE_START;
                        end else state<=DONE;
                    end
                    default: begin state<=DONE; done_status<=MEMORY_ERROR; end
                endcase
            end else case(state)
                IDLE: if(cfg_valid) begin
                    done_tag<=cfg_tag; done_status<=descriptor_status;
                    tokens_q<=cfg_tokens; token_q<=0; epsilon_q<=cfg_epsilon;
                    columns_q<=columns[12:0];beats_q<=columns[11:2];token_offset_q<=0;
                    row_bytes_q<={columns[14:0],2'b0};l2_q<=l2;
                    source_region_q<=cfg_source_region; destination_region_q<=cfg_destination_region;
                    gamma_region_q<=cfg_gamma_region; source_offset_q<=cfg_source_offset;
                    destination_offset_q<=cfg_destination_offset; gamma_offset_q<=cfg_gamma_offset;
                    cache_valid_q<=0; mem_wait_q<=0;
                    state<=descriptor_status==OK?REDUCE_START:DONE;
                end
                REDUCE_START: if(reduce_cfg_ready) state<=REDUCE_WAIT;
                REDUCE_WAIT: begin
                    if(reduce_result_valid) begin
                        if(reduce_error || bad_float(reduce_inverse[31:0])) begin
                            state<=DONE; done_status<=REDUCE_ERROR;
                        end else begin inverse_q<=reduce_inverse[31:0]; apply_beat_q<=0; state<=APPLY_READ; end
                    end else if(reduce_req_valid) begin
                        scalar_lane_q<=reduce_addr[1:0]; cache_beat_q<=reduce_addr[10:2];
                        if(cache_valid_q && cache_beat_q==reduce_addr[10:2]) begin
                            scalar_q<=cache_q[reduce_addr[1:0]*32+:32]; state<=REDUCE_SEND;
                        end else state<=REDUCE_READ;
                    end
                end
                REDUCE_SEND: if(reduce_rsp_ready) state<=REDUCE_WAIT;
                MUL_LAUNCH: state<=MUL_WAIT;
                MUL_WAIT: if(&final_valid) begin
                    if(bad_beat(product_final)) begin state<=DONE; done_status<=BAD_VALUE; end
                    else begin result_q<=product_final; state<=APPLY_WRITE; end
                end
                DONE: if(done_ready) state<=IDLE;
                default: begin end
            endcase
        end
    end
endmodule

`default_nettype wire
