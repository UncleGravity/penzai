`default_nettype none

// Experimental Bonsai2 standard-attention arithmetic service, not a memory/DMA
// engine. Q is token/head/beat F32; K and V are position/KV-head/beat F16.
// Each beat carries eight adjacent channels. Fixed GQA geometry: 8/2 heads,
// dimension 256, scale 1/16. The private history is a contiguous causal prefix;
// the service supplies its causal mask and supports 1..8 new tokens, <=512 total.
// RoPE, Q/K norm, gating, cache writes and output projection are caller stages.
// Numerical behavior is the existing flash_kernel contract (truncating F32
// leaves, approximate exp/reciprocal, F16 subnormal widening flushes to zero).
// Q must be zero or normal finite with |Q|<=2^100: together with finite F16
// K this bounds every 256-term dot below 2^124, avoiding silent F32 overflow.
// Every accepted packet is owned until forwarded or canceled. Validated ingress
// slots do not fall through. Current bad input never gates an old valid packet.
// Clear/reset discard all owned work. An error may follow partial output; the
// owner must discard the failed command. No external memory transaction is owned.
module bonsai2_attention256 (
    input wire clk, rst_n, clear,
    input wire cfg_valid, output wire cfg_ready,
    input wire [31:0] cfg_tag,
    input wire [3:0] cfg_tokens,
    input wire [16:0] cfg_history_tokens,
    output wire busy,
    output wire done_valid, input wire done_ready,
    output reg [31:0] done_tag,
    output reg [7:0] done_status,
    input wire [255:0] q_data, input wire q_valid, output wire q_ready, input wire q_last,
    input wire [127:0] k_data, input wire k_valid, output wire k_ready, input wire k_last,
    input wire [127:0] v_data, input wire v_valid, output wire v_ready, input wire v_last,
    output wire [255:0] output_data, output wire output_valid, input wire output_ready,
    output wire [2:0] output_token, output wire [2:0] output_head,
    output wire [4:0] output_beat, output wire output_last
);
    localparam [1:0] IDLE=0, START=1, RUN=2, DONE=3;
    // Status priority on the same edge: framing (2), numeric (3), internal (4).
    // Configuration rejection is 1. Zero is successful completion.
    reg [1:0] state;
    reg [3:0] tokens_q;
    reg [16:0] history_q, total_q;
    reg [11:0] q_count, out_count, q_extent;
    reg [15:0] k_count, v_count, kv_extent;
    reg [16:0] mask_position;
    reg [3:0] mask_token;
    reg q_full, k_full, v_full;
    reg [255:0] q_slot;
    reg [127:0] k_slot, v_slot;
    wire enabled=rst_n && !clear;
    wire running=enabled && state==RUN;
    wire kernel_reset=enabled && (state==START || state==RUN);
    wire kernel_done, kernel_busy;
    wire kernel_q_ready, kernel_k_ready, kernel_v_ready, kernel_mask_ready;
    wire [255:0] kernel_output;
    wire kernel_output_valid, kernel_output_last;
    wire [31:0] kernel_output_keep;
    wire q_pop=running && q_full && kernel_q_ready;
    wire k_pop=running && k_full && kernel_k_ready;
    wire v_pop=running && v_full && kernel_v_ready;
    assign q_ready=running && q_count<q_extent && (!q_full || kernel_q_ready);
    assign k_ready=running && k_count<kv_extent && (!k_full || kernel_k_ready);
    assign v_ready=running && v_count<kv_extent && (!v_full || kernel_v_ready);
    wire q_push=q_valid && q_ready, k_push=k_valid && k_ready, v_push=v_valid && v_ready;
    wire q_bad_frame=q_push && (q_last != (q_count+12'd1==q_extent));
    wire k_bad_frame=k_push && (k_last != (k_count+16'd1==kv_extent));
    wire v_bad_frame=v_push && (v_last != (v_count+16'd1==kv_extent));
    function automatic bad_f32(input [255:0] values);
        integer i;
        begin
            bad_f32=0;
            for(i=0;i<8;i=i+1)
                if(values[i*32+:31]>31'h71800000 ||
                   (values[i*32+23+:8]==0 && |values[i*32+:23])) bad_f32=1;
        end
    endfunction
    function automatic bad_f16(input [127:0] values);
        integer i;
        begin
            bad_f16=0;
            for(i=0;i<8;i=i+1) if(values[i*16+10+:5]==5'h1f) bad_f16=1;
        end
    endfunction
    wire framing_failure=q_bad_frame || k_bad_frame || v_bad_frame;
    wire numeric_failure=(q_push && bad_f32(q_data)) ||
        (k_push && bad_f16(k_data)) || (v_push && bad_f16(v_data));
    wire [17:0] proposed_total={1'b0,cfg_history_tokens}+{14'b0,cfg_tokens};
    wire bad_config=cfg_tokens==0 || cfg_tokens>8 || proposed_total>512;
    wire mask_visible=mask_position<=(history_q+{13'b0,mask_token});
    wire mask_valid=running && mask_position<total_q;
    wire output_fire=output_valid && output_ready;
    assign cfg_ready=enabled && state==IDLE;
    assign busy=enabled && state!=IDLE;
    assign done_valid=enabled && state==DONE;
    assign output_data=kernel_output;
    assign output_valid=running && kernel_output_valid;
    assign output_token=out_count[10:8];
    assign output_head=out_count[7:5];
    assign output_beat=out_count[4:0];
    assign output_last=out_count+12'd1==q_extent;
    flash_kernel #(.HEAD_DIM_MAX(256),.MAX_HEADS(8),.MAX_HEAD_KV(2),
        .MAX_TOKENS(8),.MAX_SLOTS(64),.LANES(8),.TILE8_HEAD8_LAYOUT(1),
        .FOLD_QK_REDUCTION32(1)) kernel (
        .clk(clk),.rst_n(kernel_reset),.start(enabled && state==START),
        .head_dim_q(16'd256),.head_dim_v(16'd256),.n_heads(16'd8),.n_head_kv(16'd2),
        .head_ratio(16'd4),.n_kv(total_q),.n_tokens({12'b0,tokens_q}),.scale(32'h3d800000),
        .busy(kernel_busy),.done(kernel_done),
        .q_tdata(q_slot),.q_tvalid(running && q_full),.q_tready(kernel_q_ready),
        .k_tdata(k_slot),.k_tvalid(running && k_full),.k_tready(kernel_k_ready),
        .v_tdata(v_slot),.v_tvalid(running && v_full),.v_tready(kernel_v_ready),
        .mask_tdata(mask_visible?16'h0000:16'hfc00),.mask_tvalid(mask_valid),.mask_tready(kernel_mask_ready),
        .o_tdata(kernel_output),.o_tvalid(kernel_output_valid),.o_tready(running && output_ready),
        .q_tlast(1'b0),.q_tkeep(32'hffffffff),.k_tlast(1'b0),.k_tkeep(16'hffff),
        .v_tlast(1'b0),.v_tkeep(16'hffff),.mask_tlast(1'b0),.mask_tkeep(2'b11),
        .o_tlast(kernel_output_last),.o_tkeep(kernel_output_keep));
    always @(posedge clk) begin
        if(!rst_n || clear) begin
            state<=IDLE; tokens_q<=0; history_q<=0; total_q<=0;
            q_count<=0;k_count<=0;v_count<=0;out_count<=0;q_extent<=0;kv_extent<=0;
            mask_position<=0;mask_token<=0;q_full<=0;k_full<=0;v_full<=0;
            q_slot<=0;k_slot<=0;v_slot<=0;done_tag<=0;done_status<=0;
        end else begin
            // Payload CEs depend only on acceptance, never validation reductions.
            if(q_push) q_slot<=q_data;
            if(k_push) k_slot<=k_data;
            if(v_push) v_slot<=v_data;
            case(state)
                IDLE: if(cfg_valid) begin
                    done_tag<=cfg_tag;done_status<=bad_config?8'd1:8'd0;
                    tokens_q<=cfg_tokens;history_q<=cfg_history_tokens;total_q<=proposed_total[16:0];
                    q_extent<={cfg_tokens,8'b0};kv_extent<={proposed_total[9:0],6'b0};
                    q_count<=0;k_count<=0;v_count<=0;out_count<=0;
                    mask_position<=0;mask_token<=0;q_full<=0;k_full<=0;v_full<=0;
                    state<=bad_config?DONE:START;
                end
                START: state<=RUN;
                RUN: begin
                    if(q_pop)q_full<=0;if(k_pop)k_full<=0;if(v_pop)v_full<=0;
                    if(q_push)begin q_full<=1;q_count<=q_count+1'b1;end
                    if(k_push)begin k_full<=1;k_count<=k_count+1'b1;end
                    if(v_push)begin v_full<=1;v_count<=v_count+1'b1;end
                    if(mask_valid && kernel_mask_ready) begin
                        if(mask_token+1'b1==tokens_q)begin mask_token<=0;mask_position<=mask_position+1'b1;end
                        else mask_token<=mask_token+1'b1;
                    end
                    if(output_fire)out_count<=out_count+1'b1;
                    // DONE gates all private slot use and resets the kernel.
                    // Retire a failed command through state, keeping framing
                    // and numeric classification off slot occupancy updates.
                    // Admission/CLEAR initializes every slot for its next owner.
                    if(framing_failure || numeric_failure) begin
                        done_status<=framing_failure?8'd2:8'd3;state<=DONE;
                    end else if(output_fire && (bad_f32(kernel_output) ||
                        kernel_output_last!=output_last || kernel_output_keep!=32'hffffffff || out_count>=q_extent)) begin
                        done_status<=4;state<=DONE;
                    end else if(kernel_done) begin
                        done_status<=(q_count!=q_extent || k_count!=kv_extent || v_count!=kv_extent ||
                            out_count!=q_extent || q_full || k_full || v_full || mask_position!=total_q)?8'd4:8'd0;
                        state<=DONE;
                    end
                end
                DONE: if(done_ready)state<=IDLE;
                default: begin done_status<=4;state<=DONE;end
            endcase
        end
    end
endmodule
`default_nettype wire
