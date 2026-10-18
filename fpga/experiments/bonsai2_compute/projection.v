`default_nettype none

// Experimental selected16-row Q2 projection, legacy K=2048; opt-in scratch-v2
// additionally admits K=6144. Uses the production exact
// scaled-integer GEMM and truncating FP32 emitter; this is not Prism arithmetic.
// Weight stream:9*K/128 zipped512-bit beats, each group {dual scales,8 code beats}.
// The host selects/binds the16 source rows before producing that stream.
// Scratch Q8 records are canonical GGML bytes (scale first); the engine's native
// record has scale last, so this boundary explicitly changes their bit layout.
// Clear/reset MUST also cancel the shared scratch adapter and arena responses.
// Errors drain any owned scratch request; completed writes are not rolled back.
module bonsai2_projection #(
    parameter EXTENDED_Q8 = 0
) (
    input wire clk, input wire rst_n, input wire clear,
    input wire cfg_valid, output wire cfg_ready,
    input wire [31:0] cfg_tag,
    input wire [3:0] cfg_tokens,
    input wire [15:0] cfg_columns,
    input wire [1:0] cfg_q8_region,
    input wire [16:0] cfg_output_base,
    input wire [16:0] cfg_output_stride,
    output wire busy,
    output wire done_valid, input wire done_ready,
    output wire [31:0] done_tag, output wire [7:0] done_status,
    input wire weight_valid, output wire weight_ready,
    input wire [511:0] weight_data,
    input wire weight_last, input wire weight_error,
    output wire mem_req_valid, input wire mem_req_ready,
    output wire [63:0] mem_req_control, output wire [271:0] mem_req_data,
    input wire mem_rsp_valid, output wire mem_rsp_ready,
    input wire [31:0] mem_rsp_tag, input wire [7:0] mem_rsp_status,
    input wire [271:0] mem_rsp_data
);
    localparam [1:0] IDLE=0, START=1, RUN=2, DONE=3;
    localparam [1:0] MEM_IDLE=0, MEM_REQ=1, MEM_RSP=2;
    // Status:1 launch,2 weight framing,3 upstream weight error,4 malformed
    // scale/code,5 scratch response,6 output ordering,7 GEMM engine failure.
    reg [1:0] state, mem_state;
    reg [31:0] tag_q;
    reg [3:0] tokens_q;
    reg [1:0] q8_region_q;
    reg [16:0] output_base_q, output_stride_q;
    reg [7:0] status_q;
    reg failed_q, engine_done_q, final_write_q;
    reg [8:0] weights_q,weight_count_q;
    reg [15:0] columns_q;
    reg [7:0] outputs_q;
    reg [3:0] weight_phase_q;
    reg [511:0] weight_slot_data_q;
    reg weight_slot_valid_q;
    wire enabled=rst_n && !clear;
    wire [15:0] columns=EXTENDED_Q8?cfg_columns:16'd2048;
    // Alignment is checked separately, so the bound can use 16-byte beats.
    // Keep this subtraction three bits wide: tokens=8 must produce seven.
    // The maximum sum is 8191 + 7*8191 + 4 = 65532, with no 16-bit wrap.
    wire [2:0] preceding_tokens=cfg_tokens[2:0]-3'd1;
    wire [15:0] proposed_span_beats=preceding_tokens*cfg_output_stride[16:4];
    wire [15:0] proposed_end_beats={3'b0,cfg_output_base[16:4]} +
        proposed_span_beats + 16'd4;
    wire cfg_ok=cfg_tokens>=1 && cfg_tokens<=8 && cfg_q8_region[1] &&
        (columns==2048 || columns==6144) &&
        cfg_output_base[3:0]==0 && cfg_output_stride[3:0]==0 &&
        cfg_output_stride>=64 && proposed_end_beats<=16'd6144;
    assign cfg_ready=enabled && state==IDLE;
    assign busy=state!=IDLE;
    assign done_valid=enabled && state==DONE;
    assign done_tag=tag_q;
    assign done_status=status_q;
    wire live=enabled && state==RUN && !failed_q;
    wire child_clear=clear || state==IDLE || state==DONE || failed_q;
    wire [7:0] token_mask=8'hff >> (8-tokens_q);

    wire engine_busy,engine_done,engine_error,engine_weight_ready;
    wire act_req_valid,act_req_ready,act_req_wave;
    wire [8:0] act_req_addr;
    wire act_rsp_ready;
    reg act_pending_q,act_response_q,act_wave_q;
    reg [7:0] act_block_q;
    reg [1:0] act_lane_q;
    reg [1087:0] act_record_q;
    wire [7:0] act_token={5'd0,act_wave_q,act_lane_q};
    wire last_act_lane=act_lane_q==3 || act_token+1>=tokens_q;
    assign act_req_ready=live && !act_pending_q && !act_response_q;
    wire act_req_fire=act_req_valid && act_req_ready;

    wire signed [103:0] engine_acc;
    wire signed [7:0] engine_emin;
    wire [2:0] engine_token;
    wire [17:0] engine_row;
    wire engine_last,engine_out_valid,engine_out_ready;
    wire [31:0] unused_weight_beats,unused_wave_issues;
    reg malformed_weight;
    integer wr;
    always @(*) begin
        malformed_weight=1'b0;
        if(weight_phase_q==0) begin
            for(wr=0;wr<32;wr=wr+1)
                if(weight_data[wr*16+10 +:5]==5'h1f) malformed_weight=1'b1;
        end else begin
            if(|(weight_data & (weight_data>>1) & {256{2'b01}})) malformed_weight=1'b1;
        end
    end
    wire framing_error=weight_last!=(weights_q+9'd1==weight_count_q);
    // One non-fall-through slot separates packet validation from the engine's
    // wide capture controls. A full slot can pop and accept its replacement on
    // the same edge. Framing/counts describe external acceptance, not forwarding.
    wire child_weight_valid=live && weight_slot_valid_q;
    wire child_weight_fire=child_weight_valid && engine_weight_ready;
    assign weight_ready=live && weights_q<weight_count_q &&
        (!weight_slot_valid_q || engine_weight_ready);
    wire weight_fire=weight_valid && weight_ready;
    projection_engine u_engine (
        .clk(clk),.rst_n(rst_n),.clear(child_clear),.start(state==START),
        .model_spec_k(columns_q),.model_spec_m(18'd16),.model_spec_rowblocks(16'd1),
        .weight_fmt(2'd2),.emin(-8'sd48),.token_mask(token_mask),
        .busy(engine_busy),.done(engine_done),.error(engine_error),
        .w_valid(child_weight_valid),
        .w_ready(engine_weight_ready),.w_data(weight_slot_data_q),
        .act_req_valid(act_req_valid),.act_req_ready(act_req_ready),
        .act_req_addr(act_req_addr),.act_req_wave(act_req_wave),
        .act_rsp_valid(act_response_q && live),.act_rsp_ready(act_rsp_ready),.act_rsp_data(act_record_q),
        .out_acc(engine_acc),.out_emin(engine_emin),.out_token(engine_token),.out_row(engine_row),
        .out_last(engine_last),.out_valid(engine_out_valid),.out_ready(engine_out_ready),
        .weight_beat_count(unused_weight_beats),.wave_issue_count(unused_wave_issues),
        .metrics_selector_full(),.metrics_selector_level(),.metrics_drain(),.metrics_bank_wait()
    );
    wire emit_valid,emit_ready,emit_last;
    wire [31:0] emit_data;
    wire [2:0] emit_token;
    wire [17:0] emit_row;
    wire [3:0] emit_reserved;
    emit_stream u_emit (
        .clk(clk),.rst_n(rst_n),.clear(child_clear),
        .in_valid(engine_out_valid),.in_ready(engine_out_ready),.in_acc(engine_acc),
        .in_emin(engine_emin),.in_token(engine_token),.in_row(engine_row),.in_last(engine_last),
        .out_valid(emit_valid),.out_ready(emit_ready),.out_data(emit_data),
        .out_token(emit_token),.out_row(emit_row),.out_last(emit_last),.reserved(emit_reserved)
    );
    reg [127:0] output_words_q, packet_data_q;
    reg packet_valid_q,packet_last_q;
    reg [16:0] packet_offset_q;
    assign emit_ready=live && !packet_valid_q;
    wire emit_fire=emit_valid && emit_ready;
    wire output_order_bad=(emit_row!={14'd0,outputs_q[3:0]}) ||
        (emit_token!=outputs_q[6:4]) || (emit_last!=(outputs_q==({tokens_q,4'b0}-1'b1)));

    reg [63:0] mem_control_q;
    reg [271:0] mem_data_q;
    reg mem_write_q,mem_last_q;
    assign mem_req_valid=enabled && mem_state==MEM_REQ;
    assign mem_req_control=mem_control_q;
    assign mem_req_data=mem_data_q;
    assign mem_rsp_ready=enabled && mem_state==MEM_RSP;
    wire mem_fire=mem_rsp_valid && mem_rsp_ready;
    wire mem_error=mem_rsp_status!=0 || mem_rsp_tag!=tag_q ||
        (mem_write_q && (|mem_rsp_data)) ||
        (!mem_write_q && mem_rsp_data[14:10]==5'h1f);
    wire take_packet=live && mem_state==MEM_IDLE && packet_valid_q;
    wire take_read=live && mem_state==MEM_IDLE && !packet_valid_q && act_pending_q;
    reg [7:0] failure;
    always @(*) begin
        failure=0;
        if(engine_done && engine_error) failure=7;
        if(emit_fire && output_order_bad) failure=6;
        if(mem_fire && mem_error) failure=5;
        if(weight_fire && malformed_weight) failure=4;
        if(weight_fire && framing_error) failure=2;
        if(weight_fire && weight_error) failure=3;
    end

    // Capture even malformed packets: only validity/status depend on validation,
    // so its reduction does not drive 512 payload clock enables. Invalid bytes
    // are never forwarded. The payload needs no reset while its slot is invalid.
    always @(posedge clk) begin
        if(weight_fire) weight_slot_data_q<=weight_data;
    end
    always @(posedge clk) begin
        if(!rst_n || clear || state!=RUN || failed_q) weight_slot_valid_q<=0;
        else if(failure!=0) weight_slot_valid_q<=0;
        else if(weight_fire) weight_slot_valid_q<=1;
        else if(child_weight_fire) weight_slot_valid_q<=0;
    end

    always @(posedge clk) begin
        if(!rst_n || clear) begin
            state<=IDLE;tag_q<=0;tokens_q<=0;q8_region_q<=0;
            output_base_q<=0;output_stride_q<=0;status_q<=0;failed_q<=0;
            weights_q<=0;weight_phase_q<=0;outputs_q<=0;engine_done_q<=0;final_write_q<=0;
            columns_q<=0;weight_count_q<=0;
        end else begin
            case(state)
                IDLE: if(cfg_valid) begin
                    tag_q<=cfg_tag;tokens_q<=cfg_tokens;q8_region_q<=cfg_q8_region;
                    columns_q<=columns;weight_count_q<=columns==6144?9'd432:9'd144;
                    output_base_q<=cfg_output_base;output_stride_q<=cfg_output_stride;
                    status_q<=cfg_ok?0:1;failed_q<=0;weights_q<=0;weight_phase_q<=0;
                    outputs_q<=0;engine_done_q<=0;final_write_q<=0;
                    state<=cfg_ok?START:DONE;
                end
                START: state<=RUN;
                RUN: begin
                    if(weight_fire) begin
                        weights_q<=weights_q+1'b1;
                        weight_phase_q<=weight_phase_q==8?0:weight_phase_q+1'b1;
                    end
                    if(emit_fire) outputs_q<=outputs_q+1'b1;
                    if(engine_done) engine_done_q<=1;
                    if(mem_fire && mem_write_q && mem_last_q && !mem_error) final_write_q<=1;
                    if(!failed_q && failure!=0) begin failed_q<=1;status_q<=failure;end
                    if(failed_q && mem_state==MEM_IDLE) state<=DONE;
                    else if(!failed_q && failure==0 && engine_done_q && final_write_q &&
                            weights_q==weight_count_q && !weight_slot_valid_q && outputs_q=={tokens_q,4'b0} &&
                            mem_state==MEM_IDLE && !packet_valid_q) state<=DONE;
                end
                DONE: if(done_ready) state<=IDLE;
                default: state<=IDLE;
            endcase
        end
    end

    always @(posedge clk) begin
        if(!rst_n || clear || state==IDLE || failed_q) begin
            act_pending_q<=0;act_response_q<=0;act_wave_q<=0;act_block_q<=0;act_lane_q<=0;act_record_q<=0;
            packet_valid_q<=0;packet_last_q<=0;packet_offset_q<=0;packet_data_q<=0;output_words_q<=0;
        end else begin
            if(act_response_q && act_rsp_ready && live) act_response_q<=0;
            if(act_req_fire) begin
                act_pending_q<=1;act_wave_q<=act_req_wave;act_block_q<=act_req_addr[7:0];
                act_lane_q<=0;act_record_q<=0;
            end
            if(mem_fire && !mem_write_q && !mem_error) begin
                act_record_q[act_lane_q*272 +:272]<={mem_rsp_data[15:0],mem_rsp_data[271:16]};
                if(last_act_lane) begin act_pending_q<=0;act_response_q<=1;end
                else act_lane_q<=act_lane_q+1'b1;
            end
            if(take_packet) packet_valid_q<=0;
            if(emit_fire) begin
                output_words_q[emit_row[1:0]*32 +:32]<=emit_data;
                if(emit_row[1:0]==3) begin
                    packet_valid_q<=1;packet_last_q<=emit_last;
                    packet_data_q<={emit_data,output_words_q[95:0]};
                    packet_offset_q<=output_base_q + emit_token*output_stride_q + {emit_row[14:2],4'b0};
                end
            end
        end
    end
    always @(posedge clk) begin
        if(!rst_n || clear) begin
            mem_state<=MEM_IDLE;mem_control_q<=0;mem_data_q<=0;mem_write_q<=0;mem_last_q<=0;
        end else begin
            case(mem_state)
                MEM_IDLE: begin
                    if(take_packet) begin
                        mem_state<=MEM_REQ;mem_write_q<=1;mem_last_q<=packet_last_q;
                        mem_control_q<={3'b0,1'b1,2'd0,3'b0,6'b0,packet_offset_q,tag_q};
                        mem_data_q<={144'b0,packet_data_q};
                    end else if(take_read) begin
                        mem_state<=MEM_REQ;mem_write_q<=0;mem_last_q<=0;
                        mem_control_q<={1'b0,act_block_q[7:6],1'b0,q8_region_q,act_wave_q,act_lane_q,act_block_q[5:0],17'b0,tag_q};
                        mem_data_q<=0;
                    end
                end
                MEM_REQ: if(mem_req_ready) mem_state<=MEM_RSP;
                MEM_RSP: if(mem_rsp_valid) mem_state<=MEM_IDLE;
                default: mem_state<=MEM_IDLE;
            endcase
        end
    end
endmodule

`default_nettype wire
