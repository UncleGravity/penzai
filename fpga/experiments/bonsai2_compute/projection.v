`default_nettype none

// Experimental bounded row-group Q2 projection, legacy K=2048; opt-in scratch-v2
// additionally admits K=6144. Uses the production exact
// scaled-integer GEMM and truncating FP32 emitter; this is not Prism arithmetic.
// Weight stream: one 16-row tile after another, each with 9*K/128 zipped
// 512-bit beats ({dual scales,8 code beats}). Only the final tile ends the stream.
// The host selects/binds a contiguous, multiple-of-16 output row range.
// Scratch Q8 records are canonical GGML bytes (scale first); the engine's native
// record has scale last, so this boundary explicitly changes their bit layout.
// Clear/reset MUST also cancel the shared scratch adapter and arena responses.
// Errors drain any owned scratch request; completed writes are not rolled back.
module bonsai2_projection #(
    parameter EXTENDED_Q8 = 0,
    parameter NATIVE_Q8 = 0
) (
    input wire clk, input wire rst_n, input wire clear,
    input wire cfg_valid, output wire cfg_ready,
    input wire [31:0] cfg_tag,
    input wire [3:0] cfg_tokens,
    input wire [15:0] cfg_columns,
    input wire [14:0] cfg_rows,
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
    input wire [271:0] mem_rsp_data,
    // Exclusive, ordered native arena reads; one response contains four lanes.
    output wire q8_rd_req_valid, input wire q8_rd_req_ready,
    output wire q8_rd_req_wave, output wire [8:0] q8_rd_req_addr,
    input wire q8_rd_rsp_valid, output wire q8_rd_rsp_ready,
    input wire [1087:0] q8_rd_rsp_data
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
    reg [18:0] weights_q,weight_count_q;
    reg [15:0] columns_q;
    reg [14:0] rows_q;
    reg [17:0] outputs_q;
    reg [10:0] output_block_q;
    reg [2:0] output_token_q;
    reg [3:0] output_row_q;
    reg [3:0] weight_phase_q;
    reg [511:0] weight_slot_data_q;
    reg weight_slot_valid_q;
    wire enabled=rst_n && !clear;
    wire [15:0] columns=EXTENDED_Q8?cfg_columns:16'd2048;
    // Alignment is checked separately, so the span uses 16-byte beats.
    // 8191 + 7*8191 + 4096 = 69624 requires seventeen bits before the bound.
    wire [2:0] preceding_tokens=cfg_tokens[2:0]-3'd1;
    wire [16:0] proposed_span_beats={14'd0,preceding_tokens}*{4'd0,cfg_output_stride[16:4]};
    wire [16:0] proposed_end_beats={4'd0,cfg_output_base[16:4]} +
        proposed_span_beats + {4'd0,cfg_rows[14:2]};
    wire [18:0] proposed_weight_count=columns==6144 ?
        ({8'd0,cfg_rows[14:4]}*19'd432) : ({8'd0,cfg_rows[14:4]}*19'd144);
    wire [17:0] output_count={14'd0,tokens_q}*{3'd0,rows_q};
    wire cfg_ok=cfg_tokens>=1 && cfg_tokens<=8 && cfg_q8_region[1] &&
        (columns==2048 || columns==6144) &&
        cfg_rows>=16 && cfg_rows<=16384 && cfg_rows[3:0]==0 &&
        cfg_output_base[3:0]==0 && cfg_output_stride[3:0]==0 &&
        cfg_output_stride>=64 && (cfg_tokens==1 || cfg_output_stride>={cfg_rows,2'b00}) &&
        proposed_end_beats<=17'd6144;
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
    wire native_act_ready,native_response_valid,native_idle,native_bad_scale;
    wire [1087:0] native_response_data;
    assign act_req_ready=NATIVE_Q8 ? native_act_ready :
        (live && !act_pending_q && !act_response_q);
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
    wire framing_error=weight_last!=(weights_q+19'd1==weight_count_q);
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
        .model_spec_k(columns_q),.model_spec_m({3'd0,rows_q}),.model_spec_rowblocks({5'd0,rows_q[14:4]}),
        .weight_fmt(2'd2),.emin(-8'sd48),.token_mask(token_mask),
        .busy(engine_busy),.done(engine_done),.error(engine_error),
        .w_valid(child_weight_valid),
        .w_ready(engine_weight_ready),.w_data(weight_slot_data_q),
        .act_req_valid(act_req_valid),.act_req_ready(act_req_ready),
        .act_req_addr(act_req_addr),.act_req_wave(act_req_wave),
        .act_rsp_valid(live && (NATIVE_Q8 ? native_response_valid : act_response_q)),
        .act_rsp_ready(act_rsp_ready),.act_rsp_data(NATIVE_Q8 ? native_response_data : act_record_q),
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
    // The existing engine drains rowblock -> active token -> row, not a
    // whole token before the next token. Address placement is still token-major.
    wire output_order_bad=outputs_q>=output_count ||
        (emit_row!={3'd0,output_block_q,output_row_q}) ||
        (emit_token!=output_token_q) || (emit_last!=(outputs_q+18'd1==output_count));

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
    wire take_read=!NATIVE_Q8 && live && mem_state==MEM_IDLE && !packet_valid_q && act_pending_q;
    reg [7:0] failure;
    always @(*) begin
        failure=0;
        if(engine_done && engine_error) failure=7;
        if(emit_fire && output_order_bad) failure=6;
        if((mem_fire && mem_error) || native_bad_scale) failure=5;
        if(weight_fire && malformed_weight) failure=4;
        if(weight_fire && framing_error) failure=2;
        if(weight_fire && weight_error) failure=3;
    end

    // Four credits cover the registered request, arena reads and response slot.
    // Neither boundary falls through combinationally. A fault stops admission,
    // but an already advertised request stays valid and every accepted read is
    // drained before completion. Shared clear cancels both ends together.
    generate if(NATIVE_Q8) begin : native_feed
        reg request_valid_q,request_wave_q,response_valid_q;
        reg [8:0] request_addr_q;
        reg [1087:0] response_data_q;
        reg [2:0] credits_q,inflight_q;
        reg [1:0] wave_write_q,wave_read_q;
        reg wave_fifo[0:3];
        wire request_fire=q8_rd_req_valid && q8_rd_req_ready;
        wire response_fire=q8_rd_rsp_valid && q8_rd_rsp_ready;
        wire forward_fire=live && response_valid_q && act_rsp_ready;
        reg [1087:0] reordered;
        reg malformed_scale;
        integer lane;
        always @(*) begin
            reordered=0;malformed_scale=0;
            for(lane=0;lane<4;lane=lane+1) begin
                if(token_mask[(wave_fifo[wave_read_q]?4:0)+lane]) begin
                    reordered[lane*272 +:272]={q8_rd_rsp_data[lane*272 +:16],
                        q8_rd_rsp_data[lane*272+16 +:256]};
                    if(q8_rd_rsp_data[lane*272+10 +:5]==5'h1f) malformed_scale=1;
                end
            end
        end
        assign native_act_ready=live && credits_q<4 && !request_valid_q;
        assign q8_rd_req_valid=enabled && request_valid_q;
        assign q8_rd_req_wave=request_wave_q;
        assign q8_rd_req_addr=request_addr_q;
        assign q8_rd_rsp_ready=enabled && inflight_q!=0 &&
            (failed_q || !response_valid_q);
        assign native_response_valid=response_valid_q;
        assign native_response_data=response_data_q;
        assign native_bad_scale=response_fire && !failed_q && malformed_scale;
        assign native_idle=!request_valid_q && inflight_q==0 && !response_valid_q;
        // Payload validation does not fan out to the wide capture enable.
        always @(posedge clk) begin
            if(response_fire) response_data_q<=reordered;
        end
        always @(posedge clk) begin
            if(!rst_n || clear || state==IDLE || state==DONE) begin
                request_valid_q<=0;request_wave_q<=0;request_addr_q<=0;
                response_valid_q<=0;credits_q<=0;inflight_q<=0;
                wave_write_q<=0;wave_read_q<=0;
            end else begin
                if(request_fire) request_valid_q<=0;
                if(act_req_fire) begin
                    request_valid_q<=1;request_wave_q<=act_req_wave;
                    request_addr_q<=EXTENDED_Q8 ? {q8_region_q[0],act_req_addr[7:0]} :
                        {2'b00,q8_region_q[0],act_req_addr[5:0]};
                end
                if(request_fire) begin
                    wave_fifo[wave_write_q]<=request_wave_q;
                    wave_write_q<=wave_write_q+1'b1;
                end
                if(response_fire) wave_read_q<=wave_read_q+1'b1;
                case({request_fire,response_fire})
                    2'b10:inflight_q<=inflight_q+1'b1;
                    2'b01:inflight_q<=inflight_q-1'b1;
                    default:;
                endcase
                if(failed_q || failure!=0) begin
                    response_valid_q<=0;credits_q<=0;
                end else begin
                    if(forward_fire) response_valid_q<=0;
                    if(response_fire) response_valid_q<=1;
                    case({act_req_fire,forward_fire})
                        2'b10:credits_q<=credits_q+1'b1;
                        2'b01:credits_q<=credits_q-1'b1;
                        default:;
                    endcase
                end
            end
        end
    end else begin : legacy_feed
        assign native_act_ready=0;
        assign native_response_valid=0;
        assign native_response_data=0;
        assign native_idle=1;
        assign native_bad_scale=0;
        assign q8_rd_req_valid=0;
        assign q8_rd_req_wave=0;
        assign q8_rd_req_addr=0;
        assign q8_rd_rsp_ready=0;
    end endgenerate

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
            columns_q<=0;rows_q<=0;weight_count_q<=0;
            output_block_q<=0;output_token_q<=0;output_row_q<=0;
        end else begin
            case(state)
                IDLE: if(cfg_valid) begin
                    tag_q<=cfg_tag;tokens_q<=cfg_tokens;q8_region_q<=cfg_q8_region;
                    columns_q<=columns;rows_q<=cfg_rows;weight_count_q<=proposed_weight_count;
                    output_base_q<=cfg_output_base;output_stride_q<=cfg_output_stride;
                    status_q<=cfg_ok?0:1;failed_q<=0;weights_q<=0;weight_phase_q<=0;
                    outputs_q<=0;engine_done_q<=0;final_write_q<=0;
                    output_block_q<=0;output_token_q<=0;output_row_q<=0;
                    state<=cfg_ok?START:DONE;
                end
                START: state<=RUN;
                RUN: begin
                    if(weight_fire) begin
                        weights_q<=weights_q+1'b1;
                        weight_phase_q<=weight_phase_q==8?0:weight_phase_q+1'b1;
                    end
                    if(emit_fire) begin
                        outputs_q<=outputs_q+1'b1;
                        output_row_q<=output_row_q+1'b1;
                        if(output_row_q==15) begin
                            if({1'b0,output_token_q}+4'd1==tokens_q) begin
                                output_token_q<=0;output_block_q<=output_block_q+1'b1;
                            end else output_token_q<=output_token_q+1'b1;
                        end
                    end
                    if(engine_done) engine_done_q<=1;
                    if(mem_fire && mem_write_q && mem_last_q && !mem_error) final_write_q<=1;
                    if(!failed_q && failure!=0) begin failed_q<=1;status_q<=failure;end
                    if(failed_q && mem_state==MEM_IDLE && native_idle) state<=DONE;
                    else if(!failed_q && failure==0 && engine_done_q && final_write_q &&
                            weights_q==weight_count_q && !weight_slot_valid_q && outputs_q==output_count &&
                            mem_state==MEM_IDLE && !packet_valid_q && native_idle) state<=DONE;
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
            if(act_req_fire && !NATIVE_Q8) begin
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
