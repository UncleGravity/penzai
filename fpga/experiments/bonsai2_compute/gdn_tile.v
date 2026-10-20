`default_nettype none

// Bounded GDN tile: 4 or 8 physical lanes, one or two row contexts, from ONE
// head and ONE token. Two contexts interleave every three clocks on the same
// arithmetic lanes; each context retains its six-clock key interval.
// cfg_values contains one value per row; Q/K, decay, beta and scale are shared.
// Input stream is 32 beats of Q, 32 beats of K, then 32 beats per F32 state row,
// all 128-bit/key-contiguous, lane 0 in bits 31:0. input_last marks only the final
// beat. Output is 32 beats per updated state row, in the same row-major layout.
// Attention values are held with completion after all state beats are accepted.
// Packed-state encode/decode must occur after each token, outside this service.
//
// Each row retains the scalar oracle's sequential reduction order. Consecutive
// keys enter every six clocks; registered forwarding overlaps independent
// multiply/add work without reassociating either reduction. Two Q slots hold
// the only operand that must survive the following key's read. Arithmetic
// uses the existing truncating/FTZ leaves, not CPU RNE. Strict float/domain and
// saturation checks match gdn_row. A fault publishes no state. Clear cancels
// private work, but cannot undo state beats already accepted by the caller.
// Payload storage: (LANES*CONTEXTS+2)*512 bytes; Q/K shared across contexts.
module bonsai2_gdn_tile #(
    parameter integer LANES=8,
    parameter integer CONTEXTS=1
) (
    input wire clk,rst_n,clear,
    input wire cfg_valid,output wire cfg_ready,
    input wire [31:0] cfg_tag,cfg_decay,cfg_beta,cfg_scale,
    input wire [LANES*CONTEXTS*32-1:0] cfg_values,
    output wire busy,
    input wire input_valid,output wire input_ready,
    input wire [127:0] input_data,input wire input_last,
    output wire output_valid,input wire output_ready,
    output wire [(LANES*CONTEXTS>8?4:3)-1:0] output_row,output wire [4:0] output_beat,
    output wire [127:0] output_data,output wire output_last,
    output wire done_valid,input wire done_ready,
    output reg [31:0] done_tag,output reg [7:0] done_status,
    output reg [LANES*CONTEXTS*32-1:0] done_attention
);
    localparam integer ROWS=LANES*CONTEXTS;
    localparam integer ROW_W=ROWS>8?4:3;
    localparam integer INPUT_BEATS=64+32*ROWS;
    localparam integer LAST_ROW_INTEGER=ROWS-1;
    localparam integer LAST_INPUT_INTEGER=INPUT_BEATS-1;
    localparam [3:0] LAST_ROW=LAST_ROW_INTEGER[3:0];
    localparam [9:0] LAST_INPUT=LAST_INPUT_INTEGER[9:0];
    localparam LAST_CONTEXT=CONTEXTS==2;
    localparam [3:0] IDLE=0,LOAD=1,FIRST=2,DELTA=3,SECOND=4,FINAL=5,
        EMIT_READ=7,EMIT=8,DONE=9;
    localparam [3:0] DECAY=0,PREDICT=1,PREDICT_ADD=2,DELTA_SUB=3,DELTA_MUL=4,
        UPDATE_MUL=5,UPDATE_ADD=6,ANSWER_MUL=7,ANSWER_ADD=8,SCALE=9;
    localparam [7:0] OK=0,BAD_OPERANDS=3,BAD_VALUE=4,BAD_FRAME=7,ARITHMETIC_ERROR=8;
    reg [3:0] state;
    reg [9:0] load_index;
    reg [6:0] key;
    reg row_context;
    reg [2:0] row_delay;
    reg rows_started;
    reg row_prefetched;
    wire [LANES*32-1:0] row_prefetch;
    reg [31:0] key_prefetch,query_prefetch;
    reg [3:0] emit_row;
    reg [4:0] emit_beat;
    reg [31:0] decay_q,beta_q,scale_q;
    reg [31:0] k_q [0:CONTEXTS-1];
    reg [31:0] query_context [0:CONTEXTS-1][0:1];
    reg [ROWS*32-1:0] values_q;
    reg [LANES*32-1:0] row_q [0:CONTEXTS-1];
    reg [LANES*32-1:0] prediction [0:CONTEXTS-1];
    reg [LANES*32-1:0] delta [0:CONTEXTS-1];
    reg [LANES*32-1:0] answer [0:CONTEXTS-1];
    reg [LANES*32-1:0] mul_a,mul_b,add_a,add_b;
    reg mul_issue,add_issue;
    reg arithmetic_fault_q;
    reg [3:0] mul_kind,add_kind;
    reg [6:0] mul_key,add_key;
    reg mul_context,add_context;
    reg [3:0] mul_kind_pipe [0:3];
    reg [6:0] mul_key_pipe [0:3];
    reg [3:0] add_kind_pipe [0:4];
    reg [6:0] add_key_pipe [0:4];
    reg mul_context_pipe [0:3];
    reg add_context_pipe [0:4];
    reg [3:0] inflight;
    // Context is an address bit rather than a separate physical memory.
    // Each lane has four scalar banks: full stream loads write all banks;
    // arithmetic writes one bank. Registered RAM reads occupy the existing
    // prefetch/EMIT_READ edge, so ordered issue and output cadence are unchanged.
    localparam integer LANE_W=$clog2(LANES);
    localparam integer STATE_ADDR_W=CONTEXTS==2?6:5;
    wire [127:0] lane_read [0:LANES-1];
    wire [127:0] emit_q=lane_read[emit_row[LANE_W-1:0]];
    (* ram_style="distributed" *) reg [127:0] queries [0:31];
    (* ram_style="distributed" *) reg [127:0] keys [0:31];
    wire enabled=rst_n && !clear;
    wire leaf_reset=enabled && state!=DONE;
    wire [LANES-1:0] mul_valid,add_valid;
    wire [LANES*32-1:0] product,sum;
    genvar lane;
    generate for(lane=0;lane<LANES;lane=lane+1) begin : arithmetic
        fmul #(.MUL_PIPE(1)) multiply (
            .clk(clk),.rst_n(leaf_reset),.valid_in(enabled && !arithmetic_fault_q && mul_issue),
            .a(mul_a[lane*32+:32]),.b(mul_b[lane*32+:32]),
            .valid_out(mul_valid[lane]),.out(product[lane*32+:32]));
        fadd addition (
            .clk(clk),.rst_n(leaf_reset),.valid_in(enabled && !arithmetic_fault_q && add_issue),
            .a(add_a[lane*32+:32]),.b(add_b[lane*32+:32]),
            .valid_out(add_valid[lane]),.out(sum[lane*32+:32]));
    end endgenerate
    function automatic bad_float(input [31:0] x);
        bad_float=x[30:23]==8'hff || (x[30:23]==0 && |x[22:0]);
    endfunction
    function automatic bad_beat(input [127:0] x);
        bad_beat=bad_float(x[31:0]) || bad_float(x[63:32]) || bad_float(x[95:64]) || bad_float(x[127:96]);
    endfunction
    function automatic bad_values(input [LANES*32-1:0] x,input saturated);
        integer n;
        begin
            bad_values=0;
            for(n=0;n<LANES;n=n+1)
                bad_values=bad_values || bad_float(x[n*32+:32]) || (saturated && x[n*32+:31]==31'h7f7fffff);
        end
    endfunction
    function automatic unit_interval(input [31:0] x);
        unit_interval=!bad_float(x) && (!x[31] || x[30:0]==0) && x[30:0]<=31'h3f800000;
    endfunction
    function automatic bad_rows(input [ROWS*32-1:0] x);
        integer n;
        begin
            bad_rows=0;
            for(n=0;n<ROWS;n=n+1)bad_rows=bad_rows || bad_float(x[n*32+:32]);
        end
    endfunction
    wire bad_config=bad_rows(cfg_values) || !unit_interval(cfg_decay) || !unit_interval(cfg_beta) ||
        bad_float(cfg_scale) || cfg_scale[31] || cfg_scale[30:0]==0;
    wire [9:0] state_load_index=load_index-10'd64;
    wire [3:0] load_row=state_load_index[8:5];
    // Capture handshakes into private payload RAM without putting float/frame
    // classification in its wide write-enable tree. The LOAD control below
    // still rejects a bad beat immediately, before any arithmetic/publication;
    // the next command must overwrite every Q/K/state word before using it.
    wire accepted_load=enabled && !arithmetic_fault_q && state==LOAD && input_valid && input_ready;
    wire load_state=accepted_load && load_index>=64;
    always @(posedge clk)begin
        if(accepted_load && load_index<32)queries[load_index[4:0]]<=input_data;
        if(accepted_load && load_index>=32 && load_index<64)keys[load_index[4:0]]<=input_data;
    end
    wire mul_return=|mul_valid,add_return=|add_valid;
    wire mul_return_kind_ok=((mul_kind_pipe[3]==DECAY || mul_kind_pipe[3]==PREDICT) && state==FIRST) ||
        (mul_kind_pipe[3]==DELTA_MUL && state==DELTA) ||
        ((mul_kind_pipe[3]==UPDATE_MUL || mul_kind_pipe[3]==ANSWER_MUL) && state==SECOND) ||
        (mul_kind_pipe[3]==SCALE && state==FINAL);
    wire add_return_kind_ok=(add_kind_pipe[4]==PREDICT_ADD && state==FIRST) ||
        (add_kind_pipe[4]==DELTA_SUB && state==DELTA) ||
        ((add_kind_pipe[4]==UPDATE_ADD || add_kind_pipe[4]==ANSWER_ADD) && state==SECOND);
    wire read_row=(state==FIRST || state==SECOND) && !rows_started && row_delay==0;
    // Gather the private RAM word before the arithmetic operand mux. The
    // context/key stay fixed between this prefetch and the following issue;
    // steady-state issue intervals remain three/six clocks. Each pass needs
    // only one initial fill clock, independent of its 128 keys.
    wire prefetch_row=enabled && !arithmetic_fault_q &&
        (state==FIRST || state==SECOND) && !rows_started && row_delay==1;
    wire mul_follow=mul_return && mul_kind_pipe[3]==DECAY;
    wire add_to_mul=add_return && (add_kind_pipe[4]==DELTA_SUB || add_kind_pipe[4]==UPDATE_ADD ||
        (add_kind_pipe[4]==ANSWER_ADD && add_key_pipe[4]==127));
    wire mul_to_add=mul_return && (mul_kind_pipe[3]==PREDICT || mul_kind_pipe[3]==UPDATE_MUL || mul_kind_pipe[3]==ANSWER_MUL);
    wire add_follow=add_return && add_kind_pipe[4]==PREDICT_ADD && add_key_pipe[4]==127;
    wire issue_collision=(read_row && (!row_prefetched || mul_follow || add_to_mul)) || (mul_follow && add_to_mul) ||
        (mul_to_add && add_follow);
    // Both leaves can retire on the same clock. Check both before publication.
    // A registered fault decision removes value classification from the wide
    // private-RAM and operand-register enables. This clock's speculative
    // private updates are discarded on failure; every new command overwrites
    // the tile. Product/sum forwarding and reduction cadence stay unchanged.
    wire arithmetic_fault=(mul_return && (!(&mul_valid) || !mul_return_kind_ok || bad_values(product,1'b1))) ||
        (add_return && (!(&add_valid) || !add_return_kind_ok || bad_values(sum,1'b1))) || issue_collision ||
        (mul_return && mul_kind_pipe[3]==SCALE && mul_context_pipe[3]==LAST_CONTEXT &&
            (inflight!=1 || add_return || mul_issue || add_issue));
    wire arithmetic_state=state==FIRST || state==DELTA || state==SECOND || state==FINAL;
    wire store_decay=enabled && !arithmetic_fault_q && mul_return && mul_kind_pipe[3]==DECAY;
    wire store_update=enabled && !arithmetic_fault_q && add_return && add_kind_pipe[4]==UPDATE_ADD;
    wire [6:0] write_key=store_decay?mul_key_pipe[3]:add_key_pipe[4];
    wire write_context=store_decay?mul_context_pipe[3]:add_context_pipe[4];
    wire state_read=enabled && !arithmetic_fault_q && (prefetch_row || state==EMIT_READ);
    wire read_context=state==EMIT_READ?(CONTEXTS==2 && emit_row[LANE_W]):row_context;
    wire load_context=CONTEXTS==2 && load_row[LANE_W];
    wire [5:0] state_read_address_full={read_context,state==EMIT_READ?emit_beat:key[6:2]};
    wire [5:0] state_write_address_full={load_state?load_context:write_context,
        load_state?load_index[4:0]:write_key[6:2]};
    wire [STATE_ADDR_W-1:0] state_read_address=state_read_address_full[STATE_ADDR_W-1:0];
    wire [STATE_ADDR_W-1:0] state_write_address=state_write_address_full[STATE_ADDR_W-1:0];
    genvar state_lane,bank;
    generate for(state_lane=0;state_lane<LANES;state_lane=state_lane+1)begin:state_lanes
        localparam [LANE_W-1:0] LANE_INDEX=state_lane[LANE_W-1:0];
        for(bank=0;bank<4;bank=bank+1)begin:scalar_banks
            localparam [1:0] BANK_INDEX=bank[1:0];
            (* ram_style="block" *) reg [31:0] words[0:32*CONTEXTS-1];
            reg [31:0] read_q;
            wire load_bank=load_state && load_row[LANE_W-1:0]==LANE_INDEX;
            wire update_bank=(store_decay || store_update) && write_key[1:0]==BANK_INDEX;
            wire [31:0] write_data=load_bank?input_data[bank*32+:32]:
                store_decay?product[state_lane*32+:32]:sum[state_lane*32+:32];
            // Explicit common-clock READ_FIRST behavior. Neither payload nor
            // RAM output is reset; LOAD overwrites every word before use and
            // ownership fences suppress publication after CLEAR or a fault.
            always @(posedge clk)begin
                if(load_bank || update_bank)words[state_write_address]<=write_data;
                if(state_read)read_q<=words[state_read_address];
            end
            assign lane_read[state_lane][bank*32+:32]=read_q;
        end
        assign row_prefetch[state_lane*32+:32]=lane_read[state_lane][key[1:0]*32+:32];
    end endgenerate
    assign cfg_ready=enabled && state==IDLE;
    assign busy=state!=IDLE;
    assign input_ready=enabled && state==LOAD;
    assign output_valid=enabled && state==EMIT;
    assign output_row=emit_row[ROW_W-1:0];
    assign output_beat=emit_beat;
    assign output_data=emit_q;
    assign output_last=emit_row==LAST_ROW && emit_beat==31;
    assign done_valid=enabled && state==DONE;
    integer i,p,c;
    always @(posedge clk) begin
        if(!rst_n || clear) begin
            state<=IDLE;load_index<=0;key<=0;row_context<=0;row_delay<=0;rows_started<=0;row_prefetched<=0;emit_row<=0;emit_beat<=0;
            decay_q<=0;beta_q<=0;scale_q<=0;values_q<=0;
            for(c=0;c<CONTEXTS;c=c+1)begin k_q[c]<=0;query_context[c][0]<=0;query_context[c][1]<=0;row_q[c]<=0;prediction[c]<=0;delta[c]<=0;answer[c]<=0;end
            mul_a<=0;mul_b<=0;add_a<=0;add_b<=0;
            mul_issue<=0;add_issue<=0;arithmetic_fault_q<=0;mul_kind<=DECAY;add_kind<=PREDICT_ADD;mul_key<=0;add_key<=0;mul_context<=0;add_context<=0;inflight<=0;
            for(p=0;p<4;p=p+1)begin mul_kind_pipe[p]<=DECAY;mul_key_pipe[p]<=0;mul_context_pipe[p]<=0;end
            for(p=0;p<5;p=p+1)begin add_kind_pipe[p]<=PREDICT_ADD;add_key_pipe[p]<=0;add_context_pipe[p]<=0;end
            done_tag<=0;done_status<=OK;done_attention<=0;
        end else begin
            mul_issue<=0;add_issue<=0;
            if(prefetch_row)begin
                key_prefetch<=keys[key[6:2]][key[1:0]*32+:32];
                query_prefetch<=queries[key[6:2]][key[1:0]*32+:32];
                row_prefetched<=1;
            end
            if(read_row)row_prefetched<=0;
            arithmetic_fault_q<=arithmetic_state && arithmetic_fault;
            mul_kind_pipe[0]<=mul_kind;mul_key_pipe[0]<=mul_key;mul_context_pipe[0]<=mul_context;
            add_kind_pipe[0]<=add_kind;add_key_pipe[0]<=add_key;add_context_pipe[0]<=add_context;
            for(p=1;p<4;p=p+1)begin mul_kind_pipe[p]<=mul_kind_pipe[p-1];mul_key_pipe[p]<=mul_key_pipe[p-1];mul_context_pipe[p]<=mul_context_pipe[p-1];end
            for(p=1;p<5;p=p+1)begin add_kind_pipe[p]<=add_kind_pipe[p-1];add_key_pipe[p]<=add_key_pipe[p-1];add_context_pipe[p]<=add_context_pipe[p-1];end
            if(state==IDLE || state==DONE)inflight<=0;
            else inflight<=inflight+{3'd0,mul_issue}+{3'd0,add_issue}-{3'd0,mul_return}-{3'd0,add_return};
            // EMIT_READ is also the final validation fence. A bad final SCALE
            // is recorded on entry and must abort here before output_valid.
            if(arithmetic_fault_q)begin
                arithmetic_fault_q<=0;done_status<=ARITHMETIC_ERROR;
                done_attention<=0;state<=DONE;
            end else case(state)
                IDLE: if(cfg_valid && cfg_ready) begin
                    done_tag<=cfg_tag;done_attention<=0;done_status<=bad_config?BAD_VALUE:OK;
                    values_q<=cfg_values;decay_q<=cfg_decay;beta_q<=cfg_beta;scale_q<=cfg_scale;
                    load_index<=0;key<=0;row_context<=0;row_delay<=0;rows_started<=0;row_prefetched<=0;
                    for(c=0;c<CONTEXTS;c=c+1)begin prediction[c]<=0;delta[c]<=0;answer[c]<=0;end
                    emit_row<=0;emit_beat<=0;
                    if((LANES!=4 && LANES!=8) || (CONTEXTS!=1 && CONTEXTS!=2))begin done_status<=BAD_OPERANDS;state<=DONE;end
                    else state<=bad_config?DONE:LOAD;
                end
                LOAD: if(input_valid && input_ready) begin
                    if(input_last!=(load_index==LAST_INPUT))begin done_status<=BAD_FRAME;state<=DONE;end
                    else if(bad_beat(input_data))begin done_status<=BAD_VALUE;state<=DONE;end
                    else begin
                        if(load_index==LAST_INPUT)begin key<=0;row_context<=0;row_delay<=1;rows_started<=0;state<=FIRST;end
                        else load_index<=load_index+1'b1;
                    end
                end
                FIRST,DELTA,SECOND,FINAL: begin
                        // One registered row read every six cycles. A multiply
                        // result becomes the following multiply's registered
                        // operands in five cycles; adder feedback takes six.
                        // The two reduction chains therefore retain key order.
                        if((state==FIRST || state==SECOND) && !rows_started)begin
                            if(row_delay!=0)row_delay<=row_delay-1'b1;
                            else begin
                                row_delay<=CONTEXTS==1?3'd5:3'd2;
                                if(row_context==LAST_CONTEXT)begin
                                    row_context<=0;
                                    if(key==127)rows_started<=1;else key<=key+1'b1;
                                end else row_context<=1;
                                k_q[row_context]<=key_prefetch;
                                query_context[row_context][key[0]]<=query_prefetch;
                                for(i=0;i<LANES;i=i+1)begin
                                    row_q[row_context][i*32+:32]<=row_prefetch[i*32+:32];
                                    mul_a[i*32+:32]<=state==FIRST?row_prefetch[i*32+:32]:delta[row_context][i*32+:32];
                                    mul_b[i*32+:32]<=state==FIRST?decay_q:key_prefetch;
                                end
                                mul_issue<=1;mul_kind<=state==FIRST?DECAY:UPDATE_MUL;mul_key<=key;mul_context<=row_context;
                            end
                        end
                        if(mul_return)begin
                            case(mul_kind_pipe[3])
                                DECAY:begin
                                    mul_a<=product;for(i=0;i<LANES;i=i+1)mul_b[i*32+:32]<=k_q[mul_context_pipe[3]];
                                    mul_issue<=1;mul_kind<=PREDICT;mul_key<=mul_key_pipe[3];mul_context<=mul_context_pipe[3];
                                end
                                PREDICT:begin
                                    // The previous prediction add retires on
                                    // this same clock after the first key.
                                    // Forward its result, not the old register.
                                    add_a<=add_return && add_kind_pipe[4]==PREDICT_ADD && add_context_pipe[4]==mul_context_pipe[3]?sum:prediction[mul_context_pipe[3]];
                                    add_b<=product;add_issue<=1;add_kind<=PREDICT_ADD;add_key<=mul_key_pipe[3];add_context<=mul_context_pipe[3];
                                end
                                DELTA_MUL:begin
                                    delta[mul_context_pipe[3]]<=product;
                                    if(mul_context_pipe[3]==LAST_CONTEXT)begin key<=0;row_context<=0;row_delay<=1;rows_started<=0;state<=SECOND;end
                                end
                                UPDATE_MUL:begin
                                    add_a<=row_q[mul_context_pipe[3]];add_b<=product;add_issue<=1;add_kind<=UPDATE_ADD;add_key<=mul_key_pipe[3];add_context<=mul_context_pipe[3];
                                end
                                ANSWER_MUL:begin
                                    add_a<=add_return && add_kind_pipe[4]==ANSWER_ADD && add_context_pipe[4]==mul_context_pipe[3]?sum:answer[mul_context_pipe[3]];
                                    add_b<=product;add_issue<=1;add_kind<=ANSWER_ADD;add_key<=mul_key_pipe[3];add_context<=mul_context_pipe[3];
                                end
                                SCALE:begin
                                    done_attention[mul_context_pipe[3]*LANES*32+:LANES*32]<=product;
                                    if(mul_context_pipe[3]==LAST_CONTEXT)begin emit_row<=0;emit_beat<=0;state<=EMIT_READ;end
                                end
                                default:begin end // Registered kind fault aborts before publication.
                            endcase
                        end
                        if(add_return)begin
                            case(add_kind_pipe[4])
                                PREDICT_ADD:begin
                                    prediction[add_context_pipe[4]]<=sum;
                                    if(add_key_pipe[4]==127)begin
                                        add_a<=values_q[add_context_pipe[4]*LANES*32+:LANES*32];for(i=0;i<LANES;i=i+1)add_b[i*32+:32]<={~sum[i*32+31],sum[i*32+:31]};
                                        add_issue<=1;add_kind<=DELTA_SUB;add_key<=0;add_context<=add_context_pipe[4];
                                        if(add_context_pipe[4]==LAST_CONTEXT)state<=DELTA;
                                    end
                                end
                                DELTA_SUB:begin
                                    mul_a<=sum;for(i=0;i<LANES;i=i+1)mul_b[i*32+:32]<=beta_q;
                                    mul_issue<=1;mul_kind<=DELTA_MUL;mul_key<=0;mul_context<=add_context_pipe[4];
                                end
                                UPDATE_ADD:begin
                                    mul_a<=sum;for(i=0;i<LANES;i=i+1)mul_b[i*32+:32]<=query_context[add_context_pipe[4]][add_key_pipe[4][0]];
                                    mul_issue<=1;mul_kind<=ANSWER_MUL;mul_key<=add_key_pipe[4];mul_context<=add_context_pipe[4];
                                end
                                ANSWER_ADD:begin
                                    answer[add_context_pipe[4]]<=sum;
                                    if(add_key_pipe[4]==127)begin
                                        mul_a<=sum;for(i=0;i<LANES;i=i+1)mul_b[i*32+:32]<=scale_q;
                                        mul_issue<=1;mul_kind<=SCALE;mul_key<=0;mul_context<=add_context_pipe[4];
                                        if(add_context_pipe[4]==LAST_CONTEXT)state<=FINAL;
                                    end
                                end
                                default:begin end // Registered kind fault aborts before publication.
                            endcase
                        end
                end
                EMIT_READ:begin state<=EMIT;end
                EMIT:if(output_ready)begin
                    if(output_last)state<=DONE;
                    else begin
                        if(emit_beat==31)begin emit_beat<=0;emit_row<=emit_row+1'b1;end else emit_beat<=emit_beat+1'b1;
                        state<=EMIT_READ;
                    end
                end
                DONE:if(done_ready)state<=IDLE;
                default:begin done_status<=ARITHMETIC_ERROR;state<=DONE;end
            endcase
        end
    end

endmodule

`default_nettype wire
