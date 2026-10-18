`default_nettype none

// Bounded lockstep GDN tile: 4 or 8 value rows from ONE head and ONE token.
// cfg_values contains one value per row; Q/K, decay, beta and scale are shared.
// Input stream is 32 beats of Q, 32 beats of K, then 32 beats per F32 state row,
// all 128-bit/key-contiguous, lane 0 in bits 31:0. input_last marks only the final
// beat. Output is 32 beats per updated state row, in the same row-major layout.
// Attention values are held with completion after all state beats are accepted.
// Packed-state encode/decode must occur after each token, outside this service.
//
// Each row retains the scalar oracle's sequential reduction order. Arithmetic
// uses the existing truncating/FTZ leaves, not CPU RNE. Strict float/domain and
// saturation checks match gdn_row. A fault publishes no state. Clear cancels
// private work, but cannot undo state beats already accepted by the caller.
// Payload storage: (LANES+2)*512 bytes, Q/K stored only once. No full-state copy.
module bonsai2_gdn_tile #(
    parameter integer LANES=8
) (
    input wire clk,rst_n,clear,
    input wire cfg_valid,output wire cfg_ready,
    input wire [31:0] cfg_tag,cfg_decay,cfg_beta,cfg_scale,
    input wire [LANES*32-1:0] cfg_values,
    output wire busy,
    input wire input_valid,output wire input_ready,
    input wire [127:0] input_data,input wire input_last,
    output wire output_valid,input wire output_ready,
    output wire [2:0] output_row,output wire [4:0] output_beat,
    output wire [127:0] output_data,output wire output_last,
    output wire done_valid,input wire done_ready,
    output reg [31:0] done_tag,output reg [7:0] done_status,
    output reg [LANES*32-1:0] done_attention
);
    localparam integer INPUT_BEATS=64+32*LANES;
    localparam integer LAST_ROW_INTEGER=LANES-1;
    localparam integer LAST_INPUT_INTEGER=INPUT_BEATS-1;
    localparam [2:0] LAST_ROW=LAST_ROW_INTEGER[2:0];
    localparam [8:0] LAST_INPUT=LAST_INPUT_INTEGER[8:0];
    localparam [3:0] IDLE=0,LOAD=1,READ_ROW=2,MUL_ISSUE=3,MUL_WAIT=4,
        ADD_ISSUE=5,ADD_WAIT=6,EMIT_READ=7,EMIT=8,DONE=9;
    localparam [3:0] DECAY=0,PREDICT=1,PREDICT_ADD=2,DELTA_SUB=3,DELTA_MUL=4,
        UPDATE_MUL=5,UPDATE_ADD=6,ANSWER_MUL=7,ANSWER_ADD=8,SCALE=9;
    localparam [7:0] OK=0,BAD_OPERANDS=3,BAD_VALUE=4,BAD_FRAME=7,ARITHMETIC_ERROR=8;
    reg [3:0] state,phase;
    reg [8:0] load_index;
    reg [6:0] key;
    reg [2:0] emit_row;
    reg [4:0] emit_beat;
    reg [31:0] decay_q,beta_q,scale_q,q_q,k_q;
    reg [LANES*32-1:0] values_q,row_q,prediction,delta,answer;
    reg [LANES*32-1:0] mul_a,mul_b,add_a,add_b;
    reg [127:0] emit_q;
    // Full-width writes into four scalar banks make the physical memory
    // organization explicit. A variable 32-bit part-select write into a 128-bit
    // word prevents Vivado from inferring RAM and expands the tile into flops
    // and feedback muxes. Bank k%4/address k/4 preserves the stream layout and
    // the existing asynchronous-read/registered-capture timing exactly.
    wire [127:0] row_read [0:LANES-1];
    (* ram_style="distributed" *) reg [127:0] queries [0:31];
    (* ram_style="distributed" *) reg [127:0] keys [0:31];
    wire enabled=rst_n && !clear;
    wire leaf_reset=enabled && state!=DONE;
    wire [LANES-1:0] mul_valid,add_valid;
    wire [LANES*32-1:0] product,sum;
    genvar lane;
    generate for(lane=0;lane<LANES;lane=lane+1) begin : arithmetic
        fmul #(.MUL_PIPE(1)) multiply (
            .clk(clk),.rst_n(leaf_reset),.valid_in(enabled && state==MUL_ISSUE),
            .a(mul_a[lane*32+:32]),.b(mul_b[lane*32+:32]),
            .valid_out(mul_valid[lane]),.out(product[lane*32+:32]));
        fadd addition (
            .clk(clk),.rst_n(leaf_reset),.valid_in(enabled && state==ADD_ISSUE),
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
    wire bad_config=bad_values(cfg_values,1'b0) || !unit_interval(cfg_decay) || !unit_interval(cfg_beta) ||
        bad_float(cfg_scale) || cfg_scale[31] || cfg_scale[30:0]==0;
    wire [8:0] state_load_index=load_index-9'd64;
    wire [2:0] load_row=state_load_index[7:5];
    wire accepted_load=enabled && state==LOAD && input_valid && input_ready &&
        input_last==(load_index==LAST_INPUT) && !bad_beat(input_data);
    wire load_state=accepted_load && load_index>=64;
    wire store_decay=enabled && state==MUL_WAIT && (&mul_valid) &&
        !bad_values(product,1'b1) && phase==DECAY;
    wire store_update=enabled && state==ADD_WAIT && (&add_valid) &&
        !bad_values(sum,1'b1) && phase==UPDATE_ADD;
    wire [4:0] row_read_address=state==EMIT_READ?emit_beat:key[6:2];
    wire [4:0] row_write_address=load_state?load_index[4:0]:key[6:2];
    genvar row,bank;
    generate for(row=0;row<LANES;row=row+1)begin:state_rows
        for(bank=0;bank<4;bank=bank+1)begin:scalar_banks
            localparam [2:0] ROW_INDEX=row[2:0];
            localparam [1:0] BANK_INDEX=bank[1:0];
            (* ram_style="distributed" *) reg [31:0] words[0:31];
            wire load_bank=load_state && load_row==ROW_INDEX;
            wire update_bank=(store_decay || store_update) && key[1:0]==BANK_INDEX;
            wire [31:0] write_data=load_bank?input_data[bank*32+:32]:
                store_decay?product[row*32+:32]:sum[row*32+:32];
            // No reset on payload RAM. A valid command must overwrite every
            // word before computation; clear cancels ownership and publication.
            always @(posedge clk)
                if(load_bank || update_bank)words[row_write_address]<=write_data;
            assign row_read[row][bank*32+:32]=words[row_read_address];
        end
    end endgenerate
    assign cfg_ready=enabled && state==IDLE;
    assign busy=state!=IDLE;
    assign input_ready=enabled && state==LOAD;
    assign output_valid=enabled && state==EMIT;
    assign output_row=emit_row;
    assign output_beat=emit_beat;
    assign output_data=emit_q;
    assign output_last=emit_row==LAST_ROW && emit_beat==31;
    assign done_valid=enabled && state==DONE;
    integer i;
    always @(posedge clk) begin
        if(!rst_n || clear) begin
            state<=IDLE;phase<=DECAY;load_index<=0;key<=0;emit_row<=0;emit_beat<=0;
            decay_q<=0;beta_q<=0;scale_q<=0;q_q<=0;k_q<=0;values_q<=0;row_q<=0;
            prediction<=0;delta<=0;answer<=0;mul_a<=0;mul_b<=0;add_a<=0;add_b<=0;emit_q<=0;
            done_tag<=0;done_status<=OK;done_attention<=0;
        end else case(state)
            IDLE: if(cfg_valid && cfg_ready) begin
                done_tag<=cfg_tag;done_attention<=0;done_status<=bad_config?BAD_VALUE:OK;
                values_q<=cfg_values;decay_q<=cfg_decay;beta_q<=cfg_beta;scale_q<=cfg_scale;
                load_index<=0;key<=0;phase<=DECAY;prediction<=0;delta<=0;answer<=0;
                emit_row<=0;emit_beat<=0;
                if(LANES!=4 && LANES!=8) begin done_status<=BAD_OPERANDS;state<=DONE;end
                else state<=bad_config?DONE:LOAD;
            end
            LOAD: if(input_valid && input_ready) begin
                if(input_last!=(load_index==LAST_INPUT)) begin done_status<=BAD_FRAME;state<=DONE;end
                else if(bad_beat(input_data)) begin done_status<=BAD_VALUE;state<=DONE;end
                else begin
                    if(load_index<32)queries[load_index[4:0]]<=input_data;
                    else if(load_index<64)keys[load_index[4:0]]<=input_data;
                    if(load_index==LAST_INPUT)begin key<=0;state<=READ_ROW;end
                    else load_index<=load_index+1'b1;
                end
            end
            READ_ROW: begin
                q_q<=queries[key[6:2]][key[1:0]*32+:32];
                k_q<=keys[key[6:2]][key[1:0]*32+:32];
                for(i=0;i<LANES;i=i+1)begin
                    row_q[i*32+:32]<=row_read[i][key[1:0]*32+:32];
                    if(phase==DECAY)begin mul_a[i*32+:32]<=row_read[i][key[1:0]*32+:32];mul_b[i*32+:32]<=decay_q;end
                    else begin mul_a[i*32+:32]<=delta[i*32+:32];mul_b[i*32+:32]<=keys[key[6:2]][key[1:0]*32+:32];end
                end
                state<=MUL_ISSUE;
            end
            MUL_ISSUE:state<=MUL_WAIT;
            MUL_WAIT:if(|mul_valid)begin
                if(!(&mul_valid) || bad_values(product,1'b1))begin done_status<=ARITHMETIC_ERROR;state<=DONE;end
                else case(phase)
                    DECAY:begin
                        for(i=0;i<LANES;i=i+1)mul_b[i*32+:32]<=k_q;
                        row_q<=product;mul_a<=product;phase<=PREDICT;state<=MUL_ISSUE;
                    end
                    PREDICT:begin add_a<=prediction;add_b<=product;phase<=PREDICT_ADD;state<=ADD_ISSUE;end
                    DELTA_MUL:begin delta<=product;key<=0;phase<=UPDATE_MUL;state<=READ_ROW;end
                    UPDATE_MUL:begin add_a<=row_q;add_b<=product;phase<=UPDATE_ADD;state<=ADD_ISSUE;end
                    ANSWER_MUL:begin add_a<=answer;add_b<=product;phase<=ANSWER_ADD;state<=ADD_ISSUE;end
                    SCALE:begin done_attention<=product;emit_row<=0;emit_beat<=0;state<=EMIT_READ;end
                    default:begin done_status<=ARITHMETIC_ERROR;state<=DONE;end
                endcase
            end
            ADD_ISSUE:state<=ADD_WAIT;
            ADD_WAIT:if(|add_valid)begin
                if(!(&add_valid) || bad_values(sum,1'b1))begin done_status<=ARITHMETIC_ERROR;state<=DONE;end
                else case(phase)
                    PREDICT_ADD:begin
                        prediction<=sum;
                        if(key==127)begin
                            add_a<=values_q;for(i=0;i<LANES;i=i+1)add_b[i*32+:32]<={~sum[i*32+31],sum[i*32+:31]};
                            phase<=DELTA_SUB;state<=ADD_ISSUE;
                        end else begin key<=key+1'b1;phase<=DECAY;state<=READ_ROW;end
                    end
                    DELTA_SUB:begin mul_a<=sum;for(i=0;i<LANES;i=i+1)mul_b[i*32+:32]<=beta_q;phase<=DELTA_MUL;state<=MUL_ISSUE;end
                    UPDATE_ADD:begin
                        for(i=0;i<LANES;i=i+1)mul_b[i*32+:32]<=q_q;
                        mul_a<=sum;phase<=ANSWER_MUL;state<=MUL_ISSUE;
                    end
                    ANSWER_ADD:begin
                        answer<=sum;
                        if(key==127)begin mul_a<=sum;for(i=0;i<LANES;i=i+1)mul_b[i*32+:32]<=scale_q;phase<=SCALE;state<=MUL_ISSUE;end
                        else begin key<=key+1'b1;phase<=UPDATE_MUL;state<=READ_ROW;end
                    end
                    default:begin done_status<=ARITHMETIC_ERROR;state<=DONE;end
                endcase
            end
            EMIT_READ:begin emit_q<=row_read[emit_row[$clog2(LANES)-1:0]];state<=EMIT;end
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
endmodule

`default_nettype wire
