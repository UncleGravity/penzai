`default_nettype none

// Experimental explicit-view Q8 producer. Uses the existing ratio/scale
// arithmetic contract, which is measured separately against Prism Q8_0.
// Legacy mode:2048 columns,1..8 contiguous raw F32 rows. EXTENDED_Q8 admits
// explicit512/2048/6144-column rows and uses scratch-v2 block addressing. The
// first destination block lets recipes build a resident row one group at a time.
// Larger
// row/token products must still fit the selected raw arena before any access.
// Scratch, this service and the attached arena must share reset/clear.
module bonsai2_pack #(
    parameter EXTENDED_Q8 = 0
) (
    input wire clk, input wire rst_n, input wire clear,
    input wire cfg_valid, output wire cfg_ready,
    input wire [31:0] cfg_tag,
    input wire [1:0] cfg_src_region, input wire [16:0] cfg_src_offset,
    input wire [1:0] cfg_q8_region, input wire [2:0] cfg_first_token,
    input wire [3:0] cfg_tokens,
    input wire [15:0] cfg_columns,
    input wire [7:0] cfg_first_block,
    output wire busy,
    output wire done_valid, input wire done_ready,
    output reg [31:0] done_tag, output reg [7:0] done_status,
    output wire mem_req_valid, input wire mem_req_ready,
    output wire [63:0] mem_req_control, output wire [271:0] mem_req_data,
    input wire mem_rsp_valid, output wire mem_rsp_ready,
    input wire [31:0] mem_rsp_tag, input wire [7:0] mem_rsp_status,
    input wire [271:0] mem_rsp_data
);
    localparam [3:0] IDLE=0, READ_REQ=1, READ_RSP=2, FEED=3,
        PACK_RSP=4, WRITE_REQ=5, WRITE_RSP=6, DONE=7;
    reg [3:0] state=IDLE;
    reg [1:0] src_region, q8_region;
    reg [16:0] src_offset;
    reg [2:0] first_token, token_index;
    reg [3:0] tokens;
    reg [7:0] block_index,block_count,first_block;
    reg [16:0] token_offset,row_bytes;
    reg [2:0] beat_index;
    reg [1:0] lane;
    reg [127:0] beat_data;
    reg [271:0] record_data;
    wire enabled = rst_n && !clear;
    wire [15:0] columns = EXTENDED_Q8 ? cfg_columns : 16'd2048;
    wire [7:0] start_block = EXTENDED_Q8 ? cfg_first_block : 8'd0;
    wire [8:0] last_block = {1'b0,start_block}+{1'b0,columns[12:5]};
    wire [21:0] source_bytes = {18'd0,cfg_tokens} * {4'd0,columns,2'b0};
    wire [21:0] source_end = {5'd0,cfg_src_offset} + source_bytes;
    wire [7:0] config_status = (cfg_src_region>=2 || cfg_q8_region<2 ||
        (columns!=2048 && columns!=6144 && !(EXTENDED_Q8 && columns==512)) || last_block>256 ||
        cfg_tokens<1 || cfg_tokens>8 || ({1'b0,cfg_first_token}+cfg_tokens)>8) ? 8'd3 :
        cfg_src_offset[3:0]!=0 ? 8'd1 :
        source_end > (cfg_src_region==0 ? 22'd98304 : 22'd65536) ? 8'd2 : 8'd0;
    wire [16:0] source_address = src_offset + token_offset +
        {2'b0,block_index,7'b0} + {10'b0,beat_index,4'b0};
    wire [2:0] destination_token = first_token + token_index;
    wire [7:0] destination_block = first_block + block_index;
    wire [63:0] read_control = {3'b0,1'b0,src_region,9'b0,source_address,done_tag};
    wire [63:0] write_control = {1'b0,destination_block[7:6],1'b1,q8_region,destination_token,destination_block[5:0],17'b0,done_tag};
    assign cfg_ready = enabled && state==IDLE;
    assign busy = state!=IDLE;
    assign done_valid = enabled && state==DONE;
    assign mem_req_valid = enabled && (state==READ_REQ || state==WRITE_REQ);
    assign mem_req_control = state==WRITE_REQ ? write_control : read_control;
    assign mem_req_data = state==WRITE_REQ ? record_data : 272'b0;
    assign mem_rsp_ready = enabled && (state==READ_RSP || state==WRITE_RSP);
    wire pack_in_ready, pack_out_valid;
    wire [255:0] pack_quants;
    wire [15:0] pack_scale;
    wire [1:0] pack_status;
    wire arithmetic_reset = enabled && state!=IDLE && state!=DONE;
    q8_block packer (
        .clk(clk), .rst_n(arithmetic_reset),
        .in_valid(enabled && state==FEED), .in_ready(pack_in_ready),
        .in_data(beat_data[lane*32 +:32]),
        .out_valid(pack_out_valid), .out_ready(enabled && state==PACK_RSP),
        .out_quants(pack_quants), .out_scale(pack_scale), .out_status(pack_status)
    );
    function automatic valid_value(input [31:0] value);
        // The reused packer flushes subnormal inputs. Reject them explicitly
        // here, so an unsupported numerical domain never reports success.
        valid_value = value[30:23]!=8'hff && (value[30:23]!=0 || value[22:0]==0);
    endfunction
    wire values_ok = valid_value(mem_rsp_data[31:0]) && valid_value(mem_rsp_data[63:32]) &&
        valid_value(mem_rsp_data[95:64]) && valid_value(mem_rsp_data[127:96]);
    always @(posedge clk) begin
        if (!rst_n || clear) begin
            state<=IDLE; src_region<=0; q8_region<=0; src_offset<=0;
            first_token<=0; token_index<=0; tokens<=0; block_index<=0;
            block_count<=0; first_block<=0; token_offset<=0; row_bytes<=0;
            beat_index<=0; lane<=0; beat_data<=0; record_data<=0;
            done_tag<=0; done_status<=0;
        end else case (state)
            IDLE: if (cfg_valid) begin
                done_tag<=cfg_tag; done_status<=config_status;
                src_region<=cfg_src_region; q8_region<=cfg_q8_region;
                src_offset<=cfg_src_offset; first_token<=cfg_first_token;
                tokens<=cfg_tokens; token_index<=0; block_index<=0; beat_index<=0;
                block_count<=columns[12:5]; first_block<=start_block; token_offset<=0; row_bytes<={columns[14:0],2'b0};
                state<=config_status==0 ? READ_REQ : DONE;
            end
            READ_REQ: if (mem_req_ready) state<=READ_RSP;
            READ_RSP: if (mem_rsp_valid) begin
                if (mem_rsp_status!=0 || mem_rsp_tag!=done_tag || |mem_rsp_data[271:128]) begin
                    done_status<=8'h05; state<=DONE;
                end else if (!values_ok) begin
                    done_status<=8'h04; state<=DONE;
                end else begin
                    beat_data<=mem_rsp_data[127:0]; lane<=0; state<=FEED;
                end
            end
            FEED: if (pack_in_ready) begin
                if (lane!=3) lane<=lane+1'b1;
                else if (beat_index!=7) begin beat_index<=beat_index+1'b1; state<=READ_REQ; end
                else state<=PACK_RSP;
            end
            PACK_RSP: if (pack_out_valid) begin
                if (pack_status!=0) begin done_status<=8'h04; state<=DONE; end
                else begin record_data<={pack_quants,pack_scale}; state<=WRITE_REQ; end
            end
            WRITE_REQ: if (mem_req_ready) state<=WRITE_RSP;
            WRITE_RSP: if (mem_rsp_valid) begin
                if (mem_rsp_status!=0 || mem_rsp_tag!=done_tag || |mem_rsp_data) begin
                    done_status<=8'h05; state<=DONE;
                end else if (block_index+8'd1==block_count && {1'b0,token_index}+1'b1==tokens) state<=DONE;
                else begin
                    beat_index<=0;
                    if (block_index+8'd1==block_count) begin
                        block_index<=0; token_index<=token_index+1'b1;token_offset<=token_offset+row_bytes;
                    end
                    else block_index<=block_index+1'b1;
                    state<=READ_REQ;
                end
            end
            DONE: if (done_ready) state<=IDLE;
            default: state<=IDLE;
        endcase
    end
endmodule
`default_nettype wire
