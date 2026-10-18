`default_nettype none

// Finite Bonsai2-2B raw embedding lookup into flat token-major F32 scratch.
// Reuses the production Q2 row decoder and the same tied M16-tile-major table
// as projection (D2048, vocab248320), with four port streams within each tile.
// The returned row is Hadamard-latent: the
// recipe MUST follow with unsigned normalized H512, then per-channel signs.
// Reader interface is the existing quad-reader client: one128-bit beat on
// port0 per random request. Reader terminal completion precedes decoder stores;
// final completion waits for both reader quiescence and the last scratch ACK.
// Clear cancels scratch (shared clear required) and resets the local decoder,
// while quarantine/read_abort retain external-reader ownership until drained.
module bonsai2_embedding # (parameter integer ADDR_W=40) (
    input wire clk,rst_n,clear,
    input wire cfg_valid,output wire cfg_ready,input wire [31:0] cfg_tag,
    input wire [3:0] cfg_tokens,input wire [255:0] cfg_token_ids,
    input wire [63:0] cfg_table_address,
    input wire [1:0] cfg_destination_region,input wire [16:0] cfg_destination_offset,
    output wire busy,output wire done_valid,input wire done_ready,
    output reg [31:0] done_tag,output reg [7:0] done_status,
    output wire mem_req_valid,input wire mem_req_ready,
    output wire [63:0] mem_req_control,output wire [271:0] mem_req_data,
    input wire mem_rsp_valid,output wire mem_rsp_ready,
    input wire [31:0] mem_rsp_tag,input wire [7:0] mem_rsp_status,input wire [271:0] mem_rsp_data,
    output wire read_cmd_valid,input wire read_cmd_ready,
    output wire [63:0] read_cmd_base_addr,output wire [31:0] read_cmd_port_beats,
    output wire [3:0] read_cmd_port_mask,output wire read_abort,
    input wire [511:0] read_data,input wire read_valid,output wire read_ready,
    input wire read_last,read_error,read_busy,read_done_valid,
    output wire read_done_ready,input wire read_done_error,input wire [7:0] read_done_status
);
    localparam [2:0] IDLE=0,START=1,RUN=2,FAIL=3,CANCEL=4,DONE=5;
    localparam [1:0] RD_IDLE=0,RD_CMD=1,RD_DATA=2,RD_DONE=3;
    reg [2:0] state;
    reg [1:0] read_state;
    reg [3:0] tokens_q;
    reg [255:0] token_ids_q;
    reg [63:0] table_q,read_address_q;
    reg [1:0] destination_region_q;
    reg [16:0] destination_offset_q,write_offset_q;
    reg [127:0] write_data_q;
    reg write_full,write_wait,decoder_finished;
    reg [12:0] emitted;
    wire enabled=rst_n&&!clear;
    wire [17:0] output_extent={14'b0,cfg_tokens}<<13;
    //248320 rows *576 bytes/row; the packed representation has no row padding.
    wire [64:0] table_end={1'b0,cfg_table_address}+65'd143032320;
    reg bad_ids;integer id;
    always @*begin
        bad_ids=0;
        for(id=0;id<8;id=id+1)
            if(id<cfg_tokens ? cfg_token_ids[id*32+:32]>=248320 : cfg_token_ids[id*32+:32]!=0)bad_ids=1;
    end
    wire bad_operands=cfg_tokens==0||cfg_tokens>8||cfg_destination_region[1]||bad_ids||cfg_table_address==0;
    wire bad_alignment=|cfg_table_address[5:0]|| |cfg_destination_offset[3:0];
    wire bad_bounds=(cfg_table_address>>ADDR_W)!=0||table_end>(65'd1<<ADDR_W)||
        {1'b0,cfg_destination_offset}+output_extent>(cfg_destination_region[0]?18'd65536:18'd98304);
    wire [7:0] cfg_status=bad_operands?8'd3:bad_alignment?8'd1:bad_bounds?8'd2:8'd0;
    wire decoder_reset=rst_n&&!clear&&(state==START||state==RUN);
    wire decoder_ready,decoder_busy,decoder_done,decoder_error;
    wire [7:0] decoder_status;
    wire decoder_request,decoder_request_ready,decoder_response_ready;
    wire [63:0] decoder_address;
    wire decoded_valid,decoded_ready,decoded_last;
    wire [2:0] decoded_token;
    wire [11:0] decoded_index;
    wire [127:0] decoded_data;
    wire [8:0] mask_wide=(9'd1<<tokens_q)-1'b1;
    wire [7:0] token_mask=mask_wide[7:0];
    embedding_decode #(.TILE_MAJOR(1)) decoder(.clk(clk),.rst_n(decoder_reset),.clear(1'b0),
        .start_valid(enabled&&state==START),.start_ready(decoder_ready),
        .table_addr(table_q),.q1_blocks(6'd16),.vocab_rows(18'd248320),.weight_fmt(2'd2),
        .token_count(tokens_q),.token_mask(token_mask),.token_ids(token_ids_q),
        .mem_req_valid(decoder_request),.mem_req_ready(decoder_request_ready),.mem_req_addr(decoder_address),
        .mem_rsp_valid(enabled&&state==RUN&&read_state==RD_DATA&&read_valid),.mem_rsp_ready(decoder_response_ready),
        .mem_rsp_data(read_data[127:0]),.mem_rsp_error(read_error||!read_last|| |read_data[511:128]),
        .out_valid(decoded_valid),.out_ready(decoded_ready),.out_token(decoded_token),.out_index(decoded_index),
        .out_data(decoded_data),.out_last(decoded_last),.busy(decoder_busy),.done(decoder_done),.error(decoder_error),.status(decoder_status));
    assign cfg_ready=enabled&&state==IDLE&&!read_busy&&read_cmd_ready;
    assign busy=state!=IDLE||read_busy;
    assign done_valid=enabled&&state==DONE;
    assign read_cmd_valid=enabled&&state==RUN&&read_state==RD_CMD;
    assign read_cmd_base_addr=read_address_q;
    assign read_cmd_port_beats=1;
    assign read_cmd_port_mask=1;
    assign read_abort=clear||state==FAIL||state==CANCEL;
    assign decoder_request_ready=read_cmd_valid&&read_cmd_ready;
    assign read_ready=enabled&&state==RUN&&read_state==RD_DATA&&decoder_response_ready;
    assign read_done_ready=enabled&&state==RUN&&(read_state==RD_DATA||read_state==RD_DONE);
    assign decoded_ready=enabled&&state==RUN&&read_state==RD_IDLE&&!write_full;
    wire decoded_fire=decoded_valid&&decoded_ready;
    wire [12:0] output_packets={tokens_q,9'b0};
    wire bad_frame=decoded_token!=emitted[11:9]||decoded_index!={1'b0,emitted[8:0],2'b0}||
        decoded_last!=(emitted+13'd1==output_packets)||emitted>=output_packets;
    assign mem_req_valid=enabled&&state==RUN&&write_full&&!write_wait;
    assign mem_req_control={3'b0,1'b1,destination_region_q,3'b0,6'b0,write_offset_q,done_tag};
    assign mem_req_data={144'b0,write_data_q};
    assign mem_rsp_ready=enabled&&state==RUN&&write_full&&write_wait;
    wire memory_response=mem_rsp_valid&&mem_rsp_ready;
    wire memory_error=mem_rsp_status!=0||mem_rsp_tag!=done_tag||mem_rsp_data!=0;
    always @(posedge clk)begin
        if(!rst_n)begin
            state<=IDLE;read_state<=RD_IDLE;tokens_q<=0;token_ids_q<=0;table_q<=0;read_address_q<=0;
            destination_region_q<=0;destination_offset_q<=0;write_offset_q<=0;write_data_q<=0;
            write_full<=0;write_wait<=0;decoder_finished<=0;emitted<=0;done_tag<=0;done_status<=0;
        end else if(clear)begin
            state<=CANCEL;read_state<=RD_IDLE;write_full<=0;write_wait<=0;decoder_finished<=0;emitted<=0;done_status<=0;
        end else begin
            case(state)
                IDLE:if(cfg_valid&&cfg_ready)begin
                    tokens_q<=cfg_tokens;token_ids_q<=cfg_token_ids;table_q<=cfg_table_address;
                    destination_region_q<=cfg_destination_region;destination_offset_q<=cfg_destination_offset;
                    done_tag<=cfg_tag;done_status<=cfg_status;write_full<=0;write_wait<=0;decoder_finished<=0;emitted<=0;
                    read_state<=RD_IDLE;state<=cfg_status==0?START:DONE;
                end
                START:if(decoder_ready)state<=RUN;
                RUN:begin
                    case(read_state)
                        RD_IDLE:if(decoder_request&&!write_full)begin read_address_q<=decoder_address;read_state<=RD_CMD;end
                        RD_CMD:if(read_cmd_valid&&read_cmd_ready)read_state<=RD_DATA;
                        RD_DATA:if(read_valid&&read_ready)read_state<=RD_DONE;
                        RD_DONE:if(read_done_valid)read_state<=RD_IDLE;
                    endcase
                    if(decoded_fire)begin
                        if(bad_frame)begin done_status<=6;state<=FAIL;end
                        else begin
                            write_data_q<=decoded_data;
                            write_offset_q<=destination_offset_q+{emitted,4'b0};
                            write_full<=1;write_wait<=0;emitted<=emitted+1'b1;
                        end
                    end
                    if(mem_req_valid&&mem_req_ready)write_wait<=1;
                    if(memory_response)begin
                        write_full<=0;write_wait<=0;
                        if(memory_error)begin done_status<=5;state<=FAIL;end
                    end
                    if(decoder_done)begin
                        if(decoder_error)begin done_status<=8'h10|decoder_status;state<=FAIL;end
                        else decoder_finished<=1;
                    end
                    if(read_done_valid&&read_done_ready)begin
                        read_state<=RD_IDLE;
                        if(read_done_error||(read_state==RD_DATA&&!(read_valid&&read_ready)))begin
                            done_status<=8'h20|(read_done_error?(read_done_status==0?8'd1:read_done_status):8'd2);
                            state<=FAIL;
                        end
                    end
                    if(decoder_finished&&!decoder_busy&&!write_full&&read_state==RD_IDLE&&!read_busy)begin
                        done_status<=emitted==output_packets?8'd0:8'd6;state<=DONE;
                    end
                end
                // No scratch request is outstanding on local failure: reads
                // finish before stores, and decoder progress waits on stores.
                FAIL:if(!read_busy)begin read_state<=RD_IDLE;write_full<=0;write_wait<=0;state<=DONE;end
                CANCEL:if(!read_busy)begin read_state<=RD_IDLE;state<=IDLE;end
                DONE:if(done_ready)state<=IDLE;
                default:begin done_status<=6;state<=FAIL;end
            endcase
        end
    end
endmodule
`default_nettype wire
