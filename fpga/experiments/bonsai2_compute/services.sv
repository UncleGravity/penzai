`default_nettype none

// Exclusive scratch ownership around one existing compute/projection fabric.
// The public command is the canonical record decoded upstream. The legacy
// typed fields below are only a transitional adapter for core ops0..3; ops6..12
// consume the six-view/eight-parameter record fields directly. There is no
// second arena, DMA engine, weight reader, host queue or projection datapath.
// All children capture descriptors on admission. Completion keeps ownership
// until consumed; no child can lend its scratch response to the next command.
module bonsai2_services #(parameter NATIVE_Q8 = 0, parameter LOCAL_STREAM=0) (
    input wire clk,rst_n,clear,
    input wire cfg_valid,output wire cfg_ready,output wire cfg_available,
    input wire [7:0] cfg_op,input wire [31:0] cfg_tag,
    input wire [3:0] cfg_tokens,input wire [15:0] cfg_columns,input wire cfg_l2,
    input wire [31:0] cfg_epsilon,
    input wire [1:0] cfg_source_region,cfg_destination_region,cfg_aux_region,
    input wire [16:0] cfg_source_offset,cfg_destination_offset,cfg_aux_offset,
    input wire [16:0] cfg_output_stride,input wire [2:0] cfg_first_token,
    input wire [7:0] cfg_first_block,
    input wire [11:0] cfg_regions,input wire [101:0] cfg_offsets,
    input wire [255:0] cfg_parameters,input wire [255:0] cfg_addresses,
    output wire busy,output wire done_valid,input wire done_ready,
    output wire [31:0] done_tag,output wire [7:0] done_status,
    input wire weight_valid,output wire weight_ready,
    input wire [511:0] weight_data,input wire weight_last,weight_error,
    output wire read_cmd_valid,input wire read_cmd_ready,
    output wire [63:0] read_cmd_base_addr,output wire [31:0] read_cmd_port_beats,
    output wire [3:0] read_cmd_port_mask,output wire read_abort,
    input wire [511:0] read_data,input wire read_valid,output wire read_ready,
    input wire read_last,read_error,read_busy,read_done_valid,
    output wire read_done_ready,input wire read_done_error,input wire [7:0] read_done_status,
    input wire host_req_valid,output wire host_req_ready,
    input wire [63:0] host_req_control,input wire [271:0] host_req_data,
    output wire host_rsp_valid,input wire host_rsp_ready,
    output wire [31:0] host_rsp_tag,output wire [7:0] host_rsp_status,
    output wire [271:0] host_rsp_data,
    output wire mem_req_valid,input wire mem_req_ready,
    output wire [63:0] mem_req_control,output wire [271:0] mem_req_data,
    input wire mem_rsp_valid,output wire mem_rsp_ready,
    input wire [31:0] mem_rsp_tag,input wire [7:0] mem_rsp_status,input wire [271:0] mem_rsp_data,
    output wire stream_cfg_valid,input wire stream_cfg_ready,
    output wire stream_cfg_write,output wire [1:0] stream_cfg_region,
    output wire [16:0] stream_cfg_offset,stream_cfg_bytes,output wire [31:0] stream_cfg_tag,
    output wire stream_abort,
    output wire stream_wvalid,stream_wlast,input wire stream_wready,output wire [127:0] stream_wdata,
    input wire stream_rvalid,stream_rlast,output wire stream_rready,input wire [127:0] stream_rdata,
    input wire stream_done_valid,output wire stream_done_ready,
    input wire [31:0] stream_done_tag,input wire [7:0] stream_done_status,
    input wire [16:0] stream_done_bytes,input wire stream_busy,
    output wire q8_rd_req_valid, input wire q8_rd_req_ready,
    output wire q8_rd_req_wave, output wire [8:0] q8_rd_req_addr,
    input wire q8_rd_rsp_valid, output wire q8_rd_rsp_ready,
    input wire [1087:0] q8_rd_rsp_data
);
    localparam [1:0] IDLE=0,ACTIVE=1,REJECT=2,CHECKED=3;
    reg [1:0] state;reg [2:0] owner;
    reg checked_ok,checked_known;
    reg [31:0] rejected_tag;
    wire enabled=rst_n && !clear;
    wire core_op=cfg_op<=3;
    wire known_op=core_op || (cfg_op>=6 && cfg_op<=12);
    // Extra op6..12 maps to the seven consecutive child owners1..7.
    wire [2:0] proposed_owner=core_op?3'd0:(cfg_op[2:0]-3'd5);
    wire common_extra=cfg_first_token==0 && cfg_first_block==0 && !cfg_l2 && cfg_epsilon==0 && cfg_output_stride==0;
    wire vector_schema=cfg_tokens==1 && cfg_columns[15:11]==0 && cfg_parameters[31:0]<=2 && cfg_parameters[255:32]==0 && cfg_addresses==0;
    wire gdn_schema=cfg_tokens==1 && cfg_columns==0 && cfg_parameters[255:4]==0 && cfg_addresses==0;
    wire elementwise_schema=cfg_tokens==1 && !cfg_columns[15] && cfg_parameters[31:0]<=4 && cfg_parameters[255:32]==0 &&
        cfg_regions[11:6]==0 && cfg_offsets[101:51]==0 && cfg_addresses==0;
    wire rope_schema=cfg_columns==256 && cfg_parameters[31:4]==0 && cfg_parameters[255:49]==0 &&
        cfg_regions[11:6]==0 && cfg_offsets[101:51]==0 && cfg_addresses==0;
    wire embedding_schema=cfg_columns==2048 && cfg_regions[1:0]==0 && cfg_offsets[16:0]==0 &&
        cfg_regions[11:4]==0 && cfg_offsets[101:34]==0 && cfg_addresses[255:64]==0;
    wire attention_schema=cfg_columns==256 && cfg_parameters[255:17]==0 && cfg_addresses[255:128]==0 &&
        cfg_regions[11:4]==0 && cfg_offsets[101:34]==0;
    wire convert_schema=cfg_tokens==1 && cfg_parameters==0 && cfg_addresses==0 && cfg_regions[11:4]==0 && cfg_offsets[101:34]==0;
    wire selected_schema=cfg_op==6?vector_schema:cfg_op==7?gdn_schema:cfg_op==8?elementwise_schema:
        cfg_op==9?rope_schema:cfg_op==10?embedding_schema:cfg_op==11?attention_schema:convert_schema;
    // Validate the complete canonical p1 before narrowing the child row count.
    wire projection_rows_ok=cfg_parameters[63:32]>=32'd16 &&
        cfg_parameters[63:32]<=32'd16384 && cfg_parameters[35:32]==0;
    wire descriptor_ok=known_op && (core_op ? (cfg_op!=3 || projection_rows_ok) :
        (common_extra && selected_schema));
    wire [7:0] start,ready,child_busy,finish,finish_ready;
    wire [31:0] tag[0:7];wire [7:0] status[0:7];
    wire [7:0] request,request_ready,response,response_ready;
    wire [63:0] control[0:7];wire [271:0] data[0:7];
    wire core_host_ready,core_host_response;
    wire idle_host=enabled && state==IDLE && !(|child_busy[7:1]);
    wire [2:0] memory_owner=state==ACTIVE?owner:3'd0;
    // Availability and acceptance are separate. The upstream producer holds
    // valid and its descriptor until ready. During that wait we register only
    // the validation verdict; the selected child captures the held descriptor
    // on the eventual handshake. No duplicate descriptor storage is needed.
    // Host ownership wins before checking starts. CHECKED then reserves the
    // router until acceptance or CLEAR. Unknown opcodes do not await a child.
    assign cfg_available=idle_host && !host_req_valid && !child_busy[0];
    assign cfg_ready=enabled && state==CHECKED && (!checked_known || ready[owner]);
    assign busy=state!=IDLE || (|child_busy);
    assign done_valid=enabled && (state==REJECT || (state==ACTIVE && finish[owner]));
    assign done_tag=state==REJECT?rejected_tag:tag[owner];
    assign done_status=state==REJECT?8'd3:status[owner];
    assign host_req_ready=idle_host && core_host_ready;
    assign host_rsp_valid=idle_host && core_host_response;
    assign mem_req_valid=enabled && state!=REJECT && request[memory_owner];
    assign mem_req_control=control[memory_owner];assign mem_req_data=data[memory_owner];
    assign mem_rsp_ready=enabled && state!=REJECT && response_ready[memory_owner];
    genvar i;
    generate for(i=0;i<8;i=i+1)begin:ownership
        assign start[i]=cfg_valid && cfg_ready && checked_ok && owner==i;
        assign finish_ready[i]=enabled && state==ACTIVE && owner==i && done_ready;
        assign request_ready[i]=enabled && state!=REJECT && memory_owner==i && mem_req_ready;
        assign response[i]=enabled && state!=REJECT && memory_owner==i && mem_rsp_valid;
    end endgenerate
    always @(posedge clk)begin
        if(!rst_n || clear)begin state<=IDLE;owner<=0;rejected_tag<=0;checked_ok<=0;checked_known<=0;end
        else case(state)
            IDLE:if(cfg_valid && cfg_available)begin
                owner<=proposed_owner;rejected_tag<=cfg_tag;
                checked_ok<=descriptor_ok;checked_known<=known_op;state<=CHECKED;
            end
            CHECKED:if(cfg_valid && cfg_ready)state<=checked_ok?ACTIVE:REJECT;
            ACTIVE:if(done_valid && done_ready)state<=IDLE;
            REJECT:if(done_ready)state<=IDLE;
            default:state<=IDLE;
        endcase
    end

    wire [1:0] reader_command,reader_abort,reader_ready,reader_done_ready;
    wire [63:0] reader_address[0:1];wire [31:0] reader_beats[0:1];wire [3:0] reader_mask[0:1];
    wire owns_reader=state==ACTIVE && (owner==5 || owner==6);
    wire selected_reader=owner==6;
    assign read_cmd_valid=enabled && owns_reader && reader_command[selected_reader];
    assign read_cmd_base_addr=reader_address[selected_reader];assign read_cmd_port_beats=reader_beats[selected_reader];
    assign read_cmd_port_mask=reader_mask[selected_reader];
    assign read_abort=clear || (owns_reader && reader_abort[selected_reader]);
    assign read_ready=enabled && owns_reader && reader_ready[selected_reader];
    assign read_done_ready=enabled && owns_reader && reader_done_ready[selected_reader];
    wire core_q8_req,core_q8_rsp_ready;
    wire owns_native=enabled && state==ACTIVE && owner==0;
    assign q8_rd_req_valid=owns_native && core_q8_req;
    assign q8_rd_rsp_ready=owns_native && core_q8_rsp_ready;
    bonsai2_compute #(.FWHT_TILE(1),.EXTENDED_Q8(1),.EXTENDED_NORM(1),.NATIVE_Q8(NATIVE_Q8)) core(
        .clk(clk),.rst_n(rst_n),.clear(clear),.cfg_valid(start[0]),.cfg_ready(ready[0]),
        .cfg_op(cfg_op[1:0]),.cfg_tag(cfg_tag),.cfg_tokens(cfg_tokens),.cfg_columns(cfg_columns),
        .cfg_rows(cfg_parameters[46:32]),.cfg_l2(cfg_l2),.cfg_epsilon(cfg_epsilon),
        .cfg_source_region(cfg_source_region),.cfg_destination_region(cfg_destination_region),.cfg_aux_region(cfg_aux_region),
        .cfg_source_offset(cfg_source_offset),.cfg_destination_offset(cfg_destination_offset),.cfg_aux_offset(cfg_aux_offset),
        .cfg_output_stride(cfg_output_stride),.cfg_first_token(cfg_first_token),.cfg_first_block(cfg_first_block),
        .busy(child_busy[0]),.done_valid(finish[0]),.done_ready(finish_ready[0]),.done_tag(tag[0]),.done_status(status[0]),
        .weight_valid(enabled && state==ACTIVE && owner==0 && weight_valid),.weight_ready(weight_ready),
        .weight_data(weight_data),.weight_last(weight_last),.weight_error(weight_error),
        .q8_rd_req_valid(core_q8_req),.q8_rd_req_ready(owns_native && q8_rd_req_ready),
        .q8_rd_req_wave(q8_rd_req_wave),.q8_rd_req_addr(q8_rd_req_addr),
        .q8_rd_rsp_valid(owns_native && q8_rd_rsp_valid),.q8_rd_rsp_ready(core_q8_rsp_ready),
        .q8_rd_rsp_data(q8_rd_rsp_data),
        .host_req_valid(idle_host && host_req_valid),.host_req_ready(core_host_ready),.host_req_control(host_req_control),.host_req_data(host_req_data),
        .host_rsp_valid(core_host_response),.host_rsp_ready(idle_host && host_rsp_ready),.host_rsp_tag(host_rsp_tag),.host_rsp_status(host_rsp_status),.host_rsp_data(host_rsp_data),
        .mem_req_valid(request[0]),.mem_req_ready(request_ready[0]),.mem_req_control(control[0]),.mem_req_data(data[0]),
        .mem_rsp_valid(response[0]),.mem_rsp_ready(response_ready[0]),.mem_rsp_tag(mem_rsp_tag),.mem_rsp_status(mem_rsp_status),.mem_rsp_data(mem_rsp_data));
    bonsai2_vector_service vector(
        .clk(clk),.rst_n(rst_n),.clear(clear),.cfg_valid(start[1]),.cfg_ready(ready[1]),.cfg_tag(cfg_tag),
        .cfg_op(cfg_parameters[1:0]),.cfg_channels(cfg_columns[10:0]),.cfg_regions(cfg_regions),.cfg_offsets(cfg_offsets),
        .busy(child_busy[1]),.done_valid(finish[1]),.done_ready(finish_ready[1]),.done_tag(tag[1]),.done_status(status[1]),
        .mem_req_valid(request[1]),.mem_req_ready(request_ready[1]),.mem_req_control(control[1]),.mem_req_data(data[1]),
        .mem_rsp_valid(response[1]),.mem_rsp_ready(response_ready[1]),.mem_rsp_tag(mem_rsp_tag),.mem_rsp_status(mem_rsp_status),.mem_rsp_data(mem_rsp_data));
    generate if(LOCAL_STREAM)begin:stream_gdn
        assign request[2]=0;assign control[2]=0;assign data[2]=0;assign response_ready[2]=0;
        bonsai2_gdn_stream_service gdn(
            .clk(clk),.rst_n(rst_n),.clear(clear),.cfg_valid(start[2]),.cfg_ready(ready[2]),.cfg_tag(cfg_tag),
            .cfg_regions(cfg_regions),.cfg_offsets(cfg_offsets),.cfg_head(cfg_parameters[3:0]),
            .busy(child_busy[2]),.done_valid(finish[2]),.done_ready(finish_ready[2]),.done_tag(tag[2]),.done_status(status[2]),
        .stream_cfg_valid(stream_cfg_valid),
        .stream_cfg_ready(stream_cfg_ready),
        .stream_cfg_write(stream_cfg_write),
        .stream_cfg_region(stream_cfg_region),
        .stream_cfg_offset(stream_cfg_offset),
        .stream_cfg_bytes(stream_cfg_bytes),
        .stream_cfg_tag(stream_cfg_tag),
        .stream_abort(stream_abort),
        .stream_wvalid(stream_wvalid),
        .stream_wlast(stream_wlast),
        .stream_wready(stream_wready),
        .stream_wdata(stream_wdata),
        .stream_rvalid(stream_rvalid),
        .stream_rlast(stream_rlast),
        .stream_rready(stream_rready),
        .stream_rdata(stream_rdata),
        .stream_done_valid(stream_done_valid),
        .stream_done_ready(stream_done_ready),
        .stream_done_tag(stream_done_tag),
        .stream_done_status(stream_done_status),
        .stream_done_bytes(stream_done_bytes),
        .stream_busy(stream_busy));
    end else begin:legacy_gdn
        assign stream_cfg_valid=0;
        assign stream_cfg_write=0;
        assign stream_cfg_region=0;
        assign stream_cfg_offset=0;
        assign stream_cfg_bytes=0;
        assign stream_cfg_tag=0;
        assign stream_abort=0;
        assign stream_wvalid=0;
        assign stream_wlast=0;
        assign stream_wdata=0;
        assign stream_rready=0;
        assign stream_done_ready=0;
    bonsai2_gdn_service #(.SCRATCH_GATES(1)) gdn(
        .clk(clk),.rst_n(rst_n),.clear(clear),.cfg_valid(start[2]),.cfg_ready(ready[2]),.cfg_tag(cfg_tag),
        .cfg_decay(32'd0),.cfg_beta(32'd0),.cfg_gate_head(cfg_parameters[3:0]),
        .cfg_gates_region(cfg_regions[11:10]),.cfg_gates_offset(cfg_offsets[101:85]),
        .cfg_q_region(cfg_regions[1:0]),.cfg_k_region(cfg_regions[3:2]),.cfg_values_region(cfg_regions[5:4]),.cfg_state_region(cfg_regions[7:6]),.cfg_attention_region(cfg_regions[9:8]),
        .cfg_q_offset(cfg_offsets[16:0]),.cfg_k_offset(cfg_offsets[33:17]),.cfg_values_offset(cfg_offsets[50:34]),.cfg_state_offset(cfg_offsets[67:51]),.cfg_attention_offset(cfg_offsets[84:68]),
        .busy(child_busy[2]),.done_valid(finish[2]),.done_ready(finish_ready[2]),.done_tag(tag[2]),.done_status(status[2]),
        .mem_req_valid(request[2]),.mem_req_ready(request_ready[2]),.mem_req_control(control[2]),.mem_req_data(data[2]),
        .mem_rsp_valid(response[2]),.mem_rsp_ready(response_ready[2]),.mem_rsp_tag(mem_rsp_tag),.mem_rsp_status(mem_rsp_status),.mem_rsp_data(mem_rsp_data));
    end endgenerate
    bonsai2_elementwise elementwise(
        .clk(clk),.rst_n(rst_n),.clear(clear),.cfg_valid(start[3]),.cfg_ready(ready[3]),.cfg_tag(cfg_tag),
        .cfg_op(cfg_parameters[2:0]),.cfg_count(cfg_columns[14:0]),
        .cfg_source_region(cfg_regions[1:0]),.cfg_destination_region(cfg_regions[3:2]),.cfg_aux_region(cfg_regions[5:4]),
        .cfg_source_offset(cfg_offsets[16:0]),.cfg_destination_offset(cfg_offsets[33:17]),.cfg_aux_offset(cfg_offsets[50:34]),
        .busy(child_busy[3]),.done_valid(finish[3]),.done_ready(finish_ready[3]),.done_tag(tag[3]),.done_status(status[3]),
        .mem_req_valid(request[3]),.mem_req_ready(request_ready[3]),.mem_req_control(control[3]),.mem_req_data(data[3]),
        .mem_rsp_valid(response[3]),.mem_rsp_ready(response_ready[3]),.mem_rsp_tag(mem_rsp_tag),.mem_rsp_status(mem_rsp_status),.mem_rsp_data(mem_rsp_data));
    bonsai2_rope64 rope(
        .clk(clk),.rst_n(rst_n),.clear(clear),.cfg_valid(start[4]),.cfg_ready(ready[4]),.cfg_tag(cfg_tag),
        .cfg_tokens(cfg_tokens),.cfg_heads(cfg_parameters[3:0]),.cfg_first_position(cfg_parameters[48:32]),
        .cfg_source_region(cfg_regions[1:0]),.cfg_destination_region(cfg_regions[3:2]),.cfg_coeff_region(cfg_regions[5:4]),
        .cfg_source_offset(cfg_offsets[16:0]),.cfg_destination_offset(cfg_offsets[33:17]),.cfg_coeff_offset(cfg_offsets[50:34]),
        .busy(child_busy[4]),.done_valid(finish[4]),.done_ready(finish_ready[4]),.done_tag(tag[4]),.done_status(status[4]),
        .mem_req_valid(request[4]),.mem_req_ready(request_ready[4]),.mem_req_control(control[4]),.mem_req_data(data[4]),
        .mem_rsp_valid(response[4]),.mem_rsp_ready(response_ready[4]),.mem_rsp_tag(mem_rsp_tag),.mem_rsp_status(mem_rsp_status),.mem_rsp_data(mem_rsp_data));
    bonsai2_embedding embedding(
        .clk(clk),.rst_n(rst_n),.clear(clear),.cfg_valid(start[5]),.cfg_ready(ready[5]),.cfg_tag(cfg_tag),
        .cfg_tokens(cfg_tokens),.cfg_token_ids(cfg_parameters),.cfg_table_address(cfg_addresses[63:0]),
        .cfg_destination_region(cfg_regions[3:2]),.cfg_destination_offset(cfg_offsets[33:17]),
        .busy(child_busy[5]),.done_valid(finish[5]),.done_ready(finish_ready[5]),.done_tag(tag[5]),.done_status(status[5]),
        .mem_req_valid(request[5]),.mem_req_ready(request_ready[5]),.mem_req_control(control[5]),.mem_req_data(data[5]),
        .mem_rsp_valid(response[5]),.mem_rsp_ready(response_ready[5]),.mem_rsp_tag(mem_rsp_tag),.mem_rsp_status(mem_rsp_status),.mem_rsp_data(mem_rsp_data),
        .read_cmd_valid(reader_command[0]),.read_cmd_ready(read_cmd_ready),.read_cmd_base_addr(reader_address[0]),
        .read_cmd_port_beats(reader_beats[0]),.read_cmd_port_mask(reader_mask[0]),.read_abort(reader_abort[0]),
        .read_data(read_data),.read_valid(owns_reader && !selected_reader && read_valid),.read_ready(reader_ready[0]),
        .read_last(read_last),.read_error(read_error),.read_busy(read_busy),
        .read_done_valid(owns_reader && !selected_reader && read_done_valid),.read_done_ready(reader_done_ready[0]),
        .read_done_error(read_done_error),.read_done_status(read_done_status));
    bonsai2_attention attention(
        .clk(clk),.rst_n(rst_n),.clear(clear),.cfg_valid(start[6]),.cfg_ready(ready[6]),.cfg_tag(cfg_tag),
        .cfg_tokens(cfg_tokens),.cfg_history_tokens(cfg_parameters[16:0]),
        .cfg_source_region(cfg_regions[1:0]),.cfg_destination_region(cfg_regions[3:2]),
        .cfg_source_offset(cfg_offsets[16:0]),.cfg_destination_offset(cfg_offsets[33:17]),
        .cfg_k_address(cfg_addresses[63:0]),.cfg_v_address(cfg_addresses[127:64]),
        .busy(child_busy[6]),.done_valid(finish[6]),.done_ready(finish_ready[6]),.done_tag(tag[6]),.done_status(status[6]),
        .mem_req_valid(request[6]),.mem_req_ready(request_ready[6]),.mem_req_control(control[6]),.mem_req_data(data[6]),
        .mem_rsp_valid(response[6]),.mem_rsp_ready(response_ready[6]),.mem_rsp_tag(mem_rsp_tag),.mem_rsp_status(mem_rsp_status),.mem_rsp_data(mem_rsp_data),
        .read_cmd_valid(reader_command[1]),.read_cmd_ready(read_cmd_ready),.read_cmd_base_addr(reader_address[1]),
        .read_cmd_port_beats(reader_beats[1]),.read_cmd_port_mask(reader_mask[1]),.read_abort(reader_abort[1]),
        .read_data(read_data),.read_valid(owns_reader && selected_reader && read_valid),.read_ready(reader_ready[1]),
        .read_last(read_last),.read_error(read_error),.read_busy(read_busy),
        .read_done_valid(owns_reader && selected_reader && read_done_valid),.read_done_ready(reader_done_ready[1]),
        .read_done_error(read_done_error),.read_done_status(read_done_status));
    bonsai2_convert_f16 convert(
        .clk(clk),.rst_n(rst_n),.clear(clear),.cfg_valid(start[7]),.cfg_ready(ready[7]),.cfg_tag(cfg_tag),.cfg_count(cfg_columns),
        .cfg_source_region(cfg_regions[1:0]),.cfg_destination_region(cfg_regions[3:2]),
        .cfg_source_offset(cfg_offsets[16:0]),.cfg_destination_offset(cfg_offsets[33:17]),
        .busy(child_busy[7]),.done_valid(finish[7]),.done_ready(finish_ready[7]),.done_tag(tag[7]),.done_status(status[7]),
        .mem_req_valid(request[7]),.mem_req_ready(request_ready[7]),.mem_req_control(control[7]),.mem_req_data(data[7]),
        .mem_rsp_valid(response[7]),.mem_rsp_ready(response_ready[7]),.mem_rsp_tag(mem_rsp_tag),.mem_rsp_status(mem_rsp_status),.mem_rsp_data(mem_rsp_data));
endmodule
`default_nettype wire
