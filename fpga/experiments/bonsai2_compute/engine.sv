`default_nettype none

// Four explicit experimental compute commands, serial ownership, no allocator
// or graph compiler. Host scratch accesses and arithmetic commands cannot overlap.
// Descriptor fields are captured by each service at the command handshake.
// Operation0=RMS2048,1=FWHT512,2=PACK2048,3=Q2 bounded row range.
module bonsai2_compute #(
    // Compile-time experiment only: the software command/layout is identical.
    parameter FWHT_TILE = 0,
    parameter EXTENDED_Q8 = 0,
    parameter EXTENDED_NORM = 0,
    parameter NATIVE_Q8 = 0
) (
    input wire clk, input wire rst_n, input wire clear,
    input wire cfg_valid, output wire cfg_ready,
    input wire [1:0] cfg_op, input wire [31:0] cfg_tag,
    input wire [3:0] cfg_tokens, input wire [31:0] cfg_epsilon,
    input wire [15:0] cfg_columns,
    input wire [14:0] cfg_rows,
    input wire [7:0] cfg_first_block,
    input wire cfg_l2,
    input wire [1:0] cfg_source_region, cfg_destination_region, cfg_aux_region,
    input wire [16:0] cfg_source_offset, cfg_destination_offset, cfg_aux_offset,
    input wire [16:0] cfg_output_stride,
    input wire [2:0] cfg_first_token,
    output wire busy, output wire done_valid, input wire done_ready,
    output wire [31:0] done_tag, output wire [7:0] done_status,
    input wire weight_valid, output wire weight_ready,
    input wire [511:0] weight_data, input wire weight_last, weight_error,
    input wire host_req_valid, output wire host_req_ready,
    input wire [63:0] host_req_control, input wire [271:0] host_req_data,
    output wire host_rsp_valid, input wire host_rsp_ready,
    output wire [31:0] host_rsp_tag, output wire [7:0] host_rsp_status,
    output wire [271:0] host_rsp_data,
    output wire mem_req_valid, input wire mem_req_ready,
    output wire [63:0] mem_req_control, output wire [271:0] mem_req_data,
    input wire mem_rsp_valid, output wire mem_rsp_ready,
    input wire [31:0] mem_rsp_tag, input wire [7:0] mem_rsp_status,
    input wire [271:0] mem_rsp_data,
    output wire q8_rd_req_valid, input wire q8_rd_req_ready,
    output wire q8_rd_req_wave, output wire [8:0] q8_rd_req_addr,
    input wire q8_rd_rsp_valid, output wire q8_rd_rsp_ready,
    input wire [1087:0] q8_rd_rsp_data
);
    localparam [1:0] IDLE=0, HOST=1, COMPUTE=2, REJECT=3;
    reg [1:0] state, owner;
    reg [31:0] rejected_tag;
    wire enabled=rst_n && !clear;
    wire descriptor_ok=(cfg_op!=1 || cfg_tokens==1) &&
        (cfg_op!=2 || cfg_destination_offset==0) &&
        (cfg_op!=3 || (cfg_source_offset==0 && cfg_first_token==0 && cfg_destination_region==0));
    wire [3:0] start, ready, service_busy, finish, finish_ready;
    wire [31:0] tag[0:3];
    wire [7:0] status[0:3];
    wire [3:0] request, request_ready, response, response_ready;
    wire [63:0] control[0:3];
    wire [271:0] data[0:3];
    assign cfg_ready=enabled && state==IDLE && !host_req_valid && ready[cfg_op];
    assign busy=state!=IDLE;
    assign done_valid=enabled && (state==REJECT || (state==COMPUTE && finish[owner]));
    assign done_tag=state==REJECT ? rejected_tag : tag[owner];
    assign done_status=state==REJECT ? 8'd3 : status[owner];
    assign host_req_ready=enabled && state==IDLE && mem_req_ready;
    assign host_rsp_valid=enabled && state==HOST && mem_rsp_valid;
    assign host_rsp_tag=mem_rsp_tag;
    assign host_rsp_status=mem_rsp_status;
    assign host_rsp_data=mem_rsp_data;
    assign mem_req_valid=enabled && (state==IDLE ? host_req_valid : state==COMPUTE ? request[owner] : 1'b0);
    assign mem_req_control=state==COMPUTE ? control[owner] : host_req_control;
    assign mem_req_data=state==COMPUTE ? data[owner] : host_req_data;
    assign mem_rsp_ready=enabled && (state==HOST ? host_rsp_ready : state==COMPUTE ? response_ready[owner] : 1'b0);
    genvar i;
    generate for(i=0;i<4;i=i+1) begin : services
        assign start[i]=cfg_valid && cfg_ready && descriptor_ok && cfg_op==i;
        assign finish_ready[i]=enabled && state==COMPUTE && owner==i && done_ready;
        assign request_ready[i]=enabled && state==COMPUTE && owner==i && mem_req_ready;
        assign response[i]=enabled && state==COMPUTE && owner==i && mem_rsp_valid;
    end endgenerate
    always @(posedge clk) begin
        if(!rst_n || clear) begin state<=IDLE; owner<=0; rejected_tag<=0; end
        else case(state)
            IDLE: begin
                if(host_req_valid && host_req_ready) state<=HOST;
                else if(cfg_valid && cfg_ready) begin
                    owner<=cfg_op; rejected_tag<=cfg_tag;
                    state<=descriptor_ok ? COMPUTE : REJECT;
                end
            end
            HOST: if(host_rsp_valid && host_rsp_ready) state<=IDLE;
            COMPUTE: if(done_valid && done_ready) state<=IDLE;
            REJECT: if(done_ready) state<=IDLE;
            default: state<=IDLE;
        endcase
    end

    bonsai2_norm #(.EXTENDED_NORM(EXTENDED_NORM)) norm (
        .clk(clk),.rst_n(rst_n),.clear(clear),.cfg_valid(start[0]),.cfg_ready(ready[0]),
        .cfg_tag(cfg_tag),.cfg_tokens(cfg_tokens),.cfg_epsilon(cfg_epsilon),
        .cfg_columns(cfg_columns),.cfg_l2(cfg_l2),
        .cfg_source_region(cfg_source_region),.cfg_source_offset(cfg_source_offset),
        .cfg_destination_region(cfg_destination_region),.cfg_destination_offset(cfg_destination_offset),
        .cfg_gamma_region(cfg_aux_region),.cfg_gamma_offset(cfg_aux_offset),
        .busy(service_busy[0]),.done_valid(finish[0]),.done_ready(finish_ready[0]),
        .done_tag(tag[0]),.done_status(status[0]),
        .mem_req_valid(request[0]),.mem_req_ready(request_ready[0]),
        .mem_req_control(control[0]),.mem_req_data(data[0]),
        .mem_rsp_valid(response[0]),.mem_rsp_ready(response_ready[0]),
        .mem_rsp_tag(mem_rsp_tag),.mem_rsp_status(mem_rsp_status),.mem_rsp_data(mem_rsp_data)
    );
    generate if (FWHT_TILE) begin : tiled_rotation
    bonsai2_fwht512_tile fwht (
        .clk(clk),.rst_n(rst_n),.clear(clear),.cfg_valid(start[1]),.cfg_ready(ready[1]),
        .cfg_tag(cfg_tag),
        .cfg_source_region(cfg_source_region),.cfg_source_offset(cfg_source_offset),
        .cfg_destination_region(cfg_destination_region),.cfg_destination_offset(cfg_destination_offset),
        .cfg_signs_region(cfg_aux_region),.cfg_signs_offset(cfg_aux_offset),
        .busy(service_busy[1]),.done_valid(finish[1]),.done_ready(finish_ready[1]),
        .done_tag(tag[1]),.done_status(status[1]),
        .mem_req_valid(request[1]),.mem_req_ready(request_ready[1]),
        .mem_req_control(control[1]),.mem_req_data(data[1]),
        .mem_rsp_valid(response[1]),.mem_rsp_ready(response_ready[1]),
        .mem_rsp_tag(mem_rsp_tag),.mem_rsp_status(mem_rsp_status),.mem_rsp_data(mem_rsp_data)
    );
    end else begin : scratch_rotation
    bonsai2_fwht512 fwht (
        .clk(clk),.rst_n(rst_n),.clear(clear),.cfg_valid(start[1]),.cfg_ready(ready[1]),
        .cfg_tag(cfg_tag),
        .cfg_source_region(cfg_source_region),.cfg_source_offset(cfg_source_offset),
        .cfg_destination_region(cfg_destination_region),.cfg_destination_offset(cfg_destination_offset),
        .cfg_signs_region(cfg_aux_region),.cfg_signs_offset(cfg_aux_offset),
        .busy(service_busy[1]),.done_valid(finish[1]),.done_ready(finish_ready[1]),
        .done_tag(tag[1]),.done_status(status[1]),
        .mem_req_valid(request[1]),.mem_req_ready(request_ready[1]),
        .mem_req_control(control[1]),.mem_req_data(data[1]),
        .mem_rsp_valid(response[1]),.mem_rsp_ready(response_ready[1]),
        .mem_rsp_tag(mem_rsp_tag),.mem_rsp_status(mem_rsp_status),.mem_rsp_data(mem_rsp_data)
    );
    end endgenerate
    bonsai2_pack #(.EXTENDED_Q8(EXTENDED_Q8)) pack (
        .clk(clk),.rst_n(rst_n),.clear(clear),.cfg_valid(start[2]),.cfg_ready(ready[2]),
        .cfg_tag(cfg_tag),.cfg_tokens(cfg_tokens),.cfg_columns(cfg_columns),.cfg_first_block(cfg_first_block),
        .cfg_src_region(cfg_source_region),.cfg_src_offset(cfg_source_offset),
        .cfg_q8_region(cfg_destination_region),.cfg_first_token(cfg_first_token),
        .busy(service_busy[2]),.done_valid(finish[2]),.done_ready(finish_ready[2]),
        .done_tag(tag[2]),.done_status(status[2]),
        .mem_req_valid(request[2]),.mem_req_ready(request_ready[2]),
        .mem_req_control(control[2]),.mem_req_data(data[2]),
        .mem_rsp_valid(response[2]),.mem_rsp_ready(response_ready[2]),
        .mem_rsp_tag(mem_rsp_tag),.mem_rsp_status(mem_rsp_status),.mem_rsp_data(mem_rsp_data)
    );
    wire projection_weight_ready;
    assign weight_ready=enabled && state==COMPUTE && owner==3 && projection_weight_ready;
    wire projection_q8_req,projection_q8_rsp_ready;
    wire owns_native=enabled && state==COMPUTE && owner==3;
    assign q8_rd_req_valid=owns_native && projection_q8_req;
    assign q8_rd_rsp_ready=owns_native && projection_q8_rsp_ready;
    bonsai2_projection #(.EXTENDED_Q8(EXTENDED_Q8),.NATIVE_Q8(NATIVE_Q8)) projection (
        .clk(clk),.rst_n(rst_n),.clear(clear),.cfg_valid(start[3]),.cfg_ready(ready[3]),
        .cfg_tag(cfg_tag),.cfg_tokens(cfg_tokens),.cfg_columns(cfg_columns),.cfg_rows(cfg_rows),.cfg_q8_region(cfg_source_region),
        .cfg_output_base(cfg_destination_offset),.cfg_output_stride(cfg_output_stride),
        .busy(service_busy[3]),.done_valid(finish[3]),.done_ready(finish_ready[3]),
        .done_tag(tag[3]),.done_status(status[3]),
        .weight_valid(weight_valid && state==COMPUTE && owner==3),.weight_ready(projection_weight_ready),
        .weight_data(weight_data),.weight_last(weight_last),.weight_error(weight_error),
        .q8_rd_req_valid(projection_q8_req),.q8_rd_req_ready(owns_native && q8_rd_req_ready),
        .q8_rd_req_wave(q8_rd_req_wave),.q8_rd_req_addr(q8_rd_req_addr),
        .q8_rd_rsp_valid(owns_native && q8_rd_rsp_valid),.q8_rd_rsp_ready(projection_q8_rsp_ready),
        .q8_rd_rsp_data(q8_rd_rsp_data),
        .mem_req_valid(request[3]),.mem_req_ready(request_ready[3]),
        .mem_req_control(control[3]),.mem_req_data(data[3]),
        .mem_rsp_valid(response[3]),.mem_rsp_ready(response_ready[3]),
        .mem_rsp_tag(mem_rsp_tag),.mem_rsp_status(mem_rsp_status),.mem_rsp_data(mem_rsp_data)
    );
endmodule
`default_nettype wire
