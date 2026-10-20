`default_nettype none

// Bounded experimental command/DDR composition, scratch protocol v2. Exactly
// one compute fabric and one arena set are instantiated. No production Qwen3
// datapath, implicit allocator, graph scheduler or second projection engine.
// Opcodes0..3 match bonsai2_compute;4=raw DMA load,5=raw DMA store,
//6=vector,7=GDN,8=elementwise,9=RoPE,10=embedding,11=attention,12=F16.
// Embedding/attention use the same four-port reader with exclusive ownership.
// cfg_external_address names a port-major packed projection
// weight tile or DMA bytes; cfg_byte_count is authoritative only for DMA and
// ignored by compute. Each projection tile contains144/432 beats per port;
// rows p1 selects how many contiguous M16 tiles are streamed in one command.
// The caller supplies all weight-row bindings and the ordered finite recipe.
//
// All descriptors are captured at admission. Child completion is consumed into
// a joint held result only after scratch ownership and both AXI islands drain.
// On failure, accepted writes are not rolled back. Clear cancels completion and
// scratch responses, but old AXI ownership quarantines host/config until drain.
// Status0 success;1..7 compute status;0x1x DMA status;0x2x weight-reader status;
//0x80 invalid opcode,0x81 invalid full weight range,0x82 internal child tag.
module bonsai2_system #(parameter integer ADDR_W=40, parameter NATIVE_Q8=1, parameter LOCAL_STREAM=0) (
    input wire clk,rst_n,clear,
    output wire [31:0] protocol_version,
    input wire cfg_valid,output wire cfg_ready,
    input wire cfg_parallel,group_hold,
    input wire [7:0] cfg_op,input wire [31:0] cfg_tag,
    input wire [3:0] cfg_tokens,input wire [15:0] cfg_columns,input wire cfg_l2,
    input wire [31:0] cfg_epsilon,
    input wire [1:0] cfg_source_region,cfg_destination_region,cfg_aux_region,
    input wire [16:0] cfg_source_offset,cfg_destination_offset,cfg_aux_offset,
    input wire [16:0] cfg_output_stride,input wire [2:0] cfg_first_token,
    input wire [7:0] cfg_first_block,
    input wire [11:0] cfg_regions,input wire [101:0] cfg_offsets,
    input wire [255:0] cfg_parameters,input wire [255:0] cfg_addresses,
    input wire [63:0] cfg_external_address,input wire [16:0] cfg_byte_count,
    output wire busy,output wire done_valid,input wire done_ready,
    output wire [31:0] done_tag,output wire [7:0] done_status,
    input wire host_req_valid,output wire host_req_ready,
    input wire [63:0] host_req_control,input wire [271:0] host_req_data,
    output wire host_rsp_valid,input wire host_rsp_ready,
    output wire [31:0] host_rsp_tag,output wire [7:0] host_rsp_status,
    output wire [271:0] host_rsp_data,
    output wire [4*ADDR_W-1:0] m_axi_weight_araddr,
    output wire [31:0] m_axi_weight_arlen,output wire [11:0] m_axi_weight_arsize,
    output wire [7:0] m_axi_weight_arburst,
    output wire [3:0] m_axi_weight_arvalid,input wire [3:0] m_axi_weight_arready,
    input wire [511:0] m_axi_weight_rdata,input wire [7:0] m_axi_weight_rresp,
    input wire [3:0] m_axi_weight_rlast,m_axi_weight_rvalid,
    output wire [3:0] m_axi_weight_rready,
    output wire [ADDR_W-1:0] m_axi_dma_araddr,
    output wire [7:0] m_axi_dma_arlen,output wire [2:0] m_axi_dma_arsize,
    output wire [1:0] m_axi_dma_arburst,
    output wire m_axi_dma_arvalid,input wire m_axi_dma_arready,
    input wire [127:0] m_axi_dma_rdata,input wire [1:0] m_axi_dma_rresp,
    input wire m_axi_dma_rlast,m_axi_dma_rvalid,output wire m_axi_dma_rready,
    output wire [ADDR_W-1:0] m_axi_dma_awaddr,
    output wire [7:0] m_axi_dma_awlen,output wire [2:0] m_axi_dma_awsize,
    output wire [1:0] m_axi_dma_awburst,
    output wire m_axi_dma_awvalid,input wire m_axi_dma_awready,
    output wire [127:0] m_axi_dma_wdata,output wire [15:0] m_axi_dma_wstrb,
    output wire m_axi_dma_wlast,m_axi_dma_wvalid,input wire m_axi_dma_wready,
    input wire [1:0] m_axi_dma_bresp,input wire m_axi_dma_bvalid,
    output wire m_axi_dma_bready
);
    localparam [1:0] IDLE=0,START=1,RUN=2,DONE=3;
    localparam [2:0] SIZE=4,VALIDATE=5;
    reg [2:0] state_q;
    reg [1:0] parallel_state;
    reg completion_locked,completion_owner;
    wire completion_dma=completion_locked?completion_owner:parallel_state==DONE;
    reg [31:0] parallel_tag;reg [7:0] parallel_status;
    reg parallel_store;reg [1:0] parallel_region;
    reg [16:0] parallel_offset,parallel_bytes;reg [63:0] parallel_address;
    reg gdn_lease;
    reg [11:0] gdn_regions;reg [101:0] gdn_offsets;
    wire parallel_owner=parallel_state!=IDLE;
    wire proposed_store=cfg_op==5;
    wire [1:0] proposed_region=proposed_store?cfg_source_region:cfg_destination_region;
    wire [16:0] proposed_offset=proposed_store?cfg_source_offset:cfg_destination_offset;
    function automatic [17:0] gdn_bytes(input integer view);
        case(view)0,1:gdn_bytes=512;2,4:gdn_bytes=64;3:gdn_bytes=4096;default:gdn_bytes=128;endcase
    endfunction
    reg parallel_conflict;
    integer view;
    always @*begin
        parallel_conflict=0;
        for(view=0;view<6;view=view+1)if((!proposed_store||view==3||view==4)&&
            proposed_region==gdn_regions[view*2+:2]&&
            {2'd0,proposed_offset}<{2'd0,gdn_offsets[view*17+:17]}+{1'd0,gdn_bytes(view)}&&
            {2'd0,gdn_offsets[view*17+:17]}<{2'd0,proposed_offset}+{2'd0,cfg_byte_count})parallel_conflict=1;
    end
    wire parallel_bad=!(cfg_op==4||cfg_op==5)||parallel_conflict;

    reg [7:0] op_q,status_q;
    reg [31:0] tag_q,epsilon_q;
    reg [3:0] tokens_q;
    reg [15:0] columns_q;
    reg l2_q;
    reg [1:0] source_region_q,destination_region_q,aux_region_q;
    reg [16:0] source_offset_q,destination_offset_q,aux_offset_q,stride_q,byte_count_q;
    reg [2:0] first_token_q;
    reg [7:0] first_block_q;
    reg [11:0] regions_q;
    reg [101:0] offsets_q;
    reg [255:0] parameters_q,addresses_q;
    reg [63:0] external_address_q;
    reg [15:0] weight_kib_q;
    reg [ADDR_W-1:0] weight_tile_address_q;
    reg [10:0] weight_tile_q,weight_tiles_q;
    reg compute_completed_q,dma_completed_q,weights_started_q,weights_completed_q,weights_aborted_q;
    reg inject_weight_error_q;
    wire enabled=rst_n&&!clear;
    wire projection=op_q==8'd3;
    wire dma_owner=op_q==8'd4 || op_q==8'd5;
    wire [31:0] weight_beats=columns_q==16'd6144 ? 32'd432:32'd144;
    // Admission captures the descriptor, then SIZE registers its bounded
    // projection extent before VALIDATE adds the address. Neither stage starts
    // a primary child. Keep p1's full-width check: its bounded tile field alone
    // must never make a noncanonical row count valid.
    wire projection_rows_ok=parameters_q[63:32]>=32'd16 &&
        parameters_q[63:32]<=32'd16384 && parameters_q[35:32]==0;
    wire [15:0] captured_tiles={5'd0,parameters_q[46:36]};
    wire [15:0] short_weight_kib=(captured_tiles<<3)+captured_tiles;
    wire [15:0] long_weight_kib=(short_weight_kib<<1)+short_weight_kib;
    // One carry bit is sufficient for both operands. Small ADDR_W test
    // variants retain all 26 extent bits instead of truncating an invalid span.
    localparam integer WEIGHT_END_W=(ADDR_W>26?ADDR_W:26)+1;
    localparam [WEIGHT_END_W-1:0] WEIGHT_ADDRESS_LIMIT=
        {{(WEIGHT_END_W-1){1'b0}},1'b1}<<ADDR_W;
    wire [WEIGHT_END_W-1:0] proposed_weight_end=
        {{(WEIGHT_END_W-ADDR_W){1'b0}},external_address_q[ADDR_W-1:0]}+
        {{(WEIGHT_END_W-26){1'b0}},weight_kib_q,10'd0};
    wire weight_range_ok=projection_rows_ok && external_address_q!=0 && external_address_q[3:0]==0 &&
        (external_address_q>>ADDR_W)==0 && proposed_weight_end<=WEIGHT_ADDRESS_LIMIT;
    wire [7:0] descriptor_status=op_q>12?8'h80:(projection && !weight_range_ok)?8'h81:
        (op_q>=6 && (byte_count_q!=0 || (op_q!=10 && op_q!=11 && external_address_q!=0)))?8'd3:0;
    localparam [ADDR_W-1:0] SHORT_TILE_BYTES=9216,LONG_TILE_BYTES=27648;
    wire [ADDR_W-1:0] weight_tile_step=columns_q==16'd6144 ? LONG_TILE_BYTES:SHORT_TILE_BYTES;
    wire weight_final_tile=weight_tile_q+11'd1==weight_tiles_q;
    wire [63:0] projection_weight_address={{(64-ADDR_W){1'b0}},weight_tile_address_q};
    assign protocol_version=32'd2;

    wire [1:0] stream_cfg_valid;
    wire [1:0] stream_cfg_ready;
    wire [1:0] stream_cfg_write;
    wire [3:0] stream_cfg_region;
    wire [33:0] stream_cfg_offset;
    wire [33:0] stream_cfg_bytes;
    wire [63:0] stream_cfg_tag;
    wire [1:0] stream_abort;
    wire [1:0] stream_wvalid;
    wire [1:0] stream_wlast;
    wire [1:0] stream_wready;
    wire [255:0] stream_wdata;
    wire [1:0] stream_rvalid;
    wire [1:0] stream_rlast;
    wire [1:0] stream_rready;
    wire [255:0] stream_rdata;
    wire [1:0] stream_done_valid;
    wire [1:0] stream_done_ready;
    wire [63:0] stream_done_tag;
    wire [15:0] stream_done_status;
    wire [33:0] stream_done_bytes;
    wire [1:0] stream_busy;
    wire compute_ready,compute_available,compute_busy,compute_done,compute_done_ready;
    wire [31:0] compute_tag;
    wire [7:0] compute_status;
    wire dma_ready,dma_busy,dma_done,dma_done_ready;
    wire [31:0] dma_tag;
    wire [7:0] dma_status;
    wire weight_cmd_ready,weight_busy,weight_done,weight_done_error;
    wire [7:0] weight_done_status;
    reg weight_abort_q;
    wire host_enabled=enabled && state_q==IDLE && !group_hold && parallel_state==IDLE && dma_ready && weight_cmd_ready && !weight_abort_q;
    // Only a new request consumes idle credit. A captured host response keeps
    // its existing ownership through response backpressure and CLEAR drain.
    wire host_admit=host_enabled && admission_available_q;
    wire compute_host_ready,compute_host_rsp;
    assign host_req_ready=host_admit && compute_host_ready;
    assign host_rsp_valid=host_enabled && compute_host_rsp;
    wire all_idle=compute_available && !compute_busy && dma_ready && !dma_busy &&
        weight_cmd_ready && !weight_busy && !weight_abort_q && stream_busy==0;
    // The private children cannot acquire a new owner while this primary
    // controller is idle, except through the host port or a command accepted
    // here. Cache their idle availability at this boundary instead of routing
    // every child ready signal into the front-end command-register enables.
    // A newly offered host request wins immediately; acceptance consumes the
    // shared credit. Host and command readiness return together after drain.
    // Group/parallel ownership is still checked directly below.
    reg admission_available_q;
    always @(posedge clk)begin
        if(!rst_n||clear)admission_available_q<=0;
        else if(state_q!=IDLE||(host_req_valid&&host_req_ready)||(cfg_valid&&cfg_ready))admission_available_q<=0;
        // Once available, reserve that capacity until an actual acceptance.
        // A held host request must not withdraw its own forwarded valid.
        else if(all_idle)admission_available_q<=1;
    end
    assign cfg_ready=enabled && !host_req_valid && (cfg_parallel?
        (LOCAL_STREAM && group_hold && gdn_lease && parallel_state==IDLE && dma_ready && !dma_busy):
        (state_q==IDLE && admission_available_q && !group_hold && parallel_state==IDLE));
`ifdef VERILATOR
    // A cached credit must never admit over an owner that appeared meanwhile.
    always @(posedge clk)if(enabled&&cfg_ready&&!cfg_parallel)assert(all_idle);
`endif
    assign busy=!enabled || state_q!=IDLE || parallel_owner || group_hold || !admission_available_q;
    assign done_valid=enabled && (state_q==DONE || parallel_state==DONE);
    assign done_tag=completion_dma?parallel_tag:tag_q;
    assign done_status=completion_dma?parallel_status:status_q;
    wire compute_start=enabled && state_q==START && !dma_owner;
    wire dma_start=enabled && ((state_q==START && dma_owner)||parallel_state==START);
    assign compute_done_ready=enabled && state_q==RUN && !dma_owner && !compute_completed_q;
    assign dma_done_ready=enabled && ((state_q==RUN && dma_owner && !dma_completed_q)||parallel_state==RUN);
    wire compute_finish=compute_done && compute_done_ready;
    wire dma_finish=dma_done && dma_done_ready;

    wire compute_req,compute_req_ready,compute_rsp,compute_rsp_ready;
    wire [63:0] compute_control;
    wire [271:0] compute_data;
    wire dma_req,dma_req_ready,dma_rsp,dma_rsp_ready;
    wire [63:0] dma_control;
    wire [271:0] dma_data;
    wire memory_req,memory_ready,memory_rsp,memory_rsp_ready;
    wire [63:0] memory_control;
    wire [271:0] memory_request_data,memory_response_data;
    wire [31:0] memory_tag;
    wire [7:0] memory_status;
    // Streaming DMA owns only the native span port; it never requests this
    // legacy raw port. Keep its state off the compute response/ready path.
    // Legacy DMA still retains raw ownership through held completion/drain.
    wire use_dma=!LOCAL_STREAM && ((state_q!=IDLE && dma_owner)||parallel_owner);
    assign memory_req=use_dma?dma_req:compute_req;
    assign memory_control=use_dma?dma_control:compute_control;
    assign memory_request_data=use_dma?dma_data:compute_data;
    assign memory_rsp_ready=use_dma?dma_rsp_ready:compute_rsp_ready;
    assign dma_req_ready=use_dma&&memory_ready;
    assign compute_req_ready=!use_dma&&memory_ready;
    assign dma_rsp=use_dma&&memory_rsp;
    assign compute_rsp=!use_dma&&memory_rsp;
    wire native_q8_req_valid,native_q8_req_ready,native_q8_req_wave;
    wire [8:0] native_q8_req_addr;
    wire native_q8_rsp_valid,native_q8_rsp_ready;
    wire [1087:0] native_q8_rsp_data;
    wire native_q8_owner=enabled && state_q!=IDLE && projection;
    bonsai2_memory #(.NATIVE_Q8(NATIVE_Q8),.LOCAL_STREAM(LOCAL_STREAM)) memory(.clk(clk),.rst_n(rst_n),.clear(clear),
        .native_q8_owner(native_q8_owner),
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
        .stream_busy(stream_busy),
        .q8_rd_req_valid(native_q8_req_valid),.q8_rd_req_ready(native_q8_req_ready),
        .q8_rd_req_wave(native_q8_req_wave),.q8_rd_req_addr(native_q8_req_addr),
        .q8_rd_rsp_valid(native_q8_rsp_valid),.q8_rd_rsp_ready(native_q8_rsp_ready),.q8_rd_rsp_data(native_q8_rsp_data),
        .req_valid(memory_req),.req_ready(memory_ready),.req_control(memory_control),.req_data(memory_request_data),
        .rsp_valid(memory_rsp),.rsp_ready(memory_rsp_ready),.rsp_tag(memory_tag),.rsp_status(memory_status),.rsp_data(memory_response_data));

    wire compute_weight_ready;
    wire [511:0] weight_data;
    wire weight_valid,weight_ready,weight_last,weight_error;
    wire weight_active=enabled && state_q==RUN && projection && !compute_completed_q;
    wire weight_cmd_valid=weight_active && !weights_started_q && !weights_completed_q &&
        !weights_aborted_q && !compute_done && !inject_weight_error_q && compute_weight_ready;
    wire weight_finish=weight_done && enabled && state_q==RUN && projection;
    wire weight_abort=enabled && state_q==RUN && projection && weights_started_q &&
        !weights_completed_q && !weights_aborted_q && compute_finish &&
        (compute_status!=0 || compute_tag!=tag_q);
    // Capture failure bookkeeping immediately, but keep the shared completion
    // tag/status comparison off the physical readers' abort/ready controls.
    // Any AR accepted before this pulse arrives remains owned by the readers
    // and must drain before all_idle can release the failed command.
    always @(posedge clk)begin
        if(!rst_n || clear)weight_abort_q<=0;
        else weight_abort_q<=weight_abort;
    end
    wire extra_reader=op_q==10 || op_q==11;
    wire service_read_cmd,service_read_abort,service_read_ready,service_read_done_ready;
    wire [63:0] service_read_address;wire [31:0] service_read_beats;wire [3:0] service_read_mask;
    assign weight_ready=extra_reader?service_read_ready:(weight_active && !inject_weight_error_q && compute_weight_ready);
    bonsai2_services #(.NATIVE_Q8(NATIVE_Q8),.LOCAL_STREAM(LOCAL_STREAM)) compute(
        .clk(clk),.rst_n(rst_n),.clear(clear),.cfg_valid(compute_start),.cfg_ready(compute_ready),.cfg_available(compute_available),
        .stream_cfg_valid(stream_cfg_valid[0]),
        .stream_cfg_ready(stream_cfg_ready[0]),
        .stream_cfg_write(stream_cfg_write[0]),
        .stream_cfg_region(stream_cfg_region[0+:2]),
        .stream_cfg_offset(stream_cfg_offset[0+:17]),
        .stream_cfg_bytes(stream_cfg_bytes[0+:17]),
        .stream_cfg_tag(stream_cfg_tag[0+:32]),
        .stream_abort(stream_abort[0]),
        .stream_wvalid(stream_wvalid[0]),
        .stream_wlast(stream_wlast[0]),
        .stream_wready(stream_wready[0]),
        .stream_wdata(stream_wdata[0+:128]),
        .stream_rvalid(stream_rvalid[0]),
        .stream_rlast(stream_rlast[0]),
        .stream_rready(stream_rready[0]),
        .stream_rdata(stream_rdata[0+:128]),
        .stream_done_valid(stream_done_valid[0]),
        .stream_done_ready(stream_done_ready[0]),
        .stream_done_tag(stream_done_tag[0+:32]),
        .stream_done_status(stream_done_status[0+:8]),
        .stream_done_bytes(stream_done_bytes[0+:17]),
        .stream_busy(stream_busy[0]),
        .cfg_op(op_q),.cfg_tag(tag_q),.cfg_tokens(tokens_q),.cfg_columns(columns_q),.cfg_l2(l2_q),.cfg_epsilon(epsilon_q),
        .cfg_source_region(source_region_q),.cfg_destination_region(destination_region_q),.cfg_aux_region(aux_region_q),
        .cfg_source_offset(source_offset_q),.cfg_destination_offset(destination_offset_q),.cfg_aux_offset(aux_offset_q),
        .cfg_output_stride(stride_q),.cfg_first_token(first_token_q),.cfg_first_block(first_block_q),
        .cfg_regions(regions_q),.cfg_offsets(offsets_q),.cfg_parameters(parameters_q),.cfg_addresses(addresses_q),
        .q8_rd_req_valid(native_q8_req_valid),.q8_rd_req_ready(native_q8_req_ready),
        .q8_rd_req_wave(native_q8_req_wave),.q8_rd_req_addr(native_q8_req_addr),
        .q8_rd_rsp_valid(native_q8_rsp_valid),.q8_rd_rsp_ready(native_q8_rsp_ready),.q8_rd_rsp_data(native_q8_rsp_data),
        .busy(compute_busy),.done_valid(compute_done),.done_ready(compute_done_ready),.done_tag(compute_tag),.done_status(compute_status),
        .weight_valid(weight_active && (inject_weight_error_q || weight_valid)),.weight_ready(compute_weight_ready),
        .weight_data(inject_weight_error_q?512'd0:weight_data),
        .weight_last(!inject_weight_error_q && weight_last && weight_final_tile),.weight_error(inject_weight_error_q || weight_error),
        .read_cmd_valid(service_read_cmd),.read_cmd_ready(weight_cmd_ready),.read_cmd_base_addr(service_read_address),
        .read_cmd_port_beats(service_read_beats),.read_cmd_port_mask(service_read_mask),.read_abort(service_read_abort),
        .read_data(weight_data),.read_valid(extra_reader && weight_valid),.read_ready(service_read_ready),
        .read_last(weight_last),.read_error(weight_error),.read_busy(weight_busy),.read_done_valid(extra_reader && weight_done),
        .read_done_ready(service_read_done_ready),.read_done_error(weight_done_error),.read_done_status(weight_done_status),
        .host_req_valid(host_admit && host_req_valid),.host_req_ready(compute_host_ready),
        .host_req_control(host_req_control),.host_req_data(host_req_data),
        .host_rsp_valid(compute_host_rsp),.host_rsp_ready(host_enabled && host_rsp_ready),
        .host_rsp_tag(host_rsp_tag),.host_rsp_status(host_rsp_status),.host_rsp_data(host_rsp_data),
        .mem_req_valid(compute_req),.mem_req_ready(compute_req_ready),.mem_req_control(compute_control),.mem_req_data(compute_data),
        .mem_rsp_valid(compute_rsp),.mem_rsp_ready(compute_rsp_ready),.mem_rsp_tag(memory_tag),.mem_rsp_status(memory_status),.mem_rsp_data(memory_response_data));
    weight_quad128 #(.ADDR_W(ADDR_W)) weights(
        .clk(clk),.rst_n(rst_n),.clear(clear),.abort_run(weight_abort_q || (extra_reader && service_read_abort)),
        .cmd_valid(extra_reader?service_read_cmd:weight_cmd_valid),.cmd_ready(weight_cmd_ready),.cmd_base_addr(extra_reader?service_read_address:projection_weight_address),
        .cmd_port_beats(extra_reader?service_read_beats:weight_beats),.cmd_port_mask(extra_reader?service_read_mask:4'b1111),
        .weight_data(weight_data),.weight_valid(weight_valid),.weight_ready(weight_ready),.weight_last(weight_last),.weight_error(weight_error),
        .busy(weight_busy),.done_valid(weight_done),.done_ready(extra_reader?service_read_done_ready:(enabled && state_q==RUN && projection)),
        .done_error(weight_done_error),.done_status(weight_done_status),
        .m_axi_araddr(m_axi_weight_araddr),.m_axi_arlen(m_axi_weight_arlen),.m_axi_arsize(m_axi_weight_arsize),
        .m_axi_arburst(m_axi_weight_arburst),.m_axi_arvalid(m_axi_weight_arvalid),.m_axi_arready(m_axi_weight_arready),
        .m_axi_rdata(m_axi_weight_rdata),.m_axi_rresp(m_axi_weight_rresp),.m_axi_rlast(m_axi_weight_rlast),
        .m_axi_rvalid(m_axi_weight_rvalid),.m_axi_rready(m_axi_weight_rready),
        .metrics_axi_r_beats(),.metrics_axi_r_gap_ports(),.metrics_zip_skew());
    bonsai2_dma #(.ADDR_W(ADDR_W),.LOCAL_STREAM(LOCAL_STREAM)) dma(
        .clk(clk),.rst_n(rst_n),.clear(clear),.cfg_valid(dma_start),.cfg_ready(dma_ready),.cfg_tag(parallel_owner?parallel_tag:tag_q),
        .stream_cfg_valid(stream_cfg_valid[1]),
        .stream_cfg_ready(stream_cfg_ready[1]),
        .stream_cfg_write(stream_cfg_write[1]),
        .stream_cfg_region(stream_cfg_region[2+:2]),
        .stream_cfg_offset(stream_cfg_offset[17+:17]),
        .stream_cfg_bytes(stream_cfg_bytes[17+:17]),
        .stream_cfg_tag(stream_cfg_tag[32+:32]),
        .stream_abort(stream_abort[1]),
        .stream_wvalid(stream_wvalid[1]),
        .stream_wlast(stream_wlast[1]),
        .stream_wready(stream_wready[1]),
        .stream_wdata(stream_wdata[128+:128]),
        .stream_rvalid(stream_rvalid[1]),
        .stream_rlast(stream_rlast[1]),
        .stream_rready(stream_rready[1]),
        .stream_rdata(stream_rdata[128+:128]),
        .stream_done_valid(stream_done_valid[1]),
        .stream_done_ready(stream_done_ready[1]),
        .stream_done_tag(stream_done_tag[32+:32]),
        .stream_done_status(stream_done_status[8+:8]),
        .stream_done_bytes(stream_done_bytes[17+:17]),
        .stream_busy(stream_busy[1]),
        .cfg_store(parallel_owner?parallel_store:op_q==5),.cfg_region(parallel_owner?parallel_region:(op_q==5?source_region_q:destination_region_q)),
        .cfg_external_address(parallel_owner?parallel_address:external_address_q),
        .cfg_scratch_offset(parallel_owner?parallel_offset:(op_q==5?source_offset_q:destination_offset_q)),
        .cfg_byte_count(parallel_owner?parallel_bytes:byte_count_q),
        .busy(dma_busy),.done_valid(dma_done),.done_ready(dma_done_ready),.done_tag(dma_tag),.done_status(dma_status),
        .mem_req_valid(dma_req),.mem_req_ready(dma_req_ready),.mem_req_control(dma_control),.mem_req_data(dma_data),
        .mem_rsp_valid(dma_rsp),.mem_rsp_ready(dma_rsp_ready),.mem_rsp_tag(memory_tag),.mem_rsp_status(memory_status),.mem_rsp_data(memory_response_data),
        .m_axi_araddr(m_axi_dma_araddr),.m_axi_arlen(m_axi_dma_arlen),.m_axi_arsize(m_axi_dma_arsize),.m_axi_arburst(m_axi_dma_arburst),
        .m_axi_arvalid(m_axi_dma_arvalid),.m_axi_arready(m_axi_dma_arready),.m_axi_rdata(m_axi_dma_rdata),.m_axi_rresp(m_axi_dma_rresp),
        .m_axi_rlast(m_axi_dma_rlast),.m_axi_rvalid(m_axi_dma_rvalid),.m_axi_rready(m_axi_dma_rready),
        .m_axi_awaddr(m_axi_dma_awaddr),.m_axi_awlen(m_axi_dma_awlen),.m_axi_awsize(m_axi_dma_awsize),.m_axi_awburst(m_axi_dma_awburst),
        .m_axi_awvalid(m_axi_dma_awvalid),.m_axi_awready(m_axi_dma_awready),.m_axi_wdata(m_axi_dma_wdata),.m_axi_wstrb(m_axi_dma_wstrb),
        .m_axi_wlast(m_axi_dma_wlast),.m_axi_wvalid(m_axi_dma_wvalid),.m_axi_wready(m_axi_dma_wready),
        .m_axi_bresp(m_axi_dma_bresp),.m_axi_bvalid(m_axi_dma_bvalid),.m_axi_bready(m_axi_dma_bready));

    // Once exposed under backpressure, a completion keeps its selected owner.
    // A later DMA result cannot replace an already advertised GDN result.
    always @(posedge clk)begin
        if(!rst_n||clear)begin completion_locked<=0;completion_owner<=0;end
        else if(done_valid)begin
            if(done_ready)completion_locked<=0;
            else if(!completion_locked)begin completion_locked<=1;completion_owner<=completion_dma;end
        end
    end
    // The lease outlives GDN's local spans AND its returned completion. Only
    // the bounded plan group releases it after every advertised DMA drains.
    always @(posedge clk)begin
        if(!rst_n||clear)begin
            parallel_state<=IDLE;parallel_tag<=0;parallel_status<=0;parallel_store<=0;parallel_region<=0;
            parallel_offset<=0;parallel_bytes<=0;parallel_address<=0;gdn_lease<=0;gdn_regions<=0;gdn_offsets<=0;
        end else begin
            if(!group_hold&&state_q==IDLE&&!parallel_owner)gdn_lease<=0;
            if(cfg_valid&&cfg_ready&&!cfg_parallel&&cfg_op==7)begin
                gdn_lease<=1;gdn_regions<=cfg_regions;gdn_offsets<=cfg_offsets;
            end
            case(parallel_state)
                IDLE:if(cfg_valid&&cfg_ready&&cfg_parallel)begin
                    parallel_tag<=cfg_tag;parallel_store<=proposed_store;parallel_region<=proposed_region;
                    parallel_offset<=proposed_offset;parallel_bytes<=cfg_byte_count;parallel_address<=cfg_external_address;
                    parallel_status<=parallel_bad?8'h83:8'd0;parallel_state<=parallel_bad?DONE:START;
                end
                START:if(dma_ready)parallel_state<=RUN;
                RUN:if(dma_done&&dma_done_ready)begin
                    parallel_status<=dma_tag!=parallel_tag?8'h82:dma_status!=0?(8'h10|dma_status):8'd0;
                    parallel_state<=DONE;
                end
                DONE:if(done_ready&&completion_dma)parallel_state<=IDLE;
            endcase
        end
    end
    always @(posedge clk)begin
        if(!rst_n || clear)begin
            state_q<=IDLE;op_q<=0;status_q<=0;tag_q<=0;tokens_q<=0;columns_q<=0;l2_q<=0;epsilon_q<=0;
            source_region_q<=0;destination_region_q<=0;aux_region_q<=0;
            source_offset_q<=0;destination_offset_q<=0;aux_offset_q<=0;stride_q<=0;first_token_q<=0;
            first_block_q<=0;regions_q<=0;offsets_q<=0;parameters_q<=0;addresses_q<=0;
            external_address_q<=0;byte_count_q<=0;weight_kib_q<=0;compute_completed_q<=0;dma_completed_q<=0;
            weight_tile_address_q<=0;weight_tile_q<=0;weight_tiles_q<=0;
            weights_started_q<=0;weights_completed_q<=0;weights_aborted_q<=0;inject_weight_error_q<=0;
        end else case(state_q)
            IDLE:if(cfg_valid && cfg_ready && !cfg_parallel)begin
                op_q<=cfg_op;tag_q<=cfg_tag;tokens_q<=cfg_tokens;columns_q<=cfg_columns;l2_q<=cfg_l2;epsilon_q<=cfg_epsilon;
                source_region_q<=cfg_source_region;destination_region_q<=cfg_destination_region;aux_region_q<=cfg_aux_region;
                source_offset_q<=cfg_source_offset;destination_offset_q<=cfg_destination_offset;aux_offset_q<=cfg_aux_offset;
                stride_q<=cfg_output_stride;first_token_q<=cfg_first_token;external_address_q<=cfg_external_address;byte_count_q<=cfg_byte_count;
                first_block_q<=cfg_first_block;regions_q<=cfg_regions;offsets_q<=cfg_offsets;parameters_q<=cfg_parameters;addresses_q<=cfg_addresses;
                weight_tile_address_q<=cfg_external_address[ADDR_W-1:0];
                weight_tile_q<=0;weight_tiles_q<=cfg_parameters[46:36];
                compute_completed_q<=0;dma_completed_q<=0;weights_started_q<=0;weights_completed_q<=0;weights_aborted_q<=0;inject_weight_error_q<=0;
                status_q<=0;
                state_q<=SIZE;
            end
            SIZE:begin
                weight_kib_q<=columns_q==16'd6144 ? long_weight_kib:short_weight_kib;
                state_q<=VALIDATE;
            end
            VALIDATE:begin
                status_q<=descriptor_status;
                state_q<=descriptor_status!=0?DONE:START;
            end
            START:if(dma_owner?dma_ready:compute_ready)state_q<=RUN;
            RUN:begin
                if(weight_cmd_valid && weight_cmd_ready)weights_started_q<=1;
                if(weight_abort)weights_aborted_q<=1;
                if(inject_weight_error_q && compute_weight_ready)inject_weight_error_q<=0;
                if(weight_finish)begin
                    // A tile restart is allowed only after the reader's held
                    // terminal result is consumed. cmd_ready additionally
                    // requires that its previous AXI ownership has drained.
                    if(weight_done_error || weights_aborted_q || compute_completed_q || compute_finish) begin
                        weights_completed_q<=1;
                        if(weight_done_error)begin
                            if(status_q==0)status_q<=8'h20|weight_done_status;
                            if(!compute_completed_q && !compute_finish)inject_weight_error_q<=1;
                        end
                    end else if(weight_final_tile)weights_completed_q<=1;
                    else begin
                        weight_tile_q<=weight_tile_q+1'b1;
                        weight_tile_address_q<=weight_tile_address_q+weight_tile_step;
                        weights_started_q<=0;
                    end
                end
                if(compute_finish)begin
                    compute_completed_q<=1;inject_weight_error_q<=0;
                    // First observed error sticks; a simultaneous terminal
                    // compute error takes precedence over weight completion.
                    if(compute_tag!=tag_q)status_q<=8'h82;
                    else if(status_q==0 && compute_status!=0)status_q<=compute_status;
                end
                if(dma_finish && dma_owner)begin
                    dma_completed_q<=1;
                    if(dma_tag!=tag_q)status_q<=8'h82;
                    else if(dma_status!=0)status_q<=8'h10|dma_status;
                end
                if((group_hold&&op_q==7?(compute_available&&!compute_busy&&!stream_busy[0]):all_idle) && (dma_owner?dma_completed_q:
                    (compute_completed_q && (!projection || !weights_started_q || weights_completed_q || weights_aborted_q))))state_q<=DONE;
            end
            DONE:if(done_ready&&!completion_dma)state_q<=IDLE;
            default:begin state_q<=DONE;status_q<=8'h80;end
        endcase
    end
endmodule
`default_nettype wire
