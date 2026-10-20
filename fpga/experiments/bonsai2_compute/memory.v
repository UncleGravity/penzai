`default_nettype none
// Experimental exclusive scratch owner: registered v2 adapter and one set of
// production resident arenas. NewKV is unused. All payload RAM persists across
// clear; adapter and arena response state always share reset/clear.
module bonsai2_memory #(parameter NATIVE_Q8 = 0, parameter LOCAL_STREAM = 0) (
    input wire clk,rst_n,clear,
    input wire req_valid, output wire req_ready,
    input wire [63:0] req_control, input wire [271:0] req_data,
    output wire rsp_valid, input wire rsp_ready,
    output wire [31:0] rsp_tag, output wire [7:0] rsp_status,
    output wire [271:0] rsp_data,
    // Captured system ownership remains asserted until all native reads drain.
    input wire native_q8_owner,
    input wire q8_rd_req_valid, output wire q8_rd_req_ready,
    input wire q8_rd_req_wave, input wire [8:0] q8_rd_req_addr,
    output wire q8_rd_rsp_valid, input wire q8_rd_rsp_ready,
    output wire [1087:0] q8_rd_rsp_data,
    input wire [1:0] stream_cfg_valid,output wire [1:0] stream_cfg_ready,
    input wire [1:0] stream_cfg_write,input wire [3:0] stream_cfg_region,
    input wire [33:0] stream_cfg_offset,stream_cfg_bytes,input wire [63:0] stream_cfg_tag,
    input wire [1:0] stream_abort,
    input wire [1:0] stream_wvalid,stream_wlast,output wire [1:0] stream_wready,
    input wire [255:0] stream_wdata,
    output wire [1:0] stream_rvalid,stream_rlast,input wire [1:0] stream_rready,
    output wire [255:0] stream_rdata,
    output wire [1:0] stream_done_valid,input wire [1:0] stream_done_ready,
    output wire [63:0] stream_done_tag,output wire [15:0] stream_done_status,
    output wire [33:0] stream_done_bytes,output wire [1:0] stream_busy
);
    wire  adapter_r_wr_valid;
    wire  adapter_r_wr_ready;
    wire  adapter_r_wr_wave;
    wire [11:0] adapter_r_wr_addr;
    wire [3:0] adapter_r_wr_lane_mask;
    wire [127:0] adapter_r_wr_data;
    wire  adapter_r_rd_req_valid;
    wire  adapter_r_rd_req_ready;
    wire  adapter_r_rd_req_wave;
    wire [11:0] adapter_r_rd_req_addr;
    wire  adapter_r_rd_rsp_valid;
    wire  adapter_r_rd_rsp_ready;
    wire [127:0] adapter_r_rd_rsp_data;
    wire  adapter_query_wr_valid;
    wire  adapter_query_wr_ready;
    wire  adapter_query_wr_wave;
    wire [11:0] adapter_query_wr_addr;
    wire [3:0] adapter_query_wr_lane_mask;
    wire [127:0] adapter_query_wr_data;
    wire  adapter_query_rd_req_valid;
    wire  adapter_query_rd_req_ready;
    wire  adapter_query_rd_req_wave;
    wire [11:0] adapter_query_rd_req_addr;
    wire  adapter_query_rd_rsp_valid;
    wire  adapter_query_rd_rsp_ready;
    wire [127:0] adapter_query_rd_rsp_data;
    wire  adapter_q8_wr_valid;
    wire  adapter_q8_wr_ready;
    wire  adapter_q8_wr_wave;
    wire [8:0] adapter_q8_wr_addr;
    wire [3:0] adapter_q8_wr_lane_mask;
    wire [1087:0] adapter_q8_wr_data;
    wire  adapter_q8_rd_req_valid;
    wire  adapter_q8_rd_req_ready;
    wire  adapter_q8_rd_req_wave;
    wire [8:0] adapter_q8_rd_req_addr;
    wire  adapter_q8_rd_rsp_valid;
    wire  adapter_q8_rd_rsp_ready;
    wire [1087:0] adapter_q8_rd_rsp_data;
    wire native_owner=NATIVE_Q8 && native_q8_owner;
    wire adapter_req_ready;
    // Native projection may write Query while reading Q8. It never shares Q8
    // with a raw read/write; a host cannot enter while system ownership is held.
    wire local_owner=LOCAL_STREAM && (|stream_busy);
    // A pending bounded stream descriptor wins an idle-adapter arbitration.
    // An already accepted raw request retains ownership through its response;
    // adapter_req_ready stays low until that response is consumed. Keeping raw
    // req_valid out of stream admission also cuts the service request mux from
    // every span's configuration/credit enables. Sustained stream descriptors
    // may delay raw work; system commands bound and drain those descriptors.
    wire local_pending=LOCAL_STREAM && (|stream_cfg_valid);
    // Raw admission reserves the existing adapter slot, independently of the
    // request payload. A captured Q8 access waits at its native handshake while
    // projection owns Q8; Query/R accesses remain available without a bubble.
    // The adapter retains this slot until its response is consumed or CLEAR.
    wire raw_allowed=!local_owner && !local_pending;
    assign req_ready=raw_allowed && adapter_req_ready;
    wire arena_q8_req_ready,arena_q8_rsp_valid,arena_q8_wr_ready;
    wire [1087:0] arena_q8_rsp_data;
    assign q8_rd_req_ready=native_owner && arena_q8_req_ready;
    assign q8_rd_rsp_valid=native_owner && arena_q8_rsp_valid;
    assign q8_rd_rsp_data=arena_q8_rsp_data;
    assign adapter_q8_rd_req_ready=!native_owner && arena_q8_req_ready;
    assign adapter_q8_rd_rsp_valid=!native_owner && arena_q8_rsp_valid;
    assign adapter_q8_rd_rsp_data=arena_q8_rsp_data;
    assign adapter_q8_wr_ready=!native_owner && arena_q8_wr_ready;
    bonsai2_scratch_adapter #(.EXTENDED_Q8(1)) adapter (
        .clk(clk),.rst_n(rst_n),.clear(clear),
        .req_valid(req_valid && raw_allowed),.req_ready(adapter_req_ready),
        .req_control(req_control),.req_data(req_data),
        .rsp_valid(rsp_valid),.rsp_ready(rsp_ready),
        .rsp_tag(rsp_tag),.rsp_status(rsp_status),.rsp_data(rsp_data),
        .r_wr_valid(adapter_r_wr_valid),
        .r_wr_ready(adapter_r_wr_ready),
        .r_wr_wave(adapter_r_wr_wave),
        .r_wr_addr(adapter_r_wr_addr),
        .r_wr_lane_mask(adapter_r_wr_lane_mask),
        .r_wr_data(adapter_r_wr_data),
        .r_rd_req_valid(adapter_r_rd_req_valid),
        .r_rd_req_ready(adapter_r_rd_req_ready),
        .r_rd_req_wave(adapter_r_rd_req_wave),
        .r_rd_req_addr(adapter_r_rd_req_addr),
        .r_rd_rsp_valid(adapter_r_rd_rsp_valid),
        .r_rd_rsp_ready(adapter_r_rd_rsp_ready),
        .r_rd_rsp_data(adapter_r_rd_rsp_data),
        .query_wr_valid(adapter_query_wr_valid),
        .query_wr_ready(adapter_query_wr_ready),
        .query_wr_wave(adapter_query_wr_wave),
        .query_wr_addr(adapter_query_wr_addr),
        .query_wr_lane_mask(adapter_query_wr_lane_mask),
        .query_wr_data(adapter_query_wr_data),
        .query_rd_req_valid(adapter_query_rd_req_valid),
        .query_rd_req_ready(adapter_query_rd_req_ready),
        .query_rd_req_wave(adapter_query_rd_req_wave),
        .query_rd_req_addr(adapter_query_rd_req_addr),
        .query_rd_rsp_valid(adapter_query_rd_rsp_valid),
        .query_rd_rsp_ready(adapter_query_rd_rsp_ready),
        .query_rd_rsp_data(adapter_query_rd_rsp_data),
        .q8_wr_valid(adapter_q8_wr_valid),
        .q8_wr_ready(adapter_q8_wr_ready),
        .q8_wr_wave(adapter_q8_wr_wave),
        .q8_wr_addr(adapter_q8_wr_addr),
        .q8_wr_lane_mask(adapter_q8_wr_lane_mask),
        .q8_wr_data(adapter_q8_wr_data),
        .q8_rd_req_valid(adapter_q8_rd_req_valid),
        .q8_rd_req_ready(adapter_q8_rd_req_ready),
        .q8_rd_req_wave(adapter_q8_rd_req_wave),
        .q8_rd_req_addr(adapter_q8_rd_req_addr),
        .q8_rd_rsp_valid(adapter_q8_rd_rsp_valid),
        .q8_rd_rsp_ready(adapter_q8_rd_rsp_ready),
        .q8_rd_rsp_data(adapter_q8_rd_rsp_data)
    );
    wire  arena_query_wr_valid;
    wire  arena_query_wr_ready;
    wire  arena_query_wr_wave;
    wire [11:0] arena_query_wr_addr;
    wire [3:0] arena_query_wr_lane_mask;
    wire [127:0] arena_query_wr_data;
    wire  arena_query_rd_req_valid;
    wire  arena_query_rd_req_ready;
    wire  arena_query_rd_req_wave;
    wire [11:0] arena_query_rd_req_addr;
    wire  arena_query_rd_rsp_valid;
    wire  arena_query_rd_rsp_ready;
    wire [127:0] arena_query_rd_rsp_data;
    wire  arena_r_wr_valid;
    wire  arena_r_wr_ready;
    wire  arena_r_wr_wave;
    wire [11:0] arena_r_wr_addr;
    wire [3:0] arena_r_wr_lane_mask;
    wire [127:0] arena_r_wr_data;
    wire  arena_r_rd_req_valid;
    wire  arena_r_rd_req_ready;
    wire  arena_r_rd_req_wave;
    wire [11:0] arena_r_rd_req_addr;
    wire  arena_r_rd_rsp_valid;
    wire  arena_r_rd_rsp_ready;
    wire [127:0] arena_r_rd_rsp_data;
    wire [1:0] stream_native_rd_valid,stream_native_rd_ready,stream_native_rd_wave,stream_native_rsp_valid,stream_native_rsp_ready;
    wire [23:0] stream_native_rd_addr,stream_native_wr_addr;
    wire [255:0] stream_native_rsp_data,stream_native_wr_data;
    wire [1:0] stream_native_wr_valid,stream_native_wr_ready,stream_native_wr_wave;
    wire [7:0] stream_native_wr_mask;
    assign arena_query_wr_valid=local_owner?stream_native_wr_valid[0]:adapter_query_wr_valid;
    assign arena_query_wr_wave=local_owner?stream_native_wr_wave[0]:adapter_query_wr_wave;
    assign arena_query_wr_addr=local_owner?stream_native_wr_addr[0+:12]:adapter_query_wr_addr;
    assign arena_query_wr_lane_mask=local_owner?stream_native_wr_mask[0+:4]:adapter_query_wr_lane_mask;
    assign arena_query_wr_data=local_owner?stream_native_wr_data[0+:128]:adapter_query_wr_data;
    assign arena_query_rd_req_valid=local_owner?stream_native_rd_valid[0]:adapter_query_rd_req_valid;
    assign arena_query_rd_req_wave=local_owner?stream_native_rd_wave[0]:adapter_query_rd_req_wave;
    assign arena_query_rd_req_addr=local_owner?stream_native_rd_addr[0+:12]:adapter_query_rd_req_addr;
    assign arena_query_rd_rsp_ready=local_owner?stream_native_rsp_ready[0]:adapter_query_rd_rsp_ready;
    assign adapter_query_wr_ready=!local_owner&&arena_query_wr_ready;
    assign adapter_query_rd_req_ready=!local_owner&&arena_query_rd_req_ready;
    assign adapter_query_rd_rsp_valid=!local_owner&&arena_query_rd_rsp_valid;
    assign adapter_query_rd_rsp_data=arena_query_rd_rsp_data;
    assign stream_native_wr_ready[0]=local_owner&&arena_query_wr_ready;
    assign stream_native_rd_ready[0]=local_owner&&arena_query_rd_req_ready;
    assign stream_native_rsp_valid[0]=local_owner&&arena_query_rd_rsp_valid;
    assign stream_native_rsp_data[0+:128]=arena_query_rd_rsp_data;
    assign arena_r_wr_valid=local_owner?stream_native_wr_valid[1]:adapter_r_wr_valid;
    assign arena_r_wr_wave=local_owner?stream_native_wr_wave[1]:adapter_r_wr_wave;
    assign arena_r_wr_addr=local_owner?stream_native_wr_addr[12+:12]:adapter_r_wr_addr;
    assign arena_r_wr_lane_mask=local_owner?stream_native_wr_mask[4+:4]:adapter_r_wr_lane_mask;
    assign arena_r_wr_data=local_owner?stream_native_wr_data[128+:128]:adapter_r_wr_data;
    assign arena_r_rd_req_valid=local_owner?stream_native_rd_valid[1]:adapter_r_rd_req_valid;
    assign arena_r_rd_req_wave=local_owner?stream_native_rd_wave[1]:adapter_r_rd_req_wave;
    assign arena_r_rd_req_addr=local_owner?stream_native_rd_addr[12+:12]:adapter_r_rd_req_addr;
    assign arena_r_rd_rsp_ready=local_owner?stream_native_rsp_ready[1]:adapter_r_rd_rsp_ready;
    assign adapter_r_wr_ready=!local_owner&&arena_r_wr_ready;
    assign adapter_r_rd_req_ready=!local_owner&&arena_r_rd_req_ready;
    assign adapter_r_rd_rsp_valid=!local_owner&&arena_r_rd_rsp_valid;
    assign adapter_r_rd_rsp_data=arena_r_rd_rsp_data;
    assign stream_native_wr_ready[1]=local_owner&&arena_r_wr_ready;
    assign stream_native_rd_ready[1]=local_owner&&arena_r_rd_req_ready;
    assign stream_native_rsp_valid[1]=local_owner&&arena_r_rd_rsp_valid;
    assign stream_native_rsp_data[128+:128]=arena_r_rd_rsp_data;
    generate if(LOCAL_STREAM)begin:streaming
        bonsai2_local_stream streams(
            .clk(clk),.rst_n(rst_n),.clear(clear),.admit_enable(adapter_req_ready),
            .stream_cfg_valid(stream_cfg_valid),.stream_cfg_ready(stream_cfg_ready),.stream_cfg_write(stream_cfg_write),
            .stream_cfg_region(stream_cfg_region),.stream_cfg_offset(stream_cfg_offset),.stream_cfg_bytes(stream_cfg_bytes),.stream_cfg_tag(stream_cfg_tag),
            .stream_abort(stream_abort),.stream_wvalid(stream_wvalid),.stream_wready(stream_wready),.stream_wlast(stream_wlast),.stream_wdata(stream_wdata),
            .stream_rvalid(stream_rvalid),.stream_rready(stream_rready),.stream_rlast(stream_rlast),.stream_rdata(stream_rdata),
            .stream_done_valid(stream_done_valid),.stream_done_ready(stream_done_ready),.stream_done_tag(stream_done_tag),
            .stream_done_status(stream_done_status),.stream_done_bytes(stream_done_bytes),.stream_busy(stream_busy),
            .native_rd_valid(stream_native_rd_valid),.native_rd_ready(stream_native_rd_ready),.native_rd_wave(stream_native_rd_wave),.native_rd_addr(stream_native_rd_addr),
            .native_rsp_valid(stream_native_rsp_valid),.native_rsp_ready(stream_native_rsp_ready),.native_rsp_data(stream_native_rsp_data),
            .native_wr_valid(stream_native_wr_valid),.native_wr_ready(stream_native_wr_ready),.native_wr_wave(stream_native_wr_wave),.native_wr_addr(stream_native_wr_addr),
            .native_wr_mask(stream_native_wr_mask),.native_wr_data(stream_native_wr_data));
    end else begin:no_streaming
        assign stream_cfg_ready=0;assign stream_wready=0;assign stream_rvalid=0;assign stream_rlast=0;assign stream_rdata=0;
        assign stream_done_valid=0;assign stream_done_tag=0;assign stream_done_status=0;assign stream_done_bytes=0;assign stream_busy=0;
        assign stream_native_rd_valid=0;assign stream_native_rd_wave=0;assign stream_native_rd_addr=0;assign stream_native_rsp_ready=0;
        assign stream_native_wr_valid=0;assign stream_native_wr_wave=0;assign stream_native_wr_addr=0;assign stream_native_wr_mask=0;assign stream_native_wr_data=0;
    end endgenerate

    resident_arenas arenas (
        .clk(clk),.rst_n(rst_n),.clear(clear),
        .r_wr_valid(arena_r_wr_valid),
        .r_wr_ready(arena_r_wr_ready),
        .r_wr_wave(arena_r_wr_wave),
        .r_wr_addr(arena_r_wr_addr),
        .r_wr_lane_mask(arena_r_wr_lane_mask),
        .r_wr_data(arena_r_wr_data),
        .r_rd_req_valid(arena_r_rd_req_valid),
        .r_rd_req_ready(arena_r_rd_req_ready),
        .r_rd_req_wave(arena_r_rd_req_wave),
        .r_rd_req_addr(arena_r_rd_req_addr),
        .r_rd_rsp_valid(arena_r_rd_rsp_valid),
        .r_rd_rsp_ready(arena_r_rd_rsp_ready),
        .r_rd_rsp_data(arena_r_rd_rsp_data),
        .query_wr_valid(arena_query_wr_valid),
        .query_wr_ready(arena_query_wr_ready),
        .query_wr_wave(arena_query_wr_wave),
        .query_wr_addr(arena_query_wr_addr),
        .query_wr_lane_mask(arena_query_wr_lane_mask),
        .query_wr_data(arena_query_wr_data),
        .query_rd_req_valid(arena_query_rd_req_valid),
        .query_rd_req_ready(arena_query_rd_req_ready),
        .query_rd_req_wave(arena_query_rd_req_wave),
        .query_rd_req_addr(arena_query_rd_req_addr),
        .query_rd_rsp_valid(arena_query_rd_rsp_valid),
        .query_rd_rsp_ready(arena_query_rd_rsp_ready),
        .query_rd_rsp_data(arena_query_rd_rsp_data),
        .q8_wr_valid(adapter_q8_wr_valid && !native_owner),
        .q8_wr_ready(arena_q8_wr_ready),
        .q8_wr_wave(adapter_q8_wr_wave),
        .q8_wr_addr(adapter_q8_wr_addr),
        .q8_wr_lane_mask(adapter_q8_wr_lane_mask),
        .q8_wr_data(adapter_q8_wr_data),
        .q8_rd_req_valid(native_owner ? q8_rd_req_valid : adapter_q8_rd_req_valid),
        .q8_rd_req_ready(arena_q8_req_ready),
        .q8_rd_req_wave(native_owner ? q8_rd_req_wave : adapter_q8_rd_req_wave),
        .q8_rd_req_addr(native_owner ? q8_rd_req_addr : adapter_q8_rd_req_addr),
        .q8_rd_rsp_valid(arena_q8_rsp_valid),
        .q8_rd_rsp_ready(native_owner ? q8_rd_rsp_ready : adapter_q8_rd_rsp_ready),
        .q8_rd_rsp_data(arena_q8_rsp_data),
        .newkv_wr_valid(1'b0),.newkv_wr_ready(),.newkv_wr_wave(1'b0),.newkv_wr_addr(11'b0),
        .newkv_wr_lane_mask(4'b0),.newkv_wr_data(64'b0),
        .newkv_rd_req_valid(1'b0),.newkv_rd_req_ready(),.newkv_rd_req_wave(1'b0),.newkv_rd_req_addr(11'b0),
        .newkv_rd_rsp_valid(),.newkv_rd_rsp_ready(1'b1),.newkv_rd_rsp_data()
    );
endmodule
`default_nettype wire
