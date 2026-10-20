// Reference declarations for the two packed local-memory clients.
// Client0=GDN; client1=DMA. Each field occupies the corresponding low/high slice.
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
