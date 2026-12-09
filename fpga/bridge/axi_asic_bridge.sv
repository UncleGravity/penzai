// SPDX-License-Identifier: Apache-2.0
`default_nettype none

// Minimal AXI4-Lite TX/RX FIFO bridge for the KR260 -> GF180 Profile-2 ASIC socket.
// Connects PS AXI-Lite MMIO (0xA0010000) to stream_link_host.sv / off-chip ASIC link.
//
// Register Map (32-bit word aligned):
//   0x00 MAGIC      (RO) : 0x504E5A42 ("PNZB")
//   0x04 CTRL       (WO) : bit 0 = reset pulse, bit 1 = persistent enable request (default off)
//   0x08 STATUS     (RO) : bit 0 = tx_ready, bit 1 = rx_valid,
//                          bit 2 = asic_irq, bit 3 = link_up,
//                          bit 4 = rx_word_ready (>=4 bytes), bit 5 = soft_rst_active,
//                          bit 6 = enable request, bit 7 = software-enable capable,
//                          [15:8] = rx_count (sat 255), [23:16] = tx_free_slots
//                          FIFO counts and ready/valid bits are zero until the link is up.
//   0x0C TX_WORD    (WO) : push 32-bit H2C word into TX FIFO
//   0x10 RX_BYTE    (RO) : pop 8-bit C2H byte from RX FIFO in bits [7:0]
//   0x14 CYCLES_LO  (RO) : 64-bit bridge cycle counter low
//   0x18 CYCLES_HI  (RO) : 64-bit bridge cycle counter high
//   0x1C RX_WORD    (RO) : pop 4 little-endian C2H bytes as one 32-bit word (when rx_count >= 4)
module axi_asic_bridge #(
    parameter integer TX_DEPTH_LOG2 = 6,   // 64 x 32-bit words
    parameter integer RX_DEPTH_LOG2 = 8    // 256 x 8-bit bytes
) (
    input  wire        aclk,
    input  wire        ctrl_ready,
    input  wire        aresetn,

    // AXI4-Lite slave interface (PS M_AXI_HPM0_LPD / FPD)
    input  wire [7:0]  s_axi_awaddr,
    input  wire        s_axi_awvalid,
    output wire        s_axi_awready,
    input  wire [31:0] s_axi_wdata,
    input  wire [3:0]  s_axi_wstrb,
    input  wire        s_axi_wvalid,
    output wire        s_axi_wready,
    output reg  [1:0]  s_axi_bresp,
    output reg         s_axi_bvalid,
    input  wire        s_axi_bready,

    input  wire [7:0]  s_axi_araddr,
    input  wire        s_axi_arvalid,
    output wire        s_axi_arready,
    output reg  [31:0] s_axi_rdata,
    output reg  [1:0]  s_axi_rresp,
    output reg         s_axi_rvalid,
    input  wire        s_axi_rready,

    // Stream interface to stream_link_host.sv / GF180 ASIC daughterboard
    output wire [31:0] h2c_data,
    output wire        h2c_valid,
    input  wire        h2c_ready,
    input  wire [7:0]  c2h_data,
    input  wire        c2h_valid,
    output wire        c2h_ready,
    input  wire        asic_irq,
    input  wire        if_enabled, // qualified physical OE, independent of soft reset
    input  wire        link_up,
    output reg         if_enable_req,
    output reg         asic_rst_n
);
    localparam [31:0] BRIDGE_MAGIC = 32'h504E_5A42;
    localparam integer TX_DEPTH = (1 << TX_DEPTH_LOG2);
    localparam integer RX_DEPTH = (1 << RX_DEPTH_LOG2);

    wire _unused_ok = &{1'b0, s_axi_araddr[1:0]};

    // Soft reset pulse stretcher (8 cycles)
    reg [3:0] soft_rst_cnt;
    wire soft_rst_active = (soft_rst_cnt != 4'd0);
    wire online = asic_rst_n && link_up;
    reg was_enabled, was_online;
    // Keep OE history across a warm reset, which intentionally drops link_up.
    wire lost = (was_enabled && if_enable_req && !if_enabled) ||
                (was_online && !link_up);

    // 64-bit cycle counter
    reg [63:0] cycle_cnt;

    // TX FIFO (32-bit H2C)
    reg [31:0]              tx_mem [0:TX_DEPTH-1];
    reg [TX_DEPTH_LOG2:0]   tx_wptr, tx_rptr;
    wire [TX_DEPTH_LOG2:0]  tx_used = tx_wptr - tx_rptr;
    wire [TX_DEPTH_LOG2:0]  tx_free_raw = TX_DEPTH[TX_DEPTH_LOG2:0] - tx_used;
    wire [31:0]             tx_free_ext = {{(31-TX_DEPTH_LOG2){1'b0}}, tx_free_raw};
    wire [7:0]              tx_free_u8 = (tx_free_ext > 32'd255) ? 8'd255 : tx_free_ext[7:0];
    wire tx_empty = (tx_wptr == tx_rptr);
    wire tx_full  = (tx_wptr[TX_DEPTH_LOG2] != tx_rptr[TX_DEPTH_LOG2]) &&
                    (tx_wptr[TX_DEPTH_LOG2-1:0] == tx_rptr[TX_DEPTH_LOG2-1:0]);
    assign h2c_data  = tx_mem[tx_rptr[TX_DEPTH_LOG2-1:0]];
    assign h2c_valid = !tx_empty && online;

    // RX FIFO (8-bit C2H)
    reg [7:0]               rx_mem [0:RX_DEPTH-1];
    reg [RX_DEPTH_LOG2:0]   rx_wptr, rx_rptr;
    wire [RX_DEPTH_LOG2:0]  rx_used = rx_wptr - rx_rptr;
    wire [31:0]             rx_used_ext = {{(31-RX_DEPTH_LOG2){1'b0}}, rx_used};
    wire [7:0]              rx_used_u8 = (rx_used_ext > 32'd255) ? 8'd255 : rx_used_ext[7:0];
    wire rx_empty      = (rx_wptr == rx_rptr);
    wire rx_word_ready = (rx_used_ext >= 32'd4);
    wire rx_full       = (rx_wptr[RX_DEPTH_LOG2] != rx_rptr[RX_DEPTH_LOG2]) &&
                         (rx_wptr[RX_DEPTH_LOG2-1:0] == rx_rptr[RX_DEPTH_LOG2-1:0]);
    assign c2h_ready = !rx_full && online;

    wire [RX_DEPTH_LOG2-1:0] rx_r0 = rx_rptr[RX_DEPTH_LOG2-1:0];
    wire [RX_DEPTH_LOG2-1:0] rx_r1 = rx_r0 + {{(RX_DEPTH_LOG2-1){1'b0}}, 1'b1};
    wire [RX_DEPTH_LOG2-1:0] rx_r2 = rx_r0 + {{(RX_DEPTH_LOG2-2){1'b0}}, 2'd2};
    wire [RX_DEPTH_LOG2-1:0] rx_r3 = rx_r0 + {{(RX_DEPTH_LOG2-2){1'b0}}, 2'd3};

    // AXI-Lite write channel (accept AW + W simultaneously when B is free)
    // Delay only writes that can alter the live forwarded clock.
    wire ctrl_wait = s_axi_awaddr == 8'h04 && s_axi_wstrb[0] && !ctrl_ready;
    wire wr_fire = s_axi_awvalid && s_axi_wvalid && (!s_axi_bvalid || s_axi_bready) && !ctrl_wait;
    assign s_axi_awready = wr_fire;
    assign s_axi_wready  = wr_fire;

    // AXI-Lite read channel (accept AR when R is free)
    wire rd_fire = s_axi_arvalid && (!s_axi_rvalid || s_axi_rready);
    assign s_axi_arready = rd_fire;

    wire [5:0] wr_reg = s_axi_awaddr[7:2];
    wire [5:0] rd_reg = s_axi_araddr[7:2];

    wire aligned     = s_axi_awaddr[1:0] == 2'b00;
    wire ctrl_write  = wr_fire && aligned && (wr_reg == 6'h01) && s_axi_wstrb[0];
    wire tx_push     = wr_fire && aligned && (wr_reg == 6'h03) && (&s_axi_wstrb) && !tx_full && online;
    wire tx_pop      = h2c_valid && h2c_ready;
    wire rx_push     = c2h_valid && c2h_ready;
    wire rx_pop_byte = rd_fire && (rd_reg == 6'h04) && !rx_empty && online;
    wire rx_pop_word = rd_fire && (rd_reg == 6'h07) && rx_word_ready && online;

    always @(posedge aclk) begin
        if (!aresetn) begin
            soft_rst_cnt <= 4'd0;
            was_enabled  <= 1'b0;
            if_enable_req <= 1'b0;
            asic_rst_n   <= 1'b0;
            was_online   <= 1'b0;
            cycle_cnt    <= 64'd0;
            tx_wptr      <= '0;
            tx_rptr      <= '0;
            rx_wptr      <= '0;
            rx_rptr      <= '0;
            s_axi_bvalid <= 1'b0;
            s_axi_bresp  <= 2'b00;
            s_axi_rvalid <= 1'b0;
            s_axi_rresp  <= 2'b00;
            s_axi_rdata  <= 32'd0;
        end else begin
            cycle_cnt <= cycle_cnt + 64'd1;

            // Loss wins over a concurrent CTRL write, including during startup.
            was_enabled <= if_enabled;
            was_online <= online;
            if (lost ||
                (ctrl_write && (s_axi_wdata[0] || (if_enable_req != s_axi_wdata[1])))) begin
                soft_rst_cnt <= (!lost && s_axi_wdata[1]) ? 4'd8 : 4'd0;
                if_enable_req <= !lost && s_axi_wdata[1];
                asic_rst_n   <= 1'b0;
                was_online   <= 1'b0;
                tx_wptr      <= '0;
                tx_rptr      <= '0;
                rx_wptr      <= '0;
                rx_rptr      <= '0;
            end else if (soft_rst_cnt != 4'd0) begin
                // Pending ARM waits for PG and the phase walk. Start the full
                // eight-cycle guard only once the socket is actually enabled.
                if (if_enabled) begin
                    soft_rst_cnt <= soft_rst_cnt - 4'd1;
                    asic_rst_n   <= (soft_rst_cnt == 4'd1);
                end
            end else begin
                if (tx_push) begin
                    tx_mem[tx_wptr[TX_DEPTH_LOG2-1:0]] <= s_axi_wdata;
                    tx_wptr <= tx_wptr + 1'b1;
                end
                if (tx_pop) begin
                    tx_rptr <= tx_rptr + 1'b1;
                end

                if (rx_push) begin
                    rx_mem[rx_wptr[RX_DEPTH_LOG2-1:0]] <= c2h_data;
                    rx_wptr <= rx_wptr + 1'b1;
                end
                if (rx_pop_word) begin
                    rx_rptr <= rx_rptr + {{(RX_DEPTH_LOG2-2){1'b0}}, 3'd4};
                end else if (rx_pop_byte) begin
                    rx_rptr <= rx_rptr + 1'b1;
                end
            end

            // AXI-Lite write response
            if (wr_fire) begin
                s_axi_bvalid <= 1'b1;
                // A partial TX word or a write to an unavailable FIFO cannot
                // be accepted. Never acknowledge a silently dropped word.
                s_axi_bresp  <= (ctrl_write || tx_push || (s_axi_wstrb == 4'd0)) ? 2'b00 : 2'b10;
            end else if (s_axi_bvalid && s_axi_bready) begin
                s_axi_bvalid <= 1'b0;
            end

            // AXI-Lite read response
            if (rd_fire) begin
                s_axi_rvalid <= 1'b1;
                s_axi_rresp  <= 2'b00;
                case (rd_reg)
                    6'h00: s_axi_rdata <= BRIDGE_MAGIC;
                    6'h02: s_axi_rdata <= {
                        8'd0,
                        online ? tx_free_u8 : 8'd0,
                        online ? rx_used_u8 : 8'd0,
                        1'b1,
                        if_enable_req,
                        soft_rst_active,
                        rx_word_ready && online,
                        online,
                        asic_irq && online,
                        !rx_empty && online,
                        !tx_full && online
                    };
                    6'h04: s_axi_rdata <= rx_pop_byte ? {24'd0, rx_mem[rx_r0]} : 32'd0;
                    6'h05: s_axi_rdata <= cycle_cnt[31:0];
                    6'h06: s_axi_rdata <= cycle_cnt[63:32];
                    6'h07: s_axi_rdata <= rx_pop_word ? {rx_mem[rx_r3], rx_mem[rx_r2], rx_mem[rx_r1], rx_mem[rx_r0]} : 32'd0;
                    default: s_axi_rdata <= 32'd0;
                endcase
            end else if (s_axi_rvalid && s_axi_rready) begin
                s_axi_rvalid <= 1'b0;
            end
        end
    end
endmodule

`default_nettype wire
