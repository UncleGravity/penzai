// SPDX-License-Identifier: Apache-2.0
`default_nettype none

// Minimal AXI4-Lite TX/RX FIFO bridge for the KR260 -> GF180 Profile-2 Rev 2 ASIC socket.
// Connects PS AXI-Lite MMIO (0xA0010000) to stream_link_host.sv / off-chip ASIC link.
//
// Register Map (32-bit word aligned):
//   0x00 MAGIC      (RO) : 0x504E5A42 ("PNZB")
//   0x04 CTRL       (WO) : bit 0 = soft reset pulse (clears FIFOs & asserts asic_soft_rst)
//   0x08 STATUS     (RO) : bit 0 = tx_ready (!tx_full && !soft_rst_active),
//                          bit 1 = rx_valid (!rx_empty && !soft_rst_active),
//                          bit 2 = asic_irq, bit 3 = link_up,
//                          bit 4 = rx_word_ready (>=4 bytes && !soft_rst_active),
//                          bit 5 = soft_rst_active,
//                          [15:8] = rx_count (sat 255), [23:16] = tx_free_slots (0 during reset)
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
    input  wire        link_up,
    output reg         asic_rst_n
);
    localparam [31:0] BRIDGE_MAGIC = 32'h504E_5A42;
    localparam integer TX_DEPTH = (1 << TX_DEPTH_LOG2);
    localparam integer RX_DEPTH = (1 << RX_DEPTH_LOG2);

    // Unused byte enables (32-bit registers only)
    wire _unused_ok = &{1'b0, s_axi_wstrb, s_axi_awaddr[1:0], s_axi_araddr[1:0]};

    // Soft reset pulse stretcher (8 cycles)
    reg [3:0] soft_rst_cnt;
    wire soft_rst_active = (soft_rst_cnt != 4'd0);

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
    assign h2c_valid = !tx_empty && !soft_rst_active;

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
    assign c2h_ready = !rx_full && !soft_rst_active;

    wire [RX_DEPTH_LOG2-1:0] rx_r0 = rx_rptr[RX_DEPTH_LOG2-1:0];
    wire [RX_DEPTH_LOG2-1:0] rx_r1 = rx_r0 + {{(RX_DEPTH_LOG2-1){1'b0}}, 1'b1};
    wire [RX_DEPTH_LOG2-1:0] rx_r2 = rx_r0 + {{(RX_DEPTH_LOG2-2){1'b0}}, 2'd2};
    wire [RX_DEPTH_LOG2-1:0] rx_r3 = rx_r0 + {{(RX_DEPTH_LOG2-2){1'b0}}, 2'd3};

    // AXI-Lite write channel (accept AW + W simultaneously when B is free)
    wire wr_fire = s_axi_awvalid && s_axi_wvalid && (!s_axi_bvalid || s_axi_bready);
    assign s_axi_awready = wr_fire;
    assign s_axi_wready  = wr_fire;

    // AXI-Lite read channel (accept AR when R is free)
    wire rd_fire = s_axi_arvalid && (!s_axi_rvalid || s_axi_rready);
    assign s_axi_arready = rd_fire;

    wire [5:0] wr_reg = s_axi_awaddr[7:2];
    wire [5:0] rd_reg = s_axi_araddr[7:2];

    wire tx_push     = wr_fire && (wr_reg == 6'h03) && !tx_full && !soft_rst_active;
    wire tx_pop      = h2c_valid && h2c_ready;
    wire rx_push     = c2h_valid && c2h_ready;
    wire rx_pop_byte = rd_fire && (rd_reg == 6'h04) && !rx_empty && !soft_rst_active;
    wire rx_pop_word = rd_fire && (rd_reg == 6'h07) && rx_word_ready && !soft_rst_active;

    always @(posedge aclk) begin
        if (!aresetn) begin
            soft_rst_cnt <= 4'd8;
            asic_rst_n   <= 1'b0;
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

            // Soft reset state machine
            if (wr_fire && (wr_reg == 6'h01) && s_axi_wdata[0]) begin
                soft_rst_cnt <= 4'd8;
                asic_rst_n   <= 1'b0;
                tx_wptr      <= '0;
                tx_rptr      <= '0;
                rx_wptr      <= '0;
                rx_rptr      <= '0;
            end else if (soft_rst_cnt != 4'd0) begin
                soft_rst_cnt <= soft_rst_cnt - 4'd1;
                asic_rst_n   <= (soft_rst_cnt == 4'd1);
            end else begin
                asic_rst_n <= 1'b1;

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
                s_axi_bresp  <= 2'b00;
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
                        soft_rst_active ? 8'd0 : tx_free_u8,
                        soft_rst_active ? 8'd0 : rx_used_u8,
                        2'd0,
                        soft_rst_active,
                        rx_word_ready && !soft_rst_active,
                        link_up,
                        asic_irq,
                        !rx_empty && !soft_rst_active,
                        !tx_full && !soft_rst_active
                    };
                    6'h04: s_axi_rdata <= rx_empty ? 32'd0 : {24'd0, rx_mem[rx_r0]};
                    6'h05: s_axi_rdata <= cycle_cnt[31:0];
                    6'h06: s_axi_rdata <= cycle_cnt[63:32];
                    6'h07: s_axi_rdata <= rx_word_ready ? {rx_mem[rx_r3], rx_mem[rx_r2], rx_mem[rx_r1], rx_mem[rx_r0]} : 32'd0;
                    default: s_axi_rdata <= 32'd0;
                endcase
            end else if (s_axi_rvalid && s_axi_rready) begin
                s_axi_rvalid <= 1'b0;
            end
        end
    end
endmodule

`default_nettype wire
