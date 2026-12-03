// SPDX-License-Identifier: Apache-2.0
// Verifies logits_dma_packer + axi_write128 across:
//   1. Non-multiple-of-4 vocab (17 rows -> 5 beats, upper 3 lanes of beat 4 zero-padded)
//   2. 4 KiB AXI boundary crossing (1037 rows -> 260 beats = 4160 bytes) with random AXI stalls
//   3. AXI SLVERR propagation through BRESP into done_error
`timescale 1ns/1ps

module tb;
    localparam integer ADDR_W = 40;
    localparam [63:0] BASE_SMALL = 64'h0000_0001_0000_0000;
    localparam [63:0] BASE_4K    = 64'h0000_0001_0000_0FC0; // 64 bytes before 4 KiB boundary

    reg clk = 1'b0;
    always #2 clk = ~clk;
    reg rst_n = 1'b0;
    reg clear = 1'b0;

    reg         start_valid = 1'b0;
    wire        start_ready;
    reg  [63:0] base_addr = 64'd0;
    reg  [17:0] vocab_rows = 18'd0;

    reg         in_valid = 1'b0;
    wire        in_ready;
    reg  [31:0] in_data = 32'd0;
    reg         in_last = 1'b0;

    wire        wr_cmd_valid, wr_cmd_ready;
    wire [63:0] wr_cmd_addr;
    wire [31:0] wr_cmd_segment_beats, wr_cmd_stride_bytes;
    wire [16:0] wr_cmd_repeats;
    wire [127:0] wr_data;
    wire        wr_valid, wr_ready, wr_last, wr_error, wr_busy;
    wire        wr_done_valid, wr_done_ready, wr_done_error;
    wire [7:0]  wr_done_status;

    wire        busy, done_valid, done_error;
    reg         done_ready = 1'b1;
    wire [7:0]  done_status;

    wire [ADDR_W-1:0] m_axi_awaddr;
    wire [7:0]        m_axi_awlen;
    wire [2:0]        m_axi_awsize;
    wire [1:0]        m_axi_awburst;
    wire              m_axi_awvalid;
    reg               m_axi_awready = 1'b0;
    wire [127:0]      m_axi_wdata;
    wire [15:0]       m_axi_wstrb;
    wire              m_axi_wlast;
    wire              m_axi_wvalid;
    reg               m_axi_wready = 1'b0;
    reg  [1:0]        m_axi_bresp = 2'b00;
    reg               m_axi_bvalid = 1'b0;
    wire              m_axi_bready;

    logits_dma_packer u_packer (
        .clk(clk), .rst_n(rst_n), .clear(clear),
        .start_valid(start_valid), .start_ready(start_ready),
        .base_addr(base_addr), .vocab_rows(vocab_rows),
        .in_valid(in_valid), .in_ready(in_ready),
        .in_data(in_data), .in_last(in_last),
        .wr_cmd_valid(wr_cmd_valid), .wr_cmd_ready(wr_cmd_ready),
        .wr_cmd_addr(wr_cmd_addr),
        .wr_cmd_segment_beats(wr_cmd_segment_beats),
        .wr_cmd_stride_bytes(wr_cmd_stride_bytes),
        .wr_cmd_repeats(wr_cmd_repeats),
        .wr_data(wr_data), .wr_valid(wr_valid), .wr_ready(wr_ready),
        .wr_last(wr_last), .wr_error(wr_error), .wr_busy(wr_busy),
        .wr_done_valid(wr_done_valid), .wr_done_ready(wr_done_ready),
        .wr_done_error(wr_done_error), .wr_done_status(wr_done_status),
        .busy(busy), .done_valid(done_valid), .done_ready(done_ready),
        .done_error(done_error), .done_status(done_status)
    );

    axi_write128 #(.ADDR_W(ADDR_W)) u_writer (
        .clk(clk), .rst_n(rst_n), .clear(clear), .abort_run(1'b0),
        .cmd_valid(wr_cmd_valid), .cmd_ready(wr_cmd_ready),
        .cmd_addr(wr_cmd_addr),
        .cmd_segment_beats(wr_cmd_segment_beats),
        .cmd_stride_bytes(wr_cmd_stride_bytes),
        .cmd_repeats(wr_cmd_repeats),
        .in_data(wr_data), .in_valid(wr_valid), .in_ready(wr_ready),
        .in_last(wr_last), .in_error(wr_error),
        .busy(wr_busy), .done_valid(wr_done_valid),
        .done_ready(wr_done_ready), .done_error(wr_done_error),
        .done_status(wr_done_status),
        .m_axi_awaddr(m_axi_awaddr), .m_axi_awlen(m_axi_awlen),
        .m_axi_awsize(m_axi_awsize), .m_axi_awburst(m_axi_awburst),
        .m_axi_awvalid(m_axi_awvalid), .m_axi_awready(m_axi_awready),
        .m_axi_wdata(m_axi_wdata), .m_axi_wstrb(m_axi_wstrb),
        .m_axi_wlast(m_axi_wlast), .m_axi_wvalid(m_axi_wvalid),
        .m_axi_wready(m_axi_wready), .m_axi_bresp(m_axi_bresp),
        .m_axi_bvalid(m_axi_bvalid), .m_axi_bready(m_axi_bready)
    );

    // Simple AXI4 slave memory model (up to 4096 32-bit words at relative offset)
    reg [31:0] mem [0:4095];
    reg [63:0] mem_base = 64'd0;
    reg        inject_slverr = 1'b0;
    reg        aw_active = 1'b0;
    reg [ADDR_W-1:0] cur_addr = '0;
    reg [8:0]  beats_left = 9'd0;
    reg [31:0] lfsr = 32'h1357_9BDF;
    integer    aw_count = 0;

    always @(posedge clk) begin
        if (!rst_n) begin
            aw_active <= 1'b0;
            m_axi_awready <= 1'b0;
            m_axi_wready <= 1'b0;
            m_axi_bvalid <= 1'b0;
            m_axi_bresp <= 2'b00;
            aw_count <= 0;
        end else begin
            lfsr <= {lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]};
            m_axi_awready <= !aw_active && !m_axi_bvalid && (lfsr[0] || lfsr[1]);
            m_axi_wready  <= aw_active && (lfsr[2] || lfsr[3]);

            if (m_axi_awvalid && m_axi_awready) begin
                // Verify 4 KiB boundary is never crossed by any burst
                if ((m_axi_awaddr[11:0] + ({4'd0, m_axi_awlen} + 12'd1) * 12'd16) > 13'd4096)
                    $fatal(1, "AXI burst crossed 4 KiB boundary addr=%h len=%0d", m_axi_awaddr, m_axi_awlen);
                aw_active <= 1'b1;
                cur_addr <= m_axi_awaddr;
                beats_left <= {1'b0, m_axi_awlen} + 9'd1;
                aw_count <= aw_count + 1;
            end
            if (m_axi_wvalid && m_axi_wready) begin
                integer widx;
                widx = integer'((cur_addr - mem_base[ADDR_W-1:0]) >> 2);
                mem[widx + 0] <= m_axi_wdata[31:0];
                mem[widx + 1] <= m_axi_wdata[63:32];
                mem[widx + 2] <= m_axi_wdata[95:64];
                mem[widx + 3] <= m_axi_wdata[127:96];
                cur_addr <= cur_addr + {{(ADDR_W-5){1'b0}}, 5'd16};
                beats_left <= beats_left - 9'd1;
                if (beats_left == 9'd1) begin
                    if (!m_axi_wlast) $fatal(1, "missing WLAST");
                    aw_active <= 1'b0;
                    m_axi_bvalid <= 1'b1;
                    m_axi_bresp <= inject_slverr ? 2'b10 : 2'b00;
                end else if (m_axi_wlast) begin
                    $fatal(1, "premature WLAST");
                end
            end
            if (m_axi_bvalid && m_axi_bready)
                m_axi_bvalid <= 1'b0;
        end
    end

    task automatic run_case(input [63:0] addr, input integer nrows, input bit slverr);
        integer i;
        integer padded;
        begin
            mem_base = addr;
            inject_slverr = slverr;
            padded = ((nrows + 3) / 4) * 4;
            for (i = 0; i < padded + 4; i = i + 1) mem[i] = 32'hDEAD_BEEF;

            @(negedge clk);
            base_addr = addr;
            vocab_rows = nrows[17:0];
            start_valid = 1'b1;
            while (!start_ready) @(posedge clk);
            @(posedge clk);
            @(negedge clk);
            start_valid = 1'b0;

            for (i = 0; i < nrows; i = i + 1) begin
                in_valid = 1'b1;
                in_data = 32'h3F80_0000 + i;
                in_last = (i == nrows - 1);
                @(posedge clk);
                while (!in_ready) @(posedge clk);
                @(negedge clk);
            end
            in_valid = 1'b0;
            in_last = 1'b0;

            while (!done_valid) @(posedge clk);
            if (slverr) begin
                if (!done_error) $fatal(1, "expected done_error on SLVERR");
            end else begin
                if (done_error || done_status != 8'd0)
                    $fatal(1, "unexpected error=%0d status=%h", done_error, done_status);
                for (i = 0; i < nrows; i = i + 1) begin
                    if (mem[i] !== (32'h3F80_0000 + i))
                        $fatal(1, "logit[%0d] mismatch got=%h exp=%h", i, mem[i], 32'h3F80_0000 + i);
                end
                for (i = nrows; i < padded; i = i + 1) begin
                    if (mem[i] !== 32'd0)
                        $fatal(1, "pad[%0d] not zero got=%h", i, mem[i]);
                end
            end
            @(posedge clk);
        end
    endtask

    initial begin
        repeat (4) @(posedge clk);
        rst_n = 1'b1;
        repeat (2) @(posedge clk);

        run_case(BASE_SMALL, 17, 1'b0);
        run_case(BASE_4K, 1037, 1'b0);
        run_case(BASE_SMALL, 9, 1'b1);

        $display("PASS logits_dma_packer (17-row odd tail, 1037-row 4KiB split, SLVERR, aw=%0d)", aw_count);
        $finish;
    end

    initial begin
        #500000;
        $fatal(1, "timeout");
    end
endmodule
