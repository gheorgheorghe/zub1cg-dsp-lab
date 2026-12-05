// ============================================================================
// Module: sv_async_fifo
// Description:
//   Synthesizable dual-clock Gray-coded asynchronous FIFO for cross-board
//   plesiochronous links (e.g., ZUBoard 1CG <-> ZUBoard 1CG or Kria KV260).
//   Reports live fill level in the read clock domain for elastic buffer
//   watermarking and crystal-drift telemetry, plus overflow toggle flagging.
// ============================================================================
`timescale 1ns / 1ps

module sv_async_fifo #(
    parameter int DATA_W = 52,
    parameter int ADDR_W = 4   // Depth = 2^ADDR_W (default 16 frames)
) (
    // Write clock domain (remote forwarded link clock)
    input  logic              wr_clk,
    input  logic              wr_rst_n,
    input  logic              wr_en,
    input  logic [DATA_W-1:0] wr_data,
    output logic              wr_full,
    output logic              wr_ovf_tog, // Toggles in wr_clk on dropped push

    // Read clock domain (local PL fabric clock)
    input  logic              rd_clk,
    input  logic              rd_rst_n,
    input  logic              rd_en,
    output logic [DATA_W-1:0] rd_data,
    output logic              rd_empty,
    output logic [ADDR_W:0]   rd_level
);

    localparam int DEPTH = (1 << ADDR_W);

    // Distributed RAM storage (small depth <= 32 maps to LUTRAM in UltraScale+)
    (* ram_style = "distributed" *)
    logic [DATA_W-1:0] mem [0:DEPTH-1];

    // Binary <-> Gray helpers
    function automatic logic [ADDR_W:0] bin2gray(input logic [ADDR_W:0] b);
        return b ^ (b >> 1);
    endfunction

    function automatic logic [ADDR_W:0] gray2bin(input logic [ADDR_W:0] g);
        logic [ADDR_W:0] b;
        b[ADDR_W] = g[ADDR_W];
        for (int i = ADDR_W - 1; i >= 0; i--) begin
            b[i] = b[i + 1] ^ g[i];
        end
        return b;
    endfunction

    // ------------------------------------------------------------------------
    // Write clock domain
    // ------------------------------------------------------------------------
    logic [ADDR_W:0] wptr_bin, wptr_gray;
    logic [ADDR_W:0] wptr_bin_next, wptr_gray_next;

    (* ASYNC_REG = "TRUE" *) logic [ADDR_W:0] rptr_gray_wr_s1;
    (* ASYNC_REG = "TRUE" *) logic [ADDR_W:0] rptr_gray_wr_s2;

    assign wr_full = (wptr_gray == {~rptr_gray_wr_s2[ADDR_W:ADDR_W-1],
                                     rptr_gray_wr_s2[ADDR_W-2:0]});

    assign wptr_bin_next  = wptr_bin + {{ADDR_W{1'b0}}, (wr_en && !wr_full)};
    assign wptr_gray_next = bin2gray(wptr_bin_next);

    // Keep LUTRAM writes in a reset-free synchronous process so Vivado infers RAM32M16
    always_ff @(posedge wr_clk) begin
        if (wr_en && !wr_full) begin
            mem[wptr_bin[ADDR_W-1:0]] <= wr_data;
        end
    end

    always_ff @(posedge wr_clk or negedge wr_rst_n) begin
        if (!wr_rst_n) begin
            wptr_bin        <= '0;
            wptr_gray       <= '0;
            rptr_gray_wr_s1 <= '0;
            rptr_gray_wr_s2 <= '0;
            wr_ovf_tog      <= 1'b0;
        end else begin
            rptr_gray_wr_s1 <= rptr_gray;
            rptr_gray_wr_s2 <= rptr_gray_wr_s1;
            if (wr_en) begin
                if (!wr_full) begin
                    wptr_bin  <= wptr_bin_next;
                    wptr_gray <= wptr_gray_next;
                end else begin
                    wr_ovf_tog <= ~wr_ovf_tog;
                end
            end
        end
    end

    // ------------------------------------------------------------------------
    // Read clock domain (FWFT-style combinational peek on rd_data)
    // ------------------------------------------------------------------------
    logic [ADDR_W:0] rptr_bin, rptr_gray;
    logic [ADDR_W:0] rptr_bin_next, rptr_gray_next;

    (* ASYNC_REG = "TRUE" *) logic [ADDR_W:0] wptr_gray_rd_s1;
    (* ASYNC_REG = "TRUE" *) logic [ADDR_W:0] wptr_gray_rd_s2;

    logic [ADDR_W:0] wptr_bin_in_rd;

    assign rd_empty       = (rptr_gray == wptr_gray_rd_s2);
    assign wptr_bin_in_rd = gray2bin(wptr_gray_rd_s2);
    assign rd_level       = wptr_bin_in_rd - rptr_bin;
    assign rd_data        = mem[rptr_bin[ADDR_W-1:0]];

    assign rptr_bin_next  = rptr_bin + {{ADDR_W{1'b0}}, (rd_en && !rd_empty)};
    assign rptr_gray_next = bin2gray(rptr_bin_next);

    always_ff @(posedge rd_clk or negedge rd_rst_n) begin
        if (!rd_rst_n) begin
            rptr_bin        <= '0;
            rptr_gray       <= '0;
            wptr_gray_rd_s1 <= '0;
            wptr_gray_rd_s2 <= '0;
        end else begin
            wptr_gray_rd_s1 <= wptr_gray;
            wptr_gray_rd_s2 <= wptr_gray_rd_s1;
            if (rd_en && !rd_empty) begin
                rptr_bin  <= rptr_bin_next;
                rptr_gray <= rptr_gray_next;
            end
        end
    end

endmodule
