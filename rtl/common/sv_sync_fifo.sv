// ============================================================================
// Module: sv_sync_fifo
// Description:
//   Reusable, parameterized First-Word-Fall-Through (FWFT) synchronous FIFO
//   with AXI4-Stream-style valid/ready handshakes and sticky overflow tracking.
//
//   Two synthesis-optimized storage modes:
//     - USE_BRAM = 0 (default): Distributed LUTRAM (`ram_style = "distributed"`),
//       0-cycle combinational FWFT read (`rd_data = 0` when empty), optional
//       simultaneous push-on-full-while-popping (`ALLOW_FULL_PUSH_ON_POP = 1`).
//     - USE_BRAM = 1: Reset-free Simple Dual-Port Block RAM (`ram_style = "block"`)
//       with a 2-stage registered FWFT output pipeline (BRAM dout -> output reg)
//       for Vivado UltraScale+ RAMB36E2 inference, zero-bubble II=1 throughput,
//       and 200+ MHz timing closure.
// ============================================================================
`timescale 1ns / 1ps

module sv_sync_fifo #(
    parameter int WIDTH                  = 32,
    parameter int DEPTH                  = 64,
    parameter bit USE_BRAM               = 1'b0,
    parameter bit ALLOW_FULL_PUSH_ON_POP = 1'b0
) (
    input  logic                     clk,
    input  logic                     rst_n,
    input  logic                     sr_clear,

    // Write side (push when wr_valid && wr_ready)
    input  logic                     wr_valid,
    input  logic [WIDTH-1:0]         wr_data,
    output logic                     wr_ready,

    // Read side (FWFT: rd_data valid whenever rd_valid; pop when rd_valid && rd_ready)
    output logic                     rd_valid,
    output logic [WIDTH-1:0]         rd_data,
    input  logic                     rd_ready,

    // Status
    output logic                     empty,
    output logic                     full,
    output logic                     overflow,
    output logic [$clog2(DEPTH):0]   count
);

    localparam int AW = $clog2(DEPTH);

    initial begin
        if ((DEPTH & (DEPTH - 1)) != 0 || DEPTH < 4) begin
            $fatal(1, "sv_sync_fifo: DEPTH (%0d) must be a power of 2 >= 4", DEPTH);
        end
    end

    logic rst_active;
    assign rst_active = !rst_n || sr_clear;

    generate
        if (!USE_BRAM) begin : gen_dist
            (* ram_style = "distributed" *) logic [WIDTH-1:0] mem [0:DEPTH-1];
            logic [AW:0] wr_ptr;
            logic [AW:0] rd_ptr;
            logic [AW:0] fill_cnt;

            logic ram_empty, ram_full;
            logic do_pop, do_push;

            assign ram_empty = (fill_cnt == '0);
            assign ram_full  = (fill_cnt == (AW+1)'(DEPTH));
            assign empty     = ram_empty;
            assign full      = ram_full;
            assign count     = fill_cnt;

            assign rd_valid  = !ram_empty;
            assign rd_data   = ram_empty ? '0 : mem[rd_ptr[AW-1:0]];
            assign do_pop    = rd_ready && !ram_empty;

            assign wr_ready  = ALLOW_FULL_PUSH_ON_POP ? (!ram_full || do_pop) : !ram_full;
            assign do_push   = wr_valid && wr_ready;

            always_ff @(posedge clk) begin
                if (rst_active) begin
                    wr_ptr   <= '0;
                    rd_ptr   <= '0;
                    fill_cnt <= '0;
                    overflow <= 1'b0;
                end else begin
                    if (do_push) begin
                        mem[wr_ptr[AW-1:0]] <= wr_data;
                        wr_ptr <= wr_ptr + (AW+1)'(1);
                    end else if (wr_valid && ram_full) begin
                        overflow <= 1'b1;
                    end

                    if (do_pop) begin
                        rd_ptr <= rd_ptr + (AW+1)'(1);
                    end

                    case ({do_push, do_pop})
                        2'b10:   fill_cnt <= fill_cnt + (AW+1)'(1);
                        2'b01:   fill_cnt <= fill_cnt - (AW+1)'(1);
                        default: fill_cnt <= fill_cnt;
                    endcase
                end
            end
        end else begin : gen_bram
            (* ram_style = "block" *) logic [WIDTH-1:0] mem [0:DEPTH-1];
            logic [AW:0] wr_ptr;
            logic [AW:0] rd_ptr;

            logic ram_empty, ram_full;
            logic ram_we, ram_re;

            // 2-stage BRAM FWFT output pipeline (s1 = BRAM dout, s2 = output reg)
            logic             s1_valid;
            logic [WIDTH-1:0] s1_data;
            logic             s2_valid;
            logic [WIDTH-1:0] s2_data;

            logic s2_ready, s1_ready;

            assign ram_empty = (wr_ptr == rd_ptr);
            assign ram_full  = (wr_ptr[AW] != rd_ptr[AW]) &&
                               (wr_ptr[AW-1:0] == rd_ptr[AW-1:0]);
            assign wr_ready  = !ram_full;
            assign ram_we    = wr_valid && !ram_full;

            assign s2_ready  = !s2_valid || rd_ready;
            assign s1_ready  = !s1_valid || s2_ready;
            assign ram_re    = !ram_empty && s1_ready;

            assign rd_valid  = s2_valid;
            assign rd_data   = s2_data;
            assign empty     = !s2_valid;
            assign full      = ram_full;
            assign count     = wr_ptr - rd_ptr;

            // Reset-free SDP BRAM process (Vivado RAMB36E2 inference)
            always_ff @(posedge clk) begin
                if (ram_we) begin
                    mem[wr_ptr[AW-1:0]] <= wr_data;
                end
                if (ram_re) begin
                    s1_data <= mem[rd_ptr[AW-1:0]];
                end
            end

            always_ff @(posedge clk) begin
                if (rst_active) begin
                    wr_ptr   <= '0;
                    rd_ptr   <= '0;
                    s1_valid <= 1'b0;
                    s2_valid <= 1'b0;
                    s2_data  <= '0;
                    overflow <= 1'b0;
                end else begin
                    if (ram_we) begin
                        wr_ptr <= wr_ptr + (AW+1)'(1);
                    end else if (wr_valid && ram_full) begin
                        overflow <= 1'b1;
                    end

                    if (ram_re) begin
                        rd_ptr   <= rd_ptr + (AW+1)'(1);
                        s1_valid <= 1'b1;
                    end else if (s2_ready) begin
                        s1_valid <= 1'b0;
                    end

                    if (s2_ready) begin
                        s2_valid <= s1_valid;
                        if (s1_valid) begin
                            s2_data <= s1_data;
                        end
                    end
                end
            end
        end
    endgenerate

endmodule
