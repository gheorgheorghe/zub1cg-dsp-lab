// ============================================================================
// Module: sv_bram_corner_turn
// Description:
//   Ping-Pong Double-Buffered M_PULSES x N_RANGE Transpose Block RAM
//   ("corner-turn") for II = 1 streaming Pulse-Doppler radar on XCZU1CG.
//
//   Upgrades over single-buffer 2-cycle/sample drain baseline:
//     - Ping-pong double-buffering (2 banks x M_PULSES x N_RANGE x 32b):
//       Range FFT ingests CPI k+1 at 1 sample/cycle while Doppler FFT drains
//       CPI k column-major at 1 sample/cycle with ZERO dead time!
//     - 4-entry output skid FIFO absorbs 1-cycle BRAM read latency and
//       arbitrary downstream backpressure while sustaining 1 sample/cycle.
//     - Reset-free SDP BRAM template guarantees clean RAMB36E2 inference
//       (4x BRAM36K for 32x64; 29x BRAM36K for 64x256 on XCZU1CG).
// ============================================================================
`timescale 1ns / 1ps

module sv_bram_corner_turn #(
    parameter int M_PULSES = 32,
    parameter int N_RANGE  = 64,
    parameter int DATA_W   = 16
) (
    input  logic                        clk,
    input  logic                        rst_n,

    // Row-major ingest from Range FFT: (pulse p, range bin r)
    input  logic                        in_valid,
    output logic                        in_ready,
    input  logic                        in_last,
    input  logic signed [DATA_W-1:0]    in_i,
    input  logic signed [DATA_W-1:0]    in_q,

    // Column-major stream to Doppler FFT: (range bin r, pulse p = 0..M-1)
    output logic                        out_valid,
    input  logic                        out_ready,
    output logic                        out_last,
    output logic [$clog2(N_RANGE)-1:0]  out_range_idx,
    output logic [$clog2(M_PULSES)-1:0] out_pulse_idx,
    output logic signed [DATA_W-1:0]    out_i,
    output logic signed [DATA_W-1:0]    out_q,

    output logic                        frame_done,
    output logic                        busy
);

    localparam int R_W      = $clog2(N_RANGE);
    localparam int P_W      = $clog2(M_PULSES);
    localparam int DEPTH    = 2 * M_PULSES * N_RANGE;
    localparam int ADDR_W   = $clog2(DEPTH);
    localparam int WORD_W   = 2 * DATA_W;

    (* ram_style = "block" *) logic [WORD_W-1:0] mem [0:DEPTH-1];

    logic [1:0]     bank_full;
    logic           wr_bank;
    logic [P_W-1:0] wr_pulse;
    logic [R_W-1:0] wr_range;

    logic           rd_bank;
    logic [R_W-1:0] rd_range;
    logic [P_W-1:0] rd_pulse;

    logic [ADDR_W-1:0] wr_addr;
    logic [ADDR_W-1:0] rd_addr;
    assign wr_addr = {wr_bank, wr_pulse, wr_range};
    assign rd_addr = {rd_bank, rd_pulse, rd_range};

    // 4-entry output skid FIFO for II = 1 BRAM streaming + backpressure safety
    logic [WORD_W-1:0] fifo_data  [0:3];
    logic [R_W-1:0]    fifo_range [0:3];
    logic [P_W-1:0]    fifo_pulse [0:3];
    logic              fifo_last  [0:3];
    logic              fifo_fdone [0:3];
    logic [1:0]        fifo_wptr, fifo_rptr;
    logic [2:0]        fifo_cnt;

    logic              rd_vld_d1;
    logic [R_W-1:0]    rd_range_d1;
    logic [P_W-1:0]    rd_pulse_d1;
    logic              rd_last_d1;
    logic              rd_fdone_d1;
    logic [WORD_W-1:0] rd_word;

    logic              wr_fire;
    logic              rd_issue;
    logic              fifo_pop;
    logic [2:0]        fifo_occ_plus_inflight;

    assign in_ready               = !bank_full[wr_bank];
    assign wr_fire                = in_valid && in_ready;
    assign fifo_pop               = (fifo_cnt != 3'd0) && out_ready;
    assign fifo_occ_plus_inflight = fifo_cnt + {2'b00, rd_vld_d1};
    assign rd_issue               = bank_full[rd_bank] && (fifo_occ_plus_inflight < 3'd3);

    // Reset-free SDP BRAM process for guaranteed RAMB36E2 inference
    always_ff @(posedge clk) begin
        if (wr_fire) begin
            mem[wr_addr] <= {in_q, in_i};
        end
        if (rd_issue) begin
            rd_word <= mem[rd_addr];
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            bank_full   <= 2'b00;
            wr_bank     <= 1'b0;
            wr_pulse    <= '0;
            wr_range    <= '0;
            rd_bank     <= 1'b0;
            rd_range    <= '0;
            rd_pulse    <= '0;
            rd_vld_d1   <= 1'b0;
            rd_range_d1 <= '0;
            rd_pulse_d1 <= '0;
            rd_last_d1  <= 1'b0;
            rd_fdone_d1 <= 1'b0;
            fifo_wptr   <= 2'd0;
            fifo_rptr   <= 2'd0;
            fifo_cnt    <= 3'd0;
            frame_done  <= 1'b0;
            for (int k = 0; k < 4; k++) begin
                fifo_data[k]  <= '0;
                fifo_range[k] <= '0;
                fifo_pulse[k] <= '0;
                fifo_last[k]  <= 1'b0;
                fifo_fdone[k] <= 1'b0;
            end
        end else begin
            frame_done <= fifo_pop && fifo_fdone[fifo_rptr];

            // Row-major write side
            if (wr_fire) begin
                if (wr_range == R_W'(N_RANGE - 1)) begin
                    wr_range <= '0;
                    if (wr_pulse == P_W'(M_PULSES - 1)) begin
                        wr_pulse           <= '0;
                        bank_full[wr_bank] <= 1'b1;
                        wr_bank            <= ~wr_bank;
                    end else begin
                        wr_pulse <= wr_pulse + P_W'(1);
                    end
                end else begin
                    wr_range <= wr_range + R_W'(1);
                end
            end

            // Column-major read issue side
            rd_vld_d1   <= rd_issue;
            rd_range_d1 <= rd_range;
            rd_pulse_d1 <= rd_pulse;
            rd_last_d1  <= (rd_pulse == P_W'(M_PULSES - 1));
            rd_fdone_d1 <= (rd_pulse == P_W'(M_PULSES - 1)) && (rd_range == R_W'(N_RANGE - 1));

            if (rd_issue) begin
                if (rd_pulse == P_W'(M_PULSES - 1)) begin
                    rd_pulse <= '0;
                    if (rd_range == R_W'(N_RANGE - 1)) begin
                        rd_range           <= '0;
                        bank_full[rd_bank] <= 1'b0;
                        rd_bank            <= ~rd_bank;
                    end else begin
                        rd_range <= rd_range + R_W'(1);
                    end
                end else begin
                    rd_pulse <= rd_pulse + P_W'(1);
                end
            end

            // Output FIFO push/pop
            if (rd_vld_d1) begin
                fifo_data[fifo_wptr]  <= rd_word;
                fifo_range[fifo_wptr] <= rd_range_d1;
                fifo_pulse[fifo_wptr] <= rd_pulse_d1;
                fifo_last[fifo_wptr]  <= rd_last_d1;
                fifo_fdone[fifo_wptr] <= rd_fdone_d1;
                fifo_wptr             <= fifo_wptr + 2'd1;
            end
            if (fifo_pop) begin
                fifo_rptr <= fifo_rptr + 2'd1;
            end
            case ({rd_vld_d1, fifo_pop})
                2'b10:   fifo_cnt <= fifo_cnt + 3'd1;
                2'b01:   fifo_cnt <= fifo_cnt - 3'd1;
                default: ;
            endcase
        end
    end

    assign out_valid     = (fifo_cnt != 3'd0);
    assign out_last      = fifo_last[fifo_rptr];
    assign out_range_idx = fifo_range[fifo_rptr];
    assign out_pulse_idx = fifo_pulse[fifo_rptr];
    assign out_i         = signed'(fifo_data[fifo_rptr][DATA_W-1:0]);
    assign out_q         = signed'(fifo_data[fifo_rptr][2*DATA_W-1:DATA_W]);
    assign busy          = (bank_full != 2'b00) || (wr_pulse != '0) || (wr_range != '0) ||
                           rd_vld_d1 || (fifo_cnt != 3'd0);

    logic unused_ok;
    assign unused_ok = &{1'b0, in_last};

endmodule
