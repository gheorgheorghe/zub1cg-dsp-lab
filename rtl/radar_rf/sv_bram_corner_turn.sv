// ============================================================================
// Module: sv_bram_corner_turn
// Description:
//   Parameterized M_PULSES x N_RANGE transpose Block RAM ("corner-turn")
//   for Pulse-Doppler radar processing on XCZU1CG.
//
//   - Ingests Range-FFT outputs row-major: pulse p = 0..M_PULSES-1,
//     range bin r = 0..N_RANGE-1.
//   - Drains column-major: range bin r = 0..N_RANGE-1,
//     pulse p = 0..M_PULSES-1 directly into the Doppler FFT.
//   - Single-buffer store-and-forward BRAM minimizes BRAM36K footprint
//     (2x BRAM36K for 32x64; 32x BRAM36K for 128x256 on XCZU1CG).
//   - Synchronous registered BRAM read with clean valid/ready backpressure
//     handling so Doppler FFT compute stalls never drop or duplicate samples.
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
    localparam int DEPTH    = M_PULSES * N_RANGE;
    localparam int ADDR_W   = $clog2(DEPTH);
    localparam int WORD_W   = 2 * DATA_W;

    (* ram_style = "block" *) logic [WORD_W-1:0] mem [0:DEPTH-1];

    typedef enum logic [1:0] {
        ST_INGEST   = 2'd0,
        ST_DRAIN_RD = 2'd1,
        ST_DRAIN_TX = 2'd2
    } state_t;

    state_t            state;
    logic [P_W-1:0]    wr_pulse;
    logic [R_W-1:0]    wr_range;
    logic [R_W-1:0]    rd_range;
    logic [P_W-1:0]    rd_pulse;
    logic [WORD_W-1:0] rd_word;

    logic [ADDR_W-1:0] wr_addr;
    logic [ADDR_W-1:0] rd_addr;

    assign wr_addr = {wr_pulse, wr_range};
    assign rd_addr = {rd_pulse, rd_range};

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state      <= ST_INGEST;
            wr_pulse   <= '0;
            wr_range   <= '0;
            rd_range   <= '0;
            rd_pulse   <= '0;
            rd_word    <= '0;
            frame_done <= 1'b0;
        end else begin
            frame_done <= 1'b0;

            unique case (state)
                ST_INGEST: begin
                    if (in_valid) begin
                        mem[wr_addr] <= {in_q, in_i};
                        if (wr_range == R_W'(N_RANGE - 1)) begin
                            wr_range <= '0;
                            if (wr_pulse == P_W'(M_PULSES - 1)) begin
                                wr_pulse <= '0;
                                rd_range <= '0;
                                rd_pulse <= '0;
                                state    <= ST_DRAIN_RD;
                            end else begin
                                wr_pulse <= wr_pulse + P_W'(1);
                            end
                        end else begin
                            wr_range <= wr_range + R_W'(1);
                        end
                    end
                end

                ST_DRAIN_RD: begin
                    rd_word <= mem[rd_addr];
                    state   <= ST_DRAIN_TX;
                end

                ST_DRAIN_TX: begin
                    if (out_ready) begin
                        if (rd_pulse == P_W'(M_PULSES - 1)) begin
                            rd_pulse <= '0;
                            if (rd_range == R_W'(N_RANGE - 1)) begin
                                rd_range   <= '0;
                                frame_done <= 1'b1;
                                state      <= ST_INGEST;
                            end else begin
                                rd_range <= rd_range + R_W'(1);
                                state    <= ST_DRAIN_RD;
                            end
                        end else begin
                            rd_pulse <= rd_pulse + P_W'(1);
                            state    <= ST_DRAIN_RD;
                        end
                    end
                end

                default: begin
                    state <= ST_INGEST;
                end
            endcase
        end
    end

    assign in_ready      = (state == ST_INGEST);
    assign out_valid     = (state == ST_DRAIN_TX);
    assign out_last      = (state == ST_DRAIN_TX) && (rd_pulse == P_W'(M_PULSES - 1));
    assign out_range_idx = rd_range;
    assign out_pulse_idx = rd_pulse;
    assign out_i         = signed'(rd_word[DATA_W-1:0]);
    assign out_q         = signed'(rd_word[2*DATA_W-1:DATA_W]);
    assign busy          = (state != ST_INGEST) || (wr_pulse != '0) || (wr_range != '0);

    // in_last is accepted for AXI-Stream framing compatibility; internal counters govern exact CPI framing
    logic unused_ok;
    assign unused_ok = &{1'b0, in_last};

endmodule
