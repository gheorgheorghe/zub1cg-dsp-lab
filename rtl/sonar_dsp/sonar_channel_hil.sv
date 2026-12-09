// =============================================================================
// sonar_channel_hil.sv
// Stage 4: kHz Underwater Sonar Multipath HIL Channel Emulator (AXI4-Stream)
//
// Target: Avnet ZUBoard 1CG (AMD Zynq UltraScale+ XCZU1CG, 100 MHz pl_clk0)
//
// Implements a programmable NUM_RAYS complex baseband tapped-delay-line (TDL)
// multipath channel in a power-of-2 BRAM ring buffer (default 4096 samples =
// 64.0 ms delay spread at fs = 64 kHz). Because acoustic sample rates are
// ~64 kHz vs. a 100 MHz fabric clock (>1500 cycles/sample), a time-multiplexed
// FSM sweeps all eigenrays sequentially using a single Q1.15 complex MAC and
// 40-bit accumulator with rounding and symmetric saturation.
//
// AXI4-Stream packing: tdata[31:0] = { Q_q15[15:0], I_q15[15:0] }
// =============================================================================

`timescale 1ns/1ps

module sonar_channel_hil #(
    parameter int NUM_RAYS    = 8,
    parameter int DELAY_DEPTH = 4096,
    localparam int RAY_W      = (NUM_RAYS > 1) ? $clog2(NUM_RAYS) : 1,
    localparam int DELAY_W    = $clog2(DELAY_DEPTH)
) (
    input  logic                 clk,
    input  logic                 rst_n,

    // Programmable eigenray configuration interface (shadow-safe when idle)
    input  logic                 cfg_wr_en,
    input  logic [RAY_W-1:0]     cfg_ray_idx,
    input  logic [DELAY_W-1:0]   cfg_delay,
    input  logic signed [15:0]   cfg_gain_re,
    input  logic signed [15:0]   cfg_gain_im,
    input  logic                 cfg_ray_en,

    // AXI4-Stream complex baseband input {Q_q15, I_q15}
    input  logic [31:0]          s_axis_tdata,
    input  logic                 s_axis_tvalid,
    output logic                 s_axis_tready,
    input  logic                 s_axis_tlast,

    // AXI4-Stream complex baseband output {Q_q15, I_q15}
    output logic [31:0]          m_axis_tdata,
    output logic                 m_axis_tvalid,
    input  logic                 m_axis_tready,
    output logic                 m_axis_tlast
);

    // -------------------------------------------------------------------------
    // Eigenray Parameter Tables (8 rays x {delay, gain_re, gain_im, enable})
    // -------------------------------------------------------------------------
    logic [DELAY_W-1:0] ray_delay   [0:NUM_RAYS-1];
    logic signed [15:0] ray_gain_re [0:NUM_RAYS-1];
    logic signed [15:0] ray_gain_im [0:NUM_RAYS-1];
    logic               ray_en      [0:NUM_RAYS-1];

    // BRAM ring buffer storing {Q_q15, I_q15} history
    (* ram_style = "block" *)
    logic [31:0] delay_mem [0:DELAY_DEPTH-1];

    logic [DELAY_W-1:0] wr_ptr;
    logic [DELAY_W-1:0] rd_addr;
    logic [31:0]        rd_word;

    // -------------------------------------------------------------------------
    // FSM States
    // -------------------------------------------------------------------------
    typedef enum logic [2:0] {
        ST_IDLE   = 3'd0,
        ST_RD_REQ = 3'd1,
        ST_MAC    = 3'd2,
        ST_ROUND  = 3'd3,
        ST_OUT    = 3'd4
    } state_t;

    state_t state;

    logic [RAY_W-1:0]   ray_idx;
    logic               cur_tlast;
    logic signed [39:0] acc_re;
    logic signed [39:0] acc_im;

    // Current BRAM read unpacked to signed Q1.15
    logic signed [15:0] sample_re;
    logic signed [15:0] sample_im;
    assign sample_re = signed'(rd_word[15:0]);
    assign sample_im = signed'(rd_word[31:16]);

    // Complex product: (sample_re + j*sample_im) * (gain_re + j*gain_im)
    // Q1.15 * Q1.15 = Q2.30 (32-bit signed)
    logic signed [31:0] prod_rr, prod_ii, prod_ri, prod_ir;
    logic signed [32:0] cmul_re, cmul_im;

    always_comb begin
        prod_rr = sample_re * ray_gain_re[ray_idx];
        prod_ii = sample_im * ray_gain_im[ray_idx];
        prod_ri = sample_re * ray_gain_im[ray_idx];
        prod_ir = sample_im * ray_gain_re[ray_idx];
        cmul_re = signed'({prod_rr[31], prod_rr}) - signed'({prod_ii[31], prod_ii});
        cmul_im = signed'({prod_ri[31], prod_ri}) + signed'({prod_ir[31], prod_ir});
    end

    // Rounding (Q2.30 -> Q1.15: add 2^14 then arithmetic shift right 15) + saturation
    function automatic logic signed [15:0] round_sat_q15(input logic signed [39:0] val);
        logic signed [39:0] shifted_full;
        shifted_full = (val + 40'sd16384) >>> 15;
        if (shifted_full > 40'sd32767) begin
            return 16'sd32767;
        end else if (shifted_full < -40'sd32768) begin
            return -16'sd32768;
        end else begin
            return shifted_full[15:0];
        end
    endfunction

    // Ready to accept a new sample only in ST_IDLE
    assign s_axis_tready = (state == ST_IDLE);

    // Synchronous BRAM read/write
    always_ff @(posedge clk) begin
        if (state == ST_IDLE && s_axis_tvalid) begin
            delay_mem[wr_ptr] <= s_axis_tdata;
        end
        rd_word <= delay_mem[rd_addr];
    end

    // Compute read address for current ray (wr_ptr already points to current sample)
    always_comb begin
        rd_addr = wr_ptr - ray_delay[ray_idx];
    end

    // Main control & MAC datapath
    integer i;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state         <= ST_IDLE;
            wr_ptr        <= '0;
            ray_idx       <= '0;
            cur_tlast     <= 1'b0;
            acc_re        <= '0;
            acc_im        <= '0;
            m_axis_tdata  <= 32'd0;
            m_axis_tvalid <= 1'b0;
            m_axis_tlast  <= 1'b0;

            // Default reset: single unit-gain direct path (ray 0), others disabled
            for (i = 0; i < NUM_RAYS; i = i + 1) begin
                ray_delay[i]   <= '0;
                ray_gain_re[i] <= (i == 0) ? 16'sd32767 : 16'sd0;
                ray_gain_im[i] <= 16'sd0;
                ray_en[i]      <= (i == 0) ? 1'b1 : 1'b0;
            end
        end else begin
            // Register configuration writes
            if (cfg_wr_en) begin
                ray_delay[cfg_ray_idx]   <= cfg_delay;
                ray_gain_re[cfg_ray_idx] <= cfg_gain_re;
                ray_gain_im[cfg_ray_idx] <= cfg_gain_im;
                ray_en[cfg_ray_idx]      <= cfg_ray_en;
            end

            case (state)
                ST_IDLE: begin
                    m_axis_tvalid <= 1'b0;
                    if (s_axis_tvalid) begin
                        cur_tlast <= s_axis_tlast;
                        acc_re    <= '0;
                        acc_im    <= '0;
                        ray_idx   <= '0;
                        state     <= ST_RD_REQ;
                    end
                end

                ST_RD_REQ: begin
                    // BRAM read latency = 1 cycle; rd_word valid on next cycle
                    state <= ST_MAC;
                end

                ST_MAC: begin
                    if (ray_en[ray_idx]) begin
                        acc_re <= acc_re + {{7{cmul_re[32]}}, cmul_re};
                        acc_im <= acc_im + {{7{cmul_im[32]}}, cmul_im};
                    end
                    if (ray_idx == RAY_W'(NUM_RAYS - 1)) begin
                        state <= ST_ROUND;
                    end else begin
                        ray_idx <= ray_idx + RAY_W'(1);
                        state   <= ST_RD_REQ;
                    end
                end

                ST_ROUND: begin
                    m_axis_tdata  <= {round_sat_q15(acc_im), round_sat_q15(acc_re)};
                    m_axis_tlast  <= cur_tlast;
                    m_axis_tvalid <= 1'b1;
                    wr_ptr        <= wr_ptr + DELAY_W'(1);
                    state         <= ST_OUT;
                end

                ST_OUT: begin
                    if (m_axis_tready) begin
                        m_axis_tvalid <= 1'b0;
                        state         <= ST_IDLE;
                    end
                end

                default: begin
                    state <= ST_IDLE;
                end
            endcase
        end
    end

endmodule
