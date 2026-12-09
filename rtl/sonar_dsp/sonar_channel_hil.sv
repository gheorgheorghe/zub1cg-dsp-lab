// =============================================================================
// sonar_channel_hil.sv
// Stage 4: kHz Underwater Sonar Multipath & Wideband Doppler HIL Channel
//
// Target: Avnet ZUBoard 1CG (AMD Zynq UltraScale+ XCZU1CG, 100 MHz pl_clk0)
//
// Features:
//   - Programmable NUM_RAYS (default 8) complex baseband multipath channel in
//     a power-of-2 BRAM ring buffer (DELAY_DEPTH=4096 -> 64.0 ms at fs=64 kHz).
//   - 4-tap Catmull-Rom Cubic Farrow fractional-delay interpolator per ray
//     with per-ray Q12.16 delay accumulator + signed delay_step (models true
//     wideband acoustic Doppler time-scaling s((1 + alpha_k) t - tau_k)).
//   - Per-ray 32-bit Doppler phase accumulator driving a shared, time-
//     multiplexed sv_nco_cordic (USE_LUT_DSP=1, 99.4 dBc SFDR) complex rotator.
//   - 40-bit signed accumulation with convergent rounding & Q1.15 saturation.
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

    // Programmable eigenray configuration interface
    input  logic                 cfg_wr_en,
    input  logic [RAY_W-1:0]     cfg_ray_idx,
    input  logic [DELAY_W-1:0]   cfg_delay_int,    // Integer sample delay (0..4095)
    input  logic [15:0]          cfg_delay_frac,   // Q0.16 initial fractional delay
    input  logic signed [15:0]   cfg_delay_step,   // Signed Q0.16 delay drift per sample (wideband Doppler)
    input  logic signed [15:0]   cfg_gain_re,      // Q1.15 signed real gain
    input  logic signed [15:0]   cfg_gain_im,      // Q1.15 signed imag gain
    input  logic [31:0]          cfg_doppler_word, // 32-bit phase increment per sample (f_d / f_s * 2^32)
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
    // Eigenray Parameter & Dynamic State Tables
    // -------------------------------------------------------------------------
    // Q12.16 delay position: [DELAY_W+15 : 16] = int delay, [15:0] = frac mu
    logic [DELAY_W+15:0] ray_delay_pos    [0:NUM_RAYS-1];
    logic signed [15:0]  ray_delay_step   [0:NUM_RAYS-1];
    logic signed [15:0]  ray_gain_re      [0:NUM_RAYS-1];
    logic signed [15:0]  ray_gain_im      [0:NUM_RAYS-1];
    logic [31:0]         ray_doppler_word [0:NUM_RAYS-1];
    logic [31:0]         ray_phase_acc    [0:NUM_RAYS-1];
    logic                ray_en           [0:NUM_RAYS-1];

    // BRAM ring buffer storing {Q_q15, I_q15} history
    (* ram_style = "block" *)
    logic [31:0] delay_mem [0:DELAY_DEPTH-1];

    logic [DELAY_W-1:0] wr_ptr;
    logic [DELAY_W-1:0] rd_addr;
    logic [31:0]        rd_word;

    // -------------------------------------------------------------------------
    // Shared Time-Multiplexed sv_nco_cordic (USE_LUT_DSP=1 -> 3-cycle latency)
    // -------------------------------------------------------------------------
    logic        nco_en;
    logic [31:0] nco_phase_offset;
    logic [31:0] nco_tdata;
    logic        nco_tvalid;

    sv_nco_cordic #(
        .PHASE_W     (32),
        .USE_LUT_DSP (1'b1)
    ) u_doppler_nco (
        .clk           (clk),
        .rst_n         (rst_n),
        .enable        (nco_en),
        .freq_word     (32'd0),
        .phase_offset  (nco_phase_offset),
        .m_axis_tdata  (nco_tdata),
        .m_axis_tvalid (nco_tvalid),
        .m_axis_tready (1'b1)
    );

    logic signed [15:0] nco_cos;
    logic signed [15:0] nco_sin;
    assign nco_cos = signed'(nco_tdata[15:0]);
    assign nco_sin = signed'(nco_tdata[31:16]);

    // -------------------------------------------------------------------------
    // FSM States
    // -------------------------------------------------------------------------
    typedef enum logic [3:0] {
        ST_IDLE    = 4'd0,
        ST_RAY_CHK = 4'd1,
        ST_RD0     = 4'd2,
        ST_RD1     = 4'd3,
        ST_RD2     = 4'd4,
        ST_RD3     = 4'd5,
        ST_FARROW  = 4'd6,
        ST_ROTATE  = 4'd7,
        ST_MAC     = 4'd8,
        ST_ROUND   = 4'd9,
        ST_OUT     = 4'd10
    } state_t;

    state_t state;

    logic [RAY_W-1:0]   ray_idx;
    logic               cur_tlast;
    logic signed [39:0] acc_re;
    logic signed [39:0] acc_im;

    // 4-tap Farrow sample buffer (p0=n-d+1, p1=n-d, p2=n-d-1, p3=n-d-2)
    logic signed [15:0] p_re [0:3];
    logic signed [15:0] p_im [0:3];
    logic signed [15:0] farrow_re;
    logic signed [15:0] farrow_im;
    logic signed [15:0] rot_re;
    logic signed [15:0] rot_im;
    logic signed [15:0] latched_cos;
    logic signed [15:0] latched_sin;

    // Current ray integer & fractional delay
    logic [DELAY_W-1:0] cur_d_int;
    logic [15:0]        cur_mu_q16;
    assign cur_d_int  = ray_delay_pos[ray_idx][DELAY_W+15:16];
    assign cur_mu_q16 = ray_delay_pos[ray_idx][15:0];

    // -------------------------------------------------------------------------
    // 4-Tap Catmull-Rom Cubic Farrow Evaluator (exact at mu=0 and mu=1)
    // -------------------------------------------------------------------------
    function automatic logic signed [15:0] eval_farrow_q15(
        input logic signed [15:0] s0,
        input logic signed [15:0] s1,
        input logic signed [15:0] s2,
        input logic signed [15:0] s3,
        input logic [15:0]        mu_u16
    );
        logic signed [20:0] c0, c1, c2, c3;
        logic signed [17:0] mu_s;
        logic signed [20:0] h1, h2, h3;

        // If mu == 0, return exact s1 (zero-error integer delay)
        if (mu_u16 == 16'd0) begin
            return s1;
        end

        // Scale coefficients by 2 (exact integers) then divide by 2 at end
        c0 = (21'(s1) <<< 1);
        c1 = 21'(s2) - 21'(s0);
        c2 = (21'(s0) <<< 1) - (21'(s1) * 21'sd5) + (21'(s2) <<< 2) - 21'(s3);
        c3 = -21'(s0) + (21'(s1) * 21'sd3) - (21'(s2) * 21'sd3) + 21'(s3);

        mu_s = signed'({2'b00, mu_u16}); // Q0.16 non-negative signed

        // Horner: ((c3 * mu + c2) * mu + c1) * mu + c0  (all scaled by 2)
        h1 = 21'((40'(c3) * 40'(mu_s) + 40'sd32768) >>> 16) + c2;
        h2 = 21'((40'(h1) * 40'(mu_s) + 40'sd32768) >>> 16) + c1;
        h3 = 21'((40'(h2) * 40'(mu_s) + 40'sd32768) >>> 16) + c0;

        // Divide by 2 with rounding & saturate to Q1.15
        h3 = (h3 + 21'sd1) >>> 1;
        if (h3 > 21'sd32767) begin
            return 16'sd32767;
        end else if (h3 < -21'sd32768) begin
            return -16'sd32768;
        end else begin
            return h3[15:0];
        end
    endfunction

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

    // Complex rotation: farrow * (cos + j*sin) -> Q1.15
    logic signed [39:0] rot_re_full, rot_im_full;
    always_comb begin
        rot_re_full = 40'(farrow_re) * 40'(latched_cos) - 40'(farrow_im) * 40'(latched_sin);
        rot_im_full = 40'(farrow_re) * 40'(latched_sin) + 40'(farrow_im) * 40'(latched_cos);
    end

    // Complex eigenray gain multiply: rot * (gain_re + j*gain_im) -> Q2.30
    logic signed [31:0] prod_rr, prod_ii, prod_ri, prod_ir;
    logic signed [32:0] cmul_re, cmul_im;
    always_comb begin
        prod_rr = rot_re * ray_gain_re[ray_idx];
        prod_ii = rot_im * ray_gain_im[ray_idx];
        prod_ri = rot_re * ray_gain_im[ray_idx];
        prod_ir = rot_im * ray_gain_re[ray_idx];
        cmul_re = signed'({prod_rr[31], prod_rr}) - signed'({prod_ii[31], prod_ii});
        cmul_im = signed'({prod_ri[31], prod_ri}) + signed'({prod_ir[31], prod_ir});
    end

    // Ready to accept a new sample only in ST_IDLE
    assign s_axis_tready = (state == ST_IDLE);

    // Compute BRAM read address for 4-tap Farrow stencil:
    //   ST_RAY_CHK -> issue addr for p0 (wr_ptr - d_int + 1)
    //   ST_RD0     -> issue addr for p1 (wr_ptr - d_int)
    //   ST_RD1     -> issue addr for p2 (wr_ptr - d_int - 1)
    //   ST_RD2     -> issue addr for p3 (wr_ptr - d_int - 2)
    always_comb begin
        unique case (state)
            ST_RAY_CHK: rd_addr = wr_ptr - cur_d_int + DELAY_W'(1);
            ST_RD0:     rd_addr = wr_ptr - cur_d_int;
            ST_RD1:     rd_addr = wr_ptr - cur_d_int - DELAY_W'(1);
            ST_RD2:     rd_addr = wr_ptr - cur_d_int - DELAY_W'(2);
            default:    rd_addr = wr_ptr - cur_d_int;
        endcase
    end

    // Synchronous BRAM read/write
    always_ff @(posedge clk) begin
        if (state == ST_IDLE && s_axis_tvalid) begin
            delay_mem[wr_ptr] <= s_axis_tdata;
        end
        rd_word <= delay_mem[rd_addr];
    end

    // Main control & datapath FSM (synchronous reset for UltraScale+ fabric)
    integer i;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state            <= ST_IDLE;
            wr_ptr           <= '0;
            ray_idx          <= '0;
            cur_tlast        <= 1'b0;
            acc_re           <= '0;
            acc_im           <= '0;
            farrow_re        <= '0;
            farrow_im        <= '0;
            rot_re           <= '0;
            rot_im           <= '0;
            latched_cos      <= 16'sd32760;
            latched_sin      <= 16'sd0;
            nco_en           <= 1'b0;
            nco_phase_offset <= 32'd0;
            m_axis_tdata     <= 32'd0;
            m_axis_tvalid    <= 1'b0;
            m_axis_tlast     <= 1'b0;

            for (i = 0; i < 4; i = i + 1) begin
                p_re[i] <= 16'sd0;
                p_im[i] <= 16'sd0;
            end
            for (i = 0; i < NUM_RAYS; i = i + 1) begin
                ray_delay_pos[i]    <= '0;
                ray_delay_step[i]   <= 16'sd0;
                ray_gain_re[i]      <= (i == 0) ? 16'sd32767 : 16'sd0;
                ray_gain_im[i]      <= 16'sd0;
                ray_doppler_word[i] <= 32'd0;
                ray_phase_acc[i]    <= 32'd0;
                ray_en[i]           <= (i == 0) ? 1'b1 : 1'b0;
            end
        end else begin
            nco_en <= 1'b0;
            if (nco_tvalid) begin
                latched_cos <= nco_cos;
                latched_sin <= nco_sin;
            end

            if (cfg_wr_en) begin
                ray_delay_pos[cfg_ray_idx]    <= {cfg_delay_int, cfg_delay_frac};
                ray_delay_step[cfg_ray_idx]   <= cfg_delay_step;
                ray_gain_re[cfg_ray_idx]      <= cfg_gain_re;
                ray_gain_im[cfg_ray_idx]      <= cfg_gain_im;
                ray_doppler_word[cfg_ray_idx] <= cfg_doppler_word;
                ray_phase_acc[cfg_ray_idx]    <= 32'd0;
                ray_en[cfg_ray_idx]           <= cfg_ray_en;
            end

            case (state)
                ST_IDLE: begin
                    m_axis_tvalid <= 1'b0;
                    if (s_axis_tvalid) begin
                        cur_tlast <= s_axis_tlast;
                        acc_re    <= '0;
                        acc_im    <= '0;
                        ray_idx   <= '0;
                        state     <= ST_RAY_CHK;
                    end
                end

                ST_RAY_CHK: begin
                    if (!ray_en[ray_idx]) begin
                        if (ray_idx == RAY_W'(NUM_RAYS - 1)) begin
                            state <= ST_ROUND;
                        end else begin
                            ray_idx <= ray_idx + RAY_W'(1);
                        end
                    end else begin
                        // Kick shared sv_nco_cordic (3-cycle latency overlaps BRAM reads!)
                        nco_en           <= 1'b1;
                        nco_phase_offset <= ray_phase_acc[ray_idx];
                        state            <= ST_RD0;
                    end
                end

                ST_RD0: begin
                    p_re[0] <= signed'(rd_word[15:0]);
                    p_im[0] <= signed'(rd_word[31:16]);
                    state   <= ST_RD1;
                end

                ST_RD1: begin
                    p_re[1] <= signed'(rd_word[15:0]);
                    p_im[1] <= signed'(rd_word[31:16]);
                    state   <= ST_RD2;
                end

                ST_RD2: begin
                    p_re[2] <= signed'(rd_word[15:0]);
                    p_im[2] <= signed'(rd_word[31:16]);
                    // NCO result from ST_RAY_CHK is valid right around ST_RD2/ST_RD3
                    if (nco_tvalid) begin
                        latched_cos <= nco_cos;
                        latched_sin <= nco_sin;
                    end
                    state <= ST_RD3;
                end

                ST_RD3: begin
                    p_re[3] <= signed'(rd_word[15:0]);
                    p_im[3] <= signed'(rd_word[31:16]);
                    if (nco_tvalid) begin
                        latched_cos <= nco_cos;
                        latched_sin <= nco_sin;
                    end
                    state <= ST_FARROW;
                end

                ST_FARROW: begin
                    farrow_re <= eval_farrow_q15(p_re[0], p_re[1], p_re[2], p_re[3], cur_mu_q16);
                    farrow_im <= eval_farrow_q15(p_im[0], p_im[1], p_im[2], p_im[3], cur_mu_q16);
                    state     <= ST_ROTATE;
                end

                ST_ROTATE: begin
                    // Bypass rotator when Doppler phase == 0 for bit-exact unity gain
                    if (ray_phase_acc[ray_idx] == 32'd0 && ray_doppler_word[ray_idx] == 32'd0) begin
                        rot_re <= farrow_re;
                        rot_im <= farrow_im;
                    end else begin
                        rot_re <= round_sat_q15(rot_re_full);
                        rot_im <= round_sat_q15(rot_im_full);
                    end
                    state <= ST_MAC;
                end

                ST_MAC: begin
                    acc_re <= acc_re + {{7{cmul_re[32]}}, cmul_re};
                    acc_im <= acc_im + {{7{cmul_im[32]}}, cmul_im};
                    // Advance per-ray Doppler phase & wideband delay drift for next sample
                    ray_phase_acc[ray_idx] <= ray_phase_acc[ray_idx] + ray_doppler_word[ray_idx];
                    ray_delay_pos[ray_idx] <= ray_delay_pos[ray_idx] + {{(DELAY_W){ray_delay_step[ray_idx][15]}}, ray_delay_step[ray_idx]};

                    if (ray_idx == RAY_W'(NUM_RAYS - 1)) begin
                        state <= ST_ROUND;
                    end else begin
                        ray_idx <= ray_idx + RAY_W'(1);
                        state   <= ST_RAY_CHK;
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
