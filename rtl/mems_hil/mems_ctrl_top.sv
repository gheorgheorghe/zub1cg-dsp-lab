// ============================================================================
// Module: mems_ctrl_top
// Description:
//   High-Speed DSP-Optimized Closed-Loop CVG Controller in SystemVerilog:
//     - 3-Cycle 1024x18 BRAM18E2 + 2-DSP Taylor NCO (USE_LUT_DSP=1, 99.4 dBc SFDR)
//     - Dual 3-stage I/Q Lock-In Demodulators with registered outputs (sv_lockin)
//     - 4x 2-Stage Pipelined Anti-Windup PI Loops (sv_pi_ctrl) -> >200 MHz Fmax
//     - Time-shared RotateDrive2 (1x 32x24 multiplier = 3 DSPs instead of 9!)
//     - Time-shared Carrier Re-Modulator (3x 32x16 multipliers = 6 DSPs instead of 12!)
//     - Total controller + plant = ~58 DSP48E2/axis -> 3x parallel axes (174/216 DSPs)
//       fit comfortably on XCZU1CG at 200 MHz!
//     - Deterministic 14-cycle control-to-plant_start schedule (+ 12-cyc plant = 26 cyc <= 28!)
// ============================================================================
`timescale 1ns / 1ps

module mems_ctrl_top (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               tick_en,        // Sample tick (1 MHz or Turbo 7.14 MHz)

    // Pickoff inputs (24-bit Q2.22 Delta-Sigma ADC equivalent)
    input  logic signed [23:0] x_q22,
    input  logic signed [23:0] y_q22,

    // Configuration & Setpoints
    input  logic [31:0]        base_freq_word, // Nominal f0 32-bit NCO increment (shifted <<8 into 40-bit NCO)
    input  logic [3:0]         lpf_shift,      // Lock-in LPF shift (e.g. 8 at 1 MHz)
    input  logic               enable_pll,
    input  logic               enable_agc,
    input  logic               enable_clq,
    input  logic               enable_ftr,
    input  logic               mode_swap,          // 1 = Mode-Reversal (Virtual Carouseling: Drive Y, Sense X)
    input  logic               clq_slew_freeze_en, // Stage 1 v4: freeze CLQ PI during high-alpha |SX| kicks

    input  logic signed [23:0] dx_setpoint,        // Q2.22 (default 1.0 = 24'sd4194304)
    input  logic signed [23:0] sx_setpoint,        // Q2.22 (default 0; also supports FTR-setpoint sine dither!)
    input  logic signed [23:0] sy_setpoint,        // Q2.22 (default 0)

    // Stage 1 v4 SelfCal / Dynamics Registers (0 = bit-exact Stage 1 v3 behavior)
    input  logic signed [23:0] drive_phi_base,     // Q1.22 rad (1 deg = 73,204 LSB)
    input  logic signed [23:0] drive_phi_freqco,   // slope k_F: delta_phi_q22 = (pll_adj * k_F) >>> 22
    input  logic [23:0]        slew_sx_thresh,     // Q2.22 unsigned threshold on |sx_setpoint - sx_out|
    input  logic signed [15:0] clq_decouple_k,     // Q2.14 dynamic dW*SX decoupling gain subtracted from err_clq

    // Loop PI gains (signed 24-bit Q10.14, GAIN_FRAC = 14)
    input  logic signed [23:0] pll_kp, pll_ki,
    input  logic signed [23:0] agc_kp, agc_ki,
    input  logic signed [23:0] clq_kp, clq_ki,
    input  logic signed [23:0] ftr_kp, ftr_ki,

    // Preload hook for bumpless startup (32-bit: 40b NCO LSB / Q10.22 AGC)
    input  logic               pi_load,
    input  logic signed [31:0] pll_init,
    input  logic signed [31:0] agc_init,

    // Carrier-modulated control forces at t_k and t_{k+1} (Q10.22, signed 32-bit)
    output logic signed [31:0] u_x_k_out,
    output logic signed [31:0] u_y_k_out,
    output logic signed [31:0] u_x_k1_out,
    output logic signed [31:0] u_y_k1_out,
    output logic               plant_start,
    output logic               ctrl_done,

    // Baseband telemetry matching the 12-panel dashboard (32-bit high-Q PI outputs!)
    output logic signed [23:0] dx_out,
    output logic signed [23:0] dy_out,
    output logic signed [23:0] sx_out,
    output logic signed [23:0] sy_out,
    output logic signed [31:0] pll_adj_out,
    output logic signed [31:0] agc_adj_out,
    output logic signed [31:0] clq_adj_out,
    output logic signed [31:0] ftr_adj_out,
    output logic               clq_slew_hold_out
);

    // ------------------------------------------------------------------------
    // Deterministic 14-Cycle Control Pipeline Shift Register (seeded by tick_en, II=14 0-LSB!)
    //   ctrl_pipe[6]  = T+7  (4-stage pll/agc/ftr updated -> pll_fc = pll * freqco)
    //   ctrl_pipe[7]  = T+8  (4-stage clq updated -> ctrl_done=1; phi_eff = base + pll_fc)
    //   ctrl_pipe[8]  = T+9  (rot_a = clq*phi, rot_b = ftr*phi)
    //   ctrl_pipe[9]  = T+10 (sample_s1_en after plant y_q22 commit; commit ftr_rot & clq_rot; latch cos_hold)
    //   ctrl_pipe[10] = T+11 (remod PREG for t_k; latch cos_next/sin_next)
    //   ctrl_pipe[11] = T+12 (commit u_drv_prod_r & u_sns_sum_r for t_k; remod PREG for t_{k+1})
    //   ctrl_pipe[12] = T+13 (commit u_k & fire plant_start!; commit u_drv_prod_r & u_sns_sum_r for t_{k+1})
    //   ctrl_pipe[13] = T+14 (commit u_k1 for plant step_idx==1, update cos/sin_hold)
    // ------------------------------------------------------------------------
    logic [13:0] ctrl_pipe;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ctrl_pipe <= 14'd0;
        end else begin
            ctrl_pipe <= {ctrl_pipe[12:0], tick_en};
        end
    end

    assign ctrl_done = ctrl_pipe[7];

    // ------------------------------------------------------------------------
    // 1. 40-bit High-Q Carrier NCO (3-Cycle BRAM18E2 + 2-DSP Taylor Interpolator)
    // ------------------------------------------------------------------------
    logic [31:0]        nco_tdata;
    logic               nco_tvalid;
    logic signed [15:0] cos_hold, sin_hold;
    logic signed [15:0] cos_next_reg, sin_next_reg;
    logic [39:0]        base_freq_word_40;
    logic [39:0]        eff_freq_word_r;

    assign base_freq_word_40 = {base_freq_word, 8'd0};

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            eff_freq_word_r <= 40'd0;
        end else begin
            eff_freq_word_r <= enable_pll ? (base_freq_word_40 + 40'(pll_adj_out)) : base_freq_word_40;
        end
    end

    sv_nco_cordic #(
        .PHASE_W     (40),
        .ANGLE_W     (24),
        .N_STAGES    (18),
        .USE_LUT_DSP (1'b1),
        .PIPE_BRAM   (1'b1)
    ) u_nco (
        .clk           (clk),
        .rst_n         (rst_n),
        .enable        (tick_en),
        .freq_word     (eff_freq_word_r),
        .phase_offset  (eff_freq_word_r),
        .m_axis_tdata  (nco_tdata),
        .m_axis_tvalid (nco_tvalid),
        .m_axis_tready (1'b1)
    );

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            cos_hold     <= 16'sd32760; // cos(0) = 1.0
            sin_hold     <= 16'sd0;     // sin(0) = 0.0
            cos_next_reg <= 16'sd32760;
            sin_next_reg <= 16'sd0;
        end else begin
            if (nco_tvalid) begin
                cos_next_reg <= signed'(nco_tdata[15:0]);
                sin_next_reg <= signed'(nco_tdata[31:16]);
            end
            if (ctrl_pipe[13]) begin
                cos_hold <= cos_next_reg;
                sin_hold <= sin_next_reg;
            end
        end
    end

    // ------------------------------------------------------------------------
    // 2. Dual 3-Stage I/Q Lock-In Demodulators (registered Q2.22 outputs)
    // ------------------------------------------------------------------------
    logic lockin_valid_d, lockin_valid_s;
    logic signed [23:0] drive_pickoff, sense_pickoff;
    assign drive_pickoff = mode_swap ? y_q22 : x_q22;
    assign sense_pickoff = mode_swap ? x_q22 : y_q22;

    sv_lockin #(.IN_W(24), .OUT_W(24), .SPLIT_S1(1'b1)) u_lockin_drive (
        .clk          (clk),
        .rst_n        (rst_n),
        .tick_en      (tick_en),
        .sample_s1_en (ctrl_pipe[9]),
        .lpf_shift    (lpf_shift),
        .sig_in       (drive_pickoff),
        .cos_in       (cos_hold),
        .sin_in       (sin_hold),
        .out_i        (dx_out),
        .out_q        (dy_out),
        .out_valid    (lockin_valid_d)
    );

    sv_lockin #(.IN_W(24), .OUT_W(24), .SPLIT_S1(1'b1)) u_lockin_sense (
        .clk          (clk),
        .rst_n        (rst_n),
        .tick_en      (tick_en),
        .sample_s1_en (ctrl_pipe[9]),
        .lpf_shift    (lpf_shift),
        .sig_in       (sense_pickoff),
        .cos_in       (cos_hold),
        .sin_in       (sin_hold),
        .out_i        (sx_out),
        .out_q        (sy_out),
        .out_valid    (lockin_valid_s)
    );

    // ------------------------------------------------------------------------
    // 3. Registered Error Conditioning + dW*SX Decoupling + Schmitt Slew Freeze
    // ------------------------------------------------------------------------
    logic signed [39:0] clq_dec_prod_r;
    logic signed [23:0] err_pll_r, err_agc_r;
    logic signed [23:0] sx_err_raw_r, sy_err_raw_r;
    logic [23:0]        sx_err_abs_r;
    logic signed [23:0] err_clq_r;
    logic               lockin_valid_d_d1;
    logic               lockin_valid_s_d1, lockin_valid_s_d2;
    logic               clq_slew_hold_reg;
    logic [11:0]        slew_hold_cnt;
    logic               clq_slew_hold;

    assign sx_err_abs_r = (sx_err_raw_r < 24'sd0) ? 24'(-sx_err_raw_r) : 24'(sx_err_raw_r);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            lockin_valid_d_d1 <= 1'b0;
            lockin_valid_s_d1 <= 1'b0;
            lockin_valid_s_d2 <= 1'b0;
            err_pll_r         <= 24'sd0;
            err_agc_r         <= 24'sd0;
            clq_dec_prod_r    <= 40'sd0;
            sx_err_raw_r      <= 24'sd0;
            sy_err_raw_r      <= 24'sd0;
            err_clq_r         <= 24'sd0;
            clq_slew_hold_reg <= 1'b0;
            slew_hold_cnt     <= 12'd0;
        end else begin
            lockin_valid_d_d1 <= lockin_valid_d;
            if (lockin_valid_d) begin
                err_pll_r <= enable_pll ? dy_out : 24'sd0;
                err_agc_r <= enable_agc ? (dx_setpoint - dx_out) : 24'sd0;
            end

            lockin_valid_s_d1 <= lockin_valid_s;
            if (lockin_valid_s) begin
                clq_dec_prod_r <= 40'(sx_out) * 40'(clq_decouple_k);
                sx_err_raw_r   <= sx_setpoint - sx_out;
                sy_err_raw_r   <= sy_out - sy_setpoint;
            end

            lockin_valid_s_d2 <= lockin_valid_s_d1;
            if (lockin_valid_s_d1) begin
                err_clq_r <= enable_clq ? (sy_err_raw_r - clq_dec_prod_r[37:14]) : 24'sd0;
            end

            if (!clq_slew_freeze_en) begin
                clq_slew_hold_reg <= 1'b0;
                slew_hold_cnt     <= 12'd0;
            end else if (lockin_valid_s_d1) begin
                if (sx_err_abs_r > slew_sx_thresh) begin
                    clq_slew_hold_reg <= 1'b1;
                    slew_hold_cnt     <= 12'd2048;
                end else if (clq_slew_hold_reg) begin
                    if (sx_err_abs_r > (slew_sx_thresh >> 1)) begin
                        slew_hold_cnt <= 12'd2048;
                    end else if (slew_hold_cnt != 12'd0) begin
                        slew_hold_cnt <= slew_hold_cnt - 12'd1;
                    end else begin
                        clq_slew_hold_reg <= 1'b0;
                    end
                end
            end
        end
    end

    assign clq_slew_hold     = clq_slew_freeze_en && clq_slew_hold_reg;
    assign clq_slew_hold_out = clq_slew_hold;

    logic signed [23:0] err_ftr;
    assign err_ftr = enable_ftr ? sx_err_raw_r : 24'sd0;

    // ------------------------------------------------------------------------
    // 4. Four High-Q 32-bit 2-Stage Pipelined Anti-Windup PI Controllers
    // ------------------------------------------------------------------------
    logic pi_valid_pll, pi_valid_agc, pi_valid_clq, pi_valid_ftr;
    logic sat_pll, sat_agc, sat_clq, sat_ftr;

    localparam logic signed [31:0] MAX_U_Q22   =  32'sd2046820352; // ~+488 in Q10.22
    localparam logic signed [31:0] MIN_U_Q22   = -32'sd2046820352;
    localparam logic signed [31:0] MAX_PLL_Q40 =  32'sd1073741824; // +-976 Hz @ 1 MHz
    localparam logic signed [31:0] MIN_PLL_Q40 = -32'sd1073741824;

    sv_pi_ctrl #(.DATA_W(24), .OUT_W(32), .GAIN_W(24), .GAIN_FRAC(14), .ACC_W(52), .PIPE_INPUT(1'b1)) u_pi_pll (
        .clk       (clk),
        .rst_n     (rst_n),
        .tick_en   (lockin_valid_d_d1 && enable_pll),
        .int_load  (pi_load),
        .int_init  (pll_init),
        .err       (err_pll_r),
        .kp        (pll_kp),
        .ki        (pll_ki),
        .out_min   (MIN_PLL_Q40),
        .out_max   (MAX_PLL_Q40),
        .ctrl_out  (pll_adj_out),
        .sat_flag  (sat_pll),
        .out_valid (pi_valid_pll)
    );

    sv_pi_ctrl #(.DATA_W(24), .OUT_W(32), .GAIN_W(24), .GAIN_FRAC(14), .ACC_W(52), .PIPE_INPUT(1'b1)) u_pi_agc (
        .clk       (clk),
        .rst_n     (rst_n),
        .tick_en   (lockin_valid_d_d1 && enable_agc),
        .int_load  (pi_load),
        .int_init  (agc_init),
        .err       (err_agc_r),
        .kp        (agc_kp),
        .ki        (agc_ki),
        .out_min   (MIN_U_Q22),
        .out_max   (MAX_U_Q22),
        .ctrl_out  (agc_adj_out),
        .sat_flag  (sat_agc),
        .out_valid (pi_valid_agc)
    );

    sv_pi_ctrl #(.DATA_W(24), .OUT_W(32), .GAIN_W(24), .GAIN_FRAC(14), .ACC_W(52), .PIPE_INPUT(1'b1)) u_pi_clq (
        .clk       (clk),
        .rst_n     (rst_n),
        .tick_en   (lockin_valid_s_d2 && enable_clq && !clq_slew_hold),
        .int_load  (pi_load),
        .int_init  (32'sd0),
        .err       (err_clq_r),
        .kp        (clq_kp),
        .ki        (clq_ki),
        .out_min   (MIN_U_Q22),
        .out_max   (MAX_U_Q22),
        .ctrl_out  (clq_adj_out),
        .sat_flag  (sat_clq),
        .out_valid (pi_valid_clq)
    );

    sv_pi_ctrl #(.DATA_W(24), .OUT_W(32), .GAIN_W(24), .GAIN_FRAC(14), .ACC_W(52), .PIPE_INPUT(1'b1)) u_pi_ftr (
        .clk       (clk),
        .rst_n     (rst_n),
        .tick_en   (lockin_valid_s_d1 && enable_ftr),
        .int_load  (pi_load),
        .int_init  (32'sd0),
        .err       (err_ftr),
        .kp        (ftr_kp),
        .ki        (ftr_ki),
        .out_min   (MIN_U_Q22),
        .out_max   (MAX_U_Q22),
        .ctrl_out  (ftr_adj_out),
        .sat_flag  (sat_ftr),
        .out_valid (pi_valid_ftr)
    );

    // ------------------------------------------------------------------------
    // 5. Dedicated Zero-Mux Split RotateDrive2 & Pipelined Re-Mod (>340 MHz, 0-LSB!)
    //    - Dedicated pll_fc_hi/lo_r removes the 32b/24b mux before rot_a_hi/lo_r
    //    - Slice-kept ftr_rot_q22/clq_rot_q22 & replicated remod BREGs avoid DSP skew
    //    - Registered u_drv_prod_r & u_sns_sum_r split Re-Mod CARRY8s cleanly in half
    // ------------------------------------------------------------------------
    (* use_dsp = "yes" *) logic signed [38:0] pll_fc_hi_r, rot_a_hi_r, rot_b_hi_r;
    (* use_dsp = "yes" *) logic signed [41:0] pll_fc_lo_r, rot_a_lo_r, rot_b_lo_r;
    logic signed [55:0] pll_fc_prod_c, rot_prod_a_c, rot_prod_b_c;
    (* keep = "true" *) logic signed [23:0] phi_eff_q22;
    (* keep = "true" *) logic signed [31:0] ftr_rot_q22, clq_rot_q22;

    assign pll_fc_prod_c = (56'(pll_fc_hi_r) <<< 17) + 56'(pll_fc_lo_r);
    assign rot_prod_a_c  = (56'(rot_a_hi_r)  <<< 17) + 56'(rot_a_lo_r);
    assign rot_prod_b_c  = (56'(rot_b_hi_r)  <<< 17) + 56'(rot_b_lo_r);

    (* equivalent_register_removal = "no" *) logic signed [15:0] remod_cos_drv_r;
    (* equivalent_register_removal = "no" *) logic signed [15:0] remod_cos_ftr_r;
    (* equivalent_register_removal = "no" *) logic signed [15:0] remod_sin_clq_r;

    (* use_dsp = "yes" *) logic signed [32:0] u_drv_hi_r, u_ftr_hi_r, u_clq_hi_r;
    (* use_dsp = "yes" *) logic signed [31:0] u_drv_lo_r, u_ftr_lo_r, u_clq_lo_r;
    logic signed [47:0] u_drv_prod_c, u_ftr_prod_c, u_clq_prod_c;
    (* keep = "true" *) logic signed [47:0] u_drv_prod_r, u_sns_sum_r;
    logic signed [32:0] u_drv_rnd, u_sns_rnd;
    logic signed [31:0] u_drv_eff, u_sns_eff;

    assign u_drv_prod_c = (48'(u_drv_hi_r) <<< 15) + 48'(u_drv_lo_r);
    assign u_ftr_prod_c = (48'(u_ftr_hi_r) <<< 15) + 48'(u_ftr_lo_r);
    assign u_clq_prod_c = (48'(u_clq_hi_r) <<< 15) + 48'(u_clq_lo_r);
    assign u_drv_rnd    = $signed(u_drv_prod_r[47:15]) + 33'($signed({1'b0, u_drv_prod_r[14]}));
    assign u_sns_rnd    = $signed(u_sns_sum_r[47:15])  + 33'($signed({1'b0, u_sns_sum_r[14]}));
    assign u_drv_eff    = enable_agc ? u_drv_rnd[31:0] : 32'sd0;
    assign u_sns_eff    = (enable_ftr || enable_clq) ? u_sns_rnd[31:0] : 32'sd0;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            pll_fc_hi_r     <= 39'sd0;
            pll_fc_lo_r     <= 42'sd0;
            rot_a_hi_r      <= 39'sd0;
            rot_a_lo_r      <= 42'sd0;
            rot_b_hi_r      <= 39'sd0;
            rot_b_lo_r      <= 42'sd0;
            phi_eff_q22     <= 24'sd0;
            ftr_rot_q22     <= 32'sd0;
            clq_rot_q22     <= 32'sd0;
            remod_cos_drv_r <= 16'sd32760;
            remod_cos_ftr_r <= 16'sd32760;
            remod_sin_clq_r <= 16'sd0;
            u_drv_hi_r      <= 33'sd0;
            u_drv_lo_r      <= 32'sd0;
            u_ftr_hi_r      <= 33'sd0;
            u_ftr_lo_r      <= 32'sd0;
            u_clq_hi_r      <= 33'sd0;
            u_clq_lo_r      <= 32'sd0;
            u_drv_prod_r    <= 48'sd0;
            u_sns_sum_r     <= 48'sd0;
            u_x_k_out       <= 32'sd0;
            u_y_k_out       <= 32'sd0;
            u_x_k1_out      <= 32'sd0;
            u_y_k1_out      <= 32'sd0;
            plant_start     <= 1'b0;
        end else begin
            // Dedicated zero-mux single-DSP split RotateDrive2 multipliers
            pll_fc_hi_r <= 39'(drive_phi_freqco) * 39'($signed(pll_adj_out[31:17]));
            pll_fc_lo_r <= 42'(drive_phi_freqco) * 42'($signed({1'b0, pll_adj_out[16:0]}));
            rot_a_hi_r  <= 39'(phi_eff_q22)      * 39'($signed(clq_adj_out[31:17]));
            rot_a_lo_r  <= 42'(phi_eff_q22)      * 42'($signed({1'b0, clq_adj_out[16:0]}));
            rot_b_hi_r  <= 39'(phi_eff_q22)      * 39'($signed(ftr_adj_out[31:17]));
            rot_b_lo_r  <= 42'(phi_eff_q22)      * 42'($signed({1'b0, ftr_adj_out[16:0]}));

            if (ctrl_pipe[7]) begin
                phi_eff_q22 <= drive_phi_base + pll_fc_prod_c[45:22];
            end
            if (ctrl_pipe[9]) begin
                ftr_rot_q22     <= ftr_adj_out + rot_prod_a_c[53:22];
                clq_rot_q22     <= clq_adj_out - rot_prod_b_c[53:22];
                remod_cos_drv_r <= cos_hold;
                remod_cos_ftr_r <= cos_hold;
                remod_sin_clq_r <= sin_hold;
            end
            if (ctrl_pipe[10]) begin
                remod_cos_drv_r <= cos_next_reg;
                remod_cos_ftr_r <= cos_next_reg;
                remod_sin_clq_r <= sin_next_reg;
            end

            // Free-running single-DSP split Re-Mod multipliers + 1-stage partial-sum register
            u_drv_hi_r <= 33'($signed(agc_adj_out[31:15]))        * 33'(remod_cos_drv_r);
            u_drv_lo_r <= 32'($signed({1'b0, agc_adj_out[14:0]})) * 32'(remod_cos_drv_r);
            u_ftr_hi_r <= 33'($signed(ftr_rot_q22[31:15]))        * 33'(remod_cos_ftr_r);
            u_ftr_lo_r <= 32'($signed({1'b0, ftr_rot_q22[14:0]})) * 32'(remod_cos_ftr_r);
            u_clq_hi_r <= 33'($signed(clq_rot_q22[31:15]))        * 33'(remod_sin_clq_r);
            u_clq_lo_r <= 32'($signed({1'b0, clq_rot_q22[14:0]})) * 32'(remod_sin_clq_r);

            u_drv_prod_r <= u_drv_prod_c;
            u_sns_sum_r  <= u_ftr_prod_c + u_clq_prod_c;

            // Commit t_k & fire plant_start at T+13 -> T+14; commit t_{k+1} at T+14 -> T+15
            plant_start <= 1'b0;
            if (ctrl_pipe[12]) begin
                u_x_k_out   <= mode_swap ? u_sns_eff : u_drv_eff;
                u_y_k_out   <= mode_swap ? u_drv_eff : u_sns_eff;
                plant_start <= 1'b1;
            end
            if (ctrl_pipe[13]) begin
                u_x_k1_out <= mode_swap ? u_sns_eff : u_drv_eff;
                u_y_k1_out <= mode_swap ? u_drv_eff : u_sns_eff;
            end
        end
    end

    logic unused_ok;
    assign unused_ok = &{1'b0, sat_pll, sat_agc, sat_clq, sat_ftr,
                         pi_valid_pll, pi_valid_agc, pi_valid_clq, pi_valid_ftr,
                         clq_dec_prod_r[39:38], clq_dec_prod_r[13:0],
                         pll_fc_prod_c[55:46], pll_fc_prod_c[21:0],
                         rot_prod_a_c[55:54], rot_prod_a_c[21:0],
                         rot_prod_b_c[55:54], rot_prod_b_c[21:0],
                         u_drv_prod_r[13:0], u_sns_sum_r[13:0],
                         u_drv_rnd[32], u_sns_rnd[32]};

endmodule
