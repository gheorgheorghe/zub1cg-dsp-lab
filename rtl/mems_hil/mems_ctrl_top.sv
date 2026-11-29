// ============================================================================
// Module: mems_ctrl_top
// Description:
//   Complete Closed-Loop CVG Controller in SystemVerilog:
//     - Zero-DSP 32-bit CORDIC NCO (sv_nco_cordic)
//     - Dual 3-stage I/Q Lock-In Demodulators (sv_lockin) -> DX, DY, SX, SY
//     - 4x Anti-Windup PI Loops (sv_pi_ctrl) -> PLLAdj, AGCAdj, CLQAdj, FTRAdj
//     - Drive & Sense Carrier Re-Modulators -> u_x, u_y (Q10.22)
//
//   Fixed-point conventions:
//     - Pickoffs x_q14, y_q14 : signed 16-bit Q2.14 (1.0 = 16384)
//     - Demod DX, DY, SX, SY  : signed 24-bit Q2.22 (1.0 = 4,194,304)
//     - AGCAdj, CLQAdj, FTRAdj: signed 24-bit Q10.14 (1.0 = 16384, range [-512,+512))
//     - PLLAdj                : signed 24-bit frequency tuning word offset
//                               (shifted left by 4 and added to 32-bit base_freq_word)
//     - Actuation u_x, u_y    : signed 32-bit Q10.22 fed straight to mems_plant_2dof
// ============================================================================
`timescale 1ns / 1ps

module mems_ctrl_top (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               tick_en,        // Sample tick (e.g. 1 MHz or 200 kHz)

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
    // 1. 40-bit High-Q Carrier NCO (0.91 uHz/LSB @ 1 MHz — 924x finer than Q=5M HRG!)
    // ------------------------------------------------------------------------
    logic [31:0]        nco_tdata;
    logic               nco_tvalid;
    logic signed [15:0] cos_q15;
    logic signed [15:0] sin_q15;
    logic [39:0]        base_freq_word_40;
    logic [39:0]        eff_freq_word;

    assign base_freq_word_40 = {base_freq_word, 8'd0};
    assign eff_freq_word     = enable_pll ? (base_freq_word_40 + 40'(pll_adj_out)) : base_freq_word_40;

    logic signed [15:0] cos_hold, sin_hold;
    logic [39:0]        phase_acc;
    logic               nco_fire;

    sv_nco_cordic #(.PHASE_W(40), .ANGLE_W(24), .N_STAGES(18)) u_nco (
        .clk           (clk),
        .rst_n         (rst_n),
        .enable        (tick_en),
        .freq_word     (eff_freq_word),
        .phase_offset  (eff_freq_word),
        .m_axis_tdata  (nco_tdata),
        .m_axis_tvalid (nco_tvalid),
        .m_axis_tready (1'b1)
    );

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            cos_hold  <= 16'sd32760; // cos(0) = 1.0
            sin_hold  <= 16'sd0;     // sin(0) = 0.0
            phase_acc <= 40'd0;
            nco_fire  <= 1'b0;
        end else begin
            nco_fire <= nco_tvalid;
            if (nco_tvalid) begin
                cos_hold <= signed'(nco_tdata[15:0]);
                sin_hold <= signed'(nco_tdata[31:16]);
            end
            if (tick_en) begin
                phase_acc <= phase_acc + eff_freq_word;
            end
        end
    end

    assign cos_q15 = cos_hold;
    assign sin_q15 = sin_hold;

    // ------------------------------------------------------------------------
    // 2. Dual 3-Stage I/Q Lock-In Demodulators (24-bit Q2.22 pickoff -> Q2.22)
    //    mode_swap = 0: Drive = X, Sense = Y (normal)
    //    mode_swap = 1: Drive = Y, Sense = X (Mode-Reversal chops anisodamping!)
    // ------------------------------------------------------------------------
    logic lockin_valid_d, lockin_valid_s;
    logic signed [23:0] drive_pickoff, sense_pickoff;
    assign drive_pickoff = mode_swap ? y_q22 : x_q22;
    assign sense_pickoff = mode_swap ? x_q22 : y_q22;

    sv_lockin #(.IN_W(24), .OUT_W(24)) u_lockin_drive (
        .clk       (clk),
        .rst_n     (rst_n),
        .tick_en   (tick_en),
        .lpf_shift (lpf_shift),
        .sig_in    (drive_pickoff),
        .cos_in    (cos_q15),
        .sin_in    (sin_q15),
        .out_i     (dx_out),
        .out_q     (dy_out),
        .out_valid (lockin_valid_d)
    );

    sv_lockin #(.IN_W(24), .OUT_W(24)) u_lockin_sense (
        .clk       (clk),
        .rst_n     (rst_n),
        .tick_en   (tick_en),
        .lpf_shift (lpf_shift),
        .sig_in    (sense_pickoff),
        .cos_in    (cos_q15),
        .sin_in    (sin_q15),
        .out_i     (sx_out),
        .out_q     (sy_out),
        .out_valid (lockin_valid_s)
    );

    // ------------------------------------------------------------------------
    // 3. Four High-Q 32-bit Anti-Windup PI Controllers (Q2.22 err -> Q10.22 out)
    //    GAIN_FRAC = 14 (signed 24-bit Q10.14 gains, range [-512, +512))
    //    256x finer FTR/CLQ/AGC resolution (0.06-0.09 deg/hr per LSB!)
    // ------------------------------------------------------------------------
    logic signed [23:0] err_pll, err_agc, err_clq, err_ftr;
    logic               pi_valid_pll, pi_valid_agc, pi_valid_clq, pi_valid_ftr;
    logic               sat_pll, sat_agc, sat_clq, sat_ftr;

    // Stage 1 v4: 2-Stage Pipelined dW*SX Decoupling + Schmitt-Trigger Slew-Aware CLQ Freeze
    //   Enter freeze when |sx_setpoint - sx_out| > slew_sx_thresh (T_hi)
    //   Exit freeze only after |err| < (T_hi >> 1) continuously for 2048 ticks (~2 ms)
    //   Pipelining breaks the DSP-to-DSP cascade into u_pi_clq so Vivado closes >+0.8 ns WNS.
    logic signed [39:0] clq_dec_prod_r;
    logic signed [23:0] sx_err_raw_r, sy_err_raw_r;
    logic [23:0]        sx_err_abs_r;
    logic signed [23:0] err_clq_r;
    logic               lockin_valid_s_d1, lockin_valid_s_d2;
    logic               clq_slew_hold_reg;
    logic [11:0]        slew_hold_cnt;
    logic               clq_slew_hold;

    assign sx_err_abs_r = (sx_err_raw_r < 24'sd0) ? 24'(-sx_err_raw_r) : 24'(sx_err_raw_r);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            lockin_valid_s_d1 <= 1'b0;
            lockin_valid_s_d2 <= 1'b0;
            clq_dec_prod_r    <= 40'sd0;
            sx_err_raw_r      <= 24'sd0;
            sy_err_raw_r      <= 24'sd0;
            err_clq_r         <= 24'sd0;
            clq_slew_hold_reg <= 1'b0;
            slew_hold_cnt     <= 12'd0;
        end else begin
            // Stage 1 (T -> T+1): register DSP decoupling multiply + raw sense errors
            lockin_valid_s_d1 <= lockin_valid_s;
            if (lockin_valid_s) begin
                clq_dec_prod_r <= 40'(sx_out) * 40'(clq_decouple_k);
                sx_err_raw_r   <= sx_setpoint - sx_out;
                sy_err_raw_r   <= sy_out - sy_setpoint;
            end

            // Stage 2 (T+1 -> T+2): register decoupled CLQ error + Schmitt-trigger freeze state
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

    // Pure registered freeze flag drives u_pi_clq.tick_en on lockin_valid_s_d2 (exact same sample!)
    assign clq_slew_hold     = clq_slew_freeze_en && clq_slew_hold_reg;
    assign clq_slew_hold_out = clq_slew_hold;

    assign err_pll = enable_pll ? dy_out : 24'sd0;
    assign err_agc = enable_agc ? (dx_setpoint - dx_out) : 24'sd0;
    assign err_clq = err_clq_r;
    assign err_ftr = enable_ftr ? sx_err_raw_r : 24'sd0;

    localparam logic signed [31:0] MAX_U_Q22   =  32'sd2046820352; // ~+488 in Q10.22
    localparam logic signed [31:0] MIN_U_Q22   = -32'sd2046820352;
    localparam logic signed [31:0] MAX_PLL_Q40 =  32'sd1073741824; // +-976 Hz @ 1 MHz
    localparam logic signed [31:0] MIN_PLL_Q40 = -32'sd1073741824;

    sv_pi_ctrl #(.DATA_W(24), .OUT_W(32), .GAIN_W(24), .GAIN_FRAC(14), .ACC_W(52)) u_pi_pll (
        .clk       (clk),
        .rst_n     (rst_n),
        .tick_en   (lockin_valid_d && enable_pll),
        .int_load  (pi_load),
        .int_init  (pll_init),
        .err       (err_pll),
        .kp        (pll_kp),
        .ki        (pll_ki),
        .out_min   (MIN_PLL_Q40),
        .out_max   (MAX_PLL_Q40),
        .ctrl_out  (pll_adj_out),
        .sat_flag  (sat_pll),
        .out_valid (pi_valid_pll)
    );

    sv_pi_ctrl #(.DATA_W(24), .OUT_W(32), .GAIN_W(24), .GAIN_FRAC(14), .ACC_W(52)) u_pi_agc (
        .clk       (clk),
        .rst_n     (rst_n),
        .tick_en   (lockin_valid_d && enable_agc),
        .int_load  (pi_load),
        .int_init  (agc_init),
        .err       (err_agc),
        .kp        (agc_kp),
        .ki        (agc_ki),
        .out_min   (MIN_U_Q22),
        .out_max   (MAX_U_Q22),
        .ctrl_out  (agc_adj_out),
        .sat_flag  (sat_agc),
        .out_valid (pi_valid_agc)
    );

    sv_pi_ctrl #(.DATA_W(24), .OUT_W(32), .GAIN_W(24), .GAIN_FRAC(14), .ACC_W(52)) u_pi_clq (
        .clk       (clk),
        .rst_n     (rst_n),
        .tick_en   (lockin_valid_s_d2 && enable_clq && !clq_slew_hold),
        .int_load  (pi_load),
        .int_init  (32'sd0),
        .err       (err_clq),
        .kp        (clq_kp),
        .ki        (clq_ki),
        .out_min   (MIN_U_Q22),
        .out_max   (MAX_U_Q22),
        .ctrl_out  (clq_adj_out),
        .sat_flag  (sat_clq),
        .out_valid (pi_valid_clq)
    );

    sv_pi_ctrl #(.DATA_W(24), .OUT_W(32), .GAIN_W(24), .GAIN_FRAC(14), .ACC_W(52)) u_pi_ftr (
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
    // 4. Stage 1 v4 DRIVE_PHI_TEMPCO (2-Stage Pipelined RotateDrive2) + Re-Modulation:
    //      phi_eff_q22 = drive_phi_base + ((pll_adj_out * drive_phi_freqco) >>> 22)
    //      ftr_rot = ftr_adj + ((clq_adj * phi_eff_q22) >>> 22)
    //      clq_rot = clq_adj - ((ftr_adj * phi_eff_q22) >>> 22)
    //      u_x = AGCAdj * cos(phi)
    //      u_y = ftr_rot * cos(phi) + clq_rot * sin(phi)
    //    2-stage pipelining lets Vivado pack MREG+PREG inside DSP48E2 for >+0.8 ns WNS!
    // ------------------------------------------------------------------------
    logic signed [55:0] phi_slope_prod_r;
    logic signed [23:0] phi_eff_q22;
    logic signed [55:0] clq_phi_prod_r, ftr_phi_prod_r;
    logic signed [31:0] ftr_rot_q22, clq_rot_q22;
    logic               remod_k_en, remod_k_en_d1, remod_k_en_d2;

    assign remod_k_en = pi_valid_pll || pi_valid_agc || pi_valid_clq || pi_valid_ftr || lockin_valid_d;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            phi_slope_prod_r <= 56'sd0;
            phi_eff_q22      <= 24'sd0;
            clq_phi_prod_r   <= 56'sd0;
            ftr_phi_prod_r   <= 56'sd0;
            ftr_rot_q22      <= 32'sd0;
            clq_rot_q22      <= 32'sd0;
            remod_k_en_d1    <= 1'b0;
            remod_k_en_d2    <= 1'b0;
        end else begin
            phi_slope_prod_r <= 56'(pll_adj_out) * 56'(drive_phi_freqco);
            phi_eff_q22      <= drive_phi_base + phi_slope_prod_r[45:22];
            clq_phi_prod_r   <= 56'(clq_adj_out) * 56'(phi_eff_q22);
            ftr_phi_prod_r   <= 56'(ftr_adj_out) * 56'(phi_eff_q22);
            ftr_rot_q22      <= ftr_adj_out + clq_phi_prod_r[53:22];
            clq_rot_q22      <= clq_adj_out - ftr_phi_prod_r[53:22];
            remod_k_en_d1    <= remod_k_en;
            remod_k_en_d2    <= remod_k_en_d1;
        end
    end

    logic signed [15:0] cos_next_q15, sin_next_q15;
    assign cos_next_q15 = signed'(nco_tdata[15:0]);
    assign sin_next_q15 = signed'(nco_tdata[31:16]);

    logic signed [47:0] ux_k_prod, uy_k_ftr_prod, uy_k_clq_prod, uy_k_sum;
    logic signed [47:0] ux_k1_prod, uy_k1_ftr_prod, uy_k1_clq_prod, uy_k1_sum;

    assign ux_k_prod      = 48'(agc_adj_out) * 48'(cos_q15);
    assign uy_k_ftr_prod  = 48'(ftr_rot_q22) * 48'(cos_q15);
    assign uy_k_clq_prod  = 48'(clq_rot_q22) * 48'(sin_q15);
    assign uy_k_sum       = uy_k_ftr_prod + uy_k_clq_prod;

    assign ux_k1_prod     = 48'(agc_adj_out) * 48'(cos_next_q15);
    assign uy_k1_ftr_prod = 48'(ftr_rot_q22) * 48'(cos_next_q15);
    assign uy_k1_clq_prod = 48'(clq_rot_q22) * 48'(sin_next_q15);
    assign uy_k1_sum      = uy_k1_ftr_prod + uy_k1_clq_prod;

    logic signed [47:0] ux_k_rnd, uy_k_rnd, ux_k1_rnd, uy_k1_rnd;
    assign ux_k_rnd  = (ux_k_prod  + 48'sd16384) >>> 15;
    assign uy_k_rnd  = (uy_k_sum   + 48'sd16384) >>> 15;
    assign ux_k1_rnd = (ux_k1_prod + 48'sd16384) >>> 15;
    assign uy_k1_rnd = (uy_k1_sum  + 48'sd16384) >>> 15;

    logic signed [31:0] u_drv_k, u_sns_k, u_drv_k1, u_sns_k1;
    assign u_drv_k  = enable_agc ? ux_k_rnd[31:0] : 32'sd0;
    assign u_sns_k  = (enable_ftr || enable_clq) ? uy_k_rnd[31:0] : 32'sd0;
    assign u_drv_k1 = enable_agc ? ux_k1_rnd[31:0] : 32'sd0;
    assign u_sns_k1 = (enable_ftr || enable_clq) ? uy_k1_rnd[31:0] : 32'sd0;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            u_x_k_out   <= 32'sd0;
            u_y_k_out   <= 32'sd0;
            u_x_k1_out  <= 32'sd0;
            u_y_k1_out  <= 32'sd0;
            plant_start <= 1'b0;
        end else begin
            plant_start <= 1'b0;
            if (remod_k_en_d2) begin
                u_x_k_out <= mode_swap ? u_sns_k : u_drv_k;
                u_y_k_out <= mode_swap ? u_drv_k : u_sns_k;
            end
            if (nco_tvalid) begin
                u_x_k1_out  <= mode_swap ? u_sns_k1 : u_drv_k1;
                u_y_k1_out  <= mode_swap ? u_drv_k1 : u_sns_k1;
                plant_start <= 1'b1;
            end
        end
    end

    logic unused_ok;
    assign unused_ok = &{1'b0, phase_acc, nco_fire, sat_pll, sat_agc, sat_clq, sat_ftr,
                         pi_valid_pll, pi_valid_agc, pi_valid_clq, pi_valid_ftr,
                         clq_dec_prod_r[39:38], clq_dec_prod_r[13:0],
                         phi_slope_prod_r[55:46], phi_slope_prod_r[21:0],
                         clq_phi_prod_r[55:54], clq_phi_prod_r[21:0],
                         ftr_phi_prod_r[55:54], ftr_phi_prod_r[21:0],
                         ux_k_rnd[47:32], uy_k_rnd[47:32], ux_k1_rnd[47:32], uy_k1_rnd[47:32]};

endmodule
