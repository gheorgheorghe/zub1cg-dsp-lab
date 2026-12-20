// ============================================================================
// Module: mems_plant_2dof
// Description:
//   4-Lane Parallel Pipelined 48-bit Strang-Split 2-DOF Coriolis Vibratory
//   Gyroscope (CVG) Physics Plant for 200 MHz 3-Axis Turbo HIL on ZUBoard 1CG.
//
//   Upgrades:
//     - Pre-combines Coriolis + anisodamping coefficients into c_xy_x / c_xy_y,
//       eliminating 4 redundant 48x36 MACs (28 -> 24 MACs, lower round error).
//     - 4 parallel 48x37 multipliers with registered operands (AREG/BREG) +
//       registered product + registered shift/round for >230 MHz timing closure
//       even at 80.6% chip DSP utilization (3 parallel axes = 174/216 DSPs).
//     - Time-shares the 4 PRNG noise scalers onto 1 single DSP48E2 (steps 1..4).
//     - Registers x_q22 / y_q22 pickoff conversion to eliminate plant->lockin path.
//     - Completes 1 full 2-DOF Strang-split physics step in 15 clock cycles.
// ============================================================================
`timescale 1ns / 1ps

module mems_plant_2dof #(
    parameter bit LATE_UK1 = 1'b0 // 1: latch u_x_k1/u_y_k1 at step_idx==1 (1 cycle after tick_en) for overlapped ctrl
) (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               tick_en,       // 1-cycle strobe per physics step

    // State preload for deterministic startup / ringdown tests
    input  logic               state_load,
    input  logic signed [47:0] x_init,        // Q4.44
    input  logic signed [47:0] vx_init,       // Q4.44
    input  logic signed [47:0] y_init,        // Q4.44
    input  logic signed [47:0] vy_init,       // Q4.44

    // Runtime-programmable physics parameters (signed 36-bit)
    input  logic signed [35:0] cos_tx,        // cos(wx * Ts)   Q2.34
    input  logic signed [35:0] sin_tx,        // sin(wx * Ts)   Q2.34
    input  logic signed [35:0] cos_ty,        // cos(wy * Ts)   Q2.34
    input  logic signed [35:0] sin_ty,        // sin(wy * Ts)   Q2.34
    input  logic signed [35:0] half_gx_dt,    // 0.5*(wx/Qx)*Ts Q-6.42
    input  logic signed [35:0] half_gy_dt,    // 0.5*(wy/Qy)*Ts Q-6.42
    input  logic signed [35:0] half_kxy_dt,   // 0.5*k_xy*Ts    Q-6.42
    input  logic signed [35:0] half_gxy_dt,   // 0.5*g_xy*Ts    Q-6.42
    input  logic signed [35:0] half_cor_dt,   // 0.5*(2*Ag*Wz)*Ts Q-6.42
    input  logic signed [35:0] half_dt_q36,   // 0.5 * Ts in Q0.36

    // Modal control accelerations at t_k and t_{k+1} (Q10.22, signed 32-bit)
    input  logic signed [31:0] u_x_k,
    input  logic signed [31:0] u_y_k,
    input  logic signed [31:0] u_x_k1,
    input  logic signed [31:0] u_y_k1,

    // Optional PRNG thermal force, pickoff ADC, and slow RRW bias-walk injection
    input  logic [15:0]        force_noise_amp,
    input  logic [15:0]        adc_noise_amp,
    input  logic [19:0]        rrw_step_amp,
    input  logic [31:0]        noise_seed,

    // Pickoff outputs & 48-bit truth states
    output logic signed [15:0] x_q14,
    output logic signed [15:0] y_q14,
    output logic signed [23:0] x_q22,
    output logic signed [23:0] y_q22,
    output logic signed [47:0] x_state,
    output logic signed [47:0] vx_state,
    output logic signed [47:0] y_state,
    output logic signed [47:0] vy_state,
    output logic               step_done
);

    localparam int C_FRAC     = 34; // cos/sin (Q2.34): state(Q4.44) * coeff(Q2.34) -> >>> 34 -> Q4.44
    localparam int SMALL_FRAC = 42; // high-Q kick coeffs (Q-6.42): >>> 42 -> Q4.44
    localparam int U_SHIFT    = 14; // u(Q10.22) * half_dt(Q0.36) -> frac=58 -> >>> 14 -> Q4.44

    // Primary 48-bit Q4.44 states
    logic signed [47:0] x_r, vx_r, y_r, vy_r;

    // Intermediate Strang-split registers
    logic signed [47:0] vx_h, vy_h;
    logic signed [47:0] x_n, vx_rot, y_n, vy_rot;
    logic signed [47:0] vx_n;

    // Latched control inputs & combined cross-coupling coeffs for current step
    logic signed [31:0] uy0_r, ux1_r, uy1_r;
    logic signed [36:0] c_xy_x_r; // half_cor_dt - eff_half_gxy_dt
    logic signed [36:0] c_xy_y_r; // -(half_cor_dt + eff_half_gxy_dt)

    // 14-cycle micro-sequencer (0 = IDLE + Kick 1 X launch on tick_en, 1..13 = 4-lane Strang-split)
    logic [3:0] step_idx;
    logic       busy;
    (* equivalent_register_removal = "no" *) logic [3:0] busy_l;
    logic       state_load_d1;

    // ------------------------------------------------------------------------
    // 4-Lane xorshift32 CLT Pseudo-Gaussian PRNG (Time-Shared 1x DSP48E2)
    // ------------------------------------------------------------------------
    function automatic logic [31:0] xorshift32(input logic [31:0] s);
        logic [31:0] x;
        x = s;
        x = x ^ (x << 13);
        x = x ^ (x >> 17);
        x = x ^ (x << 5);
        return x;
    endfunction

    logic [31:0]        rng0, rng1, rng2, rng3;
    logic signed [9:0]  g_fx, g_fy, g_ax, g_ay;
    logic signed [9:0]  noise_g_sel;
    logic [15:0]        noise_amp_sel;
    logic signed [26:0] noise_prod_r;
    logic signed [26:0] noise_shf;
    logic signed [31:0] fn_x_q22_r, fn_y_q22_r;
    logic signed [23:0] an_x_q22_r, an_y_q22_r;

    assign g_fx = 10'(signed'(rng0[7:0]))   + 10'(signed'(rng1[7:0]))   +
                  10'(signed'(rng2[7:0]))   + 10'(signed'(rng3[7:0]));
    assign g_fy = 10'(signed'(rng0[15:8]))  + 10'(signed'(rng1[15:8]))  +
                  10'(signed'(rng2[15:8]))  + 10'(signed'(rng3[15:8]));
    assign g_ax = 10'(signed'(rng0[23:16])) + 10'(signed'(rng1[23:16])) +
                  10'(signed'(rng2[23:16])) + 10'(signed'(rng3[23:16]));
    assign g_ay = 10'(signed'(rng0[31:24])) + 10'(signed'(rng1[31:24])) +
                  10'(signed'(rng2[31:24])) + 10'(signed'(rng3[31:24]));

    always_comb begin
        unique case (step_idx)
            4'd1:    begin noise_g_sel = g_fx; noise_amp_sel = force_noise_amp; end
            4'd2:    begin noise_g_sel = g_fy; noise_amp_sel = force_noise_amp; end
            4'd3:    begin noise_g_sel = g_ax; noise_amp_sel = adc_noise_amp;   end
            4'd4:    begin noise_g_sel = g_ay; noise_amp_sel = adc_noise_amp;   end
            default: begin noise_g_sel = 10'sd0; noise_amp_sel = 16'd0;         end
        endcase
    end

    assign noise_shf = (noise_prod_r + 27'sd8) >>> 4;

    logic [31:0] eff_seed;
    assign eff_seed = (noise_seed == 32'd0) ? 32'hA5A5_1337 : noise_seed;

    // Slow Rate Random Walk (RRW) accumulator added to half_gxy_dt
    logic signed [51:0] gxy_walk_acc;
    logic signed [35:0] eff_half_gxy_dt;
    assign eff_half_gxy_dt = half_gxy_dt + gxy_walk_acc[51:16];

    // ------------------------------------------------------------------------
    // 4 Parallel 3-Stage Pipelined 48x37 Signed Multipliers (24 DSP48E2 total)
    //   Stage 0 (step k -> k+1):   mul_a_r[L], mul_b_r[L] (packs into DSP AREG/BREG!)
    //   Stage 1 (step k+1 -> k+2): prod_r[L] <= mul_a_r[L] * mul_b_r[L]
    //   Stage 2 (step k+2 -> k+3): term_r[L] <= round_shift_neg(prod_r[L])
    //   Stage 3 (step k+3 -> k+4): tree-add 4 terms into target state register
    // ------------------------------------------------------------------------
    logic signed [47:0] mul_a        [0:3];
    logic signed [36:0] mul_b        [0:3];
    logic [1:0]         mul_mode     [0:3];
    logic               mul_neg      [0:3];

    logic signed [47:0] mul_a_r      [0:3];
    logic signed [36:0] mul_b_r      [0:3];
    logic [1:0]         mul_mode_r   [0:3];
    logic               mul_neg_r    [0:3];

    logic signed [84:0] prod_r       [0:3];
    logic [1:0]         prod_mode_r  [0:3];
    logic               prod_neg_r   [0:3];

    logic signed [47:0] term_r       [0:3];
    logic               term_neg_r   [0:3];

    localparam logic [1:0] MODE_C     = 2'd0;
    localparam logic [1:0] MODE_SMALL = 2'd1;
    localparam logic [1:0] MODE_U     = 2'd2;

    // Active issue cycles (Kick 1 X launches immediately on !busy && tick_en):
    //   0 (tick_en): Kick 1 X | 1: Kick 1 Y | 4: Rot X | 5: Rot Y | 9: Kick 2 X | 10: Kick 2 Y
    logic signed [36:0] c_xy_x_now;
    logic signed [31:0] ux0_now;
    assign c_xy_x_now = 37'(half_cor_dt) - 37'(eff_half_gxy_dt);
    assign ux0_now    = u_x_k + fn_x_q22_r;

    always_comb begin
        for (int l = 0; l < 4; l++) begin
            mul_a[l]    = 48'sd0;
            mul_b[l]    = 37'sd0;
            mul_mode[l] = MODE_C;
            mul_neg[l]  = 1'b0;
        end

        if (!busy_l[0]) begin
            if (tick_en) begin
                mul_a[0] = vx_r;        mul_b[0] = 37'(half_gx_dt);  mul_mode[0] = MODE_SMALL; mul_neg[0] = 1'b1;
            end
        end else begin
            unique case (step_idx)
                4'd1:  begin mul_a[0] = vy_r;   mul_b[0] = 37'(half_gy_dt); mul_mode[0] = MODE_SMALL; mul_neg[0] = 1'b1; end
                4'd4:  begin mul_a[0] = x_r;    mul_b[0] = 37'(cos_tx);     mul_mode[0] = MODE_C;     mul_neg[0] = 1'b0; end
                4'd5:  begin mul_a[0] = y_r;    mul_b[0] = 37'(cos_ty);     mul_mode[0] = MODE_C;     mul_neg[0] = 1'b0; end
                4'd9:  begin mul_a[0] = vx_rot; mul_b[0] = 37'(half_gx_dt); mul_mode[0] = MODE_SMALL; mul_neg[0] = 1'b1; end
                4'd10: begin mul_a[0] = vy_rot; mul_b[0] = 37'(half_gy_dt); mul_mode[0] = MODE_SMALL; mul_neg[0] = 1'b1; end
                default: ;
            endcase
        end

        if (!busy_l[1]) begin
            if (tick_en) begin
                mul_a[1] = y_r;         mul_b[1] = 37'(half_kxy_dt); mul_mode[1] = MODE_SMALL; mul_neg[1] = 1'b1;
            end
        end else begin
            unique case (step_idx)
                4'd1:  begin mul_a[1] = x_r;  mul_b[1] = 37'(half_kxy_dt); mul_mode[1] = MODE_SMALL; mul_neg[1] = 1'b1; end
                4'd4:  begin mul_a[1] = vx_h; mul_b[1] = 37'(sin_tx);      mul_mode[1] = MODE_C;     mul_neg[1] = 1'b0; end
                4'd5:  begin mul_a[1] = vy_h; mul_b[1] = 37'(sin_ty);      mul_mode[1] = MODE_C;     mul_neg[1] = 1'b0; end
                4'd9:  begin mul_a[1] = y_n;  mul_b[1] = 37'(half_kxy_dt); mul_mode[1] = MODE_SMALL; mul_neg[1] = 1'b1; end
                4'd10: begin mul_a[1] = x_n;  mul_b[1] = 37'(half_kxy_dt); mul_mode[1] = MODE_SMALL; mul_neg[1] = 1'b1; end
                default: ;
            endcase
        end

        if (!busy_l[2]) begin
            if (tick_en) begin
                mul_a[2] = vy_r;        mul_b[2] = c_xy_x_now;       mul_mode[2] = MODE_SMALL; mul_neg[2] = 1'b0;
            end
        end else begin
            unique case (step_idx)
                4'd1:  begin mul_a[2] = vx_r;   mul_b[2] = c_xy_y_r;    mul_mode[2] = MODE_SMALL; mul_neg[2] = 1'b0; end
                4'd4:  begin mul_a[2] = x_r;    mul_b[2] = 37'(sin_tx); mul_mode[2] = MODE_C;     mul_neg[2] = 1'b1; end
                4'd5:  begin mul_a[2] = y_r;    mul_b[2] = 37'(sin_ty); mul_mode[2] = MODE_C;     mul_neg[2] = 1'b1; end
                4'd9:  begin mul_a[2] = vy_rot; mul_b[2] = c_xy_x_r;    mul_mode[2] = MODE_SMALL; mul_neg[2] = 1'b0; end
                4'd10: begin mul_a[2] = vx_rot; mul_b[2] = c_xy_y_r;    mul_mode[2] = MODE_SMALL; mul_neg[2] = 1'b0; end
                default: ;
            endcase
        end

        if (!busy_l[3]) begin
            if (tick_en) begin
                mul_a[3] = 48'(ux0_now); mul_b[3] = 37'(half_dt_q36); mul_mode[3] = MODE_U; mul_neg[3] = 1'b0;
            end
        end else begin
            unique case (step_idx)
                4'd1:  begin mul_a[3] = 48'(uy0_r); mul_b[3] = 37'(half_dt_q36); mul_mode[3] = MODE_U; mul_neg[3] = 1'b0; end
                4'd4:  begin mul_a[3] = vx_h;       mul_b[3] = 37'(cos_tx);      mul_mode[3] = MODE_C; mul_neg[3] = 1'b0; end
                4'd5:  begin mul_a[3] = vy_h;       mul_b[3] = 37'(cos_ty);      mul_mode[3] = MODE_C; mul_neg[3] = 1'b0; end
                4'd9:  begin mul_a[3] = 48'(ux1_r); mul_b[3] = 37'(half_dt_q36); mul_mode[3] = MODE_U; mul_neg[3] = 1'b0; end
                4'd10: begin mul_a[3] = 48'(uy1_r); mul_b[3] = 37'(half_dt_q36); mul_mode[3] = MODE_U; mul_neg[3] = 1'b0; end
                default: ;
            endcase
        end
    end

    logic signed [84:0] prod_shifted [0:3];
    logic signed [47:0] term_comb    [0:3];

    // Apply rounding shift in Stage 2 and defer two's-complement negation to Stage 3
    // (cuts 2 CARRY8 levels / ~0.85 ns off prod_r -> term_r with 0-LSB bit-exact parity!)
    always_comb begin
        for (int l = 0; l < 4; l++) begin
            if (prod_mode_r[l] == MODE_U) begin
                prod_shifted[l] = (prod_r[l] + (85'sd1 <<< (U_SHIFT - 1))) >>> U_SHIFT;
            end else if (prod_mode_r[l] == MODE_SMALL) begin
                prod_shifted[l] = (prod_r[l] + (85'sd1 <<< (SMALL_FRAC - 1))) >>> SMALL_FRAC;
            end else begin
                prod_shifted[l] = (prod_r[l] + (85'sd1 <<< (C_FRAC - 1))) >>> C_FRAC;
            end
            term_comb[l] = prod_shifted[l][47:0];
        end
    end

    logic signed [47:0] t0_s, t1_s, t2_s, t3_s;
    logic signed [47:0] sum_01, sum_23, sum_all;
    assign t0_s    = term_neg_r[0] ? -term_r[0] : term_r[0];
    assign t1_s    = term_neg_r[1] ? -term_r[1] : term_r[1];
    assign t2_s    = term_neg_r[2] ? -term_r[2] : term_r[2];
    assign t3_s    = term_neg_r[3] ? -term_r[3] : term_r[3];
    assign sum_01  = t0_s + t1_s;
    assign sum_23  = t2_s + t3_s;
    assign sum_all = sum_01 + sum_23;

    // Early-commit registered Q4.44 -> Q2.22 pickoff conversion:
    //   x_n is finalized at step_idx==7 -> x_q22_r updates at step_idx==8 (5 cycles early!)
    //   y_n is finalized at step_idx==8 -> y_q22_r updates at step_idx==9 (4 cycles early!)
    //   Both are bit-exact to x_r/y_r because Kick 2 only updates vx/vy, never x/y!
    logic signed [47:0] x_src, y_src;
    logic signed [47:0] x_rnd, y_rnd;
    logic signed [24:0] x_noisy_ext, y_noisy_ext;
    logic signed [23:0] x_q22_c, y_q22_c;
    logic signed [23:0] x_q22_r, y_q22_r;

    assign x_src       = (busy && (step_idx == 4'd8)) ? x_n : x_r;
    assign y_src       = (busy && (step_idx == 4'd9)) ? y_n : y_r;
    assign x_rnd       = x_src + (48'sd1 <<< 21);
    assign y_rnd       = y_src + (48'sd1 <<< 21);
    assign x_noisy_ext = 25'(signed'(x_rnd[22 +: 24])) + 25'(an_x_q22_r);
    assign y_noisy_ext = 25'(signed'(y_rnd[22 +: 24])) + 25'(an_y_q22_r);

    assign x_q22_c = (x_noisy_ext >  25'sd8388607) ?  24'sd8388607 :
                     (x_noisy_ext < -25'sd8388608) ? -24'sd8388608 :
                                                      x_noisy_ext[23:0];
    assign y_q22_c = (y_noisy_ext >  25'sd8388607) ?  24'sd8388607 :
                     (y_noisy_ext < -25'sd8388608) ? -24'sd8388608 :
                                                      y_noisy_ext[23:0];

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            x_r          <= '0;
            vx_r         <= '0;
            y_r          <= '0;
            vy_r         <= '0;
            vx_h         <= '0;
            vy_h         <= '0;
            x_n          <= '0;
            vx_rot       <= '0;
            y_n          <= '0;
            vy_rot       <= '0;
            vx_n         <= '0;
            uy0_r        <= '0;
            ux1_r        <= '0;
            uy1_r        <= '0;
            c_xy_x_r     <= '0;
            c_xy_y_r     <= '0;
            for (int l = 0; l < 4; l++) begin
                mul_a_r[l]     <= '0;
                mul_b_r[l]     <= '0;
                mul_mode_r[l]  <= MODE_C;
                mul_neg_r[l]   <= 1'b0;
                prod_r[l]      <= '0;
                prod_mode_r[l] <= MODE_C;
                prod_neg_r[l]  <= 1'b0;
                term_r[l]      <= '0;
                term_neg_r[l]  <= 1'b0;
            end
            step_idx      <= 4'd0;
            busy          <= 1'b0;
            busy_l        <= 4'b0;
            state_load_d1 <= 1'b0;
            step_done     <= 1'b0;
            rng0          <= 32'hA5A5_1337;
            rng1          <= 32'h3C6E_F372;
            rng2          <= 32'h9E37_79B9;
            rng3          <= 32'hBB67_AE85;
            noise_prod_r  <= 27'sd0;
            fn_x_q22_r    <= 32'sd0;
            fn_y_q22_r    <= 32'sd0;
            an_x_q22_r    <= 24'sd0;
            an_y_q22_r    <= 24'sd0;
            gxy_walk_acc  <= 52'sd0;
            x_q22_r       <= 24'sd0;
            y_q22_r       <= 24'sd0;
        end else begin
            step_done     <= 1'b0;
            state_load_d1 <= state_load;

            if (state_load_d1 || (busy && (step_idx == 4'd8))) begin
                x_q22_r <= x_q22_c;
            end
            if (state_load_d1 || (busy && (step_idx == 4'd9))) begin
                y_q22_r <= y_q22_c;
            end

            if (state_load) begin
                x_r          <= x_init;
                vx_r         <= vx_init;
                y_r          <= y_init;
                vy_r         <= vy_init;
                busy         <= 1'b0;
                busy_l       <= 4'b0;
                step_idx     <= 4'd0;
                rng0         <= eff_seed;
                rng1         <= eff_seed ^ 32'h9E37_79B9;
                rng2         <= eff_seed ^ 32'h3C6E_F372;
                rng3         <= eff_seed ^ 32'hBB67_AE85;
                noise_prod_r <= 27'sd0;
                fn_x_q22_r   <= 32'sd0;
                fn_y_q22_r   <= 32'sd0;
                an_x_q22_r   <= 24'sd0;
                an_y_q22_r   <= 24'sd0;
                gxy_walk_acc <= 52'sd0;
            end else begin
                // Stage 0 -> 1 -> 2 across all 4 parallel 48x37 lanes
                for (int l = 0; l < 4; l++) begin
                    mul_a_r[l]     <= mul_a[l];
                    mul_b_r[l]     <= mul_b[l];
                    mul_mode_r[l]  <= mul_mode[l];
                    mul_neg_r[l]   <= mul_neg[l];

                    prod_r[l]      <= signed'({{37{mul_a_r[l][47]}}, mul_a_r[l]}) * signed'({{48{mul_b_r[l][36]}}, mul_b_r[l]});
                    prod_mode_r[l] <= mul_mode_r[l];
                    prod_neg_r[l]  <= mul_neg_r[l];

                    term_r[l]      <= term_comb[l];
                    term_neg_r[l]  <= prod_neg_r[l];
                end

                // Single time-shared 10x16 PRNG noise multiplier (1 DSP48E2)
                noise_prod_r <= 27'(noise_g_sel) * 27'(signed'({1'b0, noise_amp_sel}));

                if (!busy) begin
                    if (tick_en) begin
                        busy     <= 1'b1;
                        busy_l   <= 4'b1111;
                        step_idx <= 4'd1;
                        uy0_r    <= u_y_k  + fn_y_q22_r;
                        if (!LATE_UK1) begin
                            ux1_r <= u_x_k1 + fn_x_q22_r;
                            uy1_r <= u_y_k1 + fn_y_q22_r;
                        end
                        c_xy_x_r <= c_xy_x_now;
                        c_xy_y_r <= -(37'(half_cor_dt) + 37'(eff_half_gxy_dt));

                        rng0 <= xorshift32(rng0);
                        rng1 <= xorshift32(rng1);
                        rng2 <= xorshift32(rng2);
                        rng3 <= xorshift32(rng3);
                        if (rrw_step_amp != 20'd0) begin
                            gxy_walk_acc <= (rng0[0] ^ rng2[1])
                                          ? (gxy_walk_acc + 52'(signed'({1'b0, rrw_step_amp})))
                                          : (gxy_walk_acc - 52'(signed'({1'b0, rrw_step_amp})));
                        end else begin
                            gxy_walk_acc <= 52'sd0;
                        end
                    end
                end else begin
                    // Late-latch u_k1 at step_idx==1 (fn_x/y_q22_r still hold exact tick_en values!)
                    if (LATE_UK1 && (step_idx == 4'd1)) begin
                        ux1_r <= u_x_k1 + fn_x_q22_r;
                        uy1_r <= u_y_k1 + fn_y_q22_r;
                    end

                    // Latch time-shared PRNG noise outputs on steps 2..5
                    unique case (step_idx)
                        4'd2: fn_x_q22_r <= (force_noise_amp != 16'd0) ? 32'(noise_shf) : 32'sd0;
                        4'd3: fn_y_q22_r <= (force_noise_amp != 16'd0) ? 32'(noise_shf) : 32'sd0;
                        4'd4: an_x_q22_r <= (adc_noise_amp   != 16'd0) ? noise_shf[23:0] : 24'sd0;
                        4'd5: an_y_q22_r <= (adc_noise_amp   != 16'd0) ? noise_shf[23:0] : 24'sd0;
                        default: ;
                    endcase

                    // Stage 3: commit tree-added terms on exact arrival cycles
                    unique case (step_idx)
                        4'd3:  vx_h <= vx_r + sum_all;
                        4'd4:  vy_h <= vy_r + sum_all;
                        4'd7:  begin x_n <= sum_01; vx_rot <= sum_23; end
                        4'd8:  begin y_n <= sum_01; vy_rot <= sum_23; end
                        4'd12: vx_n <= vx_rot + sum_all;
                        4'd13: begin
                            x_r       <= x_n;
                            vx_r      <= vx_n;
                            y_r       <= y_n;
                            vy_r      <= vy_rot + sum_all;
                            busy      <= 1'b0;
                            busy_l    <= 4'b0;
                            step_idx  <= 4'd0;
                            step_done <= 1'b1;
                        end
                        default: ;
                    endcase

                    if (step_idx != 4'd13) begin
                        step_idx <= step_idx + 4'd1;
                    end
                end
            end
        end
    end

    assign x_q22    = x_q22_r;
    assign y_q22    = y_q22_r;
    assign x_q14    = x_q22_r[23:8];
    assign y_q14    = y_q22_r[23:8];
    assign x_state  = x_r;
    assign vx_state = vx_r;
    assign y_state  = y_r;
    assign vy_state = vy_r;

    logic unused_ok;
    assign unused_ok = &{1'b0,
                         prod_shifted[0][84:48], prod_shifted[1][84:48],
                         prod_shifted[2][84:48], prod_shifted[3][84:48],
                         x_rnd[47:46], x_rnd[21:0], y_rnd[47:46], y_rnd[21:0],
                         noise_shf[26:24], gxy_walk_acc[15:0]};

endmodule
