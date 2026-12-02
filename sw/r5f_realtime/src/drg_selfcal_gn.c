/*
 * ZUBoard 1CG Stage 1 v4 — Autonomous Cortex-R5F DRG Self-Calibration &
 * Nonlinear Gauss-Newton / Levenberg-Marquardt Electrostatic Tuning Engine.
 *
 * Pure deterministic C99 implementation (no heap, no libm, no BSP headers).
 */

#include "drg_selfcal_gn.h"
#include <stddef.h>
#include <string.h>

/* ============================================================================
 * 1. Deterministic Pure-C Math Helpers (no external -lm required on R5F)
 * ============================================================================ */

double drg_fabs(double x) {
    return (x < 0.0) ? -x : x;
}

static double drg_clamp(double x, double lo, double hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static int64_t drg_llround(double x) {
    return (x >= 0.0) ? (int64_t)(x + 0.5) : (int64_t)(x - 0.5);
}

static int32_t drg_clamp_s24(int64_t v) {
    if (v > 8388607LL)  return 8388607;
    if (v < -8388608LL) return -8388608;
    return (int32_t)v;
}

static int32_t drg_clamp_s16(int64_t v) {
    if (v > 32767LL)  return 32767;
    if (v < -32768LL) return -32768;
    return (int32_t)v;
}

double drg_sqrt(double x) {
    if (x <= 0.0) return 0.0;
    /* IEEE-754 exponent-halving initial guess + 6 Newton-Raphson iterations (<1e-15 rel err) */
    uint64_t bits = 0U;
    memcpy(&bits, &x, sizeof(bits));
    bits = (bits >> 1) + (0x3FF0000000000000ULL >> 1);
    double g = 0.0;
    memcpy(&g, &bits, sizeof(g));
    for (int i = 0; i < 6; i++) {
        g = 0.5 * (g + x / g);
    }
    return g;
}

double drg_hypot2(double a, double b) {
    double aa = drg_fabs(a);
    double bb = drg_fabs(b);
    if (aa == 0.0 && bb == 0.0) return 0.0;
    if (aa < bb) {
        double tmp = aa;
        aa = bb;
        bb = tmp;
    }
    double r = bb / aa;
    return aa * drg_sqrt(1.0 + r * r);
}

void drg_sincos(double rad, double *s_out, double *c_out) {
    /* Range-reduce to [-pi/4, +pi/4] via quadrant index q */
    const double inv_half_pi = 2.0 / DRG_PI;
    const double half_pi     = 0.5 * DRG_PI;
    int64_t q = drg_llround(rad * inv_half_pi);
    double u  = rad - (double)q * half_pi;
    double u2 = u * u;

    /* Degree-13 sin(u) & Degree-12 cos(u) on |u| <= pi/4 (< 4e-13 max error) */
    double su = u * (1.0 + u2 * (-1.0 / 6.0
                  + u2 * (1.0 / 120.0
                  + u2 * (-1.0 / 5040.0
                  + u2 * (1.0 / 362880.0
                  + u2 * (-1.0 / 39916800.0
                  + u2 * (1.0 / 6227020800.0)))))));
    double cu = 1.0 + u2 * (-0.5
                  + u2 * (1.0 / 24.0
                  + u2 * (-1.0 / 720.0
                  + u2 * (1.0 / 40320.0
                  + u2 * (-1.0 / 3628800.0
                  + u2 * (1.0 / 479001600.0))))));

    int quad = (int)(q & 3LL);
    double s = 0.0, c = 1.0;
    switch (quad) {
        case 0: s =  su; c =  cu; break;
        case 1: s =  cu; c = -su; break;
        case 2: s = -su; c = -cu; break;
        default: s = -cu; c =  su; break;
    }
    if (s_out) *s_out = s;
    if (c_out) *c_out = c;
}

static double drg_atan_unit(double t) {
    /* t in [0, 1]; apply half-angle twice -> u in [0, tan(pi/16) ~ 0.1989] */
    double u = t / (1.0 + drg_sqrt(1.0 + t * t));
    u = u / (1.0 + drg_sqrt(1.0 + u * u));
    double u2 = u * u;
    double poly = u * (1.0 + u2 * (-1.0 / 3.0
                    + u2 * (1.0 / 5.0
                    + u2 * (-1.0 / 7.0
                    + u2 * (1.0 / 9.0
                    + u2 * (-1.0 / 11.0))))));
    return 4.0 * poly;
}

double drg_atan2(double y, double x) {
    if (x == 0.0 && y == 0.0) return 0.0;
    double ax = drg_fabs(x);
    double ay = drg_fabs(y);
    double a;
    if (ax >= ay) {
        a = drg_atan_unit(ay / ax);
    } else {
        a = 0.5 * DRG_PI - drg_atan_unit(ax / ay);
    }
    if (x < 0.0) a = DRG_PI - a;
    if (y < 0.0) a = -a;
    return a;
}

/* ============================================================================
 * 2. Stage 1 v4 Fixed-Point Register Encoders & DAC Quantizer
 * ============================================================================ */

double drg_quantize_dac(double v, uint8_t dac_bits) {
    double c = drg_clamp(v, DRG_V_MIN, DRG_V_MAX);
    if (dac_bits == 0U || dac_bits > 24U) {
        return c;
    }
    double levels = (double)(1UL << dac_bits);
    double lsb = (DRG_V_MAX - DRG_V_MIN) / levels;
    double q = (double)drg_llround(c / lsb) * lsb;
    return drg_clamp(q, DRG_V_MIN, DRG_V_MAX);
}

int32_t drg_encode_drive_phi_base_q22(double phi_deg) {
    /* Q1.22 signed radians: round(phi_deg * pi/180 * 2^22) */
    double raw = phi_deg * DRG_DEG2RAD * DRG_Q22_ONE_F;
    return drg_clamp_s24(drg_llround(raw));
}

int32_t drg_encode_drive_phi_freqco(double k_f_deg_per_hz) {
    /*
     * Matches host/run_v4_selfcal_fpga_demo.py & rtl/mems_hil/mems_ctrl_top.sv:
     *   delta_phi_q22 = (pll_adj_40b * k_F_reg) >>> 22
     *   1 Hz of pll_adj_40b = 2^40 / 1e6 LSB
     *   k_F_reg = round((k_deg_per_hz * pi/180 * 2^22) * 2^22 / (2^40 / 1e6))
     *           = round(k_deg_per_hz * pi/180 * 16e6)
     */
    double raw = k_f_deg_per_hz * DRG_DEG2RAD * 16000000.0;
    return drg_clamp_s24(drg_llround(raw));
}

int32_t drg_encode_clq_decouple_k_q14(double df_diag_hz, double kp_clq_ref) {
    /*
     * Maps residual diagonal mode split dW = 2*pi*df_diag to Q2.14 decoupling gain
     * subtracted from err_clq in mems_ctrl_top.sv:
     *   err_clq = (SY - SY_ref) - ((SX * clq_decouple_k) >>> 14)
     */
    if (kp_clq_ref <= 1e-6) kp_clq_ref = 240.0;
    double k_norm = (2.0 * DRG_PI * df_diag_hz) / kp_clq_ref;
    k_norm = drg_clamp(k_norm, -1.9999, 1.9999);
    return drg_clamp_s16(drg_llround(k_norm * DRG_Q14_ONE_F));
}

int32_t drg_encode_sx_q22(double sx_norm) {
    double raw = sx_norm * DRG_Q22_ONE_F;
    return drg_clamp_s24(drg_llround(raw));
}

/* ============================================================================
 * 3. Deterministic 4x4 Gauss-Jordan Linear Solver & Gauss-Newton / LM Step
 * ============================================================================ */

bool drg_solve_4x4(const double A[4][4], const double b[4], double x[4]) {
    double M[4][5];
    for (int r = 0; r < 4; r++) {
        for (int c = 0; c < 4; c++) {
            M[r][c] = A[r][c];
        }
        M[r][4] = b[r];
    }

    for (int col = 0; col < 4; col++) {
        int piv = col;
        double max_abs = drg_fabs(M[col][col]);
        for (int r = col + 1; r < 4; r++) {
            double v = drg_fabs(M[r][col]);
            if (v > max_abs) {
                max_abs = v;
                piv = r;
            }
        }
        if (max_abs < 1e-12) {
            for (int i = 0; i < 4; i++) x[i] = 0.0;
            return false;
        }
        if (piv != col) {
            for (int c = col; c <= 4; c++) {
                double tmp = M[col][c];
                M[col][c] = M[piv][c];
                M[piv][c] = tmp;
            }
        }
        double inv_diag = 1.0 / M[col][col];
        for (int c = col; c <= 4; c++) {
            M[col][c] *= inv_diag;
        }
        for (int r = 0; r < 4; r++) {
            if (r == col) continue;
            double factor = M[r][col];
            for (int c = col; c <= 4; c++) {
                M[r][c] -= factor * M[col][c];
            }
        }
    }

    for (int r = 0; r < 4; r++) {
        x[r] = M[r][4];
    }
    return true;
}

static double drg_frob_norm_4x4(const double A[4][4]) {
    double s = 0.0;
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            s += A[i][j] * A[i][j];
        }
    }
    return drg_sqrt(s);
}

double drg_cond_est_4x4(const double J[4][4]) {
    double inv[4][4];
    for (int j = 0; j < 4; j++) {
        double e[4] = {0.0, 0.0, 0.0, 0.0};
        double col[4] = {0.0, 0.0, 0.0, 0.0};
        e[j] = 1.0;
        if (!drg_solve_4x4(J, e, col)) {
            return 1e9;
        }
        for (int i = 0; i < 4; i++) {
            inv[i][j] = col[i];
        }
    }
    return (drg_frob_norm_4x4(J) * drg_frob_norm_4x4(inv)) * 0.25;
}

bool drg_gn_compute_step(
    const double J[4][4],
    const double r[4],
    double lambda,
    double max_step_v,
    double dv_out[4]
) {
    double H[4][4];
    double g[4];

    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            double s = 0.0;
            for (int k = 0; k < 4; k++) {
                s += J[k][i] * J[k][j];
            }
            H[i][j] = s + ((i == j) ? lambda : 0.0);
        }
        double sg = 0.0;
        for (int k = 0; k < 4; k++) {
            sg += J[k][i] * r[k];
        }
        g[i] = -sg;
    }

    if (!drg_solve_4x4(H, g, dv_out)) {
        return false;
    }

    double max_abs = 0.0;
    for (int i = 0; i < 4; i++) {
        double a = drg_fabs(dv_out[i]);
        if (a > max_abs) max_abs = a;
    }
    if (max_step_v > 0.0 && max_abs > max_step_v) {
        double scale = max_step_v / max_abs;
        for (int i = 0; i < 4; i++) {
            dv_out[i] *= scale;
        }
    }
    return true;
}

/* ============================================================================
 * 4. Configuration & Initialization
 * ============================================================================ */

void drg_selfcal_default_cfg(drg_selfcal_cfg_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));

    cfg->loop_hz               = 1000.0;
    cfg->fix_mask              = SELFCAL_ALL_FIXES;

    cfg->gn_delta_v            = 0.50;
    cfg->gn_lambda_init        = 0.020;
    cfg->gn_lambda_min         = 0.001;
    cfg->gn_lambda_max         = 5.0;
    cfg->gn_max_step_v         = 10.0;
    cfg->gn_w_cm               = 0.15;
    cfg->gn_tol_split_hz       = 0.002;
    cfg->gn_tol_f0_hz          = 0.002;
    cfg->gn_retrig_split_hz    = 0.12;
    cfg->gn_retrig_f0_hz       = 0.35;
    cfg->gn_max_iters          = 14U;
    cfg->gn_probe_settle_ticks = 8U;
    cfg->gn_probe_avg_ticks    = 4U;
    cfg->dac_bits              = 16U;

    cfg->dither_freq_hz        = 14.0;
    cfg->dither_amp_dps        = 3.5;
    cfg->dither_sx_scale       = 0.00085;
    cfg->demod_phase_init_deg  = 128.2;
    cfg->demod_phase_opt_deg   = 131.1;
    cfg->autotrack_mu          = 0.035;
    cfg->sc_bias_tau_s         = 1.6;

    cfg->drive_phi_base_deg    = 0.0;
    cfg->k_f_deg_per_hz        = 0.01974;
    cfg->k_demod_deg_per_hz    = -0.62;
    cfg->enable_mode_reversal  = false;
    cfg->mr_half_period_ticks  = 500U;
    cfg->mr_blank_ticks        = 150U;

    cfg->angular_gain          = 0.40;
    cfg->gamma_y_rad_s         = 0.69115; /* 2*pi*11000 / 100000 */
    cfg->slew_sx_thresh_q22    = 1200U;
    cfg->slew_alpha_thresh_dps2 = 25.0;
    cfg->adaptive_dither_start_dps = 100.0;
    cfg->adaptive_dither_stop_dps  = 220.0;

    /* Fix 4A..4C: Real-Silicon Noise-Floor & Bandwidth Preservation Defaults */
    cfg->lms_mu_fund               = 0.004;  /* ~250 ms tracking convergence, Q_notch ~ 45 */
    cfg->lms_mu_harm2              = 0.003;  /* 2nd-harmonic tracking (2*f_d) */
    cfg->lms_hp_alpha              = 0.985;  /* ~2.4 Hz DC blocker ahead of LMS gradient */
    cfg->diff_cutoff_hz            = 80.0;   /* Band-limited Fix 3A dsx/dt cutoff */
    cfg->sc_wiener_tau_s           = 45.0;   /* Wiener ADEV-crossover bias time constant */
    cfg->slew_max_hold_ticks       = 2000U;  /* 2 s vibration anti-latch guard */
}

void drg_selfcal_init(drg_selfcal_ctx_t *ctx, const drg_selfcal_cfg_t *cfg) {
    if (!ctx) return;
    memset(ctx, 0, sizeof(*ctx));
    if (cfg) {
        ctx->cfg = *cfg;
    } else {
        drg_selfcal_default_cfg(&ctx->cfg);
    }

    ctx->gn_lambda = ctx->cfg.gn_lambda_init;
    ctx->gn_last_cost = 1e9;
    ctx->k_f_fitted_deg_per_hz = ctx->cfg.k_f_deg_per_hz;
    ctx->lms_a1 = 1.0; /* Nominal unity fundamental pass-through before LMS adaptation */
    ctx->mode = SC_MODE_STANDBY;
    ctx->gn_state = GN_ST_IDLE;
}

double drg_wiener_optimal_tau_s(double sc_white_asd_dph_rthz, double drift_rrw_dph_rts) {
    /*
     * 1st-order Wiener / Kalman steady-state optimal time constant for estimating
     * random-walk bias (diffusion sigma_w = drift_rrw_dph_rts [dph/sqrt(s)]) from
     * noisy SelfCal demod measurements with white noise ASD sigma_n [dph/sqrt(Hz)]:
     *   tau_opt = sigma_n / sigma_w   (minimizes steady-state MSE = sigma_n * sigma_w)
     * Clamped safely to [1.0, 600.0] s.
     */
    if (sc_white_asd_dph_rthz <= 1e-9 || drift_rrw_dph_rts <= 1e-9) {
        return 45.0;
    }
    return drg_clamp(sc_white_asd_dph_rthz / drift_rrw_dph_rts, 1.0, 600.0);
}

double drg_nearest_integer_period_dither_hz(double loop_hz, double target_hz) {
    /*
     * Snap target dither frequency to the nearest exact integer sample period
     * N = round(loop_hz / target_hz) so N-sample comb/boxcar windows have zero
     * spectral leakage (e.g. 1000 Hz / 50 = 20.0 Hz instead of leaky 14 Hz = 71.43).
     */
    if (loop_hz <= 1.0 || target_hz <= 0.1) return 20.0;
    int64_t n_cyc = drg_llround(loop_hz / target_hz);
    if (n_cyc < 4LL) n_cyc = 4LL;
    return loop_hz / (double)n_cyc;
}

void drg_selfcal_trigger_gn(drg_selfcal_ctx_t *ctx) {
    if (!ctx) return;
    if (!(ctx->cfg.fix_mask & SELFCAL_ENABLE_GN_TUNING)) return;
    ctx->mode = SC_MODE_GN_TUNE;
    ctx->gn_state = GN_ST_SETTLE_BASE;
    ctx->gn_iter = 0U;
    ctx->gn_lambda = ctx->cfg.gn_lambda_init;
    ctx->gn_last_cost = 1e9;
    ctx->probe_timer = 0U;
    ctx->probe_avg_cnt = 0U;
    for (uint32_t i = 0; i < DRG_NUM_ELEC; i++) {
        ctx->v_active[i] = ctx->v_nom[i];
        ctx->r_accum[i] = 0.0;
    }
}

void drg_selfcal_trigger_btsweep(drg_selfcal_ctx_t *ctx, uint32_t num_steps, double v_span_v) {
    if (!ctx) return;
    if (num_steps < 3U) num_steps = 3U;
    ctx->mode = SC_MODE_BTSWEEP_CAL;
    ctx->bt_step_idx = 0U;
    ctx->bt_step_timer = 0U;
    ctx->bt_num_steps = num_steps;
    ctx->bt_v_span = drg_clamp(v_span_v, 0.2, 6.0);
    ctx->bt_v_start = -0.5 * ctx->bt_v_span;
    ctx->bt_sum_x = 0.0;
    ctx->bt_sum_y = 0.0;
    ctx->bt_sum_xx = 0.0;
    ctx->bt_sum_xy = 0.0;
    ctx->bt_n_pts = 0U;
    ctx->bt_cal_done = false;
}

/* ============================================================================
 * 5. Helper: Residual Extraction & Hardware Register Sync
 * ============================================================================ */

static void compute_residual_vec(
    const drg_selfcal_ctx_t *ctx,
    const double v_applied[4],
    double df_center_hz,
    double df_diag_hz,
    double clq_dps,
    double r_out[4]
) {
    /*
     * Orthogonal 4th residual (BT vs. BX common-mode balance):
     *   Row 0 (df_center) spans [+1, +1, +1, +1]
     *   Row 1 (df_diag)   spans [+1, -1,  0,  0]
     *   Row 2 (f_quad)    spans [ 0,  0, +1, -1]
     *   Row 3 (v_bal)     spans [+1, +1, -1, -1]  <- exact nullspace complement!
     * Eliminates the 1-D nullspace without fighting df_center under thermal drift,
     * cutting Jacobian condition number from >1000 down to ~2 and minimizing peak |V|.
     */
    double v_bal = 0.25 * ((v_applied[0] + v_applied[1]) - (v_applied[2] + v_applied[3]));
    r_out[0] = df_center_hz;
    r_out[1] = df_diag_hz;
    r_out[2] = clq_dps / DRG_HZ_TO_QUAD_DPS;
    r_out[3] = ctx->cfg.gn_w_cm * v_bal;
}

static double vec4_norm(const double v[4]) {
    return drg_sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3]);
}

/* ============================================================================
 * 6. Main Deterministic 1 kHz Step Function
 * ============================================================================ */

void drg_selfcal_step(drg_selfcal_ctx_t *ctx, const drg_selfcal_in_t *in, drg_selfcal_out_t *out) {
    if (!ctx || !in || !out) return;

    const double dt = 1.0 / ((ctx->cfg.loop_hz > 1.0) ? ctx->cfg.loop_hz : 1000.0);
    const uint32_t fmask = ctx->cfg.fix_mask;
    ctx->tick_count++;

    /* ------------------------------------------------------------------------
     * A. Decode Physical Observables from AXI-Lite Registers (or Direct HIL Bus)
     * ------------------------------------------------------------------------ */
    double dx = (double)in->dx_q22 / DRG_Q22_ONE_F;
    double dy = (double)in->dy_q22 / DRG_Q22_ONE_F;
    double sx = (double)in->sx_q22 / DRG_Q22_ONE_F;
    double sy = (double)in->sy_q22 / DRG_Q22_ONE_F;
    double amp = drg_hypot2(dx, dy);
    if (amp < 1e-3) amp = 1.0;

    double pll_adj_hz = (double)in->pll_adj_40b * DRG_PLL_40B_LSB_HZ;
    double clq_adj    = (double)in->clq_adj_q22 / DRG_Q22_ONE_F;
    double ftr_adj    = (double)in->ftr_adj_q22 / DRG_Q22_ONE_F;

    double scale_dps  = DRG_RAD2DEG / (2.0 * ctx->cfg.angular_gain * amp);

    double df_center_hz = in->use_direct_phys ? in->df_center_hz : pll_adj_hz;
    double clq_dps      = in->use_direct_phys ? in->clq_dps      : (clq_adj * scale_dps);
    double df_diag_hz   = in->use_direct_phys ? in->df_diag_hz   : 0.0;
    double omega_raw_dps = in->use_direct_phys ? in->omega_meas_dps : (ftr_adj * scale_dps);

    double f_quad_hz  = clq_dps / DRG_HZ_TO_QUAD_DPS;
    double split_net  = drg_hypot2(df_diag_hz, f_quad_hz);
    double theta_deg  = 0.25 * drg_atan2(f_quad_hz, df_diag_hz) * DRG_RAD2DEG;

    /* ------------------------------------------------------------------------
     * B. Fix 3A / 3B / 3C + Fix 4B: High-Dynamics Slew Detection & Matched FFWD
     * ------------------------------------------------------------------------ */
    double dsx_dt;
    if (fmask & SELFCAL_FIX_4B_BANDLIM_DIFF) {
        /* Fix 4B: Band-limited differentiator s / (1 + s/w_c) prevents +20 dB/dec Nyquist blowup */
        double fc = (ctx->cfg.diff_cutoff_hz > 1.0) ? ctx->cfg.diff_cutoff_hz : 80.0;
        double wc_dt = 2.0 * DRG_PI * fc * dt;
        double a_diff = wc_dt / (1.0 + wc_dt);
        if (!ctx->sx_diff_init) {
            ctx->sx_diff_filt = sx;
            ctx->prev_sx_diff_filt = sx;
            ctx->sx_diff_init = true;
        } else {
            ctx->prev_sx_diff_filt = ctx->sx_diff_filt;
            ctx->sx_diff_filt += a_diff * (sx - ctx->sx_diff_filt);
        }
        dsx_dt = (ctx->sx_diff_filt - ctx->prev_sx_diff_filt) / dt;
    } else {
        dsx_dt = (sx - ctx->prev_sx) / dt;
    }
    ctx->prev_sx = sx;

    /* High-bandwidth MIMO FFWD rate reconstruction (Fix 3A/3B) */
    double dw_rad = 2.0 * DRG_PI * df_diag_hz;
    double omega_ffwd_dps = omega_raw_dps;
    if (!in->use_direct_phys) {
        double cross_term = (fmask & SELFCAL_FIX_3A_MIMO_DECOUPLE) ? (dw_rad * sy) : 0.0;
        omega_ffwd_dps = (ftr_adj - ctx->cfg.gamma_y_rad_s * sx - 2.0 * dsx_dt - cross_term) * scale_dps;
    }

    /* Rate-adaptive dither amplitude (Fix 3C: tapers cleanly >100 dps -> 0 by 220 dps) */
    double dither_amp = ctx->cfg.dither_amp_dps;
    if (fmask & SELFCAL_FIX_3C_SLEW_BLANK_ADAPT) {
        double abs_om = drg_fabs(omega_ffwd_dps);
        if (abs_om >= ctx->cfg.adaptive_dither_stop_dps) {
            dither_amp = 0.0;
        } else if (abs_om > ctx->cfg.adaptive_dither_start_dps) {
            double span = ctx->cfg.adaptive_dither_stop_dps - ctx->cfg.adaptive_dither_start_dps;
            if (span > 1e-6) {
                dither_amp *= (ctx->cfg.adaptive_dither_stop_dps - abs_om) / span;
            }
        }
    }

    /* Evaluate current dither carrier once (reused by LMS canceller & slew detector) */
    double sin_d = 0.0, cos_d = 1.0;
    drg_sincos(ctx->dither_phase_rad, &sin_d, &cos_d);
    double sin_2d = 2.0 * sin_d * cos_d;
    double cos_2d = cos_d * cos_d - sin_d * sin_d;
    double dither_cmd_dps = dither_amp * sin_d;

    double dither_sub = 0.0;
    if (fmask & SELFCAL_FIX_4A_LMS_DITHER) {
        dither_sub = dither_amp * (
            ctx->lms_a1 * sin_d +
            ctx->lms_b1 * cos_d +
            ctx->lms_a2 * sin_2d +
            ctx->lms_b2 * cos_2d
        );
    } else if (fmask & SELFCAL_FIX_3C_SLEW_BLANK_ADAPT) {
        dither_sub = dither_cmd_dps;
    }

    /* Under Fix 4A, subtract active dither before estimating vehicle angular acceleration
     * so the 20 Hz dither (~440 dps^2 peak) never false-triggers slew_blank! */
    double alpha_src_dps = (fmask & SELFCAL_FIX_4A_LMS_DITHER)
                         ? (omega_ffwd_dps - dither_sub)
                         : omega_raw_dps;
    double alpha_fc_hz = (fmask & SELFCAL_FIX_4A_LMS_DITHER) ? 6.0 : 45.0;
    double alpha_lpf = 1.0 - (1.0 / (1.0 + 2.0 * DRG_PI * alpha_fc_hz * dt));
    double omega_filt_next = ctx->prev_omega_filt_dps + alpha_lpf * (alpha_src_dps - ctx->prev_omega_filt_dps);
    ctx->est_alpha_dps2 = (omega_filt_next - ctx->prev_omega_filt_dps) / dt;
    ctx->prev_omega_filt_dps = omega_filt_next;

    /* Software-mirrored Schmitt trigger + hardware STATUS[4] + |dOmega/dt| slew gate */
    uint32_t sx_abs_q22 = (in->sx_q22 < 0) ? (uint32_t)(-in->sx_q22) : (uint32_t)in->sx_q22;
    bool hw_slew = ((in->status_reg & STATUS_CLQ_SLEW_HOLD) != 0U);
    bool alpha_slew = (drg_fabs(ctx->est_alpha_dps2) > ctx->cfg.slew_alpha_thresh_dps2);
    bool sx_slew = (sx_abs_q22 > ctx->cfg.slew_sx_thresh_q22);

    if (fmask & (SELFCAL_FIX_3B_SCHMITT_FREEZE | SELFCAL_FIX_3C_SLEW_BLANK_ADAPT)) {
        if (hw_slew || sx_slew || alpha_slew) {
            ctx->slew_hold_latched = true;
            ctx->slew_release_cnt = 15U; /* 15 ms hysteresis settle before releasing SelfCal */
            if (ctx->slew_hold_dur_ticks <= ctx->cfg.slew_max_hold_ticks) {
                ctx->slew_hold_dur_ticks++;
            }
        } else if (ctx->slew_hold_latched) {
            if (ctx->slew_hold_dur_ticks <= ctx->cfg.slew_max_hold_ticks) {
                ctx->slew_hold_dur_ticks++;
            }
            if (sx_abs_q22 > (ctx->cfg.slew_sx_thresh_q22 >> 1)) {
                ctx->slew_release_cnt = 15U;
            } else if (ctx->slew_release_cnt > 0U) {
                ctx->slew_release_cnt--;
            } else {
                ctx->slew_hold_latched = false;
                ctx->slew_hold_dur_ticks = 0U;
            }
        } else {
            ctx->slew_hold_dur_ticks = 0U;
        }
        /* Fix 4C: Vibration anti-latch guard — if SX stays noisy beyond slew_max_hold_ticks
         * with zero actual angular acceleration (!alpha_slew), release SelfCal cleanly until
         * vibration clears or a real maneuver occurs. */
        if ((fmask & SELFCAL_FIX_4C_WIENER_TAU) &&
            ctx->cfg.slew_max_hold_ticks > 0U &&
            ctx->slew_hold_dur_ticks > ctx->cfg.slew_max_hold_ticks &&
            !alpha_slew) {
            ctx->slew_hold_latched = false;
            ctx->slew_release_cnt = 0U;
        }
    } else {
        ctx->slew_hold_latched = false;
        ctx->slew_release_cnt = 0U;
        ctx->slew_hold_dur_ticks = 0U;
    }

    bool slew_blank = ((fmask & SELFCAL_FIX_3C_SLEW_BLANK_ADAPT) != 0U) && ctx->slew_hold_latched;

    /* ------------------------------------------------------------------------
     * C. Autonomous Mode State Machine (GN Mode-Match / BT-Sweep / Tracking)
     * ------------------------------------------------------------------------ */
    bool v_changed = false;
    double prev_v[4];
    for (uint32_t i = 0; i < DRG_NUM_ELEC; i++) {
        prev_v[i] = ctx->v_active[i];
    }

    if (ctx->mode == SC_MODE_STANDBY) {
        if (fmask & SELFCAL_ENABLE_GN_TUNING) {
            if (split_net > ctx->cfg.gn_tol_split_hz || drg_fabs(df_center_hz) > ctx->cfg.gn_tol_f0_hz) {
                drg_selfcal_trigger_gn(ctx);
            } else {
                ctx->mode = SC_MODE_TRACKING;
                ctx->gn_state = GN_ST_CONVERGED;
            }
        } else {
            ctx->mode = SC_MODE_TRACKING;
        }
    }

    if (ctx->mode == SC_MODE_GN_TUNE) {
        /* Pause probing during violent slews so dynamic SX kicks never corrupt J */
        if (!slew_blank) {
            double r_cur[4];
            compute_residual_vec(ctx, ctx->v_active, df_center_hz, df_diag_hz, clq_dps, r_cur);

            uint32_t settle_n = ctx->cfg.gn_probe_settle_ticks;
            uint32_t avg_n    = (ctx->cfg.gn_probe_avg_ticks > 0U) ? ctx->cfg.gn_probe_avg_ticks : 1U;

            switch (ctx->gn_state) {
                case GN_ST_SETTLE_BASE:
                    ctx->probe_timer++;
                    if (ctx->probe_timer > settle_n) {
                        for (int i = 0; i < 4; i++) ctx->r_accum[i] += r_cur[i];
                        ctx->probe_avg_cnt++;
                        if (ctx->probe_avg_cnt >= avg_n) {
                            double inv_n = 1.0 / (double)ctx->probe_avg_cnt;
                            for (int i = 0; i < 4; i++) {
                                ctx->r_base[i] = ctx->r_accum[i] * inv_n;
                                ctx->r_accum[i] = 0.0;
                            }
                            /* Check if already converged before spending 4 probe cycles */
                            double base_split = drg_hypot2(ctx->r_base[1], ctx->r_base[2]);
                            if (base_split < ctx->cfg.gn_tol_split_hz &&
                                drg_fabs(ctx->r_base[0]) < ctx->cfg.gn_tol_f0_hz) {
                                ctx->gn_last_cost = vec4_norm(ctx->r_base);
                                ctx->gn_state = GN_ST_CONVERGED;
                                ctx->mode = SC_MODE_TRACKING;
                                ctx->gn_holdoff_ticks = 50U;
                                break;
                            }
                            /* Prepare poke on electrode 0 (BT1) */
                            double dv = ctx->cfg.gn_delta_v;
                            ctx->probe_step_signed = ((ctx->v_nom[0] + dv) > DRG_V_MAX) ? -dv : dv;
                            for (int i = 0; i < 4; i++) ctx->v_active[i] = ctx->v_nom[i];
                            ctx->v_active[0] = drg_quantize_dac(ctx->v_nom[0] + ctx->probe_step_signed, ctx->cfg.dac_bits);
                            ctx->probe_step_signed = ctx->v_active[0] - ctx->v_nom[0];
                            ctx->probe_timer = 0U;
                            ctx->probe_avg_cnt = 0U;
                            ctx->gn_state = GN_ST_PROBE_BT1;
                        }
                    }
                    break;

                case GN_ST_PROBE_BT1:
                case GN_ST_PROBE_BT2:
                case GN_ST_PROBE_BX1:
                case GN_ST_PROBE_BX2: {
                    int elec = (int)(ctx->gn_state - GN_ST_PROBE_BT1);
                    ctx->probe_timer++;
                    if (ctx->probe_timer > settle_n) {
                        for (int i = 0; i < 4; i++) ctx->r_accum[i] += r_cur[i];
                        ctx->probe_avg_cnt++;
                        if (ctx->probe_avg_cnt >= avg_n) {
                            double inv_n = 1.0 / (double)ctx->probe_avg_cnt;
                            double step = ctx->probe_step_signed;
                            if (drg_fabs(step) < 1e-9) step = ctx->cfg.gn_delta_v;
                            for (int i = 0; i < 4; i++) {
                                double r_pert = ctx->r_accum[i] * inv_n;
                                ctx->J[i][elec] = (r_pert - ctx->r_base[i]) / step;
                                ctx->r_accum[i] = 0.0;
                            }
                            /* Restore nominal voltages */
                            for (int i = 0; i < 4; i++) ctx->v_active[i] = ctx->v_nom[i];
                            ctx->probe_timer = 0U;
                            ctx->probe_avg_cnt = 0U;

                            if (elec < 3) {
                                int next_e = elec + 1;
                                double dv = ctx->cfg.gn_delta_v;
                                ctx->probe_step_signed = ((ctx->v_nom[next_e] + dv) > DRG_V_MAX) ? -dv : dv;
                                ctx->v_active[next_e] = drg_quantize_dac(ctx->v_nom[next_e] + ctx->probe_step_signed, ctx->cfg.dac_bits);
                                ctx->probe_step_signed = ctx->v_active[next_e] - ctx->v_nom[next_e];
                                ctx->gn_state = (drg_gn_state_t)(GN_ST_PROBE_BT1 + next_e);
                            } else {
                                ctx->gn_state = GN_ST_SOLVE_APPLY;
                            }
                        }
                    }
                    break;
                }

                case GN_ST_SOLVE_APPLY: {
                    double cur_cost = vec4_norm(ctx->r_base);
                    /* Adaptive LM damping update based on previous step progress */
                    if (ctx->gn_iter > 0U) {
                        if (cur_cost < ctx->gn_last_cost * 0.98) {
                            ctx->gn_lambda *= 0.45;
                            if (ctx->gn_lambda < ctx->cfg.gn_lambda_min) {
                                ctx->gn_lambda = ctx->cfg.gn_lambda_min;
                            }
                        } else if (cur_cost > ctx->gn_last_cost * 1.02) {
                            ctx->gn_lambda *= 3.0;
                            if (ctx->gn_lambda > ctx->cfg.gn_lambda_max) {
                                ctx->gn_lambda = ctx->cfg.gn_lambda_max;
                            }
                        }
                    }
                    ctx->gn_last_cost = cur_cost;
                    ctx->gn_cond_est = drg_cond_est_4x4(ctx->J);

                    double dv_step[4] = {0.0, 0.0, 0.0, 0.0};
                    bool ok = drg_gn_compute_step(
                        ctx->J, ctx->r_base, ctx->gn_lambda, ctx->cfg.gn_max_step_v, dv_step
                    );
                    if (!ok) {
                        ctx->gn_state = GN_ST_FAULT;
                        ctx->mode = SC_MODE_TRACKING;
                        break;
                    }

                    for (int i = 0; i < 4; i++) {
                        ctx->v_nom[i] = drg_quantize_dac(ctx->v_nom[i] + dv_step[i], ctx->cfg.dac_bits);
                        ctx->v_active[i] = ctx->v_nom[i];
                    }
                    ctx->gn_iter++;
                    ctx->gn_total_iters++;
                    ctx->probe_timer = 0U;
                    ctx->probe_avg_cnt = 0U;
                    for (int i = 0; i < 4; i++) ctx->r_accum[i] = 0.0;

                    if (ctx->gn_iter >= ctx->cfg.gn_max_iters) {
                        ctx->gn_state = GN_ST_CONVERGED;
                        ctx->mode = SC_MODE_TRACKING;
                        ctx->gn_holdoff_ticks = 50U;
                    } else {
                        ctx->gn_state = GN_ST_SETTLE_BASE;
                    }
                    break;
                }

                default:
                    ctx->mode = SC_MODE_TRACKING;
                    break;
            }
        }
    } else if (ctx->mode == SC_MODE_BTSWEEP_CAL) {
        /* Fix 2A: Autonomous 300 K symmetric BT1+BT2 sweep -> OLS slope k_F = d(DRIVE_PHI)/dF */
        uint32_t dwell = (ctx->cfg.gn_probe_settle_ticks > 0U) ? (ctx->cfg.gn_probe_settle_ticks * 2U) : 16U;
        if (ctx->bt_step_timer == 0U) {
            double frac = (ctx->bt_num_steps > 1U)
                        ? ((double)ctx->bt_step_idx / (double)(ctx->bt_num_steps - 1U))
                        : 0.5;
            double v_off = ctx->bt_v_start + frac * ctx->bt_v_span;
            /* Shift BT1 & BT2 symmetrically (keeping BX1/BX2 fixed) to sweep f0 at constant T */
            ctx->v_active[0] = drg_quantize_dac(ctx->v_nom[0] + v_off, ctx->cfg.dac_bits);
            ctx->v_active[1] = drg_quantize_dac(ctx->v_nom[1] + v_off, ctx->cfg.dac_bits);
            ctx->v_active[2] = ctx->v_nom[2];
            ctx->v_active[3] = ctx->v_nom[3];
        }
        ctx->bt_step_timer++;
        if (ctx->bt_step_timer >= dwell) {
            double x = df_center_hz;
            double y = in->drive_phi_meas_deg;
            ctx->bt_sum_x  += x;
            ctx->bt_sum_y  += y;
            ctx->bt_sum_xx += x * x;
            ctx->bt_sum_xy += x * y;
            ctx->bt_n_pts++;
            ctx->bt_step_timer = 0U;
            ctx->bt_step_idx++;

            if (ctx->bt_step_idx >= ctx->bt_num_steps) {
                /* Ordinary Least Squares slope: k_F = (N*Sxy - Sx*Sy) / (N*Sxx - Sx^2) */
                double n = (double)ctx->bt_n_pts;
                double denom = n * ctx->bt_sum_xx - ctx->bt_sum_x * ctx->bt_sum_x;
                if (drg_fabs(denom) > 1e-12) {
                    double slope = (n * ctx->bt_sum_xy - ctx->bt_sum_x * ctx->bt_sum_y) / denom;
                    /* Guard physical sign (causal analog delay -> positive compensating lead k_F) */
                    if (slope > 0.001 && slope < 0.25) {
                        ctx->k_f_fitted_deg_per_hz = slope;
                        ctx->cfg.k_f_deg_per_hz = slope;
                    }
                }
                /* Restore nominal mode-matched voltages */
                for (int i = 0; i < 4; i++) ctx->v_active[i] = ctx->v_nom[i];
                ctx->bt_cal_done = true;
                ctx->mode = SC_MODE_TRACKING;
            }
        }
    } else {
        /* SC_MODE_TRACKING or SC_MODE_SLEW_HOLD */
        ctx->mode = slew_blank ? SC_MODE_SLEW_HOLD : SC_MODE_TRACKING;
        if (ctx->gn_holdoff_ticks > 0U) {
            ctx->gn_holdoff_ticks--;
        } else if (!slew_blank && (fmask & SELFCAL_ENABLE_GN_TUNING)) {
            /* Autonomous thermal / dielectric-charging drift monitor -> re-trigger GN */
            if (split_net > ctx->cfg.gn_retrig_split_hz ||
                drg_fabs(df_center_hz) > ctx->cfg.gn_retrig_f0_hz) {
                ctx->gn_retrim_count++;
                drg_selfcal_trigger_gn(ctx);
            }
        }
    }

    for (uint32_t i = 0; i < DRG_NUM_ELEC; i++) {
        if (drg_fabs(ctx->v_active[i] - prev_v[i]) > 1e-9) {
            v_changed = true;
        }
    }

    /* ------------------------------------------------------------------------
     * D. Fix 1A..1C / 2B / 2C / 3C: SelfCal Dither, Phase Auto-Track & Bias Est
     * ------------------------------------------------------------------------ */
    /* Advance dither carrier phase for next tick */
    ctx->dither_phase_rad += 2.0 * DRG_PI * ctx->cfg.dither_freq_hz * dt;
    if (ctx->dither_phase_rad >= 2.0 * DRG_PI) {
        ctx->dither_phase_rad -= 2.0 * DRG_PI;
    }

    /* Fix 1A: 2nd-order digital notch state on CLQ at dither frequency (tracks dither bleed) */
    double clq_notch_out = clq_dps;
    if (fmask & SELFCAL_FIX_1A_CLQADV) {
        double w0 = 2.0 * DRG_PI * ctx->cfg.dither_freq_hz * dt;
        double s0 = 0.0, c0 = 1.0;
        drg_sincos(w0, &s0, &c0);
        const double r_pole = 0.94;
        double w = clq_dps + 2.0 * r_pole * c0 * ctx->clq_notch_z1 - (r_pole * r_pole) * ctx->clq_notch_z2;
        clq_notch_out = w - 2.0 * c0 * ctx->clq_notch_z1 + ctx->clq_notch_z2;
        ctx->clq_notch_z2 = ctx->clq_notch_z1;
        ctx->clq_notch_z1 = w;
    }
    (void)clq_notch_out;

    /* Fix 1B + 2C + 1C: Effective DITHER_DEMOD_PHASE */
    double phi_base_demod = (fmask & SELFCAL_FIX_1B_OPT_PHASE)
                          ? ctx->cfg.demod_phase_opt_deg
                          : ctx->cfg.demod_phase_init_deg;
    double phi_sched = (fmask & SELFCAL_FIX_2C_PHASE_SCHED_MR)
                     ? (ctx->cfg.k_demod_deg_per_hz * df_center_hz)
                     : 0.0;
    if ((fmask & SELFCAL_FIX_1C_AUTOTRACK_PHASE) && !slew_blank) {
        /* Online orthogonal I/Q phase-nulling observer: phi[k+1] = phi[k] - mu * Q_dither */
        ctx->phi_demod_offset_deg -= ctx->cfg.autotrack_mu * in->dq_demod_q_err;
        ctx->phi_demod_offset_deg = drg_clamp(ctx->phi_demod_offset_deg, -6.0, 6.0);
    }
    double phi_demod_eff_deg = phi_base_demod + phi_sched + ctx->phi_demod_offset_deg;

    /* Fix 3C + Fix 4C: Slew-blanked SelfCal dQ bias integrator (slow Wiener tau under Fix 4C) */
    if (!slew_blank && ctx->mr_blank_rem == 0U) {
        double tau = (fmask & SELFCAL_FIX_4C_WIENER_TAU)
                   ? ((ctx->cfg.sc_wiener_tau_s > 0.5) ? ctx->cfg.sc_wiener_tau_s : 45.0)
                   : ((ctx->cfg.sc_bias_tau_s > 0.05) ? ctx->cfg.sc_bias_tau_s : 1.6);
        double beta = dt / tau;
        if (beta > 0.5) beta = 0.5;
        ctx->sc_bias_est_dph += beta * (in->dq_demod_i_err - ctx->sc_bias_est_dph);
    }

    /* Fix 2C optional Mode-Reversal sequencer (CTRL[9]) */
    uint32_t ctrl_set = 0U;
    uint32_t ctrl_clr = 0U;
    if ((fmask & SELFCAL_FIX_2C_PHASE_SCHED_MR) && ctx->cfg.enable_mode_reversal) {
        ctx->mr_timer++;
        if (ctx->mr_timer >= ctx->cfg.mr_half_period_ticks) {
            ctx->mr_timer = 0U;
            ctx->mr_swap_active = !ctx->mr_swap_active;
            ctx->mr_blank_rem = ctx->cfg.mr_blank_ticks;
        }
        if (ctx->mr_blank_rem > 0U) ctx->mr_blank_rem--;
        if (ctx->mr_swap_active) ctrl_set |= CTRL_MODE_SWAP;
        else                     ctrl_clr |= CTRL_MODE_SWAP;
    }

    if (fmask & SELFCAL_FIX_3B_SCHMITT_FREEZE) {
        ctrl_set |= CTRL_CLQ_SLEW_FREEZE;
    } else {
        ctrl_clr |= CTRL_CLQ_SLEW_FREEZE;
    }

    /* ------------------------------------------------------------------------
     * E. Encode Stage 1 v4 Hardware Registers (0x14, 0xB0, 0xB4, 0xB8, 0xBC)
     * ------------------------------------------------------------------------ */
    double k_f_active = (fmask & SELFCAL_FIX_2B_DRIVE_PHI_TEMPCO) ? ctx->cfg.k_f_deg_per_hz : 0.0;
    double drive_phi_eff_deg = ctx->cfg.drive_phi_base_deg + k_f_active * df_center_hz;

    int32_t reg_phi_base   = drg_encode_drive_phi_base_q22(ctx->cfg.drive_phi_base_deg);
    int32_t reg_phi_freqco = drg_encode_drive_phi_freqco(k_f_active);
    uint32_t reg_slew_thr  = (fmask & SELFCAL_FIX_3B_SCHMITT_FREEZE) ? ctx->cfg.slew_sx_thresh_q22 : 0xFFFFFFU;
    int32_t reg_clq_dec    = (fmask & SELFCAL_FIX_3A_MIMO_DECOUPLE)
                           ? drg_encode_clq_decouple_k_q14(df_diag_hz, 240.0)
                           : 0;
    int32_t reg_sx_ref     = drg_encode_sx_q22(dither_cmd_dps * ctx->cfg.dither_sx_scale);

    bool hw_dirty = (!ctx->hw_initialized) ||
                    (reg_phi_base   != ctx->last_drive_phi_base_q22) ||
                    (reg_phi_freqco != ctx->last_drive_phi_freqco_reg) ||
                    (reg_clq_dec    != ctx->last_clq_decouple_k_q14) ||
                    (reg_slew_thr   != ctx->last_slew_thresh_q22);

    ctx->hw_initialized            = true;
    ctx->last_drive_phi_base_q22   = reg_phi_base;
    ctx->last_drive_phi_freqco_reg = reg_phi_freqco;
    ctx->last_clq_decouple_k_q14   = reg_clq_dec;
    ctx->last_slew_thresh_q22      = reg_slew_thr;

    /* ------------------------------------------------------------------------
     * F. Populate Output Struct
     * ------------------------------------------------------------------------ */
    for (uint32_t i = 0; i < DRG_NUM_ELEC; i++) {
        out->v_cmd[i] = ctx->v_active[i];
    }
    out->v_cmd_dirty           = v_changed;
    out->sx_ref_q22            = reg_sx_ref;
    out->drive_phi_base_q22    = reg_phi_base;
    out->drive_phi_freqco_reg  = reg_phi_freqco;
    out->slew_sx_thresh_q22    = reg_slew_thr;
    out->clq_decouple_k_q14    = reg_clq_dec;
    out->ctrl_set_mask         = ctrl_set;
    out->ctrl_clr_mask         = ctrl_clr;
    out->hw_cfg_dirty          = hw_dirty;

    /* Fix 4A: Update Synchronous Adaptive LMS Fundamental (f_d) + 2nd-Harmonic (2*f_d) Weights */
    if (fmask & SELFCAL_FIX_4A_LMS_DITHER) {
        double err_raw = omega_ffwd_dps - dither_sub - (ctx->sc_bias_est_dph / 3600.0);

        /* 1-pole DC blocker prevents true low-frequency angular rate from corrupting LMS weights */
        double hp_a = drg_clamp(ctx->cfg.lms_hp_alpha, 0.85, 0.998);
        double err_hp = hp_a * (ctx->lms_hp_prev_out + err_raw - ctx->lms_hp_prev_in);
        ctx->lms_hp_prev_in  = err_raw;
        ctx->lms_hp_prev_out = err_hp;

        if (!slew_blank && dither_amp > 0.05) {
            double inv_amp = 1.0 / dither_amp;
            double step1 = ctx->cfg.lms_mu_fund * err_hp * inv_amp;
            double step2 = ctx->cfg.lms_mu_harm2 * err_hp * inv_amp;
            ctx->lms_a1 = drg_clamp(ctx->lms_a1 + step1 * sin_d,  -2.5, 2.5);
            ctx->lms_b1 = drg_clamp(ctx->lms_b1 + step1 * cos_d,  -2.5, 2.5);
            ctx->lms_a2 = drg_clamp(ctx->lms_a2 + step2 * sin_2d, -0.5, 0.5);
            ctx->lms_b2 = drg_clamp(ctx->lms_b2 + step2 * cos_2d, -0.5, 0.5);
        }
    }

    out->omega_ffwd_dps        = omega_ffwd_dps;
    out->omega_cal_dps         = omega_ffwd_dps - dither_sub - (ctx->sc_bias_est_dph / 3600.0);
    out->dither_cmd_dps        = dither_cmd_dps;
    out->dither_sub_dps        = dither_sub;
    out->lms_a1                = ctx->lms_a1;
    out->lms_b1                = ctx->lms_b1;
    out->lms_a2                = ctx->lms_a2;
    out->lms_b2                = ctx->lms_b2;
    out->bias_est_dph          = ctx->sc_bias_est_dph;
    out->phi_demod_eff_deg     = phi_demod_eff_deg;
    out->drive_phi_eff_deg     = drive_phi_eff_deg;
    out->split_net_hz          = split_net;
    out->mode_angle_deg        = theta_deg;
    out->slew_blank_active     = slew_blank;
    out->gn_converged          = (ctx->gn_state == GN_ST_CONVERGED);
}

const char *drg_gn_state_name(drg_gn_state_t st) {
    switch (st) {
        case GN_ST_IDLE:        return "GN_IDLE";
        case GN_ST_SETTLE_BASE: return "GN_SETTLE";
        case GN_ST_PROBE_BT1:   return "GN_PROBE_BT1";
        case GN_ST_PROBE_BT2:   return "GN_PROBE_BT2";
        case GN_ST_PROBE_BX1:   return "GN_PROBE_BX1";
        case GN_ST_PROBE_BX2:   return "GN_PROBE_BX2";
        case GN_ST_SOLVE_APPLY: return "GN_SOLVE";
        case GN_ST_CONVERGED:   return "GN_LOCKED";
        case GN_ST_FAULT:       return "GN_FAULT";
        default:                return "GN_UNK";
    }
}

const char *drg_selfcal_mode_name(drg_selfcal_mode_t m) {
    switch (m) {
        case SC_MODE_STANDBY:     return "STANDBY";
        case SC_MODE_GN_TUNE:     return "GN_TUNE";
        case SC_MODE_BTSWEEP_CAL: return "BT_SWEEP";
        case SC_MODE_TRACKING:    return "TRACKING";
        case SC_MODE_SLEW_HOLD:   return "SLEW_HOLD";
        default:                  return "UNKNOWN";
    }
}
