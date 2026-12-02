/*
 * Host C99 Integration & Verification Testbench for Cortex-R5F
 * INT8/Q6.10 Causal Gyro TCN Thermal-Hysteresis Streaming Compensator.
 *
 * Compiles strictly cleanly on Linux host with:
 *   gcc -std=c99 -Wall -Wextra -Werror -O2 -Isw/r5f_realtime/src -Isw/r5f_realtime \
 *       sw/r5f_realtime/src/zu1cg_gyro_tcn.c \
 *       sw/r5f_realtime/src/drg_tcn_comp.c \
 *       sw/r5f_realtime/src/drg_selfcal_gn.c \
 *       sw/r5f_realtime/test_r5f_tcn_integration.c \
 *       -lm -o sw/r5f_realtime/test_r5f_tcn_integration
 *
 * Note: `-lm` is used ONLY by this host testbench (for reference `log1p`/`exp`/
 * `sin`/`tanh` in the simulated thermal plant & math accuracy check). The R5F
 * firmware sources (`zu1cg_gyro_tcn.c`, `drg_tcn_comp.c`, `drg_selfcal_gn.c`)
 * have zero libm and zero heap dependencies.
 */

#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "zu1cg_gyro_tcn.h"
#include "drg_tcn_comp.h"
#include "drg_selfcal_gn.h"
#include "tcn_test_vectors.h"

/* Static .bss allocations matching bare-metal R5F memory model */
static gyro_tcn_state_t   g_tcn_raw_a;
static gyro_tcn_state_t   g_tcn_raw_b;
static drg_tcn_comp_ctx_t g_comp_ctx;
static drg_tcn_comp_ctx_t g_comp_replay_ctx;
static drg_selfcal_ctx_t  g_selfcal_ctx;

/* Deterministic PRNG for realistic ARW/RRW/thermometer noise in thermal ramp */
typedef struct {
    uint32_t state;
} prng_t;

static uint32_t prng_u32(prng_t *p) {
    p->state = p->state * 1664525U + 1013904223U;
    return p->state;
}

static double prng_randn(prng_t *p) {
    double u1 = (double)prng_u32(p) / 4294967296.0;
    if (u1 < 1e-7) u1 = 1e-7;
    double u2 = (double)prng_u32(p) / 4294967296.0;
    return sqrt(-2.0 * log(u1)) * cos(2.0 * DRG_PI * u2);
}

static double interp_piecewise(
    double t,
    const double *kt,
    const double *kT,
    int n_knots
) {
    if (t <= kt[0]) return kT[0];
    if (t >= kt[n_knots - 1]) return kT[n_knots - 1];
    for (int i = 0; i < n_knots - 1; ++i) {
        if (t >= kt[i] && t <= kt[i + 1]) {
            double frac = (t - kt[i]) / (kt[i + 1] - kt[i]);
            return kT[i] + frac * (kT[i + 1] - kT[i]);
        }
    }
    return kT[n_knots - 1];
}

int main(int argc, char **argv) {
    const char *json_path = NULL;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--json") == 0 && (i + 1) < argc) {
            json_path = argv[++i];
        }
    }

    /* ========================================================================
     * 1. Golden Vector 0-LSB Bit-Exact Parity & Strict Causality Check
     * ======================================================================== */
    gyro_tcn_reset(&g_tcn_raw_a);
    int golden_mismatches = 0;
    int golden_max_lsb_err = 0;
    int16_t y_stream[GYRO_TCN_N_TEST_STEPS];

    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);
    for (int t = 0; t < GYRO_TCN_N_TEST_STEPS; ++t) {
        int16_t y = gyro_tcn_step_q10(&g_tcn_raw_a, TEST_X_Q10[t]);
        y_stream[t] = y;
        int err = (int)y - (int)TEST_Y_GOLDEN_Q10[t];
        if (err < 0) err = -err;
        if (err > golden_max_lsb_err) golden_max_lsb_err = err;
        if (err != 0) golden_mismatches++;
    }
    clock_gettime(CLOCK_MONOTONIC, &ts1);
    double golden_us_per_step = (
        (double)(ts1.tv_sec - ts0.tv_sec) * 1e6 +
        (double)(ts1.tv_nsec - ts0.tv_nsec) * 1e-3
    ) / (double)GYRO_TCN_N_TEST_STEPS;

    /* Strict causality: perturb future inputs t >= t_cut, assert 0 LSB diff for t < t_cut */
    gyro_tcn_reset(&g_tcn_raw_b);
    const int t_cut = GYRO_TCN_N_TEST_STEPS / 2;
    int causality_past_diff = 0;
    int causality_future_diff = 0;
    for (int t = 0; t < GYRO_TCN_N_TEST_STEPS; ++t) {
        int16_t x_pert[GYRO_TCN_IN_CH];
        for (int c = 0; c < GYRO_TCN_IN_CH; ++c) {
            int32_t v = (int32_t)TEST_X_Q10[t][c] + ((t >= t_cut) ? 2048 : 0);
            if (v > 32767) v = 32767;
            x_pert[c] = (int16_t)v;
        }
        int16_t y_b = gyro_tcn_step_q10(&g_tcn_raw_b, x_pert);
        int d = (int)y_b - (int)y_stream[t];
        if (d < 0) d = -d;
        if (t < t_cut && d > causality_past_diff) causality_past_diff = d;
        if (t >= t_cut && d > causality_future_diff) causality_future_diff = d;
    }

    /* ========================================================================
     * 2. Zero-libm Math Accuracy (drg_tcn_log1p & drg_tcn_exp_neg vs libm)
     * ======================================================================== */
    double max_log1p_err = 0.0;
    double max_exp_neg_err = 0.0;
    for (int i = 0; i <= 6000; ++i) {
        double t_sec = (double)i * 0.2;
        double x_log = t_sec / 30.0;
        double e_log = fabs(drg_tcn_log1p(x_log) - log1p(x_log));
        if (e_log > max_log1p_err) max_log1p_err = e_log;

        double u_exp = t_sec / 60.0;
        double e_exp = fabs(drg_tcn_exp_neg(u_exp) - exp(-u_exp));
        if (e_exp > max_exp_neg_err) max_exp_neg_err = e_exp;
    }

    /* ========================================================================
     * 3. End-to-End 1 kHz -> 5 Hz Decimated Streaming Thermal Hysteresis Cycle
     *    (Exact showcase_loop physics from 03_gyro_thermal_hysteresis_tcn.py:
     *     cold soak -10 C -> heat +68 C -> soak -> cool -15 C -> soak -> +45 C)
     * ======================================================================== */
    const int n_5hz = 6000;          /* 1200 s (20 min) at 5 Hz */
    const int decim = 200;           /* 1000 Hz / 5 Hz = 200 ticks per TCN step */
    const double dt_5hz = 0.2;
    const double knots_t[7] = {0.0, 90.0, 420.0, 520.0, 880.0, 980.0, 1200.0};
    const double knots_T[7] = {-10.0, -10.0, 68.0, 68.0, -15.0, -15.0, 45.0};

    drg_tcn_comp_cfg_t tcn_cfg;
    drg_tcn_comp_default_cfg(&tcn_cfg);
    drg_tcn_comp_init(&g_comp_ctx, &tcn_cfg);

    /* Coexistence: also initialize and step drg_selfcal_gn during the run */
    drg_selfcal_cfg_t sc_cfg;
    drg_selfcal_default_cfg(&sc_cfg);
    drg_selfcal_init(&g_selfcal_ctx, &sc_cfg);

    prng_t rng = {0x5A550104U};
    double T_clean = knots_T[0];
    double T_prev = T_clean;
    double h_bw = 0.0;               /* Bouc-Wen hysteresis state */
    double g_grad = 0.0;             /* Lagged thermal gradient state */
    double rrw = 0.0;
    const double a_inertia = dt_5hz / (8.0 + dt_5hz);
    const double a_grad    = dt_5hz / (35.0 + dt_5hz);
    const double ou_phi    = exp(-dt_5hz / 600.0);
    const double ou_sig    = 0.65 * sqrt(1.0 - ou_phi * ou_phi);
    const double arw_std   = 0.015 * sqrt(5.0 * 3600.0);

    double sum_sq_uncomp = 0.0;
    double sum_sq_comp   = 0.0;
    double max_abs_uncomp = 0.0;
    double max_abs_comp   = 0.0;
    uint32_t stepped_count = 0U;

    /* Track hysteresis loop width around T = 25 C (heating vs cooling) */
    double heat_uncomp_sum = 0.0, heat_comp_sum = 0.0;
    int    heat_cnt = 0;
    double cool_uncomp_sum = 0.0, cool_comp_sum = 0.0;
    int    cool_cnt = 0;

    /* Store first 300 5 Hz samples to test cold-start reset replay determinism */
    double replay_T[300];
    double replay_om_dps[300];
    int16_t first_pass_y[300];

    for (int k = 0; k < n_5hz; ++k) {
        double t_sec = (double)k * dt_5hz;
        double T_raw = interp_piecewise(t_sec, knots_t, knots_T, 7);
        if (k == 0) {
            T_clean = T_raw;
            T_prev = T_raw;
        } else {
            T_prev = T_clean;
            T_clean = T_clean + a_inertia * (T_raw - T_clean);
        }
        double dT = (k == 0) ? 0.0 : ((T_clean - T_prev) / dt_5hz);

        /* 1. Nonlinear static curve */
        double dT0 = T_clean - 25.0;
        double b_static = 1.55 * dT0
                        + 0.024 * dT0 * dT0
                        - 0.00036 * dT0 * dT0 * dT0
                        + 7.5 * sin(0.085 * dT0);

        /* 2. Path-dependent Bouc-Wen hysteresis */
        if (k > 0) {
            double dh = (0.95 * dT - 0.036 * fabs(dT) * h_bw - 0.014 * dT * fabs(h_bw)) * dt_5hz;
            h_bw += dh;
        }
        double b_hyst = 1.55 * h_bw;

        /* 3. Thermal gradient package stress */
        if (k > 0) {
            g_grad += a_grad * (dT - g_grad);
        }
        double b_grad = 22.0 * g_grad + 14.0 * tanh(g_grad / 0.22);

        /* 4. Bi-exponential turn-on relaxation */
        double b_turnon = 34.0 * exp(-t_sec / 45.0)
                        - 19.0 * exp(-t_sec / 260.0)
                        + 0.42 * (knots_T[0] - 25.0) * exp(-t_sec / 95.0);

        double bias_det_dph = b_static + b_hyst + b_grad + b_turnon;

        /* 5. Stochastic ARW + RRW + 0.015 C thermometer noise */
        if (k > 0) {
            rrw = ou_phi * rrw + ou_sig * prng_randn(&rng);
        }
        double noise_dph = arw_std * prng_randn(&rng) + rrw;
        double T_meas = T_clean + 0.015 * prng_randn(&rng);
        double omega_meas_dps = (bias_det_dph + noise_dph) / 3600.0;

        if (k < 300) {
            replay_T[k] = T_meas;
            replay_om_dps[k] = omega_meas_dps;
        }

        /* Tick the R5F 1 kHz adapter 200 times per 0.2 s slot */
        drg_tcn_comp_out_t tcn_out;
        memset(&tcn_out, 0, sizeof(tcn_out));
        for (int sub = 0; sub < decim; ++sub) {
            drg_tcn_comp_tick_1khz(&g_comp_ctx, T_meas, omega_meas_dps, &tcn_out);
            if (tcn_out.tcn_stepped) {
                stepped_count++;
            }
            /* Spot-check SelfCal coexistence on every 5 Hz boundary */
            if (sub == (decim - 1)) {
                drg_selfcal_in_t sc_in;
                drg_selfcal_out_t sc_out;
                memset(&sc_in, 0, sizeof(sc_in));
                sc_in.dx_q22 = 4194304;
                sc_in.use_direct_phys = true;
                sc_in.omega_meas_dps = omega_meas_dps;
                drg_selfcal_step(&g_selfcal_ctx, &sc_in, &sc_out);
            }
        }

        if (k < 300) {
            first_pass_y[k] = tcn_out.y_q10;
        }

        double resid_det_dph = bias_det_dph - tcn_out.bias_comp_dph;
        sum_sq_uncomp += bias_det_dph * bias_det_dph;
        sum_sq_comp   += resid_det_dph * resid_det_dph;
        if (fabs(bias_det_dph) > max_abs_uncomp) max_abs_uncomp = fabs(bias_det_dph);
        if (fabs(resid_det_dph) > max_abs_comp)  max_abs_comp   = fabs(resid_det_dph);

        if (T_clean >= 22.0 && T_clean <= 28.0) {
            if (t_sec >= 150.0 && t_sec <= 400.0) {
                heat_uncomp_sum += bias_det_dph;
                heat_comp_sum   += resid_det_dph;
                heat_cnt++;
            } else if (t_sec >= 550.0 && t_sec <= 860.0) {
                cool_uncomp_sum += bias_det_dph;
                cool_comp_sum   += resid_det_dph;
                cool_cnt++;
            }
        }
    }

    double rms_uncomp_dph = sqrt(sum_sq_uncomp / (double)n_5hz);
    double rms_comp_dph   = sqrt(sum_sq_comp / (double)n_5hz);
    double rms_reduction_pct = (1.0 - (rms_comp_dph / rms_uncomp_dph)) * 100.0;
    double hyst_uncomp_25c = (heat_cnt > 0 && cool_cnt > 0)
        ? fabs((heat_uncomp_sum / heat_cnt) - (cool_uncomp_sum / cool_cnt)) : 0.0;
    double hyst_comp_25c = (heat_cnt > 0 && cool_cnt > 0)
        ? fabs((heat_comp_sum / heat_cnt) - (cool_comp_sum / cool_cnt)) : 0.0;

    drg_tcn_comp_status_t st_after;
    drg_tcn_comp_get_status(&g_comp_ctx, &st_after);

    /* ========================================================================
     * 4. Enable/Disable, Cold-Start Reset Replay Determinism & Self-Thermometry
     * ======================================================================== */
    drg_tcn_comp_init(&g_comp_replay_ctx, &tcn_cfg);
    /* Dirty the state first, then cold-reset and verify 0-LSB identical replay */
    for (int i = 0; i < 400; ++i) {
        drg_tcn_comp_out_t dummy;
        drg_tcn_comp_tick_1khz(&g_comp_replay_ctx, 60.0, 0.5, &dummy);
    }
    drg_tcn_comp_reset(&g_comp_replay_ctx);

    int replay_max_diff_lsb = 0;
    for (int k = 0; k < 300; ++k) {
        drg_tcn_comp_out_t out_r;
        memset(&out_r, 0, sizeof(out_r));
        for (int sub = 0; sub < decim; ++sub) {
            drg_tcn_comp_tick_1khz(&g_comp_replay_ctx, replay_T[k], replay_om_dps[k], &out_r);
        }
        int d = (int)out_r.y_q10 - (int)first_pass_y[k];
        if (d < 0) d = -d;
        if (d > replay_max_diff_lsb) replay_max_diff_lsb = d;
    }

    /* Disable check */
    drg_tcn_comp_set_enabled(&g_comp_replay_ctx, false);
    drg_tcn_comp_out_t dis_out;
    drg_tcn_comp_tick_1khz(&g_comp_replay_ctx, 50.0, 12.345, &dis_out);
    bool disable_ok = (!dis_out.enabled) &&
                      (!dis_out.tcn_stepped) &&
                      (dis_out.y_q10 == 0) &&
                      (dis_out.bias_comp_mdph == 0) &&
                      (fabs(dis_out.bias_comp_dph) < 1e-12) &&
                      (fabs(dis_out.omega_comp_dps - 12.345) < 1e-12);

    /* Self-thermometry check: -9.9 Hz @ -0.33 Hz/C -> +55.0 C */
    double temp_self_55c = drg_tcn_temp_from_pll_hz(&g_comp_ctx, -9.9);
    double temp_self_err = fabs(temp_self_55c - 55.0);

    /* ========================================================================
     * 5. Emit JSON Summary & Assert Pass Criteria
     * ======================================================================== */
    char json_buf[2048];
    int n_written = snprintf(
        json_buf, sizeof(json_buf),
        "{\n"
        "  \"golden_n_steps\": %d,\n"
        "  \"golden_mismatches\": %d,\n"
        "  \"golden_max_lsb_err\": %d,\n"
        "  \"golden_us_per_step\": %.3f,\n"
        "  \"causality_past_diff_lsb\": %d,\n"
        "  \"causality_future_diff_lsb\": %d,\n"
        "  \"math_log1p_max_err\": %.3e,\n"
        "  \"math_exp_neg_max_err\": %.3e,\n"
        "  \"tick_1khz_count\": %u,\n"
        "  \"tcn_step_count\": %u,\n"
        "  \"stepped_flag_count\": %u,\n"
        "  \"rms_uncomp_dph\": %.4f,\n"
        "  \"rms_comp_dph\": %.4f,\n"
        "  \"rms_reduction_pct\": %.3f,\n"
        "  \"max_abs_uncomp_dph\": %.4f,\n"
        "  \"max_abs_comp_dph\": %.4f,\n"
        "  \"hyst_loop_uncomp_25c_dph\": %.4f,\n"
        "  \"hyst_loop_comp_25c_dph\": %.4f,\n"
        "  \"reset_replay_max_diff_lsb\": %d,\n"
        "  \"disable_ok\": %s,\n"
        "  \"self_thermometry_55c_err\": %.6f,\n"
        "  \"sizeof_gyro_tcn_state_bytes\": %zu,\n"
        "  \"sizeof_drg_tcn_comp_ctx_bytes\": %zu,\n"
        "  \"sizeof_drg_selfcal_ctx_bytes\": %zu,\n"
        "  \"total_r5f_ctx_bss_bytes\": %zu\n"
        "}\n",
        GYRO_TCN_N_TEST_STEPS,
        golden_mismatches,
        golden_max_lsb_err,
        golden_us_per_step,
        causality_past_diff,
        causality_future_diff,
        max_log1p_err,
        max_exp_neg_err,
        st_after.tick_1khz_count,
        st_after.tcn_step_count,
        stepped_count,
        rms_uncomp_dph,
        rms_comp_dph,
        rms_reduction_pct,
        max_abs_uncomp,
        max_abs_comp,
        hyst_uncomp_25c,
        hyst_comp_25c,
        replay_max_diff_lsb,
        disable_ok ? "true" : "false",
        temp_self_err,
        sizeof(gyro_tcn_state_t),
        sizeof(drg_tcn_comp_ctx_t),
        sizeof(drg_selfcal_ctx_t),
        sizeof(drg_tcn_comp_ctx_t) + sizeof(drg_selfcal_ctx_t)
    );
    (void)n_written;

    if (json_path != NULL) {
        FILE *fp = fopen(json_path, "w");
        if (!fp) {
            fprintf(stderr, "ERROR: cannot write JSON to %s\n", json_path);
            return 2;
        }
        fputs(json_buf, fp);
        fclose(fp);
    } else {
        fputs(json_buf, stdout);
    }

    bool ok = (golden_mismatches == 0) &&
              (golden_max_lsb_err == 0) &&
              (causality_past_diff == 0) &&
              (causality_future_diff > 0) &&
              (max_log1p_err < 1e-12) &&
              (max_exp_neg_err < 1e-13) &&
              (st_after.tick_1khz_count == (uint32_t)(n_5hz * decim)) &&
              (st_after.tcn_step_count == (uint32_t)n_5hz) &&
              (stepped_count == (uint32_t)n_5hz) &&
              (rms_reduction_pct > 80.0) &&
              (replay_max_diff_lsb == 0) &&
              disable_ok &&
              (temp_self_err < 1e-6);

    if (!ok) {
        fprintf(stderr, "FAIL: R5F TCN integration checks failed!\n%s", json_buf);
        return 1;
    }
    return 0;
}
