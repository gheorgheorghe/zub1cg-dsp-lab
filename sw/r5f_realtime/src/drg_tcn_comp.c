/*
 * ZUBoard 1CG Stage 1 v4 — Cortex-R5F Strictly-Causal INT8/Q6.10 Gyro TCN
 * Thermal-Hysteresis & Turn-On Bias Compensation Streaming Adapter.
 *
 * Pure deterministic ISO C99 implementation (zero heap, zero libm, zero BSP).
 */

#include "drg_tcn_comp.h"
#include <stddef.h>
#include <string.h>

/* ============================================================================
 * 1. Deterministic Zero-libm Math Primitives (IEEE-754 double, <1e-12 err)
 * ============================================================================ */

static const double DRG_TCN_LN2     = 0.693147180559945309417232121458176568;
static const double DRG_TCN_INV_LN2 = 1.442695040888963407359924681001892137;
static const double DRG_TCN_SQRT2   = 1.414213562373095048801688724209698079;

static double clamp_d(double x, double lo, double hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static int16_t quantize_q10(double val) {
    double scaled = val * (double)GYRO_TCN_ACT_SCALE;
    if (scaled >= 32767.0)  return 32767;
    if (scaled <= -32768.0) return -32768;

    /* Round-half-to-even (matches numpy.rint / IEEE-754 roundTiesToEven) */
    int64_t q;
    if (scaled >= 0.0) {
        int64_t fl = (int64_t)scaled;
        double frac = scaled - (double)fl;
        if (frac > 0.5) {
            q = fl + 1;
        } else if (frac < 0.5) {
            q = fl;
        } else {
            q = ((fl & 1LL) != 0LL) ? (fl + 1) : fl;
        }
    } else {
        double ax = -scaled;
        int64_t fl = (int64_t)ax;
        double frac = ax - (double)fl;
        if (frac > 0.5) {
            q = -(fl + 1);
        } else if (frac < 0.5) {
            q = -fl;
        } else {
            q = ((fl & 1LL) != 0LL) ? -(fl + 1) : -fl;
        }
    }

    if (q > 32767LL)  return 32767;
    if (q < -32768LL) return -32768;
    return (int16_t)q;
}

/*
 * Exact IEEE-754 double log1p(x) for x >= 0 (zero libm dependency).
 * Uses direct atanh series for small x (< sqrt(2)-1) to avoid cancellation,
 * and IEEE-754 mantissa/exponent range reduction into [1/sqrt(2), sqrt(2)]
 * for larger x. Max error < 5e-13 across all x >= 0.
 */
double drg_tcn_log1p(double x) {
    if (x <= 0.0) {
        return 0.0;
    }

    int e = 0;
    double z;
    if (x < (DRG_TCN_SQRT2 - 1.0)) {
        /* Avoid 1.0 + x cancellation when x is small: (1+x-1)/(1+x+1) = x/(2+x) */
        z = x / (2.0 + x);
    } else {
        double y = 1.0 + x;
        uint64_t bits = 0ULL;
        memcpy(&bits, &y, sizeof(bits));
        e = (int)((bits >> 52) & 0x7FFULL) - 1023;
        bits = (bits & 0x000FFFFFFFFFFFFFULL) | (1023ULL << 52);
        double m = 1.0;
        memcpy(&m, &bits, sizeof(m));
        if (m > DRG_TCN_SQRT2) {
            m *= 0.5;
            e += 1;
        }
        z = (m - 1.0) / (m + 1.0);
    }

    double z2 = z * z;
    double poly = 1.0
        + z2 * ((1.0 / 3.0)
        + z2 * ((1.0 / 5.0)
        + z2 * ((1.0 / 7.0)
        + z2 * ((1.0 / 9.0)
        + z2 * ((1.0 / 11.0)
        + z2 * (1.0 / 13.0))))));
    return (double)e * DRG_TCN_LN2 + 2.0 * z * poly;
}

/*
 * Exact IEEE-754 double exp(-u) for u >= 0 (zero libm dependency).
 * Range-reduces -u = -k*ln(2) + r with |r| <= ln(2)/2 and evaluates
 * degree-11 Horner Taylor series for exp(r) * 2^(-k). Max error < 1e-14.
 */
double drg_tcn_exp_neg(double u) {
    if (u <= 0.0) {
        return 1.0;
    }
    if (u >= 40.0) {
        return 0.0;
    }

    int k = (int)(u * DRG_TCN_INV_LN2 + 0.5);
    double r = (double)k * DRG_TCN_LN2 - u; /* |r| <= 0.3466 */

    double er = 1.0 + r * (1.0
        + r * ((1.0 / 2.0)
        + r * ((1.0 / 6.0)
        + r * ((1.0 / 24.0)
        + r * ((1.0 / 120.0)
        + r * ((1.0 / 720.0)
        + r * ((1.0 / 5040.0)
        + r * ((1.0 / 40320.0)
        + r * ((1.0 / 362880.0)
        + r * ((1.0 / 3628800.0)
        + r * (1.0 / 39916800.0)))))))))));

    /* Exact IEEE-754 power-of-two scale 2^(-k); 0 <= k <= 58 -> normal double */
    uint64_t pow2_bits = (uint64_t)(1023 - k) << 52;
    double scale = 1.0;
    memcpy(&scale, &pow2_bits, sizeof(scale));
    return er * scale;
}

/* ============================================================================
 * 2. Lifecycle & Configuration
 * ============================================================================ */

void drg_tcn_comp_default_cfg(drg_tcn_comp_cfg_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->loop_hz      = DRG_TCN_DEFAULT_LOOP_HZ;
    cfg->model_hz     = DRG_TCN_DEFAULT_MODEL_HZ;
    cfg->decim_ratio  = DRG_TCN_DEFAULT_DECIM_RATIO;
    cfg->enabled      = true;
    cfg->t_ref_c      = DRG_TCN_DEFAULT_T_REF_C;
    cfg->tcf_hz_per_c = DRG_TCN_DEFAULT_TCF_HZ_PER_C;
}

void drg_tcn_comp_reset(drg_tcn_comp_ctx_t *ctx) {
    if (!ctx) return;

    gyro_tcn_reset(&ctx->tcn);

    ctx->feat_primed     = false;
    ctx->decim_cnt       = 0U;
    ctx->tick_1khz_count = 0U;
    ctx->tcn_step_count  = 0U;
    ctx->temp_accum_c    = 0.0;
    ctx->omega_accum_dps = 0.0;

    ctx->t_smooth_c      = 0.0;
    ctx->dt_dt_smooth    = 0.0;
    ctx->ema30_c         = 0.0;
    ctx->ema180_c        = 0.0;
    ctx->ema500_c        = 0.0;
    ctx->prev_omega_dph  = 0.0;

    memset(ctx->last_x_q10, 0, sizeof(ctx->last_x_q10));
    ctx->last_y_q10      = 0;
    ctx->last_bias_mdph  = 0;
    ctx->last_bias_dph   = 0.0;
    ctx->last_temp_c     = ctx->cfg.t_ref_c;
    memset(ctx->pipe_h, 0, sizeof(ctx->pipe_h));
    ctx->pipe_stage      = 0U;
    ctx->pipe_temp_c     = ctx->cfg.t_ref_c;
    ctx->initialized     = true;
}

void drg_tcn_comp_init(drg_tcn_comp_ctx_t *ctx, const drg_tcn_comp_cfg_t *cfg) {
    if (!ctx) return;
    memset(ctx, 0, sizeof(*ctx));
    if (cfg) {
        ctx->cfg = *cfg;
    } else {
        drg_tcn_comp_default_cfg(&ctx->cfg);
    }

    if (ctx->cfg.loop_hz == 0U) {
        ctx->cfg.loop_hz = DRG_TCN_DEFAULT_LOOP_HZ;
    }
    if (ctx->cfg.model_hz == 0U) {
        ctx->cfg.model_hz = DRG_TCN_DEFAULT_MODEL_HZ;
    }
    if (ctx->cfg.decim_ratio == 0U) {
        uint32_t ratio = ctx->cfg.loop_hz / ctx->cfg.model_hz;
        ctx->cfg.decim_ratio = (ratio > 0U) ? ratio : 1U;
    }

    ctx->decim_ratio = ctx->cfg.decim_ratio;
    ctx->enabled     = ctx->cfg.enabled;
    drg_tcn_comp_reset(ctx);
}

void drg_tcn_comp_set_enabled(drg_tcn_comp_ctx_t *ctx, bool enabled) {
    if (!ctx) return;
    ctx->enabled = enabled;
}

double drg_tcn_temp_from_pll_hz(const drg_tcn_comp_ctx_t *ctx, double pll_adj_hz) {
    double t_ref = (ctx != NULL) ? ctx->cfg.t_ref_c : DRG_TCN_DEFAULT_T_REF_C;
    double tcf   = (ctx != NULL) ? ctx->cfg.tcf_hz_per_c : DRG_TCN_DEFAULT_TCF_HZ_PER_C;
    if (tcf > -1e-6 && tcf < 1e-6) {
        return t_ref;
    }
    return clamp_d(t_ref + (pll_adj_hz / tcf), DRG_TCN_TEMP_MIN_C, DRG_TCN_TEMP_MAX_C);
}

/* ============================================================================
 * 3. Strictly-Causal 5 Hz Feature Extractor & INT8/Q6.10 Streaming Core
 * ============================================================================ */

static void extract_causal_features_q10(
    drg_tcn_comp_ctx_t *ctx,
    double temp_c,
    double omega_meas_dph,
    int16_t x_q10[GYRO_TCN_IN_CH]
) {
    const double dt    = 1.0 / (double)((ctx->cfg.model_hz > 0U) ? ctx->cfg.model_hz : DRG_TCN_DEFAULT_MODEL_HZ);
    const double t_sec = (double)ctx->tcn_step_count * dt;

    double rate_diff = 0.0;
    if (!ctx->feat_primed) {
        ctx->t_smooth_c     = temp_c;
        ctx->dt_dt_smooth   = 0.0;
        ctx->ema30_c        = temp_c;
        ctx->ema180_c       = temp_c;
        ctx->ema500_c       = temp_c;
        ctx->prev_omega_dph = omega_meas_dph;
        ctx->feat_primed    = true;
    } else {
        const double a_smooth  = dt / (2.0 + dt);
        const double t_sm_next = ctx->t_smooth_c + a_smooth * (temp_c - ctx->t_smooth_c);
        const double dt_dt     = (t_sm_next - ctx->t_smooth_c) / dt;
        ctx->t_smooth_c        = t_sm_next;

        const double a_dt      = dt / (8.0 + dt);
        ctx->dt_dt_smooth     += a_dt * (dt_dt - ctx->dt_dt_smooth);

        ctx->ema30_c          += (dt / (30.0  + dt)) * (temp_c - ctx->ema30_c);
        ctx->ema180_c         += (dt / (180.0 + dt)) * (temp_c - ctx->ema180_c);
        ctx->ema500_c         += (dt / (500.0 + dt)) * (temp_c - ctx->ema500_c);

        rate_diff              = clamp_d((omega_meas_dph - ctx->prev_omega_dph) / 100.0, -4.0, 4.0);
        ctx->prev_omega_dph    = omega_meas_dph;
    }

    /* Compute 10 strictly-causal features matching trained CausalGyroTCN */
    const double t_norm  = (temp_c - 25.0) / 50.0;
    const double t_norm2 = t_norm * t_norm;
    const double t_norm3 = t_norm2 * t_norm;

    double feat[GYRO_TCN_IN_CH];
    feat[0] = t_norm;
    feat[1] = t_norm2;
    feat[2] = t_norm3;
    feat[3] = clamp_d(ctx->dt_dt_smooth * 5.0, -5.0, 5.0);
    feat[4] = (temp_c - ctx->ema30_c)  / 10.0;
    feat[5] = (temp_c - ctx->ema180_c) / 25.0;
    feat[6] = (temp_c - ctx->ema500_c) / 35.0;
    feat[7] = drg_tcn_log1p(t_sec / 30.0) / 4.0;
    feat[8] = drg_tcn_exp_neg(t_sec / 60.0);
    feat[9] = rate_diff * 0.1;

    for (int i = 0; i < GYRO_TCN_IN_CH; ++i) {
        x_q10[i] = quantize_q10(feat[i]);
        ctx->last_x_q10[i] = x_q10[i];
    }
}

void drg_tcn_comp_step_5hz(
    drg_tcn_comp_ctx_t *ctx,
    double temp_c,
    double omega_meas_dph,
    drg_tcn_comp_out_t *out
) {
    if (!ctx) return;
    if (!ctx->initialized) {
        drg_tcn_comp_init(ctx, NULL);
    }

    const double omega_raw_dps = omega_meas_dph / 3600.0;
    if (!ctx->enabled) {
        if (out) {
            out->y_q10          = 0;
            out->bias_comp_mdph = 0;
            out->bias_comp_dph  = 0.0;
            out->omega_comp_dps = omega_raw_dps;
            out->tcn_stepped    = false;
            out->enabled        = false;
        }
        return;
    }

    int16_t x_q10[GYRO_TCN_IN_CH];
    extract_causal_features_q10(ctx, temp_c, omega_meas_dph, x_q10);

    /* 100% pure-integer INT8/Q6.10 dilated TCN streaming step */
    const int16_t y_q10     = gyro_tcn_step_q10(&ctx->tcn, x_q10);
    const int32_t bias_mdph = gyro_tcn_q10_to_mdph(y_q10);
    const double  bias_dph  = (double)y_q10 * ((double)GYRO_TCN_BIAS_SCALE_DPH / (double)GYRO_TCN_ACT_SCALE);

    ctx->last_y_q10     = y_q10;
    ctx->last_bias_mdph = bias_mdph;
    ctx->last_bias_dph  = bias_dph;
    ctx->last_temp_c    = temp_c;
    ctx->tcn_step_count++;

    if (out) {
        out->y_q10          = y_q10;
        out->bias_comp_mdph = bias_mdph;
        out->bias_comp_dph  = bias_dph;
        out->omega_comp_dps = omega_raw_dps - (bias_dph / 3600.0);
        out->tcn_stepped    = true;
        out->enabled        = true;
    }
}

/* ============================================================================
 * 4. Deterministic 1 kHz -> 5 Hz Decimation Wrapper
 * ============================================================================ */

void drg_tcn_comp_tick_1khz(
    drg_tcn_comp_ctx_t *ctx,
    double temp_c,
    double omega_raw_dps,
    drg_tcn_comp_out_t *out
) {
    if (!ctx) return;
    if (!ctx->initialized) {
        drg_tcn_comp_init(ctx, NULL);
    }

    ctx->tick_1khz_count++;

    if (!ctx->enabled) {
        if (out) {
            out->y_q10          = 0;
            out->bias_comp_mdph = 0;
            out->bias_comp_dph  = 0.0;
            out->omega_comp_dps = omega_raw_dps;
            out->tcn_stepped    = false;
            out->enabled        = false;
        }
        return;
    }

    ctx->temp_accum_c    += temp_c;
    ctx->omega_accum_dps += omega_raw_dps;
    ctx->decim_cnt++;

    if (ctx->decim_cnt >= ctx->decim_ratio) {
        const double inv_n     = 1.0 / (double)ctx->decim_cnt;
        const double t_avg_c   = ctx->temp_accum_c * inv_n;
        const double om_avg_dph = (ctx->omega_accum_dps * inv_n) * 3600.0;

        ctx->temp_accum_c    = 0.0;
        ctx->omega_accum_dps = 0.0;
        ctx->decim_cnt       = 0U;

        drg_tcn_comp_out_t step_out;
        drg_tcn_comp_step_5hz(ctx, t_avg_c, om_avg_dph, &step_out);

        if (out) {
            out->y_q10          = step_out.y_q10;
            out->bias_comp_mdph = step_out.bias_comp_mdph;
            out->bias_comp_dph  = step_out.bias_comp_dph;
            out->omega_comp_dps = omega_raw_dps - (step_out.bias_comp_dph / 3600.0);
            out->tcn_stepped    = true;
            out->enabled        = true;
        }
    } else {
        if (out) {
            out->y_q10          = ctx->last_y_q10;
            out->bias_comp_mdph = ctx->last_bias_mdph;
            out->bias_comp_dph  = ctx->last_bias_dph;
            out->omega_comp_dps = omega_raw_dps - (ctx->last_bias_dph / 3600.0);
            out->tcn_stepped    = false;
            out->enabled        = true;
        }
    }
}

void drg_tcn_comp_tick_1khz_sliced(
    drg_tcn_comp_ctx_t *ctx,
    double temp_c,
    double omega_raw_dps,
    drg_tcn_comp_out_t *out
) {
    if (!ctx) return;
    if (!ctx->initialized) {
        drg_tcn_comp_init(ctx, NULL);
    }

    ctx->tick_1khz_count++;

    if (!ctx->enabled) {
        ctx->pipe_stage = 0U;
        if (out) {
            out->y_q10          = 0;
            out->bias_comp_mdph = 0;
            out->bias_comp_dph  = 0.0;
            out->omega_comp_dps = omega_raw_dps;
            out->tcn_stepped    = false;
            out->enabled        = false;
        }
        return;
    }

    ctx->temp_accum_c    += temp_c;
    ctx->omega_accum_dps += omega_raw_dps;
    ctx->decim_cnt++;

    bool stepped = false;

    if (ctx->pipe_stage == 0U && ctx->decim_cnt >= ctx->decim_ratio) {
        const double inv_n      = 1.0 / (double)ctx->decim_cnt;
        const double t_avg_c    = ctx->temp_accum_c * inv_n;
        const double om_avg_dph = (ctx->omega_accum_dps * inv_n) * 3600.0;

        ctx->temp_accum_c    = 0.0;
        ctx->omega_accum_dps = 0.0;
        ctx->decim_cnt       = 0U;
        ctx->pipe_temp_c     = t_avg_c;

        int16_t x_q10[GYRO_TCN_IN_CH];
        extract_causal_features_q10(ctx, t_avg_c, om_avg_dph, x_q10);
        gyro_tcn_stem_q10(x_q10, ctx->pipe_h);
        gyro_tcn_block_q10(&ctx->tcn, 0, ctx->pipe_h);
        ctx->pipe_stage = 1U;
    } else if (ctx->pipe_stage > 0U && ctx->pipe_stage < (uint8_t)GYRO_TCN_NUM_BLOCKS) {
        int b = (int)ctx->pipe_stage;
        gyro_tcn_block_q10(&ctx->tcn, b, ctx->pipe_h);
        if (b == (GYRO_TCN_NUM_BLOCKS - 1)) {
            const int16_t y_q10     = gyro_tcn_head_q10(&ctx->tcn, ctx->pipe_h);
            const int32_t bias_mdph = gyro_tcn_q10_to_mdph(y_q10);
            const double  bias_dph  = (double)y_q10 * ((double)GYRO_TCN_BIAS_SCALE_DPH / (double)GYRO_TCN_ACT_SCALE);

            ctx->last_y_q10     = y_q10;
            ctx->last_bias_mdph = bias_mdph;
            ctx->last_bias_dph  = bias_dph;
            ctx->last_temp_c    = ctx->pipe_temp_c;
            ctx->tcn_step_count++;
            ctx->pipe_stage     = 0U;
            stepped             = true;
        } else {
            ctx->pipe_stage = (uint8_t)(b + 1);
        }
    }

    if (out) {
        out->y_q10          = ctx->last_y_q10;
        out->bias_comp_mdph = ctx->last_bias_mdph;
        out->bias_comp_dph  = ctx->last_bias_dph;
        out->omega_comp_dps = omega_raw_dps - (ctx->last_bias_dph / 3600.0);
        out->tcn_stepped    = stepped;
        out->enabled        = true;
    }
}

void drg_tcn_comp_get_status(
    const drg_tcn_comp_ctx_t *ctx,
    drg_tcn_comp_status_t *status
) {
    if (!ctx || !status) return;
    status->enabled         = ctx->enabled;
    status->initialized     = ctx->initialized;
    status->tick_1khz_count = ctx->tick_1khz_count;
    status->tcn_step_count  = ctx->tcn_step_count;
    status->decim_ratio     = ctx->decim_ratio;
    status->last_y_q10      = ctx->last_y_q10;
    status->bias_comp_mdph  = ctx->last_bias_mdph;
    status->bias_comp_dph   = ctx->last_bias_dph;
    status->last_temp_c     = ctx->last_temp_c;
    memcpy(status->last_x_q10, ctx->last_x_q10, sizeof(status->last_x_q10));
}
