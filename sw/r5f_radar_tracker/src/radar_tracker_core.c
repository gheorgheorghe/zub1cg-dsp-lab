/*
 * ZUBoard 1CG Stage 2 Radar — Pure ISO C99 Multi-Target Radar Tracker Core
 * with Zero-Float INT8 3D Split-KalmanNet Adaptive Gain (`zu1cg_split_kalmannet`).
 *
 * Portable across:
 *   - Bare-metal AMD Zynq UltraScale+ Cortex-R5F (`armr5-none-eabi-gcc`)
 *   - Linux host GCC unit testing (`gcc -std=c99 -Wall -Wextra -Werror -O2`)
 *
 * Zero heap allocation, zero libm dependency, zero Xilinx BSP dependency.
 */

#include "radar_tracker_core.h"

#include <string.h>

/* ============================================================================
 * 1. Deterministic Zero-libm Math Helpers (Single-Precision IEEE-754)
 * ============================================================================ */

static const float RT_LN2      = 0.6931471805599453f;
static const float RT_INV_LN10 = 0.4342944819032518f;
static const float RT_SQRT2    = 1.4142135623730951f;

/* Split-KalmanNet trained normalization constants (matches 01_kalmannet_radar_tracker.py) */
static const float KNET_SIGMA_R_M     = 4.0f;
static const float KNET_SIGMA_RD_MPS  = 1.0f;
static const float KNET_STATE_SCALE   = 20.0f;
static const float KNET_RANGE_SCALE_M = 2500.0f;
static const float KNET_SPEED_SCALE   = 150.0f;
static const float KNET_K_INV_SCALE   = 1.0f / (float)SPLIT_KNET_K_SCALE;

static inline float rt_fabsf(float x) {
    return (x < 0.0f) ? -x : x;
}

static inline float rt_clampf(float x, float lo, float hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

float radar_fast_sqrtf(float x) {
    if (x <= 0.0f) {
        return 0.0f;
    }
    uint32_t bits = 0U;
    memcpy(&bits, &x, sizeof(bits));
    /* IEEE-754 initial guess: halve biased exponent */
    uint32_t exp_biased = (bits >> 23) & 0xFFU;
    uint32_t half_exp   = (exp_biased + 127U) >> 1;
    uint32_t guess_bits = (half_exp << 23) | ((bits & 0x007FFFFFU) >> 1);
    float y = 1.0f;
    memcpy(&y, &guess_bits, sizeof(y));
    if (y <= 0.0f) {
        y = 1.0f;
    }
    /* 4 Newton-Raphson iterations exceed full 24-bit float32 precision */
    for (int i = 0; i < 4; ++i) {
        y = 0.5f * (y + x / y);
    }
    return y;
}

float radar_fast_logf(float x) {
    if (x <= 0.0f) {
        return -1.0e9f;
    }
    uint32_t bits = 0U;
    memcpy(&bits, &x, sizeof(bits));
    int32_t e = (int32_t)((bits >> 23) & 0xFFU) - 127;
    bits = (bits & 0x007FFFFFU) | (127U << 23);
    float m = 1.0f;
    memcpy(&m, &bits, sizeof(m));
    if (m > RT_SQRT2) {
        m *= 0.5f;
        e += 1;
    }
    float z  = (m - 1.0f) / (m + 1.0f);
    float z2 = z * z;
    float poly = 1.0f
        + z2 * ((1.0f / 3.0f)
        + z2 * ((1.0f / 5.0f)
        + z2 * ((1.0f / 7.0f)
        + z2 * (1.0f / 9.0f))));
    return (float)e * RT_LN2 + 2.0f * z * poly;
}

float radar_fast_log1pf(float x) {
    if (x <= 0.0f) {
        return 0.0f;
    }
    if (x < (RT_SQRT2 - 1.0f)) {
        float z  = x / (2.0f + x);
        float z2 = z * z;
        float poly = 1.0f
            + z2 * ((1.0f / 3.0f)
            + z2 * ((1.0f / 5.0f)
            + z2 * ((1.0f / 7.0f)
            + z2 * (1.0f / 9.0f))));
        return 2.0f * z * poly;
    }
    return radar_fast_logf(1.0f + x);
}

float radar_fast_asinhf(float x) {
    float ax    = rt_fabsf(x);
    float denom = 1.0f + radar_fast_sqrtf(1.0f + ax * ax);
    float res   = radar_fast_log1pf(ax + (ax * ax) / denom);
    return (x < 0.0f) ? -res : res;
}

/* Zero-libm IEEE-754 expf(x) (< 1e-5 relative error for x in [-30, 30]) */
float radar_fast_expf(float x) {
    if (x <= -30.0f) return 9.357623e-14f;
    if (x >= 30.0f)  return 1.068647e13f;
    float kf = x * 1.4426950408889634f; /* x / ln(2) */
    int32_t k = (kf >= 0.0f) ? (int32_t)(kf + 0.5f) : (int32_t)(kf - 0.5f);
    float r = x - (float)k * RT_LN2;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.04166667f + r * 0.00833333f))));
    uint32_t exp_bits = (uint32_t)(k + 127) << 23;
    float pow2k = 1.0f;
    memcpy(&pow2k, &exp_bits, sizeof(pow2k));
    return p * pow2k;
}

/* ============================================================================
 * 1B. Bare-Metal Pure C99 2-Model Interacting Multiple Model (IMM-CV/CA)
 *     Mode 0: CV (sigma_a = 4.0 m/s^2) | Mode 1: CA (sigma_j = 150.0 m/s^3)
 * ============================================================================ */

void radar_imm_init(radar_imm_state_t *imm, float r0, float v0, float r_var, float v_var) {
    if (!imm) return;
    memset(imm, 0, sizeof(*imm));
    imm->mu[0] = 0.5f;
    imm->mu[1] = 0.5f;
    for (int m = 0; m < 2; ++m) {
        imm->x[m][0] = r0;
        imm->x[m][1] = v0;
        imm->x[m][2] = 0.0f;
        imm->P[m][0] = 2.0f * r_var; /* p00 */
        imm->P[m][3] = 2.0f * v_var; /* p11 */
    }
    imm->P[0][5] = 1.0f;   /* CV mode accel variance */
    imm->P[1][5] = 900.0f; /* CA mode accel variance */
    imm->r_comb  = r0;
    imm->v_comb  = v0;
}

void radar_imm_step(
    radar_imm_state_t *imm,
    float dt_s,
    bool has_meas,
    float meas_r,
    float meas_v,
    float r_var,
    float v_var,
    float r_unamb,
    float v_max
) {
    if (!imm) return;
    static const float PI[2][2] = { { 0.90f, 0.10f }, { 0.12f, 0.88f } };

    /* 1. Mixing probabilities & moment-matched initial conditions */
    float c_bar[2];
    c_bar[0] = PI[0][0] * imm->mu[0] + PI[1][0] * imm->mu[1];
    c_bar[1] = PI[0][1] * imm->mu[0] + PI[1][1] * imm->mu[1];
    if (c_bar[0] < 1.0e-12f) c_bar[0] = 1.0e-12f;
    if (c_bar[1] < 1.0e-12f) c_bar[1] = 1.0e-12f;

    float x0[2][3];
    float P0[2][6];
    for (int j = 0; j < 2; ++j) {
        float w0 = (PI[0][j] * imm->mu[0]) / c_bar[j];
        float w1 = (PI[1][j] * imm->mu[1]) / c_bar[j];
        x0[j][0] = w0 * imm->x[0][0] + w1 * imm->x[1][0];
        x0[j][1] = w0 * imm->x[0][1] + w1 * imm->x[1][1];
        x0[j][2] = w0 * imm->x[0][2] + w1 * imm->x[1][2];

        float d00 = imm->x[0][0] - x0[j][0], d01 = imm->x[0][1] - x0[j][1], d02 = imm->x[0][2] - x0[j][2];
        float d10 = imm->x[1][0] - x0[j][0], d11 = imm->x[1][1] - x0[j][1], d12 = imm->x[1][2] - x0[j][2];

        P0[j][0] = w0 * (imm->P[0][0] + d00 * d00) + w1 * (imm->P[1][0] + d10 * d10);
        P0[j][1] = w0 * (imm->P[0][1] + d00 * d01) + w1 * (imm->P[1][1] + d10 * d11);
        P0[j][2] = w0 * (imm->P[0][2] + d00 * d02) + w1 * (imm->P[1][2] + d10 * d12);
        P0[j][3] = w0 * (imm->P[0][3] + d01 * d01) + w1 * (imm->P[1][3] + d11 * d11);
        P0[j][4] = w0 * (imm->P[0][4] + d01 * d02) + w1 * (imm->P[1][4] + d11 * d12);
        P0[j][5] = w0 * (imm->P[0][5] + d02 * d02) + w1 * (imm->P[1][5] + d12 * d12);
    }

    /* 2. Mode-matched 3x3 predict + 2x2 measurement update */
    float dt = dt_s;
    float dt2 = dt * dt;
    float dt3 = dt2 * dt;
    float dt4 = dt2 * dt2;
    float half_dt2 = 0.5f * dt2;
    float lik[2] = { 1.0f, 1.0f };

    for (int j = 0; j < 2; ++j) {
        float p00 = P0[j][0], p01 = P0[j][1], p02 = P0[j][2];
        float p11 = P0[j][3], p12 = P0[j][4], p22 = P0[j][5];
        float xp0, xp1, xp2;
        float pp00, pp01, pp02, pp11, pp12, pp22;

        if (j == 0) {
            /* Mode 0: CV (F=[[1,dt,0],[0,1,0],[0,0,0.1]], sigma_a=4.0 m/s^2) */
            const float sa2 = 16.0f;
            xp0 = x0[0][0] + dt * x0[0][1];
            xp1 = x0[0][1];
            xp2 = 0.1f * x0[0][2];

            pp00 = p00 + 2.0f * dt * p01 + dt2 * p11 + 0.25f * dt4 * sa2;
            pp01 = p01 + dt * p11 + 0.50f * dt3 * sa2;
            pp02 = 0.1f * (p02 + dt * p12);
            pp11 = p11 + dt2 * sa2;
            pp12 = 0.1f * p12;
            pp22 = 0.01f * p22 + 1.0f;
        } else {
            /* Mode 1: CA (F=[[1,dt,0.5*dt^2],[0,1,dt],[0,0,1]], sigma_j=150.0 m/s^3) */
            const float sj2 = 22500.0f;
            float g0 = dt3 * (1.0f / 6.0f);
            float g1 = half_dt2;
            float g2 = dt;

            xp0 = x0[1][0] + dt * x0[1][1] + half_dt2 * x0[1][2];
            xp1 = x0[1][1] + dt * x0[1][2];
            xp2 = x0[1][2];

            /* FP = F * P0 */
            float f00 = p00 + dt * p01 + half_dt2 * p02;
            float f01 = p01 + dt * p11 + half_dt2 * p12;
            float f02 = p02 + dt * p12 + half_dt2 * p22;
            float f11 = p11 + dt * p12;
            float f12 = p12 + dt * p22;

            /* P_pred = FP * F^T + sj2 * g * g^T + diag(1e-3, 1e-3, 2.0) */
            pp00 = f00 + dt * f01 + half_dt2 * f02 + sj2 * g0 * g0 + 1.0e-3f;
            pp01 = f01 + dt * f02                  + sj2 * g0 * g1;
            pp02 = f02                             + sj2 * g0 * g2;
            pp11 = f11 + dt * f12                  + sj2 * g1 * g1 + 1.0e-3f;
            pp12 = f12                             + sj2 * g1 * g2;
            pp22 = p22                             + sj2 * g2 * g2 + 2.0f;
        }

        if (has_meas) {
            float y0 = meas_r - xp0;
            float y1 = meas_v - xp1;
            float s00 = pp00 + r_var;
            float s01 = pp01;
            float s11 = pp11 + v_var;
            float det = s00 * s11 - s01 * s01;
            if (det < 1.0e-6f) det = 1.0e-6f;
            float inv_det = 1.0f / det;
            float si00 =  s11 * inv_det;
            float si01 = -s01 * inv_det;
            float si11 =  s00 * inv_det;

            /* K = P_pred * H^T * S^{-1} (3x2) */
            float k00 = pp00 * si00 + pp01 * si01;
            float k01 = pp00 * si01 + pp01 * si11;
            float k10 = pp01 * si00 + pp11 * si01;
            float k11 = pp01 * si01 + pp11 * si11;
            float k20 = pp02 * si00 + pp12 * si01;
            float k21 = pp02 * si01 + pp12 * si11;

            imm->x[j][0] = rt_clampf(xp0 + k00 * y0 + k01 * y1, 0.0f, r_unamb);
            imm->x[j][1] = rt_clampf(xp1 + k10 * y0 + k11 * y1, -v_max, v_max);
            imm->x[j][2] = rt_clampf(xp2 + k20 * y0 + k21 * y1, -250.0f, 250.0f);

            /* P_upd = (I - K*H) * P_pred (symmetrized, positive-definite floor) */
            float u00 = (1.0f - k00) * pp00 - k01 * pp01;
            float u01 = (1.0f - k00) * pp01 - k01 * pp11;
            float u02 = (1.0f - k00) * pp02 - k01 * pp12;
            float u10 = -k10 * pp00 + (1.0f - k11) * pp01;
            float u11 = -k10 * pp01 + (1.0f - k11) * pp11;
            float u12 = -k10 * pp02 + (1.0f - k11) * pp12;
            float u20 = -k20 * pp00 - k21 * pp01 + pp02;
            float u21 = -k20 * pp01 - k21 * pp11 + pp12;
            float u22 = -k20 * pp02 - k21 * pp12 + pp22;

            imm->P[j][0] = (u00 > 1.0f)  ? u00 : 1.0f;
            imm->P[j][1] = 0.5f * (u01 + u10);
            imm->P[j][2] = 0.5f * (u02 + u20);
            imm->P[j][3] = (u11 > 0.25f) ? u11 : 0.25f;
            imm->P[j][4] = 0.5f * (u12 + u21);
            imm->P[j][5] = (u22 > 0.25f) ? u22 : 0.25f;

            float d2 = y0 * (si00 * y0 + si01 * y1) + y1 * (si01 * y0 + si11 * y1);
            if (d2 < 0.0f)  d2 = 0.0f;
            if (d2 > 50.0f) d2 = 50.0f;
            lik[j] = radar_fast_expf(-0.5f * d2) / (6.2831853f * radar_fast_sqrtf(det));
            if (lik[j] < 1.0e-30f) lik[j] = 1.0e-30f;
        } else {
            imm->x[j][0] = rt_clampf(xp0, 0.0f, r_unamb);
            imm->x[j][1] = rt_clampf(xp1, -v_max, v_max);
            imm->x[j][2] = xp2;
            imm->P[j][0] = pp00; imm->P[j][1] = pp01; imm->P[j][2] = pp02;
            imm->P[j][3] = pp11; imm->P[j][4] = pp12; imm->P[j][5] = pp22;
        }
    }

    /* 3. Mode probability update & combined state output */
    float m0 = c_bar[0] * lik[0];
    float m1 = c_bar[1] * lik[1];
    float msum = m0 + m1;
    if (msum < 1.0e-30f) {
        imm->mu[0] = 0.5f;
        imm->mu[1] = 0.5f;
    } else {
        imm->mu[0] = m0 / msum;
        imm->mu[1] = m1 / msum;
    }
    imm->r_comb = imm->mu[0] * imm->x[0][0] + imm->mu[1] * imm->x[1][0];
    imm->v_comb = imm->mu[0] * imm->x[0][1] + imm->mu[1] * imm->x[1][1];
}

static inline int16_t rt_quantize_q10_i16(float val) {
    float scaled = val * (float)SPLIT_KNET_ACT_SCALE;
    if (scaled >= 32767.0f)  return 32767;
    if (scaled <= -32768.0f) return -32768;
    int32_t q = (scaled >= 0.0f) ? (int32_t)(scaled + 0.5f) : -(int32_t)(-scaled + 0.5f);
    if (q > 32767)  return 32767;
    if (q < -32768) return -32768;
    return (int16_t)q;
}

static inline int32_t rt_quantize_q10_i32(float val) {
    float scaled = val * 1024.0f;
    if (scaled >= 2147483000.0f)  return 2147483000;
    if (scaled <= -2147483000.0f) return -2147483000;
    return (scaled >= 0.0f) ? (int32_t)(scaled + 0.5f) : -(int32_t)(-scaled + 0.5f);
}

static inline uint8_t rt_popcount_u8(uint8_t x) {
    uint8_t c = 0U;
    while (x != 0U) {
        c = (uint8_t)(c + (x & 1U));
        x >>= 1;
    }
    return c;
}

static inline void rt_get_physics(
    const radar_tracker_cfg_t *cfg,
    float *r_unamb_out,
    float *v_span_out,
    float *v_max_out
) {
    float f0  = (cfg->f0_hz  > 1.0e6f) ? cfg->f0_hz  : RADAR_DEFAULT_F0_HZ;
    float prf = (cfg->prf_hz > 1.0f)   ? cfg->prf_hz : RADAR_DEFAULT_PRF_HZ;
    float r_unamb = RADAR_C_LIGHT_MPS / (2.0f * prf);
    float lambda  = RADAR_C_LIGHT_MPS / f0;
    float v_span  = lambda * prf * 0.5f;
    *r_unamb_out = r_unamb;
    *v_span_out  = v_span;
    *v_max_out   = v_span * 0.5f;
}

/* ============================================================================
 * 2. Configuration, Initialization & CFAR Decoding
 * ============================================================================ */

void radar_tracker_default_cfg(radar_tracker_cfg_t *cfg) {
    if (!cfg) return;
    cfg->n_range        = (uint16_t)RADAR_DEFAULT_N_RANGE;
    cfg->m_pulses       = (uint16_t)RADAR_DEFAULT_M_PULSES;
    cfg->f0_hz          = RADAR_DEFAULT_F0_HZ;
    cfg->prf_hz         = RADAR_DEFAULT_PRF_HZ;
    cfg->m_confirm      = 2U;
    cfg->n_confirm      = 3U;
    cfg->max_coast      = 5U;
    cfg->gate_chi2      = 25.0f;
    cfg->sigma_a_mps2   = 12.0f;
    cfg->cluster_radius = 1U;
    cfg->mti_notch_mps  = RADAR_DEFAULT_MTI_NOTCH_MPS;
}

void radar_tracker_init(radar_tracker_ctx_t *ctx, const radar_tracker_cfg_t *cfg) {
    if (!ctx) return;
    memset(ctx, 0, sizeof(*ctx));
    if (cfg) {
        ctx->cfg = *cfg;
    } else {
        radar_tracker_default_cfg(&ctx->cfg);
    }
    if (ctx->cfg.n_range == 0U)  ctx->cfg.n_range  = (uint16_t)RADAR_DEFAULT_N_RANGE;
    if (ctx->cfg.m_pulses == 0U) ctx->cfg.m_pulses = (uint16_t)RADAR_DEFAULT_M_PULSES;
    if (ctx->cfg.f0_hz <= 0.0f)  ctx->cfg.f0_hz    = RADAR_DEFAULT_F0_HZ;
    if (ctx->cfg.prf_hz <= 0.0f) ctx->cfg.prf_hz   = RADAR_DEFAULT_PRF_HZ;
    if (ctx->cfg.n_confirm == 0U || ctx->cfg.n_confirm > 8U) {
        ctx->cfg.n_confirm = 3U;
    }
    if (ctx->cfg.m_confirm == 0U || ctx->cfg.m_confirm > ctx->cfg.n_confirm) {
        ctx->cfg.m_confirm = 2U;
    }
    if (ctx->cfg.gate_chi2 <= 0.0f) {
        ctx->cfg.gate_chi2 = 25.0f;
    }
    if (ctx->cfg.mti_notch_mps < 0.0f) {
        ctx->cfg.mti_notch_mps = 0.0f;
    }
    ctx->next_track_id = 1U;
}

void radar_tracker_set_profiler(radar_tracker_ctx_t *ctx, radar_tick_fn_t fn, uint32_t ticks_per_sec) {
    if (!ctx) return;
    ctx->tick_fn       = fn;
    ctx->ticks_per_sec = (ticks_per_sec > 0U) ? ticks_per_sec : 100000000U;
}

void radar_tracker_set_mti_notch(radar_tracker_ctx_t *ctx, float mps) {
    if (!ctx) return;
    ctx->cfg.mti_notch_mps = (mps > 0.0f) ? mps : 0.0f;
}

uint32_t radar_tracker_clutter_notched_count(const radar_tracker_ctx_t *ctx) {
    return ctx ? ctx->clutter_notched_count : 0U;
}

void radar_decode_fifo_entry(uint32_t meta, uint32_t pow, uint32_t noise, radar_raw_det_t *out) {
    if (!out) return;
    out->range_bin   = (uint16_t)(meta & 0x0FFFU);
    out->doppler_bin = (uint16_t)((meta >> 12) & 0x0FFFU);
    out->cpi_id      = (uint8_t)((meta >> 24) & 0xFFU);
    out->cut_power   = pow;
    out->noise_est   = noise;
}

void radar_bin_to_phys(
    const radar_tracker_cfg_t *cfg,
    float range_bin,
    float doppler_bin,
    float *range_m_out,
    float *vel_mps_out
) {
    radar_tracker_cfg_t def;
    if (!cfg) {
        radar_tracker_default_cfg(&def);
        cfg = &def;
    }
    float r_unamb = 0.0f, v_span = 0.0f, v_max = 0.0f;
    rt_get_physics(cfg, &r_unamb, &v_span, &v_max);

    float nf = (cfg->n_range  > 0U) ? (float)cfg->n_range  : (float)RADAR_DEFAULT_N_RANGE;
    float mf = (cfg->m_pulses > 0U) ? (float)cfg->m_pulses : (float)RADAR_DEFAULT_M_PULSES;

    /* Wrap continuous bin indices cleanly into [0, N) and [0, M) */
    while (range_bin < 0.0f) range_bin += nf;
    while (range_bin >= nf)  range_bin -= nf;

    while (doppler_bin < 0.0f) doppler_bin += mf;
    while (doppler_bin >= mf)  doppler_bin -= mf;

    float d_signed = (doppler_bin >= 0.5f * mf) ? (doppler_bin - mf) : doppler_bin;

    if (range_m_out) {
        *range_m_out = (range_bin / nf) * r_unamb;
    }
    if (vel_mps_out) {
        /* Radial velocity v_r = dR/dt = -f_d * lambda / 2 */
        *vel_mps_out = -(d_signed / mf) * v_span;
    }
}

/* ============================================================================
 * 3. Peak-Seeded Adjacent-Hit Clustering (Zero Heap)
 * ============================================================================ */

static inline int32_t circ_diff_i32(int32_t a, int32_t b, int32_t mod) {
    int32_t d = a - b;
    int32_t half = mod >> 1;
    if (d > half)  d -= mod;
    if (d < -half) d += mod;
    return d;
}

uint32_t radar_cluster_detections(
    const radar_tracker_cfg_t *cfg,
    const radar_raw_det_t *raw_dets,
    uint32_t n_raw,
    radar_meas_t *out_meas,
    uint32_t max_out
) {
    if (!cfg || !raw_dets || !out_meas || n_raw == 0U || max_out == 0U) {
        return 0U;
    }
    if (n_raw > RADAR_MAX_RAW_DETS) {
        n_raw = RADAR_MAX_RAW_DETS;
    }

    uint8_t used[RADAR_MAX_RAW_DETS];
    memset(used, 0, n_raw);

    int32_t n_range  = (cfg->n_range  > 0U) ? (int32_t)cfg->n_range  : (int32_t)RADAR_DEFAULT_N_RANGE;
    int32_t m_pulses = (cfg->m_pulses > 0U) ? (int32_t)cfg->m_pulses : (int32_t)RADAR_DEFAULT_M_PULSES;
    int32_t radius   = (int32_t)cfg->cluster_radius;

    uint32_t n_out = 0U;
    while (n_out < max_out) {
        /* Pick strongest remaining unclustered raw hit as cluster peak */
        int32_t seed = -1;
        uint32_t best_pow = 0U;
        for (uint32_t i = 0U; i < n_raw; ++i) {
            if (!used[i]) {
                if (seed < 0 || raw_dets[i].cut_power > best_pow) {
                    seed = (int32_t)i;
                    best_pow = raw_dets[i].cut_power;
                }
            }
        }
        if (seed < 0) {
            break;
        }

        used[seed] = 1U;
        int32_t r0 = (int32_t)(raw_dets[seed].range_bin % (uint16_t)n_range);
        int32_t d0 = (int32_t)(raw_dets[seed].doppler_bin % (uint16_t)m_pulses);

        float w_sum  = (raw_dets[seed].cut_power > 0U) ? (float)raw_dets[seed].cut_power : 1.0f;
        float dr_sum = 0.0f;
        float dd_sum = 0.0f;

        if (radius > 0) {
            for (uint32_t j = 0U; j < n_raw; ++j) {
                if (used[j]) continue;
                int32_t rj = (int32_t)(raw_dets[j].range_bin % (uint16_t)n_range);
                int32_t dj = (int32_t)(raw_dets[j].doppler_bin % (uint16_t)m_pulses);
                int32_t dr = rj - r0;
                int32_t dd = circ_diff_i32(dj, d0, m_pulses);
                int32_t adr = (dr < 0) ? -dr : dr;
                int32_t add = (dd < 0) ? -dd : dd;
                if (adr <= radius && add <= radius) {
                    used[j] = 1U;
                    float wj = (raw_dets[j].cut_power > 0U) ? (float)raw_dets[j].cut_power : 1.0f;
                    w_sum  += wj;
                    dr_sum += wj * (float)dr;
                    dd_sum += wj * (float)dd;
                }
            }
        }

        float r_cent = (float)r0 + dr_sum / w_sum;
        float d_cent = (float)d0 + dd_sum / w_sum;

        radar_meas_t *m = &out_meas[n_out];
        radar_bin_to_phys(cfg, r_cent, d_cent, &m->range_m, &m->vel_mps);

        float p_num = (raw_dets[seed].cut_power > 0U) ? (float)raw_dets[seed].cut_power : 1.0f;
        float p_den = (raw_dets[seed].noise_est > 0U) ? (float)raw_dets[seed].noise_est : 1.0f;
        m->snr_db           = 10.0f * radar_fast_logf(p_num / p_den) * RT_INV_LN10;
        m->peak_range_bin   = (uint16_t)r0;
        m->peak_doppler_bin = (uint16_t)d0;
        m->peak_power       = raw_dets[seed].cut_power;
        m->noise_est        = raw_dets[seed].noise_est;
        n_out++;
    }

    return n_out;
}

/* ============================================================================
 * 4. Exact Rectangular Kuhn-Munkres GNN Solver (n <= 8, m <= 32, Zero Heap)
 * ============================================================================ */

#define GNN_INF_COST  1.0e9f
#define GNN_MAX_ROWS  RADAR_MAX_TRACKS
#define GNN_MAX_COLS  RADAR_MAX_CLUST_DETS

static void solve_hungarian_rect(
    int n_rows,
    int n_cols,
    const float cost_mat[GNN_MAX_ROWS][GNN_MAX_COLS],
    int transposed,
    float gate_max,
    int row_to_col[GNN_MAX_COLS]
) {
    float   u[GNN_MAX_COLS + 1];
    float   v[GNN_MAX_COLS + 1];
    float   minv[GNN_MAX_COLS + 1];
    int     p[GNN_MAX_COLS + 1];
    int     way[GNN_MAX_COLS + 1];
    uint8_t used[GNN_MAX_COLS + 1];

    for (int i = 0; i <= n_rows; ++i) u[i] = 0.0f;
    for (int j = 0; j <= n_cols; ++j) {
        v[j]   = 0.0f;
        p[j]   = 0;
        way[j] = 0;
    }

    for (int i = 1; i <= n_rows; ++i) {
        p[0] = i;
        int j0 = 0;
        for (int j = 0; j <= n_cols; ++j) {
            minv[j] = 1.0e30f;
            used[j] = 0U;
        }
        do {
            used[j0] = 1U;
            int i0 = p[j0];
            float delta = 1.0e30f;
            int j1 = 0;
            for (int j = 1; j <= n_cols; ++j) {
                if (!used[j]) {
                    float cij = transposed ? cost_mat[j - 1][i0 - 1] : cost_mat[i0 - 1][j - 1];
                    float cur = cij - u[i0] - v[j];
                    if (cur < minv[j]) {
                        minv[j] = cur;
                        way[j]  = j0;
                    }
                    if (minv[j] < delta) {
                        delta = minv[j];
                        j1    = j;
                    }
                }
            }
            for (int j = 0; j <= n_cols; ++j) {
                if (used[j]) {
                    u[p[j]] += delta;
                    v[j]    -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
        } while (p[j0] != 0);

        do {
            int j1 = way[j0];
            p[j0] = p[j1];
            j0    = j1;
        } while (j0 != 0);
    }

    for (int i = 0; i < n_rows; ++i) {
        row_to_col[i] = -1;
    }
    for (int j = 1; j <= n_cols; ++j) {
        if (p[j] > 0 && p[j] <= n_rows) {
            int r = p[j] - 1;
            int c = j - 1;
            float cij = transposed ? cost_mat[c][r] : cost_mat[r][c];
            if (cij <= gate_max) {
                row_to_col[r] = c;
            }
        }
    }
}

typedef struct {
    float ref_r_pred;
    float ref_v_pred;
    float knet_r_pred;
    float knet_v_pred;
    float p00_pred;
    float p01_pred;
    float p11_pred;
    float s00;
    float s01;
    float s11;
    float s_det;
} track_pred_t;

static void associate_subset_gnn(
    const radar_tracker_ctx_t *ctx,
    const track_pred_t preds[RADAR_MAX_TRACKS],
    const int trk_idx[RADAR_MAX_TRACKS],
    int n_t,
    const radar_meas_t *meas,
    uint32_t n_meas,
    uint8_t meas_used[RADAR_MAX_CLUST_DETS],
    int matched_meas[RADAR_MAX_TRACKS],
    float matched_d2[RADAR_MAX_TRACKS]
) {
    if (n_t <= 0 || n_meas == 0U) {
        return;
    }

    int free_m[RADAR_MAX_CLUST_DETS];
    int n_m = 0;
    for (uint32_t j = 0U; j < n_meas; ++j) {
        if (!meas_used[j]) {
            free_m[n_m++] = (int)j;
        }
    }
    if (n_m == 0) {
        return;
    }

    const float gate_chi2 = ctx->cfg.gate_chi2;
    float cost_mat[GNN_MAX_ROWS][GNN_MAX_COLS];

    for (int i = 0; i < n_t; ++i) {
        int s = trk_idx[i];
        const track_pred_t *pr = &preds[s];
        float inv_det = 1.0f / ((pr->s_det > 1.0e-6f) ? pr->s_det : 1.0e-6f);

        for (int j = 0; j < n_m; ++j) {
            const radar_meas_t *m = &meas[free_m[j]];
            float dr = m->range_m - pr->knet_r_pred;
            float dv = m->vel_mps - pr->knet_v_pred;
            float d2 = (pr->s11 * dr * dr - 2.0f * pr->s01 * dr * dv + pr->s00 * dv * dv) * inv_det;
            if (d2 < 0.0f) d2 = 0.0f;
            cost_mat[i][j] = (d2 <= gate_chi2) ? d2 : GNN_INF_COST;
        }
    }

    int assign[GNN_MAX_COLS];
    if (n_t <= n_m) {
        solve_hungarian_rect(n_t, n_m, cost_mat, 0, gate_chi2, assign);
        for (int i = 0; i < n_t; ++i) {
            if (assign[i] >= 0) {
                int s = trk_idx[i];
                int m_i = free_m[assign[i]];
                matched_meas[s] = m_i;
                matched_d2[s]   = cost_mat[i][assign[i]];
                meas_used[m_i]  = 1U;
            }
        }
    } else {
        solve_hungarian_rect(n_m, n_t, cost_mat, 1, gate_chi2, assign);
        for (int j = 0; j < n_m; ++j) {
            if (assign[j] >= 0) {
                int i = assign[j];
                int s = trk_idx[i];
                int m_i = free_m[j];
                matched_meas[s] = m_i;
                matched_d2[s]   = cost_mat[i][j];
                meas_used[m_i]  = 1U;
            }
        }
    }
}

/* ============================================================================
 * 5. Per-Track Update: Zero-Float INT8 Split-KalmanNet + Classical CV-KF Ref
 * ============================================================================ */

static void update_track_both_filters(
    radar_tracker_ctx_t *ctx,
    radar_track_internal_t *trk,
    const track_pred_t *pr,
    const radar_meas_t *m,
    float d2_maha,
    float dt_s,
    float r_var,
    float v_var,
    float r_unamb,
    float v_max
) {
    /* --------------------------------------------------------------------
     * A. Classical 2-state Constant-Velocity Kalman Filter Reference
     * -------------------------------------------------------------------- */
    uint32_t t_cv0 = ctx->tick_fn ? ctx->tick_fn() : 0U;
    float dr_ref  = m->range_m - pr->ref_r_pred;
    float dv_ref  = m->vel_mps - pr->ref_v_pred;
    float inv_det = 1.0f / ((pr->s_det > 1.0e-6f) ? pr->s_det : 1.0e-6f);

    /* K_ref = P_pred * S^{-1} */
    float k00 = (pr->p00_pred * pr->s11 - pr->p01_pred * pr->s01) * inv_det;
    float k01 = (pr->p01_pred * pr->s00 - pr->p00_pred * pr->s01) * inv_det;
    float k10 = (pr->p01_pred * pr->s11 - pr->p11_pred * pr->s01) * inv_det;
    float k11 = (pr->p11_pred * pr->s00 - pr->p01_pred * pr->s01) * inv_det;

    trk->ref_r = rt_clampf(pr->ref_r_pred + k00 * dr_ref + k01 * dv_ref, 0.0f, r_unamb);
    trk->ref_v = rt_clampf(pr->ref_v_pred + k10 * dr_ref + k11 * dv_ref, -v_max, v_max);

    /* P_upd = (I - K_ref) * P_pred (symmetrized & floored positive-definite) */
    float np00 = (1.0f - k00) * pr->p00_pred - k01 * pr->p01_pred;
    float np01 = (1.0f - k00) * pr->p01_pred - k01 * pr->p11_pred;
    float np10 = -k10 * pr->p00_pred + (1.0f - k11) * pr->p01_pred;
    float np11 = -k10 * pr->p01_pred + (1.0f - k11) * pr->p11_pred;

    trk->p00 = (np00 > 1.0f)   ? np00 : 1.0f;
    trk->p11 = (np11 > 0.25f)  ? np11 : 0.25f;
    trk->p01 = 0.5f * (np01 + np10);
    if (ctx->tick_fn) {
        ctx->last_cv_ticks = ctx->tick_fn() - t_cv0;
    }

    /* --------------------------------------------------------------------
     * A2. Bare-Metal Pure C99 2-Model IMM-CV/CA Adaptive Reference
     * -------------------------------------------------------------------- */
    uint32_t t_imm0 = ctx->tick_fn ? ctx->tick_fn() : 0U;
    radar_imm_step(&trk->imm, dt_s, true, m->range_m, m->vel_mps, r_var, v_var, r_unamb, v_max);
    if (ctx->tick_fn) {
        ctx->last_imm_ticks = ctx->tick_fn() - t_imm0;
    }
    ctx->imm_calls++;

    /* --------------------------------------------------------------------
     * B. Zero-Float INT8 / Q6.10 3D Split-KalmanNet Neural Gain Core
     *    Boresight LOS frame (az = 0, el = 0):
     *      x_los = [r, v_r, 0, 0, 0, 0],  y = [r_meas, 0, 0, v_meas]
     * -------------------------------------------------------------------- */
    float r_pred_safe = (pr->knet_r_pred < 50.0f) ? 50.0f : pr->knet_r_pred;
    float dy_r = m->range_m - pr->knet_r_pred;
    float dy_v = m->vel_mps - pr->knet_v_pred;

    float dy_norm_r = dy_r / KNET_SIGMA_R_M;
    float dy_norm_v = dy_v / KNET_SIGMA_RD_MPS;
    float maha_knet = radar_fast_sqrtf(dy_norm_r * dy_norm_r + dy_norm_v * dy_norm_v);

    int16_t f_innov_q10[SPLIT_KNET_INNOV_IN];
    f_innov_q10[0]  = rt_quantize_q10_i16(radar_fast_asinhf(dy_norm_r * 0.5f));
    f_innov_q10[1]  = 0;
    f_innov_q10[2]  = 0;
    f_innov_q10[3]  = rt_quantize_q10_i16(radar_fast_asinhf(dy_norm_v * 0.5f));
    f_innov_q10[4]  = rt_quantize_q10_i16(rt_clampf(dy_norm_r, -10.0f, 10.0f) * 0.1f);
    f_innov_q10[5]  = 0;
    f_innov_q10[6]  = 0;
    f_innov_q10[7]  = rt_quantize_q10_i16(rt_clampf(dy_norm_v, -10.0f, 10.0f) * 0.1f);
    f_innov_q10[8]  = rt_quantize_q10_i16(radar_fast_log1pf(rt_fabsf(dy_norm_r)));
    f_innov_q10[9]  = 0;
    f_innov_q10[10] = 0;
    f_innov_q10[11] = rt_quantize_q10_i16(radar_fast_log1pf(rt_fabsf(dy_norm_v)));
    f_innov_q10[12] = rt_quantize_q10_i16(radar_fast_log1pf(maha_knet));
    f_innov_q10[13] = rt_quantize_q10_i16(r_pred_safe / KNET_RANGE_SCALE_M);

    float dx_evol_r = trk->knet_r - trk->knet_r_prev;
    float dx_evol_v = trk->knet_v - trk->knet_v_prev;
    float speed_abs = radar_fast_sqrtf(trk->knet_v * trk->knet_v + 1.0e-6f);

    int16_t f_state_q10[SPLIT_KNET_STATE_IN];
    f_state_q10[0]  = rt_quantize_q10_i16(radar_fast_asinhf(dx_evol_r / KNET_STATE_SCALE));
    f_state_q10[1]  = rt_quantize_q10_i16(radar_fast_asinhf(dx_evol_v / KNET_STATE_SCALE));
    f_state_q10[2]  = 0;
    f_state_q10[3]  = 0;
    f_state_q10[4]  = 0;
    f_state_q10[5]  = 0;
    f_state_q10[6]  = rt_quantize_q10_i16(radar_fast_asinhf(trk->knet_dr_upd_prev / KNET_STATE_SCALE));
    f_state_q10[7]  = rt_quantize_q10_i16(radar_fast_asinhf(trk->knet_dv_upd_prev / KNET_STATE_SCALE));
    f_state_q10[8]  = 0;
    f_state_q10[9]  = 0;
    f_state_q10[10] = 0;
    f_state_q10[11] = 0;
    f_state_q10[12] = rt_quantize_q10_i16(speed_abs / KNET_SPEED_SCALE);

    int16_t k_los_q12[SPLIT_KNET_GAIN_LOS_OUT];
    uint32_t t0 = ctx->tick_fn ? ctx->tick_fn() : 0U;
    split_knet_step_q10(&trk->knet, f_innov_q10, f_state_q10, k_los_q12);
    if (ctx->tick_fn) {
        uint32_t dt_ticks = ctx->tick_fn() - t0;
        ctx->last_knet_ticks = dt_ticks;
        ctx->last_knet_us = (uint32_t)(((uint64_t)dt_ticks * 1000000ULL) / (uint64_t)ctx->ticks_per_sec);
    }
    ctx->knet_calls++;

    /*
     * Radial 2x2 sub-block of 6x4 LOS Kalman gain K_los (Q4.12):
     *   Row 0 (pr): col 0 (dr) = idx 0, col 3 (dr_dot) = idx 3
     *   Row 1 (vr): col 0 (dr) = idx 4, col 3 (dr_dot) = idx 7
     */
    float k_rr = (float)k_los_q12[0] * KNET_K_INV_SCALE;
    float k_rv = (float)k_los_q12[3] * KNET_K_INV_SCALE;
    float k_vr = (float)k_los_q12[4] * KNET_K_INV_SCALE;
    float k_vv = (float)k_los_q12[7] * KNET_K_INV_SCALE;

    float dr_upd = k_rr * dy_r + k_rv * dy_v;
    float dv_upd = k_vr * dy_r + k_vv * dy_v;

    float r_new = rt_clampf(pr->knet_r_pred + dr_upd, 0.0f, r_unamb);
    float v_new = rt_clampf(pr->knet_v_pred + dv_upd, -v_max, v_max);

    trk->knet_r_prev      = trk->knet_r;
    trk->knet_v_prev      = trk->knet_v;
    trk->knet_r           = r_new;
    trk->knet_v           = v_new;
    trk->knet_dr_upd_prev = dr_upd;
    trk->knet_dv_upd_prev = dv_upd;

    /* Telemetry snapshot fields */
    trk->meas_r           = m->range_m;
    trk->meas_v           = m->vel_mps;
    trk->snr_db           = m->snr_db;
    trk->innov_norm       = radar_fast_sqrtf((d2_maha > 0.0f) ? d2_maha : 0.0f);
    trk->k_gain_r         = k_rr;
    trk->k_gain_v         = k_vv;
    trk->last_range_bin   = m->peak_range_bin;
    trk->last_doppler_bin = m->peak_doppler_bin;
    trk->k_los_r_q12      = k_los_q12[0];
    trk->k_los_v_q12      = k_los_q12[7];
}

/* ============================================================================
 * 6. Full Per-CPI Multi-Target Tracker Step (M-of-N + Hungarian GNN)
 * ============================================================================ */

static inline void push_recent_hit(radar_track_internal_t *trk, uint8_t hit, uint8_t n_confirm) {
    uint8_t mask = (uint8_t)((1U << n_confirm) - 1U);
    trk->recent_mask = (uint8_t)(((trk->recent_mask << 1) | (hit & 1U)) & mask);
}

void radar_tracker_step_cpi(
    radar_tracker_ctx_t *ctx,
    uint32_t pl_cpi_count,
    uint32_t pl_status,
    const radar_raw_det_t *raw_dets,
    uint32_t n_raw,
    float dt_s
) {
    if (!ctx) return;
    uint32_t t_cpi_start = ctx->tick_fn ? ctx->tick_fn() : 0U;

    if (ctx->cpi_processed > 0U && pl_cpi_count > ctx->last_cpi_count + 1U) {
        ctx->cpi_dropped += (pl_cpi_count - ctx->last_cpi_count - 1U);
    }
    if (pl_status & S2_STATUS_DET_OVERFLOW) {
        ctx->fifo_overflows++;
    }
    ctx->last_cpi_count = pl_cpi_count;
    ctx->cpi_processed++;

    if (dt_s <= 0.0f) {
        dt_s = (float)ctx->cfg.m_pulses / ctx->cfg.prf_hz;
    }

    float r_unamb = 0.0f, v_span = 0.0f, v_max = 0.0f;
    rt_get_physics(&ctx->cfg, &r_unamb, &v_span, &v_max);

    /* Measurement covariance R derived from FFT bin quantization */
    float dr_bin  = r_unamb / (float)ctx->cfg.n_range;
    float dv_bin  = v_span  / (float)ctx->cfg.m_pulses;
    float sigma_r = dr_bin * 0.5f;
    float sigma_v = dv_bin * 0.5f;
    if (sigma_r < 4.0f) sigma_r = 4.0f;
    if (sigma_v < 1.0f) sigma_v = 1.0f;
    const float r_var = sigma_r * sigma_r;
    const float v_var = sigma_v * sigma_v;

    /* Process noise Q for constant-velocity kinematics */
    float dt2 = dt_s * dt_s;
    float dt3 = dt2 * dt_s;
    float dt4 = dt2 * dt2;
    float sa2 = ctx->cfg.sigma_a_mps2 * ctx->cfg.sigma_a_mps2;
    float q00 = 0.25f * dt4 * sa2;
    float q01 = 0.50f * dt3 * sa2;
    float q11 = dt2 * sa2;

    /* 1. Zero-Doppler MTI clutter-notch gate + adjacent-hit clustering */
    if (n_raw > RADAR_MAX_RAW_DETS) {
        n_raw = RADAR_MAX_RAW_DETS;
    }
    ctx->last_raw_count = n_raw;

    radar_raw_det_t filtered_dets[RADAR_MAX_RAW_DETS];
    uint32_t n_filt = 0U;
    uint32_t n_notched = 0U;
    const float mti_notch = ctx->cfg.mti_notch_mps;

    if (raw_dets && n_raw > 0U) {
        if (mti_notch > 0.0f) {
            for (uint32_t i = 0U; i < n_raw; ++i) {
                float v_r = 0.0f;
                radar_bin_to_phys(&ctx->cfg, (float)raw_dets[i].range_bin,
                                  (float)raw_dets[i].doppler_bin, NULL, &v_r);
                if (rt_fabsf(v_r) < mti_notch) {
                    n_notched++;
                } else {
                    filtered_dets[n_filt++] = raw_dets[i];
                }
            }
        } else {
            memcpy(filtered_dets, raw_dets, (size_t)n_raw * sizeof(radar_raw_det_t));
            n_filt = n_raw;
        }
    }
    ctx->last_clutter_notched_count = n_notched;
    ctx->clutter_notched_count     += n_notched;

    radar_meas_t meas[RADAR_MAX_CLUST_DETS];
    uint32_t n_meas = radar_cluster_detections(&ctx->cfg, filtered_dets, n_filt, meas, RADAR_MAX_CLUST_DETS);
    ctx->last_clust_count = n_meas;

    /* 2. Predict all active tracks & partition Confirmed/Coasting vs Tentative */
    track_pred_t preds[RADAR_MAX_TRACKS];
    int conf_idx[RADAR_MAX_TRACKS];
    int tent_idx[RADAR_MAX_TRACKS];
    int n_conf = 0;
    int n_tent = 0;
    int matched_meas[RADAR_MAX_TRACKS];
    float matched_d2[RADAR_MAX_TRACKS];

    for (uint32_t s = 0U; s < RADAR_MAX_TRACKS; ++s) {
        matched_meas[s] = -1;
        matched_d2[s]   = 0.0f;
        radar_track_internal_t *trk = &ctx->tracks[s];
        if (trk->status == RADAR_TRK_FREE) {
            continue;
        }

        track_pred_t *pr = &preds[s];
        pr->ref_r_pred  = rt_clampf(trk->ref_r  + trk->ref_v  * dt_s, 0.0f, r_unamb);
        pr->ref_v_pred  = trk->ref_v;
        pr->knet_r_pred = rt_clampf(trk->knet_r + trk->knet_v * dt_s, 0.0f, r_unamb);
        pr->knet_v_pred = trk->knet_v;

        pr->p00_pred = trk->p00 + 2.0f * dt_s * trk->p01 + dt2 * trk->p11 + q00;
        pr->p01_pred = trk->p01 + dt_s * trk->p11 + q01;
        pr->p11_pred = trk->p11 + q11;

        pr->s00   = pr->p00_pred + r_var;
        pr->s01   = pr->p01_pred;
        pr->s11   = pr->p11_pred + v_var;
        pr->s_det = pr->s00 * pr->s11 - pr->s01 * pr->s01;
        if (pr->s_det < 1.0e-3f) {
            pr->s_det = 1.0e-3f;
        }

        if (trk->age < 255U) {
            trk->age++;
        }

        if (trk->status == RADAR_TRK_CONFIRMED || trk->status == RADAR_TRK_COASTING) {
            conf_idx[n_conf++] = (int)s;
        } else {
            tent_idx[n_tent++] = (int)s;
        }
    }

    /* 3. Two-pass exact Hungarian GNN association (Confirmed/Coasting first) */
    uint8_t meas_used[RADAR_MAX_CLUST_DETS];
    memset(meas_used, 0, sizeof(meas_used));

    associate_subset_gnn(ctx, preds, conf_idx, n_conf, meas, n_meas, meas_used, matched_meas, matched_d2);
    associate_subset_gnn(ctx, preds, tent_idx, n_tent, meas, n_meas, meas_used, matched_meas, matched_d2);

    /* 4. Update matched tracks; coast or delete unmatched tracks */
    const uint8_t tent_max_miss = (ctx->cfg.n_confirm > ctx->cfg.m_confirm)
                                ? (uint8_t)(ctx->cfg.n_confirm - ctx->cfg.m_confirm)
                                : 0U;

    for (uint32_t s = 0U; s < RADAR_MAX_TRACKS; ++s) {
        radar_track_internal_t *trk = &ctx->tracks[s];
        if (trk->status == RADAR_TRK_FREE) {
            continue;
        }

        int m_i = matched_meas[s];
        if (m_i >= 0) {
            update_track_both_filters(ctx, trk, &preds[s], &meas[m_i], matched_d2[s], dt_s, r_var, v_var, r_unamb, v_max);
            if (trk->hits < 255U) {
                trk->hits++;
            }
            trk->misses = 0U;
            push_recent_hit(trk, 1U, ctx->cfg.n_confirm);

            if (trk->status == RADAR_TRK_COASTING) {
                trk->status = RADAR_TRK_CONFIRMED;
            } else if (trk->status == RADAR_TRK_TENTATIVE) {
                if (rt_popcount_u8(trk->recent_mask) >= ctx->cfg.m_confirm) {
                    trk->status = RADAR_TRK_CONFIRMED;
                }
            }
        } else {
            /* Coast on predicted kinematics */
            trk->ref_r = preds[s].ref_r_pred;
            trk->ref_v = preds[s].ref_v_pred;
            trk->p00   = preds[s].p00_pred;
            trk->p01   = preds[s].p01_pred;
            trk->p11   = preds[s].p11_pred;
            radar_imm_step(&trk->imm, dt_s, false, 0.0f, 0.0f, r_var, v_var, r_unamb, v_max);

            trk->knet_r_prev      = trk->knet_r;
            trk->knet_v_prev      = trk->knet_v;
            trk->knet_r           = preds[s].knet_r_pred;
            trk->knet_v           = preds[s].knet_v_pred;
            trk->knet_dr_upd_prev = 0.0f;
            trk->knet_dv_upd_prev = 0.0f;

            if (trk->misses < 255U) {
                trk->misses++;
            }
            push_recent_hit(trk, 0U, ctx->cfg.n_confirm);

            if (trk->status == RADAR_TRK_CONFIRMED) {
                trk->status = RADAR_TRK_COASTING;
            }

            /* Neural-seeded (tbd_2p1d_0) tracks receive async 8-CPI updates (~8-12 CPIs
             * apart on 100 MHz silicon), so allow a 12-CPI CFAR-miss grace window while
             * waiting for the next neural confirmation/refresh (still requires >= m_confirm
             * hits before CONFIRMED, preventing 1-hit false tracks). */
            const uint8_t tbd_grace_miss = 12U;
            bool del_tent;
            bool del_coast;
            if (trk->tbd_seeded != 0U) {
                del_tent  = (trk->status == RADAR_TRK_TENTATIVE) && (trk->misses > tbd_grace_miss);
                del_coast = (trk->status == RADAR_TRK_COASTING)  && (trk->misses > tbd_grace_miss);
            } else {
                del_tent  = (trk->status == RADAR_TRK_TENTATIVE) &&
                            ((trk->misses > tent_max_miss) || (trk->age >= ctx->cfg.n_confirm));
                del_coast = (trk->status == RADAR_TRK_COASTING) &&
                            (trk->misses > ctx->cfg.max_coast);
            }
            if (del_tent || del_coast) {
                memset(trk, 0, sizeof(*trk));
                trk->status = RADAR_TRK_FREE;
            }
        }
    }

    /* 5. Initiate new TENTATIVE tracks from unmatched detections (strongest SNR first) */
    for (uint32_t pass = 0U; pass < n_meas; ++pass) {
        int best_m = -1;
        float best_snr = -1.0e9f;
        for (uint32_t j = 0U; j < n_meas; ++j) {
            if (!meas_used[j] && meas[j].snr_db > best_snr) {
                best_snr = meas[j].snr_db;
                best_m   = (int)j;
            }
        }
        if (best_m < 0) {
            break;
        }
        meas_used[best_m] = 1U;

        int free_slot = -1;
        for (uint32_t s = 0U; s < RADAR_MAX_TRACKS; ++s) {
            if (ctx->tracks[s].status == RADAR_TRK_FREE) {
                free_slot = (int)s;
                break;
            }
        }
        if (free_slot < 0) {
            break;
        }

        const radar_meas_t *m = &meas[best_m];
        radar_track_internal_t *trk = &ctx->tracks[free_slot];
        memset(trk, 0, sizeof(*trk));
        split_knet_reset(&trk->knet);

        trk->track_id = ctx->next_track_id++;
        if (ctx->next_track_id == 0U) {
            ctx->next_track_id = 1U;
        }
        trk->status      = (ctx->cfg.m_confirm <= 1U) ? RADAR_TRK_CONFIRMED : RADAR_TRK_TENTATIVE;
        trk->hits        = 1U;
        trk->misses      = 0U;
        trk->age         = 1U;
        trk->recent_mask = 1U;

        trk->ref_r = m->range_m;
        trk->ref_v = m->vel_mps;
        trk->p00   = r_var * 2.0f;
        trk->p01   = 0.0f;
        trk->p11   = v_var * 2.0f;
        radar_imm_init(&trk->imm, m->range_m, m->vel_mps, r_var, v_var);

        trk->knet_r           = m->range_m;
        trk->knet_v           = m->vel_mps;
        /* Seed previous step along measured velocity so initial GRU state feature is smooth */
        trk->knet_r_prev      = rt_clampf(m->range_m - m->vel_mps * dt_s, 0.0f, r_unamb);
        trk->knet_v_prev      = m->vel_mps;
        trk->knet_dr_upd_prev = 0.0f;
        trk->knet_dv_upd_prev = 0.0f;

        trk->meas_r           = m->range_m;
        trk->meas_v           = m->vel_mps;
        trk->snr_db           = m->snr_db;
        trk->innov_norm       = 0.0f;
        trk->k_gain_r         = 0.0f;
        trk->k_gain_v         = 0.0f;
        trk->last_range_bin   = m->peak_range_bin;
        trk->last_doppler_bin = m->peak_doppler_bin;
        trk->k_los_r_q12      = 0;
        trk->k_los_v_q12      = 0;
    }

    if (ctx->tick_fn) {
        uint32_t dt_cpi_ticks = ctx->tick_fn() - t_cpi_start;
        uint32_t cpi_us = (uint32_t)(((uint64_t)dt_cpi_ticks * 1000000ULL) / (uint64_t)ctx->ticks_per_sec);
        ctx->last_cpi_us = cpi_us;
        if (cpi_us > ctx->max_cpi_us) {
            ctx->max_cpi_us = cpi_us;
        }
    }
}

/* ============================================================================
 * 6B. Phase 2B Neural Track-Before-Detect Peak Fusion (Sub-CFAR Initiator)
 * ============================================================================ */

typedef struct {
    uint8_t r64;
    uint8_t d64;
    int16_t logit_q10;
} tbd_peak_cand_t;

uint32_t radar_tracker_fuse_tbd_logits(
    radar_tracker_ctx_t *ctx,
    const int16_t y_logits_q10[4096],
    int16_t logit_thresh_q10,
    float dt_s,
    float latency_s
) {
    if (!ctx || !y_logits_q10) {
        return 0U;
    }
    if (dt_s <= 1.0e-5f) {
        dt_s = (float)ctx->cfg.m_pulses / ctx->cfg.prf_hz;
    }
    float lag_s = rt_clampf(latency_s, 0.0f, 2.0f);

    float r_unamb = 0.0f, v_span = 0.0f, v_max = 0.0f;
    rt_get_physics(&ctx->cfg, &r_unamb, &v_span, &v_max);
    (void)v_max;
    float dr_bin = r_unamb / (float)ctx->cfg.n_range;
    float dv_bin = v_span  / (float)ctx->cfg.m_pulses;
    float sigma_r_pool = dr_bin * 2.0f; /* 4x range-bin pooling uncertainty */
    float sigma_v = dv_bin * 0.5f;
    if (sigma_v < 1.0f) sigma_v = 1.0f;

    /* 1. Extract up to RADAR_MAX_TRACKS strongest 3x3 NMS local maxima above threshold */
    tbd_peak_cand_t cands[RADAR_MAX_TRACKS];
    uint32_t n_cands = 0U;

    for (uint32_t r = 0U; r < 64U; ++r) {
        for (uint32_t d = 0U; d < 64U; ++d) {
            int16_t v = y_logits_q10[r * 64U + d];
            if (v < logit_thresh_q10) {
                continue;
            }
            bool is_max = true;
            for (int dr = -1; dr <= 1 && is_max; ++dr) {
                int rr = (int)r + dr;
                if (rr < 0 || rr >= 64) continue;
                for (int dd = -1; dd <= 1; ++dd) {
                    if (dr == 0 && dd == 0) continue;
                    uint32_t d_nb = (uint32_t)(((int)d + dd + 64) & 63);
                    int16_t nb = y_logits_q10[(uint32_t)rr * 64U + d_nb];
                    /* Strict tie-break by index so plateaus yield one peak */
                    if (nb > v || (nb == v && ((uint32_t)rr * 64U + d_nb) < (r * 64U + d))) {
                        is_max = false;
                        break;
                    }
                }
            }
            if (!is_max) {
                continue;
            }
            /* Insert into top-K sorted descending by logit_q10 */
            uint32_t pos = n_cands;
            if (n_cands < RADAR_MAX_TRACKS) {
                n_cands++;
            } else if (v <= cands[RADAR_MAX_TRACKS - 1U].logit_q10) {
                continue;
            } else {
                pos = RADAR_MAX_TRACKS - 1U;
            }
            while (pos > 0U && cands[pos - 1U].logit_q10 < v) {
                cands[pos] = cands[pos - 1U];
                pos--;
            }
            cands[pos].r64       = (uint8_t)r;
            cands[pos].d64       = (uint8_t)d;
            cands[pos].logit_q10 = v;
        }
    }

    /* 2. Project, apply MTI notch, deduplicate, and initiate/reinforce TENTATIVE tracks */
    uint32_t actions = 0U;
    const float mti_notch = ctx->cfg.mti_notch_mps;
    const float dedup_r_m = 160.0f;
    const float dedup_v_m = 14.0f;

    for (uint32_t c = 0U; c < n_cands; ++c) {
        float r_bin256 = (float)cands[c].r64 * 4.0f + 1.5f;
        uint32_t d_raw = ((uint32_t)cands[c].d64 + 32U) & 63U; /* undo fftshift (DC=32 -> 0) */
        float r_m = 0.0f, v_mps = 0.0f;
        radar_bin_to_phys(&ctx->cfg, r_bin256, (float)d_raw, &r_m, &v_mps);

        if (mti_notch > 0.0f && rt_fabsf(v_mps) < mti_notch) {
            continue;
        }

        float r_proj = rt_clampf(r_m + v_mps * lag_s, 0.0f, r_unamb);
        float logit_f = (float)cands[c].logit_q10 * (1.0f / 1024.0f);

        /* Check against all existing active tracks (CFAR or neural) */
        int match_slot = -1;
        float best_score = 1.0e9f;
        for (uint32_t s = 0U; s < RADAR_MAX_TRACKS; ++s) {
            const radar_track_internal_t *trk = &ctx->tracks[s];
            if (trk->status == RADAR_TRK_FREE) continue;
            float dr = rt_fabsf(r_proj - trk->knet_r);
            float dv = rt_fabsf(v_mps  - trk->knet_v);
            if (dr <= dedup_r_m && dv <= dedup_v_m) {
                float sc = (dr / dedup_r_m) + (dv / dedup_v_m);
                if (sc < best_score) {
                    best_score = sc;
                    match_slot = (int)s;
                }
            }
        }

        if (match_slot >= 0) {
            radar_track_internal_t *trk = &ctx->tracks[match_slot];
            /* Reinforce TENTATIVE tracks, refresh neural-seeded tracks, and rescue marginal
             * sub-CFAR COASTING tracks (hits <= 3) without disturbing strong CFAR tracks. */
            if (trk->status == RADAR_TRK_TENTATIVE ||
                trk->tbd_seeded != 0U ||
                (trk->status == RADAR_TRK_COASTING && trk->hits <= 3U)) {
                trk->tbd_seeded       = 1U;
                trk->ref_r            = r_proj;
                trk->ref_v            = v_mps;
                radar_imm_step(&trk->imm, dt_s, true, r_proj, v_mps,
                               sigma_r_pool * sigma_r_pool, sigma_v * sigma_v, r_unamb, v_max);
                trk->knet_r_prev      = trk->knet_r;
                trk->knet_v_prev      = trk->knet_v;
                trk->knet_r           = r_proj;
                trk->knet_v           = v_mps;
                trk->meas_r           = r_proj;
                trk->meas_v           = v_mps;
                trk->snr_db           = logit_f;
                trk->last_range_bin   = (uint16_t)(cands[c].r64 * 4U + 1U);
                trk->last_doppler_bin = (uint16_t)d_raw;
                if (trk->hits < 255U) trk->hits++;
                trk->misses = 0U;
                push_recent_hit(trk, 1U, ctx->cfg.n_confirm);
                if (trk->status == RADAR_TRK_TENTATIVE && trk->hits >= ctx->cfg.m_confirm) {
                    trk->status = RADAR_TRK_CONFIRMED;
                } else if (trk->status == RADAR_TRK_COASTING) {
                    trk->status = RADAR_TRK_CONFIRMED;
                }
                ctx->tbd_fused_reinforces++;
                actions++;
            }
            continue;
        }

        /* Unmatched sub-CFAR neural peak -> initiate TENTATIVE track in a free slot */
        int free_slot = -1;
        for (uint32_t s = 0U; s < RADAR_MAX_TRACKS; ++s) {
            if (ctx->tracks[s].status == RADAR_TRK_FREE) {
                free_slot = (int)s;
                break;
            }
        }
        if (free_slot < 0) {
            break;
        }

        radar_track_internal_t *trk = &ctx->tracks[free_slot];
        memset(trk, 0, sizeof(*trk));
        split_knet_reset(&trk->knet);

        trk->track_id = ctx->next_track_id++;
        if (ctx->next_track_id == 0U) {
            ctx->next_track_id = 1U;
        }
        trk->status      = (ctx->cfg.m_confirm <= 1U) ? RADAR_TRK_CONFIRMED : RADAR_TRK_TENTATIVE;
        trk->hits        = 1U;
        trk->misses      = 0U;
        trk->age         = 1U;
        trk->recent_mask = 1U;
        trk->tbd_seeded  = 1U;

        trk->ref_r = r_proj;
        trk->ref_v = v_mps;
        trk->p00   = sigma_r_pool * sigma_r_pool * 2.0f;
        trk->p01   = 0.0f;
        trk->p11   = sigma_v * sigma_v * 2.0f;
        radar_imm_init(&trk->imm, r_proj, v_mps, sigma_r_pool * sigma_r_pool, sigma_v * sigma_v);

        trk->knet_r           = r_proj;
        trk->knet_v           = v_mps;
        trk->knet_r_prev      = rt_clampf(r_proj - v_mps * dt_s, 0.0f, r_unamb);
        trk->knet_v_prev      = v_mps;
        trk->knet_dr_upd_prev = 0.0f;
        trk->knet_dv_upd_prev = 0.0f;

        trk->meas_r           = r_proj;
        trk->meas_v           = v_mps;
        trk->snr_db           = logit_f;
        trk->innov_norm       = 0.0f;
        trk->k_gain_r         = 0.0f;
        trk->k_gain_v         = 0.0f;
        trk->last_range_bin   = (uint16_t)(cands[c].r64 * 4U + 1U);
        trk->last_doppler_bin = (uint16_t)d_raw;
        trk->k_los_r_q12      = 0;
        trk->k_los_v_q12      = 0;

        ctx->tbd_fused_inits++;
        actions++;
    }

    return actions;
}

/* ============================================================================
 * 7. Track Counting & Shared DDR4 Telemetry Mailbox Export
 * ============================================================================ */

uint32_t radar_tracker_count_active(const radar_tracker_ctx_t *ctx) {
    if (!ctx) return 0U;
    uint32_t cnt = 0U;
    for (uint32_t s = 0U; s < RADAR_MAX_TRACKS; ++s) {
        if (ctx->tracks[s].status != RADAR_TRK_FREE) {
            cnt++;
        }
    }
    return cnt;
}

uint32_t radar_tracker_count_confirmed(const radar_tracker_ctx_t *ctx) {
    if (!ctx) return 0U;
    uint32_t cnt = 0U;
    for (uint32_t s = 0U; s < RADAR_MAX_TRACKS; ++s) {
        uint8_t st = ctx->tracks[s].status;
        if (st == RADAR_TRK_CONFIRMED || st == RADAR_TRK_COASTING) {
            cnt++;
        }
    }
    return cnt;
}

void radar_tracker_export_mailbox(
    const radar_tracker_ctx_t *ctx,
    uint32_t pl_status,
    uint32_t seq_even,
    radar_track_mailbox_t *mb
) {
    if (!ctx || !mb) return;
    memset(mb, 0, sizeof(*mb));

    mb->magic           = RADAR_TRACK_MAILBOX_MAGIC;
    mb->version         = RADAR_TRACK_MAILBOX_VERSION;
    mb->seq_begin       = seq_even;
    mb->cpi_count       = ctx->last_cpi_count;
    mb->grid_info       = ((uint32_t)ctx->cfg.n_range << 16) | (uint32_t)ctx->cfg.m_pulses;
    mb->pl_status       = pl_status;
    mb->det_raw_count   = ctx->last_raw_count;
    mb->det_clust_count = ctx->last_clust_count;
    mb->num_active      = radar_tracker_count_active(ctx);
    mb->num_confirmed   = radar_tracker_count_confirmed(ctx);
    mb->knet_step_us    = ctx->last_knet_us;
    mb->cpi_exec_us     = ctx->last_cpi_us;
    mb->max_cpi_exec_us = ctx->max_cpi_us;
    mb->knet_step_ticks = ctx->last_knet_ticks;
    mb->total_cpi_proc  = ctx->cpi_processed;
    mb->reserved_hdr    = 0U;

    for (uint32_t s = 0U; s < RADAR_MAX_TRACKS; ++s) {
        const radar_track_internal_t *src = &ctx->tracks[s];
        radar_track_slot_t *dst = &mb->tracks[s];
        if (src->status == RADAR_TRK_FREE) {
            continue;
        }
        dst->track_id         = src->track_id;
        dst->status           = src->status;
        dst->hits             = src->hits;
        dst->misses           = src->misses;
        dst->age              = src->age;
        dst->range_m          = src->knet_r;
        dst->vel_mps          = src->knet_v;
        dst->ref_range_m      = src->ref_r;
        dst->ref_vel_mps      = src->ref_v;
        dst->meas_range_m     = src->meas_r;
        dst->meas_vel_mps     = src->meas_v;
        dst->snr_db           = src->snr_db;
        dst->innov_norm       = src->innov_norm;
        dst->k_gain_r         = src->k_gain_r;
        dst->k_gain_v         = src->k_gain_v;
        dst->last_range_bin   = src->last_range_bin;
        dst->last_doppler_bin = src->last_doppler_bin;
        dst->k_los_r_q12      = src->k_los_r_q12;
        dst->k_los_v_q12      = src->k_los_v_q12;
        dst->range_q10        = rt_quantize_q10_i32(src->knet_r);
        dst->vel_q10          = rt_quantize_q10_i32(src->knet_v);
    }

    mb->seq_end        = seq_even;
    mb->cpi_dropped    = ctx->cpi_dropped;
    mb->fifo_overflows = ctx->fifo_overflows;
    mb->knet_calls     = ctx->knet_calls;
    mb->reserved_tail[RADAR_MB_TAIL_IMM_TICKS] = ctx->last_imm_ticks;
    mb->reserved_tail[RADAR_MB_TAIL_CV_TICKS]  = ctx->last_cv_ticks;
    mb->reserved_tail[RADAR_MB_TAIL_IMM_CALLS] = ctx->imm_calls;
}

void radar_tracker_export_imm_mailbox(
    const radar_tracker_ctx_t *ctx,
    uint32_t seq_even,
    radar_imm_mailbox_t *imm_mb
) {
    if (!ctx || !imm_mb) return;
    memset(imm_mb, 0, sizeof(*imm_mb));

    imm_mb->magic      = RADAR_IMM_MAILBOX_MAGIC;
    imm_mb->seq_begin  = seq_even;
    imm_mb->cpi_count  = ctx->last_cpi_count;
    imm_mb->num_active = radar_tracker_count_active(ctx);

    for (uint32_t s = 0U; s < RADAR_MAX_TRACKS; ++s) {
        const radar_track_internal_t *src = &ctx->tracks[s];
        radar_imm_slot_t *dst = &imm_mb->slots[s];
        if (src->status == RADAR_TRK_FREE) {
            continue;
        }
        float mu_cv = src->imm.mu[0];
        float mu_ca = src->imm.mu[1];
        dst->track_id       = src->track_id;
        dst->imm_range_m    = src->imm.r_comb;
        dst->imm_vel_mps    = src->imm.v_comb;
        dst->imm_accel_mps2 = mu_cv * src->imm.x[0][2] + mu_ca * src->imm.x[1][2];
        dst->imm_p_ca       = mu_ca;
    }

    imm_mb->seq_end   = seq_even;
    imm_mb->imm_ticks = ctx->last_imm_ticks;
    imm_mb->imm_calls = ctx->imm_calls;
    imm_mb->reserved  = 0U;
}
