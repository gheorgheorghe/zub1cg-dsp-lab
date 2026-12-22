/*
 * ZUBoard 1CG Stage 1 v6 - Bare-Metal Cortex-R5F GNC Flight Computer
 *
 * Pure zero-malloc single-precision ISO C99 implementation.
 * Only biquad RBJ coefficient calculation during init uses double-precision
 * trig before rounding to float32 hot-loop coefficients.
 */

#include "r5f_gnc_flight_computer.h"

#include <math.h>
#include <stddef.h>
#include <string.h>

#define GNC_DOUBLE_PI 3.14159265358979323846

/* --------------------------------------------------------------------------
 * Safe scalar and 3D/SO(3) helpers
 * -------------------------------------------------------------------------- */
static inline float gnc_clampf(float x, float lo, float hi) {
    if (!isfinite(x)) {
        return 0.0f;
    }
    if (x < lo) {
        return lo;
    }
    if (x > hi) {
        return hi;
    }
    return x;
}

static inline float gnc_safe_f(float x, float fallback) {
    return isfinite(x) ? x : fallback;
}

static inline float gnc_norm3(const float v[3]) {
    return sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

static inline float gnc_dot3(const float a[3], const float b[3]) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

static inline void gnc_cross3(const float a[3], const float b[3], float out[3]) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

static inline void gnc_mat3_eye(float R[9]) {
    memset(R, 0, 9U * sizeof(float));
    R[0] = 1.0f;
    R[4] = 1.0f;
    R[8] = 1.0f;
}

static inline void gnc_mat3_mul_vec(const float R[9], const float v[3], float out[3]) {
    float x = v[0];
    float y = v[1];
    float z = v[2];
    out[0] = R[0] * x + R[1] * y + R[2] * z;
    out[1] = R[3] * x + R[4] * y + R[5] * z;
    out[2] = R[6] * x + R[7] * y + R[8] * z;
}

static inline void gnc_mat3_mul(const float A[9], const float B[9], float out[9]) {
    float tmp[9];
    for (int r = 0; r < 3; ++r) {
        int r3 = r * 3;
        for (int c = 0; c < 3; ++c) {
            tmp[r3 + c] = A[r3 + 0] * B[0 + c]
                        + A[r3 + 1] * B[3 + c]
                        + A[r3 + 2] * B[6 + c];
        }
    }
    memcpy(out, tmp, sizeof(tmp));
}

/* Compute out = A^T * B */
static inline void gnc_mat3_tmul(const float A[9], const float B[9], float out[9]) {
    float tmp[9];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            tmp[r * 3 + c] = A[0 + r] * B[0 + c]
                           + A[3 + r] * B[3 + c]
                           + A[6 + r] * B[6 + c];
        }
    }
    memcpy(out, tmp, sizeof(tmp));
}

static inline void gnc_vee_so3(const float M[9], float out[3]) {
    out[0] = 0.5f * (M[7] - M[5]);
    out[1] = 0.5f * (M[2] - M[6]);
    out[2] = 0.5f * (M[3] - M[1]);
}

static void gnc_rotvec_to_mat(const float rv[3], float R[9]) {
    float x = gnc_safe_f(rv[0], 0.0f);
    float y = gnc_safe_f(rv[1], 0.0f);
    float z = gnc_safe_f(rv[2], 0.0f);
    float ang2 = x * x + y * y + z * z;
    if (ang2 < 1e-16f) {
        gnc_mat3_eye(R);
        if (ang2 > 0.0f) {
            /* First-order skew approximation for tiny rotations */
            R[1] = -z; R[2] =  y;
            R[3] =  z; R[5] = -x;
            R[6] = -y; R[7] =  x;
        }
        return;
    }
    float ang = sqrtf(ang2);
    float inv_a = 1.0f / ang;
    float kx = x * inv_a;
    float ky = y * inv_a;
    float kz = z * inv_a;
    float c = cosf(ang);
    float s = sinf(ang);
    float omc = 1.0f - c;

    R[0] = c + kx * kx * omc;
    R[1] = kx * ky * omc - kz * s;
    R[2] = kx * kz * omc + ky * s;
    R[3] = ky * kx * omc + kz * s;
    R[4] = c + ky * ky * omc;
    R[5] = ky * kz * omc - kx * s;
    R[6] = kz * kx * omc - ky * s;
    R[7] = kz * ky * omc + kx * s;
    R[8] = c + kz * kz * omc;
}

/* Re-orthonormalize R in-place via Gram-Schmidt on columns to eliminate float32 drift */
static void gnc_orthonormalize_so3(float R[9]) {
    float c0[3] = { R[0], R[3], R[6] };
    float c1[3] = { R[1], R[4], R[7] };
    float n0 = gnc_norm3(c0);
    if (!isfinite(n0) || n0 < 1e-6f) {
        gnc_mat3_eye(R);
        return;
    }
    c0[0] /= n0; c0[1] /= n0; c0[2] /= n0;

    float d01 = gnc_dot3(c0, c1);
    c1[0] -= d01 * c0[0];
    c1[1] -= d01 * c0[1];
    c1[2] -= d01 * c0[2];
    float n1 = gnc_norm3(c1);
    if (!isfinite(n1) || n1 < 1e-6f) {
        float ref[3] = { 0.0f, 1.0f, 0.0f };
        if (fabsf(c0[1]) > 0.9f) {
            ref[0] = 1.0f; ref[1] = 0.0f; ref[2] = 0.0f;
        }
        gnc_cross3(ref, c0, c1);
        n1 = gnc_norm3(c1);
    }
    c1[0] /= n1; c1[1] /= n1; c1[2] /= n1;

    float c2[3];
    gnc_cross3(c0, c1, c2);

    R[0] = c0[0]; R[1] = c1[0]; R[2] = c2[0];
    R[3] = c0[1]; R[4] = c1[1]; R[5] = c2[1];
    R[6] = c0[2]; R[7] = c1[2]; R[8] = c2[2];
}

static void gnc_align_z_axis(const float R_ref[9], const float z_des[3], float R_out[9]) {
    float zn_mag = gnc_norm3(z_des);
    if (!isfinite(zn_mag) || zn_mag < 1e-9f) {
        memcpy(R_out, R_ref, 9U * sizeof(float));
        return;
    }
    float zn[3] = { z_des[0] / zn_mag, z_des[1] / zn_mag, z_des[2] / zn_mag };
    float x_hint[3] = { R_ref[0], R_ref[3], R_ref[6] };
    float dot = gnc_dot3(x_hint, zn);
    float x_proj[3] = {
        x_hint[0] - dot * zn[0],
        x_hint[1] - dot * zn[1],
        x_hint[2] - dot * zn[2]
    };
    if (gnc_norm3(x_proj) < 1e-5f) {
        x_hint[0] = 1.0f; x_hint[1] = 0.0f; x_hint[2] = 0.0f;
        dot = gnc_dot3(x_hint, zn);
        x_proj[0] = x_hint[0] - dot * zn[0];
        x_proj[1] = x_hint[1] - dot * zn[1];
        x_proj[2] = x_hint[2] - dot * zn[2];
        if (gnc_norm3(x_proj) < 1e-5f) {
            x_hint[0] = 0.0f; x_hint[1] = 1.0f; x_hint[2] = 0.0f;
            dot = gnc_dot3(x_hint, zn);
            x_proj[0] = x_hint[0] - dot * zn[0];
            x_proj[1] = x_hint[1] - dot * zn[1];
            x_proj[2] = x_hint[2] - dot * zn[2];
        }
    }
    float xn_mag = gnc_norm3(x_proj);
    float xn[3] = {
        x_proj[0] / (xn_mag > 1e-9f ? xn_mag : 1e-9f),
        x_proj[1] / (xn_mag > 1e-9f ? xn_mag : 1e-9f),
        x_proj[2] / (xn_mag > 1e-9f ? xn_mag : 1e-9f)
    };
    float yn[3];
    gnc_cross3(zn, xn, yn);
    float yn_mag = gnc_norm3(yn);
    if (yn_mag > 1e-9f) {
        yn[0] /= yn_mag;
        yn[1] /= yn_mag;
        yn[2] /= yn_mag;
    }
    R_out[0] = xn[0]; R_out[1] = yn[0]; R_out[2] = zn[0];
    R_out[3] = xn[1]; R_out[4] = yn[1]; R_out[5] = zn[1];
    R_out[6] = xn[2]; R_out[7] = yn[2]; R_out[8] = zn[2];
}

static float gnc_atm_rho(float alt_m) {
    float h = (alt_m > 0.0f) ? alt_m : 0.0f;
    return 1.225f * expf(-h / 8500.0f);
}

static float gnc_smoothstep(float edge0, float edge1, float x) {
    float span = edge1 - edge0;
    if (fabsf(span) < 1e-6f) {
        return (x >= edge1) ? 1.0f : 0.0f;
    }
    float t = gnc_clampf((x - edge0) / span, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

/* Analytical symmetric 3x3 inverse with diagonal regularization fallback */
static int gnc_inv_sym3(const float A[3][3], float inv[3][3]) {
    float a00 = A[0][0], a01 = A[0][1], a02 = A[0][2];
    float a11 = A[1][1], a12 = A[1][2], a22 = A[2][2];

    float c00 = a11 * a22 - a12 * a12;
    float c01 = -(a01 * a22 - a12 * a02);
    float c02 = a01 * a12 - a11 * a02;
    float c11 = a00 * a22 - a02 * a02;
    float c12 = -(a00 * a12 - a01 * a02);
    float c22 = a00 * a11 - a01 * a01;

    float det = a00 * c00 + a01 * c01 + a02 * c02;
    if (!isfinite(det) || fabsf(det) < 1e-18f) {
        /* Fallback diagonal Tikhonov inverse for degenerate S */
        float d0 = (a00 > 1e-9f) ? a00 : 1e-9f;
        float d1 = (a11 > 1e-9f) ? a11 : 1e-9f;
        float d2 = (a22 > 1e-9f) ? a22 : 1e-9f;
        memset(inv, 0, 9U * sizeof(float));
        inv[0][0] = 1.0f / d0;
        inv[1][1] = 1.0f / d1;
        inv[2][2] = 1.0f / d2;
        return 0;
    }
    float idet = 1.0f / det;
    inv[0][0] = c00 * idet;
    inv[0][1] = c01 * idet;
    inv[0][2] = c02 * idet;
    inv[1][0] = c01 * idet;
    inv[1][1] = c11 * idet;
    inv[1][2] = c12 * idet;
    inv[2][0] = c02 * idet;
    inv[2][1] = c12 * idet;
    inv[2][2] = c22 * idet;
    return 1;
}

/* --------------------------------------------------------------------------
 * 1. Cascaded 2-Stage RBJ Direct Form II Transposed Bending Notch Filter
 * -------------------------------------------------------------------------- */
static void biquad_notch_init(r5f_biquad_notch_t *bq, double fs_hz, double f0_hz, double q) {
    memset(bq, 0, sizeof(*bq));
    if (!isfinite(fs_hz) || fs_hz <= 1.0) {
        fs_hz = (double)R5F_GNC_NOTCH_FS_DEFAULT_HZ;
    }
    if (!isfinite(f0_hz) || f0_hz <= 0.0 || f0_hz >= 0.495 * fs_hz || !isfinite(q) || q <= 0.05) {
        /* Unity bypass if frequency or Q is invalid */
        bq->b0 = 1.0f;
        return;
    }
    double w0 = 2.0 * GNC_DOUBLE_PI * f0_hz / fs_hz;
    double cw = cos(w0);
    double alpha = sin(w0) / (2.0 * q);
    double a0 = 1.0 + alpha;

    bq->b0 = (float)(1.0 / a0);
    bq->b1 = (float)((-2.0 * cw) / a0);
    bq->b2 = (float)(1.0 / a0);
    bq->a1 = (float)((-2.0 * cw) / a0);
    bq->a2 = (float)((1.0 - alpha) / a0);
}

void r5f_cascaded_notch_init(
    r5f_cascaded_notch_t *state,
    float fs_hz,
    float f1_hz,
    float q1,
    float f2_hz,
    float q2
) {
    if (state == NULL) {
        return;
    }
    float fs = (isfinite(fs_hz) && fs_hz > 1.0f) ? fs_hz : R5F_GNC_NOTCH_FS_DEFAULT_HZ;
    float f1 = (isfinite(f1_hz) && f1_hz > 0.0f) ? f1_hz : R5F_GNC_NOTCH_F1_DEFAULT_HZ;
    float q1_s = (isfinite(q1) && q1 > 0.05f) ? q1 : R5F_GNC_NOTCH_Q1_DEFAULT;
    float f2 = (isfinite(f2_hz) && f2_hz > 0.0f) ? f2_hz : R5F_GNC_NOTCH_F2_DEFAULT_HZ;
    float q2_s = (isfinite(q2) && q2 > 0.05f) ? q2 : R5F_GNC_NOTCH_Q2_DEFAULT;

    state->fs_hz = fs;
    state->f1_hz = f1;
    state->q1 = q1_s;
    state->f2_hz = f2;
    state->q2 = q2_s;

    biquad_notch_init(&state->stage[0], (double)fs, (double)f1, (double)q1_s);
    biquad_notch_init(&state->stage[1], (double)fs, (double)f2, (double)q2_s);
}

void r5f_gnc_notch_init(
    r5f_cascaded_notch_t *state,
    float fs_hz,
    float f1_hz,
    float q1,
    float f2_hz,
    float q2
) {
    r5f_cascaded_notch_init(state, fs_hz, f1_hz, q1, f2_hz, q2);
}

void r5f_gnc_notch_reset(r5f_cascaded_notch_t *state) {
    if (state == NULL) {
        return;
    }
    for (int s = 0; s < 2; ++s) {
        for (int a = 0; a < 3; ++a) {
            state->stage[s].z1[a] = 0.0f;
            state->stage[s].z2[a] = 0.0f;
        }
    }
}

void r5f_cascaded_notch_step(
    r5f_cascaded_notch_t *state,
    const float in_3vec[3],
    float out_3vec[3],
    uint32_t enabled
) {
    if (state == NULL || in_3vec == NULL || out_3vec == NULL) {
        return;
    }
    float x[3] = {
        gnc_safe_f(in_3vec[0], 0.0f),
        gnc_safe_f(in_3vec[1], 0.0f),
        gnc_safe_f(in_3vec[2], 0.0f)
    };
    if (enabled == 0U) {
        out_3vec[0] = x[0];
        out_3vec[1] = x[1];
        out_3vec[2] = x[2];
        return;
    }
    for (int s = 0; s < 2; ++s) {
        r5f_biquad_notch_t *bq = &state->stage[s];
        const float b0 = bq->b0;
        const float b1 = bq->b1;
        const float b2 = bq->b2;
        const float a1 = bq->a1;
        const float a2 = bq->a2;
        for (int a = 0; a < 3; ++a) {
            float u = x[a];
            float y = b0 * u + bq->z1[a];
            float z1_next = b1 * u - a1 * y + bq->z2[a];
            float z2_next = b2 * u - a2 * y;
            if (!isfinite(y) || !isfinite(z1_next) || !isfinite(z2_next)) {
                y = u;
                z1_next = 0.0f;
                z2_next = 0.0f;
            }
            bq->z1[a] = z1_next;
            bq->z2[a] = z2_next;
            x[a] = y;
        }
    }
    out_3vec[0] = x[0];
    out_3vec[1] = x[1];
    out_3vec[2] = x[2];
}

void r5f_gnc_notch_step(
    r5f_cascaded_notch_t *state,
    const float in_3vec[3],
    float out_3vec[3],
    uint32_t enabled
) {
    r5f_cascaded_notch_step(state, in_3vec, out_3vec, enabled);
}

/* --------------------------------------------------------------------------
 * 2. Innovation-Clamped Adaptive 15-State SO(3) Navigation Filter
 * -------------------------------------------------------------------------- */
static void nav_default_params(r5f_nav_params_t *p) {
    memset(p, 0, sizeof(*p));
    p->huber_k = 3.0f;
    p->anneal_r0 = 16.0f;
    p->anneal_tau_s = 2.4f;
    p->accel_noise_mps2 = 0.05f;
    p->arw_dps_sqrt_hz = 0.005f;
    p->rrw_dps_sqrt_s = 1e-5f;
    p->ba0_std = 0.002f;
    p->bg0_std = 3e-5f;
    p->aiding_decim = 2U;
    p->use_innovation_clamp = 1U;
}

void r5f_nav_clamped_init(
    r5f_nav_clamped_t *nav,
    const float p0[3],
    const float v0[3],
    const float R0[9],
    const r5f_nav_params_t *params
) {
    if (nav == NULL) {
        return;
    }
    memset(nav, 0, sizeof(*nav));
    if (params != NULL) {
        nav->params = *params;
    } else {
        nav_default_params(&nav->params);
    }
    if (nav->params.aiding_decim == 0U) {
        nav->params.aiding_decim = 2U;
    }
    if (!isfinite(nav->params.huber_k) || nav->params.huber_k <= 0.1f) {
        nav->params.huber_k = 3.0f;
    }
    if (!isfinite(nav->params.anneal_r0) || nav->params.anneal_r0 < 1.0f) {
        nav->params.anneal_r0 = 16.0f;
    }
    if (!isfinite(nav->params.anneal_tau_s) || nav->params.anneal_tau_s <= 0.05f) {
        nav->params.anneal_tau_s = 2.4f;
    }

    if (p0 != NULL) {
        nav->p[0] = gnc_safe_f(p0[0], 0.0f);
        nav->p[1] = gnc_safe_f(p0[1], 0.0f);
        nav->p[2] = gnc_safe_f(p0[2], 0.0f);
    }
    if (v0 != NULL) {
        nav->v[0] = gnc_safe_f(v0[0], 0.0f);
        nav->v[1] = gnc_safe_f(v0[1], 0.0f);
        nav->v[2] = gnc_safe_f(v0[2], 0.0f);
    }
    if (R0 != NULL) {
        for (int i = 0; i < 9; ++i) {
            nav->R[i] = gnc_safe_f(R0[i], (i % 4 == 0) ? 1.0f : 0.0f);
        }
        gnc_orthonormalize_so3(nav->R);
    } else {
        gnc_mat3_eye(nav->R);
    }

    float ba_s = (isfinite(nav->params.ba0_std) && nav->params.ba0_std > 0.0f) ? nav->params.ba0_std : 0.002f;
    float bg_s = (isfinite(nav->params.bg0_std) && nav->params.bg0_std > 0.0f) ? nav->params.bg0_std : 3e-5f;

    for (int i = 0; i < 3; ++i) {
        nav->P[i][i]      = 0.25f * 0.25f;
        nav->P[i + 3][i + 3] = 0.18f * 0.18f;
        nav->P[i + 6][i + 6] = 0.006f * 0.006f;
        nav->P[i + 9][i + 9] = ba_s * ba_s;
        nav->P[i + 12][i + 12] = bg_s * bg_s;
    }

    nav->gnss_reacq_timer_s = 100.0f;
    nav->radalt_reacq_timer_s = 100.0f;
    nav->last_clamp_scale = 1.0f;
    nav->last_q_mult = 1.0f;
    nav->last_r_mult = 1.0f;
}

/*
 * Sparse-H full-matrix Joseph-form update for a single scalar state index `col_idx`
 * (used for 1-DOF radar altimeter col=2 and vertical Doppler col=5).
 * When vertical_only != 0, gain entries outside {2, 5, 11} are strictly zeroed.
 */
static void nav_clamped_update_scalar(
    r5f_nav_clamped_t *nav,
    int col_idx,
    float y_res,
    float r_var,
    float anneal_factor,
    int use_clamp,
    int is_reacq,
    int vertical_only
) {
    float r_a = r_var * ((anneal_factor > 1.0f) ? anneal_factor : 1.0f);
    if (!isfinite(r_a) || r_a < 1e-12f) {
        r_a = 1e-12f;
    }
    float s00 = nav->P[col_idx][col_idx] + r_a;
    if (!isfinite(s00) || s00 < 1e-12f) {
        s00 = 1e-12f;
    }
    float d_mahal = fabsf(y_res) / sqrtf(s00);
    nav->last_d_mahal = d_mahal;
    if (d_mahal > nav->max_d_mahal) {
        nav->max_d_mahal = d_mahal;
    }

    float scale = 1.0f;
    float r_eff = r_a;
    if (use_clamp && d_mahal > nav->params.huber_k) {
        scale = nav->params.huber_k / (d_mahal > 1e-9f ? d_mahal : 1e-9f);
        float inflate = 1.0f / (scale > 0.1f ? scale : 0.1f);
        if (inflate > 4.0f) {
            inflate = 4.0f;
        }
        r_eff = r_a * inflate;
        nav->last_clamp_active = 1U;
    }
    float y_eff = y_res * scale;
    nav->last_clamp_scale = scale;

    float s_eff = nav->P[col_idx][col_idx] + r_eff;
    if (!isfinite(s_eff) || s_eff < 1e-12f) {
        s_eff = 1e-12f;
    }
    float inv_s = 1.0f / s_eff;

    float K[R5F_GNC_ESKF_DIM];
    float dx[R5F_GNC_ESKF_DIM];
    for (int i = 0; i < R5F_GNC_ESKF_DIM; ++i) {
        float k_i = nav->P[i][col_idx] * inv_s;
        if (vertical_only && i != 2 && i != 5 && i != 11) {
            k_i = 0.0f;
        }
        K[i] = k_i;
        dx[i] = k_i * y_eff;
    }

    if (use_clamp && is_reacq) {
        float dp_n = gnc_norm3(&dx[0]);
        if (dp_n > 45.0f) {
            float sc = 45.0f / dp_n;
            dx[0] *= sc; dx[1] *= sc; dx[2] *= sc;
        }
        float da_n = gnc_norm3(&dx[6]);
        if (da_n > 0.03f) {
            float sc = 0.03f / da_n;
            dx[6] *= sc; dx[7] *= sc; dx[8] *= sc;
        }
    }

    float p_prev[3] = { nav->p[0], nav->p[1], nav->p[2] };
    nav->p[0] += dx[0]; nav->p[1] += dx[1]; nav->p[2] += dx[2];
    nav->v[0] += dx[3]; nav->v[1] += dx[4]; nav->v[2] += dx[5];
    float dR[9];
    gnc_rotvec_to_mat(&dx[6], dR);
    gnc_mat3_mul(nav->R, dR, nav->R);
    gnc_orthonormalize_so3(nav->R);
    nav->ba[0] += dx[9];  nav->ba[1] += dx[10]; nav->ba[2] += dx[11];
    nav->bg[0] += dx[12]; nav->bg[1] += dx[13]; nav->bg[2] += dx[14];

    /* Exact sparse Joseph form: A = (I - K H) P */
    for (int i = 0; i < R5F_GNC_ESKF_DIM; ++i) {
        float k_i = K[i];
        for (int j = 0; j < R5F_GNC_ESKF_DIM; ++j) {
            nav->tmp_a[i][j] = nav->P[i][j] - k_i * nav->P[col_idx][j];
        }
    }
    /* P = A (I - K H)^T + K r_eff K^T, symmetrized */
    for (int i = 0; i < R5F_GNC_ESKF_DIM; ++i) {
        float a_ic = nav->tmp_a[i][col_idx];
        float k_ir = K[i] * r_eff;
        for (int j = i; j < R5F_GNC_ESKF_DIM; ++j) {
            float p_ij = nav->tmp_a[i][j] - a_ic * K[j] + k_ir * K[j];
            if (!isfinite(p_ij)) {
                p_ij = (i == j) ? 1e-4f : 0.0f;
            }
            float p_ji = nav->tmp_a[j][i] - nav->tmp_a[j][col_idx] * K[i] + K[j] * r_eff * K[i];
            if (!isfinite(p_ji)) {
                p_ji = (i == j) ? 1e-4f : 0.0f;
            }
            float sym = 0.5f * (p_ij + p_ji);
            nav->P[i][j] = sym;
            nav->P[j][i] = sym;
        }
    }

    float dp[3] = { nav->p[0] - p_prev[0], nav->p[1] - p_prev[1], nav->p[2] - p_prev[2] };
    float jump = gnc_norm3(dp);
    nav->last_step_jump_m = jump;
    if (is_reacq && jump > nav->max_reacq_step_m) {
        nav->max_reacq_step_m = jump;
    }
}

/*
 * Sparse-H full-matrix Joseph-form update for 3-DOF GNSS position (cols 0, 1, 2).
 */
static void nav_clamped_update_gnss3(
    r5f_nav_clamped_t *nav,
    const float y_res[3],
    float r_var,
    float anneal_factor,
    int use_clamp,
    int is_reacq
) {
    float r_a = r_var * ((anneal_factor > 1.0f) ? anneal_factor : 1.0f);
    if (!isfinite(r_a) || r_a < 1e-12f) {
        r_a = 1e-12f;
    }
    float S[3][3];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            S[r][c] = nav->P[r][c] + ((r == c) ? r_a : 0.0f);
        }
    }
    float S_inv[3][3];
    (void)gnc_inv_sym3(S, S_inv);

    float sy[3] = {
        S_inv[0][0] * y_res[0] + S_inv[0][1] * y_res[1] + S_inv[0][2] * y_res[2],
        S_inv[1][0] * y_res[0] + S_inv[1][1] * y_res[1] + S_inv[1][2] * y_res[2],
        S_inv[2][0] * y_res[0] + S_inv[2][1] * y_res[1] + S_inv[2][2] * y_res[2]
    };
    float d2 = gnc_dot3(y_res, sy);
    float d_mahal = sqrtf((isfinite(d2) && d2 > 0.0f) ? d2 : 0.0f);
    nav->last_d_mahal = d_mahal;
    if (d_mahal > nav->max_d_mahal) {
        nav->max_d_mahal = d_mahal;
    }

    float scale = 1.0f;
    float r_eff = r_a;
    if (use_clamp && d_mahal > nav->params.huber_k) {
        scale = nav->params.huber_k / (d_mahal > 1e-9f ? d_mahal : 1e-9f);
        float inflate = 1.0f / (scale > 0.1f ? scale : 0.1f);
        if (inflate > 4.0f) {
            inflate = 4.0f;
        }
        r_eff = r_a * inflate;
        nav->last_clamp_active = 1U;
    }
    float y_eff[3] = { y_res[0] * scale, y_res[1] * scale, y_res[2] * scale };
    nav->last_clamp_scale = scale;

    float S_eff[3][3];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            S_eff[r][c] = nav->P[r][c] + ((r == c) ? r_eff : 0.0f);
        }
    }
    float Se_inv[3][3];
    (void)gnc_inv_sym3(S_eff, Se_inv);

    float K[R5F_GNC_ESKF_DIM][3];
    float dx[R5F_GNC_ESKF_DIM];
    for (int i = 0; i < R5F_GNC_ESKF_DIM; ++i) {
        float p0 = nav->P[i][0];
        float p1 = nav->P[i][1];
        float p2 = nav->P[i][2];
        float k0 = p0 * Se_inv[0][0] + p1 * Se_inv[1][0] + p2 * Se_inv[2][0];
        float k1 = p0 * Se_inv[0][1] + p1 * Se_inv[1][1] + p2 * Se_inv[2][1];
        float k2 = p0 * Se_inv[0][2] + p1 * Se_inv[1][2] + p2 * Se_inv[2][2];
        K[i][0] = k0;
        K[i][1] = k1;
        K[i][2] = k2;
        dx[i] = k0 * y_eff[0] + k1 * y_eff[1] + k2 * y_eff[2];
    }

    if (use_clamp && is_reacq) {
        float dp_n = gnc_norm3(&dx[0]);
        if (dp_n > 45.0f) {
            float sc = 45.0f / dp_n;
            dx[0] *= sc; dx[1] *= sc; dx[2] *= sc;
        }
        float da_n = gnc_norm3(&dx[6]);
        if (da_n > 0.03f) {
            float sc = 0.03f / da_n;
            dx[6] *= sc; dx[7] *= sc; dx[8] *= sc;
        }
    }

    float p_prev[3] = { nav->p[0], nav->p[1], nav->p[2] };
    nav->p[0] += dx[0]; nav->p[1] += dx[1]; nav->p[2] += dx[2];
    nav->v[0] += dx[3]; nav->v[1] += dx[4]; nav->v[2] += dx[5];
    float dR[9];
    gnc_rotvec_to_mat(&dx[6], dR);
    gnc_mat3_mul(nav->R, dR, nav->R);
    gnc_orthonormalize_so3(nav->R);
    nav->ba[0] += dx[9];  nav->ba[1] += dx[10]; nav->ba[2] += dx[11];
    nav->bg[0] += dx[12]; nav->bg[1] += dx[13]; nav->bg[2] += dx[14];

    /* Exact sparse Joseph form: A = (I - K H) P */
    for (int i = 0; i < R5F_GNC_ESKF_DIM; ++i) {
        float k0 = K[i][0], k1 = K[i][1], k2 = K[i][2];
        for (int j = 0; j < R5F_GNC_ESKF_DIM; ++j) {
            nav->tmp_a[i][j] = nav->P[i][j]
                             - (k0 * nav->P[0][j] + k1 * nav->P[1][j] + k2 * nav->P[2][j]);
        }
    }
    /* P = A (I - K H)^T + K (r_eff * I_3) K^T, symmetrized */
    for (int i = 0; i < R5F_GNC_ESKF_DIM; ++i) {
        float a0 = nav->tmp_a[i][0], a1 = nav->tmp_a[i][1], a2 = nav->tmp_a[i][2];
        float ki0 = K[i][0], ki1 = K[i][1], ki2 = K[i][2];
        for (int j = i; j < R5F_GNC_ESKF_DIM; ++j) {
            float p_ij = nav->tmp_a[i][j]
                       - (a0 * K[j][0] + a1 * K[j][1] + a2 * K[j][2])
                       + r_eff * (ki0 * K[j][0] + ki1 * K[j][1] + ki2 * K[j][2]);
            float p_ji = nav->tmp_a[j][i]
                       - (nav->tmp_a[j][0] * ki0 + nav->tmp_a[j][1] * ki1 + nav->tmp_a[j][2] * ki2)
                       + r_eff * (K[j][0] * ki0 + K[j][1] * ki1 + K[j][2] * ki2);
            float sym = 0.5f * (p_ij + p_ji);
            if (!isfinite(sym)) {
                sym = (i == j) ? 1e-4f : 0.0f;
            }
            nav->P[i][j] = sym;
            nav->P[j][i] = sym;
        }
    }

    float dp[3] = { nav->p[0] - p_prev[0], nav->p[1] - p_prev[1], nav->p[2] - p_prev[2] };
    float jump = gnc_norm3(dp);
    nav->last_step_jump_m = jump;
    if (is_reacq && jump > nav->max_reacq_step_m) {
        nav->max_reacq_step_m = jump;
    }
}

/* Sparse 15x15 covariance propagation: P <- F P F^T + Q */
static void nav_propagate_cov(
    r5f_nav_clamped_t *nav,
    float dt,
    const float R_next[9],
    const float fm[3],
    const float dR[9],
    float sig_a,
    float sig_g,
    float sig_ba_rw,
    float sig_bg_rw
) {
    /* Sub-blocks of F (sparse around I_15):
     *   F[0:3, 3:6]   = dt * I_3
     *   F[3:6, 6:9]   = -R_next * [fm]_x * dt
     *   F[3:6, 9:12]  = -R_next * dt
     *   F[6:9, 6:9]   = dR^T
     *   F[6:9, 12:15] = -dt * I_3
     */
    float skew_f[9] = {
         0.0f,  -fm[2],  fm[1],
         fm[2],  0.0f,  -fm[0],
        -fm[1],  fm[0],  0.0f
    };
    float F36[9];
    gnc_mat3_mul(R_next, skew_f, F36);
    for (int i = 0; i < 9; ++i) {
        F36[i] *= -dt;
    }
    float F39[9];
    for (int i = 0; i < 9; ++i) {
        F39[i] = -R_next[i] * dt;
    }
    float F66[9];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            F66[r * 3 + c] = dR[c * 3 + r];
        }
    }

    /* Step 1: tmp_a = F * P */
    for (int j = 0; j < R5F_GNC_ESKF_DIM; ++j) {
        for (int i = 0; i < 3; ++i) {
            nav->tmp_a[i][j] = nav->P[i][j] + dt * nav->P[i + 3][j];
        }
        for (int i = 0; i < 3; ++i) {
            int r3 = i * 3;
            nav->tmp_a[i + 3][j] = nav->P[i + 3][j]
                + F36[r3 + 0] * nav->P[6][j] + F36[r3 + 1] * nav->P[7][j] + F36[r3 + 2] * nav->P[8][j]
                + F39[r3 + 0] * nav->P[9][j] + F39[r3 + 1] * nav->P[10][j] + F39[r3 + 2] * nav->P[11][j];
        }
        for (int i = 0; i < 3; ++i) {
            int r3 = i * 3;
            nav->tmp_a[i + 6][j] =
                F66[r3 + 0] * nav->P[6][j] + F66[r3 + 1] * nav->P[7][j] + F66[r3 + 2] * nav->P[8][j]
                - dt * nav->P[i + 12][j];
        }
        for (int i = 9; i < R5F_GNC_ESKF_DIM; ++i) {
            nav->tmp_a[i][j] = nav->P[i][j];
        }
    }

    /* Step 2: P = tmp_a * F^T + Q */
    for (int i = 0; i < R5F_GNC_ESKF_DIM; ++i) {
        for (int j = 0; j < 3; ++j) {
            nav->P[i][j] = nav->tmp_a[i][j] + dt * nav->tmp_a[i][j + 3];
        }
        for (int j = 0; j < 3; ++j) {
            int r3 = j * 3;
            nav->P[i][j + 3] = nav->tmp_a[i][j + 3]
                + nav->tmp_a[i][6] * F36[r3 + 0] + nav->tmp_a[i][7] * F36[r3 + 1] + nav->tmp_a[i][8] * F36[r3 + 2]
                + nav->tmp_a[i][9] * F39[r3 + 0] + nav->tmp_a[i][10] * F39[r3 + 1] + nav->tmp_a[i][11] * F39[r3 + 2];
        }
        for (int j = 0; j < 3; ++j) {
            int r3 = j * 3;
            nav->P[i][j + 6] =
                nav->tmp_a[i][6] * F66[r3 + 0] + nav->tmp_a[i][7] * F66[r3 + 1] + nav->tmp_a[i][8] * F66[r3 + 2]
                - dt * nav->tmp_a[i][j + 12];
        }
        for (int j = 9; j < R5F_GNC_ESKF_DIM; ++j) {
            nav->P[i][j] = nav->tmp_a[i][j];
        }
    }

    float q_v  = sig_a * sig_a * dt;
    float q_a  = sig_g * sig_g * dt;
    float q_ba = sig_ba_rw * sig_ba_rw * dt;
    float q_bg = sig_bg_rw * sig_bg_rw * dt;
    for (int i = 0; i < 3; ++i) {
        nav->P[i + 3][i + 3]   += q_v;
        nav->P[i + 6][i + 6]   += q_a;
        nav->P[i + 9][i + 9]   += q_ba;
        nav->P[i + 12][i + 12] += q_bg;
    }

    /* Enforce symmetry for numerical hygiene */
    for (int i = 0; i < R5F_GNC_ESKF_DIM; ++i) {
        for (int j = i + 1; j < R5F_GNC_ESKF_DIM; ++j) {
            float sym = 0.5f * (nav->P[i][j] + nav->P[j][i]);
            nav->P[i][j] = sym;
            nav->P[j][i] = sym;
        }
    }
}

void r5f_nav_clamped_step(
    r5f_nav_clamped_t *nav,
    float dt_s,
    const float w_meas_rads[3],
    const float f_meas_mps2[3],
    const float gnss_pos_m[3],
    uint32_t gnss_valid,
    float radalt_m,
    uint32_t radalt_valid,
    float raddop_vz_mps,
    uint32_t raddop_valid
) {
    if (nav == NULL || w_meas_rads == NULL || f_meas_mps2 == NULL) {
        return;
    }
    float dt = gnc_clampf(dt_s, 1e-5f, 1.0f);
    float w_in[3] = {
        gnc_safe_f(w_meas_rads[0], 0.0f),
        gnc_safe_f(w_meas_rads[1], 0.0f),
        gnc_safe_f(w_meas_rads[2], 0.0f)
    };
    float f_in[3] = {
        gnc_safe_f(f_meas_mps2[0], 0.0f),
        gnc_safe_f(f_meas_mps2[1], 0.0f),
        gnc_safe_f(f_meas_mps2[2], R5F_GNC_G0)
    };

    nav->step_count++;
    nav->gnss_reacq_timer_s = fminf(nav->gnss_reacq_timer_s + dt, 100.0f);
    nav->radalt_reacq_timer_s = fminf(nav->radalt_reacq_timer_s + dt, 100.0f);

    /* Push into adaptive Q/R ring buffer */
    uint32_t head = nav->buf_head % R5F_GNC_RING_LEN;
    nav->f_buf[head][0] = f_in[0];
    nav->f_buf[head][1] = f_in[1];
    nav->f_buf[head][2] = f_in[2];
    nav->w_buf[head][0] = w_in[0];
    nav->w_buf[head][1] = w_in[1];
    nav->w_buf[head][2] = w_in[2];
    nav->buf_head = (head + 1U) % R5F_GNC_RING_LEN;
    if (nav->buf_count < R5F_GNC_RING_LEN) {
        nav->buf_count++;
    }

    /* Strapdown midpoint propagation */
    float wm[3] = { w_in[0] - nav->bg[0], w_in[1] - nav->bg[1], w_in[2] - nav->bg[2] };
    float fm[3] = { f_in[0] - nav->ba[0], f_in[1] - nav->ba[1], f_in[2] - nav->ba[2] };
    float w_dt[3] = { wm[0] * dt, wm[1] * dt, wm[2] * dt };
    float dR[9];
    gnc_rotvec_to_mat(w_dt, dR);
    float R_next[9];
    gnc_mat3_mul(nav->R, dR, R_next);
    gnc_orthonormalize_so3(R_next);

    float rf0[3], rf1[3];
    gnc_mat3_mul_vec(nav->R, fm, rf0);
    gnc_mat3_mul_vec(R_next, fm, rf1);
    float a_w[3] = {
        0.5f * (rf0[0] + rf1[0]),
        0.5f * (rf0[1] + rf1[1]),
        0.5f * (rf0[2] + rf1[2]) - R5F_GNC_G0
    };
    float v_next[3] = {
        nav->v[0] + a_w[0] * dt,
        nav->v[1] + a_w[1] * dt,
        nav->v[2] + a_w[2] * dt
    };
    float p_next[3] = {
        nav->p[0] + 0.5f * (nav->v[0] + v_next[0]) * dt,
        nav->p[1] + 0.5f * (nav->v[1] + v_next[1]) * dt,
        nav->p[2] + 0.5f * (nav->v[2] + v_next[2]) * dt
    };
    nav->p[0] = p_next[0]; nav->p[1] = p_next[1]; nav->p[2] = p_next[2];
    nav->v[0] = v_next[0]; nav->v[1] = v_next[1]; nav->v[2] = v_next[2];
    memcpy(nav->R, R_next, sizeof(R_next));

    /* Adaptive vibration/shock Q/R inflation */
    float q_mult = 1.0f;
    float r_mult = 1.0f;
    if (nav->buf_count >= 8U) {
        float n_inv = 1.0f / (float)nav->buf_count;
        float f_sum = 0.0f, w_sum = 0.0f, f_pk = 0.0f;
        for (uint32_t k = 0; k < nav->buf_count; ++k) {
            float fn = gnc_norm3(nav->f_buf[k]);
            float wn = gnc_norm3(nav->w_buf[k]);
            f_sum += fn;
            w_sum += wn;
            float dev = fabsf(fn - R5F_GNC_G0);
            if (dev > f_pk) {
                f_pk = dev;
            }
        }
        float f_mean = f_sum * n_inv;
        float w_mean = w_sum * n_inv;
        float f_var = 0.0f, w_var = 0.0f;
        for (uint32_t k = 0; k < nav->buf_count; ++k) {
            float df = gnc_norm3(nav->f_buf[k]) - f_mean;
            float dw = gnc_norm3(nav->w_buf[k]) - w_mean;
            f_var += df * df;
            w_var += dw * dw;
        }
        float f_std = sqrtf(f_var * n_inv);
        float w_std = sqrtf(w_var * n_inv);
        q_mult = gnc_clampf(
            1.0f + 0.75f * fmaxf(0.0f, f_std - 0.35f) + 0.22f * fmaxf(0.0f, f_pk - 2.5f),
            1.0f,
            24.0f
        );
        r_mult = gnc_clampf(
            1.0f + 1.05f * fmaxf(0.0f, f_std - 0.40f) + 1.25f * fmaxf(0.0f, w_std - 0.12f),
            1.0f,
            30.0f
        );
    }
    nav->last_q_mult = q_mult;
    nav->last_r_mult = r_mult;

    float sig_a = fmaxf(nav->params.accel_noise_mps2, 0.005f) * q_mult;
    float sig_g = fmaxf(nav->params.arw_dps_sqrt_hz * R5F_GNC_DEG2RAD * 3.0f, 5e-5f) * q_mult;
    float sig_bg_rw = fmaxf(nav->params.rrw_dps_sqrt_s * R5F_GNC_DEG2RAD, 1e-7f);
    nav_propagate_cov(nav, dt, nav->R, fm, dR, sig_a, sig_g, 2e-5f, sig_bg_rw);

    nav->last_step_jump_m = 0.0f;
    nav->last_clamp_scale = 1.0f;
    nav->last_clamp_active = 0U;
    nav->last_reacq_active = 0U;

    const int use_clamp = (nav->params.use_innovation_clamp != 0U);
    const uint32_t decim = (nav->params.aiding_decim > 0U) ? nav->params.aiding_decim : 2U;

    /* Track plasma blackout transitions */
    if (!gnss_valid || gnss_pos_m == NULL) {
        nav->in_blackout = 1U;
    } else if (nav->in_blackout) {
        nav->in_blackout = 0U;
        nav->gnss_reacq_timer_s = 0.0f;
        nav->reacq_events++;
    }

    /* 1) GNSS position update (decimated, e.g. 5 Hz) with progressive annealing */
    if (gnss_valid && gnss_pos_m != NULL && (nav->step_count % decim) == 0U) {
        float g_ok = isfinite(gnss_pos_m[0]) && isfinite(gnss_pos_m[1]) && isfinite(gnss_pos_m[2]);
        if (g_ok) {
            int is_reacq = (nav->gnss_reacq_timer_s < 12.0f);
            if (is_reacq) {
                nav->last_reacq_active = 1U;
            }
            float anneal = (use_clamp && is_reacq)
                ? (1.0f + (nav->params.anneal_r0 - 1.0f) * expf(-nav->gnss_reacq_timer_s / nav->params.anneal_tau_s))
                : 1.0f;
            float y_res[3] = {
                gnss_pos_m[0] - nav->p[0],
                gnss_pos_m[1] - nav->p[1],
                gnss_pos_m[2] - nav->p[2]
            };
            float sig_gnss = 0.8f * r_mult;
            nav_clamped_update_gnss3(nav, y_res, sig_gnss * sig_gnss, anneal, use_clamp, is_reacq);
        }
    }

    /* 2) Terminal vertical-only radar altimeter and vertical Doppler lock */
    if (radalt_valid && isfinite(radalt_m)) {
        if (!nav->radalt_locked) {
            nav->radalt_locked = 1U;
            nav->radalt_reacq_timer_s = 0.0f;
            nav->reacq_events++;
        }
        if ((nav->step_count % decim) == 0U) {
            int is_reacq = (nav->radalt_reacq_timer_s < 8.0f);
            if (is_reacq) {
                nav->last_reacq_active = 1U;
            }
            float anneal = (use_clamp && is_reacq)
                ? (1.0f + (nav->params.anneal_r0 - 1.0f) * expf(-nav->radalt_reacq_timer_s / nav->params.anneal_tau_s))
                : 1.0f;
            float sig_alt = 2.0f * r_mult;
            nav_clamped_update_scalar(
                nav, 2, radalt_m - nav->p[2], sig_alt * sig_alt,
                anneal, use_clamp, is_reacq, 1
            );
            if (raddop_valid && isfinite(raddop_vz_mps)) {
                float sig_vz = 0.7f * r_mult;
                nav_clamped_update_scalar(
                    nav, 5, raddop_vz_mps - nav->v[2], sig_vz * sig_vz,
                    anneal, use_clamp, is_reacq, 1
                );
            }
        }
    }
}

/* --------------------------------------------------------------------------
 * 3. Unified Booster RTLS Flight Computer (Notch + Nav + Aero/TVC Guidance)
 * -------------------------------------------------------------------------- */
void r5f_gnc_fc_default_config(r5f_gnc_fc_config_t *cfg) {
    if (cfg == NULL) {
        return;
    }
    memset(cfg, 0, sizeof(*cfg));
    cfg->pad_pos[0] = -64900.0f;
    cfg->pad_pos[1] = -8800.0f;
    cfg->pad_pos[2] = 0.0f;
    cfg->mass_dry_kg = 25000.0f;
    cfg->mass_prop0_kg = 22000.0f;
    cfg->isp_s = 288.0f;
    cfg->t_max_mps2 = 36.0f;
    cfg->t_min_mps2 = 1.5f;
    cfg->cda_m2 = 32.0f;
    cfg->cl_max_m2 = 18.0f;
    cfg->max_aoa_deg = 18.0f;
    cfg->qbar_glide_pa = 1500.0f;
    cfg->blend_top_m = 3500.0f;
    cfg->blend_bot_m = 800.0f;
    cfg->max_gimbal_deg = 14.0f;
    cfg->max_gimbal_rate_dps = 35.0f;
    cfg->max_fin_deg = 20.0f;
    cfg->kr_att = 5.2f;
    cfg->kw_rate = 3.8f;
    cfg->max_alpha = 2.4f;
    cfg->notch_fs_hz = R5F_GNC_NOTCH_FS_DEFAULT_HZ;
    cfg->notch_f1_hz = R5F_GNC_NOTCH_F1_DEFAULT_HZ;
    cfg->notch_q1 = R5F_GNC_NOTCH_Q1_DEFAULT;
    cfg->notch_f2_hz = R5F_GNC_NOTCH_F2_DEFAULT_HZ;
    cfg->notch_q2 = R5F_GNC_NOTCH_Q2_DEFAULT;
    cfg->aero_glide_enabled = 1U;
    cfg->flex_notch_enabled = 1U;
    nav_default_params(&cfg->nav);
}

void r5f_gnc_fc_init(
    r5f_gnc_fc_t *fc,
    const r5f_gnc_fc_config_t *cfg,
    const float p0[3],
    const float v0[3],
    const float R0[9]
) {
    if (fc == NULL) {
        return;
    }
    memset(fc, 0, sizeof(*fc));
    if (cfg != NULL) {
        fc->cfg = *cfg;
    } else {
        r5f_gnc_fc_default_config(&fc->cfg);
    }
    r5f_cascaded_notch_init(
        &fc->notch,
        fc->cfg.notch_fs_hz,
        fc->cfg.notch_f1_hz,
        fc->cfg.notch_q1,
        fc->cfg.notch_f2_hz,
        fc->cfg.notch_q2
    );
    r5f_nav_clamped_init(&fc->nav, p0, v0, R0, &fc->cfg.nav);
    fc->last_phase = R5F_GNC_PHASE_FLIP_INIT;
    fc->initialized = 1U;
}

void r5f_gnc_fc_step(
    r5f_gnc_fc_t *fc,
    const r5f_gnc_fc_input_t *in,
    r5f_gnc_fc_output_t *out
) {
    if (fc == NULL || in == NULL || out == NULL) {
        return;
    }
    if (!fc->initialized) {
        r5f_gnc_fc_init(fc, NULL, NULL, NULL, NULL);
    }
    memset(out, 0, sizeof(*out));

    const float dt = gnc_clampf(in->dt_s, 1e-5f, 1.0f);
    const float t_cur = gnc_safe_f(in->t_cur_s, 0.0f);
    const float mass_prop = fmaxf(gnc_safe_f(in->mass_prop_kg, 0.0f), 0.0f);
    const float m_tot = fmaxf(fc->cfg.mass_dry_kg + mass_prop, 1.0f);

    float w_meas[3] = {
        gnc_safe_f(in->w_meas_rads[0], 0.0f),
        gnc_safe_f(in->w_meas_rads[1], 0.0f),
        gnc_safe_f(in->w_meas_rads[2], 0.0f)
    };
    float f_meas[3] = {
        gnc_safe_f(in->f_meas_mps2[0], 0.0f),
        gnc_safe_f(in->f_meas_mps2[1], 0.0f),
        gnc_safe_f(in->f_meas_mps2[2], R5F_GNC_G0)
    };
    float w_ref[3] = {
        gnc_safe_f(in->w_ref_rads[0], 0.0f),
        gnc_safe_f(in->w_ref_rads[1], 0.0f),
        gnc_safe_f(in->w_ref_rads[2], 0.0f)
    };
    float R_ref[9];
    for (int i = 0; i < 9; ++i) {
        R_ref[i] = gnc_safe_f(in->R_ref[i], (i % 4 == 0) ? 1.0f : 0.0f);
    }
    gnc_orthonormalize_so3(R_ref);

    /* 1) Navigation state update (or pass-through of caller's external estimate) */
    float p_hat[3], v_hat[3], R_hat[9];
    if (in->use_external_nav) {
        p_hat[0] = gnc_safe_f(in->ext_p_hat[0], 0.0f);
        p_hat[1] = gnc_safe_f(in->ext_p_hat[1], 0.0f);
        p_hat[2] = gnc_safe_f(in->ext_p_hat[2], 0.0f);
        v_hat[0] = gnc_safe_f(in->ext_v_hat[0], 0.0f);
        v_hat[1] = gnc_safe_f(in->ext_v_hat[1], 0.0f);
        v_hat[2] = gnc_safe_f(in->ext_v_hat[2], 0.0f);
        for (int i = 0; i < 9; ++i) {
            R_hat[i] = gnc_safe_f(in->ext_R_hat[i], (i % 4 == 0) ? 1.0f : 0.0f);
        }
        gnc_orthonormalize_so3(R_hat);
    } else {
        r5f_nav_clamped_step(
            &fc->nav,
            dt,
            w_meas,
            f_meas,
            in->gnss_pos_m,
            in->gnss_valid,
            in->radalt_m,
            in->radalt_valid,
            in->raddop_vz_mps,
            in->raddop_valid
        );
        p_hat[0] = fc->nav.p[0]; p_hat[1] = fc->nav.p[1]; p_hat[2] = fc->nav.p[2];
        v_hat[0] = fc->nav.v[0]; v_hat[1] = fc->nav.v[1]; v_hat[2] = fc->nav.v[2];
        memcpy(R_hat, fc->nav.R, sizeof(R_hat));
    }

    /* 2) Cascaded 14.2/23.8 Hz structural-bending notch on rate feedback */
    uint32_t notch_en = (fc->cfg.flex_notch_enabled != 0U && in->notch_enabled != 0U) ? 1U : 0U;
    float w_notched[3];
    r5f_cascaded_notch_step(&fc->notch, w_meas, w_notched, notch_en);
    float w_in_mag = gnc_norm3(w_meas);
    float w_out_mag = gnc_norm3(w_notched);
    uint8_t notch_atten_flag = (notch_en && w_in_mag > 1e-4f && w_out_mag < 0.90f * w_in_mag) ? 1U : 0U;

    /* 3) Estimated-state guidance law (Aero-Gridfin Glide + C1 Blended TVC Hover-Slam) */
    const float pad_z = fc->cfg.pad_pos[2];
    const float alt_hat = p_hat[2] - pad_z;
    const float spd_hat = gnc_norm3(v_hat);
    const float inv_spd = 1.0f / fmaxf(spd_hat, 1e-6f);
    const float v_hat_dir[3] = { v_hat[0] * inv_spd, v_hat[1] * inv_spd, v_hat[2] * inv_spd };
    const float rho_hat = gnc_atm_rho(alt_hat);
    const float qbar_hat = 0.5f * rho_hat * spd_hat * spd_hat;
    const float drag_coeff = (qbar_hat * fc->cfg.cda_m2) / m_tot;
    const float a_drag_hat[3] = {
        -drag_coeff * v_hat_dir[0],
        -drag_coeff * v_hat_dir[1],
        -drag_coeff * v_hat_dir[2]
    };

    float t_cmd = 0.0f;
    float w_aero = 0.0f;
    float w_tvc = 1.0f;
    float fin_cmd_deg = 0.0f;
    float fin_dir_xy[2] = { 0.0f, 0.0f };
    float R_des[9];
    memcpy(R_des, R_ref, sizeof(R_des));
    uint32_t phase = R5F_GNC_PHASE_FLIP_INIT;

    if (t_cur < 5.0f) {
        phase = R5F_GNC_PHASE_FLIP_INIT;
        w_aero = 0.0f;
        w_tvc = 0.2f;
        t_cmd = 0.0f;
        memcpy(R_des, R_ref, sizeof(R_des));
    } else if (t_cur < 45.0f) {
        phase = R5F_GNC_PHASE_BOOSTBACK;
        w_aero = 0.0f;
        w_tvc = 1.0f;
        float a_bb[3] = {
            (-445.0f - v_hat[0]) * 0.16f,
            (-60.4f - v_hat[1]) * 0.16f,
            0.0f
        };
        float am = gnc_norm3(a_bb);
        if (am > 22.0f) {
            float sc = 22.0f / am;
            a_bb[0] *= sc; a_bb[1] *= sc;
        }
        t_cmd = gnc_clampf(gnc_norm3(a_bb), 0.0f, fc->cfg.t_max_mps2);
        if (t_cmd > 0.4f) {
            float zd[3] = { a_bb[0] / t_cmd, a_bb[1] / t_cmd, a_bb[2] / t_cmd };
            gnc_align_z_axis(R_hat, zd, R_des);
        }
    } else if (t_cur < 100.0f) {
        phase = R5F_GNC_PHASE_EXO_COAST;
        w_aero = 0.0f;
        w_tvc = 0.0f;
        t_cmd = 0.0f;
        memcpy(R_des, R_ref, sizeof(R_des));
    } else if (t_cur < 155.0f) {
        phase = R5F_GNC_PHASE_ENTRY_BURN;
        w_aero = 0.0f;
        w_tvc = 1.0f;
        float a_cmd[3] = { -v_hat_dir[0] * 5.2f, -v_hat_dir[1] * 5.2f, -v_hat_dir[2] * 5.2f };
        t_cmd = gnc_clampf(gnc_norm3(a_cmd), 0.0f, fc->cfg.t_max_mps2);
        if (t_cmd > 0.4f) {
            float zd[3] = { a_cmd[0] / t_cmd, a_cmd[1] / t_cmd, a_cmd[2] / t_cmd };
            gnc_align_z_axis(R_hat, zd, R_des);
        }
    } else if (fc->cfg.aero_glide_enabled && alt_hat >= fc->cfg.blend_top_m && qbar_hat <= fc->cfg.qbar_glide_pa) {
        phase = R5F_GNC_PHASE_ATM_ENTRY_COAST;
        w_aero = gnc_clampf(qbar_hat / fmaxf(fc->cfg.qbar_glide_pa, 1.0f), 0.0f, 1.0f);
        w_tvc = 0.0f;
        t_cmd = 0.0f;
        float retro[3] = { -v_hat_dir[0], -v_hat_dir[1], -v_hat_dir[2] };
        gnc_align_z_axis(R_hat, retro, R_des);
    } else if (fc->cfg.aero_glide_enabled && qbar_hat > fc->cfg.qbar_glide_pa && alt_hat >= fc->cfg.blend_top_m) {
        phase = R5F_GNC_PHASE_AERO_GRIDFIN_GLIDE;
        w_aero = 1.0f;
        w_tvc = 0.0f;
        t_cmd = 0.0f;
        fc->gridfin_glide_s += dt;

        float vz_down = fmaxf(-v_hat[2], 20.0f);
        float t_glide = fmaxf(1.0f, (alt_hat - fc->cfg.blend_top_m) / vz_down);
        float ex = (fc->cfg.pad_pos[0] - p_hat[0]) - v_hat[0] * t_glide;
        float ey = (fc->cfg.pad_pos[1] - p_hat[1]) - v_hat[1] * t_glide;
        float denom = t_glide * t_glide + 20.0f;
        float a_req[3] = {
            gnc_clampf(2.0f * ex / denom, -6.0f, 6.0f),
            gnc_clampf(2.0f * ey / denom, -6.0f, 6.0f),
            0.0f
        };
        float proj = gnc_dot3(a_req, v_hat_dir);
        a_req[0] -= proj * v_hat_dir[0];
        a_req[1] -= proj * v_hat_dir[1];
        a_req[2] -= proj * v_hat_dir[2];

        float l_mag = gnc_norm3(a_req);
        float l_cap = (qbar_hat * fc->cfg.cl_max_m2) / m_tot;
        if (l_mag > 0.05f && l_cap > 0.05f) {
            float aoa_frac = gnc_clampf(l_mag / l_cap, 0.0f, 1.0f);
            float sin_aoa = gnc_clampf(aoa_frac * sinf(fc->cfg.max_aoa_deg * R5F_GNC_DEG2RAD), 0.0f, 0.99f);
            float aoa_rad = asinf(sin_aoa);
            fin_cmd_deg = aoa_frac * fc->cfg.max_fin_deg;
            float l_xy = hypotf(a_req[0], a_req[1]);
            if (l_xy > 1e-6f) {
                fin_dir_xy[0] = a_req[0] / l_xy;
                fin_dir_xy[1] = a_req[1] / l_xy;
            }
            float ca = cosf(aoa_rad);
            float sa = sinf(aoa_rad);
            float zd[3] = {
                -v_hat_dir[0] * ca + (a_req[0] / l_mag) * sa,
                -v_hat_dir[1] * ca + (a_req[1] / l_mag) * sa,
                -v_hat_dir[2] * ca + (a_req[2] / l_mag) * sa
            };
            gnc_align_z_axis(R_hat, zd, R_des);
        } else {
            float retro[3] = { -v_hat_dir[0], -v_hat_dir[1], -v_hat_dir[2] };
            gnc_align_z_axis(R_hat, retro, R_des);
        }
    } else {
        if (fc->cfg.aero_glide_enabled) {
            w_tvc = gnc_smoothstep(fc->cfg.blend_top_m, fc->cfg.blend_bot_m, alt_hat);
            float q_auth = gnc_clampf(qbar_hat / 4000.0f, 0.0f, 1.0f);
            w_aero = (1.0f - w_tvc) * q_auth;
            phase = (w_tvc < 0.95f) ? R5F_GNC_PHASE_BLENDED_TRANSITION : R5F_GNC_PHASE_TERMINAL_HOVERSLAM;
        } else {
            w_tvc = 1.0f;
            w_aero = 0.0f;
            phase = (alt_hat >= fc->cfg.blend_top_m) ? R5F_GNC_PHASE_TVC_ONLY_GLIDE : R5F_GNC_PHASE_TERMINAL_HOVERSLAM;
        }

        if (!fc->cfg.aero_glide_enabled && alt_hat >= fc->cfg.blend_top_m) {
            float vz_down = fmaxf(-v_hat[2], 20.0f);
            float t_glide = fmaxf(1.0f, (alt_hat - fc->cfg.blend_top_m) / vz_down);
            float ex = (fc->cfg.pad_pos[0] - p_hat[0]) - v_hat[0] * t_glide;
            float ey = (fc->cfg.pad_pos[1] - p_hat[1]) - v_hat[1] * t_glide;
            float denom = t_glide * t_glide + 20.0f;
            float a_cmd[3] = {
                gnc_clampf(2.0f * ex / denom, -6.0f, 6.0f),
                gnc_clampf(2.0f * ey / denom, -6.0f, 6.0f),
                1.5f
            };
            t_cmd = gnc_clampf(gnc_norm3(a_cmd), fc->cfg.t_min_mps2, 12.0f);
            float an = fmaxf(gnc_norm3(a_cmd), 1e-6f);
            float zd[3] = { a_cmd[0] / an, a_cmd[1] / an, a_cmd[2] / an };
            gnc_align_z_axis(R_hat, zd, R_des);
        } else {
            float vz_d = fmaxf(-v_hat[2], 5.0f);
            const float a_net = 18.0f;
            float disc = fmaxf(0.0f, vz_d * vz_d + 2.0f * a_net * fmaxf(alt_hat, 0.0f));
            float t_go = fmaxf(1.8f, (vz_d + sqrtf(disc)) / a_net);
            float inv_tgo = 1.0f / t_go;
            float inv_tgo2 = inv_tgo * inv_tgo;
            float a_cmd[3] = {
                6.0f * (fc->cfg.pad_pos[0] - p_hat[0]) * inv_tgo2 + 4.0f * (-v_hat[0]) * inv_tgo - a_drag_hat[0],
                6.0f * (fc->cfg.pad_pos[1] - p_hat[1]) * inv_tgo2 + 4.0f * (-v_hat[1]) * inv_tgo - a_drag_hat[1],
                6.0f * (fc->cfg.pad_pos[2] - p_hat[2]) * inv_tgo2 + 4.0f * (-v_hat[2]) * inv_tgo + R5F_GNC_G0 - a_drag_hat[2]
            };

            if (w_aero > 0.05f && alt_hat > 500.0f && qbar_hat > 200.0f) {
                float a_l[3] = { a_cmd[0], a_cmd[1], 0.0f };
                float proj = gnc_dot3(a_l, v_hat_dir);
                a_l[0] -= proj * v_hat_dir[0];
                a_l[1] -= proj * v_hat_dir[1];
                a_l[2] -= proj * v_hat_dir[2];
                float lm = gnc_norm3(a_l);
                float l_cap = (qbar_hat * fc->cfg.cl_max_m2) / m_tot;
                if (lm > 0.05f) {
                    float share = fminf(1.0f, l_cap / lm) * (1.0f - 0.7f * w_tvc);
                    float a_share[3] = { a_l[0] * share, a_l[1] * share, a_l[2] * share };
                    a_cmd[0] -= a_share[0];
                    a_cmd[1] -= a_share[1];
                    a_cmd[2] -= a_share[2];
                    float s_mag = gnc_norm3(a_share);
                    fin_cmd_deg = gnc_clampf(s_mag / fmaxf(l_cap, 1e-6f), 0.0f, 1.0f) * fc->cfg.max_fin_deg;
                    float s_xy = hypotf(a_share[0], a_share[1]);
                    if (s_xy > 1e-6f) {
                        fin_dir_xy[0] = a_share[0] / s_xy;
                        fin_dir_xy[1] = a_share[1] / s_xy;
                    }
                }
            }

            if (a_cmd[2] < 0.25f * R5F_GNC_G0) {
                a_cmd[2] = 0.25f * R5F_GNC_G0;
            }
            if (alt_hat < 120.0f) {
                float max_cone_deg = 2.5f + 15.5f * gnc_clampf(alt_hat / 120.0f, 0.0f, 1.0f);
                float a_h = hypotf(a_cmd[0], a_cmd[1]);
                float a_h_cap = a_cmd[2] * tanf(max_cone_deg * R5F_GNC_DEG2RAD);
                if (a_h > a_h_cap && a_h_cap > 0.0f) {
                    float sc = a_h_cap / a_h;
                    a_cmd[0] *= sc;
                    a_cmd[1] *= sc;
                }
                if (alt_hat < 18.0f && v_hat[2] > -1.2f) {
                    if (a_cmd[2] > R5F_GNC_G0 - 1.1f) {
                        a_cmd[2] = R5F_GNC_G0 - 1.1f;
                    }
                }
            }

            float am = gnc_norm3(a_cmd);
            if (am > fc->cfg.t_max_mps2) {
                float sc = fc->cfg.t_max_mps2 / am;
                a_cmd[0] *= sc; a_cmd[1] *= sc; a_cmd[2] *= sc;
                am = fc->cfg.t_max_mps2;
            }
            float t_blend = w_tvc;
            if (alt_hat < 2400.0f && t_blend < 0.15f) {
                t_blend = 0.15f;
            }
            t_cmd = am * t_blend;
            if (t_cmd > 0.3f) {
                float inv_am = 1.0f / fmaxf(am, 1e-6f);
                float zd[3] = { a_cmd[0] * inv_am, a_cmd[1] * inv_am, a_cmd[2] * inv_am };
                gnc_align_z_axis(R_hat, zd, R_des);
            }
        }
    }

    if (mass_prop <= 1.0f) {
        t_cmd = 0.0f;
    }

    /* 4) Attitude & rate-limited TVC gimbal control using estimated R_hat + notched rate */
    float RtR[9];
    gnc_mat3_tmul(R_des, R_hat, RtR);
    float e_R[3];
    gnc_vee_so3(RtR, e_R);

    float alpha_cmd[3] = {
        gnc_clampf(-fc->cfg.kr_att * e_R[0] - fc->cfg.kw_rate * (w_notched[0] - w_ref[0]), -fc->cfg.max_alpha, fc->cfg.max_alpha),
        gnc_clampf(-fc->cfg.kr_att * e_R[1] - fc->cfg.kw_rate * (w_notched[1] - w_ref[1]), -fc->cfg.max_alpha, fc->cfg.max_alpha),
        gnc_clampf(-fc->cfg.kr_att * e_R[2] - fc->cfg.kw_rate * (w_notched[2] - w_ref[2]), -fc->cfg.max_alpha, fc->cfg.max_alpha)
    };

    float alpha_xy = hypotf(alpha_cmd[0], alpha_cmd[1]);
    float raw_gimbal_deg = (t_cmd > 0.3f)
        ? (gnc_clampf(alpha_xy / fmaxf(fc->cfg.max_alpha, 1e-6f), 0.0f, 1.0f) * fc->cfg.max_gimbal_deg)
        : 0.0f;
    float raw_rate_dps = fabsf(raw_gimbal_deg - fc->tvc_gimbal_cmd_prev_deg) / fmaxf(dt, 1e-6f);
    if (raw_rate_dps > fc->max_tvc_rate_cmd_dps) {
        fc->max_tvc_rate_cmd_dps = raw_rate_dps;
    }
    float max_dg = fc->cfg.max_gimbal_rate_dps * dt;
    float gimbal_deg = gnc_clampf(
        raw_gimbal_deg,
        fc->tvc_gimbal_cmd_prev_deg - max_dg,
        fc->tvc_gimbal_cmd_prev_deg + max_dg
    );
    fc->tvc_gimbal_cmd_prev_deg = gimbal_deg;

    float g_rad = gimbal_deg * R5F_GNC_DEG2RAD;
    float gimbal_y_rad = 0.0f;
    float gimbal_z_rad = 0.0f;
    if (alpha_xy > 1e-6f && g_rad > 0.0f) {
        gimbal_y_rad = g_rad * (alpha_cmd[1] / alpha_xy);
        gimbal_z_rad = g_rad * (alpha_cmd[0] / alpha_xy);
    }

    float f_rad = fin_cmd_deg * R5F_GNC_DEG2RAD;
    float gridfin_y_rad = f_rad * fin_dir_xy[1];
    float gridfin_z_rad = f_rad * fin_dir_xy[0];

    uint32_t phase_flags = (phase & 0xFFU);
    if (notch_atten_flag) {
        phase_flags |= R5F_GNC_PFLAG_NOTCH_ATTEN;
    }
    if (fc->nav.last_clamp_active) {
        phase_flags |= R5F_GNC_PFLAG_CLAMP_ACTIVE;
    }
    if (fc->nav.last_reacq_active) {
        phase_flags |= R5F_GNC_PFLAG_REACQ_ACTIVE;
    }
    if (fc->nav.radalt_locked) {
        phase_flags |= R5F_GNC_PFLAG_RADALT_LOCKED;
    }
    if (notch_en) {
        phase_flags |= R5F_GNC_PFLAG_NOTCH_ENABLED;
    }

    out->throttle = gnc_clampf(t_cmd / fmaxf(fc->cfg.t_max_mps2, 1e-6f), 0.0f, 1.0f);
    out->t_cmd_mps2 = t_cmd;
    out->gimbal_y_rad = gimbal_y_rad;
    out->gimbal_z_rad = gimbal_z_rad;
    out->tvc_gimbal_deg = gimbal_deg;
    out->tvc_rate_cmd_dps = raw_rate_dps;
    out->gridfin_y_rad = gridfin_y_rad;
    out->gridfin_z_rad = gridfin_z_rad;
    out->fin_defl_deg = fin_cmd_deg;
    out->w_aero_auth = w_aero;
    out->w_tvc_auth = w_tvc;
    out->alpha_cmd[0] = alpha_cmd[0];
    out->alpha_cmd[1] = alpha_cmd[1];
    out->alpha_cmd[2] = alpha_cmd[2];
    out->w_notched[0] = w_notched[0];
    out->w_notched[1] = w_notched[1];
    out->w_notched[2] = w_notched[2];
    out->p_hat[0] = p_hat[0]; out->p_hat[1] = p_hat[1]; out->p_hat[2] = p_hat[2];
    out->v_hat[0] = v_hat[0]; out->v_hat[1] = v_hat[1]; out->v_hat[2] = v_hat[2];
    memcpy(out->R_hat, R_hat, sizeof(R_hat));
    out->mahalanobis_d = fc->nav.last_d_mahal;
    out->clamp_scale = fc->nav.last_clamp_scale;
    out->step_jump_m = fc->nav.last_step_jump_m;
    out->q_mult = fc->nav.last_q_mult;
    out->r_mult = fc->nav.last_r_mult;
    out->phase = phase;
    out->phase_flags = phase_flags;
    out->notch_attenuation_flag = notch_atten_flag;
    out->clamp_active = fc->nav.last_clamp_active;
    out->reacq_active = fc->nav.last_reacq_active;

    fc->step_count++;
    fc->last_phase = phase;
}

/* --------------------------------------------------------------------------
 * 4. Closed-Loop 6-DOF Rigid-Body Booster Plant (Thrust + Drag + Fin Lift + SO(3))
 * -------------------------------------------------------------------------- */
void r5f_booster_plant_6dof_init(
    r5f_booster_plant_6dof_t *plant,
    const r5f_gnc_fc_config_t *cfg_opt,
    const float p0[3],
    const float v0[3],
    const float R0[9],
    const float w0[3],
    const float f_b0[3],
    float mass_prop0_kg,
    float radalt_lock_m
) {
    if (plant == NULL) {
        return;
    }
    memset(plant, 0, sizeof(*plant));
    if (cfg_opt != NULL) {
        plant->pad_pos[0]  = cfg_opt->pad_pos[0];
        plant->pad_pos[1]  = cfg_opt->pad_pos[1];
        plant->pad_pos[2]  = cfg_opt->pad_pos[2];
        plant->mass_dry_kg = (cfg_opt->mass_dry_kg > 1.0f) ? cfg_opt->mass_dry_kg : 25000.0f;
        plant->isp_s       = (cfg_opt->isp_s > 1.0f) ? cfg_opt->isp_s : 288.0f;
        plant->cda_m2      = (cfg_opt->cda_m2 > 0.1f) ? cfg_opt->cda_m2 : 32.0f;
        plant->cl_max_m2   = (cfg_opt->cl_max_m2 > 0.1f) ? cfg_opt->cl_max_m2 : 18.0f;
        plant->max_aoa_deg = (cfg_opt->max_aoa_deg > 0.5f) ? cfg_opt->max_aoa_deg : 18.0f;
    } else {
        plant->pad_pos[0]  = R5F_BOOSTER_LZ1_EAST_M;
        plant->pad_pos[1]  = R5F_BOOSTER_LZ1_NORTH_M;
        plant->pad_pos[2]  = R5F_BOOSTER_LZ1_UP_M;
        plant->mass_dry_kg = 25000.0f;
        plant->isp_s       = 288.0f;
        plant->cda_m2      = 32.0f;
        plant->cl_max_m2   = 18.0f;
        plant->max_aoa_deg = 18.0f;
    }
    plant->mass_prop_kg  = (isfinite(mass_prop0_kg) && mass_prop0_kg > 1.0f) ? mass_prop0_kg : 22000.0f;
    plant->radalt_lock_m = (isfinite(radalt_lock_m) && radalt_lock_m > 10.0f) ? radalt_lock_m : 3000.0f;

    if (p0 != NULL) {
        plant->p[0] = gnc_safe_f(p0[0], 0.0f);
        plant->p[1] = gnc_safe_f(p0[1], 0.0f);
        plant->p[2] = gnc_safe_f(p0[2], 0.0f);
    }
    if (v0 != NULL) {
        plant->v[0] = gnc_safe_f(v0[0], 0.0f);
        plant->v[1] = gnc_safe_f(v0[1], 0.0f);
        plant->v[2] = gnc_safe_f(v0[2], 0.0f);
    }
    if (R0 != NULL) {
        for (int i = 0; i < 9; ++i) {
            plant->R[i] = gnc_safe_f(R0[i], (i % 4 == 0) ? 1.0f : 0.0f);
        }
        gnc_orthonormalize_so3(plant->R);
    } else {
        gnc_mat3_eye(plant->R);
    }
    if (w0 != NULL) {
        plant->w[0] = gnc_safe_f(w0[0], 0.0f);
        plant->w[1] = gnc_safe_f(w0[1], 0.0f);
        plant->w[2] = gnc_safe_f(w0[2], 0.0f);
    }
    if (f_b0 != NULL) {
        plant->f_b[0] = gnc_safe_f(f_b0[0], 0.0f);
        plant->f_b[1] = gnc_safe_f(f_b0[1], 0.0f);
        plant->f_b[2] = gnc_safe_f(f_b0[2], 0.0f);
    }

    plant->agl_m = plant->p[2] - plant->pad_pos[2];
    float rho0 = gnc_atm_rho(plant->agl_m);
    float spd0 = gnc_norm3(plant->v);
    plant->qbar_pa = 0.5f * rho0 * spd0 * spd0;
    plant->tilt_true_deg = acosf(gnc_clampf(plant->R[8], -1.0f, 1.0f)) * R5F_GNC_RAD2DEG;
    plant->max_tilt_deg = plant->tilt_true_deg;
    plant->pad_miss_m = hypotf(plant->p[0] - plant->pad_pos[0], plant->p[1] - plant->pad_pos[1]);
    plant->wind_east_mps = 0.0f;
    plant->wind_north_mps = 0.0f;
    plant->thrust_scale = 1.0f;
    plant->isp_scale = 1.0f;
    plant->prop_reserve_kg = 0.0f;
    plant->landed = 0U;
    plant->active = 1U;
    plant->prop_depleted = 0U;
}

void r5f_booster_plant_6dof_set_dispersions(
    r5f_booster_plant_6dof_t *plant,
    float wind_east_mps,
    float wind_north_mps,
    float thrust_scale,
    float isp_scale,
    float prop_reserve_kg
) {
    if (plant == NULL) {
        return;
    }
    plant->wind_east_mps   = gnc_clampf(gnc_safe_f(wind_east_mps, 0.0f), -120.0f, 120.0f);
    plant->wind_north_mps  = gnc_clampf(gnc_safe_f(wind_north_mps, 0.0f), -120.0f, 120.0f);
    plant->thrust_scale    = gnc_clampf(gnc_safe_f(thrust_scale, 1.0f), 0.70f, 1.30f);
    plant->isp_scale       = gnc_clampf(gnc_safe_f(isp_scale, 1.0f), 0.70f, 1.30f);
    plant->prop_reserve_kg = gnc_clampf(gnc_safe_f(prop_reserve_kg, 0.0f), 0.0f, 9500.0f);
}

void r5f_booster_plant_6dof_step(
    r5f_booster_plant_6dof_t *plant,
    float dt_s,
    float t_cur_s,
    float t_cmd_mps2,
    const float alpha_cmd_rads2[3]
) {
    if (plant == NULL || !plant->active) {
        return;
    }
    if (plant->landed != 0U) {
        plant->v[0] = 0.0f; plant->v[1] = 0.0f; plant->v[2] = 0.0f;
        plant->w[0] = 0.0f; plant->w[1] = 0.0f; plant->w[2] = 0.0f;
        plant->f_b[0] = plant->R[6] * R5F_GNC_G0;
        plant->f_b[1] = plant->R[7] * R5F_GNC_G0;
        plant->f_b[2] = plant->R[8] * R5F_GNC_G0;
        return;
    }

    const float dt = gnc_clampf(dt_s, 1e-5f, 0.25f);
    const float ax = (alpha_cmd_rads2 != NULL) ? gnc_safe_f(alpha_cmd_rads2[0], 0.0f) : 0.0f;
    const float ay = (alpha_cmd_rads2 != NULL) ? gnc_safe_f(alpha_cmd_rads2[1], 0.0f) : 0.0f;
    const float az = (alpha_cmd_rads2 != NULL) ? gnc_safe_f(alpha_cmd_rads2[2], 0.0f) : 0.0f;

    /* 1) Midpoint SO(3) rigid-body attitude & angular rate integration */
    float w_next[3] = {
        gnc_clampf(plant->w[0] + ax * dt, -3.5f, 3.5f),
        gnc_clampf(plant->w[1] + ay * dt, -3.5f, 3.5f),
        gnc_clampf(plant->w[2] + az * dt, -3.5f, 3.5f)
    };
    float w_mid[3] = {
        0.5f * (plant->w[0] + w_next[0]),
        0.5f * (plant->w[1] + w_next[1]),
        0.5f * (plant->w[2] + w_next[2])
    };
    float rv_half[3] = { 0.5f * w_mid[0] * dt, 0.5f * w_mid[1] * dt, 0.5f * w_mid[2] * dt };

    float dR_half[9], R_mid[9], R_next[9];
    gnc_rotvec_to_mat(rv_half, dR_half);
    gnc_mat3_mul(plant->R, dR_half, R_mid);
    gnc_mat3_mul(R_mid, dR_half, R_next);
    gnc_orthonormalize_so3(R_next);

    /* 2) Exponential atmosphere drag + AoA-clamped titanium grid-fin lift + main-engine thrust
     *    Includes altitude-dependent horizontal wind-gust shear v_rel = v - v_wind(h),
     *    broadside cylinder crossflow drag, and dispersed thrust_scale / isp_scale. */
    const float m_tot = fmaxf(plant->mass_dry_kg + plant->mass_prop_kg, 1.0f);
    const float agl_prev = plant->p[2] - plant->pad_pos[2];
    const float rho_true = gnc_atm_rho(agl_prev);
    const int has_wind = (fabsf(plant->wind_east_mps) > 1e-4f) || (fabsf(plant->wind_north_mps) > 1e-4f);

    float v_rel[3] = { plant->v[0], plant->v[1], plant->v[2] };
    if (has_wind) {
        const float h_agl = fmaxf(agl_prev, 0.0f);
        const float s_hi = (h_agl > 20000.0f) ? expf(-(h_agl - 20000.0f) * (1.0f / 8000.0f)) : 1.0f;
        const float dh_jet = (h_agl - 8500.0f) * (1.0f / 3800.0f);
        const float s_jet = 1.0f + 0.30f * expf(-dh_jet * dh_jet);
        const float s_surf = (h_agl < 120.0f) ? (0.78f + 0.22f * sqrtf(h_agl * (1.0f / 120.0f))) : 1.0f;
        const float u_gust = gnc_clampf((h_agl - 20.0f) * (1.0f / 1400.0f), 0.0f, 1.0f);
        const float s_veer = 0.70f * (4.0f * u_gust * (1.0f - u_gust));
        const float w_e = s_hi * s_surf * (s_jet * plant->wind_east_mps  - s_veer * plant->wind_north_mps);
        const float w_n = s_hi * s_surf * (s_jet * plant->wind_north_mps + s_veer * plant->wind_east_mps);
        v_rel[0] -= w_e;
        v_rel[1] -= w_n;
    }

    const float spd_true = gnc_norm3(v_rel);
    const float qbar_true = 0.5f * rho_true * spd_true * spd_true;
    plant->qbar_pa = qbar_true;

    const float inv_spd = 1.0f / fmaxf(spd_true, 1e-6f);
    const float v_hat[3] = {
        v_rel[0] * inv_spd,
        v_rel[1] * inv_spd,
        v_rel[2] * inv_spd
    };
    const float u_body[3] = { R_mid[2], R_mid[5], R_mid[8] };
    const float retro[3]  = { -v_hat[0], -v_hat[1], -v_hat[2] };
    const float dot_ur    = gnc_dot3(u_body, retro);
    float cda_eff = plant->cda_m2;
    if (has_wind) {
        const float sin2_rel = gnc_clampf(1.0f - dot_ur * dot_ur, 0.0f, 1.0f);
        cda_eff = plant->cda_m2 * (1.0f + 4.8f * sin2_rel);
    }
    const float drag_k = (qbar_true * cda_eff) / m_tot;
    const float a_drag[3] = {
        -drag_k * v_hat[0],
        -drag_k * v_hat[1],
        -drag_k * v_hat[2]
    };

    float a_lift[3] = { 0.0f, 0.0f, 0.0f };
    if (qbar_true > 50.0f && spd_true > 5.0f) {
        const float sin_aoa_vec[3] = {
            u_body[0] - dot_ur * retro[0],
            u_body[1] - dot_ur * retro[1],
            u_body[2] - dot_ur * retro[2]
        };
        const float sin_aoa = gnc_norm3(sin_aoa_vec);
        const float axial_gate = has_wind ? gnc_clampf((dot_ur - 0.35f) * 2.5f, 0.0f, 1.0f) : 1.0f;
        if (sin_aoa > 1e-4f && axial_gate > 0.0f) {
            const float sin_max = fmaxf(sinf(plant->max_aoa_deg * R5F_GNC_DEG2RAD), 1e-3f);
            const float cl_alpha_area = plant->cl_max_m2 / sin_max;
            const float l_cap = (qbar_true * plant->cl_max_m2) / m_tot;
            const float l_mag = axial_gate * fminf((qbar_true * cl_alpha_area * sin_aoa) / m_tot, l_cap);
            const float inv_sa = l_mag / sin_aoa;
            a_lift[0] = sin_aoa_vec[0] * inv_sa;
            a_lift[1] = sin_aoa_vec[1] * inv_sa;
            a_lift[2] = sin_aoa_vec[2] * inv_sa;
        }
    }

    const float thr_sc = (plant->thrust_scale > 0.1f) ? plant->thrust_scale : 1.0f;
    const float isp_sc = (plant->isp_scale > 0.1f) ? plant->isp_scale : 1.0f;
    const float prop_avail = plant->mass_prop_kg - plant->prop_reserve_kg;
    float t_eff = 0.0f;
    if (prop_avail > 1.0f) {
        const float t_cap = (fabsf(thr_sc - 1.0f) > 1e-5f) ? (36.0f * thr_sc) : 60.0f;
        t_eff = gnc_clampf(t_cmd_mps2 * thr_sc, 0.0f, t_cap);
    } else if (t_cmd_mps2 > 1.0f && agl_prev > 1.5f) {
        plant->prop_depleted = 1U;
    }
    const float a_thr[3] = {
        R_mid[2] * t_eff,
        R_mid[5] * t_eff,
        R_mid[8] * t_eff
    };

    const float f_spec_w[3] = {
        a_thr[0] + a_drag[0] + a_lift[0],
        a_thr[1] + a_drag[1] + a_lift[1],
        a_thr[2] + a_drag[2] + a_lift[2]
    };
    const float a_true_w[3] = {
        f_spec_w[0],
        f_spec_w[1],
        f_spec_w[2] - R5F_GNC_G0
    };

    float v_next[3] = {
        plant->v[0] + a_true_w[0] * dt,
        plant->v[1] + a_true_w[1] * dt,
        plant->v[2] + a_true_w[2] * dt
    };
    float p_next[3] = {
        plant->p[0] + 0.5f * (plant->v[0] + v_next[0]) * dt,
        plant->p[1] + 0.5f * (plant->v[1] + v_next[1]) * dt,
        plant->p[2] + 0.5f * (plant->v[2] + v_next[2]) * dt
    };

    const float mdot = (m_tot * t_eff) / fmaxf(plant->isp_s * isp_sc * R5F_GNC_G0, 1.0f);
    plant->mass_prop_kg = fmaxf(plant->prop_reserve_kg, plant->mass_prop_kg - mdot * dt);

    /* Body-frame accelerometer specific force f_b = R_mid^T * f_spec_w */
    for (int c = 0; c < 3; ++c) {
        plant->f_b[c] = R_mid[0 + c] * f_spec_w[0]
                      + R_mid[3 + c] * f_spec_w[1]
                      + R_mid[6 + c] * f_spec_w[2];
    }

    const float agl_next = p_next[2] - plant->pad_pos[2];
    const float tilt_deg = acosf(gnc_clampf(R_next[8], -1.0f, 1.0f)) * R5F_GNC_RAD2DEG;
    plant->tilt_true_deg = tilt_deg;
    if (tilt_deg > plant->max_tilt_deg) {
        plant->max_tilt_deg = tilt_deg;
    }

    /* 3) Sub-step ground-contact touchdown interpolation & latch */
    if (agl_next <= 0.0f && t_cur_s > 20.0f) {
        const float dz = agl_prev - agl_next;
        const float frac = (agl_prev > 0.0f && dz > 1e-6f) ? gnc_clampf(agl_prev / dz, 0.0f, 1.0f) : 1.0f;
        plant->p[0] = plant->p[0] + frac * (p_next[0] - plant->p[0]);
        plant->p[1] = plant->p[1] + frac * (p_next[1] - plant->p[1]);
        plant->p[2] = plant->pad_pos[2];
        const float v_td[3] = {
            plant->v[0] + frac * (v_next[0] - plant->v[0]),
            plant->v[1] + frac * (v_next[1] - plant->v[1]),
            plant->v[2] + frac * (v_next[2] - plant->v[2])
        };
        plant->impact_speed_mps = gnc_norm3(v_td);
        plant->impact_tilt_deg  = tilt_deg;
        memcpy(plant->R, R_next, sizeof(R_next));
        plant->v[0] = 0.0f; plant->v[1] = 0.0f; plant->v[2] = 0.0f;
        plant->w[0] = 0.0f; plant->w[1] = 0.0f; plant->w[2] = 0.0f;
        plant->f_b[0] = R_next[6] * R5F_GNC_G0;
        plant->f_b[1] = R_next[7] * R5F_GNC_G0;
        plant->f_b[2] = R_next[8] * R5F_GNC_G0;
        plant->agl_m  = 0.0f;
        plant->landed = 1U;
    } else if (tilt_deg > 88.0f && t_cur_s > 245.0f) {
        memcpy(plant->p, p_next, sizeof(p_next));
        memcpy(plant->R, R_next, sizeof(R_next));
        plant->impact_speed_mps = gnc_norm3(v_next);
        plant->impact_tilt_deg  = tilt_deg;
        plant->v[0] = 0.0f; plant->v[1] = 0.0f; plant->v[2] = 0.0f;
        plant->w[0] = 0.0f; plant->w[1] = 0.0f; plant->w[2] = 0.0f;
        plant->agl_m  = fmaxf(0.0f, agl_next);
        plant->landed = 1U;
    } else {
        memcpy(plant->p, p_next, sizeof(p_next));
        memcpy(plant->v, v_next, sizeof(v_next));
        memcpy(plant->R, R_next, sizeof(R_next));
        memcpy(plant->w, w_next, sizeof(w_next));
        plant->agl_m = agl_next;
    }
    plant->pad_miss_m = hypotf(plant->p[0] - plant->pad_pos[0], plant->p[1] - plant->pad_pos[1]);
}
