/*
 * ZUBoard 1CG Stage 2 Radar — Pure ISO C99 2-Model IMM-CV/CA Filter
 * Mode 0: CV (sigma_a = 4.0 m/s^2) | Mode 1: CA (sigma_j = 150.0 m/s^3)
 * Zero heap allocation, zero libm dependency.
 */

#include "radar_tracker_internal.h"

#include <string.h>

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

