/*
 * ZUBoard 1CG Stage 1 v4 Level 2 — Strictly-Causal INT8/Q6.10 AI-IMU 1D-CNN
 *
 * Pure deterministic ISO C99 (zero heap, zero libm, zero float in neural core).
 */

#include "ai_imu_cnn.h"
#include "ai_imu_cnn_weights.h"
#include <string.h>

/* ============================================================================
 * 1. Integer Fixed-Point Helpers (Q6.10 activations, Q22 multipliers, SiLU LUT)
 * ============================================================================ */

static inline int16_t sat_i16(int32_t x) {
    if (x > 32767)  return 32767;
    if (x < -32768) return -32768;
    return (int16_t)x;
}

static inline int16_t requant_q10(int64_t acc, uint32_t mult, int32_t bias_q10) {
    int64_t prod = acc * (int64_t)mult;
    int64_t scaled;
    if (prod >= 0) {
        scaled = (prod + (1LL << (AI_IMU_RSHIFT - 1))) >> AI_IMU_RSHIFT;
    } else {
        scaled = -(((-prod) + (1LL << (AI_IMU_RSHIFT - 1))) >> AI_IMU_RSHIFT);
    }
    return sat_i16((int32_t)(scaled + (int64_t)bias_q10));
}

static inline int16_t silu_q10(int16_t x) {
    if (x <= -16384) return 0;
    if (x >= 16384)  return x;
    int32_t off = (int32_t)x + 16384;
    int32_t idx = off >> 6;
    int32_t frac = off & 63;
    int32_t y0 = (int32_t)ai_imu_silu_lut[idx];
    int32_t y1 = (int32_t)ai_imu_silu_lut[idx + 1];
    int32_t y = y0 + (((y1 - y0) * frac + 32) >> 6);
    return sat_i16(y);
}

static double cnn_sqrt(double x) {
    if (x <= 0.0) return 0.0;
    uint64_t bits = 0ULL;
    memcpy(&bits, &x, sizeof(bits));
    bits = (bits >> 1) + (1023ULL << 51);
    double y = 0.0;
    memcpy(&y, &bits, sizeof(y));
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    return y;
}

static double cnn_exp(double x) {
    static const double LN2     = 0.69314718055994530942;
    static const double INV_LN2 = 1.44269504088896340736;
    if (x > 20.0)  x = 20.0;
    if (x < -20.0) return 0.0;
    int k = (x >= 0.0) ? (int)(x * INV_LN2 + 0.5) : (int)(x * INV_LN2 - 0.5);
    double r = x - (double)k * LN2;
    double er = 1.0 + r * (1.0 + r * (0.5 + r * ((1.0 / 6.0)
              + r * ((1.0 / 24.0) + r * ((1.0 / 120.0)
              + r * ((1.0 / 720.0) + r * ((1.0 / 5040.0)
              + r * (1.0 / 40320.0))))))));
    /* Multiply by 2^k via IEEE-754 exponent adjustment */
    uint64_t scale_bits = (uint64_t)(k + 1023) << 52;
    double scale = 1.0;
    memcpy(&scale, &scale_bits, sizeof(scale));
    return er * scale;
}

static int16_t dbl_to_q10(double v) {
    double s = v * (double)AI_IMU_ACT_SCALE;
    if (s >= 32767.0)  return 32767;
    if (s <= -32768.0) return -32768;
    return (int16_t)((s >= 0.0) ? (int32_t)(s + 0.5) : (int32_t)(s - 0.5));
}

/* ============================================================================
 * 2. Causal Ring-Buffer Lifecycle & Feature Packing
 * ============================================================================ */

void ai_imu_cnn_reset(ai_imu_cnn_state_t *st) {
    memset(st, 0, sizeof(*st));
}

void ai_imu_cnn_pack_features_q10(
    const double a_meas_mps2[3],
    const double w_meas_rads[3],
    int16_t x_out_q10[AI_IMU_IN_CH]
) {
    double a_norm = cnn_sqrt(
        a_meas_mps2[0]*a_meas_mps2[0] +
        a_meas_mps2[1]*a_meas_mps2[1] +
        a_meas_mps2[2]*a_meas_mps2[2]
    );
    double w_norm = cnn_sqrt(
        w_meas_rads[0]*w_meas_rads[0] +
        w_meas_rads[1]*w_meas_rads[1] +
        w_meas_rads[2]*w_meas_rads[2]
    );
    x_out_q10[0] = dbl_to_q10(a_meas_mps2[0] * 0.1);
    x_out_q10[1] = dbl_to_q10(a_meas_mps2[1] * 0.1);
    x_out_q10[2] = dbl_to_q10((a_meas_mps2[2] - 9.80665) * 0.1);
    x_out_q10[3] = dbl_to_q10(w_meas_rads[0]);
    x_out_q10[4] = dbl_to_q10(w_meas_rads[1]);
    x_out_q10[5] = dbl_to_q10(w_meas_rads[2]);
    x_out_q10[6] = dbl_to_q10((a_norm - 9.80665) * 0.1);
    x_out_q10[7] = dbl_to_q10(w_norm);
}

void ai_imu_cnn_push_input_q10(ai_imu_cnn_state_t *st, const int16_t x_in_q10[AI_IMU_IN_CH]) {
    /* On step 0 (cold start), edge-pad r0 with initial sample matching np.pad(..., mode='edge') */
    if (st->step_count == 0U) {
        for (int s = 0; s < AI_IMU_R0_LEN; ++s) {
            for (int c = 0; c < AI_IMU_IN_CH; ++c) {
                st->r0[s][c] = x_in_q10[c];
            }
        }
        st->p0 = 0U;
    } else {
        st->p0 = (uint16_t)((st->p0 + 1U) & (AI_IMU_R0_LEN - 1U));
        for (int c = 0; c < AI_IMU_IN_CH; ++c) {
            st->r0[st->p0][c] = x_in_q10[c];
        }
    }
}

/* ============================================================================
 * 3. Strictly-Causal Dilated Conv1d Layers (4 Time-Sliceable Stages)
 * ============================================================================ */

void ai_imu_cnn_layer1_q10(ai_imu_cnn_state_t *st) {
    /* Conv1d(8 -> 48, k=5, d=1) + SiLU -> r1 */
    const uint16_t next_p1 = (st->step_count == 0U)
        ? 0U : (uint16_t)((st->p1 + 1U) & (AI_IMU_R1_LEN - 1U));
    st->p1 = next_p1;

    uint16_t taps[5];
    for (int m = 0; m < 5; ++m) {
        uint16_t lag = (uint16_t)((4 - m) * 1);
        taps[m] = (uint16_t)((st->p0 - lag) & (AI_IMU_R0_LEN - 1U));
    }

    for (int co = 0; co < AI_IMU_H1_CH; ++co) {
        int32_t acc = 0;
        const int8_t *w_co = &ai_imu_c1_w[co * (5 * AI_IMU_IN_CH)];
        for (int m = 0; m < 5; ++m) {
            const int16_t *x_t = st->r0[taps[m]];
            const int8_t *wm = &w_co[m * AI_IMU_IN_CH];
            for (int ci = 0; ci < AI_IMU_IN_CH; ++ci) {
                acc += (int32_t)wm[ci] * (int32_t)x_t[ci];
            }
        }
        st->r1[next_p1][co] = silu_q10(requant_q10((int64_t)acc, ai_imu_c1_mult[co], ai_imu_c1_b[co]));
    }
    if (st->step_count == 0U) {
        for (int s = 1; s < AI_IMU_R1_LEN; ++s) {
            memcpy(st->r1[s], st->r1[0], sizeof(st->r1[0]));
        }
    }
}

void ai_imu_cnn_layer2_q10(ai_imu_cnn_state_t *st) {
    /* Conv1d(48 -> 48, k=5, d=2) + SiLU -> r2 */
    const uint16_t next_p2 = (st->step_count == 0U)
        ? 0U : (uint16_t)((st->p2 + 1U) & (AI_IMU_R2_LEN - 1U));
    st->p2 = next_p2;

    uint16_t taps[5];
    for (int m = 0; m < 5; ++m) {
        uint16_t lag = (uint16_t)((4 - m) * 2);
        taps[m] = (uint16_t)((st->p1 - lag) & (AI_IMU_R1_LEN - 1U));
    }

    for (int co = 0; co < AI_IMU_H2_CH; ++co) {
        int32_t acc = 0;
        const int8_t *w_co = &ai_imu_c2_w[co * (5 * AI_IMU_H1_CH)];
        for (int m = 0; m < 5; ++m) {
            const int16_t *x_t = st->r1[taps[m]];
            const int8_t *wm = &w_co[m * AI_IMU_H1_CH];
            for (int ci = 0; ci < AI_IMU_H1_CH; ++ci) {
                acc += (int32_t)wm[ci] * (int32_t)x_t[ci];
            }
        }
        st->r2[next_p2][co] = silu_q10(requant_q10((int64_t)acc, ai_imu_c2_mult[co], ai_imu_c2_b[co]));
    }
    if (st->step_count == 0U) {
        for (int s = 1; s < AI_IMU_R2_LEN; ++s) {
            memcpy(st->r2[s], st->r2[0], sizeof(st->r2[0]));
        }
    }
}

void ai_imu_cnn_layer3_q10(ai_imu_cnn_state_t *st) {
    /* Conv1d(48 -> 96, k=3, d=4) + SiLU -> r3 */
    const uint16_t next_p3 = (st->step_count == 0U)
        ? 0U : (uint16_t)((st->p3 + 1U) & (AI_IMU_R3_LEN - 1U));
    st->p3 = next_p3;

    uint16_t taps[3];
    for (int m = 0; m < 3; ++m) {
        uint16_t lag = (uint16_t)((2 - m) * 4);
        taps[m] = (uint16_t)((st->p2 - lag) & (AI_IMU_R2_LEN - 1U));
    }

    for (int co = 0; co < AI_IMU_H3_CH; ++co) {
        int32_t acc = 0;
        const int8_t *w_co = &ai_imu_c3_w[co * (3 * AI_IMU_H2_CH)];
        for (int m = 0; m < 3; ++m) {
            const int16_t *x_t = st->r2[taps[m]];
            const int8_t *wm = &w_co[m * AI_IMU_H2_CH];
            for (int ci = 0; ci < AI_IMU_H2_CH; ++ci) {
                acc += (int32_t)wm[ci] * (int32_t)x_t[ci];
            }
        }
        st->r3[next_p3][co] = silu_q10(requant_q10((int64_t)acc, ai_imu_c3_mult[co], ai_imu_c3_b[co]));
    }
    if (st->step_count == 0U) {
        for (int s = 1; s < AI_IMU_R3_LEN; ++s) {
            memcpy(st->r3[s], st->r3[0], sizeof(st->r3[0]));
        }
    }
}

void ai_imu_cnn_layer4_part_q10(ai_imu_cnn_state_t *st, uint8_t half_idx) {
    /* Conv1d(96 -> 96, k=3, d=2) + SiLU split into 2 x 48-ch halves for <400 us R5F slice */
    if (half_idx == 0U) {
        const uint16_t next_p4 = (st->step_count == 0U)
            ? 0U : (uint16_t)((st->p4 + 1U) & (AI_IMU_R4_LEN - 1U));
        st->p4 = next_p4;
    }
    const uint16_t cur_p4 = st->p4;
    const int co_start = (half_idx == 0U) ? 0 : (AI_IMU_H4_CH / 2);
    const int co_end   = (half_idx == 0U) ? (AI_IMU_H4_CH / 2) : AI_IMU_H4_CH;

    uint16_t taps[3];
    for (int m = 0; m < 3; ++m) {
        uint16_t lag = (uint16_t)((2 - m) * 2);
        taps[m] = (uint16_t)((st->p3 - lag) & (AI_IMU_R3_LEN - 1U));
    }

    for (int co = co_start; co < co_end; ++co) {
        int32_t acc = 0;
        const int8_t *w_co = &ai_imu_c4_w[co * (3 * AI_IMU_H3_CH)];
        for (int m = 0; m < 3; ++m) {
            const int16_t *x_t = st->r3[taps[m]];
            const int8_t *wm = &w_co[m * AI_IMU_H3_CH];
            for (int ci = 0; ci < AI_IMU_H3_CH; ++ci) {
                acc += (int32_t)wm[ci] * (int32_t)x_t[ci];
            }
        }
        st->r4[cur_p4][co] = silu_q10(requant_q10((int64_t)acc, ai_imu_c4_mult[co], ai_imu_c4_b[co]));
    }
    if (half_idx != 0U) {
        if (st->step_count == 0U) {
            for (int s = 1; s < AI_IMU_R4_LEN; ++s) {
                memcpy(st->r4[s], st->r4[0], sizeof(st->r4[0]));
            }
        }
        st->step_count++;
    }
}

void ai_imu_cnn_layer4_q10(ai_imu_cnn_state_t *st) {
    ai_imu_cnn_layer4_part_q10(st, 0U);
    ai_imu_cnn_layer4_part_q10(st, 1U);
}

/* ============================================================================
 * 4. Multi-Scale Pool (Avg64 + Max64 + Recent8) + 288->96->5 MLP Head
 * ============================================================================ */

void ai_imu_cnn_head_q10(const ai_imu_cnn_state_t *st, int16_t out_q10[AI_IMU_OUT_CH]) {
    int16_t feat[3 * AI_IMU_H4_CH]; /* 288 Q6.10 pooled features */

    for (int c = 0; c < AI_IMU_H4_CH; ++c) {
        int32_t sum_all = 0;
        int16_t max_all = -32768;
        for (int s = 0; s < AI_IMU_R4_LEN; ++s) {
            int16_t v = st->r4[s][c];
            sum_all += (int32_t)v;
            if (v > max_all) max_all = v;
        }
        int32_t sum_rec = 0;
        for (int k = 0; k < 8; ++k) {
            uint16_t idx = (uint16_t)((st->p4 - (uint16_t)k) & (AI_IMU_R4_LEN - 1U));
            sum_rec += (int32_t)st->r4[idx][c];
        }
        /* Symmetric round-to-nearest division by 64 and 8 */
        int32_t avg_all = (sum_all >= 0) ? ((sum_all + 32) >> 6) : -(((-sum_all) + 32) >> 6);
        int32_t avg_rec = (sum_rec >= 0) ? ((sum_rec + 4) >> 3)  : -(((-sum_rec) + 4) >> 3);

        feat[c]                    = sat_i16(avg_all);
        feat[AI_IMU_H4_CH + c]     = max_all;
        feat[2 * AI_IMU_H4_CH + c] = sat_i16(avg_rec);
    }

    int16_t hid[AI_IMU_H4_CH];
    for (int co = 0; co < AI_IMU_H4_CH; ++co) {
        int32_t acc = 0;
        const int8_t *w_row = &ai_imu_h1_w[co * (3 * AI_IMU_H4_CH)];
        for (int ci = 0; ci < 3 * AI_IMU_H4_CH; ++ci) {
            acc += (int32_t)w_row[ci] * (int32_t)feat[ci];
        }
        hid[co] = silu_q10(requant_q10((int64_t)acc, ai_imu_h1_mult[co], ai_imu_h1_b[co]));
    }

    for (int co = 0; co < AI_IMU_OUT_CH; ++co) {
        int32_t acc = 0;
        const int8_t *w_row = &ai_imu_h2_w[co * AI_IMU_H4_CH];
        for (int ci = 0; ci < AI_IMU_H4_CH; ++ci) {
            acc += (int32_t)w_row[ci] * (int32_t)hid[ci];
        }
        out_q10[co] = requant_q10((int64_t)acc, ai_imu_h2_mult[co], ai_imu_h2_b[co]);
    }
}

void ai_imu_cnn_step_q10(
    ai_imu_cnn_state_t *st,
    const int16_t x_in_q10[AI_IMU_IN_CH],
    bool run_head,
    int16_t out_q10[AI_IMU_OUT_CH]
) {
    ai_imu_cnn_push_input_q10(st, x_in_q10);
    ai_imu_cnn_layer1_q10(st);
    ai_imu_cnn_layer2_q10(st);
    ai_imu_cnn_layer3_q10(st);
    ai_imu_cnn_layer4_q10(st);
    if (run_head && out_q10 != NULL) {
        ai_imu_cnn_head_q10(st, out_q10);
    }
}

static double clamp_d(double x, double lo, double hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

void ai_imu_cnn_decode_outputs(
    const int16_t out_q10[AI_IMU_OUT_CH],
    ai_imu_cnn_out_t *decoded
) {
    for (int i = 0; i < AI_IMU_OUT_CH; ++i) decoded->raw_q10[i] = out_q10[i];
    double y0 = clamp_d((double)out_q10[0] / (double)AI_IMU_ACT_SCALE, 0.0, 3.9);
    double y1 = clamp_d((double)out_q10[1] / (double)AI_IMU_ACT_SCALE, 0.0, 3.9);
    double y2 = clamp_d((double)out_q10[2] / (double)AI_IMU_ACT_SCALE, 0.0, 4.1);
    double y3 = clamp_d((double)out_q10[3] / (double)AI_IMU_ACT_SCALE, 0.0, 4.3);
    double y4 = clamp_d((double)out_q10[4] / (double)AI_IMU_ACT_SCALE, -12.0, 12.0);

    decoded->q_acc_mult  = cnn_exp(y0);
    decoded->q_gyr_mult  = cnn_exp(y1);
    decoded->r_nhc_mult  = cnn_exp(y2);
    decoded->r_grav_mult = cnn_exp(y3);
    decoded->p_zupt      = 1.0 / (1.0 + cnn_exp(-y4));
}
