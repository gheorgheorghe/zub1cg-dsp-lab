/*
 * ZUBoard 1CG (AMD XCZU1CG) INT8 / Fixed-Point 3D Split-KalmanNet Neural Gain Core
 * Zero external dependencies (<stdint.h>, <stddef.h>, <string.h> only).
 * Zero floating-point operations in the entire neural inference kernel.
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>

#include "zu1cg_split_kalmannet.h"
#include "zu1cg_split_kalmannet_weights.h"

static inline int16_t clamp_i16(int64_t x) {
    if (x > 32767LL)  return 32767;
    if (x < -32768LL) return -32768;
    return (int16_t)x;
}

static inline int16_t clamp_h15(int64_t x) {
    if (x > 32767LL)  return 32767;
    if (x < -32767LL) return -32767;
    return (int16_t)x;
}

static inline int64_t rshift_round_i64(int64_t val, int shift) {
    int64_t half = (int64_t)1 << (shift - 1);
    if (val >= 0) {
        return (val + half) >> shift;
    } else {
        return -(((-val) + half) >> shift);
    }
}

static inline int64_t div_round_i64(int64_t num, int64_t den) {
    int64_t half = den >> 1;
    if (num >= 0) {
        return (num + half) / den;
    } else {
        return -(((-num) + half) / den);
    }
}

static inline int16_t silu_q10(int16_t x_q) {
    if (x_q <= SPLIT_KNET_SILU_MIN_Q) return 0;
    if (x_q >= SPLIT_KNET_SILU_MAX_Q) return x_q;
    int32_t u = (int32_t)x_q - SPLIT_KNET_SILU_MIN_Q;
    int32_t idx = u >> SPLIT_KNET_SILU_STEP_SHIFT;
    int32_t frac = u & ((1 << SPLIT_KNET_SILU_STEP_SHIFT) - 1);
    int32_t y0 = (int32_t)SPLIT_KNET_SILU_LUT[idx];
    int32_t y1 = (int32_t)SPLIT_KNET_SILU_LUT[idx + 1];
    int64_t delta = rshift_round_i64((int64_t)(y1 - y0) * (int64_t)frac, SPLIT_KNET_SILU_STEP_SHIFT);
    return clamp_i16((int64_t)y0 + delta);
}

static inline int32_t sigmoid_q15(int16_t x_q) {
    if (x_q <= SPLIT_KNET_SIG_MIN_Q) return 0;
    if (x_q >= SPLIT_KNET_SIG_MAX_Q) return SPLIT_KNET_H_SCALE;
    int32_t u = (int32_t)x_q - SPLIT_KNET_SIG_MIN_Q;
    int32_t idx = u >> SPLIT_KNET_SIG_STEP_SHIFT;
    int32_t frac = u & ((1 << SPLIT_KNET_SIG_STEP_SHIFT) - 1);
    int32_t y0 = (int32_t)SPLIT_KNET_SIG_LUT[idx];
    int32_t y1 = (int32_t)SPLIT_KNET_SIG_LUT[idx + 1];
    int64_t res = (int64_t)y0 + rshift_round_i64((int64_t)(y1 - y0) * (int64_t)frac, SPLIT_KNET_SIG_STEP_SHIFT);
    if (res < 0LL) return 0;
    if (res > (int64_t)SPLIT_KNET_H_SCALE) return SPLIT_KNET_H_SCALE;
    return (int32_t)res;
}

static inline int16_t tanh_q15(int16_t x_q) {
    if (x_q <= SPLIT_KNET_TANH_MIN_Q) return -32767;
    if (x_q >= SPLIT_KNET_TANH_MAX_Q) return 32767;
    int32_t u = (int32_t)x_q - SPLIT_KNET_TANH_MIN_Q;
    int32_t idx = u >> SPLIT_KNET_TANH_STEP_SHIFT;
    int32_t frac = u & ((1 << SPLIT_KNET_TANH_STEP_SHIFT) - 1);
    int32_t y0 = (int32_t)SPLIT_KNET_TANH_LUT[idx];
    int32_t y1 = (int32_t)SPLIT_KNET_TANH_LUT[idx + 1];
    int64_t delta = rshift_round_i64((int64_t)(y1 - y0) * (int64_t)frac, SPLIT_KNET_TANH_STEP_SHIFT);
    return clamp_h15((int64_t)y0 + delta);
}

static void gru_cell_step_q(
    const int16_t x_q10[SPLIT_KNET_HIDDEN_DIM],
    int16_t h_q15[SPLIT_KNET_HIDDEN_DIM],
    const int8_t w_ih[SPLIT_KNET_GRU_GATES][SPLIT_KNET_HIDDEN_DIM],
    const uint16_t m_ih[SPLIT_KNET_GRU_GATES],
    const int16_t b_ih[SPLIT_KNET_GRU_GATES],
    const int8_t w_hh[SPLIT_KNET_GRU_GATES][SPLIT_KNET_HIDDEN_DIM],
    const uint16_t m_hh[SPLIT_KNET_GRU_GATES],
    const int16_t b_hh[SPLIT_KNET_GRU_GATES]
) {
    int16_t gi[SPLIT_KNET_GRU_GATES];
    int16_t gh[SPLIT_KNET_GRU_GATES];

    for (int oc = 0; oc < SPLIT_KNET_GRU_GATES; ++oc) {
        int64_t acc_i = 0;
        for (int ic = 0; ic < SPLIT_KNET_HIDDEN_DIM; ++ic) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#pragma HLS UNROLL factor=SPLIT_KNET_HLS_UNROLL
#endif
            acc_i += (int64_t)x_q10[ic] * (int64_t)w_ih[oc][ic];
        }
        gi[oc] = clamp_i16(
            rshift_round_i64(acc_i * (int64_t)m_ih[oc], SPLIT_KNET_RSHIFT) + (int64_t)b_ih[oc]
        );
    }

    for (int oc = 0; oc < SPLIT_KNET_GRU_GATES; ++oc) {
        int64_t acc_h = 0;
        for (int ic = 0; ic < SPLIT_KNET_HIDDEN_DIM; ++ic) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#pragma HLS UNROLL factor=SPLIT_KNET_HLS_UNROLL
#endif
            acc_h += (int64_t)h_q15[ic] * (int64_t)w_hh[oc][ic];
        }
        gh[oc] = clamp_i16(
            rshift_round_i64(acc_h * (int64_t)m_hh[oc], SPLIT_KNET_RSHIFT_H2A) + (int64_t)b_hh[oc]
        );
    }

    for (int c = 0; c < SPLIT_KNET_HIDDEN_DIM; ++c) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#endif
        int16_t r_pre = clamp_i16((int64_t)gi[c] + (int64_t)gh[c]);
        int16_t z_pre = clamp_i16((int64_t)gi[SPLIT_KNET_HIDDEN_DIM + c] + (int64_t)gh[SPLIT_KNET_HIDDEN_DIM + c]);
        int32_t r_q15 = sigmoid_q15(r_pre);
        int32_t z_q15 = sigmoid_q15(z_pre);
        int64_t rhn_q10 = rshift_round_i64(
            (int64_t)r_q15 * (int64_t)gh[2 * SPLIT_KNET_HIDDEN_DIM + c], SPLIT_KNET_H_FRAC
        );
        int16_t n_pre = clamp_i16((int64_t)gi[2 * SPLIT_KNET_HIDDEN_DIM + c] + rhn_q10);
        int16_t n_q15 = tanh_q15(n_pre);
        int64_t one_minus_z = (int64_t)SPLIT_KNET_H_SCALE - (int64_t)z_q15;
        int64_t h_new = rshift_round_i64(
            one_minus_z * (int64_t)n_q15 + (int64_t)z_q15 * (int64_t)h_q15[c],
            SPLIT_KNET_H_FRAC
        );
        h_q15[c] = clamp_h15(h_new);
    }
}

void split_knet_reset(split_knet_state_t *st) {
    memset(st, 0, sizeof(*st));
}

void split_knet_step_q10(
    split_knet_state_t *st,
    const int16_t f_innov_q10[SPLIT_KNET_INNOV_IN],
    const int16_t f_state_q10[SPLIT_KNET_STATE_IN],
    int16_t k_los_q12[SPLIT_KNET_GAIN_LOS_OUT]
) {
#ifdef __SYNTHESIS__
#pragma HLS INTERFACE mode=s_axilite port=return bundle=CTRL
#pragma HLS INTERFACE mode=s_axilite port=f_innov_q10 bundle=CTRL
#pragma HLS INTERFACE mode=s_axilite port=f_state_q10 bundle=CTRL
#pragma HLS INTERFACE mode=s_axilite port=k_los_q12 bundle=CTRL
#pragma HLS BIND_STORAGE variable=GRU_INNOV_IH_W type=rom_2p impl=bram
#pragma HLS BIND_STORAGE variable=GRU_INNOV_HH_W type=rom_2p impl=bram
#pragma HLS BIND_STORAGE variable=GRU_STATE_IH_W type=rom_2p impl=bram
#pragma HLS BIND_STORAGE variable=GRU_STATE_HH_W type=rom_2p impl=bram
#pragma HLS BIND_STORAGE variable=GAIN_HEAD0_W type=rom_2p impl=bram
#pragma HLS ARRAY_PARTITION variable=f_innov_q10 complete dim=1
#pragma HLS ARRAY_PARTITION variable=f_state_q10 complete dim=1
#pragma HLS ARRAY_PARTITION variable=k_los_q12 complete dim=1
#endif

    int16_t innov_emb[SPLIT_KNET_HIDDEN_DIM];
    int16_t state_emb[SPLIT_KNET_HIDDEN_DIM];
    int16_t gain_in[SPLIT_KNET_GAIN_IN];
    int16_t gain_h[SPLIT_KNET_HIDDEN_DIM];
    int16_t raw_out[SPLIT_KNET_GAIN_RAW_OUT];

    /* 1. Innovation encoder: Linear(14 -> 64) + SiLU -> GRUCell(64, 64) */
    for (int oc = 0; oc < SPLIT_KNET_HIDDEN_DIM; ++oc) {
        int64_t acc = 0;
        for (int ic = 0; ic < SPLIT_KNET_INNOV_IN; ++ic) {
#ifdef __SYNTHESIS__
#pragma HLS UNROLL
#endif
            acc += (int64_t)f_innov_q10[ic] * (int64_t)INNOV_IN_W[oc][ic];
        }
        int16_t pre = clamp_i16(
            rshift_round_i64(acc * (int64_t)INNOV_IN_M[oc], SPLIT_KNET_RSHIFT) + (int64_t)INNOV_IN_B[oc]
        );
        innov_emb[oc] = silu_q10(pre);
    }
    gru_cell_step_q(
        innov_emb, st->h_innov,
        GRU_INNOV_IH_W, GRU_INNOV_IH_M, GRU_INNOV_IH_B,
        GRU_INNOV_HH_W, GRU_INNOV_HH_M, GRU_INNOV_HH_B
    );

    /* 2. State-evolution encoder: Linear(13 -> 64) + SiLU -> GRUCell(64, 64) */
    for (int oc = 0; oc < SPLIT_KNET_HIDDEN_DIM; ++oc) {
        int64_t acc = 0;
        for (int ic = 0; ic < SPLIT_KNET_STATE_IN; ++ic) {
#ifdef __SYNTHESIS__
#pragma HLS UNROLL
#endif
            acc += (int64_t)f_state_q10[ic] * (int64_t)STATE_IN_W[oc][ic];
        }
        int16_t pre = clamp_i16(
            rshift_round_i64(acc * (int64_t)STATE_IN_M[oc], SPLIT_KNET_RSHIFT) + (int64_t)STATE_IN_B[oc]
        );
        state_emb[oc] = silu_q10(pre);
    }
    gru_cell_step_q(
        state_emb, st->h_state,
        GRU_STATE_IH_W, GRU_STATE_IH_M, GRU_STATE_IH_B,
        GRU_STATE_HH_W, GRU_STATE_HH_M, GRU_STATE_HH_B
    );

    /* 3. Gain head: concat([h_innov, h_state]) -> Linear(128 -> 64) + SiLU -> Linear(64 -> 28) */
    for (int c = 0; c < SPLIT_KNET_HIDDEN_DIM; ++c) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#endif
        gain_in[c] = st->h_innov[c];
        gain_in[SPLIT_KNET_HIDDEN_DIM + c] = st->h_state[c];
    }

    for (int oc = 0; oc < SPLIT_KNET_HIDDEN_DIM; ++oc) {
        int64_t acc = 0;
        for (int ic = 0; ic < SPLIT_KNET_GAIN_IN; ++ic) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#pragma HLS UNROLL factor=SPLIT_KNET_HLS_UNROLL
#endif
            acc += (int64_t)gain_in[ic] * (int64_t)GAIN_HEAD0_W[oc][ic];
        }
        int16_t pre = clamp_i16(
            rshift_round_i64(acc * (int64_t)GAIN_HEAD0_M[oc], SPLIT_KNET_RSHIFT_H2A) + (int64_t)GAIN_HEAD0_B[oc]
        );
        gain_h[oc] = silu_q10(pre);
    }

    for (int oc = 0; oc < SPLIT_KNET_GAIN_RAW_OUT; ++oc) {
        int64_t acc = 0;
        for (int ic = 0; ic < SPLIT_KNET_HIDDEN_DIM; ++ic) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#pragma HLS UNROLL factor=SPLIT_KNET_HLS_UNROLL
#endif
            acc += (int64_t)gain_h[ic] * (int64_t)GAIN_HEAD2_W[oc][ic];
        }
        raw_out[oc] = clamp_i16(
            rshift_round_i64(acc * (int64_t)GAIN_HEAD2_M[oc], SPLIT_KNET_RSHIFT) + (int64_t)GAIN_HEAD2_B[oc]
        );
    }

    /* 4. Bounded gated 6x4 LOS Kalman gain K_los in Q4.12 (zero float) */
    int32_t gates_q15[SPLIT_KNET_GAIN_GATES];
    for (int j = 0; j < SPLIT_KNET_GAIN_GATES; ++j) {
#ifdef __SYNTHESIS__
#pragma HLS UNROLL
#endif
        gates_q15[j] = sigmoid_q15(raw_out[SPLIT_KNET_GAIN_LOS_OUT + j]);
    }

    for (int r_i = 0; r_i < SPLIT_KNET_GAIN_ROWS; ++r_i) {
        for (int c_j = 0; c_j < SPLIT_KNET_GAIN_COLS; ++c_j) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#endif
            int idx = r_i * SPLIT_KNET_GAIN_COLS + c_j;
            int64_t raw = (int64_t)raw_out[idx];
            if (r_i == 0 || r_i == 2 || r_i == 4) {
                /* Position row bound = 1.5 = 3/2 */
                int16_t sc = clamp_i16(div_round_i64(raw * 2LL, 3LL));
                int16_t tq = tanh_q15(sc);
                int64_t prod = (int64_t)tq * (int64_t)gates_q15[c_j] * 3LL;
                k_los_q12[idx] = clamp_i16(rshift_round_i64(prod, SPLIT_KNET_K_SHIFT_POS));
            } else {
                /* Velocity row bound = 4.0 */
                int16_t sc = clamp_i16(rshift_round_i64(raw, 2));
                int16_t tq = tanh_q15(sc);
                int64_t prod = (int64_t)tq * (int64_t)gates_q15[c_j];
                k_los_q12[idx] = clamp_i16(rshift_round_i64(prod, SPLIT_KNET_K_SHIFT_VEL));
            }
        }
    }
}
