/*
 * ZUBoard 1CG (AMD XCZU1CG) Strictly-Causal INT8/Q6.10 Dilated TCN Engine
 * Zero external dependencies (<stdint.h>, <stddef.h>, <string.h> only).
 * Zero floating-point operations in the neural inference kernel.
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>

#include "zu1cg_gyro_tcn.h"
#include "zu1cg_gyro_tcn_weights.h"

static inline int16_t clamp_i16(int64_t x) {
    if (x > 32767LL)  return 32767;
    if (x < -32768LL) return -32768;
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

static inline int32_t div_round_i32(int32_t num, int32_t den) {
    int32_t half = den >> 1;
    if (num >= 0) {
        return (num + half) / den;
    } else {
        return -(((-num) + half) / den);
    }
}

/* Exact floor integer square root for uint64_t (zero libm dependency). */
static uint32_t isqrt64(uint64_t n) {
    uint64_t res = 0ULL;
    uint64_t bit = 1ULL << 62;
    while (bit > n) {
        bit >>= 2;
    }
    while (bit != 0ULL) {
        if (n >= res + bit) {
            n -= res + bit;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    return (uint32_t)res;
}

static inline int16_t silu_q10(int16_t x_q) {
    if (x_q <= GYRO_TCN_SILU_MIN_Q) return 0;
    if (x_q >= GYRO_TCN_SILU_MAX_Q) return x_q;
    int32_t u = (int32_t)x_q - GYRO_TCN_SILU_MIN_Q;
    int32_t idx = u >> GYRO_TCN_SILU_STEP_SHIFT;
    int32_t frac = u & ((1 << GYRO_TCN_SILU_STEP_SHIFT) - 1);
    int32_t y0 = (int32_t)GYRO_TCN_SILU_LUT[idx];
    int32_t y1 = (int32_t)GYRO_TCN_SILU_LUT[idx + 1];
    int64_t delta = rshift_round_i64((int64_t)(y1 - y0) * (int64_t)frac, GYRO_TCN_SILU_STEP_SHIFT);
    return clamp_i16((int64_t)y0 + delta);
}

static void channel_layernorm_q10(
    int16_t x[GYRO_TCN_HID_CH],
    const int16_t gamma_q12[GYRO_TCN_HID_CH],
    const int16_t beta_q10[GYRO_TCN_HID_CH]
) {
    int32_t sum = 0;
    for (int c = 0; c < GYRO_TCN_HID_CH; ++c) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#endif
        sum += (int32_t)x[c];
    }
    int32_t mean = div_round_i32(sum, GYRO_TCN_HID_CH);

    uint64_t var_sum = 0ULL;
    int32_t diff_buf[GYRO_TCN_HID_CH];
    for (int c = 0; c < GYRO_TCN_HID_CH; ++c) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#endif
        int32_t d = (int32_t)x[c] - mean;
        diff_buf[c] = d;
        var_sum += (uint64_t)((int64_t)d * (int64_t)d);
    }

    uint64_t var_q20 = (var_sum + (uint64_t)(GYRO_TCN_HID_CH / 2)) / (uint64_t)GYRO_TCN_HID_CH
                       + (uint64_t)GYRO_TCN_LN_EPS_Q20;
    uint32_t std_q14 = isqrt64(var_q20 << 8);
    if (std_q14 == 0U) {
        std_q14 = 1U;
    }
    uint64_t inv_std_q14 = (((uint64_t)1 << 28) + (uint64_t)(std_q14 >> 1)) / (uint64_t)std_q14;

    for (int c = 0; c < GYRO_TCN_HID_CH; ++c) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#endif
        int64_t prod = (int64_t)diff_buf[c] * (int64_t)inv_std_q14 * (int64_t)gamma_q12[c];
        x[c] = clamp_i16(rshift_round_i64(prod, 26) + (int64_t)beta_q10[c]);
    }
}

static void conv3_ring_step(
    const int16_t x_cur[GYRO_TCN_HID_CH],
    int16_t y_out[GYRO_TCN_HID_CH],
    int16_t ring_base[][GYRO_TCN_HID_CH],
    uint16_t *head_ptr,
    uint16_t dilation,
    const int8_t w_q[3][GYRO_TCN_HID_CH][GYRO_TCN_HID_CH],
    const uint16_t mult[GYRO_TCN_HID_CH],
    const int16_t bias[GYRO_TCN_HID_CH]
) {
    uint16_t mask = (uint16_t)((dilation << 1) - 1U);
    uint16_t head = *head_ptr;
    uint16_t mid_idx = (uint16_t)((head + dilation) & mask);

    const int16_t *x_old = ring_base[head];
    const int16_t *x_mid = ring_base[mid_idx];

    for (int oc = 0; oc < GYRO_TCN_HID_CH; ++oc) {
        int64_t acc = 0;
        for (int ic = 0; ic < GYRO_TCN_HID_CH; ++ic) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#pragma HLS UNROLL factor=GYRO_TCN_HLS_UNROLL
#endif
            acc += (int64_t)x_old[ic] * (int64_t)w_q[0][oc][ic];
            acc += (int64_t)x_mid[ic] * (int64_t)w_q[1][oc][ic];
            acc += (int64_t)x_cur[ic] * (int64_t)w_q[2][oc][ic];
        }
        int64_t scaled = rshift_round_i64(acc * (int64_t)mult[oc], GYRO_TCN_RSHIFT);
        y_out[oc] = clamp_i16(scaled + (int64_t)bias[oc]);
    }

    for (int ic = 0; ic < GYRO_TCN_HID_CH; ++ic) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#endif
        ring_base[head][ic] = x_cur[ic];
    }
    *head_ptr = (uint16_t)((head + 1U) & mask);
}

void gyro_tcn_reset(gyro_tcn_state_t *st) {
    memset(st, 0, sizeof(*st));
}

void gyro_tcn_stem_q10(
    const int16_t x_in_q10[GYRO_TCN_IN_CH],
    int16_t h[GYRO_TCN_HID_CH]
) {
    /* 1. Stem: Conv1d(10 -> 48, k=1) + ChannelLayerNorm + SiLU */
    for (int oc = 0; oc < GYRO_TCN_HID_CH; ++oc) {
        int64_t acc = 0;
        for (int ic = 0; ic < GYRO_TCN_IN_CH; ++ic) {
#ifdef __SYNTHESIS__
#pragma HLS UNROLL
#endif
            acc += (int64_t)x_in_q10[ic] * (int64_t)STEM_CONV_W[oc][ic];
        }
        h[oc] = clamp_i16(rshift_round_i64(acc * (int64_t)STEM_CONV_M[oc], GYRO_TCN_RSHIFT)
                          + (int64_t)STEM_CONV_B[oc]);
    }
    channel_layernorm_q10(h, STEM_LN_G, STEM_LN_B);
    for (int c = 0; c < GYRO_TCN_HID_CH; ++c) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#endif
        h[c] = silu_q10(h[c]);
    }
}

void gyro_tcn_block_q10(
    gyro_tcn_state_t *st,
    int block_idx,
    int16_t h[GYRO_TCN_HID_CH]
) {
    int16_t tmp1[GYRO_TCN_HID_CH];
    int16_t tmp2[GYRO_TCN_HID_CH];

    uint16_t d    = GYRO_TCN_DILATIONS[block_idx];
    uint16_t off1 = GYRO_TCN_RING_OFF1[block_idx];
    uint16_t off2 = GYRO_TCN_RING_OFF2[block_idx];

    conv3_ring_step(
        h, tmp1, &st->ring_buf[off1], &st->head1[block_idx], d,
        BLK_CONV1_W[block_idx], BLK_CONV1_M[block_idx], BLK_CONV1_B[block_idx]
    );
    channel_layernorm_q10(tmp1, BLK_NORM1_G[block_idx], BLK_NORM1_B[block_idx]);
    for (int c = 0; c < GYRO_TCN_HID_CH; ++c) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#endif
        tmp1[c] = silu_q10(tmp1[c]);
    }

    conv3_ring_step(
        tmp1, tmp2, &st->ring_buf[off2], &st->head2[block_idx], d,
        BLK_CONV2_W[block_idx], BLK_CONV2_M[block_idx], BLK_CONV2_B[block_idx]
    );
    channel_layernorm_q10(tmp2, BLK_NORM2_G[block_idx], BLK_NORM2_B[block_idx]);

    for (int c = 0; c < GYRO_TCN_HID_CH; ++c) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#endif
        int16_t res_sum = clamp_i16((int64_t)tmp2[c] + (int64_t)h[c]);
        h[c] = silu_q10(res_sum);
    }
}

int16_t gyro_tcn_head_q10(
    gyro_tcn_state_t *st,
    const int16_t h[GYRO_TCN_HID_CH]
) {
    int16_t head_h[GYRO_TCN_HEAD_MID];

    /* 3. Head: Conv1d(48 -> 24, k=1) + SiLU -> Conv1d(24 -> 1, k=1) */
    for (int oc = 0; oc < GYRO_TCN_HEAD_MID; ++oc) {
        int64_t acc = 0;
        for (int ic = 0; ic < GYRO_TCN_HID_CH; ++ic) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#pragma HLS UNROLL factor=GYRO_TCN_HLS_UNROLL
#endif
            acc += (int64_t)h[ic] * (int64_t)HEAD0_CONV_W[oc][ic];
        }
        int16_t pre = clamp_i16(rshift_round_i64(acc * (int64_t)HEAD0_CONV_M[oc], GYRO_TCN_RSHIFT)
                                + (int64_t)HEAD0_CONV_B[oc]);
        head_h[oc] = silu_q10(pre);
    }

    int64_t acc_out = 0;
    for (int ic = 0; ic < GYRO_TCN_HEAD_MID; ++ic) {
#ifdef __SYNTHESIS__
#pragma HLS UNROLL
#endif
        acc_out += (int64_t)head_h[ic] * (int64_t)HEAD2_CONV_W[0][ic];
    }
    int16_t y_q10 = clamp_i16(rshift_round_i64(acc_out * (int64_t)HEAD2_CONV_M[0], GYRO_TCN_RSHIFT)
                              + (int64_t)HEAD2_CONV_B[0]);

    st->step_count++;
    return y_q10;
}

int16_t gyro_tcn_step_q10(
    gyro_tcn_state_t *st,
    const int16_t x_in_q10[GYRO_TCN_IN_CH]
) {
#ifdef __SYNTHESIS__
#pragma HLS INTERFACE mode=s_axilite port=return bundle=CTRL
#pragma HLS INTERFACE mode=s_axilite port=x_in_q10 bundle=CTRL
#pragma HLS BIND_STORAGE variable=BLK_CONV1_W type=rom_2p impl=bram
#pragma HLS BIND_STORAGE variable=BLK_CONV2_W type=rom_2p impl=bram
#pragma HLS BIND_STORAGE variable=st->ring_buf type=ram_2p impl=bram
#pragma HLS ARRAY_PARTITION variable=x_in_q10 complete dim=1
#endif

    int16_t h[GYRO_TCN_HID_CH];
    gyro_tcn_stem_q10(x_in_q10, h);
    for (int b = 0; b < GYRO_TCN_NUM_BLOCKS; ++b) {
        gyro_tcn_block_q10(st, b, h);
    }
    return gyro_tcn_head_q10(st, h);
}
