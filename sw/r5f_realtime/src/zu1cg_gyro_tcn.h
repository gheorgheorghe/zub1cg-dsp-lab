#ifndef ZU1CG_GYRO_TCN_H
#define ZU1CG_GYRO_TCN_H

/*
 * ZUBoard 1CG (AMD XCZU1CG) Strictly-Causal Dilated TCN Gyro Bias Compensator
 * Auto-generated from RTX-5070-trained PyTorch checkpoint (03_gyro_tcn.pt).
 *
 * Arithmetic:
 *   - Weights     : Per-output-channel symmetric INT8 (int8_t, [-127, +127])
 *   - Multipliers : uint16_t per-channel scale, RSHIFT = 22
 *   - Activations : Signed Q6.10 (int16_t / ap_fixed<16,6>, scale = 1024)
 *   - LayerNorm   : Bit-exact integer ChannelLayerNorm1D (Q4.12 gamma, isqrt64)
 *   - Activation  : 513-entry piecewise-linear SiLU ROM LUT over [-16, +16]
 *   - Memory      : Zero dynamic allocation; flat circular ring buffers (95.6 KB)
 *
 * Targets:
 *   1) Bare-metal Cortex-R5F (ISO C99, zero float in neural core)
 *   2) Vitis HLS 2024.2 PL IP (`#ifdef __SYNTHESIS__` pragmas for XCZU1CG)
 */

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GYRO_TCN_IN_CH           10
#define GYRO_TCN_HID_CH          48
#define GYRO_TCN_HEAD_MID        24
#define GYRO_TCN_OUT_CH          1
#define GYRO_TCN_NUM_BLOCKS      8
#define GYRO_TCN_ACT_FRAC        10
#define GYRO_TCN_ACT_SCALE       1024
#define GYRO_TCN_RSHIFT          22
#define GYRO_TCN_LN_EPS_Q20      11
#define GYRO_TCN_SILU_MIN_Q      (-16384)
#define GYRO_TCN_SILU_MAX_Q      (16384)
#define GYRO_TCN_SILU_STEP_SHIFT 6
#define GYRO_TCN_SILU_LUT_LEN    513
#define GYRO_TCN_RING_SLOTS      1020
#define GYRO_TCN_BIAS_SCALE_DPH  (100.000000f)

/* Default Vitis HLS unroll factor (16 -> 20 DSP48E2, ~78 us @ 100 MHz) */
#ifndef GYRO_TCN_HLS_UNROLL
#define GYRO_TCN_HLS_UNROLL 16
#endif

/*
 * Persistent streaming state for zero-latency causal dilated convolutions.
 * Footprint: 1020 * 48 * 2 B = 97,920 B ring buffers + 64 B ring pointers.
 */
typedef struct {
    int16_t  ring_buf[GYRO_TCN_RING_SLOTS][GYRO_TCN_HID_CH];
    uint16_t head1[GYRO_TCN_NUM_BLOCKS];
    uint16_t head2[GYRO_TCN_NUM_BLOCKS];
    uint32_t step_count;
} gyro_tcn_state_t;

/* Reset all circular delay lines and counters to zero (cold start). */
void gyro_tcn_reset(gyro_tcn_state_t *st);

/*
 * Advance the strictly-causal INT8/Q6.10 TCN by one 5 Hz sample.
 *   x_in_q10 : 10 causal input features in Q6.10 (int16_t, scale 1024)
 *   returns  : predicted normalized gyro bias in Q6.10 (multiply by 100/1024 for deg/hr)
 */
int16_t gyro_tcn_step_q10(
    gyro_tcn_state_t *st,
    const int16_t x_in_q10[GYRO_TCN_IN_CH]
);

/*
 * Bit-exact time-sliced stages of gyro_tcn_step_q10() so bare-metal Cortex-R5F
 * can spread the 8 dilated residual blocks across 8 consecutive 1 ms ticks
 * (< 350 us peak per tick instead of 2.52 ms in one burst) with 0-LSB difference:
 *   1) gyro_tcn_stem_q10(x_in_q10, h)
 *   2) for b = 0..GYRO_TCN_NUM_BLOCKS-1: gyro_tcn_block_q10(st, b, h)
 *   3) y_q10 = gyro_tcn_head_q10(st, h)
 */
void gyro_tcn_stem_q10(
    const int16_t x_in_q10[GYRO_TCN_IN_CH],
    int16_t h[GYRO_TCN_HID_CH]
);

void gyro_tcn_block_q10(
    gyro_tcn_state_t *st,
    int block_idx,
    int16_t h[GYRO_TCN_HID_CH]
);

int16_t gyro_tcn_head_q10(
    gyro_tcn_state_t *st,
    const int16_t h[GYRO_TCN_HID_CH]
);

/* Convenience helper: convert Q6.10 output to milli-deg/hr (integer, zero float). */
static inline int32_t gyro_tcn_q10_to_mdph(int16_t y_q10) {
    /* y_dph = y_q10 * 100 / 1024 => y_mdph = y_q10 * 100000 / 1024 */
    int64_t num = (int64_t)y_q10 * 100000LL;
    return (num >= 0) ? (int32_t)((num + 512LL) >> 10)
                      : -(int32_t)(((-num) + 512LL) >> 10);
}

#ifdef __cplusplus
}
#endif

#endif /* ZU1CG_GYRO_TCN_H */
