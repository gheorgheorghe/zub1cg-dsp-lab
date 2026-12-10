/*
 * ZUBoard 1CG Stage 1 v4 Level 2 — Strictly-Causal INT8/Q6.10 AI-IMU 1D-CNN
 *
 * Deployed from RTX-5070-trained AIIMUAdapterNet (`04_ai_imu_eskf.pt`, 83,429
 * BN-folded params = 81.5 KB INT8).
 *
 * Arithmetic (matches `zu1cg_gyro_tcn.h`):
 *   - Weights     : Per-output-channel symmetric INT8 (int8_t, [-127, +127])
 *   - Multipliers : uint16_t per-channel scale, RSHIFT = 22
 *   - Activations : Signed Q6.10 (int16_t, scale = 1024)
 *   - SiLU        : 513-entry piecewise-linear LUT over [-16, +16]
 *   - Memory      : Zero heap, zero libm; circular causal ring buffers (~22 KB)
 *
 * Real-Time Time-Slicing on 500 MHz Cortex-R5F (1 kHz loop, 100 Hz IMU):
 *   Instead of recomputing all 64 timesteps per 20 Hz update (3.54 M MACs),
 *   the causal ring buffer computes ONLY 1 new timestep per 100 Hz sample
 *   (54,912 MACs across 4 conv layers, sliced over 4 x 1 ms ticks: peak ~215 us),
 *   and runs the 288->96->5 MLP head at 20 Hz (28,128 MACs, ~220 us).
 */

#ifndef AI_IMU_CNN_H
#define AI_IMU_CNN_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AI_IMU_IN_CH      8
#define AI_IMU_H1_CH      48
#define AI_IMU_H2_CH      48
#define AI_IMU_H3_CH      96
#define AI_IMU_H4_CH      96
#define AI_IMU_OUT_CH     5
#define AI_IMU_WIN_LEN    64

/* Ring buffer lengths (> max lag + 1 for clean power/small modular indexing) */
#define AI_IMU_R0_LEN     8   /* Input ring: k=5, d=1 -> max lag 4 */
#define AI_IMU_R1_LEN     16  /* L1 out ring: k=5, d=2 -> max lag 8 */
#define AI_IMU_R2_LEN     16  /* L2 out ring: k=3, d=4 -> max lag 8 */
#define AI_IMU_R3_LEN     8   /* L3 out ring: k=3, d=2 -> max lag 4 */
#define AI_IMU_R4_LEN     64  /* L4 out ring: 64-sample avg / max / last-8 pool */

#define AI_IMU_ACT_SCALE  1024
#define AI_IMU_RSHIFT     22

typedef struct {
    int16_t  r0[AI_IMU_R0_LEN][AI_IMU_IN_CH];
    int16_t  r1[AI_IMU_R1_LEN][AI_IMU_H1_CH];
    int16_t  r2[AI_IMU_R2_LEN][AI_IMU_H2_CH];
    int16_t  r3[AI_IMU_R3_LEN][AI_IMU_H3_CH];
    int16_t  r4[AI_IMU_R4_LEN][AI_IMU_H4_CH];

    uint16_t p0;
    uint16_t p1;
    uint16_t p2;
    uint16_t p3;
    uint16_t p4;
    uint32_t step_count;
} ai_imu_cnn_state_t;

typedef struct {
    double q_acc_mult;   /* exp(clamp(y0, 0, 3.9)) in [1.0, 49.4] */
    double q_gyr_mult;   /* exp(clamp(y1, 0, 3.9)) in [1.0, 49.4] */
    double r_nhc_mult;   /* exp(clamp(y2, 0, 4.1)) in [1.0, 60.3] */
    double r_grav_mult;  /* exp(clamp(y3, 0, 4.3)) in [1.0, 73.7] */
    double p_zupt;       /* sigmoid(y4) in [0.0, 1.0] */
    int16_t raw_q10[AI_IMU_OUT_CH];
} ai_imu_cnn_out_t;

/* Reset all circular delay lines and counters to zero. */
void ai_imu_cnn_reset(ai_imu_cnn_state_t *st);

/*
 * Pack raw body-frame IMU sample into normalized 8-channel Q6.10 vector matching
 * `extract_imu_windows()` in 04_ai_imu_adaptive_eskf.py:
 *   [ax/10, ay/10, (az-9.80665)/10, wx, wy, wz, (||a||-9.80665)/10, ||w||]
 */
void ai_imu_cnn_pack_features_q10(
    const double a_meas_mps2[3],
    const double w_meas_rads[3],
    int16_t x_out_q10[AI_IMU_IN_CH]
);

/* Time-sliced causal stages (0-LSB identical to ai_imu_cnn_step_q10): */
void ai_imu_cnn_push_input_q10(ai_imu_cnn_state_t *st, const int16_t x_in_q10[AI_IMU_IN_CH]);
void ai_imu_cnn_layer1_q10(ai_imu_cnn_state_t *st);
void ai_imu_cnn_layer2_q10(ai_imu_cnn_state_t *st);
void ai_imu_cnn_layer3_q10(ai_imu_cnn_state_t *st);
void ai_imu_cnn_layer4_part_q10(ai_imu_cnn_state_t *st, uint8_t half_idx);
void ai_imu_cnn_layer4_q10(ai_imu_cnn_state_t *st);
void ai_imu_cnn_head_q10(const ai_imu_cnn_state_t *st, int16_t out_q10[AI_IMU_OUT_CH]);

/* Single-call convenience wrapper (runs push + L1..L4, plus head if run_head=true). */
void ai_imu_cnn_step_q10(
    ai_imu_cnn_state_t *st,
    const int16_t x_in_q10[AI_IMU_IN_CH],
    bool run_head,
    int16_t out_q10[AI_IMU_OUT_CH]
);

/* Decode raw Q6.10 logits into clamped physical ESKF Q/R multipliers & p_zupt (zero libm). */
void ai_imu_cnn_decode_outputs(
    const int16_t out_q10[AI_IMU_OUT_CH],
    ai_imu_cnn_out_t *decoded
);

#ifdef __cplusplus
}
#endif

#endif /* AI_IMU_CNN_H */
