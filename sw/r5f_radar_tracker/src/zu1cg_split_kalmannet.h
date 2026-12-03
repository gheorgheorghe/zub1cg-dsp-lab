#ifndef ZU1CG_SPLIT_KALMANNET_H
#define ZU1CG_SPLIT_KALMANNET_H

/*
 * ZUBoard 1CG (AMD XCZU1CG) INT8 / Fixed-Point 3D Split-KalmanNet Adaptive Gain Core
 * Auto-generated from RTX-5070-trained PyTorch checkpoint (01_kalmannet.pt, 61,852 params).
 *
 * 3D Spherical Radar Model: 6-state Cartesian [px,vx,py,vy,pz,vz], 4D meas [r,az,el,r_dot].
 *
 * Arithmetic (Zero floating-point operations in the neural core):
 *   - Weights       : Per-output-channel symmetric INT8 (int8_t, [-127, +127])
 *   - Multipliers   : uint16_t per-channel scale (RSHIFT=22 for Q6.10, 27 for Q1.15->Q6.10)
 *   - Linear/Pre-Act: Signed Q6.10 (int16_t / ap_fixed<16,6>, scale=1024, range [-32, +32))
 *   - GRU State/Gate: Signed Q1.15 (int16_t / ap_fixed<16,1>, scale=32768, range [-1, +1))
 *   - LOS Gain Out  : Signed Q4.12 (int16_t / ap_fixed<16,4>, scale=4096, 6x4=24 bounded [-4, +4])
 *   - Activations   : 513-entry piecewise-linear ROM LUTs for SiLU, Sigmoid, and Tanh
 *   - Track State   : Exact 256 bytes/track (h_innov[64] + h_state[64] in Q1.15)
 *
 * Targets:
 *   1) Bare-metal Cortex-R5F / Cortex-A53 (ISO C99, zero libm, zero float)
 *   2) Vitis HLS 2024.2 PL IP (`#ifdef __SYNTHESIS__` pragmas for AMD XCZU1CG)
 */

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SPLIT_KNET_INNOV_IN          14
#define SPLIT_KNET_STATE_IN          13
#define SPLIT_KNET_HIDDEN_DIM        64
#define SPLIT_KNET_GRU_GATES         192
#define SPLIT_KNET_GAIN_IN           128
#define SPLIT_KNET_GAIN_ROWS         6
#define SPLIT_KNET_GAIN_COLS         4
#define SPLIT_KNET_GAIN_GATES        4
#define SPLIT_KNET_GAIN_RAW_OUT      28
#define SPLIT_KNET_GAIN_LOS_OUT      24

#define SPLIT_KNET_ACT_FRAC          10
#define SPLIT_KNET_ACT_SCALE         1024
#define SPLIT_KNET_H_FRAC            15
#define SPLIT_KNET_H_SCALE           32768
#define SPLIT_KNET_K_FRAC            12
#define SPLIT_KNET_K_SCALE           4096
#define SPLIT_KNET_RSHIFT            22
#define SPLIT_KNET_RSHIFT_H2A        27

#define SPLIT_KNET_SILU_MIN_Q        (-16384)
#define SPLIT_KNET_SILU_MAX_Q        (16384)
#define SPLIT_KNET_SILU_STEP_SHIFT   6
#define SPLIT_KNET_SILU_LUT_LEN      513

#define SPLIT_KNET_SIG_MIN_Q         (-16384)
#define SPLIT_KNET_SIG_MAX_Q         (16384)
#define SPLIT_KNET_SIG_STEP_SHIFT    6
#define SPLIT_KNET_SIG_LUT_LEN       513

#define SPLIT_KNET_TANH_MIN_Q        (-8192)
#define SPLIT_KNET_TANH_MAX_Q        (8192)
#define SPLIT_KNET_TANH_STEP_SHIFT   5
#define SPLIT_KNET_TANH_LUT_LEN      513

#define SPLIT_KNET_K_SHIFT_POS       19
#define SPLIT_KNET_K_SHIFT_VEL       16

/* Default Vitis HLS unroll factor (16 -> 20 DSP48E2, ~60.7 us/dwell @ 100 MHz) */
#ifndef SPLIT_KNET_HLS_UNROLL
#define SPLIT_KNET_HLS_UNROLL 16
#endif

/*
 * Per-track persistent recurrent state (strictly 256 bytes/track).
 * Enables hundreds of simultaneous 3D radar tracks in XCZU1CG BRAM36K.
 */
typedef struct {
    int16_t h_innov[SPLIT_KNET_HIDDEN_DIM]; /* Innovation branch GRU state (Q1.15) */
    int16_t h_state[SPLIT_KNET_HIDDEN_DIM]; /* State-evolution branch GRU state (Q1.15) */
} split_knet_state_t;

/* Compile-time ISO C99 assertion that per-track state is exactly 256 bytes */
typedef char split_knet_state_size_check[(sizeof(split_knet_state_t) == 256U) ? 1 : -1];

/* Zero-initialize per-track GRU hidden states (track initiation). */
void split_knet_reset(split_knet_state_t *st);

/*
 * Execute one 3D radar dwell through the Split-KalmanNet INT8 neural gain core.
 *   st           : per-track 256-byte GRU state (updated in place)
 *   f_innov_q10  : 14 innovation features in Q6.10 (scale 1024)
 *   f_state_q10  : 13 3D LOS state-evolution features in Q6.10 (scale 1024)
 *   k_los_q12    : 24 bounded, gated 6x4 LOS Kalman gain entries in Q4.12 (scale 4096)
 */
void split_knet_step_q10(
    split_knet_state_t *st,
    const int16_t f_innov_q10[SPLIT_KNET_INNOV_IN],
    const int16_t f_state_q10[SPLIT_KNET_STATE_IN],
    int16_t k_los_q12[SPLIT_KNET_GAIN_LOS_OUT]
);

#ifdef __cplusplus
}
#endif

#endif /* ZU1CG_SPLIT_KALMANNET_H */
