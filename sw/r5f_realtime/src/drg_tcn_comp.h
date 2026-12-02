/*
 * ZUBoard 1CG Stage 1 v4 — Cortex-R5F Strictly-Causal INT8/Q6.10 Gyro TCN
 * Thermal-Hysteresis & Turn-On Bias Compensation Streaming Adapter.
 *
 * Pure deterministic ISO C99 module (zero dynamic allocation, zero libm,
 * zero Xilinx BSP header dependencies):
 *   - Decimates the R5F 1 kHz deterministic control tick by 200:1 to the
 *     exact 5 Hz (dt = 0.2 s) sampling cadence of the trained CausalGyroTCN.
 *   - Computes the 10 strictly-causal streaming features in double precision
 *     (hardware fpv5-d16 on Cortex-R5F) and quantizes to signed Q6.10:
 *       0: T_norm = (T - 25) / 50
 *       1: T_norm^2
 *       2: T_norm^3
 *       3: clamp(dT/dt_smooth * 5, -5, +5)   [tau_T=2s, tau_dT=8s]
 *       4: (T - ema30)  / 10                 [tau=30s]
 *       5: (T - ema180) / 25                 [tau=180s]
 *       6: (T - ema500) / 35                 [tau=500s]
 *       7: log1p(t / 30) / 4                 [turn-on elapsed time]
 *       8: exp(-t / 60)                      [fast turn-on relaxation]
 *       9: clamp((omega_dph[k] - omega_dph[k-1]) / 100, -4, +4) * 0.1
 *   - Runs the 100% pure-integer INT8/Q6.10 dilated TCN core
 *     (`gyro_tcn_step_q10`, 95.6 KB static ring buffers, zero float inside core)
 *     to emit `bias_comp_dph`, `bias_comp_mdph`, and compensated angular rate.
 */

#ifndef DRG_TCN_COMP_H
#define DRG_TCN_COMP_H

#include <stdbool.h>
#include <stdint.h>
#include "zu1cg_gyro_tcn.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Nominal R5F loop & TCN cadence constants */
#define DRG_TCN_DEFAULT_LOOP_HZ      1000U
#define DRG_TCN_DEFAULT_MODEL_HZ     5U
#define DRG_TCN_DEFAULT_DECIM_RATIO  (DRG_TCN_DEFAULT_LOOP_HZ / DRG_TCN_DEFAULT_MODEL_HZ) /* 200 ticks = 0.2 s */

/* Silicon DRG resonator self-thermometry defaults (11 kHz, -30 ppm/C -> -0.33 Hz/C) */
#define DRG_TCN_DEFAULT_T_REF_C      25.0
#define DRG_TCN_DEFAULT_TCF_HZ_PER_C (-0.33)
#define DRG_TCN_TEMP_MIN_C           (-40.0)
#define DRG_TCN_TEMP_MAX_C           (100.0)

/* Adapter configuration (POD, zero heap) */
typedef struct {
    uint32_t loop_hz;       /* Deterministic caller tick rate (default 1000 Hz) */
    uint32_t model_hz;      /* Trained TCN cadence (default 5 Hz, dt = 0.2 s) */
    uint32_t decim_ratio;   /* Ticks per TCN step (0 -> loop_hz / model_hz = 200) */
    bool     enabled;       /* Initial enable state (default true) */
    double   t_ref_c;       /* Reference temperature at PLL_ADJ = 0 Hz (default 25.0 C) */
    double   tcf_hz_per_c;  /* Resonator TCf for PLL self-thermometry (default -0.33 Hz/C) */
} drg_tcn_comp_cfg_t;

/* Per-tick compensation output */
typedef struct {
    int16_t  y_q10;          /* Raw TCN output in Q6.10 (scale 100/1024 deg/hr) */
    int32_t  bias_comp_mdph; /* Predicted deterministic gyro bias (milli-deg/hr) */
    double   bias_comp_dph;  /* Predicted deterministic gyro bias (deg/hr) */
    double   omega_comp_dps; /* Bias-compensated angular rate: omega_raw_dps - bias/3600 */
    bool     tcn_stepped;    /* True on the 5 Hz tick when gyro_tcn_step_q10 executed */
    bool     enabled;        /* True when compensation is active */
} drg_tcn_comp_out_t;

/* Read-only diagnostic snapshot */
typedef struct {
    bool     enabled;
    bool     initialized;
    uint32_t tick_1khz_count;
    uint32_t tcn_step_count;
    uint32_t decim_ratio;
    int16_t  last_y_q10;
    int32_t  bias_comp_mdph;
    double   bias_comp_dph;
    double   last_temp_c;
    int16_t  last_x_q10[GYRO_TCN_IN_CH];
} drg_tcn_comp_status_t;

/*
 * Static context for bare-metal R5F `.bss` placement (zero heap).
 * Total size ~98.1 KB (fits trivially in 255 MB R5F LPDDR4 partition).
 */
typedef struct {
    drg_tcn_comp_cfg_t cfg;
    gyro_tcn_state_t   tcn;

    bool     initialized;
    bool     enabled;
    bool     feat_primed;

    uint32_t decim_ratio;
    uint32_t decim_cnt;
    uint32_t tick_1khz_count;
    uint32_t tcn_step_count;

    /* 1 kHz -> 5 Hz anti-aliasing boxcar accumulators */
    double   temp_accum_c;
    double   omega_accum_dps;

    /* Strictly-causal 5 Hz streaming feature filter states */
    double   t_smooth_c;
    double   dt_dt_smooth;
    double   ema30_c;
    double   ema180_c;
    double   ema500_c;
    double   prev_omega_dph;

    /* Last computed outputs & diagnostics */
    int16_t  last_x_q10[GYRO_TCN_IN_CH];
    int16_t  last_y_q10;
    int32_t  last_bias_mdph;
    double   last_bias_dph;
    double   last_temp_c;

    /* Time-sliced 8-stage pipeline state (1 block/ms -> ~350 us peak on R5F) */
    int16_t  pipe_h[GYRO_TCN_HID_CH];
    uint8_t  pipe_stage;
    double   pipe_temp_c;
} drg_tcn_comp_ctx_t;

/* Populate default Stage 1 v4 R5F configuration (1 kHz -> 5 Hz, enabled). */
void drg_tcn_comp_default_cfg(drg_tcn_comp_cfg_t *cfg);

/* Initialize context from config (NULL uses defaults) and cold-reset TCN state. */
void drg_tcn_comp_init(drg_tcn_comp_ctx_t *ctx, const drg_tcn_comp_cfg_t *cfg);

/* Cold-start reset: clears ring buffers, causal EMAs, turn-on timer, and divider. */
void drg_tcn_comp_reset(drg_tcn_comp_ctx_t *ctx);

/* Enable or disable TCN thermal-hysteresis bias compensation at runtime. */
void drg_tcn_comp_set_enabled(drg_tcn_comp_ctx_t *ctx, bool enabled);

/*
 * Convert Stage 1 v4 40-bit PLL frequency shift (Hz) to resonator die
 * temperature (deg C) using configured silicon TCf self-thermometry.
 */
double drg_tcn_temp_from_pll_hz(const drg_tcn_comp_ctx_t *ctx, double pll_adj_hz);

/*
 * Direct 5 Hz streaming step (dt = 0.2 s): extracts 10 strictly-causal Q6.10
 * features from (temp_c, omega_meas_dph) and runs `gyro_tcn_step_q10`.
 */
void drg_tcn_comp_step_5hz(
    drg_tcn_comp_ctx_t *ctx,
    double temp_c,
    double omega_meas_dph,
    drg_tcn_comp_out_t *out
);

/*
 * Deterministic 1 kHz R5F supervisor tick: accumulates (temp_c, omega_raw_dps)
 * over `decim_ratio` ticks (200 ticks = 0.2 s -> 5 Hz), invokes the INT8 TCN
 * on each 5 Hz boundary, and holds `bias_comp_dph`/`bias_comp_mdph` in between.
 */
void drg_tcn_comp_tick_1khz(
    drg_tcn_comp_ctx_t *ctx,
    double temp_c,
    double omega_raw_dps,
    drg_tcn_comp_out_t *out
);

/*
 * Time-sliced 1 kHz R5F tick: spreads the 8 dilated residual blocks across 8
 * consecutive 1 ms ticks on each 5 Hz boundary (0-LSB bit-exact with
 * drg_tcn_comp_tick_1khz, keeping single-tick Cortex-R5F WCET < 450 us).
 */
void drg_tcn_comp_tick_1khz_sliced(
    drg_tcn_comp_ctx_t *ctx,
    double temp_c,
    double omega_raw_dps,
    drg_tcn_comp_out_t *out
);

/* Read diagnostic snapshot (safe anytime after init). */
void drg_tcn_comp_get_status(
    const drg_tcn_comp_ctx_t *ctx,
    drg_tcn_comp_status_t *status
);

/* Deterministic zero-libm math helpers (also unit-testable). */
double drg_tcn_log1p(double x);
double drg_tcn_exp_neg(double u);

#ifdef __cplusplus
}
#endif

#endif /* DRG_TCN_COMP_H */
