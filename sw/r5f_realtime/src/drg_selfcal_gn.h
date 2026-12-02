/*
 * ZUBoard 1CG Stage 1 v4 — Autonomous Cortex-R5F DRG Self-Calibration &
 * Nonlinear Gauss-Newton / Levenberg-Marquardt Electrostatic Tuning Engine.
 *
 * Pure deterministic ANSI/C99 module (zero dynamic allocation, zero libm or
 * Xilinx BSP header dependencies) suitable for both:
 *   - Bare-metal Cortex-R5F (psu_cortexr5_0 @ 1 kHz deterministic loop)
 *   - Host Linux GCC verification & Python golden-model cross-checking
 *
 * Implements:
 *   1. 4-Electrode (BT1, BT2, BX1, BX2) Finite-Difference Jacobian Probing &
 *      Damped Gauss-Newton / Levenberg-Marquardt Mode-Matching Solver
 *      (eliminates the 4V-vs-3-mode nullspace via rail-centering regularizer,
 *      handles quadratic (100 - V)^2 softening, tilt crosstalk, gap asymmetry,
 *      and N-bit DAC quantization).
 *   2. Fix 1A..3C SelfCal Architecture synced to Stage 1 v4 RTL (0x5A55_0104):
 *        - Fix 1A: CLQAdv dither-band notch / decoupling on SY -> CLQ
 *        - Fix 1B: Precision DITHER_DEMOD_PHASE (131.1 deg optimal null)
 *        - Fix 1C: Online I/Q auto-tracking demod phase observer
 *        - Fix 2A: Autonomous 300 K BT-Sweep calibration (OLS fit of k_F)
 *        - Fix 2B: Hardware DRIVE_PHI_TEMPCO (0xB0 base + 0xB4 k_F slope)
 *        - Fix 2C: DITHER_DEMOD_PHASE(PLLFreqAdj) scheduling + Mode-Reversal
 *        - Fix 3A: Dynamic dW*SX MIMO decoupling (0xBC) + matched FFWD rate
 *        - Fix 3B: Schmitt-trigger Slew-Aware CLQ Freeze (CTRL[11] + 0xB8)
 *        - Fix 3C: Slew-blanked SelfCal dQ integrator + sync dither FF +
 *                  rate-adaptive dither tapering (>100 dps -> +-300 dps range)
 */

#ifndef DRG_SELFCAL_GN_H
#define DRG_SELFCAL_GN_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. Stage 1 v4 AXI4-Lite Register Map (matches rtl/mems_hil/mems_hil_axis_wrap.sv)
 * ============================================================================ */
#define S1_REG_CTRL             0x00U  /* [0]=run,[1]=pll,[2]=agc,[3]=clq,[4]=ftr,[5]=rst,[9]=swap,[10]=raw,[11]=slew_frz */
#define S1_REG_DECIM_LPF        0x04U
#define S1_REG_PKT_FRAMES       0x08U
#define S1_REG_BASE_FTW         0x0CU
#define S1_REG_DX_REF           0x10U  /* Q2.22 signed */
#define S1_REG_SX_REF           0x14U  /* Q2.22 signed (FTR-setpoint sine dither) */
#define S1_REG_SY_REF           0x18U  /* Q2.22 signed */

/* Stage 1 v4 SelfCal / Dynamics Registers (0xB0..0xBC) */
#define S1_REG_DRIVE_PHI_BASE   0xB0U  /* 24-bit signed Q1.22 rad (1 deg = 73,205 LSB) */
#define S1_REG_DRIVE_PHI_FREQCO 0xB4U  /* 24-bit signed slope k_F for 40b PLL_ADJ */
#define S1_REG_SLEW_SX_THRESH   0xB8U  /* 24-bit unsigned Q2.22 |SX_ref - SX| freeze threshold */
#define S1_REG_CLQ_DECOUPLE_K   0xBCU  /* 16-bit signed Q2.14 dW*SX decoupling gain */

/* Live RO Telemetry Registers (0xC0..0xEC) */
#define S1_REG_DX_RO            0xC0U  /* Q2.22 signed */
#define S1_REG_DY_RO            0xC4U  /* Q2.22 signed */
#define S1_REG_SX_RO            0xC8U  /* Q2.22 signed */
#define S1_REG_SY_RO            0xCCU  /* Q2.22 signed */
#define S1_REG_PLL_ADJ_RO       0xD0U  /* 32-bit signed, 40b NCO LSB (1e6 / 2^40 Hz) */
#define S1_REG_AGC_ADJ_RO       0xD4U  /* 32-bit signed Q10.22 */
#define S1_REG_CLQ_ADJ_RO       0xD8U  /* 32-bit signed Q10.22 */
#define S1_REG_FTR_ADJ_RO       0xDCU  /* 32-bit signed Q10.22 */
#define S1_REG_PICKOFF_XY       0xE0U
#define S1_REG_STATUS           0xE4U  /* [0]=rdy,[1]=step,[2]=run,[3]=ovf,[4]=clq_slew_hold */
#define S1_REG_FRAME_CNT        0xE8U
#define S1_REG_VERSION          0xECU  /* 0x5A55_0104 (Stage 1 v4) */

/* CTRL bit masks */
#define CTRL_RUN                (1U << 0)
#define CTRL_PLL                (1U << 1)
#define CTRL_AGC                (1U << 2)
#define CTRL_CLQ                (1U << 3)
#define CTRL_FTR                (1U << 4)
#define CTRL_SOFT_RST           (1U << 5)
#define CTRL_STATE_LOAD         (1U << 6)
#define CTRL_PI_LOAD            (1U << 7)
#define CTRL_STREAM_RATE        (1U << 8)
#define CTRL_MODE_SWAP          (1U << 9)
#define CTRL_RAW_HOST           (1U << 10)
#define CTRL_CLQ_SLEW_FREEZE    (1U << 11)

/* STATUS bit masks */
#define STATUS_READY            (1U << 0)
#define STATUS_STEP_DONE        (1U << 1)
#define STATUS_RUN              (1U << 2)
#define STATUS_OVF              (1U << 3)
#define STATUS_CLQ_SLEW_HOLD    (1U << 4)

/* Stage 1 v4 fixed-point scaling constants */
#define DRG_HIL_FS_HZ           1000000.0
#define DRG_Q22_ONE_F           4194304.0
#define DRG_Q14_ONE_F           16384.0
#define DRG_PLL_40B_LSB_HZ      (1000000.0 / 1099511627776.0)
#define DRG_PI                  3.14159265358979323846
#define DRG_DEG2RAD             (DRG_PI / 180.0)
#define DRG_RAD2DEG             (180.0 / DRG_PI)

/* Electrostatic tuning physical bounds */
#define DRG_NUM_ELEC            4U
#define DRG_V_MIN               (-20.0)
#define DRG_V_MAX               (20.0)
#define DRG_V_BIAS_NOM          100.0
#define DRG_HZ_TO_QUAD_DPS      12.0

/* ============================================================================
 * 2. Feature Bitmask (Fix 1A..3C + Gauss-Newton)
 * ============================================================================ */
#define SELFCAL_FIX_1A_CLQADV           (1U << 0)
#define SELFCAL_FIX_1B_OPT_PHASE        (1U << 1)
#define SELFCAL_FIX_1C_AUTOTRACK_PHASE  (1U << 2)
#define SELFCAL_FIX_2A_BTSWEEP_CAL      (1U << 3)
#define SELFCAL_FIX_2B_DRIVE_PHI_TEMPCO (1U << 4)
#define SELFCAL_FIX_2C_PHASE_SCHED_MR   (1U << 5)
#define SELFCAL_FIX_3A_MIMO_DECOUPLE    (1U << 6)
#define SELFCAL_FIX_3B_SCHMITT_FREEZE   (1U << 7)
#define SELFCAL_FIX_3C_SLEW_BLANK_ADAPT (1U << 8)
#define SELFCAL_ENABLE_GN_TUNING        (1U << 9)
/* Fix 4A..4C: Real-Silicon Noise-Floor & Bandwidth Preservation Upgrades */
#define SELFCAL_FIX_4A_LMS_DITHER       (1U << 10) /* Sync adaptive LMS f_d + 2f_d canceller */
#define SELFCAL_FIX_4B_BANDLIM_DIFF     (1U << 11) /* Band-limited dsx/dt differentiator */
#define SELFCAL_FIX_4C_WIENER_TAU       (1U << 12) /* Optimal slow Wiener tau_SC + vib anti-latch */

#define SELFCAL_ALL_FIXES ( \
    SELFCAL_FIX_1A_CLQADV           | \
    SELFCAL_FIX_1B_OPT_PHASE        | \
    SELFCAL_FIX_1C_AUTOTRACK_PHASE  | \
    SELFCAL_FIX_2A_BTSWEEP_CAL      | \
    SELFCAL_FIX_2B_DRIVE_PHI_TEMPCO | \
    SELFCAL_FIX_2C_PHASE_SCHED_MR   | \
    SELFCAL_FIX_3A_MIMO_DECOUPLE    | \
    SELFCAL_FIX_3B_SCHMITT_FREEZE   | \
    SELFCAL_FIX_3C_SLEW_BLANK_ADAPT | \
    SELFCAL_ENABLE_GN_TUNING)

#define SELFCAL_ALL_FIXES_REALSILICON ( \
    SELFCAL_ALL_FIXES             | \
    SELFCAL_FIX_4A_LMS_DITHER     | \
    SELFCAL_FIX_4B_BANDLIM_DIFF   | \
    SELFCAL_FIX_4C_WIENER_TAU)

/* ============================================================================
 * 3. State Machines & Data Structures
 * ============================================================================ */
typedef enum {
    GN_ST_IDLE = 0,
    GN_ST_SETTLE_BASE,
    GN_ST_PROBE_BT1,
    GN_ST_PROBE_BT2,
    GN_ST_PROBE_BX1,
    GN_ST_PROBE_BX2,
    GN_ST_SOLVE_APPLY,
    GN_ST_CONVERGED,
    GN_ST_FAULT
} drg_gn_state_t;

typedef enum {
    SC_MODE_STANDBY = 0,
    SC_MODE_GN_TUNE,        /* Autonomous BT1/BT2/BX1/BX2 Gauss-Newton mode-matching */
    SC_MODE_BTSWEEP_CAL,    /* Fix 2A: 300 K symmetric BT1+BT2 sweep to fit k_F */
    SC_MODE_TRACKING,       /* Continuous closed-loop SelfCal + thermal re-trim monitor */
    SC_MODE_SLEW_HOLD       /* Fix 3B/3C: high-alpha maneuver guard (CLQ & dQ held) */
} drg_selfcal_mode_t;

typedef struct {
    double loop_hz;                 /* Deterministic R5F tick rate (default 1000 Hz) */
    uint32_t fix_mask;              /* Bitmask of SELFCAL_FIX_* enables */

    /* Gauss-Newton / LM solver knobs */
    double gn_delta_v;              /* Finite-difference probe step deltaV (default 0.50 V) */
    double gn_lambda_init;          /* Initial LM damping lambda (default 0.020) */
    double gn_lambda_min;           /* Minimum LM damping (default 1e-4) */
    double gn_lambda_max;           /* Maximum LM damping (default 10.0) */
    double gn_max_step_v;           /* Max single-iteration |dV| safety clamp (default 10.0 V) */
    double gn_w_cm;                 /* Common-mode rail-centering weight (default 0.15) */
    double gn_tol_split_hz;         /* Convergence threshold on |f1 - f2| (default 0.002 Hz) */
    double gn_tol_f0_hz;            /* Convergence threshold on |df_center| (default 0.002 Hz) */
    double gn_retrig_split_hz;      /* Auto re-trim trigger if |f1 - f2| exceeds (default 0.15 Hz) */
    double gn_retrig_f0_hz;         /* Auto re-trim trigger if |df_center| exceeds (default 0.50 Hz) */
    uint32_t gn_max_iters;          /* Max iterations per tuning cycle (default 14) */
    uint32_t gn_probe_settle_ticks; /* Settle ticks after each DAC poke (default 10 ms) */
    uint32_t gn_probe_avg_ticks;    /* Averaging ticks per probe measurement (default 4 ms) */
    uint8_t dac_bits;               /* Tuning DAC resolution (0=float64, 16=16-bit +-20V) */

    /* Fix 1A..1C: TOB / Dither Demodulator parameters */
    double dither_freq_hz;          /* FTR-setpoint sine dither freq (default 14.0 Hz) */
    double dither_amp_dps;          /* Nominal dither amplitude (default 3.5 dps) */
    double dither_sx_scale;         /* Q2.22 SX amplitude per dps (default 0.00085) */
    double demod_phase_init_deg;    /* Baseline/initial phase (128.2 deg baseline, 131.1 deg Fix 1B) */
    double demod_phase_opt_deg;     /* Optimal V-curve null phase (131.1 deg) */
    double autotrack_mu;            /* Fix 1C I/Q phase nulling step size (deg per error unit) */
    double sc_bias_tau_s;           /* SelfCal dQ bias estimator time constant (default 1.6 s) */

    /* Fix 2A..2C: Temperature / DRIVE_PHI_TEMPCO parameters */
    double drive_phi_base_deg;      /* Base electrical phase trim (deg, -> 0xB0) */
    double k_f_deg_per_hz;          /* d(DRIVE_PHI)/dF slope (+0.01974 deg/Hz -> 0xB4) */
    double k_demod_deg_per_hz;      /* Fix 2C d(DITHER_DEMOD_PHASE)/dF (-0.62 deg/Hz @ -0.25 Hz/K) */
    bool   enable_mode_reversal;    /* Fix 2C optional CTRL[9] periodic mode swap */
    uint32_t mr_half_period_ticks;  /* Half-cycle ticks for Mode Reversal (default 500 ms) */
    uint32_t mr_blank_ticks;        /* Blank ticks after each mode swap (default 150 ms) */

    /* Fix 3A..3C: High-Dynamics 1000 deg/s^2 & Dynamic Range parameters */
    double angular_gain;            /* DRG Bryan angular gain A_g (default 0.40) */
    double gamma_y_rad_s;           /* Sense damping w0 / Q_y (rad/s) */
    uint32_t slew_sx_thresh_q22;    /* Hardware 0xB8 Schmitt T_hi (default 1200 LSB) */
    double slew_alpha_thresh_dps2;  /* Fix 3C |dOmega/dt| slew-blank threshold (default 25 dps^2) */
    double adaptive_dither_start_dps; /* Start tapering dither above this rate (default 100 dps) */
    double adaptive_dither_stop_dps;  /* Fully taper dither by this rate (default 220 dps) */

    /* Fix 4A..4C: Real-Silicon LMS Dither Canceller, Band-Limited Diff & Wiener tau_SC */
    double lms_mu_fund;               /* Fundamental f_d LMS step size (default 0.004) */
    double lms_mu_harm2;              /* 2nd-harmonic 2f_d LMS step size (default 0.003) */
    double lms_hp_alpha;              /* DC-blocker pole before LMS error (default 0.985, ~2.4 Hz) */
    double diff_cutoff_hz;            /* Band-limited dsx/dt cutoff (default 80.0 Hz) */
    double sc_wiener_tau_s;           /* Optimal slow Wiener bias time constant (default 45.0 s) */
    uint32_t slew_max_hold_ticks;     /* Vibration anti-latch max hold ticks (default 2000 ms) */
} drg_selfcal_cfg_t;

/* Per-tick sensor & RTL status input to the R5F autonomous supervisor */
typedef struct {
    int32_t dx_q22;             /* S1_REG_DX_RO */
    int32_t dy_q22;             /* S1_REG_DY_RO */
    int32_t sx_q22;             /* S1_REG_SX_RO */
    int32_t sy_q22;             /* S1_REG_SY_RO */
    int32_t pll_adj_40b;        /* S1_REG_PLL_ADJ_RO (1e6 / 2^40 Hz/LSB) */
    int32_t agc_adj_q22;        /* S1_REG_AGC_ADJ_RO */
    int32_t clq_adj_q22;        /* S1_REG_CLQ_ADJ_RO */
    int32_t ftr_adj_q22;        /* S1_REG_FTR_ADJ_RO */
    uint32_t status_reg;        /* S1_REG_STATUS */
    uint32_t ctrl_reg;          /* S1_REG_CTRL */

    /* Direct physical observables (either decoded from registers or HIL plant bus) */
    bool use_direct_phys;       /* If true, use direct physical fields below for GN/SelfCal */
    double df_center_hz;        /* PLLFreqAdj - f_target (Hz) */
    double df_diag_hz;          /* Diagonal mode split f_x - f_y (Hz) */
    double clq_dps;             /* Closed-loop quadrature effort (dps eq.) */
    double omega_meas_dps;      /* Raw FTR / FFWD rate measurement (dps) */
    double dq_demod_i_err;      /* Optional direct dither I-channel residual */
    double dq_demod_q_err;      /* Optional direct dither Q-channel phase error (deg eq.) */
    double drive_phi_meas_deg;  /* Optional drive-basis phase measurement for Fix 2A BT-Sweep */
} drg_selfcal_in_t;

/* Per-tick hardware register & tuning-DAC command outputs from R5F supervisor */
typedef struct {
    double v_cmd[DRG_NUM_ELEC];     /* Commanded [BT1, BT2, BX1, BX2] (Volts, quantized) */
    bool v_cmd_dirty;               /* True whenever v_cmd changed this tick */

    /* Stage 1 v4 AXI-Lite register values to write */
    int32_t sx_ref_q22;             /* -> S1_REG_SX_REF (0x14) */
    int32_t drive_phi_base_q22;     /* -> S1_REG_DRIVE_PHI_BASE (0xB0) */
    int32_t drive_phi_freqco_reg;   /* -> S1_REG_DRIVE_PHI_FREQCO (0xB4) */
    uint32_t slew_sx_thresh_q22;    /* -> S1_REG_SLEW_SX_THRESH (0xB8) */
    int32_t clq_decouple_k_q14;     /* -> S1_REG_CLQ_DECOUPLE_K (0xBC) */
    uint32_t ctrl_set_mask;         /* CTRL bits to assert (e.g., CTRL_CLQ_SLEW_FREEZE) */
    uint32_t ctrl_clr_mask;         /* CTRL bits to clear (e.g., CTRL_MODE_SWAP) */
    bool hw_cfg_dirty;              /* True when 0xB0/0xB4/0xB8/0xBC/CTRL need refresh */

    /* Calibrated outputs & live diagnostics */
    double omega_cal_dps;           /* Bias- & dither-compensated calibrated rate (dps) */
    double omega_ffwd_dps;          /* High-bandwidth MIMO FFWD rate (dps) */
    double dither_cmd_dps;          /* Current injected dither tone (dps) */
    double dither_sub_dps;          /* Actual subtracted dither+2f_d estimate (dps) */
    double lms_a1;                  /* Fix 4A tracked fundamental sin(w_d t) gain */
    double lms_b1;                  /* Fix 4A tracked fundamental cos(w_d t) quad gain */
    double lms_a2;                  /* Fix 4A tracked 2nd-harmonic sin(2w_d t) gain */
    double lms_b2;                  /* Fix 4A tracked 2nd-harmonic cos(2w_d t) gain */
    double bias_est_dph;            /* Online SelfCal bias estimate (deg/hr) */
    double phi_demod_eff_deg;       /* Active DITHER_DEMOD_PHASE (deg) */
    double drive_phi_eff_deg;       /* Active DRIVE_PHI_BASE + k_F * df (deg) */
    double split_net_hz;            /* Current |f1 - f2| = hypot(df_diag, f_quad) */
    double mode_angle_deg;          /* Current principal mode angle theta_w (deg) */
    bool slew_blank_active;         /* True when Fix 3B/3C slew guard is holding */
    bool gn_converged;              /* True when GN mode-matching is locked */
} drg_selfcal_out_t;

/* Complete static state of the autonomous R5F SelfCal + GN supervisor */
typedef struct {
    drg_selfcal_cfg_t cfg;
    drg_selfcal_mode_t mode;
    drg_gn_state_t gn_state;
    uint32_t tick_count;

    /* Electrostatic tuning voltages (nominal & active probed) */
    double v_nom[DRG_NUM_ELEC];
    double v_active[DRG_NUM_ELEC];

    /* Gauss-Newton probing & solver state */
    double r_base[DRG_NUM_ELEC];
    double r_accum[DRG_NUM_ELEC];
    double J[DRG_NUM_ELEC][DRG_NUM_ELEC];
    double gn_lambda;
    double gn_last_cost;
    double gn_cond_est;
    double probe_step_signed;
    uint32_t gn_iter;
    uint32_t gn_total_iters;
    uint32_t gn_retrim_count;
    uint32_t probe_timer;
    uint32_t probe_avg_cnt;
    uint32_t gn_holdoff_ticks;

    /* Fix 2A: Autonomous 300 K BT-Sweep OLS regression state */
    uint32_t bt_step_idx;
    uint32_t bt_step_timer;
    uint32_t bt_num_steps;
    double bt_v_start;
    double bt_v_span;
    double bt_sum_x;
    double bt_sum_y;
    double bt_sum_xx;
    double bt_sum_xy;
    uint32_t bt_n_pts;
    bool bt_cal_done;
    double k_f_fitted_deg_per_hz;

    /* Fix 1A..1C / 2C / 3C: SelfCal dither, phase observer, bias & slew states */
    double dither_phase_rad;
    double phi_demod_offset_deg;    /* Fix 1C adaptive phase correction */
    double sc_bias_est_dph;         /* Fix 3C slew-blanked bias integrator */
    double clq_notch_z1;            /* Fix 1A 2nd-order dither notch state 1 */
    double clq_notch_z2;            /* Fix 1A 2nd-order dither notch state 2 */
    double prev_sx;
    double prev_omega_filt_dps;
    double est_alpha_dps2;
    bool slew_hold_latched;
    uint32_t slew_release_cnt;

    /* Fix 2C Mode Reversal state */
    bool mr_swap_active;
    uint32_t mr_timer;
    uint32_t mr_blank_rem;

    /* Fix 4A..4C: Synchronous LMS dither canceller, band-limited diff & anti-latch state */
    double lms_a1;                  /* Fundamental in-phase gain (initialized to 1.0) */
    double lms_b1;                  /* Fundamental quadrature phase-lag gain */
    double lms_a2;                  /* 2nd-harmonic sin(2*phi) gain */
    double lms_b2;                  /* 2nd-harmonic cos(2*phi) gain */
    double lms_hp_prev_in;          /* 1-pole DC blocker prev input */
    double lms_hp_prev_out;         /* 1-pole DC blocker prev output */
    double sx_diff_filt;            /* Band-limited sx low-pass state for Fix 4B */
    double prev_sx_diff_filt;       /* Previous band-limited sx state */
    bool   sx_diff_init;
    uint32_t slew_hold_dur_ticks;   /* Continuous slew-hold duration counter (anti-latch) */

    /* Hardware register dirty tracking */
    bool hw_initialized;
    int32_t last_drive_phi_base_q22;
    int32_t last_drive_phi_freqco_reg;
    int32_t last_clq_decouple_k_q14;
    uint32_t last_slew_thresh_q22;
} drg_selfcal_ctx_t;

/* ============================================================================
 * 4. Public API
 * ============================================================================ */

/* Populate config with verified Stage 1 v4 DRG defaults (all Fix 1A..3C + GN on) */
void drg_selfcal_default_cfg(drg_selfcal_cfg_t *cfg);

/* Initialize supervisor state (zero dynamic memory) */
void drg_selfcal_init(drg_selfcal_ctx_t *ctx, const drg_selfcal_cfg_t *cfg);

/* Trigger an immediate Gauss-Newton electrostatic mode-matching cycle */
void drg_selfcal_trigger_gn(drg_selfcal_ctx_t *ctx);

/* Trigger Fix 2A autonomous 300 K BT-Sweep calibration of k_F */
void drg_selfcal_trigger_btsweep(drg_selfcal_ctx_t *ctx, uint32_t num_steps, double v_span_v);

/* Advance the deterministic 1 kHz supervisor by one tick */
void drg_selfcal_step(drg_selfcal_ctx_t *ctx, const drg_selfcal_in_t *in, drg_selfcal_out_t *out);

/* Standalone linear algebra & quantization primitives (also unit-testable) */
double drg_quantize_dac(double v, uint8_t dac_bits);
bool   drg_solve_4x4(const double A[4][4], const double b[4], double x[4]);
double drg_cond_est_4x4(const double J[4][4]);
bool   drg_gn_compute_step(
    const double J[4][4],
    const double r[4],
    double lambda,
    double max_step_v,
    double dv_out[4]);

/* Stage 1 v4 exact fixed-point register encoders (bit-exact with RTL & Python) */
int32_t  drg_encode_drive_phi_base_q22(double phi_deg);
int32_t  drg_encode_drive_phi_freqco(double k_f_deg_per_hz);
int32_t  drg_encode_clq_decouple_k_q14(double df_diag_hz, double hil_fs_hz);
int32_t  drg_encode_sx_q22(double sx_norm);

/* Deterministic math helpers (no libm dependency required on bare-metal R5F) */
double drg_fabs(double x);
double drg_sqrt(double x);
double drg_hypot2(double a, double b);
void   drg_sincos(double rad, double *s_out, double *c_out);
double drg_atan2(double y, double x);

/* Real-silicon SelfCal design helpers (Fix 4A..4C) */
double drg_wiener_optimal_tau_s(double sc_white_asd_dph_rthz, double drift_rrw_dph_rts);
double drg_nearest_integer_period_dither_hz(double loop_hz, double target_hz);

const char *drg_gn_state_name(drg_gn_state_t st);
const char *drg_selfcal_mode_name(drg_selfcal_mode_t m);

#ifdef __cplusplus
}
#endif

#endif /* DRG_SELFCAL_GN_H */
