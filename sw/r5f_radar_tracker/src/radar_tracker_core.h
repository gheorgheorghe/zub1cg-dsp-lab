/*
 * ZUBoard 1CG Stage 2 Radar — Pure ISO C99 Multi-Target Radar Tracker Core
 * with Zero-Float INT8 3D Split-KalmanNet Adaptive Gain (`zu1cg_split_kalmannet`).
 *
 * Portable across:
 *   - Bare-metal AMD Zynq UltraScale+ Cortex-R5F (`armr5-none-eabi-gcc`)
 *   - Linux host GCC unit testing (`gcc -std=c99 -Wall -Wextra -Werror -O2`)
 *
 * Zero heap allocation, zero libm dependency, zero Xilinx BSP dependency.
 */

#ifndef RADAR_TRACKER_CORE_H
#define RADAR_TRACKER_CORE_H

#include <stdbool.h>
#include <stdint.h>
#include "zu1cg_split_kalmannet.h"
#include "radar_track_mailbox.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. Stage 2 Radar AXI4-Lite Register Map (rtl/radar_rf/radar_rf_axis_wrap.sv)
 * ============================================================================ */
#define S2_DSP_SLOT_BASEADDR    0x80010000U

#define S2_REG_CTRL             0x00U  /* [0]=src_sel,[1]=echo_cont,[2]=start(W1P),[3]=dma_mode,[4]=rst,[5]=fifo_clr,[6]=win_r,[7]=win_d */
#define S2_REG_CFAR_CFG         0x04U  /* [15:0]=alpha_q8, [16]=nms_disable */
#define S2_REG_CFAR_MIN_POW     0x08U
#define S2_REG_ECHO_NOISE_CFG   0x0CU
#define S2_REG_ECHO_CLUT_TGT    0x10U
#define S2_REG_STATUS           0x80U  /* [0]=echo_busy,[1]=rdm_busy,[2]=fifo_empty,[3]=fifo_full,[4]=fifo_ovf,[5]=tx_ovf,[15:8]=fifo_cnt,[31:16]=last_cpi_det */
#define S2_REG_CPI_COUNT        0x84U
#define S2_REG_ECHO_CPI_COUNT   0x88U
#define S2_REG_GRID_INFO        0x8CU  /* {N_RANGE[15:0], M_PULSES[15:0]} */
#define S2_REG_DET_FIFO_META    0x90U  /* {cpi_id[7:0], doppler_bin[11:0], range_bin[11:0]} */
#define S2_REG_DET_FIFO_POW     0x94U  /* det_cut_power[31:0] */
#define S2_REG_DET_FIFO_NOISE   0x98U  /* det_noise_est[31:0] */
#define S2_REG_DET_FIFO_POP     0x9CU  /* W1P bit[0]=1 pops 1 entry */
#define S2_REG_SCRATCH          0xE8U
#define S2_SCRATCH_OVR_MAGIC    0xA5U  /* SCRATCH[31:24]: host dt/MTI override valid */
#define S2_REG_VERSION          0xECU  /* 0x5A55_0201 (Stage 2 Radar Rev 1) */

#define S2_VERSION_MAGIC_MASK   0xFFFF0000U
#define S2_VERSION_MAGIC_VAL    0x5A550000U
#define S2_VERSION_STAGE_SHIFT  8U
#define S2_VERSION_STAGE_RADAR  0x02U

#define S2_STATUS_DET_EMPTY     (1U << 2)
#define S2_STATUS_DET_FULL      (1U << 3)
#define S2_STATUS_DET_OVERFLOW  (1U << 4)

/* ============================================================================
 * 2. Ku-Band Radar Physics & Tracker Limits
 * ============================================================================ */
#define RADAR_C_LIGHT_MPS       299792458.0f
#define RADAR_DEFAULT_F0_HZ     13.6e9f
#define RADAR_DEFAULT_PRF_HZ    30000.0f
#define RADAR_DEFAULT_LAMBDA_M  (RADAR_C_LIGHT_MPS / RADAR_DEFAULT_F0_HZ)     /* 0.022043563 m */
#define RADAR_DEFAULT_R_UNAMB_M (RADAR_C_LIGHT_MPS / (2.0f * RADAR_DEFAULT_PRF_HZ)) /* 4996.541 m */
#define RADAR_DEFAULT_V_SPAN    (RADAR_DEFAULT_LAMBDA_M * RADAR_DEFAULT_PRF_HZ * 0.5f) /* 330.653 m/s */
#define RADAR_DEFAULT_V_MAX_MPS (RADAR_DEFAULT_V_SPAN * 0.5f)                 /* 165.327 m/s */

#define RADAR_MAX_RAW_DETS      64U
#define RADAR_MAX_CLUST_DETS    32U
#define RADAR_DEFAULT_N_RANGE   256U
#define RADAR_DEFAULT_M_PULSES  64U
#define RADAR_DEFAULT_MTI_NOTCH_MPS 8.0f  /* +/-1.5 Doppler bins @ 5.17 m/s/bin (0.0f = MTI off) */

/* Raw CFAR detection popped from AXI-Lite mailbox (0x90/0x94/0x98) */
typedef struct {
    uint16_t range_bin;
    uint16_t doppler_bin;
    uint8_t  cpi_id;
    uint32_t cut_power;
    uint32_t noise_est;
} radar_raw_det_t;

/* Clustered physical detection */
typedef struct {
    float    range_m;
    float    vel_mps;
    float    snr_db;
    uint16_t peak_range_bin;
    uint16_t peak_doppler_bin;
    uint32_t peak_power;
    uint32_t noise_est;
} radar_meas_t;

/* Tracker configuration (POD, zero heap) */
typedef struct {
    uint16_t n_range;         /* Range FFT bins (from GRID_INFO[31:16], default 256) */
    uint16_t m_pulses;        /* Doppler FFT bins (from GRID_INFO[15:0], default 64) */
    float    f0_hz;           /* Carrier frequency (default 13.6 GHz) */
    float    prf_hz;          /* Pulse repetition frequency (default 30 kHz) */
    uint8_t  m_confirm;       /* M-of-N confirmation hits (default 2) */
    uint8_t  n_confirm;       /* M-of-N confirmation window (default 3) */
    uint8_t  max_coast;       /* Max consecutive missed CPIs before delete (default 5) */
    float    gate_chi2;       /* 2-DOF Mahalanobis^2 association gate (default 25.0) */
    float    sigma_a_mps2;    /* Process accel std dev for reference CV-KF (default 12.0) */
    uint8_t  cluster_radius;  /* Bin radius for adjacent-hit merging (default 1) */
    float    mti_notch_mps;   /* Zero-Doppler MTI clutter notch |v_r| < mps (default 8.0, 0.0=off) */
} radar_tracker_cfg_t;

/* Optional hardware cycle/tick counter callback for profiling Split-KalmanNet */
typedef uint32_t (*radar_tick_fn_t)(void);

/* Bare-metal zero-heap 2-model Interacting Multiple Model (IMM-CV/CA) state (88 B) */
typedef struct {
    float mu[2];     /* Mode probabilities: [0]=CV (sigma_a=4), [1]=CA (sigma_j=150) */
    float x[2][3];   /* Per-mode 3-state vector [range_m, vel_mps, accel_mps2] */
    float P[2][6];   /* Symmetric 3x3 cov [p00, p01, p02, p11, p12, p22] per mode */
    float r_comb;    /* Combined IMM range estimate (m) */
    float v_comb;    /* Combined IMM radial velocity estimate (m/s) */
} radar_imm_state_t;

/* Internal per-track state (zero heap) */
typedef struct {
    uint32_t track_id;
    uint8_t  status;          /* RADAR_TRK_FREE / TENTATIVE / CONFIRMED / COASTING */
    uint8_t  hits;
    uint8_t  misses;
    uint8_t  age;
    uint8_t  recent_mask;     /* Bitmask of last N CPIs (bit 0 = most recent) */
    uint8_t  tbd_seeded;      /* Non-zero if initiated by Phase 2B tbd_2p1d_0 neural peak */

    /* Classical 2-state CV Kalman reference [r, v] + symmetric 2x2 P */
    float    ref_r;
    float    ref_v;
    float    p00;
    float    p01;
    float    p11;

    /* Classical 2-model IMM-CV/CA adaptive reference (bare-metal C99, 88 B) */
    radar_imm_state_t imm;

    /* INT8 3D Split-KalmanNet adaptive gain track state (256 B GRU state) */
    split_knet_state_t knet;
    float    knet_r;
    float    knet_v;
    float    knet_r_prev;
    float    knet_v_prev;
    float    knet_dr_upd_prev;
    float    knet_dv_upd_prev;

    /* Last associated measurement & telemetry */
    float    meas_r;
    float    meas_v;
    float    snr_db;
    float    innov_norm;
    float    k_gain_r;
    float    k_gain_v;
    uint16_t last_range_bin;
    uint16_t last_doppler_bin;
    int16_t  k_los_r_q12;
    int16_t  k_los_v_q12;
} radar_track_internal_t;

/* Full static multi-target tracker context (fits easily in R5F .bss) */
typedef struct {
    radar_tracker_cfg_t    cfg;
    radar_track_internal_t tracks[RADAR_MAX_TRACKS];
    uint32_t               next_track_id;
    uint32_t               cpi_processed;
    uint32_t               last_cpi_count;
    uint32_t               cpi_dropped;
    uint32_t               fifo_overflows;
    uint32_t               knet_calls;
    uint32_t               last_raw_count;
    uint32_t               last_clutter_notched_count;
    uint32_t               clutter_notched_count;
    uint32_t               last_clust_count;
    uint32_t               last_knet_ticks;
    uint32_t               last_knet_us;
    uint32_t               last_cpi_us;
    uint32_t               max_cpi_us;
    uint32_t               last_imm_ticks;
    uint32_t               last_cv_ticks;
    uint32_t               imm_calls;
    uint32_t               tbd_fused_inits;
    uint32_t               tbd_fused_reinforces;
    uint32_t               ticks_per_sec;
    radar_tick_fn_t        tick_fn;
} radar_tracker_ctx_t;

/* Populate default Ku-band Stage 2 configuration (256x64, M=2, N=3, coast=5). */
void radar_tracker_default_cfg(radar_tracker_cfg_t *cfg);

/* Initialize or reset tracker context (zero heap). */
void radar_tracker_init(radar_tracker_ctx_t *ctx, const radar_tracker_cfg_t *cfg);

/* Attach optional hardware tick counter (e.g. Cortex-R5F 100 MHz TTC) for latency profiling. */
void radar_tracker_set_profiler(radar_tracker_ctx_t *ctx, radar_tick_fn_t fn, uint32_t ticks_per_sec);

/* Configure zero-Doppler MTI clutter-notch half-width in m/s (0.0f disables MTI filtering). */
void radar_tracker_set_mti_notch(radar_tracker_ctx_t *ctx, float mps);

/* Return cumulative raw CFAR hits suppressed by the zero-Doppler MTI clutter notch. */
uint32_t radar_tracker_clutter_notched_count(const radar_tracker_ctx_t *ctx);

/* Decode packed 32-bit PL DET_FIFO_META + POW + NOISE into radar_raw_det_t. */
void radar_decode_fifo_entry(uint32_t meta, uint32_t pow, uint32_t noise, radar_raw_det_t *out);

/* Convert (range_bin, doppler_bin) to physical (range_m, vel_mps) using Ku-band physics. */
void radar_bin_to_phys(
    const radar_tracker_cfg_t *cfg,
    float range_bin,
    float doppler_bin,
    float *range_m_out,
    float *vel_mps_out
);

/* Cluster adjacent raw CFAR detections and convert to physical measurements. */
uint32_t radar_cluster_detections(
    const radar_tracker_cfg_t *cfg,
    const radar_raw_det_t *raw_dets,
    uint32_t n_raw,
    radar_meas_t *out_meas,
    uint32_t max_out
);

/*
 * Run one complete CPI tracking cycle:
 *   1. Cluster raw CFAR detections -> physical (range_m, vel_mps)
 *   2. Predict active tracks by dt_s
 *   3. Exact Hungarian GNN association with 2x2 Mahalanobis gating
 *   4. Update matched tracks with INT8 Split-KalmanNet + classical CV-KF reference
 *   5. Coast/delete unmatched tracks & initiate tentative tracks from unmatched hits
 */
void radar_tracker_step_cpi(
    radar_tracker_ctx_t *ctx,
    uint32_t pl_cpi_count,
    uint32_t pl_status,
    const radar_raw_det_t *raw_dets,
    uint32_t n_raw,
    float dt_s
);

/*
 * Phase 2B Neural Track-Before-Detect Peak Fusion (Sub-CFAR Track Initiator):
 * Extracts 3x3 NMS local maxima above `logit_thresh_q10` (Q6.10, e.g. 2048 = +2.0)
 * from a 64x64 `tbd_2p1d_0` output logit map (fftshifted Doppler, DC=32), applies
 * the active MTI clutter notch, forward-projects by async pipeline `latency_s`,
 * deduplicates against all existing tracks, and initiates (or reinforces) TENTATIVE
 * tracks for sub-CFAR low-SNR targets missed by single-CPI 2D CA-CFAR.
 * Returns the number of newly initiated + reinforced tracks.
 */
uint32_t radar_tracker_fuse_tbd_logits(
    radar_tracker_ctx_t *ctx,
    const int16_t y_logits_q10[4096],
    int16_t logit_thresh_q10,
    float dt_s,
    float latency_s
);

/* Pack live tracker state into a 640-byte shared DDR4 telemetry mailbox struct. */
void radar_tracker_export_mailbox(
    const radar_tracker_ctx_t *ctx,
    uint32_t pl_status,
    uint32_t seq_even,
    radar_track_mailbox_t *mb
);

/* Pack live bare-metal R5F 2-model IMM-CV/CA state into the 192-byte extension mailbox. */
void radar_tracker_export_imm_mailbox(
    const radar_tracker_ctx_t *ctx,
    uint32_t seq_even,
    radar_imm_mailbox_t *imm_mb
);

/* Count active and confirmed(+coasting) tracks. */
uint32_t radar_tracker_count_active(const radar_tracker_ctx_t *ctx);
uint32_t radar_tracker_count_confirmed(const radar_tracker_ctx_t *ctx);

/* Zero-libm math helpers (also unit-testable). */
float radar_fast_sqrtf(float x);
float radar_fast_logf(float x);
float radar_fast_log1pf(float x);
float radar_fast_asinhf(float x);
float radar_fast_expf(float x);

/* Bare-metal zero-heap 2-model IMM-CV/CA step (also directly unit-testable). */
void radar_imm_init(radar_imm_state_t *imm, float r0, float v0, float r_var, float v_var);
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
);

#ifdef __cplusplus
}
#endif

#endif /* RADAR_TRACKER_CORE_H */
