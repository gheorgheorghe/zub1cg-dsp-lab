/*
 * ZUBoard 1CG Stage 1 v6 - Bare-Metal Cortex-R5F GNC Flight Computer
 *
 * Zero-malloc, single-precision ISO C99 implementation of the Booster RTLS
 * flight-control stack ported from host/gnc_closed_loop.py:
 *   1. Cascaded 2-stage RBJ DF-II-T 3-axis structural-bending notch filter
 *      (defaults: 14.2 Hz Q=8.0, 23.8 Hz Q=10.0 @ 100 Hz)
 *   2. 15-state SO(3) adaptive error-state Kalman filter with:
 *      - Ring-buffered vibration Q/R inflation
 *      - Huber/Mahalanobis innovation clamping (default d_M > 3.0)
 *      - Progressive post-blackout GNSS & RadAlt re-acquisition annealing
 *      - Vertical-only sparse Joseph-form PSD radar altimeter / Doppler updates
 *   3. Two-stage Aero-Gridfin Glide + C1 smoothstep Blended TVC Hover-Slam
 *      guidance and rate-limited attitude/actuator command law
 *
 * Strict invariants:
 *   - Zero dynamic allocation (no malloc/calloc/realloc/free).
 *   - Single-precision float32 hot loop for Cortex-R5F VFPv3-D16 throughput.
 *   - Strictly causal estimator inputs only (sensor measurements & reference).
 */

#ifndef R5F_GNC_FLIGHT_COMPUTER_H
#define R5F_GNC_FLIGHT_COMPUTER_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Physical & math constants (float32) */
#define R5F_GNC_PI                   3.14159265358979323846f
#define R5F_GNC_G0                   9.80665f
#define R5F_GNC_DEG2RAD              0.01745329251994329577f
#define R5F_GNC_RAD2DEG              57.2957795130823208768f

/* Structural-bending notch defaults (100 Hz inner TVC rate loop) */
#define R5F_GNC_NOTCH_FS_DEFAULT_HZ  100.0f
#define R5F_GNC_NOTCH_F1_DEFAULT_HZ  14.2f
#define R5F_GNC_NOTCH_Q1_DEFAULT     8.0f
#define R5F_GNC_NOTCH_F2_DEFAULT_HZ  23.8f
#define R5F_GNC_NOTCH_Q2_DEFAULT     10.0f

/* Adaptive nav filter dimensions */
#define R5F_GNC_ESKF_DIM             15
#define R5F_GNC_RING_LEN             32

/* Flight phase codes (encoded in phase_flags[7:0]) */
enum {
    R5F_GNC_PHASE_FLIP_INIT          = 0U,
    R5F_GNC_PHASE_BOOSTBACK          = 1U,
    R5F_GNC_PHASE_EXO_COAST          = 2U,
    R5F_GNC_PHASE_ENTRY_BURN         = 3U,
    R5F_GNC_PHASE_ATM_ENTRY_COAST    = 4U,
    R5F_GNC_PHASE_AERO_GRIDFIN_GLIDE = 5U,
    R5F_GNC_PHASE_BLENDED_TRANSITION = 6U,
    R5F_GNC_PHASE_TERMINAL_HOVERSLAM = 7U,
    R5F_GNC_PHASE_TVC_ONLY_GLIDE     = 8U
};

/* Packed telemetry status bits (encoded in phase_flags[31:8]) */
#define R5F_GNC_PFLAG_NOTCH_ATTEN    (1U << 8)
#define R5F_GNC_PFLAG_CLAMP_ACTIVE   (1U << 9)
#define R5F_GNC_PFLAG_REACQ_ACTIVE   (1U << 10)
#define R5F_GNC_PFLAG_RADALT_LOCKED  (1U << 11)
#define R5F_GNC_PFLAG_NOTCH_ENABLED  (1U << 12)
#define R5F_GNC_PFLAG_CLOSED_6DOF    (1U << 13)
#define R5F_GNC_PFLAG_PLANT_LANDED   (1U << 14)
#define R5F_GNC_PFLAG_PROP_DEPLETED  (1U << 15)

/* Exact Cape Canaveral LZ-1 ENU landing pad coordinates matching booster_lz1_enu() */
#define R5F_BOOSTER_LZ1_EAST_M       (-64957.824f)
#define R5F_BOOSTER_LZ1_NORTH_M      (-8816.504f)
#define R5F_BOOSTER_LZ1_UP_M         (0.0f)

/* Single 3-axis RBJ Direct Form II Transposed biquad notch section */
typedef struct {
    float b0;
    float b1;
    float b2;
    float a1;
    float a2;
    float z1[3];
    float z2[3];
} r5f_biquad_notch_t;

/* Cascaded 2-stage 3-axis structural-bending notch filter */
typedef struct {
    r5f_biquad_notch_t stage[2];
    float fs_hz;
    float f1_hz;
    float q1;
    float f2_hz;
    float q2;
} r5f_cascaded_notch_t;

/* Parameters for innovation-clamped adaptive 15-state SO(3) nav filter */
typedef struct {
    float    huber_k;
    float    anneal_r0;
    float    anneal_tau_s;
    float    accel_noise_mps2;
    float    arw_dps_sqrt_hz;
    float    rrw_dps_sqrt_s;
    float    ba0_std;
    float    bg0_std;
    uint32_t aiding_decim;
    uint8_t  use_innovation_clamp;
    uint8_t  pad[3];
} r5f_nav_params_t;

/* Zero-malloc 15-state SO(3) adaptive nav filter state */
typedef struct {
    float p[3];
    float v[3];
    float R[9];                        /* Row-major 3x3 body -> nav */
    float ba[3];
    float bg[3];
    float P[R5F_GNC_ESKF_DIM][R5F_GNC_ESKF_DIM];
    float tmp_a[R5F_GNC_ESKF_DIM][R5F_GNC_ESKF_DIM];

    float    f_buf[R5F_GNC_RING_LEN][3];
    float    w_buf[R5F_GNC_RING_LEN][3];
    uint32_t buf_head;
    uint32_t buf_count;

    r5f_nav_params_t params;

    uint32_t step_count;
    uint8_t  in_blackout;
    uint8_t  radalt_locked;
    uint8_t  last_clamp_active;
    uint8_t  last_reacq_active;
    uint32_t reacq_events;

    float gnss_reacq_timer_s;
    float radalt_reacq_timer_s;
    float last_d_mahal;
    float max_d_mahal;
    float last_clamp_scale;
    float last_step_jump_m;
    float max_reacq_step_m;
    float last_q_mult;
    float last_r_mult;
} r5f_nav_clamped_t;

/* Complete Booster RTLS flight computer configuration */
typedef struct {
    float    pad_pos[3];
    float    mass_dry_kg;
    float    mass_prop0_kg;
    float    isp_s;
    float    t_max_mps2;
    float    t_min_mps2;
    float    cda_m2;
    float    cl_max_m2;
    float    max_aoa_deg;
    float    qbar_glide_pa;
    float    blend_top_m;
    float    blend_bot_m;
    float    max_gimbal_deg;
    float    max_gimbal_rate_dps;
    float    max_fin_deg;
    float    kr_att;
    float    kw_rate;
    float    max_alpha;
    float    notch_fs_hz;
    float    notch_f1_hz;
    float    notch_q1;
    float    notch_f2_hz;
    float    notch_q2;
    uint8_t  aero_glide_enabled;
    uint8_t  flex_notch_enabled;
    uint8_t  pad[2];
    r5f_nav_params_t nav;
} r5f_gnc_fc_config_t;

/* Per-step sensor and mission-reference input packet */
typedef struct {
    float    dt_s;
    float    t_cur_s;
    float    mass_prop_kg;
    float    w_meas_rads[3];
    float    f_meas_mps2[3];
    float    gnss_pos_m[3];
    float    radalt_m;
    float    raddop_vz_mps;
    float    R_ref[9];                 /* Row-major 3x3 reference attitude */
    float    w_ref_rads[3];
    uint8_t  gnss_valid;
    uint8_t  radalt_valid;
    uint8_t  raddop_valid;
    uint8_t  use_external_nav;
    uint8_t  notch_enabled;
    uint8_t  pad[3];
    float    ext_p_hat[3];
    float    ext_v_hat[3];
    float    ext_R_hat[9];
} r5f_gnc_fc_input_t;

/* Per-step actuator command and navigation telemetry output packet */
typedef struct {
    float    throttle;                 /* Normalized [0.0, 1.0] */
    float    t_cmd_mps2;               /* Commanded thrust acceleration (m/s^2) */
    float    gimbal_y_rad;             /* TVC Y-axis gimbal deflection (rad) */
    float    gimbal_z_rad;             /* TVC Z-axis gimbal deflection (rad) */
    float    tvc_gimbal_deg;           /* Rate-limited scalar gimbal angle (deg) */
    float    tvc_rate_cmd_dps;         /* Raw TVC gimbal rate demand (deg/s) */
    float    gridfin_y_rad;            /* Grid-fin Y deflection (rad) */
    float    gridfin_z_rad;            /* Grid-fin Z deflection (rad) */
    float    fin_defl_deg;             /* Scalar grid-fin deflection (deg) */
    float    w_aero_auth;              /* Aerodynamic authority blend [0, 1] */
    float    w_tvc_auth;               /* TVC authority blend [0, 1] */
    float    alpha_cmd[3];             /* Angular acceleration command (rad/s^2) */
    float    w_notched[3];             /* Notched body rate feedback (rad/s) */
    float    p_hat[3];                 /* Estimated position [E, N, U] (m) */
    float    v_hat[3];                 /* Estimated velocity [vE, vN, vU] (m/s) */
    float    R_hat[9];                 /* Estimated attitude (body -> nav) */
    float    mahalanobis_d;            /* Latest innovation Mahalanobis distance */
    float    clamp_scale;              /* Latest Huber clamp scale (0, 1] */
    float    step_jump_m;              /* Latest position correction jump (m) */
    float    q_mult;                   /* Adaptive process-noise multiplier */
    float    r_mult;                   /* Adaptive measurement-noise multiplier */
    uint32_t phase;                    /* R5F_GNC_PHASE_* */
    uint32_t phase_flags;              /* Packed phase + diagnostic bits */
    uint8_t  notch_attenuation_flag;   /* 1 when notch actively reduced rate energy */
    uint8_t  clamp_active;             /* 1 when Huber clamp engaged this step */
    uint8_t  reacq_active;             /* 1 during post-blackout annealing window */
    uint8_t  pad;
} r5f_gnc_fc_output_t;

/* Unified zero-malloc Cortex-R5F flight computer instance */
typedef struct {
    r5f_gnc_fc_config_t  cfg;
    r5f_cascaded_notch_t notch;
    r5f_nav_clamped_t    nav;
    float    tvc_gimbal_cmd_prev_deg;
    float    max_tvc_rate_cmd_dps;
    float    gridfin_glide_s;
    uint32_t step_count;
    uint32_t last_phase;
    uint32_t initialized;
} r5f_gnc_fc_t;

/* Standalone cascaded bending notch C ABI */
void r5f_cascaded_notch_init(
    r5f_cascaded_notch_t *state,
    float fs_hz,
    float f1_hz,
    float q1,
    float f2_hz,
    float q2
);

void r5f_cascaded_notch_step(
    r5f_cascaded_notch_t *state,
    const float in_3vec[3],
    float out_3vec[3],
    uint32_t enabled
);

/* Flight-computer prefixed C ABI wrappers (no macros) */
void r5f_gnc_notch_init(
    r5f_cascaded_notch_t *state,
    float fs_hz,
    float f1_hz,
    float q1,
    float f2_hz,
    float q2
);

void r5f_gnc_notch_reset(r5f_cascaded_notch_t *state);

void r5f_gnc_notch_step(
    r5f_cascaded_notch_t *state,
    const float in_3vec[3],
    float out_3vec[3],
    uint32_t enabled
);

/* Standalone innovation-clamped adaptive SO(3) nav filter C ABI */
void r5f_nav_clamped_init(
    r5f_nav_clamped_t *nav,
    const float p0[3],
    const float v0[3],
    const float R0[9],
    const r5f_nav_params_t *params
);

void r5f_nav_clamped_step(
    r5f_nav_clamped_t *nav,
    float dt_s,
    const float w_meas_rads[3],
    const float f_meas_mps2[3],
    const float gnss_pos_m[3],
    uint32_t gnss_valid,
    float radalt_m,
    uint32_t radalt_valid,
    float raddop_vz_mps,
    uint32_t raddop_valid
);

/* Full flight computer C ABI */
void r5f_gnc_fc_default_config(r5f_gnc_fc_config_t *cfg);

void r5f_gnc_fc_init(
    r5f_gnc_fc_t *fc,
    const r5f_gnc_fc_config_t *cfg,
    const float p0[3],
    const float v0[3],
    const float R0[9]
);

void r5f_gnc_fc_step(
    r5f_gnc_fc_t *fc,
    const r5f_gnc_fc_input_t *in,
    r5f_gnc_fc_output_t *out
);

/* Standalone zero-malloc 6-DOF rigid-body Booster plant (thrust + drag + grid-fin lift + SO(3)) */
typedef struct {
    float    p[3];              /* True ENU position [E, N, U] (m) */
    float    v[3];              /* True ENU velocity [vE, vN, vU] (m/s) */
    float    R[9];              /* True row-major 3x3 attitude (body -> nav) */
    float    w[3];              /* True body angular rate [wx, wy, wz] (rad/s) */
    float    f_b[3];            /* True body non-gravitational specific force (m/s^2) */
    float    pad_pos[3];        /* Target landing pad ENU [E, N, U] (m) */
    float    mass_dry_kg;       /* Dry mass (kg), default 25000.0 */
    float    mass_prop_kg;      /* Remaining propellant mass (kg) */
    float    isp_s;             /* Engine specific impulse (s), default 288.0 */
    float    cda_m2;            /* Retrograde drag area (m^2), default 32.0 */
    float    cl_max_m2;         /* Grid-fin max side-force area (m^2), default 18.0 */
    float    max_aoa_deg;       /* Stall clamp angle of attack (deg), default 18.0 */
    float    radalt_lock_m;     /* Radar altimeter acquisition ceiling AGL (m), default 3000.0 */
    float    qbar_pa;           /* Latest dynamic pressure (Pa) */
    float    tilt_true_deg;     /* True vertical tilt angle (deg) */
    float    max_tilt_deg;      /* Peak true tilt angle (deg) */
    float    pad_miss_m;        /* Horizontal distance from pad center (m) */
    float    agl_m;             /* True altitude above pad (m) */
    float    impact_speed_mps;  /* Latched 3D touchdown/termination speed (m/s) */
    float    impact_tilt_deg;   /* Latched touchdown/termination tilt (deg) */
    float    wind_east_mps;     /* Peak horizontal wind-gust shear East component (m/s) */
    float    wind_north_mps;    /* Peak horizontal wind-gust shear North component (m/s) */
    float    thrust_scale;      /* Main-engine thrust scale factor (1.0 = nominal) */
    float    isp_scale;         /* Engine specific-impulse scale factor (1.0 = nominal) */
    float    prop_reserve_kg;   /* Unusable ullage/pressurant cutoff reserve (kg), 0 when nominal */
    uint8_t  landed;            /* 1 once agl <= 0 (or loss-of-control termination) */
    uint8_t  active;            /* 1 when closed-loop 6-DOF integration enabled */
    uint8_t  prop_depleted;     /* 1 if usable landing propellant exhausted above pad */
    uint8_t  pad_bytes[1];
} r5f_booster_plant_6dof_t;

void r5f_booster_plant_6dof_init(
    r5f_booster_plant_6dof_t *plant,
    const r5f_gnc_fc_config_t *cfg_opt,
    const float p0[3],
    const float v0[3],
    const float R0[9],
    const float w0[3],
    const float f_b0[3],
    float mass_prop0_kg,
    float radalt_lock_m
);

void r5f_booster_plant_6dof_set_dispersions(
    r5f_booster_plant_6dof_t *plant,
    float wind_east_mps,
    float wind_north_mps,
    float thrust_scale,
    float isp_scale,
    float prop_reserve_kg
);

void r5f_booster_plant_6dof_step(
    r5f_booster_plant_6dof_t *plant,
    float dt_s,
    float t_cur_s,
    float t_cmd_mps2,
    const float alpha_cmd_rads2[3]
);

#ifdef __cplusplus
}
#endif

#endif /* R5F_GNC_FLIGHT_COMPUTER_H */
