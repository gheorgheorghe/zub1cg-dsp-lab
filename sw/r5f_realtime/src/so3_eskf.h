/*
 * ZUBoard 1CG Stage 1 v4 Level 2 — Bare-Metal 15-State Quaternion SO(3) ESKF
 *
 * Pure deterministic ISO C99 implementation (zero heap, zero libm, zero BSP).
 *
 * State parameterization:
 *   Nominal (16D): p[3] (m), v[3] (m/s), q[4] Hamilton [w,x,y,z] (body->nav),
 *                  ba[3] (m/s^2), bg[3] (rad/s)
 *   Error   (15D): [dp(0..2), dv(3..5), dtheta(6..8), dba(9..11), dbg(12..14)]
 *
 * Design features for 500 MHz Cortex-R5F (VFPv3-D16):
 *   - Nominal kinematics in IEEE-754 double (`float64`) for <1e-11 m closure
 *     and exact 84.45-min spherical-Earth Schuler oscillation.
 *   - Sparse 3x3-block covariance propagation (`F P F^T + Q`) avoiding >70%
 *     of zero multiplications in naive dense 15x15 matmul.
 *   - Guaranteed-PSD Joseph-form measurement updates (`(I-KH)P(I-KH)^T + KRK^T`)
 *     with exact analytical 3x3 / 1x1 symmetric matrix inversion.
 */

#ifndef SO3_ESKF_H
#define SO3_ESKF_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SO3_ESKF_DIM      15
#define SO3_ESKF_G0       9.80665
#define SO3_ESKF_R_EARTH  6378137.0

typedef struct {
    /* Nominal state (IEEE-754 double for zero-drift integration) */
    double p[3];          /* Position [E, N, U] (m) */
    double v[3];          /* Velocity [vE, vN, vU] (m/s) */
    double q[4];          /* Hamilton quaternion [w, x, y, z] (body -> nav) */
    double ba[3];         /* Accelerometer bias (m/s^2) */
    double bg[3];         /* Gyroscope bias (rad/s) */

    /* 15x15 symmetric error-state covariance (row-major float64) */
    double P[SO3_ESKF_DIM][SO3_ESKF_DIM];

    /* Configuration */
    bool   spherical_gravity;
    bool   strapdown_only;
    double sig_a_nom;     /* m/s^2 */
    double sig_g_nom;     /* rad/s */
    double sig_ba_rw;     /* m/s^2 / sqrt(s) */
    double sig_bg_rw;     /* rad/s / sqrt(s) */

    /* Telemetry counters */
    uint32_t step_count;
} so3_eskf_t;

/* Initialize filter state and diagonal covariance P0. */
void so3_eskf_init(
    so3_eskf_t *kf,
    const double p0[3],
    const double v0[3],
    const double q0[4],
    double sig_a_nom,
    double sig_g_nom,
    double sig_bg_rw,
    double bg0_std,
    bool spherical_gravity,
    bool strapdown_only
);

/* Utility: convert Hamilton quaternion q=[w,x,y,z] -> 3x3 rotation matrix R (body->nav). */
void so3_quat_to_rotmat(const double q[4], double R[3][3]);

/* Utility: right-multiply quaternion q <- normalize(q (*) Exp(rotvec)). */
void so3_quat_boxplus(double q[4], const double dtheta[3]);

/*
 * Propagate nominal state and 15x15 error covariance across dt using midpoint
 * Bortz/trapezoidal strapdown mechanization and sparse 3x3-block F P F^T + Q.
 *   f_prev / f_curr : specific force at start & end of step (pass same ptr if ZOH)
 *   q_acc_mult, q_gyr_mult : adaptive process-noise std multipliers (>= 1.0)
 */
void so3_eskf_propagate(
    so3_eskf_t *kf,
    double dt,
    const double w_meas_rads[3],
    const double f_prev_mps2[3],
    const double f_curr_mps2[3],
    double q_acc_mult,
    double q_gyr_mult
);

/* 3-DOF GNSS position update (z = p_gnss, sigma_pos_m typically 0.45 m). */
void so3_eskf_update_gnss(
    so3_eskf_t *kf,
    const double p_gnss_m[3],
    double sigma_pos_m
);

/* 3-DOF Zero-Velocity Update (ZUPT: z = [0, 0, 0]^T, sigma_vel_mps typically 0.015..0.06). */
void so3_eskf_update_zupt(
    so3_eskf_t *kf,
    double sigma_vel_mps
);

/*
 * 3-DOF Body-Frame Non-Holonomic + Wheel-Speed/Airspeed Odometry update:
 *   z = [v_odo_mps, 0, 0]^T, h(x) = R^T v
 *   sigmas = [sig_vx_odo, sig_vy_nhc, sig_vz_nhc] (m/s)
 */
void so3_eskf_update_nhc_odo(
    so3_eskf_t *kf,
    double v_odo_mps,
    double sig_vx,
    double sig_vy,
    double sig_vz
);

/* 1-DOF Barometer / Radar-Altimeter radial altitude update (m). */
void so3_eskf_update_baro(
    so3_eskf_t *kf,
    double alt_meas_m,
    double sigma_alt_m
);

/* Extract 1-sigma position (m) and attitude (rad) uncertainties from diag(P). */
void so3_eskf_get_stds(
    const so3_eskf_t *kf,
    double pos_std_m[3],
    double att_std_rad[3]
);

#ifdef __cplusplus
}
#endif

#endif /* SO3_ESKF_H */
