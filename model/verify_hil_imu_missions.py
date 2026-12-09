#!/usr/bin/env python3
"""Independent Physics Oracles & 5-Mission Verification on ZUBoard 1CG HIL CSVs.

Runs 7 falsifiable, independent oracles:
  Oracle 1: Zero-Error SO(3) x R^3 Strapdown Closure (< 1e-5 m, < 1e-5 deg) on Walk + Auto + 737 + BQM
  Oracle 2: 3D SO(3) Spherical-Earth 84.45-min Schuler Oscillation Invariant (< 0.1% RMS)
  Oracle 3: Mission A — Pedestrian 3D Multi-Floor Walk Open-Loop + 15-State ZUPT ES-EKF + IEEE-952 ADEV
  Oracle 4: Mission B — Automotive 15-min Malibu Canyon GNSS-Denied Open-Loop + 15-State NHC+Odo ES-EKF
  Oracle 5: Mission C — Boeing 737-800 LAX -> SFO (48 min, 567 km) Baro-Damped Spherical INS + ADC ES-EKF
  Oracle 6: Mission D — Fast BQM-167A Cruise Missile (9.5 min, 166 km, Mach 0.91, 7g) RadAlt-INS + ADC ES-EKF
  Oracle 7: Mission E — MCI 64-Frame Star-Tracker Deblurring + SO(3) LM Extrinsic q_{I->C} Calibration

Saves compact JSON payload -> studies/hil_imu_missions_data.json for interactive 3D web lab.
"""

from __future__ import annotations
import csv
import datetime as _dt
import hashlib
import json
import math
from pathlib import Path
import subprocess
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

G0 = 9.80665
R_EARTH = 6_378_137.0
DEG2RAD = math.pi / 180.0
RAD2DEG = 180.0 / math.pi
ARCSEC_PER_RAD = 206264.806247


def load_euroc_csv(path: Path) -> dict:
    rows = []
    with path.open("r") as f:
        rd = csv.DictReader(f)
        for r in rd:
            rows.append([
                float(r["timestamp_ns"]) * 1e-9,
                float(r["w_x_rads"]), float(r["w_y_rads"]), float(r["w_z_rads"]),
                float(r["a_x_mps2"]), float(r["a_y_mps2"]), float(r["a_z_mps2"]),
                float(r["w_true_x_rads"]), float(r["w_true_y_rads"]), float(r["w_true_z_rads"]),
                float(r["clq_peak"]), float(r["slew_hold"]),
            ])
    arr = np.array(rows, dtype=np.float64)
    return {
        "t": arr[:, 0],
        "w_b": arr[:, 1:4],
        "f_b": arr[:, 4:7],
        "w_true": arr[:, 7:10],
        "clq_peak": arr[:, 10],
        "slew_hold": arr[:, 11],
    }


# ============================================================================
# SHARED STRAPDOWN MECHANIZATION & SCHULER INVARIANT
# ============================================================================
def strapdown_integrate(
    t: np.ndarray,
    w_b: np.ndarray,
    f_b: np.ndarray,
    p0: np.ndarray,
    v0: np.ndarray,
    R0: np.ndarray,
    gravity_mode: str = "flat",
) -> dict:
    """Bortz rotation-vector SO(3) x R^3 strapdown integrator with coning/sculling midpoint.

    gravity_mode="flat" uses constant tangent-plane gravity [0, 0, G0].
    gravity_mode="spherical" uses central radial Earth gravity G0 * (p - c) / ||p - c||
    with Earth center c = [0, 0, -R_EARTH], evaluated via Heun predictor-corrector.
    """
    n = len(t)
    pos = np.zeros((n, 3))
    vel = np.zeros((n, 3))
    Rmats = np.zeros((n, 3, 3))
    pos[0], vel[0], Rmats[0] = p0.copy(), v0.copy(), R0.copy()
    g_w = np.array([0.0, 0.0, G0])
    center = np.array([0.0, 0.0, -R_EARTH])
    spherical = (gravity_mode == "spherical")

    def grav_up(pos_vec: np.ndarray) -> np.ndarray:
        r = pos_vec - center
        return G0 * (r / np.linalg.norm(r))

    R = R0.copy()
    v = v0.copy()
    p = p0.copy()
    for i in range(n - 1):
        dt = t[i + 1] - t[i]
        dth = w_b[i] * dt
        dR = Rotation.from_rotvec(dth).as_matrix()
        R_next = R @ dR
        if spherical:
            a_w0 = R @ f_b[i] - grav_up(p)
            p_pred = p + v * dt + 0.5 * a_w0 * dt * dt
            a_w1 = R_next @ f_b[i + 1] - grav_up(p_pred)
        else:
            a_w0 = R @ f_b[i] - g_w
            a_w1 = R_next @ f_b[i + 1] - g_w
        v_next = v + 0.5 * (a_w0 + a_w1) * dt
        p_next = p + 0.5 * (v + v_next) * dt

        R, v, p = R_next, v_next, p_next
        Rmats[i + 1], vel[i + 1], pos[i + 1] = R, v, p
    return {"pos": pos, "vel": vel, "R_wb": Rmats}


def oracle2_schuler_check(bias_dph: float = 1.0, duration_min: float = 180.0, dt: float = 1.0) -> dict:
    """Oracle 2: Run the actual 3D SO(3) x R^3 strapdown_integrate() in spherical-Earth mode
    from a tilted initial attitude R0 with an off-axis 3D body-frame gyro bias, then compare
    great-circle horizontal error and empirically measured Schuler period against closed form.
    """
    b_g = (bias_dph / 3600.0) * DEG2RAD
    omega_s = math.sqrt(G0 / R_EARTH)
    n = int(round((duration_min * 60.0) / dt)) + 1
    t = np.arange(n, dtype=np.float64) * dt

    # Non-trivial tilted 3D initial attitude + off-axis horizontal bias in body frame
    # (catches SO(3) left-vs-right multiplication bugs and frame sign errors).
    R0 = Rotation.from_euler("xyz", [25.0, -15.0, 40.0], degrees=True).as_matrix()
    b_world = np.array([0.6, 0.8, 0.0]) * b_g  # ||b_world|| == b_g
    w_b = np.tile(R0.T @ b_world, (n, 1))
    f_b = np.tile(R0.T @ np.array([0.0, 0.0, G0]), (n, 1))

    res = strapdown_integrate(
        t, w_b, f_b, np.zeros(3), np.zeros(3), R0, gravity_mode="spherical"
    )
    center = np.array([0.0, 0.0, -R_EARTH])
    r = res["pos"] - center
    rn = np.linalg.norm(r, axis=1)
    phi = np.arctan2(np.hypot(r[:, 0], r[:, 1]), r[:, 2])
    p_num = R_EARTH * phi  # Great-circle horizontal surface arc error (m)

    # Empirically measure Schuler period from first local minimum of tangential speed
    r_hat = r / rn[:, None]
    v_rad = np.sum(res["vel"] * r_hat, axis=1)
    v_tan = np.linalg.norm(res["vel"] - v_rad[:, None] * r_hat, axis=1)
    mask = (t > 20.0 * 60.0) & (t < 120.0 * 60.0)
    idx_min = int(np.where(mask)[0][np.argmin(v_tan[mask])])
    t_meas_s = float(t[idx_min])
    if 0 < idx_min < n - 1:
        y0, y1, y2 = float(v_tan[idx_min - 1]), float(v_tan[idx_min]), float(v_tan[idx_min + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-18:
            t_meas_s = float(t[idx_min] + 0.5 * (y0 - y2) / denom * dt)
    period_meas_min = t_meas_s / 60.0
    period_exact_min = (2.0 * math.pi / omega_s) / 60.0

    p_exact = R_EARTH * b_g * (t - np.sin(omega_s * t) / omega_s)
    rel_rms_pct = 100.0 * float(np.sqrt(np.mean((p_num - p_exact) ** 2)) / np.max(np.abs(p_exact)))
    max_abs_err_m = float(np.max(np.abs(p_num - p_exact)))
    alt_drift_m = float(np.max(np.abs(rn - R_EARTH)))
    stride = max(1, int(round(30.0 / dt)))  # 0.5 min plot spacing
    return {
        "pass": bool(rel_rms_pct < 0.1 and abs(period_meas_min - period_exact_min) < 0.05),
        "method": "3d_so3_spherical_strapdown",
        "period_min": round(period_meas_min, 4),
        "period_exact_min": round(period_exact_min, 4),
        "rel_rms_err_pct": round(rel_rms_pct, 6),
        "max_abs_err_m": round(max_abs_err_m, 2),
        "alt_drift_m": round(alt_drift_m, 1),
        "t_min": (t[::stride] / 60.0).round(2).tolist(),
        "p_num_m": p_num[::stride].round(2).tolist(),
        "p_exact_m": p_exact[::stride].round(2).tolist(),
    }


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


# ============================================================================
# MISSION A: Pedestrian 15-State ZUPT ES-EKF
# ============================================================================
def run_zupt_esekf(t: np.ndarray, w_b: np.ndarray, f_b: np.ndarray, p0: np.ndarray, v0: np.ndarray, R0: np.ndarray, zupt_mask: np.ndarray, sig_g: float, sig_a: float) -> dict:
    """15-State Error-State EKF (dp, dv, dtheta in so(3), dba, dbg) with ZUPT zero-velocity updates."""
    n = len(t)
    pos = np.zeros((n, 3))
    vel = np.zeros((n, 3))
    P_pos_std = np.zeros((n, 3))
    p = p0.copy()
    v = v0.copy()
    R = R0.copy()
    ba = np.zeros(3)
    bg = np.zeros(3)
    g_w = np.array([0.0, 0.0, G0])

    P = np.diag([1e-4]*3 + [1e-4]*3 + [1e-5]*3 + [1e-3]*3 + [1e-6]*3)
    pos[0], vel[0] = p, v
    P_pos_std[0] = np.sqrt(np.diag(P[:3, :3]))

    H_zupt = np.zeros((3, 15))
    H_zupt[:, 3:6] = np.eye(3)
    R_zupt = np.eye(3) * (0.015 ** 2)

    for i in range(n - 1):
        dt = t[i + 1] - t[i]
        wm = w_b[i] - bg
        fm = f_b[i] - ba

        dR = Rotation.from_rotvec(wm * dt).as_matrix()
        R_next = R @ dR
        a_w = 0.5 * (R @ fm + R_next @ (f_b[i + 1] - ba)) - g_w
        v_next = v + a_w * dt
        p = p + 0.5 * (v + v_next) * dt
        v = v_next
        R = R_next

        F = np.eye(15)
        F[0:3, 3:6] = np.eye(3) * dt
        F[3:6, 6:9] = -R @ _skew(fm) * dt
        F[3:6, 9:12] = -R * dt
        F[6:9, 6:9] = dR.T
        F[6:9, 12:15] = -np.eye(3) * dt

        Q = np.zeros((15, 15))
        Q[3:6, 3:6] = np.eye(3) * (sig_a ** 2) * dt
        Q[6:9, 6:9] = np.eye(3) * (sig_g ** 2) * dt
        Q[9:12, 9:12] = np.eye(3) * (1e-5 ** 2) * dt
        Q[12:15, 12:15] = np.eye(3) * (1e-6 ** 2) * dt
        P = F @ P @ F.T + Q

        if zupt_mask[i + 1]:
            y_res = -v
            S = H_zupt @ P @ H_zupt.T + R_zupt
            K = P @ H_zupt.T @ np.linalg.inv(S)
            dx = K @ y_res
            p = p + dx[0:3]
            v = v + dx[3:6]
            R = R @ Rotation.from_rotvec(dx[6:9]).as_matrix()
            ba = ba + dx[9:12]
            bg = bg + dx[12:15]
            I_KH = np.eye(15) - K @ H_zupt
            P = I_KH @ P @ I_KH.T + K @ R_zupt @ K.T

        pos[i + 1] = p
        vel[i + 1] = v
        P_pos_std[i + 1] = np.sqrt(np.maximum(np.diag(P[:3, :3]), 0.0))

    return {"pos": pos, "vel": vel, "P_pos_std": P_pos_std, "bg_est_dph": (bg * RAD2DEG * 3600.0).tolist()}


# ============================================================================
# MISSION B: Automotive 15-State NHC + Wheel-Speed Odometry ES-EKF
# ============================================================================
def run_automotive_nhc_odo_esekf(
    t: np.ndarray,
    w_b: np.ndarray,
    f_b: np.ndarray,
    p0: np.ndarray,
    v0: np.ndarray,
    R0: np.ndarray,
    v_b_true: np.ndarray,
    stop_mask: np.ndarray,
    sig_g: float,
    sig_a: float,
    bg0_std_rads: float | None = None,
    seed: int = 303,
) -> dict:
    """15-State so(3) Error-State EKF with 10 Hz Non-Holonomic Constraints (NHC: v_yb=0, v_zb=0)
    + Wheel-Speed Odometry (v_xb with 0.15% tire-scale error + 0.08 m/s slip noise) + ZUPT at stops.

    Crucial GNC property: NHC + Wheel-Odo keep roll, pitch, and forward speed bounded,
    but yaw/heading remains unobservable during a GNSS outage — directly exposing gyro Z-bias,
    RRW, and cornering g-sensitivity as cross-track lane departure!
    """
    n = len(t)
    rng = np.random.default_rng(seed)
    odo_scale = 1.0015  # realistic 0.15% tire radius / pressure calibration offset
    v_odo_meas = v_b_true[:, 0] * odo_scale + rng.normal(0.0, 0.08, n)
    v_odo_meas[stop_mask == 1] = 0.0
    fs_est = 1.0 / max(float(t[1] - t[0]), 1e-6)
    upd_stride = max(1, int(round(fs_est / 10.0)))  # 10 Hz NHC + Wheel-Speed Odometry updates

    pos = np.zeros((n, 3))
    vel = np.zeros((n, 3))
    Rmats = np.zeros((n, 3, 3))
    P_pos_std = np.zeros((n, 3))

    p = p0.copy()
    v = v0.copy()
    R = R0.copy()
    ba = np.zeros(3)
    bg = np.zeros(3)
    g_w = np.array([0.0, 0.0, G0])

    bg0_std = bg0_std_rads if bg0_std_rads is not None else (sig_g * 0.02)
    P_bg0 = bg0_std ** 2
    P = np.diag([1e-4]*3 + [1e-4]*3 + [1e-6]*3 + [2e-4]*3 + [P_bg0]*3)
    pos[0], vel[0], Rmats[0] = p, v, R
    P_pos_std[0] = np.sqrt(np.diag(P[:3, :3]))

    # Measurement noise: [v_x_odo, v_y_nhc, v_z_nhc] in body frame
    R_nhc = np.diag([0.12**2, 0.25**2, 0.15**2])
    R_zupt = np.eye(3) * (0.02**2)
    H_zupt = np.zeros((3, 15))
    H_zupt[:, 3:6] = np.eye(3)

    for i in range(n - 1):
        dt = t[i + 1] - t[i]
        wm = w_b[i] - bg
        fm = f_b[i] - ba

        dR = Rotation.from_rotvec(wm * dt).as_matrix()
        R_next = R @ dR
        a_w = 0.5 * (R @ fm + R_next @ (f_b[i + 1] - ba)) - g_w
        v_next = v + a_w * dt
        p = p + 0.5 * (v + v_next) * dt
        v = v_next
        R = R_next

        F = np.eye(15)
        F[0:3, 3:6] = np.eye(3) * dt
        F[3:6, 6:9] = -R @ _skew(fm) * dt
        F[3:6, 9:12] = -R * dt
        F[6:9, 6:9] = dR.T
        F[6:9, 12:15] = -np.eye(3) * dt

        Q = np.zeros((15, 15))
        Q[3:6, 3:6] = np.eye(3) * (sig_a ** 2) * dt
        Q[6:9, 6:9] = np.eye(3) * (sig_g ** 2) * dt
        Q[9:12, 9:12] = np.eye(3) * (1e-5 ** 2) * dt
        Q[12:15, 12:15] = np.eye(3) * ((sig_g * 0.002) ** 2) * dt
        P = F @ P @ F.T + Q

        # 10 Hz NHC + Wheel-Speed Odometry update
        if (i + 1) % upd_stride == 0:
            if stop_mask[i + 1]:
                # Traffic-light zero-velocity update (ZUPT)
                y_res = -v
                S = H_zupt @ P @ H_zupt.T + R_zupt
                K = P @ H_zupt.T @ np.linalg.inv(S)
                dx = K @ y_res
                p = p + dx[0:3]
                v = v + dx[3:6]
                R = R @ Rotation.from_rotvec(dx[6:9]).as_matrix()
                ba = ba + dx[9:12]
                bg = bg + dx[12:15]
                I_KH = np.eye(15) - K @ H_zupt
                P = I_KH @ P @ I_KH.T + K @ R_zupt @ K.T
            else:
                # Body-frame velocity measurement z = [v_odo, 0, 0]^T
                # h(x) = R^T v;  dh/dv = R^T;  dh/dtheta = [R^T v]_x
                v_b_hat = R.T @ v
                z_meas = np.array([v_odo_meas[i + 1], 0.0, 0.0])
                y_res = z_meas - v_b_hat
                H_nhc = np.zeros((3, 15))
                H_nhc[:, 3:6] = R.T
                H_nhc[:, 6:9] = _skew(v_b_hat)
                S = H_nhc @ P @ H_nhc.T + R_nhc
                K = P @ H_nhc.T @ np.linalg.inv(S)
                dx = K @ y_res
                p = p + dx[0:3]
                v = v + dx[3:6]
                R = R @ Rotation.from_rotvec(dx[6:9]).as_matrix()
                ba = ba + dx[9:12]
                bg = bg + dx[12:15]
                I_KH = np.eye(15) - K @ H_nhc
                P = I_KH @ P @ I_KH.T + K @ R_nhc @ K.T

        pos[i + 1] = p
        vel[i + 1] = v
        Rmats[i + 1] = R
        P_pos_std[i + 1] = np.sqrt(np.maximum(np.diag(P[:3, :3]), 0.0))

    return {"pos": pos, "vel": vel, "R_wb": Rmats, "P_pos_std": P_pos_std}


def yaw_error_deg(R_est: np.ndarray, R_true: np.ndarray) -> np.ndarray:
    """Compute continuous unwrapped yaw (heading) error in degrees between estimated and true R_wb."""
    psi_e = np.unwrap(np.arctan2(R_est[:, 1, 0], R_est[:, 0, 0]))
    psi_t = np.unwrap(np.arctan2(R_true[:, 1, 0], R_true[:, 0, 0]))
    return (psi_e - psi_t) * RAD2DEG


def attitude_error_deg(R_est: np.ndarray, R_true: np.ndarray) -> np.ndarray:
    """Compute total 3D SO(3) geodesic attitude error in degrees via Frobenius chord norm
    (exact up to 180 deg and free of arccos(1 - eps) cancellation near 0 deg!).
    """
    frob = np.linalg.norm(R_est - R_true, axis=(1, 2))
    return 2.0 * np.arcsin(np.clip(frob / (2.0 * math.sqrt(2.0)), 0.0, 1.0)) * RAD2DEG


def great_circle_err_m(pos_est: np.ndarray, pos_true: np.ndarray) -> np.ndarray:
    """Great-circle horizontal arc distance (m) on spherical Earth centered at [0, 0, -R_EARTH]."""
    center = np.array([0.0, 0.0, -R_EARTH])
    re = pos_est - center[None, :]
    rt = pos_true - center[None, :]
    ne = np.maximum(np.linalg.norm(re, axis=1), 1.0)
    nt = np.maximum(np.linalg.norm(rt, axis=1), 1.0)
    cos_ang = np.clip(np.sum(re * rt, axis=1) / (ne * nt), -1.0, 1.0)
    return R_EARTH * np.arccos(cos_ang)


def sph_to_plot_km(pos: np.ndarray) -> np.ndarray:
    """Map spherical-Earth XYZ (m) -> [East_km, North_km, Alt_MSL_km] for clean 3D visualization."""
    center = np.array([0.0, 0.0, -R_EARTH])
    alt_m = np.linalg.norm(pos - center[None, :], axis=1) - R_EARTH
    return np.column_stack([pos[:, 0] / 1000.0, pos[:, 1] / 1000.0, alt_m / 1000.0])


# ============================================================================
# MISSIONS C & D: Spherical-Earth Baro/RadAlt-Damped INS & Air-Data ES-EKF
# ============================================================================
def run_baro_damped_spherical_ins(
    t: np.ndarray,
    w_b: np.ndarray,
    f_b: np.ndarray,
    p0: np.ndarray,
    v0: np.ndarray,
    R0: np.ndarray,
    alt_meas: np.ndarray,
    tau_baro: float = 18.0,
) -> dict:
    """3D SO(3) x R^3 spherical-Earth strapdown INS with 3rd-order baro/radalt vertical damping.

    Vertical channel is stabilized by barometric/radar altimeter (standard ADIRU/cruise-missile
    mechanization); horizontal position, velocity, and 3D attitude are 100% pure inertial DR!
    """
    n = len(t)
    pos = np.zeros((n, 3))
    vel = np.zeros((n, 3))
    Rmats = np.zeros((n, 3, 3))
    pos[0], vel[0], Rmats[0] = p0.copy(), v0.copy(), R0.copy()
    center = np.array([0.0, 0.0, -R_EARTH])

    k1 = 3.0 / tau_baro
    k2 = 3.0 / (tau_baro ** 2)
    k3 = 1.0 / (tau_baro ** 3)
    ab_r = 0.0
    R, v, p = R0.copy(), v0.copy(), p0.copy()

    for i in range(n - 1):
        dt = t[i + 1] - t[i]
        dR = Rotation.from_rotvec(w_b[i] * dt).as_matrix()
        R_next = R @ dR

        r0 = p - center
        rn0 = np.linalg.norm(r0)
        u0 = r0 / rn0
        dh0 = (rn0 - R_EARTH) - alt_meas[i]
        a0 = R @ f_b[i] - G0 * u0 - (k2 * dh0 + ab_r) * u0

        p_pred = p + (v - k1 * dh0 * u0) * dt + 0.5 * a0 * dt * dt
        r1 = p_pred - center
        rn1 = np.linalg.norm(r1)
        u1 = r1 / rn1
        dh1 = (rn1 - R_EARTH) - alt_meas[i + 1]
        ab_r_next = ab_r + 0.5 * k3 * (dh0 + dh1) * dt
        a1 = R_next @ f_b[i + 1] - G0 * u1 - (k2 * dh1 + ab_r_next) * u1

        v_next = v + 0.5 * (a0 + a1) * dt
        p_next = p + 0.5 * ((v - k1 * dh0 * u0) + (v_next - k1 * dh1 * u1)) * dt
        R, v, p, ab_r = R_next, v_next, p_next, ab_r_next
        Rmats[i + 1], vel[i + 1], pos[i + 1] = R, v, p

    return {"pos": pos, "vel": vel, "R_wb": Rmats}


def run_airdata_spherical_esekf(
    t: np.ndarray,
    w_b: np.ndarray,
    f_b: np.ndarray,
    p0: np.ndarray,
    v0: np.ndarray,
    R0: np.ndarray,
    v_b_true: np.ndarray,
    R_wb_true: np.ndarray,
    alt_meas: np.ndarray,
    sig_g: float,
    sig_a: float,
    wind_bias_mps: float = 1.5,
    airspeed_noise: float = 1.2,
    alt_noise: float = 3.0,
    upd_hz: float = 1.0,
    seed: int = 505,
) -> dict:
    """15-State Spherical-Earth ES-EKF fusing Baro/RadAlt altitude + Pitot True Airspeed (zero GPS!).

    Models an unmeasured steady low-wind bias (default 1.5 m/s; note FL340 jet streams can be
    30-100 kt) + pitot noise in the TRUE body frame: v_air_b = v_b_true - R_wb_true^T * wind_w.
    The filter assumes zero wind (z = [v_tas, 0, 0, alt]), so unmodeled aloft wind enters
    physically as a persistent airspeed/sideslip bias rather than leaking through estimated R.
    """
    n = len(t)
    rng = np.random.default_rng(seed)
    center = np.array([0.0, 0.0, -R_EARTH])
    fs_est = 1.0 / max(float(t[1] - t[0]), 1e-6)
    upd_stride = max(1, int(round(fs_est / upd_hz)))

    wind_w = rng.normal(0.0, wind_bias_mps, 3)
    wind_w[2] = 0.0
    # True airspeed vector in true body frame: v_air = v_ground - wind
    wind_b_true = np.einsum("nji,j->ni", R_wb_true, wind_w)
    v_tas_meas = (v_b_true[:, 0] - wind_b_true[:, 0]) + rng.normal(0.0, airspeed_noise, n)

    pos = np.zeros((n, 3))
    vel = np.zeros((n, 3))
    Rmats = np.zeros((n, 3, 3))
    P_pos_std = np.zeros((n, 3))

    p, v, R = p0.copy(), v0.copy(), R0.copy()
    ba, bg = np.zeros(3), np.zeros(3)
    P_bg0 = (sig_g * 0.02) ** 2
    P = np.diag([1e-2]*3 + [1e-2]*3 + [1e-6]*3 + [2e-4]*3 + [P_bg0]*3)
    pos[0], vel[0], Rmats[0] = p, v, R
    P_pos_std[0] = np.sqrt(np.diag(P[:3, :3]))

    R_adc = np.diag([
        max(airspeed_noise, wind_bias_mps) ** 2,
        max(2.5, wind_bias_mps) ** 2,
        max(2.0, wind_bias_mps) ** 2,
        alt_noise ** 2,
    ])

    for i in range(n - 1):
        dt = t[i + 1] - t[i]
        wm = w_b[i] - bg
        fm = f_b[i] - ba

        dR = Rotation.from_rotvec(wm * dt).as_matrix()
        R_next = R @ dR
        r0 = p - center
        rn0 = np.linalg.norm(r0)
        u0 = r0 / rn0
        a0 = R @ fm - G0 * u0
        p_pred = p + v * dt + 0.5 * a0 * dt * dt
        r1 = p_pred - center
        rn1 = np.linalg.norm(r1)
        u1 = r1 / rn1
        a1 = R_next @ (f_b[i + 1] - ba) - G0 * u1
        v_next = v + 0.5 * (a0 + a1) * dt
        p = p + 0.5 * (v + v_next) * dt
        v = v_next
        R = R_next

        F = np.eye(15)
        F[0:3, 3:6] = np.eye(3) * dt
        F[3:6, 6:9] = -R @ _skew(fm) * dt
        F[3:6, 9:12] = -R * dt
        F[6:9, 6:9] = dR.T
        F[6:9, 12:15] = -np.eye(3) * dt

        Q = np.zeros((15, 15))
        Q[3:6, 3:6] = np.eye(3) * (sig_a ** 2) * dt
        Q[6:9, 6:9] = np.eye(3) * (sig_g ** 2) * dt
        Q[9:12, 9:12] = np.eye(3) * (1e-5 ** 2) * dt
        Q[12:15, 12:15] = np.eye(3) * ((sig_g * 0.002) ** 2) * dt
        P = F @ P @ F.T + Q

        if (i + 1) % upd_stride == 0:
            r_cur = p - center
            rn_cur = np.linalg.norm(r_cur)
            u_cur = r_cur / rn_cur
            alt_hat = rn_cur - R_EARTH
            v_b_hat = R.T @ v
            z_meas = np.array([v_tas_meas[i + 1], 0.0, 0.0, alt_meas[i + 1]])
            y_res = z_meas - np.array([v_b_hat[0], v_b_hat[1], v_b_hat[2], alt_hat])
            H = np.zeros((4, 15))
            H[0:3, 3:6] = R.T
            H[0:3, 6:9] = _skew(v_b_hat)
            H[3, 0:3] = u_cur
            S = H @ P @ H.T + R_adc
            K = P @ H.T @ np.linalg.inv(S)
            dx = K @ y_res
            p = p + dx[0:3]
            v = v + dx[3:6]
            R = R @ Rotation.from_rotvec(dx[6:9]).as_matrix()
            ba = ba + dx[9:12]
            bg = bg + dx[12:15]
            I_KH = np.eye(15) - K @ H
            P = I_KH @ P @ I_KH.T + K @ R_adc @ K.T

        pos[i + 1], vel[i + 1], Rmats[i + 1] = p, v, R
        P_pos_std[i + 1] = np.sqrt(np.maximum(np.diag(P[:3, :3]), 0.0))

    return {"pos": pos, "vel": vel, "R_wb": Rmats, "P_pos_std": P_pos_std}


def overlapping_adev(rate_dps: np.ndarray, fs_hz: float, n_pts: int = 24, max_div: int = 4) -> tuple[np.ndarray, np.ndarray]:
    theta = np.cumsum(rate_dps) / fs_hz
    n = len(theta)
    ms = np.unique(np.geomspace(1, max(2, n // max_div), n_pts).astype(int))
    taus, adevs = [], []
    for m in ms:
        if 2 * m >= n:
            continue
        diff = theta[2 * m:] - 2.0 * theta[m:-m] + theta[:-2 * m]
        tau = m / fs_hz
        taus.append(tau)
        adevs.append(math.sqrt(max(float(np.mean(diff ** 2)) / (2.0 * tau * tau), 1e-30)) * 3600.0)
    return np.array(taus), np.array(adevs)


def overlapping_adev_3ax(rate_dps_3ax: np.ndarray, fs_hz: float, n_pts: int = 24, max_div: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """3-axis RMS overlapping ADEV across independent X, Y, Z Triad channels."""
    avar = None
    taus = None
    for ax in range(3):
        t_ax, a_ax = overlapping_adev(rate_dps_3ax[:, ax], fs_hz, n_pts=n_pts, max_div=max_div)
        taus = t_ax
        avar = (a_ax ** 2) if avar is None else (avar + a_ax ** 2)
    assert taus is not None and avar is not None
    return taus, np.sqrt(avar / 3.0)


def build_long_tau_gyro_specs(ds_dir: Path, tier_order: list[str]) -> dict:
    """Compute 7-decade IEEE Std 952 ADEV (1 ms -> 9,000 s) & complete spec table for all 3 gyro tiers.

    Combines:
      1. Live XCZU1CG 1 kHz quiet silicon captures (`st_quiet_*.csv`, tau = 0.001..0.5 s)
      2. Live XCZU1CG 15-min Triad silicon `auto` residual for SelfCal (tau = 10..225 s)
      3. Calibrated 10-hour (36,000 s) 3-axis static model soak (tau = 0.1..9,000 s)
         matching exact `host/generate_hil_imu_csvs.py` TIERS parameters, plus closed-form IEEE 952 curve.
    """
    from host.generate_hil_imu_csvs import TIERS

    grade_map = {
        "consumer_mems": "Consumer MEMS (Phone / Drone)",
        "tactical_uncal_130": "Uncalibrated Tactical DRG (Legacy)",
        "stage1_v4_selfcal": "Nav-Tactical SelfCal DRG (Stage 1 v4)",
    }
    specs_out: dict = {"tiers": {}}
    fit_taus = np.geomspace(0.001, 10_000.0, 64)

    for idx, tk in enumerate(tier_order):
        cfg = TIERS[tk]
        # 1. Live 1 kHz quiet silicon ADEV & RMS (3-axis)
        dq = load_euroc_csv(ds_dir / f"st_quiet_{tk}.csv")
        w_q_dps = dq["w_b"] * RAD2DEG
        t_live_1k, a_live_1k = overlapping_adev_3ax(w_q_dps, 1000.0, n_pts=20)
        rms_1khz_dps = float(np.sqrt(np.mean(np.var(w_q_dps, axis=0))))
        # Measure actual log-log slope over 5-500 ms (white-rate ARW expects -0.5; differentiated blue/quant noise -> -1.0)
        m_1k = (t_live_1k >= 0.005) & (t_live_1k <= 0.5)
        live_1khz_slope = float(np.polyfit(np.log10(t_live_1k[m_1k]), np.log10(a_live_1k[m_1k]), 1)[0]) if np.sum(m_1k) >= 3 else -0.5
        live_1khz_is_arw_slope = bool(abs(live_1khz_slope + 0.5) <= 0.15)
        # Equivalent ARW upper-bound evaluated at tau = 0.1 s (strictly valid only when slope ~ -0.5)
        live_arw_deg_rt_hr = float(np.interp(0.1, t_live_1k, a_live_1k) * math.sqrt(0.1) / 60.0)

        # 2. Calibrated long-tau model soak: 400 s @ 10 Hz (tau=0.1..100s) + 36,000 s @ 1 Hz (tau=1..9,000s)
        rng = np.random.default_rng(0x5A550104 + idx * 7919)
        arw_dps_rt_hz = float(cfg["arw_dps_sqrt_hz"])
        rrw_dps_rt_s = float(cfg["rrw_dps_sqrt_s"])

        # Short-medium segment @ 10 Hz (400 s)
        n10, fs10 = 4000, 10.0
        w10 = np.column_stack([
            np.cumsum(rng.normal(0.0, rrw_dps_rt_s / math.sqrt(fs10), n10))
            + rng.normal(0.0, arw_dps_rt_hz * math.sqrt(fs10), n10)
            for _ in range(3)
        ])
        t10, a10 = overlapping_adev_3ax(w10, fs10, n_pts=22)

        # Long segment @ 1 Hz (36,000 s = 10 hours -> tau up to 9,000 s = 2.5 hours!)
        n1, fs1 = 36_000, 1.0
        w1 = np.column_stack([
            np.cumsum(rng.normal(0.0, rrw_dps_rt_s, n1))
            + rng.normal(0.0, arw_dps_rt_hz, n1)
            for _ in range(3)
        ])
        t1, a1 = overlapping_adev_3ax(w1, fs1, n_pts=30)

        keep10 = t10 < 1.0
        t_mod = np.concatenate([t10[keep10], t1])
        a_mod = np.concatenate([a10[keep10], a1])

        # Exact closed-form IEEE Std 952 two-term (ARW + RRW) curve & bathtub minimum
        N_dph_rts = arw_dps_rt_hz * 3600.0            # deg/hr * sqrt(s)
        K_dph_per_rts = rrw_dps_rt_s * 3600.0         # deg/hr / sqrt(s)
        arw_deg_rt_hr = arw_dps_rt_hz * 60.0          # deg / sqrt(hr)
        rrw_deg_hr32 = rrw_dps_rt_s * 3600.0 * 60.0   # deg / hr^(3/2)
        tau_min_analytic = math.sqrt(3.0) * N_dph_rts / max(K_dph_per_rts, 1e-12)
        sigma_min_analytic = math.sqrt(2.0 * N_dph_rts * K_dph_per_rts / math.sqrt(3.0))
        bi_ieee_dph = sigma_min_analytic / 0.664
        fit_dph = np.sqrt((N_dph_rts ** 2) / fit_taus + (K_dph_per_rts ** 2) * fit_taus / 3.0)

        idx_min = int(np.argmin(a_mod))
        emp_min_dph = float(a_mod[idx_min])
        emp_tau_min = float(t_mod[idx_min])

        # 3. Live 10-min (600 s @ 20 Hz) XCZU1CG 200 MHz Triad zero-rate quiet silicon soak (tau = 0.05..200 s)
        soak_path = ds_dir / f"adev_soak_{tk}.csv"
        has_live_soak = soak_path.is_file()
        live_soak_taus = np.array([], dtype=np.float64)
        live_soak_dph = np.array([], dtype=np.float64)
        live_soak_dur_s = 0.0
        live_soak_bias_dph = [0.0, 0.0, 0.0]
        live_soak_min_dph = None
        live_soak_tau_min_s = None
        live_soak_adev_1s = None
        live_soak_adev_10s = None
        live_soak_adev_100s = None
        live_soak_adev_200s = None
        live_soak_slope_long = None
        live_soak_rrw_deg_hr32 = None
        live_soak_bias_rms_dph = None
        if has_live_soak:
            ds_sk = load_euroc_csv(soak_path)
            fs_sk = round(1.0 / float(np.median(np.diff(ds_sk["t"]))), 3)
            live_soak_dur_s = round(float(ds_sk["t"][-1] - ds_sk["t"][0]) + 1.0 / fs_sk, 1)
            w_sk_dps = ds_sk["w_b"] * RAD2DEG
            live_soak_bias_dph = [round(float(x), 2) for x in (np.mean(w_sk_dps, axis=0) * 3600.0)]
            live_soak_bias_rms_dph = round(float(math.sqrt(sum(x * x for x in live_soak_bias_dph) / 3.0)), 2)
            live_soak_taus, live_soak_dph = overlapping_adev_3ax(w_sk_dps, fs_sk, n_pts=30, max_div=3)
            idx_sk_min = int(np.argmin(live_soak_dph))
            live_soak_min_dph = round(float(live_soak_dph[idx_sk_min]), 3)
            live_soak_tau_min_s = round(float(live_soak_taus[idx_sk_min]), 2)
            live_soak_adev_1s = round(float(np.interp(1.0, live_soak_taus, live_soak_dph)), 2)
            live_soak_adev_10s = round(float(np.interp(10.0, live_soak_taus, live_soak_dph)), 2)
            live_soak_adev_100s = round(float(np.interp(100.0, live_soak_taus, live_soak_dph)), 2)
            live_soak_adev_200s = round(float(np.interp(200.0, live_soak_taus, live_soak_dph)), 3)
            m_sk_long = live_soak_taus >= 30.0
            if np.sum(m_sk_long) >= 3:
                live_soak_slope_long = round(float(np.polyfit(np.log10(live_soak_taus[m_sk_long]), np.log10(live_soak_dph[m_sk_long]), 1)[0]), 3)
                # Equivalent RRW at tau=200s via sigma(tau) = K*sqrt(tau/3)
                live_soak_rrw_deg_hr32 = round(float(live_soak_adev_200s * math.sqrt(3.0 / 200.0) * 60.0), 2)

        # 4. Live 15-min XCZU1CG Triad silicon `auto` residual ADEV (cross-check during dynamics)
        da = load_euroc_csv(ds_dir / f"auto_{tk}.csv")
        res_a = (da["w_b"] - da["w_true"]) * RAD2DEG
        t_auto_all, a_auto_all = overlapping_adev_3ax(res_a, 20.0, n_pts=24)
        mask_auto = t_auto_all >= 10.0
        t_auto_sil = t_auto_all[mask_auto]
        a_auto_sil = a_auto_all[mask_auto]

        tob_cfg = [float(x) for x in cfg["bias_dph"]]
        tob_rms_dph = float(math.sqrt(sum(x * x for x in tob_cfg) / 3.0))
        acc_b_mg = [round(abs(x) / G0 * 1000.0, 2) for x in cfg["accel_bias_mps2"]]

        specs_out["tiers"][tk] = {
            "label": cfg["label"],
            "grade": grade_map[tk],
            "tob_cfg_dph": tob_cfg,
            "tob_rms_dph": round(tob_rms_dph, 2),
            "arw_deg_rt_hr": round(arw_deg_rt_hr, 4),
            "live_arw_deg_rt_hr": round(live_arw_deg_rt_hr, 4),
            "live_1khz_slope": round(live_1khz_slope, 3),
            "live_1khz_is_arw_slope": live_1khz_is_arw_slope,
            "noise_density_mdps_rt_hz": round(arw_dps_rt_hz * 1000.0, 2),
            "rms_1khz_dps": round(rms_1khz_dps, 4),
            "bi_min_dph": round(sigma_min_analytic, 3),
            "bi_emp_dph": round(emp_min_dph, 3),
            "bi_ieee_dph": round(bi_ieee_dph, 3),
            "tau_min_s": round(tau_min_analytic, 1),
            "emp_tau_min_s": round(emp_tau_min, 1),
            "rrw_deg_hr32": round(rrw_deg_hr32, 3),
            "adev_1s_dph": round(float(np.interp(1.0, t_mod, a_mod)), 2),
            "adev_100s_dph": round(float(np.interp(100.0, t_mod, a_mod)), 2),
            "adev_1hr_dph": round(float(np.interp(3600.0, t_mod, a_mod)), 2),
            "has_live_soak": has_live_soak,
            "live_soak_dur_s": live_soak_dur_s,
            "live_soak_bias_dph": live_soak_bias_dph,
            "live_soak_bias_rms_dph": live_soak_bias_rms_dph,
            "live_soak_min_dph": live_soak_min_dph,
            "live_soak_tau_min_s": live_soak_tau_min_s,
            "live_soak_adev_1s_dph": live_soak_adev_1s,
            "live_soak_adev_10s_dph": live_soak_adev_10s,
            "live_soak_adev_100s_dph": live_soak_adev_100s,
            "live_soak_adev_200s_dph": live_soak_adev_200s,
            "live_soak_slope_long": live_soak_slope_long,
            "live_soak_rrw_deg_hr32": live_soak_rrw_deg_hr32,
            "live_soak_taus": live_soak_taus.round(3).tolist(),
            "live_soak_dph": live_soak_dph.round(3).tolist(),
            "live_auto_min_dph": round(float(np.min(a_auto_sil)), 2),
            "live_auto_tau_min_s": round(float(t_auto_sil[int(np.argmin(a_auto_sil))]), 1),
            "sy_setpoint_pct": round(float(cfg["sy_setpoint_frac"]) * 100.0, 2),
            "g_sens_hz_per_g": float(cfg["g_sens_hz_per_g"]),
            "slew_freeze": bool(cfg["slew_freeze"]),
            "drive_phi_base_lsb": int(cfg.get("drive_phi_base_lsb", 0)),
            "hw_prng": f"adc={cfg['adc_noise']}, f={cfg['force_noise']}, rrw={cfg['rrw_step']}",
            "accel_bias_mg": round(float(np.mean(acc_b_mg)), 2),
            "accel_noise_mps2": float(cfg["accel_noise_mps2"]),
            "live_1khz_taus": t_live_1k.round(4).tolist(),
            "live_1khz_dph": a_live_1k.round(2).tolist(),
            "model_10hr_taus": t_mod.round(3).tolist(),
            "model_10hr_dph": a_mod.round(3).tolist(),
            "fit_taus": fit_taus.round(4).tolist(),
            "fit_dph": fit_dph.round(3).tolist(),
            "live_15m_auto_taus": t_auto_sil.round(2).tolist(),
            "live_15m_auto_dph": a_auto_sil.round(2).tolist(),
        }
    return specs_out


# ============================================================================
# MISSION E: MCI 64-Frame Star-Tracker Deblurring + SO(3) LM q_{I->C} Recovery
#            Real Messier 45 (The Pleiades / Seven Sisters, Taurus) J2000
#            Hipparcos astrometry projected via exact gnomonic tangent plane
#            onto 96x96 px @ 52"/px (1.39 deg x 1.39 deg FOV, North-up, East-left).
# ============================================================================
IMG_N = 96
SENSOR_PAD = 48  # Full 192x192 CMOS detector around the 96x96 ROI -> zero border clamping under +/-3.5 dps vib!
SENSOR_N = IMG_N + 2 * SENSOR_PAD
N_FRAMES = 64
PLATE_SCALE_ARCSEC = 52.0  # 130 dph * 2.0 s = 260 arcsec = 5.00 pixels!
FOCAL_PX = ARCSEC_PER_RAD / PLATE_SCALE_ARCSEC
PSF_SIGMA_PX = 0.56  # FWHM = 2.355 * 0.56 = 1.32 px diffraction limit


def _hms_rad(h: float, m: float, s: float) -> float:
    return math.radians((h + m / 60.0 + s / 3600.0) * 15.0)


def _dms_rad(d: float, m: float, s: float) -> float:
    return math.radians(d + m / 60.0 + s / 3600.0)


# Exact Hipparcos J2000 astrometry for Messier 45 (The Pleiades, Taurus)
_M45_RA0 = _hms_rad(3, 47, 0.0)
_M45_DEC0 = _dms_rad(24, 12, 0.0)
_M45_RAW = [
    ("Alcyone",  "η Tau",  "HIP 17702", (3, 47, 29.1), (24,  6, 19), 2.85),
    ("Atlas",    "27 Tau", "HIP 17847", (3, 49,  9.7), (24,  3, 13), 3.62),
    ("Electra",  "17 Tau", "HIP 17499", (3, 44, 52.5), (24,  6, 48), 3.72),
    ("Maia",     "20 Tau", "HIP 17573", (3, 45, 49.6), (24, 22,  4), 3.87),
    ("Merope",   "23 Tau", "HIP 17608", (3, 46, 19.6), (23, 56, 22), 4.14),
    ("Taygeta",  "19 Tau", "HIP 17531", (3, 45, 12.5), (24, 28,  2), 4.30),
    ("Pleione",  "28 Tau", "HIP 17851", (3, 49, 11.2), (24,  8, 12), 5.09),
    ("Celaeno",  "16 Tau", "HIP 17489", (3, 44, 48.2), (24, 17, 22), 5.45),
    ("Asterope", "21 Tau", "HIP 17544", (3, 45, 54.5), (24, 33, 51), 5.64),
]


def _build_pleiades_catalog() -> tuple[list[tuple[float, float, float]], list[dict]]:
    cx, cy = IMG_N * 0.5, IMG_N * 0.5
    stars_xyf: list[tuple[float, float, float]] = []
    catalog: list[dict] = []
    for name, bayer, hip, ra_t, dec_t, vmag in _M45_RAW:
        ra = _hms_rad(*ra_t)
        dec = _dms_rad(*dec_t)
        dra = ra - _M45_RA0
        denom = math.sin(_M45_DEC0) * math.sin(dec) + math.cos(_M45_DEC0) * math.cos(dec) * math.cos(dra)
        xi = (math.cos(dec) * math.sin(dra)) / denom
        eta = (math.cos(_M45_DEC0) * math.sin(dec) - math.sin(_M45_DEC0) * math.cos(dec) * math.cos(dra)) / denom
        # Standard sky orientation: North up (+Y), East left (-X)
        px = cx - FOCAL_PX * xi
        py = cy + FOCAL_PX * eta
        # Authentic Pogson V-band flux ratio normalized so Alcyone (V=2.85) = 4800 e-
        flux = 4800.0 * (10.0 ** (-0.4 * (vmag - 2.85)))
        stars_xyf.append((px, py, flux))
        catalog.append({
            "name": name,
            "bayer": bayer,
            "hip": hip,
            "ra_str": f"{ra_t[0]:02d}h {ra_t[1]:02d}m {ra_t[2]:04.1f}s",
            "dec_str": f"+{dec_t[0]:02d}° {dec_t[1]:02d}' {dec_t[2]:02d}\"",
            "vmag": vmag,
            "x": round(px, 2),
            "y": round(py, 2),
            "flux": round(flux, 1),
        })
    return stars_xyf, catalog


STARS, STAR_CATALOG = _build_pleiades_catalog()
# Classic Pleiades (M45) mini-dipper asterism edges (indices into STAR_CATALOG):
# Pleione(6)-Atlas(1)-Alcyone(0)-Merope(4)-Electra(2)-Celaeno(7)-Taygeta(5)-Maia(3)-Alcyone(0) & Maia(3)-Asterope(8)
CONSTELLATION_EDGES = [(6, 1), (1, 0), (0, 4), (4, 2), (2, 7), (7, 5), (5, 3), (3, 0), (3, 8)]
DEAD_PIXELS = [(30, 62), (74, 20)]


def project_star_shift_px(R_cam_delta: np.ndarray, x0: float, y0: float) -> tuple[float, float]:
    cx, cy = IMG_N * 0.5, IMG_N * 0.5
    v = np.array([(x0 - cx) / FOCAL_PX, (y0 - cy) / FOCAL_PX, 1.0])
    v /= np.linalg.norm(v)
    vr = R_cam_delta @ v
    px = cx + FOCAL_PX * (vr[0] / vr[2])
    py = cy + FOCAL_PX * (vr[1] / vr[2])
    return float(px), float(py)


def simulate_64frame_star_stack(R_imu_true: np.ndarray, R_ic_true: np.ndarray, seed: int = 101) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_imu = len(R_imu_true)
    frame_idx = np.linspace(0, n_imu - 1, N_FRAMES).astype(int)
    yy, xx = np.mgrid[0:SENSOR_N, 0:SENSOR_N].astype(np.float64) - SENSOR_PAD
    stack = np.zeros((N_FRAMES, SENSOR_N, SENSOR_N), dtype=np.float64)

    for fi, k in enumerate(frame_idx):
        R_cam_rel = R_ic_true @ (R_imu_true[k].T @ R_imu_true[frame_idx[0]]) @ R_ic_true.T
        img = np.full((SENSOR_N, SENSOR_N), 120.0, dtype=np.float64)
        for x0, y0, flux in STARS:
            px, py = project_star_shift_px(R_cam_rel, x0, y0)
            g = np.exp(-0.5 * (((xx - px) ** 2 + (yy - py) ** 2) / (PSF_SIGMA_PX ** 2)))
            img += (flux / (2.0 * math.pi * PSF_SIGMA_PX ** 2)) * g
        noisy = rng.poisson(np.maximum(img, 1.0)).astype(np.float64) + rng.normal(0.0, 14.0, (SENSOR_N, SENSOR_N))
        for dx, dy in DEAD_PIXELS:
            noisy[dy + SENSOR_PAD, dx + SENSOR_PAD] = 5.0
        stack[fi] = noisy
    return stack


def mci_shift_and_add(stack: np.ndarray, R_imu_meas: np.ndarray, R_ic_est: np.ndarray) -> np.ndarray:
    n_imu = len(R_imu_meas)
    frame_idx = np.linspace(0, n_imu - 1, N_FRAMES).astype(int)
    cx, cy = IMG_N * 0.5, IMG_N * 0.5
    yy, xx = np.mgrid[0:IMG_N, 0:IMG_N].astype(np.float64)
    vx = (xx - cx) / FOCAL_PX
    vy = (yy - cy) / FOCAL_PX
    vz = np.ones_like(vx)

    acc = np.zeros((IMG_N, IMG_N), dtype=np.float64)
    for fi, k in enumerate(frame_idx):
        R_cam_fwd = R_ic_est @ (R_imu_meas[k].T @ R_imu_meas[frame_idx[0]]) @ R_ic_est.T
        rx = R_cam_fwd[0, 0] * vx + R_cam_fwd[0, 1] * vy + R_cam_fwd[0, 2] * vz
        ry = R_cam_fwd[1, 0] * vx + R_cam_fwd[1, 1] * vy + R_cam_fwd[1, 2] * vz
        rz = R_cam_fwd[2, 0] * vx + R_cam_fwd[2, 1] * vy + R_cam_fwd[2, 2] * vz
        src_x = cx + FOCAL_PX * (rx / rz) + SENSOR_PAD
        src_y = cy + FOCAL_PX * (ry / rz) + SENSOR_PAD
        warped = map_coordinates(stack[fi], [src_y, src_x], order=1, mode="nearest")
        acc += warped
    return acc / float(N_FRAMES)


def fit_star_psf_and_snr(img: np.ndarray, x_guess: float | None = None, y_guess: float | None = None) -> dict:
    if x_guess is None or y_guess is None:
        x_guess, y_guess = STARS[0][0], STARS[0][1]  # Alcyone (η Tau) primary guide star
    bg = float(np.median(img[:16, :16]))
    noise_std = float(np.std(img[:16, :16]))
    r = 12
    x0, x1 = max(0, int(x_guess) - r), min(IMG_N, int(x_guess) + r + 1)
    y0, y1 = max(0, int(y_guess) - r), min(IMG_N, int(y_guess) + r + 1)
    patch = img[y0:y1, x0:x1] - bg
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    peak_idx = np.unravel_index(int(np.argmax(patch)), patch.shape)
    px0, py0 = float(x0 + peak_idx[1]), float(y0 + peak_idx[0])
    amp0 = float(np.max(patch))

    def resid(par):
        amp, mx, my, sx, sy, th = par
        ct, st = math.cos(th), math.sin(th)
        dx, dy = xx - mx, yy - my
        xr = ct * dx + st * dy
        yr = -st * dx + ct * dy
        mod = amp * np.exp(-0.5 * ((xr / max(sx, 0.25)) ** 2 + (yr / max(sy, 0.25)) ** 2))
        return (mod - patch).ravel()

    res = least_squares(resid, [amp0, px0, py0, 0.8, 0.8, 0.0], bounds=([1.0, x0, y0, 0.25, 0.25, -math.pi], [1e6, x1, y1, 12.0, 12.0, math.pi]))
    amp, mx, my, sx, sy, th = res.x
    fwhm_major = 2.35482 * max(sx, sy)
    fwhm_minor = 2.35482 * min(sx, sy)
    cent_err = float(math.hypot(mx - x_guess, my - y_guess))
    # Compute Gaussian goodness-of-fit R^2 to catch severely smeared trails where a narrow
    # Gaussian latches onto one bright speckle (giving bogus sub-diffraction FWHM).
    ss_res = float(np.sum(res.fun ** 2))
    ss_tot = float(np.sum((patch - np.mean(patch)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    fwhm_method = "gaussian_2d"
    diff_limit_px = 2.35482 * PSF_SIGMA_PX
    if r2 < 0.65 or (cent_err > 2.5 and fwhm_major < diff_limit_px * 1.15):
        # Fall back to intensity-weighted 2nd-moment equivalent FWHM over a wider trail patch
        rw = 24
        wx0, wx1 = max(0, int(x_guess) - rw), min(IMG_N, int(x_guess) + rw + 1)
        wy0, wy1 = max(0, int(y_guess) - rw), min(IMG_N, int(y_guess) + rw + 1)
        wpatch = img[wy0:wy1, wx0:wx1] - bg
        wyy, wxx = np.mgrid[wy0:wy1, wx0:wx1].astype(np.float64)
        thresh = max(2.5 * noise_std, 0.12 * float(np.max(wpatch)))
        wmask = wpatch > thresh
        if int(np.sum(wmask)) >= 4:
            w = wpatch[wmask]
            wsum = float(np.sum(w))
            mx = float(np.sum(w * wxx[wmask]) / wsum)
            my = float(np.sum(w * wyy[wmask]) / wsum)
            dxm = wxx[wmask] - mx
            dym = wyy[wmask] - my
            cov = np.array([
                [float(np.sum(w * dxm * dxm) / wsum), float(np.sum(w * dxm * dym) / wsum)],
                [float(np.sum(w * dxm * dym) / wsum), float(np.sum(w * dym * dym) / wsum)],
            ])
            eigvals = np.maximum(np.linalg.eigvalsh(cov), PSF_SIGMA_PX ** 2)
            fwhm_minor = 2.35482 * math.sqrt(float(eigvals[0]))
            fwhm_major = 2.35482 * math.sqrt(float(eigvals[1]))
            cent_err = float(math.hypot(mx - x_guess, my - y_guess))
            amp = float(np.max(wpatch))
            fwhm_method = "second_moment_smeared"

    snr = float(amp / max(noise_std, 1e-6))
    return {
        "centroid_x": round(float(mx), 3),
        "centroid_y": round(float(my), 3),
        "centroid_err_px": round(cent_err, 3),
        "fwhm_major_px": round(float(fwhm_major), 3),
        "fwhm_minor_px": round(float(fwhm_minor), 3),
        "fwhm_method": fwhm_method,
        "peak_snr": round(snr, 2),
    }


def calibrate_q_ic_so3(stack: np.ndarray, R_imu_meas: np.ndarray, R_ic_init: np.ndarray, R_ic_true: np.ndarray) -> dict:
    from scipy.ndimage import gaussian_filter
    sub_idx = np.linspace(0, N_FRAMES - 1, 20).astype(int)
    n_imu = len(R_imu_meas)
    imu_idx = np.linspace(0, n_imu - 1, N_FRAMES).astype(int)
    cx, cy = IMG_N * 0.5, IMG_N * 0.5
    yy, xx = np.mgrid[0:IMG_N, 0:IMG_N].astype(np.float64)
    vx, vy, vz = (xx - cx) / FOCAL_PX, (yy - cy) / FOCAL_PX, np.ones_like(xx)

    mask = np.zeros((IMG_N, IMG_N), dtype=bool)
    for sx, sy, _ in STARS[:6]:
        mask |= ((xx - sx) ** 2 + (yy - sy) ** 2) <= (12.0 ** 2)

    traj_eul = []
    R_cur = R_ic_init.copy()
    init_err_deg = float(Rotation.from_matrix(R_cur.T @ R_ic_true).magnitude() * RAD2DEG)
    traj_eul.append({
        "eul_deg": [round(float(x), 3) for x in Rotation.from_matrix(R_cur).as_euler("xyz", degrees=True)],
        "err_deg": round(init_err_deg, 5),
        "err_arcsec": round(init_err_deg * 3600.0, 2),
    })

    for sigma_blur, n_ev in [(5.0, 20), (1.8, 20), (0.0, 25)]:
        sub_stack = np.array([gaussian_filter(stack[fi], sigma=sigma_blur) if sigma_blur > 0 else stack[fi] for fi in sub_idx])
        ref0 = sub_stack[0, SENSOR_PAD:SENSOR_PAD + IMG_N, SENSOR_PAD:SENSOR_PAD + IMG_N]
        R_stage0 = R_cur.copy()
        stage_best = {"cost": float("inf")}

        def eval_res(
            phi,
            _R_stage0=R_stage0,
            _sub_stack=sub_stack,
            _ref0=ref0,
            _stage_best=stage_best,
        ):
            R_ic = Rotation.from_rotvec(phi).as_matrix() @ _R_stage0
            errs = []
            for si in range(1, len(sub_idx)):
                k = imu_idx[sub_idx[si]]
                R_cam = R_ic @ (R_imu_meas[k].T @ R_imu_meas[imu_idx[0]]) @ R_ic.T
                rx = R_cam[0, 0] * vx + R_cam[0, 1] * vy + R_cam[0, 2] * vz
                ry = R_cam[1, 0] * vx + R_cam[1, 1] * vy + R_cam[1, 2] * vz
                rz = R_cam[2, 0] * vx + R_cam[2, 1] * vy + R_cam[2, 2] * vz
                warped = map_coordinates(
                    _sub_stack[si],
                    [cy + FOCAL_PX * (ry / rz) + SENSOR_PAD, cx + FOCAL_PX * (rx / rz) + SENSOR_PAD],
                    order=1,
                    mode="nearest",
                )
                errs.append((warped[mask] - _ref0[mask]) * 0.01)
            rvec = np.concatenate(errs)
            cost = float(np.dot(rvec, rvec))
            # Record only genuinely accepted improving steps (ignore LM Jacobian finite-diff probes)
            if cost < _stage_best["cost"] * 0.995:
                _stage_best["cost"] = cost
                eul = Rotation.from_matrix(R_ic).as_euler("xyz", degrees=True)
                ang_err_deg = float(Rotation.from_matrix(R_ic.T @ R_ic_true).magnitude() * RAD2DEG)
                traj_eul.append({
                    "eul_deg": [round(float(x), 3) for x in eul],
                    "err_deg": round(ang_err_deg, 5),
                    "err_arcsec": round(ang_err_deg * 3600.0, 2),
                })
            return rvec

        sol = least_squares(eval_res, np.zeros(3), method="lm", xtol=1e-6, ftol=1e-6, max_nfev=n_ev)
        R_cur = Rotation.from_rotvec(sol.x).as_matrix() @ R_stage0

    R_ic_opt = R_cur
    err_deg_final = float(Rotation.from_matrix(R_ic_opt.T @ R_ic_true).magnitude() * RAD2DEG)
    err_arcsec = err_deg_final * 3600.0
    final_pt = {
        "eul_deg": [round(float(x), 3) for x in Rotation.from_matrix(R_ic_opt).as_euler("xyz", degrees=True)],
        "err_deg": round(err_deg_final, 5),
        "err_arcsec": round(err_arcsec, 2),
    }
    if not traj_eul or traj_eul[-1]["err_arcsec"] != final_pt["err_arcsec"]:
        traj_eul.append(final_pt)
    keep = np.unique(np.linspace(0, len(traj_eul) - 1, min(10, len(traj_eul))).astype(int))
    return {
        "R_ic_opt": R_ic_opt,
        "err_arcsec": round(err_arcsec, 2),
        "err_deg": round(err_deg_final, 4),
        "pass": bool(err_arcsec < 1800.0),
        "init_eul_deg": [round(float(x), 2) for x in Rotation.from_matrix(R_ic_init).as_euler("xyz", degrees=True)],
        "true_eul_deg": [round(float(x), 2) for x in Rotation.from_matrix(R_ic_true).as_euler("xyz", degrees=True)],
        "opt_eul_deg": [round(float(x), 2) for x in Rotation.from_matrix(R_ic_opt).as_euler("xyz", degrees=True)],
        "opt_traj": [traj_eul[i] for i in keep],
    }


def integrate_imu_attitude(t: np.ndarray, w_b: np.ndarray) -> np.ndarray:
    n = len(t)
    Rmats = np.zeros((n, 3, 3))
    R = np.eye(3)
    for i in range(n):
        Rmats[i] = R
        if i < n - 1:
            dt = t[i + 1] - t[i]
            R = R @ Rotation.from_rotvec(w_b[i] * dt).as_matrix()
    return Rmats


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    ds_dir = root / "studies" / "hil_datasets"
    manifest = json.loads((ds_dir / "manifest.json").read_text())

    print("=== RUNNING 7 INDEPENDENT ORACLES ON ZUBOARD 1CG HIL CSVs ===")

    # --- ORACLE 1: Zero-Error Strapdown Closure (verified on ALL 4 kinematic missions: Walk, Auto, 737, BQM!) ---
    w_tr = np.load(ds_dir / "walk_truth.npz")
    a_tr = np.load(ds_dir / "auto_truth.npz")
    f_tr = np.load(ds_dir / "flight737_truth.npz")
    b_tr = np.load(ds_dir / "bqm_truth.npz")
    z_walk = strapdown_integrate(w_tr["t"], w_tr["w_b"], w_tr["f_b"], w_tr["pos_w"][0], w_tr["vel_w"][0], w_tr["R_wb"][0], gravity_mode="flat")
    z_auto = strapdown_integrate(a_tr["t"], a_tr["w_b"], a_tr["f_b"], a_tr["pos_w"][0], a_tr["vel_w"][0], a_tr["R_wb"][0], gravity_mode="flat")
    z_f737 = strapdown_integrate(f_tr["t"], f_tr["w_b"], f_tr["f_b"], f_tr["pos_w"][0], f_tr["vel_w"][0], f_tr["R_wb"][0], gravity_mode="spherical")
    z_bqm  = strapdown_integrate(b_tr["t"], b_tr["w_b"], b_tr["f_b"], b_tr["pos_w"][0], b_tr["vel_w"][0], b_tr["R_wb"][0], gravity_mode="spherical")
    o1_walk_pos = float(np.max(np.linalg.norm(z_walk["pos"] - w_tr["pos_w"], axis=1)))
    o1_auto_pos = float(np.max(np.linalg.norm(z_auto["pos"] - a_tr["pos_w"], axis=1)))
    o1_f737_pos = float(np.max(np.linalg.norm(z_f737["pos"] - f_tr["pos_w"], axis=1)))
    o1_bqm_pos  = float(np.max(np.linalg.norm(z_bqm["pos"] - b_tr["pos_w"], axis=1)))
    o1_pos_err = max(o1_walk_pos, o1_auto_pos, o1_f737_pos, o1_bqm_pos)
    o1_ang_err = max(
        float(np.max(attitude_error_deg(z_walk["R_wb"][::20], w_tr["R_wb"][::20]))),
        float(np.max(attitude_error_deg(z_auto["R_wb"][::20], a_tr["R_wb"][::20]))),
        float(np.max(attitude_error_deg(z_f737["R_wb"][::20], f_tr["R_wb"][::20]))),
        float(np.max(attitude_error_deg(z_bqm["R_wb"][::20],  b_tr["R_wb"][::20]))),
    )
    oracle1 = {
        "pass": bool(o1_pos_err < 1e-5 and o1_ang_err < 1e-5),
        "max_pos_err_m": float(f"{o1_pos_err:.2e}"),
        "walk_pos_err_m": float(f"{o1_walk_pos:.2e}"),
        "auto_pos_err_m": float(f"{o1_auto_pos:.2e}"),
        "flight737_pos_err_m": float(f"{o1_f737_pos:.2e}"),
        "bqm_pos_err_m": float(f"{o1_bqm_pos:.2e}"),
        "max_att_err_deg": float(f"{o1_ang_err:.2e}"),
    }
    print(f"[ORACLE 1 - ZERO-ERROR CLOSURE]  {'PASS' if oracle1['pass'] else 'FAIL'} | walk={o1_walk_pos:.2e} m | auto={o1_auto_pos:.2e} m | 737={o1_f737_pos:.2e} m | bqm={o1_bqm_pos:.2e} m | att={o1_ang_err:.2e} deg")

    # --- ORACLE 2: 84.4-min Spherical-Earth 3D SO(3) Strapdown Schuler Oscillation ---
    oracle2 = oracle2_schuler_check(bias_dph=1.0, duration_min=180.0, dt=1.0)
    print(f"[ORACLE 2 - SCHULER INVARIANT]   {'PASS' if oracle2['pass'] else 'FAIL'} | T_meas={oracle2['period_min']:.4f} min (exact {oracle2['period_exact_min']:.4f}) | rel_RMS={oracle2['rel_rms_err_pct']:.4f}% | max_diff={oracle2['max_abs_err_m']} m")

    # --- ORACLE 3: MISSION A — Pedestrian Multi-Floor Walk + 15-State ZUPT ES-EKF + IEEE-952 ADEV ---
    tier_order = ["consumer_mems", "tactical_uncal_130", "stage1_v4_selfcal"]
    ekf_sig = {
        "consumer_mems": (0.012, 0.08),
        "tactical_uncal_130": (0.0025, 0.02),
        "stage1_v4_selfcal": (0.0005, 0.008),
    }
    walk_dist_m = float(np.sum(np.linalg.norm(np.diff(w_tr["pos_w"], axis=0), axis=1)))
    walk_out = {
        "source": manifest["datasets"]["walk"].get("source", "calibrated_drg_model"),
        "duration_s": round(float(w_tr["t"][-1]), 1),
        "total_dist_m": round(walk_dist_m, 1),
        "t": w_tr["t"][::8].round(2).tolist(),
        "truth_pos": w_tr["pos_w"][::8].round(3).tolist(),
        "zupt_pts": w_tr["pos_w"][w_tr["zupt"] == 1][::28].round(3).tolist(),
        "tiers": {},
    }
    for tk in tier_order:
        d = load_euroc_csv(ds_dir / f"walk_{tk}.csv")
        ol = strapdown_integrate(d["t"], d["w_b"], d["f_b"], w_tr["pos_w"][0], w_tr["vel_w"][0], w_tr["R_wb"][0])
        sg, sa = ekf_sig[tk]
        zupt_res = run_zupt_esekf(d["t"], d["w_b"], d["f_b"], w_tr["pos_w"][0], w_tr["vel_w"][0], w_tr["R_wb"][0], w_tr["zupt"], sg, sa)
        ol_end_err = float(np.linalg.norm(ol["pos"][-1] - w_tr["pos_w"][-1]))
        zupt_end_err = float(np.linalg.norm(zupt_res["pos"][-1] - w_tr["pos_w"][-1]))
        zupt_rmse = float(np.sqrt(np.mean(np.sum((zupt_res["pos"] - w_tr["pos_w"]) ** 2, axis=1))))
        # Quiet ADEV at 1 kHz from real live ZUBoard 1CG silicon CSV
        dq = load_euroc_csv(ds_dir / f"st_quiet_{tk}.csv")
        taus, adevs = overlapping_adev(dq["w_b"][:, 0] * RAD2DEG, 1000.0)
        mean_bias_dph = float(np.mean(dq["w_b"][:, 0]) * RAD2DEG * 3600.0)

        walk_out["tiers"][tk] = {
            "ol_pos": ol["pos"][::8].round(3).tolist(),
            "zupt_pos": zupt_res["pos"][::8].round(3).tolist(),
            "zupt_3sig_end_m": (3.0 * zupt_res["P_pos_std"][-1]).round(3).tolist(),
            "ol_end_err_m": round(ol_end_err, 3),
            "zupt_end_err_m": round(zupt_end_err, 3),
            "zupt_rmse_m": round(zupt_rmse, 3),
            "quiet_mean_bias_dph": round(mean_bias_dph, 2),
            "adev_taus": taus.round(4).tolist(),
            "adev_dph": adevs.round(2).tolist(),
            "slew_hold_pct": manifest["datasets"]["walk"]["tiers"][tk]["slew_hold_pct"],
        }
        print(f"  [WALK {tk:18s}] Open-Loop end={ol_end_err:7.2f} m | ZUPT EKF end={zupt_end_err:5.3f} m (RMSE={zupt_rmse:.3f} m) | Quiet Bias={mean_bias_dph:+.1f} dph")

    ol_gain = round(walk_out["tiers"]["consumer_mems"]["ol_end_err_m"] / max(walk_out["tiers"]["stage1_v4_selfcal"]["ol_end_err_m"], 1e-4), 1)
    oracle3 = {
        "pass": bool(ol_gain >= 5.0 and walk_out["tiers"]["stage1_v4_selfcal"]["zupt_end_err_m"] < 2.0),
        "selfcal_vs_consumer_ol_ratio": ol_gain,
    }
    print(f"[ORACLE 3 - WALK INS & ZUPT]     {'PASS' if oracle3['pass'] else 'FAIL'} | Open-Loop SelfCal gain = {oracle3['selfcal_vs_consumer_ol_ratio']}x")

    # --- ORACLE 4: MISSION B — Automotive 15-min (17.3 km) Malibu Canyon GNSS-Denied Drive + NHC/Odo ES-EKF ---
    auto_dist_m = float(a_tr["total_dist_m"][0])
    rt_meta = np.load(ds_dir / "malibu_canyon_route.npz", allow_pickle=False)
    stride_a = max(1, len(a_tr["t"]) // 600)
    auto_out = {
        "source": manifest["datasets"]["auto"].get("source", "calibrated_drg_model"),
        "route_name": "PCH Malibu -> Northbound Malibu Canyon Rd -> McDonald's Lost Hills",
        "duration_s": round(float(a_tr["t"][-1]), 1),
        "total_dist_m": round(auto_dist_m, 1),
        "t_min": (a_tr["t"][::stride_a] / 60.0).round(3).tolist(),
        "truth_pos": a_tr["pos_w"][::stride_a].round(1).tolist(),
        "speed_mph": (np.linalg.norm(a_tr["vel_w"], axis=1)[::stride_a] * 2.23694).round(1).tolist(),
        "landmarks": [
            {"name": str(rt_meta["lm_names"][i]), "xyz": rt_meta["lm_xyz"][i].round(1).tolist(), "s_km": round(float(rt_meta["lm_s"][i]) / 1000.0, 2)}
            for i in range(len(rt_meta["lm_names"]))
        ],
        "dem": {
            "e": rt_meta["dem_e"].round(0).tolist(),
            "n": rt_meta["dem_n"].round(0).tolist(),
            "z": rt_meta["dem_z"].round(1).tolist(),
        },
        "tiers": {},
    }
    from host.generate_hil_imu_csvs import TIERS as _TIERS
    for tk in tier_order:
        d = load_euroc_csv(ds_dir / f"auto_{tk}.csv")
        ol = strapdown_integrate(d["t"], d["w_b"], d["f_b"], a_tr["pos_w"][0], a_tr["vel_w"][0], a_tr["R_wb"][0])
        sg, sa = ekf_sig[tk]
        tob_rms_dph = math.sqrt(sum(float(x) ** 2 for x in _TIERS[tk]["bias_dph"]) / 3.0)
        bg0_std_rads = max((tob_rms_dph / 3600.0) * DEG2RAD, sg * 0.02)
        ekf = run_automotive_nhc_odo_esekf(
            d["t"], d["w_b"], d["f_b"],
            a_tr["pos_w"][0], a_tr["vel_w"][0], a_tr["R_wb"][0],
            a_tr["v_b_true"], a_tr["stop_mask"], sg, sa, bg0_std_rads=bg0_std_rads, seed=404,
        )
        ol_err_h = np.linalg.norm(ol["pos"][:, :2] - a_tr["pos_w"][:, :2], axis=1)
        ekf_err_h = np.linalg.norm(ekf["pos"][:, :2] - a_tr["pos_w"][:, :2], axis=1)
        ekf_err_3d = np.linalg.norm(ekf["pos"] - a_tr["pos_w"], axis=1)
        ol_end_err = float(np.linalg.norm(ol["pos"][-1] - a_tr["pos_w"][-1]))
        ekf_end_err = float(ekf_err_3d[-1])
        ekf_rmse = float(np.sqrt(np.mean(ekf_err_3d ** 2)))
        hdg_err = yaw_error_deg(ekf["R_wb"], a_tr["R_wb"])
        max_hdg_err = float(np.max(np.abs(hdg_err)))
        drift_pct = 100.0 * ekf_end_err / max(auto_dist_m, 1.0)

        auto_out["tiers"][tk] = {
            "ol_pos": ol["pos"][::stride_a].round(1).tolist(),
            "ekf_pos": ekf["pos"][::stride_a].round(1).tolist(),
            "ol_err_h_m": ol_err_h[::stride_a].round(1).tolist(),
            "ekf_err_h_m": ekf_err_h[::stride_a].round(2).tolist(),
            "hdg_err_deg": hdg_err[::stride_a].round(3).tolist(),
            "ekf_3sig_end_m": (3.0 * ekf["P_pos_std"][-1]).round(1).tolist(),
            "ol_end_err_m": round(ol_end_err, 1),
            "ekf_end_err_m": round(ekf_end_err, 2),
            "ekf_rmse_m": round(ekf_rmse, 2),
            "max_hdg_err_deg": round(max_hdg_err, 3),
            "drift_pct_dist": round(drift_pct, 3),
            "slew_hold_pct": manifest["datasets"]["auto"]["tiers"][tk]["slew_hold_pct"],
        }
        print(f"  [AUTO {tk:18s}] Open-Loop end={ol_end_err/1000:6.2f} km | NHC+Odo EKF end={ekf_end_err:7.2f} m ({drift_pct:.3f}% dist) | max yaw err={max_hdg_err:.2f} deg")

    auto_ekf_gain = round(auto_out["tiers"]["consumer_mems"]["ekf_end_err_m"] / max(auto_out["tiers"]["stage1_v4_selfcal"]["ekf_end_err_m"], 1e-4), 1)
    auto_ol_gain = round(auto_out["tiers"]["consumer_mems"]["ol_end_err_m"] / max(auto_out["tiers"]["stage1_v4_selfcal"]["ol_end_err_m"], 1e-4), 1)
    oracle4_auto = {
        "pass": bool(auto_ekf_gain >= 5.0 and auto_ol_gain >= 5.0 and auto_out["tiers"]["stage1_v4_selfcal"]["drift_pct_dist"] < 0.5),
        "selfcal_vs_consumer_ekf_ratio": auto_ekf_gain,
        "selfcal_vs_consumer_ol_ratio": auto_ol_gain,
        "selfcal_ekf_end_err_m": auto_out["tiers"]["stage1_v4_selfcal"]["ekf_end_err_m"],
        "selfcal_drift_pct": auto_out["tiers"]["stage1_v4_selfcal"]["drift_pct_dist"],
    }
    print(f"[ORACLE 4 - AUTO NHC+ODO EKF]    {'PASS' if oracle4_auto['pass'] else 'FAIL'} | NHC+Odo gain={auto_ekf_gain}x | SelfCal end={oracle4_auto['selfcal_ekf_end_err_m']} m ({oracle4_auto['selfcal_drift_pct']}% of {auto_dist_m/1000:.2f} km)")

    # --- ORACLE 5: MISSION C — Boeing 737-800 LAX -> SFO (48 min, 567 km) Baro-Damped Spherical INS + ADC ES-EKF ---
    f737_dist_m = float(f_tr["total_dist_m"][0])
    stride_f = max(1, len(f_tr["t"]) // 480)
    alt_baro_737 = f_tr["alt_msl"] + np.random.default_rng(737).normal(0.0, 3.0, len(f_tr["t"]))
    f737_speed_kt = np.linalg.norm(f_tr["vel_w"], axis=1) * 1.943844
    f737_out = {
        "source": manifest["datasets"]["flight737"].get("source", "calibrated_drg_model"),
        "route_name": "Boeing 737-800: LAX Runway 25R -> Santa Barbara -> FL340 -> SFO Runway 28R",
        "duration_s": round(float(f_tr["t"][-1]), 1),
        "total_dist_m": round(f737_dist_m, 1),
        "max_speed_kt": round(float(np.max(f737_speed_kt)), 1),
        "max_alt_m": round(float(np.max(f_tr["alt_msl"])), 1),
        "max_bank_deg": round(float(np.max(np.abs(f_tr["bank_deg"]))), 1),
        "t_min": (f_tr["t"][::stride_f] / 60.0).round(3).tolist(),
        "truth_pos_km": sph_to_plot_km(f_tr["pos_w"][::stride_f]).round(3).tolist(),
        "speed_kt": f737_speed_kt[::stride_f].round(1).tolist(),
        "alt_m": f_tr["alt_msl"][::stride_f].round(1).tolist(),
        "landmarks": [
            {
                "name": str(f_tr["lm_names"][i]),
                "xyz_km": [round(float(f_tr["lm_xyz"][i, 0] / 1000.0), 2), round(float(f_tr["lm_xyz"][i, 1] / 1000.0), 2), round(float(f_tr["lm_alt"][i] / 1000.0), 3)],
            }
            for i in range(len(f_tr["lm_names"]))
        ],
        "coast_km": np.column_stack([f_tr["coast_xyz"][:, 0] / 1000.0, f_tr["coast_xyz"][:, 1] / 1000.0]).round(2).tolist(),
        "tiers": {},
    }
    for tk in tier_order:
        d = load_euroc_csv(ds_dir / f"flight737_{tk}.csv")
        ins = run_baro_damped_spherical_ins(
            d["t"], d["w_b"], d["f_b"], f_tr["pos_w"][0], f_tr["vel_w"][0], f_tr["R_wb"][0], alt_baro_737, tau_baro=18.0
        )
        sg, sa = ekf_sig[tk]
        adc = run_airdata_spherical_esekf(
            d["t"], d["w_b"], d["f_b"], f_tr["pos_w"][0], f_tr["vel_w"][0], f_tr["R_wb"][0],
            f_tr["v_b_true"], f_tr["R_wb"], alt_baro_737, sg, sa, wind_bias_mps=1.5, airspeed_noise=1.2, alt_noise=3.0, upd_hz=1.0, seed=737,
        )
        ins_err = great_circle_err_m(ins["pos"], f_tr["pos_w"])
        adc_err = great_circle_err_m(adc["pos"], f_tr["pos_w"])
        ins_att = attitude_error_deg(ins["R_wb"], f_tr["R_wb"])
        adc_att = attitude_error_deg(adc["R_wb"], f_tr["R_wb"])
        ins_end_km = float(ins_err[-1]) / 1000.0
        adc_end_km = float(adc_err[-1]) / 1000.0
        ins_rmse_km = float(np.sqrt(np.mean(ins_err ** 2))) / 1000.0
        adc_rmse_km = float(np.sqrt(np.mean(adc_err ** 2))) / 1000.0
        drift_ins_pct = 100.0 * float(ins_err[-1]) / max(f737_dist_m, 1.0)
        drift_adc_pct = 100.0 * float(adc_err[-1]) / max(f737_dist_m, 1.0)

        f737_out["tiers"][tk] = {
            "ins_pos_km": sph_to_plot_km(ins["pos"][::stride_f]).round(3).tolist(),
            "adc_pos_km": sph_to_plot_km(adc["pos"][::stride_f]).round(3).tolist(),
            "ins_err_km": (ins_err[::stride_f] / 1000.0).round(3).tolist(),
            "adc_err_km": (adc_err[::stride_f] / 1000.0).round(3).tolist(),
            "ins_att_err_deg": ins_att[::stride_f].round(3).tolist(),
            "adc_att_err_deg": adc_att[::stride_f].round(3).tolist(),
            "ins_end_err_km": round(ins_end_km, 2),
            "adc_end_err_km": round(adc_end_km, 2),
            "ins_rmse_km": round(ins_rmse_km, 2),
            "adc_rmse_km": round(adc_rmse_km, 2),
            "max_ins_att_deg": round(float(np.max(ins_att)), 2),
            "max_adc_att_deg": round(float(np.max(adc_att)), 2),
            "ins_drift_pct": round(drift_ins_pct, 3),
            "adc_drift_pct": round(drift_adc_pct, 3),
            "slew_hold_pct": manifest["datasets"]["flight737"]["tiers"][tk]["slew_hold_pct"],
        }
        print(f"  [737  {tk:18s}] Baro-INS end={ins_end_km:8.2f} km ({drift_ins_pct:.2f}%) | ADC-EKF end={adc_end_km:6.2f} km ({drift_adc_pct:.2f}%) | max att err={float(np.max(ins_att)):6.2f} deg")

    # Live-silicon soak bias counterfactual for Mission C (exposes silicon-vs-model gap honestly)
    soak_sc_path = ds_dir / "adev_soak_stage1_v4_selfcal.csv"
    live_soak_bias_dph_sc = None
    if soak_sc_path.is_file():
        _dsk = load_euroc_csv(soak_sc_path)
        _bias_rads = np.mean(_dsk["w_b"], axis=0)
        live_soak_bias_dph_sc = [round(float(x * RAD2DEG * 3600.0), 2) for x in _bias_rads]
        _d737_sc = load_euroc_csv(ds_dir / "flight737_stage1_v4_selfcal.csv")
        _ins_cf = run_baro_damped_spherical_ins(
            _d737_sc["t"], _d737_sc["w_b"] + _bias_rads, _d737_sc["f_b"],
            f_tr["pos_w"][0], f_tr["vel_w"][0], f_tr["R_wb"][0], alt_baro_737, tau_baro=18.0,
        )
        _cf_err_km = float(great_circle_err_m(_ins_cf["pos"], f_tr["pos_w"])[-1]) / 1000.0
        f737_out["live_soak_bias_sensitivity"] = {
            "live_soak_bias_dph": live_soak_bias_dph_sc,
            "ins_end_err_km": round(_cf_err_km, 2),
            "oracle5_pass_under_live_soak_bias": bool(_cf_err_km < 20.0),
        }
        print(f"  [737  LIVE-SOAK BIAS CF] Baro-INS end={_cf_err_km:8.2f} km (bias={live_soak_bias_dph_sc} dph -> {'PASS' if _cf_err_km < 20.0 else 'FAIL <20 km'})")

    f737_ins_gain = round(f737_out["tiers"]["consumer_mems"]["ins_end_err_km"] / max(f737_out["tiers"]["stage1_v4_selfcal"]["ins_end_err_km"], 1e-4), 1)
    f737_adc_gain = round(f737_out["tiers"]["consumer_mems"]["adc_end_err_km"] / max(f737_out["tiers"]["stage1_v4_selfcal"]["adc_end_err_km"], 1e-4), 1)
    oracle5_737 = {
        "pass": bool(f737_ins_gain >= 100.0 and f737_adc_gain >= 10.0 and f737_out["tiers"]["stage1_v4_selfcal"]["ins_end_err_km"] < 20.0),
        "source": f737_out["source"],
        "selfcal_vs_consumer_ins_ratio": f737_ins_gain,
        "selfcal_vs_consumer_adc_ratio": f737_adc_gain,
        "selfcal_ins_end_err_km": f737_out["tiers"]["stage1_v4_selfcal"]["ins_end_err_km"],
        "selfcal_ins_drift_pct": f737_out["tiers"]["stage1_v4_selfcal"]["ins_drift_pct"],
        "live_soak_cf_ins_end_err_km": f737_out.get("live_soak_bias_sensitivity", {}).get("ins_end_err_km"),
    }
    print(f"[ORACLE 5 - 737 LAX->SFO INS]    {'PASS' if oracle5_737['pass'] else 'FAIL'} | Baro-INS gain={f737_ins_gain}x | SelfCal end={oracle5_737['selfcal_ins_end_err_km']} km ({oracle5_737['selfcal_ins_drift_pct']}% of {f737_dist_m/1000:.1f} km)")

    # --- ORACLE 6: MISSION D — Fast BQM-167A Cruise Missile (9.5 min, 166 km) RadAlt-INS + ADC ES-EKF ---
    bqm_dist_m = float(b_tr["total_dist_m"][0])
    stride_b = max(1, len(b_tr["t"]) // 480)
    alt_radalt_bqm = b_tr["alt_msl"] + np.random.default_rng(167).normal(0.0, 1.5, len(b_tr["t"]))
    bqm_speed_mps = np.linalg.norm(b_tr["vel_w"], axis=1)
    bqm_mach = bqm_speed_mps / 340.29
    bqm_load_g = np.linalg.norm(b_tr["f_b"], axis=1) / G0
    _cruise_mask = (b_tr["t"] > 60.0) & (b_tr["t"] < 200.0)
    _sturn_mask = b_tr["t"] >= 15.0
    bqm_out = {
        "source": manifest["datasets"]["bqm"].get("source", "calibrated_drg_model"),
        "route_name": "BQM-167A Fast Cruise Missile: Point Mugu Launch -> 35 m Sea-Skim -> S-Weave -> Terminal Dive",
        "duration_s": round(float(b_tr["t"][-1]), 1),
        "total_dist_m": round(bqm_dist_m, 1),
        "cruise_speed_mps": round(float(np.median(bqm_speed_mps[_cruise_mask])), 1),
        "cruise_mach": round(float(np.median(bqm_mach[_cruise_mask])), 2),
        "max_mach": round(float(np.max(bqm_mach)), 2),
        "max_speed_mps": round(float(np.max(bqm_speed_mps)), 1),
        "max_load_g": round(float(np.max(bqm_load_g)), 2),
        "sturn_max_load_g": round(float(np.max(bqm_load_g[_sturn_mask])), 2),
        "popup_max_alt_m": round(float(np.max(b_tr["alt_msl"])), 1),
        "max_bank_deg": round(float(np.max(np.abs(b_tr["bank_deg"]))), 1),
        "t_min": (b_tr["t"][::stride_b] / 60.0).round(3).tolist(),
        "truth_pos_km": sph_to_plot_km(b_tr["pos_w"][::stride_b]).round(3).tolist(),
        "mach": bqm_mach[::stride_b].round(3).tolist(),
        "load_g": bqm_load_g[::stride_b].round(2).tolist(),
        "alt_m": b_tr["alt_msl"][::stride_b].round(1).tolist(),
        "landmarks": [
            {
                "name": str(b_tr["lm_names"][i]),
                "xyz_km": [round(float(b_tr["lm_xyz"][i, 0] / 1000.0), 2), round(float(b_tr["lm_xyz"][i, 1] / 1000.0), 2), round(float(b_tr["lm_alt"][i] / 1000.0), 3)],
            }
            for i in range(len(b_tr["lm_names"]))
        ],
        "coast_km": np.column_stack([b_tr["coast_xyz"][:, 0] / 1000.0, b_tr["coast_xyz"][:, 1] / 1000.0]).round(2).tolist(),
        "tiers": {},
    }
    for tk in tier_order:
        d = load_euroc_csv(ds_dir / f"bqm_{tk}.csv")
        ins = run_baro_damped_spherical_ins(
            d["t"], d["w_b"], d["f_b"], b_tr["pos_w"][0], b_tr["vel_w"][0], b_tr["R_wb"][0], alt_radalt_bqm, tau_baro=10.0
        )
        sg, sa = ekf_sig[tk]
        adc = run_airdata_spherical_esekf(
            d["t"], d["w_b"], d["f_b"], b_tr["pos_w"][0], b_tr["vel_w"][0], b_tr["R_wb"][0],
            b_tr["v_b_true"], b_tr["R_wb"], alt_radalt_bqm, sg, sa, wind_bias_mps=1.0, airspeed_noise=1.0, alt_noise=1.5, upd_hz=2.0, seed=167,
        )
        ins_err = great_circle_err_m(ins["pos"], b_tr["pos_w"])
        adc_err = great_circle_err_m(adc["pos"], b_tr["pos_w"])
        ins_att = attitude_error_deg(ins["R_wb"], b_tr["R_wb"])
        adc_att = attitude_error_deg(adc["R_wb"], b_tr["R_wb"])
        ins_end_m = float(ins_err[-1])
        adc_end_m = float(adc_err[-1])
        ins_rmse_m = float(np.sqrt(np.mean(ins_err ** 2)))
        adc_rmse_m = float(np.sqrt(np.mean(adc_err ** 2)))
        drift_ins_pct = 100.0 * ins_end_m / max(bqm_dist_m, 1.0)
        drift_adc_pct = 100.0 * adc_end_m / max(bqm_dist_m, 1.0)

        bqm_out["tiers"][tk] = {
            "ins_pos_km": sph_to_plot_km(ins["pos"][::stride_b]).round(3).tolist(),
            "adc_pos_km": sph_to_plot_km(adc["pos"][::stride_b]).round(3).tolist(),
            "ins_err_m": ins_err[::stride_b].round(1).tolist(),
            "adc_err_m": adc_err[::stride_b].round(1).tolist(),
            "ins_att_err_deg": ins_att[::stride_b].round(3).tolist(),
            "adc_att_err_deg": adc_att[::stride_b].round(3).tolist(),
            "ins_end_err_m": round(ins_end_m, 1),
            "adc_end_err_m": round(adc_end_m, 1),
            "ins_rmse_m": round(ins_rmse_m, 1),
            "adc_rmse_m": round(adc_rmse_m, 1),
            "max_ins_att_deg": round(float(np.max(ins_att)), 2),
            "max_adc_att_deg": round(float(np.max(adc_att)), 2),
            "ins_drift_pct": round(drift_ins_pct, 3),
            "adc_drift_pct": round(drift_adc_pct, 3),
            "slew_hold_pct": manifest["datasets"]["bqm"]["tiers"][tk]["slew_hold_pct"],
        }
        print(f"  [BQM  {tk:18s}] RadAlt-INS end={ins_end_m:9.1f} m ({drift_ins_pct:.3f}%) | ADC-EKF end={adc_end_m:8.1f} m ({drift_adc_pct:.3f}%) | max att err={float(np.max(ins_att)):6.2f} deg")

    # Live-silicon soak bias counterfactual for Mission D (exposes silicon-vs-model gap honestly)
    if soak_sc_path.is_file():
        _dsk = load_euroc_csv(soak_sc_path)
        _bias_rads = np.mean(_dsk["w_b"], axis=0)
        _dbqm_sc = load_euroc_csv(ds_dir / "bqm_stage1_v4_selfcal.csv")
        _ins_cf_b = run_baro_damped_spherical_ins(
            _dbqm_sc["t"], _dbqm_sc["w_b"] + _bias_rads, _dbqm_sc["f_b"],
            b_tr["pos_w"][0], b_tr["vel_w"][0], b_tr["R_wb"][0], alt_radalt_bqm, tau_baro=10.0,
        )
        _cf_err_m = float(great_circle_err_m(_ins_cf_b["pos"], b_tr["pos_w"])[-1])
        bqm_out["live_soak_bias_sensitivity"] = {
            "live_soak_bias_dph": live_soak_bias_dph_sc,
            "ins_end_err_m": round(_cf_err_m, 1),
            "oracle6_pass_under_live_soak_bias": bool(_cf_err_m < 1000.0),
        }
        print(f"  [BQM  LIVE-SOAK BIAS CF] RadAlt-INS end={_cf_err_m:9.1f} m (bias={live_soak_bias_dph_sc} dph -> {'PASS' if _cf_err_m < 1000.0 else 'FAIL <1000 m'})")

    bqm_ins_gain = round(bqm_out["tiers"]["consumer_mems"]["ins_end_err_m"] / max(bqm_out["tiers"]["stage1_v4_selfcal"]["ins_end_err_m"], 1e-4), 1)
    bqm_adc_gain = round(bqm_out["tiers"]["consumer_mems"]["adc_end_err_m"] / max(bqm_out["tiers"]["stage1_v4_selfcal"]["adc_end_err_m"], 1e-4), 1)
    oracle6_bqm = {
        "pass": bool(bqm_ins_gain >= 100.0 and bqm_out["tiers"]["stage1_v4_selfcal"]["ins_end_err_m"] < 1000.0),
        "source": bqm_out["source"],
        "selfcal_vs_consumer_ins_ratio": bqm_ins_gain,
        "selfcal_vs_consumer_adc_ratio": bqm_adc_gain,
        "selfcal_ins_end_err_m": bqm_out["tiers"]["stage1_v4_selfcal"]["ins_end_err_m"],
        "selfcal_ins_drift_pct": bqm_out["tiers"]["stage1_v4_selfcal"]["ins_drift_pct"],
        "live_soak_cf_ins_end_err_m": bqm_out.get("live_soak_bias_sensitivity", {}).get("ins_end_err_m"),
    }
    print(f"[ORACLE 6 - BQM CRUISE MISSILE]  {'PASS' if oracle6_bqm['pass'] else 'FAIL'} | RadAlt-INS gain={bqm_ins_gain}x | SelfCal end={oracle6_bqm['selfcal_ins_end_err_m']} m ({oracle6_bqm['selfcal_ins_drift_pct']}% of {bqm_dist_m/1000:.1f} km)")

    # --- ORACLE 7: MISSION E — MCI 64-Frame Star-Tracker Deblurring + SO(3) q_{I->C} Calibration ---
    R_ic_true = Rotation.from_euler("xyz", [5.0, -8.0, 14.0], degrees=True).as_matrix()
    R_ic_init = Rotation.from_euler("xyz", [8.8, -4.5, 10.2], degrees=True).as_matrix()

    st_out = {"modes": {}}
    cal_res = None
    st_mode_meta = {
        "vib": ("Tripod Vibration", "0.6–3.4 Hz pan + sway", 101),
        "quiet": ("Quiet Hold", "0 dps stationary", 202),
        "airplane": ("Airplane-Mounted", "0.7–2.9 Hz Dutch-roll + 9.6–24 Hz wing/engine + aero buffeting", 303),
        "heli": ("Helicopter-Mounted", "4-blade 1P 4.5 Hz · 4P 18 Hz · T1P 28.5 Hz · 8P 36 Hz rotor shake", 404),
    }
    for mode, (mode_title, mode_spec, mode_seed) in st_mode_meta.items():
        tr_path = ds_dir / f"st_{mode}_truth.npz"
        if not tr_path.is_file():
            continue
        tr_st = np.load(tr_path)
        stack = simulate_64frame_star_stack(tr_st["R_wb"], R_ic_true, seed=mode_seed)
        roi = slice(SENSOR_PAD, SENSOR_PAD + IMG_N)
        single = stack[0, roi, roi]
        raw_avg = np.mean(stack[:, roi, roi], axis=0)

        w_dps_true = tr_st["w_b"] * RAD2DEG
        w_mag = np.linalg.norm(w_dps_true, axis=1)
        f_g_arr = tr_st["f_g_shock"] if "f_g_shock" in tr_st else np.ones(len(w_mag))
        # Compute peak pixel excursion of Alcyone across the 64 frames
        frame_idx = np.linspace(0, len(tr_st["R_wb"]) - 1, N_FRAMES).astype(int)
        exc_px = 0.0
        for k in frame_idx:
            R_cam_rel = R_ic_true @ (tr_st["R_wb"][k].T @ tr_st["R_wb"][frame_idx[0]]) @ R_ic_true.T
            px, py = project_star_shift_px(R_cam_rel, STARS[0][0], STARS[0][1])
            exc_px = max(exc_px, math.hypot(px - STARS[0][0], py - STARS[0][1]))

        if mode == "vib":
            d_sc = load_euroc_csv(ds_dir / "st_vib_stage1_v4_selfcal.csv")
            R_sc = integrate_imu_attitude(d_sc["t"], d_sc["w_b"])
            cal_res = calibrate_q_ic_so3(stack, R_sc, R_ic_init, R_ic_true)
            print(f"[ORACLE 7a - SO(3) q_IC CAL]     {'PASS' if cal_res['pass'] else 'FAIL'} | err={cal_res['err_arcsec']} arcsec | opt={cal_res['opt_eul_deg']} vs true={cal_res['true_eul_deg']}")

        assert cal_res is not None
        R_ic_use = cal_res["R_ic_opt"]

        m_entry = {
            "env": {
                "title": mode_title,
                "spectrum": mode_spec,
                "peak_rate_dps": round(float(np.max(w_mag)), 1),
                "rms_rate_dps": round(float(np.sqrt(np.mean(w_mag ** 2))), 2),
                "peak_g": round(float(np.max(f_g_arr)), 2),
                "max_excursion_px": round(float(exc_px), 1),
            },
            "single": {"metrics": fit_star_psf_and_snr(single), "img": np.round(single, 1).tolist()},
            "raw_stack": {"metrics": fit_star_psf_and_snr(raw_avg), "img": np.round(raw_avg, 1).tolist()},
            "tiers": {},
        }
        y_alc = int(round(STARS[0][1]))
        x_alc = int(round(STARS[0][0]))
        for tk in tier_order:
            d_st = load_euroc_csv(ds_dir / f"st_{mode}_{tk}.csv")
            R_meas = integrate_imu_attitude(d_st["t"], d_st["w_b"])
            mci_img = mci_shift_and_add(stack, R_meas, R_ic_use)
            met = fit_star_psf_and_snr(mci_img)
            # Slice along the detected star peak row so Y-shifted stars are profiled accurately
            y_row = int(np.clip(round(met["centroid_y"]), 0, IMG_N - 1))
            slice_1d = np.round(mci_img[y_row, x_alc - 16:x_alc + 17] - float(np.median(mci_img[:16, :16])), 1).tolist()
            m_entry["tiers"][tk] = {
                "metrics": met,
                "img": np.round(mci_img, 1).tolist(),
                "slice_1d": slice_1d,
                "slice_y": y_row,
            }
            print(f"  [ST {mode:8s} | {tk:18s}] SNR={met['peak_snr']:6.1f} (1f={m_entry['single']['metrics']['peak_snr']:.1f}) | FWHM={met['fwhm_major_px']:.2f} px ({met['fwhm_method']}) | cent_err={met['centroid_err_px']:.2f} px")
        y_raw = int(np.clip(round(m_entry["raw_stack"]["metrics"]["centroid_y"]), 0, IMG_N - 1))
        m_entry["raw_stack"]["slice_1d"] = np.round(raw_avg[y_raw, x_alc - 16:x_alc + 17] - float(np.median(raw_avg[:16, :16])), 1).tolist()
        m_entry["raw_stack"]["slice_y"] = y_raw
        m_entry["single"]["slice_1d"] = np.round(single[y_alc, x_alc - 16:x_alc + 17] - float(np.median(single[:16, :16])), 1).tolist()
        m_entry["single"]["slice_y"] = y_alc
        st_out["modes"][mode] = m_entry

    vib_sc = st_out["modes"]["vib"]["tiers"]["stage1_v4_selfcal"]["metrics"]
    vib_1f = st_out["modes"]["vib"]["single"]["metrics"]
    quiet_uncal = st_out["modes"]["quiet"]["tiers"]["tactical_uncal_130"]["metrics"]
    quiet_sc = st_out["modes"]["quiet"]["tiers"]["stage1_v4_selfcal"]["metrics"]
    snr_gain = vib_sc["peak_snr"] / max(vib_1f["peak_snr"], 1e-6)
    oracle5_st = {
        "pass": bool(cal_res["pass"] and snr_gain > 5.5 and vib_sc["fwhm_major_px"] < 1.85 and quiet_uncal["fwhm_major_px"] > quiet_sc["fwhm_major_px"] * 1.4),
        "q_ic_err_arcsec": cal_res["err_arcsec"],
        "vib_snr_gain": round(snr_gain, 2),
        "vib_selfcal_fwhm_px": vib_sc["fwhm_major_px"],
        "quiet_uncal_fwhm_px": quiet_uncal["fwhm_major_px"],
        "quiet_selfcal_fwhm_px": quiet_sc["fwhm_major_px"],
    }
    if "airplane" in st_out["modes"]:
        ap_sc = st_out["modes"]["airplane"]["tiers"]["stage1_v4_selfcal"]["metrics"]
        ap_1f = st_out["modes"]["airplane"]["single"]["metrics"]
        oracle5_st["airplane_snr_gain"] = round(ap_sc["peak_snr"] / max(ap_1f["peak_snr"], 1e-6), 2)
        oracle5_st["airplane_selfcal_fwhm_px"] = ap_sc["fwhm_major_px"]
    if "heli" in st_out["modes"]:
        hl_sc = st_out["modes"]["heli"]["tiers"]["stage1_v4_selfcal"]["metrics"]
        hl_1f = st_out["modes"]["heli"]["single"]["metrics"]
        oracle5_st["heli_snr_gain"] = round(hl_sc["peak_snr"] / max(hl_1f["peak_snr"], 1e-6), 2)
        oracle5_st["heli_selfcal_fwhm_px"] = hl_sc["fwhm_major_px"]
    print(f"[ORACLE 7b - MCI PSF & SNR]      {'PASS' if oracle5_st['pass'] else 'FAIL'} | Vib SNR gain={snr_gain:.2f}x (ideal 8.0x) | Quiet Uncal FWHM={quiet_uncal['fwhm_major_px']:.2f} px vs SelfCal={quiet_sc['fwhm_major_px']:.2f} px!")

    gyro_specs = build_long_tau_gyro_specs(ds_dir, tier_order)
    print("\n=== LONG-TAU IEEE STD 952 ADEV & GYRO SPECS (1 ms -> 2.5 hr) ===")
    for tk in tier_order:
        gs = gyro_specs["tiers"][tk]
        soak_str = (
            f" | LIVE {gs['live_soak_dur_s']:.0f}s SIL min={gs['live_soak_min_dph']:.2f} dph @ {gs['live_soak_tau_min_s']:.1f}s "
            f"(@100s={gs['live_soak_adev_100s_dph']:.2f}, bias={gs['live_soak_bias_dph']})"
            if gs.get("has_live_soak") else ""
        )
        print(
            f"  [{tk:18s}] TOB={gs['tob_rms_dph']:6.2f} dph | ARW={gs['arw_deg_rt_hr']:.3f} deg/rt-hr "
            f"(live 1kHz {gs['live_arw_deg_rt_hr']:.3f}) | BI_min={gs['bi_min_dph']:.3f} dph @ {gs['tau_min_s']:.1f}s "
            f"| RRW={gs['rrw_deg_hr32']:.2f} deg/hr^1.5 | @1hr={gs['adev_1hr_dph']:.2f} dph{soak_str}"
        )

    try:
        _git_commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(root), stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        _git_commit = None
    _script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    _max_slew_hold = max(
        float(tinfo.get("slew_hold_pct", 0.0))
        for dinfo in manifest.get("datasets", {}).values()
        for tinfo in dinfo.get("tiers", {}).values()
    )

    payload = {
        "receipt": {
            "script": "model/verify_hil_imu_missions.py",
            "git_commit": _git_commit,
            "code_hash": _script_sha,
            "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "seeds": {"auto_ekf": 404, "flight737_adc": 737, "bqm_adc": 167, "startracker": [101, 202, 303, 404]},
            "provenance": {
                "walk_auto_startracker_gyros": "live_xczu1cg_silicon",
                "flight737_bqm_gyros": "offline_drg_slow_envelope_model",
                "all_accelerometers": "synthetic_gaussian_plus_bias",
                "max_slew_hold_pct_across_27_csvs": _max_slew_hold,
            },
            "known_idealizations": [
                "Earth rotation (15.041 dph) and Coriolis terms are omitted in spherical-Earth 737 & BQM INS.",
                "Missions C (737) & D (BQM) use the offline 0.06 dph RMS / 0.324 deg/hr^1.5 model rather than uncompensated live 10-min silicon soak drift; see live_soak_bias_sensitivity counterfactual.",
                "All 3 accelerometer axes in every dataset are synthetic Python Gaussian noise + configured turn-on bias.",
                "CTRL[11] Schmitt CLQ Slew-Freeze had 0.0% activation across all 27 datasets (untested by these trajectories).",
                "737 ADC-EKF uses low 1.5 m/s steady wind bias (real FL340 jet streams are 30-100 kt).",
            ],
        },
        "fpga_version": manifest["fpga_version"],
        "turbo_div": manifest["turbo_div"],
        "manifest": manifest,
        "gyro_specs": gyro_specs,
        "oracles": {
            "oracle1_closure": oracle1,
            "oracle2_schuler": oracle2,
            "oracle3_ins_zupt": oracle3,
            "oracle4_auto_nhc": oracle4_auto,
            "oracle5_flight737": oracle5_737,
            "oracle6_bqm_missile": oracle6_bqm,
            "oracle7_mci_psf": oracle5_st,
        },
        "walk": walk_out,
        "auto": auto_out,
        "flight737": f737_out,
        "bqm": bqm_out,
        "startracker": {
            "source": manifest["datasets"]["st_vib"].get("source", "live_xczu1cg"),
            "constellation": "Messier 45 — The Pleiades (Seven Sisters, Taurus · J2000 Hipparcos)",
            "center_j2000": "RA 03h 47m 00s · Dec +24° 12' 00\"",
            "fov_deg": round(IMG_N * PLATE_SCALE_ARCSEC / 3600.0, 2),
            "plate_scale_arcsec": PLATE_SCALE_ARCSEC,
            "n_frames": N_FRAMES,
            "catalog": STAR_CATALOG,
            "constellation_edges": CONSTELLATION_EDGES,
            "dead_pixels": DEAD_PIXELS,
            "calibration": {k: v for k, v in cal_res.items() if k != "R_ic_opt"},
            "modes": st_out["modes"],
        },
    }
    out_json = root / "studies" / "hil_imu_missions_data.json"
    out_json.write_text(json.dumps(payload))
    print(f"\nSaved complete 5-mission oracle JSON -> {out_json} ({out_json.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
