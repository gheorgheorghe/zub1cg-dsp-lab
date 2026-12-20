#!/usr/bin/env python3
"""Live ZUBoard 1CG (XCZU1CG, VERSION=0x5A550104) 6-DOF HIL IMU CSV Generator.

Streams physically realistic 6-DOF rigid-body angular-rate trajectories (exact SO(3) x R^3)
across all 3 axes (X, Y, Z) through REAL XCZU1CG programmable-logic MEMS DRG silicon
using the 200 MHz 3-Axis Lockstep Triad (default TICK_DIV=32, 6.23x wall-clock real-time
on 15-min Auto; 18.69x aggregate 3-axis throughput) — or, when --offline-model is passed,
through an offline 2-DOF slow-envelope DRG model (for long-duration Missions C & D) —
for 3 sensor tiers:
  1. consumer_mems      : High thermal PRNG + RRW + 450 dph bias + 0.25% SY g-sens + no freeze
  2. tactical_uncal_130 : 130 dph fixed bias (Lost Hills 2-yr IMU) + 0.15% SY g-sens + no freeze
  3. stage1_v4_selfcal  : Stage 1 v4 DRIVE_PHI_TEMPCO + Schmitt CLQ Freeze (CTRL[11]) + SelfCal

Note: All 3 accelerometer axes (a_x_mps2, a_y_mps2, a_z_mps2) are synthetic Gaussian noise +
configured turn-on bias (seeded deterministically via SHA-256 of dataset + tier name).

Exports standard EuRoC-compatible CSV datasets directly into studies/hil_datasets/:
  - walk_*      (Mission A: 50 s multi-floor indoor patrol + ZUPT, 100 Hz)
  - auto_*      (Mission B: 900 s / 17.28 km PCH -> Malibu Canyon -> Lost Hills, 20 Hz)
  - flight737_* (Mission C: 2880 s / 567 km Boeing 737 LAX -> SFO, offline DRG model, 2 Hz)
  - bqm_*       (Mission D: 570 s / 166 km BQM-167A cruise missile, offline DRG model, 20 Hz)
  - st_*        (Mission E: 2 s tripod/quiet/airplane/heli star-tracker captures, 1000 Hz)
  - adev_soak_* (600 s live XCZU1CG zero-rate 3-axis ADEV soak, 20 Hz)
"""

from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from host.zuboard_client import ZUBoardClient
from host.gyro_dashboard import (
    HIL_FS_HZ,
    SMALL_COEFF_FRAC,
    program_cvg_preset,
    set_rate_dps,
    capture_telemetry_frames,
    decode_hw_frames,
    default_lpf_shift_for_fs,
    detect_ftrt_tier,
    detect_tier2_ftrt,
    pack_rrw_notch_reg,
    scale_tier_noise_for_fs,
    tcn_fs_shift_for_fs,
    _to_s24,
    _to_s36,
)
from model.mems_gyro_model import PRESETS, DEG2RAD

CTRL_RUN             = 1 << 0
CTRL_PLL             = 1 << 1
CTRL_AGC             = 1 << 2
CTRL_CLQ             = 1 << 3
CTRL_FTR             = 1 << 4
CTRL_SOFT_RST        = 1 << 5
CTRL_STATE_LOAD      = 1 << 6
CTRL_PI_LOAD         = 1 << 7
CTRL_STREAM_RATE     = 1 << 8
CTRL_NOTCH_2F0       = 1 << 10
CTRL_CLQ_SLEW_FREEZE = 1 << 11
CTRL_TRIAD_EN        = 1 << 12
CTRL_AXIS_SEL_SHIFT  = 13
CTRL_AXIS_BCAST      = 3 << CTRL_AXIS_SEL_SHIFT

REG_SY_SETPOINT      = 0x18
REG_NOISE_AMP        = 0xA4
REG_NOISE_SEED       = 0xA8
REG_RRW_STEP         = 0xAC
REG_DRIVE_PHI_BASE   = 0xB0
REG_DRIVE_PHI_FREQCO = 0xB4
REG_SLEW_SX_THRESH   = 0xB8
REG_CLQ_DECOUPLE_K   = 0xBC

G0 = 9.80665
R_EARTH = 6_378_137.0

# Authentic Southern/Central California coastline points (lat, lon) for Mission C & D 3D maps
CA_COAST_LL = np.array([
    [33.42, -117.62], [33.60, -117.93], [33.74, -118.41], [33.94, -118.44],
    [34.03, -118.78], [34.11, -119.12], [34.27, -119.30], [34.41, -119.70],
    [34.45, -120.47], [34.74, -120.62], [35.15, -120.68], [35.45, -120.90],
    [35.80, -121.35], [36.27, -121.85], [36.60, -121.90], [36.96, -122.02],
    [37.20, -122.40], [37.46, -122.44], [37.62, -122.50], [37.78, -122.51],
    [37.82, -122.38], [37.62, -122.36], [37.45, -122.10], [37.55, -122.08],
    [37.80, -122.32], [38.00, -123.02],
], dtype=np.float64)


def set_turbo_decim(
    client: ZUBoardClient,
    decim: int,
    lpf_shift: int,
    tick_div: int = 58,
    boxcar_log2: int = 0,
) -> None:
    val = (
        ((tick_div & 0xFF) << 24)
        | ((boxcar_log2 & 0xF) << 20)
        | ((lpf_shift & 0xF) << 16)
        | (decim & 0xFFFF)
    )
    client.reg_write(0x04, val)


def set_plant_g_shift(
    client: ZUBoardClient,
    f0_hz: float,
    df_hz: float,
    split_hz: float = 0.0,
    fs_hil_hz: float = HIL_FS_HZ,
) -> None:
    dt = 1.0 / fs_hil_hz
    wx = 2.0 * math.pi * (f0_hz + df_hz)
    wy = 2.0 * math.pi * (f0_hz + df_hz + split_hz)
    for addr_lo, val in [
        (0x54, math.cos(wx * dt)),
        (0x5C, math.sin(wx * dt)),
        (0x64, math.cos(wy * dt)),
        (0x6C, math.sin(wy * dt)),
    ]:
        lo, hi = _to_s36(val, 34)
        client.reg_write(addr_lo, lo)
        client.reg_write(addr_lo + 4, hi)


def _sample_smoothed_polyline(waypoints: np.ndarray, s_query: np.ndarray, smooth_frac: float = 0.015, closed: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Arc-length parameterized polyline with smooth C^2 corner fillets.

    Returns (pos[N,3], unit_tangent[N,3]) where unit_tangent = dp/ds NEVER vanishes
    even during zero-speed stance/traffic-stop phases.
    """
    pts = np.asarray(waypoints, dtype=np.float64)
    seg = np.diff(pts, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    total_len = float(cum[-1])

    n_dense = 4000
    if closed:
        # Periodic uniform grid without duplicating endpoint during circular Gaussian filter
        u_dense = np.linspace(0.0, total_len, n_dense, endpoint=False)
        p_dense = np.column_stack([np.interp(u_dense, cum, pts[:, j]) for j in range(3)])
        sigma_pts = max(4.0, smooth_frac * n_dense)
        p_sm_open = np.column_stack([gaussian_filter1d(p_dense[:, j], sigma=sigma_pts, mode="wrap") for j in range(3)])
        # Shift rigidly so start/end sits cleanly at pts[0] without introducing any kink!
        p_sm_open = p_sm_open + (pts[0] - p_sm_open[0])
        p_smooth = np.vstack([p_sm_open, p_sm_open[0:1]])
    else:
        u_dense = np.linspace(0.0, total_len, n_dense)
        p_dense = np.column_stack([np.interp(u_dense, cum, pts[:, j]) for j in range(3)])
        sigma_pts = max(4.0, smooth_frac * n_dense)
        # Pad linearly at both ends so endpoints stay C^2 smooth with zero kink
        pad = int(math.ceil(4.0 * sigma_pts))
        t0 = (pts[1] - pts[0]) / max(seg_len[0], 1e-12)
        t1 = (pts[-1] - pts[-2]) / max(seg_len[-1], 1e-12)
        du = total_len / (n_dense - 1)
        pre = pts[0] - np.arange(pad, 0, -1)[:, None] * du * t0[None, :]
        post = pts[-1] + np.arange(1, pad + 1)[:, None] * du * t1[None, :]
        p_ext = np.vstack([pre, p_dense, post])
        p_smooth = np.column_stack([gaussian_filter1d(p_ext[:, j], sigma=sigma_pts, mode="nearest")[pad:pad + n_dense] for j in range(3)])
        p_smooth = p_smooth + (pts[0] - p_smooth[0])

    ds_sm = np.linalg.norm(np.diff(p_smooth, axis=0), axis=1)
    cum_sm = np.concatenate([[0.0], np.cumsum(ds_sm)])
    u_norm = cum_sm / max(cum_sm[-1], 1e-12)

    s_clamped = np.clip(s_query, 0.0, 1.0)
    out = np.zeros((len(s_clamped), 3), dtype=np.float64)
    tan = np.zeros((len(s_clamped), 3), dtype=np.float64)
    bc = "periodic" if closed else "not-a-knot"
    for j in range(3):
        cs = CubicSpline(u_norm, p_smooth[:, j], bc_type=bc)
        out[:, j] = cs(s_clamped)
        tan[:, j] = cs(s_clamped, 1)
    tan_norm = np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-12)
    tan /= tan_norm
    return out, tan


def _reconstruct_trapezoidal_exact(pos_target: np.ndarray, stop_mask: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Produce (pos_ex, vel_ex, acc_w) that satisfy exact trapezoidal integration to <1e-12 m
    while guaranteeing vel_ex == 0 and acc_w == 0 during every stop/stance interval!"""
    n = len(pos_target)
    vel = np.gradient(pos_target, dt, axis=0)
    vel[stop_mask == 1] = 0.0
    acc = np.gradient(vel, dt, axis=0)
    acc[stop_mask == 1] = 0.0

    # For every contiguous active (non-stop) segment [i0, i1], subtract a tiny smooth sin^2 bump
    # from acc so the exact trapezoidal velocity integral hits 0 identically at i1!
    active = (stop_mask == 0)
    i = 0
    while i < n:
        if not active[i]:
            i += 1
            continue
        i0 = i
        while i < n and active[i]:
            i += 1
        i1 = i - 1  # inclusive last active index
        # Include one boundary sample on each side if available (where stop_mask==1 and acc==0)
        seg_a = max(0, i0 - 1)
        seg_b = min(n - 1, i1 + 1)
        m = seg_b - seg_a
        if m >= 3 and stop_mask[seg_b] == 1:
            # Current trapezoidal velocity change across [seg_a, seg_b]:
            dv = 0.5 * dt * np.sum(acc[seg_a:seg_b] + acc[seg_a + 1:seg_b + 1], axis=0)
            # Smooth interior weight bump (zero at seg_a and seg_b!)
            k_int = np.arange(1, m, dtype=np.float64)
            w = np.sin(math.pi * k_int / m) ** 2
            # Each interior node k contributes w[k]*dt to the trapezoidal sum
            w_sum_dt = float(np.sum(w)) * dt
            if w_sum_dt > 1e-12:
                acc[seg_a + 1:seg_b] -= (w[:, None] / w_sum_dt) * dv[None, :]

    vel_ex = np.zeros((n, 3), dtype=np.float64)
    pos_ex = np.zeros((n, 3), dtype=np.float64)
    pos_ex[0] = pos_target[0]
    for k in range(n - 1):
        vel_ex[k + 1] = vel_ex[k] + 0.5 * (acc[k] + acc[k + 1]) * dt
        pos_ex[k + 1] = pos_ex[k] + 0.5 * (vel_ex[k] + vel_ex[k + 1]) * dt
    return pos_ex, vel_ex, acc


def build_pedestrian_loop_truth(duration_s: float = 50.0, fs_hz: float = 100.0) -> dict:
    """Exact SO(3) x R^3 multi-wing building + 2nd-floor staircase + courtyard closed loop.

    Features:
      - 9 distinct left AND right 90-deg corridor turns (exposes yaw bias & scale asymmetry!)
      - True 3D multi-floor elevation: ground floor (0 m) -> staircase climb -> 2nd-floor
        gallery (3.6 m) -> switchback descent (1.8 m -> 0 m) -> courtyard S-return to (0, 0, 0)
      - 1.0 Hz realistic footstep gait: 0.30 s stance (v = 0 -> ZUPT!) + 0.70 s swing
        with 0.14 m foot clearance, torso roll/pitch sway, and ~2.8 g heel-strike impulses
      - Exact trapezoidal-consistent kinematics so zero-noise strapdown closes to < 1e-11 m!
    """
    n = int(round(duration_s * fs_hz))
    dt = 1.0 / fs_hz
    t = np.arange(n, dtype=np.float64) * dt

    # Multi-wing 2-story building + courtyard patrol waypoints (East, North, Up) in meters (~76 m loop)
    waypoints = np.array([
        [  0.0,  0.0, 0.0],  # Lobby start
        [ 10.0,  0.0, 0.0],  # East Lobby Corridor
        [ 10.0,  6.5, 0.0],  # 90 deg Left -> East Wing
        [  4.5,  6.5, 0.0],  # 90 deg Left -> Atrium Connector
        [  4.5, 11.5, 3.6],  # 90 deg Right -> Staircase climb to 2nd floor (z = 3.6 m)
        [ 11.5, 11.5, 3.6],  # 90 deg Right -> 2nd-floor East Overlook
        [ 11.5, 17.0, 3.6],  # 90 deg Left -> North Skybridge Wing
        [ -4.5, 17.0, 3.6],  # 90 deg Left -> 16 m West Upper Gallery
        [ -4.5,  8.5, 3.6],  # 90 deg Left -> West Balcony
        [ -9.5,  8.5, 1.8],  # 90 deg Right -> Switchback mid-landing (z = 1.8 m)
        [ -9.5,  2.5, 0.0],  # 90 deg Left -> Lower staircase descent (z = 0.0 m)
        [ -3.0,  2.5, 0.0],  # 90 deg Left -> Courtyard chicane
        [  0.0,  0.0, 0.0],  # Courtyard diagonal return to Lobby origin
    ], dtype=np.float64)

    zupt = np.zeros(n, dtype=int)
    s_dot = np.zeros(n, dtype=np.float64)
    for i, ti in enumerate(t):
        cyc = ti % 1.0
        if cyc < 0.30 or ti < 1.0 or ti >= duration_s - 1.0:
            s_dot[i] = 0.0
            zupt[i] = 1
        else:
            u = (cyc - 0.30) / 0.70
            # C^2 flat sin^4 swing profile -> zero velocity & zero accel at stance edges
            s_dot[i] = math.sin(math.pi * u) ** 4

    s_norm = np.cumsum(s_dot) * dt
    s_norm = s_norm / max(s_norm[-1], 1e-12)

    pos, tan = _sample_smoothed_polyline(waypoints, s_norm, smooth_frac=0.018, closed=True)

    # Add realistic C^2 footstep vertical clearance during swing phase (zero velocity & accel at stance!)
    for i, ti in enumerate(t):
        cyc = ti % 1.0
        if not zupt[i]:
            u = (cyc - 0.30) / 0.70
            pos[i, 2] += 0.14 * (math.sin(math.pi * u) ** 4)

    pos_ex, vel_ex, acc = _reconstruct_trapezoidal_exact(pos, zupt, dt)

    # Smooth yaw directly from arc-length unit tangent (never vanishes at zero speed!)
    yaw = np.unwrap(np.arctan2(tan[:, 1], tan[:, 0]))
    yaw = gaussian_filter1d(yaw, sigma=6.0, mode="nearest")

    eul = np.zeros((n, 3))
    for i, ti in enumerate(t):
        cyc = ti % 1.0
        if not zupt[i]:
            u = (cyc - 0.30) / 0.70
            eul[i, 1] = (4.5 * DEG2RAD) * math.sin(2.0 * math.pi * u)
            eul[i, 0] = (3.0 * DEG2RAD) * math.sin(math.pi * u)
        eul[i, 2] = yaw[i]
    eul[:, 0] = gaussian_filter1d(eul[:, 0], sigma=3.0, mode="nearest")
    eul[:, 1] = gaussian_filter1d(eul[:, 1], sigma=3.0, mode="nearest")

    Rmats = Rotation.from_euler("ZYX", np.column_stack([eul[:, 2], eul[:, 1], eul[:, 0]]), degrees=False).as_matrix()
    w_b = np.zeros((n, 3))
    for i in range(n - 1):
        dR = Rmats[i].T @ Rmats[i + 1]
        w_b[i] = Rotation.from_matrix(dR).as_rotvec() / dt
    w_b[-1] = w_b[-2]

    g_vec = np.array([0.0, 0.0, G0])
    f_b = np.einsum("nji,nj->ni", Rmats, acc + g_vec)

    # Heel-strike shock profile (excites DRG SY_SETPOINT g-sensitivity on impact!)
    f_g_shock = np.linalg.norm(f_b, axis=1) / G0
    for i, ti in enumerate(t):
        cyc = ti % 1.0
        if abs(cyc - 0.96) < 0.035 and 0.5 < ti < duration_s - 0.5:
            f_g_shock[i] += 2.2 * math.exp(-((cyc - 0.96) / 0.015) ** 2)

    return {
        "name": "walk",
        "fs_hz": fs_hz,
        "t": t,
        "pos_w": pos_ex,
        "vel_w": vel_ex,
        "eul_rad": eul,
        "R_wb": Rmats,
        "w_b": w_b,
        "f_b": f_b,
        "f_g_shock": f_g_shock,
        "zupt": zupt,
    }


def build_automotive_truth(duration_s: float = 900.0, fs_hz: float = 20.0) -> dict:
    """Exact SO(3) x R^3 15-min (17.39 km) GNSS-denied Malibu Canyon drive:
    PCH Malibu -> Northbound Malibu Canyon Rd -> Malibu Canyon Tunnel -> Las Virgenes Rd -> McDonald's Lost Hills.

    Anchored to real OpenStreetMap road centerline (413 pts) and 15.8 m/px AWS Terrarium DEM
    saved in studies/hil_datasets/malibu_canyon_route.npz!
    """
    route_path = Path(__file__).resolve().parent.parent / "studies" / "hil_datasets" / "malibu_canyon_route.npz"
    rt = np.load(route_path, allow_pickle=False)
    waypoints = rt["waypoints_enu"].astype(np.float64)
    lm_s = rt["lm_s"].astype(np.float64)
    total_len_raw = float(rt["s_m"][-1])

    n = int(round(duration_s * fs_hz))
    dt = 1.0 / fs_hz
    t = np.arange(n, dtype=np.float64) * dt

    # Build smooth C^2 dense centerline first so we can compute authentic curvature-limited speed v(s)!
    u_grid = np.linspace(0.0, 1.0, 4000)
    p_dense, tan_dense = _sample_smoothed_polyline(waypoints, u_grid, smooth_frac=0.0020, closed=False)
    # Gently smooth road vertical profile to realistic highway grade (<= 7.5%)
    p_dense[:, 2] = gaussian_filter1d(p_dense[:, 2], sigma=14.0, mode="nearest")
    ds_dense = np.linalg.norm(np.diff(p_dense, axis=0), axis=1)
    s_dense = np.concatenate([[0.0], np.cumsum(ds_dense)])
    total_len = float(s_dense[-1])
    u_norm = s_dense / max(total_len, 1e-12)

    # Curvature kappa(s) = |d(tan)/ds| -> authentic Malibu Canyon speed limit (a_lat <= 3.0 m/s^2, v <= 23 m/s)
    dtan_ds = np.gradient(tan_dense, s_dense, axis=0)
    kappa = np.linalg.norm(dtan_ds[:, :2], axis=1)
    v_curv = np.minimum(23.5, np.sqrt(3.0 / np.maximum(kappa, 1e-5)))
    v_curv = np.maximum(v_curv, 9.5)

    # Slow for real intersections: PCH & Malibu Canyon Rd (s ~ 2.44 km) & Mulholland Hwy (s ~ 9.88 km)
    s_pch_turn = float(lm_s[1])
    s_mulholland = float(lm_s[3])
    v_prof_s = v_curv.copy()
    v_prof_s *= 1.0 - 0.55 * np.exp(-((s_dense - s_pch_turn) / 140.0) ** 2)
    v_prof_s *= 1.0 - 0.35 * np.exp(-((s_dense - s_mulholland) / 120.0) ** 2)
    v_prof_s = gaussian_filter1d(v_prof_s, sigma=10.0, mode="nearest")

    # Integrate s(t) with realistic startup, 8 s red-light stop at PCH & Malibu Canyon Rd, and final stop at McDonald's!
    # First find normalized time-warped distance profile
    t_stop_a, t_stop_b = 128.0, 136.0  # 8 s traffic light at PCH & Malibu Canyon Rd!
    stop_mask = ((t <= 2.0) | ((t >= t_stop_a) & (t <= t_stop_b)) | (t >= duration_s - 3.0)).astype(int)

    # Time-domain launch/stop envelope in [0, 1]
    env = np.ones(n, dtype=np.float64)
    env[stop_mask == 1] = 0.0
    for i in range(n):
        ti = t[i]
        if 2.0 < ti <= 8.0:
            env[i] = 0.5 * (1.0 - math.cos(math.pi * (ti - 2.0) / 6.0))
        elif t_stop_a - 6.0 <= ti < t_stop_a:
            env[i] = 0.5 * (1.0 - math.cos(math.pi * (t_stop_a - ti) / 6.0))
        elif t_stop_b < ti <= t_stop_b + 6.0:
            env[i] = 0.5 * (1.0 - math.cos(math.pi * (ti - t_stop_b) / 6.0))
        elif duration_s - 10.0 <= ti < duration_s - 3.0:
            env[i] = 0.5 * (1.0 - math.cos(math.pi * (duration_s - 3.0 - ti) / 7.0))

    # Forward-march s(t) iteratively and scale nominal cruise speed so s(duration_s) == total_len exactly!
    scale = 1.0
    for _ in range(8):
        s_t = np.zeros(n, dtype=np.float64)
        for i in range(n - 1):
            v_loc = float(np.interp(min(s_t[i], total_len), s_dense, v_prof_s)) * scale * env[i]
            s_t[i + 1] = s_t[i] + v_loc * dt
        scale *= total_len / max(s_t[-1], 1e-9)
    s_norm = np.clip(s_t / max(s_t[-1], 1e-12), 0.0, 1.0)

    # Sample position and unit tangent from the pre-smoothed 3D curve
    pos = np.zeros((n, 3), dtype=np.float64)
    tan = np.zeros((n, 3), dtype=np.float64)
    for j in range(3):
        cs = CubicSpline(u_norm, p_dense[:, j], bc_type="not-a-knot")
        pos[:, j] = cs(s_norm)
        tan[:, j] = cs(s_norm, 1)
    tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-12)

    pos_ex, vel_ex, acc = _reconstruct_trapezoidal_exact(pos, stop_mask, dt)

    yaw = np.unwrap(np.arctan2(tan[:, 1], tan[:, 0]))
    pitch = -np.arctan2(tan[:, 2], np.hypot(tan[:, 0], tan[:, 1]))
    yaw = gaussian_filter1d(yaw, sigma=3.0, mode="nearest")
    pitch = gaussian_filter1d(pitch, sigma=4.0, mode="nearest")

    yaw_rate = np.gradient(yaw, dt)
    v_fwd_mag = np.linalg.norm(vel_ex, axis=1)
    a_lat = v_fwd_mag * yaw_rate
    roll = np.clip(-0.08 * (a_lat / G0), -4.5 * DEG2RAD, 4.5 * DEG2RAD)
    roll = gaussian_filter1d(roll, sigma=4.0, mode="nearest")

    eul = np.column_stack([roll, pitch, yaw])
    Rmats = Rotation.from_euler("ZYX", np.column_stack([yaw, pitch, roll]), degrees=False).as_matrix()

    w_b = np.zeros((n, 3))
    for i in range(n - 1):
        dR = Rmats[i].T @ Rmats[i + 1]
        w_b[i] = Rotation.from_matrix(dR).as_rotvec() / dt
    w_b[-1] = w_b[-2]

    g_vec = np.array([0.0, 0.0, G0])
    f_b = np.einsum("nji,nj->ni", Rmats, acc + g_vec)
    v_b_true = np.einsum("nji,nj->ni", Rmats, vel_ex)

    rng_rd = np.random.default_rng(777)
    road_vib_g = 0.14 * (v_fwd_mag / 20.0) * rng_rd.normal(0.0, 1.0, n)
    f_g_shock = np.linalg.norm(f_b, axis=1) / G0 + np.abs(road_vib_g)

    total_dist_m = float(np.sum(np.linalg.norm(np.diff(pos_ex, axis=0), axis=1)))
    return {
        "name": "auto",
        "fs_hz": fs_hz,
        "t": t,
        "pos_w": pos_ex,
        "vel_w": vel_ex,
        "v_b_true": v_b_true,
        "eul_rad": eul,
        "R_wb": Rmats,
        "w_b": w_b,
        "f_b": f_b,
        "f_g_shock": f_g_shock,
        "stop_mask": stop_mask,
        "total_dist_m": np.array([total_dist_m]),
    }


def _llh_to_spherical_xyz(lat_deg: np.ndarray, lon_deg: np.ndarray, alt_m: np.ndarray, lat0_deg: float, lon0_deg: float) -> np.ndarray:
    """Exact spherical-Earth Cartesian coordinates relative to local ENU tangent at (lat0, lon0, 0).
    Earth center lies at [0, 0, -R_EARTH], so ||p - c|| - R_EARTH == alt_m exactly!
    """
    lat0, lon0 = lat0_deg * DEG2RAD, lon0_deg * DEG2RAD
    c0, s0, cl0, sl0 = math.cos(lat0), math.sin(lat0), math.cos(lon0), math.sin(lon0)
    e_hat = np.array([-sl0, cl0, 0.0])
    n_hat = np.array([-s0 * cl0, -s0 * sl0, c0])
    u_hat = np.array([c0 * cl0, c0 * sl0, s0])
    r0 = R_EARTH * u_hat
    lat = np.asarray(lat_deg, dtype=np.float64) * DEG2RAD
    lon = np.asarray(lon_deg, dtype=np.float64) * DEG2RAD
    alt = np.asarray(alt_m, dtype=np.float64)
    c, s, cl, sl = np.cos(lat), np.sin(lat), np.cos(lon), np.sin(lon)
    r = (R_EARTH + alt)[:, None] * np.column_stack([c * cl, c * sl, s])
    dp = r - r0[None, :]
    return np.column_stack([dp @ e_hat, dp @ n_hat, dp @ u_hat])


def _smooth_llh_path(wps_llh: np.ndarray, lat0: float, lon0: float, smooth_frac: float = 0.010, n_dense: int = 4000) -> tuple[np.ndarray, np.ndarray, float]:
    """Smooth C^2 path in (lat, lon, alt_msl) then project onto exact spherical-Earth XYZ."""
    pts_raw = _llh_to_spherical_xyz(wps_llh[:, 0], wps_llh[:, 1], wps_llh[:, 2], lat0, lon0)
    seg = np.linalg.norm(np.diff(pts_raw, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    u_wp = cum / max(cum[-1], 1e-12)
    u_d = np.linspace(0.0, 1.0, n_dense)
    llh_d = np.column_stack([np.interp(u_d, u_wp, wps_llh[:, j]) for j in range(3)])
    sigma_pts = max(4.0, smooth_frac * n_dense)
    pad = int(math.ceil(4.0 * sigma_pts))
    du = 1.0 / (n_dense - 1)
    llh_sm = np.zeros_like(llh_d)
    for j in range(3):
        t0 = (llh_d[1, j] - llh_d[0, j]) / du
        t1 = (llh_d[-1, j] - llh_d[-2, j]) / du
        pre = llh_d[0, j] - np.arange(pad, 0, -1) * du * t0
        post = llh_d[-1, j] + np.arange(1, pad + 1) * du * t1
        ext = np.concatenate([pre, llh_d[:, j], post])
        sm = gaussian_filter1d(ext, sigma=sigma_pts, mode="nearest")[pad:pad + n_dense]
        corr = np.linspace(wps_llh[0, j] - sm[0], wps_llh[-1, j] - sm[-1], n_dense)
        llh_sm[:, j] = sm + corr
    pos_d = _llh_to_spherical_xyz(llh_sm[:, 0], llh_sm[:, 1], llh_sm[:, 2], lat0, lon0)
    ds = np.linalg.norm(np.diff(pos_d, axis=0), axis=1)
    s_d = np.concatenate([[0.0], np.cumsum(ds)])
    u_sm = s_d / max(s_d[-1], 1e-12)
    return u_sm, pos_d, float(s_d[-1])


def _make_coordinated_aerospace_R(
    pos: np.ndarray,
    vel: np.ndarray,
    acc: np.ndarray,
    tan: np.ndarray,
    dt: float,
    bank_max_deg: float = 25.0,
    smooth_s: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct exact coordinated bank-to-turn FLU SO(3) attitude & spherical-gravity specific force."""
    n = len(pos)
    center = np.array([0.0, 0.0, -R_EARTH])
    r = pos - center[None, :]
    u_hat = r / np.linalg.norm(r, axis=1, keepdims=True)
    speed = np.linalg.norm(vel, axis=1)
    f_hat = np.where((speed > 8.0)[:, None], vel / np.maximum(speed, 1e-9)[:, None], tan)
    f_hat /= np.maximum(np.linalg.norm(f_hat, axis=1, keepdims=True), 1e-12)
    l_horiz = np.cross(u_hat, f_hat)
    l_horiz /= np.maximum(np.linalg.norm(l_horiz, axis=1, keepdims=True), 1e-12)
    u_perp = np.cross(f_hat, l_horiz)

    a_tot = acc + G0 * u_hat
    a_lat_left = np.sum(a_tot * l_horiz, axis=1)
    a_up = np.maximum(np.sum(a_tot * u_perp, axis=1), 0.35 * G0)
    bank = np.arctan2(a_lat_left, a_up)
    bank = np.clip(bank, -bank_max_deg * DEG2RAD, bank_max_deg * DEG2RAD)
    bank = gaussian_filter1d(bank, sigma=max(1.0, smooth_s / dt), mode="nearest")

    cb, sb = np.cos(bank)[:, None], np.sin(bank)[:, None]
    z_b = cb * u_perp + sb * l_horiz
    z_b /= np.maximum(np.linalg.norm(z_b, axis=1, keepdims=True), 1e-12)
    y_b = np.cross(z_b, f_hat)
    y_b /= np.maximum(np.linalg.norm(y_b, axis=1, keepdims=True), 1e-12)
    x_b = np.cross(y_b, z_b)
    Rmats = np.stack([x_b, y_b, z_b], axis=2)

    w_b = np.zeros((n, 3), dtype=np.float64)
    for i in range(n - 1):
        dR = Rmats[i].T @ Rmats[i + 1]
        w_b[i] = Rotation.from_matrix(dR).as_rotvec() / dt
    w_b[-1] = w_b[-2]
    f_b = np.einsum("nji,nj->ni", Rmats, a_tot)
    return Rmats, w_b, f_b, bank


def build_737_lax_sfo_truth(duration_s: float = 2880.0, fs_hz: float = 5.0) -> dict:
    """Mission C: Exact spherical-Earth SO(3) x R^3 Boeing 737-800 flight from LAX 25R to SFO 28R.

    48.0 min, ~567 km (306 nm), FL340 (10,363 m) cruise at ~460 kt (Mach 0.79), coordinated banks,
    real California coastal/Central Valley waypoints (Santa Monica Bay -> SBA -> Paso Robles ->
    Salinas -> San Jose STAR -> San Mateo Bridge ILS 28R -> SFO).
    """
    lat0, lon0 = 33.9382, -118.4020
    wps = np.array([
        [33.9382, -118.4020,    38.0],  # LAX Runway 25R
        [33.9320, -118.4450,    38.0],  # Rotation / Liftoff
        [33.9180, -118.5800,  1850.0],  # Santa Monica Bay SID
        [34.1800, -119.1600,  5600.0],  # Point Dume / Ventura
        [34.5600, -119.9000,  8900.0],  # Santa Barbara (SBA)
        [35.3000, -120.4500, 10363.0],  # Top of Climb (FL340)
        [35.9500, -120.9200, 10363.0],  # Paso Robles / King City
        [36.6400, -121.5600, 10363.0],  # Salinas / Big Sur (TOD)
        [37.0400, -121.8200,  7600.0],  # Monterey Bay / Gilroy
        [37.3800, -122.0400,  3100.0],  # San Jose STAR
        [37.5450, -122.2100,   850.0],  # San Mateo Bridge ILS 28R
        [37.6190, -122.3750,     4.0],  # SFO Runway 28R Touchdown
    ], dtype=np.float64)
    lm_idx = [0, 2, 4, 6, 7, 9, 11]
    lm_names = ["LAX 25R", "Santa Monica Bay", "Santa Barbara", "FL340 Paso Robles", "Big Sur / TOD", "San Jose STAR", "SFO 28R"]
    lm_xyz = _llh_to_spherical_xyz(wps[lm_idx, 0], wps[lm_idx, 1], wps[lm_idx, 2], lat0, lon0)
    lm_alt = wps[lm_idx, 2]
    coast_xyz = _llh_to_spherical_xyz(CA_COAST_LL[:, 0], CA_COAST_LL[:, 1], np.zeros(len(CA_COAST_LL)), lat0, lon0)

    u_sm, pos_d, _ = _smooth_llh_path(wps, lat0, lon0, smooth_frac=0.009)
    n = int(round(duration_s * fs_hz))
    dt = 1.0 / fs_hz
    t = np.arange(n, dtype=np.float64) * dt
    stop_mask = ((t <= 5.0) | (t >= duration_s - 8.0)).astype(int)

    v_prof = np.zeros(n, dtype=np.float64)
    for i, ti in enumerate(t):
        if ti <= 5.0 or ti >= duration_s - 8.0:
            v_prof[i] = 0.0
        elif ti < 45.0:
            v_prof[i] = 82.0 * 0.5 * (1.0 - math.cos(math.pi * (ti - 5.0) / 40.0))
        elif ti < 480.0:
            v_prof[i] = 82.0 + (235.0 - 82.0) * 0.5 * (1.0 - math.cos(math.pi * (ti - 45.0) / 435.0))
        elif ti < 2100.0:
            v_prof[i] = 235.0
        elif ti < 2800.0:
            v_prof[i] = 235.0 - (235.0 - 70.0) * 0.5 * (1.0 - math.cos(math.pi * (ti - 2100.0) / 700.0))
        else:
            v_prof[i] = 70.0 * 0.5 * (1.0 + math.cos(math.pi * (ti - 2800.0) / (duration_s - 8.0 - 2800.0)))

    s_norm = np.cumsum(v_prof) * dt
    s_norm /= max(s_norm[-1], 1e-12)

    pos_raw = np.zeros((n, 3), dtype=np.float64)
    tan = np.zeros((n, 3), dtype=np.float64)
    for j in range(3):
        cs = CubicSpline(u_sm, pos_d[:, j])
        pos_raw[:, j] = cs(s_norm)
        tan[:, j] = cs(s_norm, 1)
    tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-12)

    pos_ex, vel_ex, acc = _reconstruct_trapezoidal_exact(pos_raw, stop_mask, dt)
    Rmats, w_b, f_b, bank = _make_coordinated_aerospace_R(pos_ex, vel_ex, acc, tan, dt, bank_max_deg=25.0, smooth_s=1.8)
    v_b_true = np.einsum("nji,nj->ni", Rmats, vel_ex)
    center = np.array([0.0, 0.0, -R_EARTH])
    alt_msl = np.linalg.norm(pos_ex - center[None, :], axis=1) - R_EARTH

    rng_turb = np.random.default_rng(7370)
    turb_g = 0.05 * np.abs(rng_turb.normal(0.0, 1.0, n)) * (1.0 - stop_mask)
    f_g_shock = np.linalg.norm(f_b, axis=1) / G0 + turb_g
    total_dist_m = float(np.sum(np.linalg.norm(np.diff(pos_ex, axis=0), axis=1)))

    return {
        "name": "flight737",
        "fs_hz": fs_hz,
        "t": t,
        "pos_w": pos_ex,
        "vel_w": vel_ex,
        "v_b_true": v_b_true,
        "alt_msl": alt_msl,
        "bank_deg": bank / DEG2RAD,
        "R_wb": Rmats,
        "w_b": w_b,
        "f_b": f_b,
        "f_g_shock": f_g_shock,
        "stop_mask": stop_mask,
        "total_dist_m": np.array([total_dist_m]),
        "lm_names": np.array(lm_names),
        "lm_xyz": lm_xyz,
        "lm_alt": lm_alt,
        "coast_xyz": coast_xyz,
    }


FL_GULF_COAST_LL = np.array([
    [30.18, -85.81], [30.11, -85.67], [30.06, -85.58], [29.96, -85.43],
    [29.88, -85.35], [29.78, -85.41], [29.67, -85.36], [29.69, -85.17],
    [29.64, -84.99], [29.68, -84.84], [29.79, -84.62], [29.89, -84.38],
], dtype=np.float64)


def build_bqm_missile_truth(
    duration_s: float = 570.0,
    fs_hz: float = 20.0,
    site: str = "point_mugu",
) -> dict:
    """Mission D: Exact spherical-Earth SO(3) x R^3 fast BQM-167A / BQM-34-class cruise missile.

    9.5 min, ~166-177 km, Mach 0.91+: RATO rail launch (~7 g) -> 35 m sea-skimming dash ->
    coastal pop-over -> three high-g 76 deg banked evasive S-turns (up to ~7.5 g load factor) ->
    1,180 m terminal pop-up & Mach 0.92 dive to bullseye.

    ``site="tyndall"`` launches off Tyndall AFB, FL (82nd Aerial Targets Squadron beachfront
    BQM-167A launch rail) over the Gulf of Mexico / Eglin Gulf Test Range.
    ``site="point_mugu"`` retains the California coastal route for legacy HIL CSV compatibility.
    """
    if site == "vandenberg":
        # Vandenberg AFB / SFB, CA (West Coast Pacific Range): RATO launch out to sea ->
        # 3 crisp over-water racetrack orbits -> recovery parachute descent & ocean splashdown!
        lat0, lon0 = 34.7328, -120.5767

        def _racetrack_lap(
            lat_c: float,
            lon_c: float,
            half_len_lon: float,
            r_lat: float,
            r_lon: float,
            alt_m: float,
            close_east_turn: bool = True,
        ) -> list[list[float]]:
            pts = [
                [lat_c + r_lat, lon_c + half_len_lon, alt_m],
                [lat_c + r_lat, lon_c, alt_m],
                [lat_c + r_lat, lon_c - half_len_lon, alt_m],
            ]
            for th in np.linspace(0.5 * math.pi, 1.5 * math.pi, 9)[1:-1]:
                pts.append([lat_c + r_lat * math.sin(th), lon_c - half_len_lon + r_lon * math.cos(th), alt_m])
            pts += [
                [lat_c - r_lat, lon_c - half_len_lon, alt_m],
                [lat_c - r_lat, lon_c, alt_m],
                [lat_c - r_lat, lon_c + half_len_lon, alt_m],
            ]
            if close_east_turn:
                for th in np.linspace(-0.5 * math.pi, 0.5 * math.pi, 9)[1:-1]:
                    pts.append([lat_c + r_lat * math.sin(th), lon_c + half_len_lon + r_lon * math.cos(th), alt_m])
            return pts

        wp_list: list[list[float]] = [
            [34.7328, -120.5767,  18.0],  # Vandenberg AFB coastal RATO rail
            [34.7150, -120.6650, 380.0],  # RATO Boost Peak offshore
            [34.6880, -120.7800, 230.0],  # Outbound ingress over Pacific Ocean
            [34.6760, -120.8800, 165.0],  # Tangential racetrack entry IP
        ]
        wp_list += _racetrack_lap(34.640, -120.990, 0.050, 0.036, 0.044, 150.0, close_east_turn=True)
        wp_list += _racetrack_lap(34.634, -120.996, 0.054, 0.039, 0.047, 320.0, close_east_turn=True)
        wp_list += _racetrack_lap(34.628, -121.002, 0.050, 0.036, 0.044, 210.0, close_east_turn=False)
        wp_list += [
            [34.5920, -120.8900, 175.0],  # Breakout eastbound toward recovery zone
            [34.5920, -120.8300,  95.0],  # Recovery parachute deployment
            [34.5920, -120.7850,  25.0],  # Parachute descent
            [34.5920, -120.7600,   0.0],  # Pacific Ocean water splashdown (0 m MSL)
        ]
        wps = np.array(wp_list, dtype=np.float64)
        lm_idx = [0, 3, 14, 34, len(wps) - 3, len(wps) - 1]
        lm_names = ["Vandenberg AFB Rail", "Racetrack Entry", "Lap 1 Turn", "Lap 2 Orbit", "Chute Deploy", "Ocean Splashdown"]
        coast_sub = CA_COAST_LL[5:13]
        smooth_frac = 0.0085
    elif site == "tyndall":
        lat0, lon0 = 30.0630, -85.5840
        wps = np.array([
            [30.0630, -85.5840,   15.0],  # Tyndall AFB Drone Launch Rail (82 ATRS)
            [30.0050, -85.6250,  420.0],  # RATO Boost Peak (off Crooked Island)
            [29.8750, -85.5750,   40.0],  # Sea-Skim Entry (Gulf of Mexico)
            [29.7100, -85.4650,   35.0],  # Mach 0.91 Sea-Skim Dash (St. Joseph Peninsula)
            [29.6200, -85.3000,   40.0],  # Cape San Blas Ingress Turn
            [29.6750, -85.1300,  620.0],  # Barrier Island Pop-Over
            [29.5950, -84.9700,  160.0],  # Evasive S-Turn 1 (High-g)
            [29.6850, -84.8200,  480.0],  # Evasive S-Turn 2 (High-g)
            [29.5750, -84.6600,  140.0],  # Evasive S-Turn 3 (High-g)
            [29.6550, -84.4900,  320.0],  # Terminal IP Dash
            [29.7400, -84.3600, 1180.0],  # Pop-Up Apex
            [29.8100, -84.2700,   25.0],  # Gulf Range Offshore Target Bullseye
        ], dtype=np.float64)
        lm_idx = [0, 3, 5, 7, 10, 11]
        lm_names = ["Tyndall AFB Rail", "Gulf Sea-Skim (35 m)", "Cape San Blas", "High-g S-Weave", "Pop-Up (1.18 km)", "Gulf Bullseye"]
        coast_sub = FL_GULF_COAST_LL
    else:
        lat0, lon0 = 34.1150, -119.1200
        wps = np.array([
            [34.1150, -119.1200,   15.0],  # Point Mugu Launch Rail
            [34.1000, -119.1800,  420.0],  # RATO Boost Peak
            [34.0750, -119.3800,   40.0],  # Sea-Skim Entry (130 ft MSL)
            [34.0850, -119.7200,   35.0],  # Mach 0.91 Sea-Skim Dash
            [34.1450, -119.9500,   40.0],  # Coastal Ingress Turn
            [34.2600, -119.9200,  620.0],  # Ridge Pop-Over
            [34.3400, -120.0500,  160.0],  # Evasive S-Turn 1 (Left High-g)
            [34.4200, -119.9300,  480.0],  # Evasive S-Turn 2 (Right High-g)
            [34.5100, -120.0800,  140.0],  # Evasive S-Turn 3 (Left High-g)
            [34.6100, -119.9600,  320.0],  # Terminal IP Dash
            [34.7100, -120.0600, 1180.0],  # Pop-Up Apex
            [34.7750, -120.1100,   25.0],  # Terminal Target Bullseye
        ], dtype=np.float64)
        lm_idx = [0, 3, 5, 7, 10, 11]
        lm_names = ["Point Mugu Rail", "Sea-Skim (35 m)", "Ridge Pop-Over", "High-g S-Weave", "Pop-Up (1.18 km)", "Target Bullseye"]
        # Coastal subset near Point Mugu -> Vandenberg
        coast_sub = CA_COAST_LL[3:12]
        smooth_frac = 0.0155
    if site == "tyndall":
        smooth_frac = 0.0155
    lm_xyz = _llh_to_spherical_xyz(wps[lm_idx, 0], wps[lm_idx, 1], wps[lm_idx, 2], lat0, lon0)
    lm_alt = wps[lm_idx, 2]
    coast_xyz = _llh_to_spherical_xyz(coast_sub[:, 0], coast_sub[:, 1], np.zeros(len(coast_sub)), lat0, lon0)

    u_sm, pos_d, _ = _smooth_llh_path(wps, lat0, lon0, smooth_frac=smooth_frac)
    n = int(round(duration_s * fs_hz))
    dt = 1.0 / fs_hz
    t = np.arange(n, dtype=np.float64) * dt
    if site == "vandenberg":
        stop_mask = ((t <= 1.0) | (t >= duration_s - 5.0)).astype(int)
        v_prof = np.zeros(n, dtype=np.float64)
        for i, ti in enumerate(t):
            if ti <= 1.0 or ti >= duration_s - 5.0:
                v_prof[i] = 0.0
            elif ti < 5.0:
                v_prof[i] = 175.0 * 0.5 * (1.0 - math.cos(math.pi * (ti - 1.0) / 4.0))
            elif ti < 35.0:
                v_prof[i] = 175.0 + (280.0 - 175.0) * 0.5 * (1.0 - math.cos(math.pi * (ti - 5.0) / 30.0))
            elif ti < 515.0:
                v_prof[i] = 280.0
            elif ti < 548.0:
                # Parachute deployment deceleration 280 -> 35 m/s
                v_prof[i] = 280.0 - 245.0 * 0.5 * (1.0 - math.cos(math.pi * (ti - 515.0) / 33.0))
            else:
                # Final water splashdown 35 -> 0 m/s
                v_prof[i] = 35.0 * 0.5 * (1.0 + math.cos(math.pi * (ti - 548.0) / (duration_s - 5.0 - 548.0)))
    else:
        stop_mask = (t <= 1.0).astype(int)
        v_prof = np.zeros(n, dtype=np.float64)
        for i, ti in enumerate(t):
            if ti <= 1.0:
                v_prof[i] = 0.0
            elif ti < 5.0:
                v_prof[i] = 180.0 * 0.5 * (1.0 - math.cos(math.pi * (ti - 1.0) / 4.0))
            elif ti < 45.0:
                v_prof[i] = 180.0 + (304.0 - 180.0) * 0.5 * (1.0 - math.cos(math.pi * (ti - 5.0) / 40.0))
            elif ti < 495.0:
                v_prof[i] = 304.0
            else:
                v_prof[i] = 304.0 + 18.0 * 0.5 * (1.0 - math.cos(math.pi * (ti - 495.0) / (duration_s - 495.0)))

    s_norm = np.cumsum(v_prof) * dt
    s_norm /= max(s_norm[-1], 1e-12)

    pos_raw = np.zeros((n, 3), dtype=np.float64)
    tan = np.zeros((n, 3), dtype=np.float64)
    for j in range(3):
        cs = CubicSpline(u_sm, pos_d[:, j])
        pos_raw[:, j] = cs(s_norm)
        tan[:, j] = cs(s_norm, 1)
    tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-12)

    pos_ex, vel_ex, acc = _reconstruct_trapezoidal_exact(pos_raw, stop_mask, dt)
    Rmats, w_b, f_b, bank = _make_coordinated_aerospace_R(pos_ex, vel_ex, acc, tan, dt, bank_max_deg=76.0, smooth_s=0.45)
    v_b_true = np.einsum("nji,nj->ni", Rmats, vel_ex)
    center = np.array([0.0, 0.0, -R_EARTH])
    alt_msl = np.linalg.norm(pos_ex - center[None, :], axis=1) - R_EARTH

    # Turbojet aero buffet + high-g structural vibe (excites DRG SY_SETPOINT g-sensitivity!)
    rng_vib = np.random.default_rng(1670)
    aero_vib_g = 0.22 * np.abs(rng_vib.normal(0.0, 1.0, n)) * (1.0 - stop_mask)
    f_g_shock = np.linalg.norm(f_b, axis=1) / G0 + aero_vib_g
    total_dist_m = float(np.sum(np.linalg.norm(np.diff(pos_ex, axis=0), axis=1)))

    return {
        "name": "bqm",
        "fs_hz": fs_hz,
        "t": t,
        "pos_w": pos_ex,
        "vel_w": vel_ex,
        "v_b_true": v_b_true,
        "alt_msl": alt_msl,
        "bank_deg": bank / DEG2RAD,
        "R_wb": Rmats,
        "w_b": w_b,
        "f_b": f_b,
        "f_g_shock": f_g_shock,
        "stop_mask": stop_mask,
        "total_dist_m": np.array([total_dist_m]),
        "lm_names": np.array(lm_names),
        "lm_xyz": lm_xyz,
        "lm_alt": lm_alt,
        "coast_xyz": coast_xyz,
    }


def build_startracker_truth(mode: str = "vib", duration_s: float = 2.0, fs_hz: float = 1000.0) -> dict:
    """Exact 1 kHz 6-DOF star-tracker motion profiles (64 frames = 2.0 s @ 32 fps).

    mode='vib'      : Strong tripod vibration + controlled pan (~3.5 dps peak)
    mode='quiet'    : Stationary tripod (0.0 dps true rate, exposing 130 dph fixed bias!)
    mode='airplane' : Fixed-wing jet/turboprop gimbal (Dutch roll + 9–24 Hz wing/engine modes + turbulence, ~10 dps, 2.4g)
    mode='heli'     : 4-blade rotorcraft mount (1P 4.5 Hz, 4P 18 Hz, T1P 28.5 Hz, 8P 36 Hz blade-pass shake, ~22 dps, 3.4g)
    """
    n = int(round(duration_s * fs_hz))
    dt = 1.0 / fs_hz
    t = np.arange(n, dtype=np.float64) * dt
    w_b = np.zeros((n, 3))
    f_g_shock = None

    if mode == "vib":
        # Rich 3-axis tripod pan + vibration (~3.0 dps peak) so all 3 axes of q_{I->C} are observable!
        w_b[:, 0] = (1.8 * np.sin(2.0 * math.pi * 0.75 * t) + 0.9 * np.sin(2.0 * math.pi * 2.8 * t + 0.5)) * DEG2RAD
        w_b[:, 1] = (2.1 * np.cos(2.0 * math.pi * 0.60 * t) + 1.0 * np.sin(2.0 * math.pi * 3.4 * t + 1.1)) * DEG2RAD
        w_b[:, 2] = (1.6 * np.sin(2.0 * math.pi * 0.95 * t + 0.3) + 0.7 * np.cos(2.0 * math.pi * 2.2 * t)) * DEG2RAD
    elif mode == "airplane":
        # Fixed-wing jet/turboprop EO turret (MIL-STD-810H): Dutch-roll + 9.6/11.2/13.8/18.4/21.5/24 Hz structural modes + aero buffeting
        rng_a = np.random.default_rng(737_810)
        freqs = np.fft.rfftfreq(n, d=dt)
        bp = (freqs >= 6.0) & (freqs <= 28.0)
        buf = np.zeros((n, 3))
        for ax in range(3):
            spec = np.fft.rfft(rng_a.normal(0.0, 1.0, n)) * bp
            sig = np.fft.irfft(spec, n=n)
            buf[:, ax] = sig / max(float(np.std(sig)), 1e-9) * 0.55
        ramp = np.minimum(1.0, t / 0.025)
        w_b[:, 0] = ramp * (
            1.6 * np.sin(2.0 * math.pi * 0.85 * t)
            + 1.0 * np.sin(2.0 * math.pi * 2.3 * t)
            + 1.9 * np.sin(2.0 * math.pi * 11.2 * t)
            + 1.1 * np.sin(2.0 * math.pi * 21.5 * t)
            + buf[:, 0]
        ) * DEG2RAD
        w_b[:, 1] = ramp * (
            1.5 * np.sin(2.0 * math.pi * 0.70 * t + 0.3)
            + 0.9 * np.sin(2.0 * math.pi * 2.9 * t)
            + 2.1 * np.sin(2.0 * math.pi * 9.6 * t)
            + 1.2 * np.sin(2.0 * math.pi * 18.4 * t)
            + buf[:, 1]
        ) * DEG2RAD
        w_b[:, 2] = ramp * (
            1.2 * np.sin(2.0 * math.pi * 0.90 * t)
            + 0.7 * np.sin(2.0 * math.pi * 2.1 * t)
            + 1.4 * np.sin(2.0 * math.pi * 13.8 * t)
            + 0.9 * np.sin(2.0 * math.pi * 24.0 * t)
            + buf[:, 2]
        ) * DEG2RAD
        f_g_shock = np.clip(
            1.0 + 0.40 * np.sin(2.0 * math.pi * 1.2 * t)
            + 0.55 * np.sin(2.0 * math.pi * 11.2 * t)
            + 0.30 * np.cos(2.0 * math.pi * 18.4 * t),
            0.1, 2.8,
        )
    elif mode == "heli":
        # 4-blade utility helicopter EO turret (MIL-STD-810H Cat. 14): 270 RPM main rotor -> 1P=4.5 Hz, 4P=18 Hz, T1P=28.5 Hz, 8P=36 Hz
        ramp = np.minimum(1.0, t / 0.025)
        w_b[:, 0] = ramp * (
            1.3 * np.sin(2.0 * math.pi * 0.70 * t)
            + 2.6 * np.sin(2.0 * math.pi * 4.5 * t)
            + 5.6 * np.sin(2.0 * math.pi * 18.0 * t)
            + 1.5 * np.sin(2.0 * math.pi * 28.5 * t)
            + 2.8 * np.sin(2.0 * math.pi * 36.0 * t)
        ) * DEG2RAD
        w_b[:, 1] = ramp * (
            1.2 * np.sin(2.0 * math.pi * 0.65 * t + 0.2)
            + 2.4 * np.sin(2.0 * math.pi * 4.5 * t + 0.5)
            + 6.0 * np.sin(2.0 * math.pi * 18.0 * t + 0.4)
            + 1.7 * np.sin(2.0 * math.pi * 28.5 * t + 0.6)
            + 2.6 * np.sin(2.0 * math.pi * 36.0 * t + 0.8)
        ) * DEG2RAD
        w_b[:, 2] = ramp * (
            1.0 * np.sin(2.0 * math.pi * 0.85 * t)
            + 1.5 * np.sin(2.0 * math.pi * 4.5 * t + 1.0)
            + 3.6 * np.sin(2.0 * math.pi * 18.0 * t + 1.2)
            + 2.4 * np.sin(2.0 * math.pi * 28.5 * t + 0.3)
            + 1.7 * np.sin(2.0 * math.pi * 36.0 * t + 1.5)
        ) * DEG2RAD
        f_g_shock = np.clip(
            1.0 + 0.40 * np.sin(2.0 * math.pi * 4.5 * t)
            + 1.35 * np.sin(2.0 * math.pi * 18.0 * t)
            + 0.55 * np.cos(2.0 * math.pi * 36.0 * t),
            0.05, 3.6,
        )

    Rmats = np.zeros((n, 3, 3))
    R = np.eye(3)
    for i in range(n):
        Rmats[i] = R
        R = R @ Rotation.from_rotvec(w_b[i] * dt).as_matrix()

    f_b = np.einsum("nji,j->ni", Rmats, np.array([0.0, 0.0, G0]))
    out = {
        "name": f"st_{mode}",
        "fs_hz": fs_hz,
        "t": t,
        "R_wb": Rmats,
        "w_b": w_b,
        "f_b": f_b,
    }
    if f_g_shock is not None:
        out["f_g_shock"] = f_g_shock
    return out


TIERS = {
    "consumer_mems": {
        "label": "Consumer MEMS",
        "bias_dph": [450.0, -380.0, 520.0],
        "adc_noise": 1400,
        "force_noise": 2800,
        "rrw_step": 14000,
        "sy_setpoint_frac": 0.0025,  # 0.25% quad offset -> strong g-sensitivity during shocks/turns!
        "g_sens_hz_per_g": 0.08,
        "split_hz": 0.0,
        "slew_freeze": False,
        "accel_noise_mps2": 0.045,
        "accel_bias_mps2": [0.06, -0.05, 0.04],
        # Matched to live ZUBoard 1CG 1 kHz quiet captures:
        "arw_dps_sqrt_hz": 0.066,
        "rrw_dps_sqrt_s": 0.012,
    },
    "tactical_uncal_130": {
        "label": "Uncalibrated 130 dph Tactical DRG",
        "bias_dph": [132.0, -128.0, 95.0],  # Matches ST_Update_062625.pptx Slide 10 (~130-150 dph!)
        "adc_noise": 120,
        "force_noise": 260,
        "rrw_step": 800,
        "sy_setpoint_frac": 0.0015,  # 0.15% quad setpoint offset -> 2*dW(g)*SY under g-loads!
        "g_sens_hz_per_g": 0.05,
        "split_hz": 0.0,
        "slew_freeze": False,
        "accel_noise_mps2": 0.008,
        "accel_bias_mps2": [0.008, -0.006, 0.005],
        "arw_dps_sqrt_hz": 0.0058,
        "rrw_dps_sqrt_s": 0.0012,
    },
    "stage1_v4_selfcal": {
        "label": "Stage 1 v4 SelfCal + Schmitt-Freeze DRG",
        "bias_dph": [0.08, -0.06, 0.05],  # SelfCal + Mode-Reversal nulled!
        "adc_noise": 25,
        "force_noise": 60,
        "rrw_step": 2,  # ~0.1-0.3 dph 15-min RRW stability on 1 MHz 52-bit hardware accumulator
        "sy_setpoint_frac": 0.0,
        "g_sens_hz_per_g": 0.05,
        "split_hz": 0.0,
        "slew_freeze": True,
        "notch_2f0": True,  # Opt-in hardware CTRL[10] zero-DSP 22 kHz comb notch (-53 dB on DX/DY even at osr=1 / 1 kHz)
        "drive_phi_base_lsb": -1,  # True SelfCal phase trim (-0.24 urad) once 2*f0 (22 kHz) stroboscopic aliasing is nulled!
        "accel_noise_mps2": 0.003,
        "accel_bias_mps2": [0.001, -0.001, 0.001],
        "arw_dps_sqrt_hz": 0.0022,
        "rrw_dps_sqrt_s": 1.5e-6,  # Matches Stage 1 v4 ~0.05-0.15 dph 15-min bias stability!
    },
}


def set_rate_dps_atomic(
    client: ZUBoardClient,
    p,
    rate_dps: float,
    ctrl_val: int,
    last_hi: int | None,
    fs_hil_hz: float = HIL_FS_HZ,
) -> int:
    """Write 36-bit signed half_cor_dt (0x94/0x98) atomically so sign crossings NEVER tear!"""
    half_cor_dt = 0.5 * (2.0 * p.angular_gain * rate_dps * DEG2RAD) / fs_hil_hz
    lo, hi = _to_s36(half_cor_dt, SMALL_COEFF_FRAC)
    if last_hi is None or hi != last_hi:
        client.reg_write(0x00, ctrl_val & ~CTRL_RUN)
        client.reg_write(0x94, lo)
        client.reg_write(0x98, hi)
        client.reg_write(0x00, ctrl_val)
    else:
        client.reg_write(0x94, lo)
    return hi


def set_plant_g_shift_atomic(
    client: ZUBoardClient,
    f0_hz: float,
    df_hz: float,
    split_hz: float,
    ctrl_val: int,
    fs_hil_hz: float = HIL_FS_HZ,
) -> None:
    client.reg_write(0x00, ctrl_val & ~CTRL_RUN)
    set_plant_g_shift(client, f0_hz, df_hz, split_hz=split_hz, fs_hil_hz=fs_hil_hz)
    client.reg_write(0x00, ctrl_val)


def program_triad_base_single_pass(
    client: ZUBoardClient,
    p,
    *,
    decim: int,
    lpf_shift: int,
    turbo_div: int,
    boxcar_log2: int,
    split_hz: float,
    ctrl_en: int,
    pkt_frames: int = 16,
    fs_hil_hz: float = HIL_FS_HZ,
    use_batch_write: bool = False,
) -> None:
    """Program all shared + broadcast 3-axis Triad registers in ONE clean pass (optionally batched)."""
    dt = 1.0 / fs_hil_hz
    w0 = p.w0
    wy = 2.0 * math.pi * (p.f0_hz + split_hz)
    k_xy = 2.0 * p.angular_gain * (p.quad_equiv_dps * DEG2RAD)
    pll_scale = (2**40 / (2.0 * math.pi * fs_hil_hz)) / (2**22)
    decim_reg = (
        ((int(turbo_div) & 0xFF) << 24)
        | ((int(boxcar_log2) & 0xF) << 20)
        | ((int(lpf_shift) & 0xF) << 16)
        | (int(decim) & 0xFFFF)
    )
    vx_q44 = int(round(0.95 * (1 << 44)))
    pairs: list[tuple[int, int]] = [
        (0x00, CTRL_AXIS_BCAST | CTRL_SOFT_RST),
        (0x00, CTRL_AXIS_BCAST | ctrl_en),
        (0x04, decim_reg),
        (0x08, int(pkt_frames)),
        (0x0C, int(round((p.f0_hz / fs_hil_hz) * (2**32))) & 0xFFFFFFFF),
        (0x10, 1 << 22),
        (0x14, 0),
        (0x1C, _to_s24(800.0 * pll_scale, 14)),
        (0x20, _to_s24(200_000.0 * dt * pll_scale, 14)),
        (0x24, _to_s24(160.0, 14)),
        (0x28, _to_s24(5_000.0 * dt, 14)),
        (0x2C, _to_s24(240.0, 14)),
        (0x30, _to_s24(12_000.0 * dt, 14)),
        (0x34, _to_s24(240.0, 14)),
        (0x38, _to_s24(12_000.0 * dt, 14)),
        (0x3C, 0),
        (0x40, int(round((w0 / p.q_x) * (1 << 22))) & 0xFFFFFFFF),
        (0x44, 0),
        (0x48, 0),
        (0x4C, vx_q44 & 0xFFFFFFFF),
        (0x50, (vx_q44 >> 32) & 0xFFFF),
    ]
    for addr_lo, val, frac in [
        (0x54, math.cos(w0 * dt), 34),
        (0x5C, math.sin(w0 * dt), 34),
        (0x64, math.cos(wy * dt), 34),
        (0x6C, math.sin(wy * dt), 34),
        (0x74, 0.5 * (w0 / p.q_x) * dt, SMALL_COEFF_FRAC),
        (0x7C, 0.5 * (wy / p.q_y) * dt, SMALL_COEFF_FRAC),
        (0x84, 0.5 * k_xy * dt, SMALL_COEFF_FRAC),
    ]:
        lo, hi = _to_s36(val, frac)
        pairs.append((addr_lo, lo))
        pairs.append((addr_lo + 4, hi))
    lo_dt, hi_dt = _to_s36(0.5 * dt, 36)
    pairs.append((0x9C, lo_dt))
    pairs.append((0xA0, hi_dt))

    if use_batch_write and hasattr(client, "reg_batch_write"):
        client.reg_batch_write(pairs)
    else:
        for off, val in pairs:
            client.reg_write(off, val)


def run_axis_on_fpga(
    client: ZUBoardClient,
    tier_cfg: dict,
    axis_idx: int,
    w_true_dps: np.ndarray,
    f_norm_g: np.ndarray,
    fs_out_hz: float,
    turbo_div: int = 58,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stream one axis of a 6-DOF trajectory through REAL ZUBoard 1CG silicon!"""
    p = PRESETS["drg_11khz_q100k"]
    decim = int(round(HIL_FS_HZ / fs_out_hz))
    n = len(w_true_dps)

    burst = 5 if fs_out_hz <= 200.0 else 10
    program_cvg_preset(client, p, decim=decim, lpf_shift=8, pkt_frames=burst, enable_noise=False)
    set_turbo_decim(client, decim=decim, lpf_shift=8, tick_div=turbo_div)

    client.reg_write(REG_NOISE_AMP, ((tier_cfg["adc_noise"] & 0xFFFF) << 16) | (tier_cfg["force_noise"] & 0xFFFF))
    client.reg_write(REG_NOISE_SEED, 0xA5A5_1337 + axis_idx * 0x1021 + int(abs(tier_cfg["bias_dph"][axis_idx]) * 17))
    client.reg_write(REG_RRW_STEP, tier_cfg["rrw_step"] & 0xFFFF)

    bias_dps = tier_cfg["bias_dph"][axis_idx] / 3600.0
    lo_gxy, hi_gxy = _to_s36(0.5 * (2.0 * p.angular_gain * bias_dps * DEG2RAD) / HIL_FS_HZ, SMALL_COEFF_FRAC)
    client.reg_write(0x8C, lo_gxy)
    client.reg_write(0x90, hi_gxy)

    sy_sp = int(round(tier_cfg["sy_setpoint_frac"] * (1 << 22))) & 0xFFFFFF
    client.reg_write(REG_SY_SETPOINT, sy_sp)

    client.reg_write(REG_SLEW_SX_THRESH, 8000)
    client.reg_write(REG_CLQ_DECOUPLE_K, 0)
    client.reg_write(REG_DRIVE_PHI_BASE, int(tier_cfg.get("drive_phi_base_lsb", 0)) & 0xFFFFFF)
    client.reg_write(REG_DRIVE_PHI_FREQCO, 0)
    ctrl_base = CTRL_RUN | CTRL_PLL | CTRL_AGC | CTRL_CLQ | CTRL_FTR | (CTRL_NOTCH_2F0 if tier_cfg.get("notch_2f0", False) else 0)
    ctrl_run = ctrl_base | (CTRL_CLQ_SLEW_FREEZE if tier_cfg["slew_freeze"] else 0)
    client.reg_write(0x00, ctrl_base)

    set_plant_g_shift_atomic(client, p.f0_hz, 0.0, split_hz=tier_cfg["split_hz"], ctrl_val=ctrl_base)
    last_hi = set_rate_dps_atomic(client, p, float(w_true_dps[0]), ctrl_base, None)
    time.sleep(0.08)
    _ = capture_telemetry_frames(client, burst)
    if tier_cfg["slew_freeze"]:
        client.reg_write(0x00, ctrl_run)

    raw_chunks = []
    hold_out = np.zeros(n, dtype=int)

    for i0 in range(0, n, burst):
        i1 = min(n, i0 + burst)
        mid = (i0 + i1 - 1) // 2
        last_hi = set_rate_dps_atomic(client, p, float(w_true_dps[mid]), ctrl_run, last_hi)
        if tier_cfg["sy_setpoint_frac"] != 0.0:
            dg = float(f_norm_g[mid]) - 1.0
            if abs(dg) > 0.03:
                set_plant_g_shift_atomic(client, p.f0_hz, dg * tier_cfg["g_sens_hz_per_g"], split_hz=tier_cfg["split_hz"], ctrl_val=ctrl_run)

        raw = capture_telemetry_frames(client, burst)
        st_reg = client.reg_read(0xE4)
        cnt = i1 - i0
        raw_chunks.append(raw[:cnt])
        hold_out[i0:i1] = 1 if (st_reg & 0x10) else 0

    raw_all = np.concatenate(raw_chunks, axis=0)
    res_all = decode_hw_frames(raw_all, p, decim_hz=fs_out_hz, omega_true=w_true_dps)
    w_out = res_all.omega_ff_dps if tier_cfg["slew_freeze"] else res_all.omega_ftr_dps
    clq_out = res_all.clq_adj
    return w_out, clq_out, hold_out


def run_triad_on_fpga(
    client: ZUBoardClient,
    tier_cfg: dict,
    w_true_dps: np.ndarray,
    f_norm_g: np.ndarray,
    fs_out_hz: float,
    turbo_div: int = 32,
    fs_hw_min: float = 800.0,
    boxcar_log2: int = 0,
    fs_hil_hz: float = HIL_FS_HZ,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Stream all 3 IMU axes (X, Y, Z) simultaneously via 200+ MHz Triad + MM2S/S2MM DMA!"""
    t_start = time.perf_counter()
    p = PRESETS["drg_11khz_q100k"]
    n = len(w_true_dps)
    lpf_shift = default_lpf_shift_for_fs(fs_hil_hz)
    # Carrier-incommensurate oversampling (800 Hz) OR zero-DSP hardware boxcar at 100 Hz:
    # When boxcar_log2 > 0 (REG_DECIM[23:20]), hardware averages 2^K ticks before each frame
    # so fs_hw_min=100 Hz achieves ARW/BI parity with 800-1000 Hz at ~8-10x less UDP traffic.
    osr = max(1, int(round(fs_hw_min / fs_out_hz))) if fs_out_hz < fs_hw_min else 1
    if boxcar_log2 == 0 and osr > 1 and (osr % 2) == 1:
        osr += 1
    fs_hw = fs_out_hz * osr
    decim = max(1, int(round(fs_hil_hz / fs_hw)))
    eff_boxcar = min(int(boxcar_log2), 14, int(math.floor(math.log2(max(decim, 1))))) if boxcar_log2 > 0 else 0
    n_hw = n * osr
    if osr > 1:
        t_out = np.arange(n, dtype=np.float64)
        t_hw = np.linspace(0.0, n - 1.0, n_hw, dtype=np.float64)
        w_hw_dps = np.column_stack([np.interp(t_hw, t_out, w_true_dps[:, ax]) for ax in range(3)])
        f_hw_g = np.interp(t_hw, t_out, f_norm_g)
    else:
        w_hw_dps = w_true_dps
        f_hw_g = f_norm_g

    ftrt_tier, auto_div, auto_clk_hz = detect_ftrt_tier(client)
    tier2 = ftrt_tier >= 2
    eff_turbo_div = auto_div if (tier2 and turbo_div == 32) else int(turbo_div)

    # 1. Single-pass Triad programming (Tier 2 dynamic SRLC32E notch works at all fs_hil_hz!)
    use_notch_2f0 = bool(tier_cfg.get("notch_2f0", False)) and (tier2 or abs(fs_hil_hz - HIL_FS_HZ) < 1.0)
    tcn_sh = tcn_fs_shift_for_fs(fs_hil_hz) if tier2 else None
    tcn_sh_bits = ((tcn_sh & 0x3) << 19) if tcn_sh is not None else 0
    ctrl_en = CTRL_PLL | CTRL_AGC | CTRL_CLQ | CTRL_FTR | (CTRL_NOTCH_2F0 if use_notch_2f0 else 0) | tcn_sh_bits
    program_triad_base_single_pass(
        client,
        p,
        decim=decim,
        lpf_shift=lpf_shift,
        turbo_div=eff_turbo_div,
        boxcar_log2=eff_boxcar,
        split_hz=tier_cfg["split_hz"],
        ctrl_en=ctrl_en,
        pkt_frames=16,
        fs_hil_hz=fs_hil_hz,
        use_batch_write=tier2,
    )

    adc_n, frc_n, rrw_n = scale_tier_noise_for_fs(tier_cfg, fs_hil_hz, rrw_max=(0xFFFFF if tier2 else 65535))
    rrw_reg = pack_rrw_notch_reg(rrw_n, fs_hil_hz, p.f0_hz, tier2=tier2)
    sy_sp = int(round(tier_cfg["sy_setpoint_frac"] * (1 << 22))) & 0xFFFFFF
    tail_pairs: list[tuple[int, int]] = [
        (REG_NOISE_AMP, ((adc_n & 0xFFFF) << 16) | (frc_n & 0xFFFF)),
        (REG_RRW_STEP, rrw_reg),
        (REG_SY_SETPOINT, sy_sp),
        (REG_SLEW_SX_THRESH, 8000),
        (REG_CLQ_DECOUPLE_K, 0),
        (REG_DRIVE_PHI_BASE, int(tier_cfg.get("drive_phi_base_lsb", 0)) & 0xFFFFFF),
        (REG_DRIVE_PHI_FREQCO, 0),
    ]
    # 2. Program per-axis independent bias (half_gxy_dt), PRNG seed, and initial rate
    for ax in range(3):
        tail_pairs.append((0x00, (ax << CTRL_AXIS_SEL_SHIFT) | ctrl_en))
        tail_pairs.append((REG_NOISE_SEED, 0xA5A5_1337 + ax * 0x1021 + int(abs(tier_cfg["bias_dph"][ax]) * 17)))
        bias_dps = tier_cfg["bias_dph"][ax] / 3600.0
        lo_gxy, hi_gxy = _to_s36(0.5 * (2.0 * p.angular_gain * bias_dps * DEG2RAD) / fs_hil_hz, SMALL_COEFF_FRAC)
        tail_pairs.append((0x8C, lo_gxy))
        tail_pairs.append((0x90, hi_gxy))
        lo_c, hi_c = _to_s36(0.5 * (2.0 * p.angular_gain * float(w_true_dps[0, ax]) * DEG2RAD) / fs_hil_hz, SMALL_COEFF_FRAC)
        tail_pairs.append((0x94, lo_c))
        tail_pairs.append((0x98, hi_c))
    # 3. Preload state & PI on all 3 axes, start lockstep Triad and settle
    ctrl_triad_base = CTRL_TRIAD_EN | CTRL_RUN | ctrl_en
    ctrl_triad_stream = ctrl_triad_base | CTRL_STREAM_RATE | (CTRL_CLQ_SLEW_FREEZE if tier_cfg["slew_freeze"] else 0)
    tail_pairs.append((0x00, CTRL_AXIS_BCAST | ctrl_en | CTRL_STATE_LOAD | CTRL_PI_LOAD))
    tail_pairs.append((0x00, ctrl_triad_base))
    if tier2 and hasattr(client, "reg_batch_write"):
        client.reg_batch_write(tail_pairs)
    else:
        for off, val in tail_pairs:
            client.reg_write(off, val)
    # Settle ~1.5 s simulated gyro time (scales down proportionally with FTRT speedup!)
    clk_scale = (200_000_000.0 / auto_clk_hz) * (eff_turbo_div / 32.0) if tier2 else 1.0
    settle_wall_s = max(0.03, 0.25 * (fs_hil_hz / HIL_FS_HZ) * clk_scale)
    time.sleep(settle_wall_s)
    _ = client.capture_words(16 * 24)

    # 4. Pre-quantize 3-axis MM2S rate stream (signed 32-bit Q-6.42 half_cor_dt)
    cor_scale = 0.5 * (2.0 * p.angular_gain * DEG2RAD) / fs_hil_hz * float(1 << SMALL_COEFF_FRAC)
    tx_all = np.round(w_hw_dps * cor_scale).astype(np.int64).astype(np.int32).astype("<u4")  # shape (n_hw, 3)

    # Prime MM2S stream_cor_reg[0..2] with w_hw_dps[0] and settle any 0->w0 step transient
    client.reg_write(0x00, ctrl_triad_stream)
    warm_frames = max(16, min(64, int(round(0.05 * fs_hw))))
    _ = client.dma_stream(np.tile(tx_all[0], warm_frames), warm_frames * 24)

    # Use ONE contiguous zero-gap DDR4 burst whenever the full trajectory fits inside
    # MAX_CAPTURE_SAMPLES/24 (Tier 2: 10,922 Triad frames -> cap 10,000; Tier 1: 2,730 -> cap 2,500)
    max_burst_frames = 10000 if tier2 else 2500
    has_g_sens = bool(tier_cfg["sy_setpoint_frac"] != 0.0 and float(np.max(np.abs(f_hw_g - 1.0))) > 0.03)
    max_time_frames = max(32, int(round(20.0 * fs_hw * (HIL_FS_HZ / fs_hil_hz) / max(clk_scale, 0.2))))
    g_chunk = 16 if fs_hw >= 500.0 else 64
    if (not has_g_sens) and n_hw <= max_burst_frames:
        chunk_frames = n_hw
    else:
        chunk_frames = min(g_chunk if has_g_sens else max_burst_frames, max_time_frames)

    rx_frames_list = []
    hold_hw = np.zeros((n_hw, 3), dtype=int)
    for i0 in range(0, n_hw, chunk_frames):
        i1 = min(n_hw, i0 + chunk_frames)
        cnt = i1 - i0
        if has_g_sens:
            mid = (i0 + i1 - 1) // 2
            dg = float(f_hw_g[mid]) - 1.0
            if abs(dg) > 0.03:
                set_plant_g_shift_atomic(
                    client, p.f0_hz, dg * tier_cfg["g_sens_hz_per_g"],
                    split_hz=tier_cfg["split_hz"], ctrl_val=CTRL_AXIS_BCAST | ctrl_triad_stream,
                    fs_hil_hz=fs_hil_hz,
                )
        tx_chunk = tx_all[i0:i1].ravel()
        rx_raw = client.dma_stream(tx_chunk, cnt * 24)
        rx_frames_list.append(rx_raw.reshape(cnt, 3, 8))
        st_reg = client.reg_read(0xE4)
        if st_reg & 0x10:
            hold_hw[i0:i1, :] = 1

    rx_all = np.concatenate(rx_frames_list, axis=0)  # shape (n_hw, 3, 8)
    if osr > 1:
        rx_dec = rx_all.astype(np.float64).reshape(n, osr, 3, 8).mean(axis=1)
        hold_all = hold_hw.reshape(n, osr, 3).max(axis=1)
    else:
        rx_dec = rx_all
        hold_all = hold_hw

    w_out = np.zeros((n, 3), dtype=np.float64)
    clq_out = np.zeros((n, 3), dtype=np.float64)
    for ax in range(3):
        res_ax = decode_hw_frames(
            rx_dec[:, ax, :], p, decim_hz=fs_out_hz, omega_true=w_true_dps[:, ax],
            lpf_shift=lpf_shift, boxcar_log2=eff_boxcar, fs_hil_hz=fs_hil_hz,
        )
        w_out[:, ax] = res_ax.omega_ff_dps if tier_cfg["slew_freeze"] else res_ax.omega_ftr_dps
        clq_out[:, ax] = res_ax.clq_adj

    wall_s = max(time.perf_counter() - t_start, 1e-6)
    sim_dur_s = n / fs_out_hz
    meta = {
        "fs_hil_hz": fs_hil_hz,
        "fs_hw_hz": fs_hw,
        "osr": osr,
        "boxcar_log2": eff_boxcar,
        "n_hw_frames": n_hw,
        "udp_mb": round((n_hw * 24 * 4) / 1e6, 3),
        "wall_s": round(wall_s, 3),
        "ftrt_x": round(sim_dur_s / wall_s, 2),
    }
    return w_out, clq_out, hold_all, meta


def run_axis_drg_offline_model(
    tier_cfg: dict,
    axis_idx: int,
    w_true_dps: np.ndarray,
    f_norm_g: np.ndarray,
    fs_out_hz: float,
    seed_salt: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-loop 2-DOF slow-envelope DRG physics model calibrated to live XCZU1CG silicon.

    Integrates the exact sense-axis slow envelope (SX, SY) with FTR & CLQ PI loops,
    Feedforward bandwidth extension (Stage 1 v4), Schmitt CLQ slew-freeze, anisodamping
    fixed bias, 2*dW(g)*SY_SETPOINT g-sensitivity, thermal ARW, and 52-bit RRW bias walk.
    """
    p = PRESETS["drg_11khz_q100k"]
    n = len(w_true_dps)
    sub = max(20, int(round(1000.0 / fs_out_hz)))  # >= 1 kHz slow-envelope integration for PI stability
    dt = 1.0 / (fs_out_hz * sub)

    ag = p.angular_gain
    gamma_y = p.w0 / p.q_y
    k_xy = 2.0 * ag * (p.quad_equiv_dps * DEG2RAD)
    kp_ftr, ki_ftr = 240.0, 12_000.0
    kp_clq, ki_clq = 240.0, 12_000.0

    bias_dps = tier_cfg["bias_dph"][axis_idx] / 3600.0
    sy_sp = float(tier_cfg["sy_setpoint_frac"])
    g_sens_hz_per_g = float(tier_cfg["g_sens_hz_per_g"])
    slew_freeze = bool(tier_cfg["slew_freeze"])
    sx_thresh = 8000.0 / float(1 << 22)  # matches REG_SLEW_SX_THRESH=8000 in Q2.22

    rng = np.random.default_rng(0x5A550104 + seed_salt * 97 + axis_idx * 4129 + int(abs(tier_cfg["bias_dph"][axis_idx]) * 19))
    # White thermal noise per output sample & random walk per sub-step
    arw_sample_std = float(tier_cfg["arw_dps_sqrt_hz"]) * math.sqrt(fs_out_hz)
    rrw_step_std = float(tier_cfg["rrw_dps_sqrt_s"]) * math.sqrt(dt)

    # Initial steady-state lock on quadrature + zero rate
    sx = 0.0
    sy = sy_sp
    ftr_int = 2.0 * ag * (w_true_dps[0] + bias_dps) * DEG2RAD
    clq_int = -k_xy + gamma_y * sy_sp
    rrw_dps = 0.0

    w_out = np.zeros(n, dtype=np.float64)
    clq_out = np.zeros(n, dtype=np.float64)
    hold_out = np.zeros(n, dtype=int)
    sx_prev = 0.0

    for i in range(n):
        w_cmd = float(w_true_dps[i])
        dg = float(f_norm_g[i]) - 1.0
        dw_g = 2.0 * math.pi * (dg * g_sens_hz_per_g)

        hold_any = 0
        ftr_acc = 0.0
        sx_acc = 0.0
        clq_acc = 0.0
        for _ in range(sub):
            rrw_dps += float(rng.normal(0.0, rrw_step_std))
            omega_eff_rad = (w_cmd + bias_dps + rrw_dps) * DEG2RAD

            # FTR PI controller drives SX -> 0 (2*dSX/dt = 2*Ag*Omega - u_ftr - gamma_y*SX + 2*dw_g*SY)
            ftr_int += ki_ftr * sx * dt
            u_ftr = kp_ftr * sx + ftr_int

            # Schmitt CLQ slew-freeze holds CLQ integrator during high angular-acceleration transients
            in_hold = slew_freeze and (abs(sx) > sx_thresh)
            if in_hold:
                hold_any = 1
            e_sy = sy_sp - sy
            if not in_hold:
                clq_int += ki_clq * e_sy * dt
            u_clq = kp_clq * e_sy + clq_int

            # Coupled 2-DOF sense envelope ODE (exact g-sensitivity 2*dW(g)*SY leakage into SX!)
            dsx = 0.5 * (2.0 * ag * omega_eff_rad - u_ftr - gamma_y * sx + 2.0 * dw_g * sy)
            dsy = 0.5 * (k_xy + u_clq - gamma_y * sy - 2.0 * dw_g * sx)
            sx += dsx * dt
            sy += dsy * dt

            ftr_acc += u_ftr
            sx_acc += sx
            clq_acc += u_clq

        ftr_avg = ftr_acc / sub
        sx_avg = sx_acc / sub
        clq_avg = clq_acc / sub
        dsx_dt = (sx_avg - sx_prev) * fs_out_hz
        sx_prev = sx_avg

        # Decode rate: Stage 1 v4 uses Feedforward bandwidth extension; Consumer/Uncal use raw FTR
        if slew_freeze:
            omega_dec = (ftr_avg + gamma_y * sx_avg + 2.0 * dsx_dt) / (2.0 * ag) / DEG2RAD
        else:
            omega_dec = (ftr_avg / (2.0 * ag)) / DEG2RAD

        w_out[i] = omega_dec + float(rng.normal(0.0, arw_sample_std))
        clq_out[i] = clq_avg
        hold_out[i] = hold_any

    return w_out, clq_out, hold_out


def write_euroc_csv(path: Path, truth: dict, w_meas_rads: np.ndarray, f_meas: np.ndarray, clq_peak: np.ndarray, slew_hold: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow([
            "timestamp_ns",
            "w_x_rads", "w_y_rads", "w_z_rads",
            "a_x_mps2", "a_y_mps2", "a_z_mps2",
            "w_true_x_rads", "w_true_y_rads", "w_true_z_rads",
            "clq_peak", "slew_hold",
        ])
        t = truth["t"]
        wt = truth["w_b"]
        for i in range(len(t)):
            wr.writerow([
                int(round(t[i] * 1e9)),
                f"{w_meas_rads[i,0]:.8f}", f"{w_meas_rads[i,1]:.8f}", f"{w_meas_rads[i,2]:.8f}",
                f"{f_meas[i,0]:.6f}", f"{f_meas[i,1]:.6f}", f"{f_meas[i,2]:.6f}",
                f"{wt[i,0]:.8f}", f"{wt[i,1]:.8f}", f"{wt[i,2]:.8f}",
                f"{clq_peak[i]:.5f}", int(slew_hold[i]),
            ])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.168.1.10")
    ap.add_argument("--turbo-div", type=int, default=None, help="Turbo TICK_DIV (auto: 32 on 200 MHz Triad, 58 on 100 MHz legacy)")
    ap.add_argument("--no-triad", action="store_true", help="Force legacy single-axis mode even on 3-axis Triad bitstream")
    ap.add_argument("--offline-model", action="store_true", help="Use silicon-calibrated closed-loop DRG model when ZUBoard 1CG is offline")
    ap.add_argument("--only", default="all", help="Comma-separated subset of trajectories: walk,auto,st_vib,st_quiet (default: all)")
    ap.add_argument("--tiers", default="all", help="Comma-separated subset of tiers: consumer_mems,tactical_uncal_130,stage1_v4_selfcal")
    ap.add_argument("--fs-hw-min", type=float, default=800.0, help="Minimum hardware Triad readout rate (Hz); use 100 with --boxcar-log2 13 for ~8-10x lower UDP")
    ap.add_argument("--boxcar-log2", type=int, default=0, help="Zero-DSP REG_DECIM[23:20] pre-decimation boxcar log2(N) (e.g. 13 for N=8192 @ 100 Hz)")
    ap.add_argument("--fs-hil-hz", type=float, default=250_000.0, help="Simulated PL physics tick rate (Hz): 1000000=10.9x, 500000=21.8x, 250000=43.6x, 200000=54.5x, 125000=87.3x RT")
    args = ap.parse_args()

    out_dir = Path(__file__).resolve().parent.parent / "studies" / "hil_datasets"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
    else:
        manifest = {"fpga_version": "0x5A550104", "turbo_div": args.turbo_div or 32, "datasets": {}}

    # Backfill source tag on any pre-existing live silicon captures
    for ds_k, ds_v in manifest.get("datasets", {}).items():
        ds_v.setdefault("source", "live_xczu1cg")

    client: ZUBoardClient | None = None
    use_triad = False
    turbo_div = args.turbo_div if args.turbo_div is not None else 58
    if not args.offline_model:
        client = ZUBoardClient(host=args.host, port=5000, timeout=15.0, mock=False)
        ver = client.reg_read(0xEC)
        st = client.reg_read(0xE4)
        n_cores = (st >> 8) & 0xFF
        use_triad = (n_cores == 3) and (not args.no_triad)
        if args.turbo_div is None:
            turbo_div = 32 if use_triad else 58
        mode_str = f"3-Axis Triad MM2S+S2MM @ 200 MHz (TICK_DIV={turbo_div})" if use_triad else f"Single-Axis (TICK_DIV={turbo_div})"
        print(f"Connected to LIVE ZUBoard 1CG: VERSION = 0x{ver:08X} | {mode_str}")
        assert ver == 0x5A550104, f"Expected Stage 1 v4 (0x5A550104), got 0x{ver:08X}"
        manifest["fpga_version"] = f"0x{ver:08X}"
        manifest["turbo_div"] = turbo_div
        manifest["triad_mode"] = use_triad
    else:
        print("Running in OFFLINE SILICON-CALIBRATED DRG MODEL mode (preserving existing live silicon CSVs unless selected)")

    all_builders = {
        "walk": lambda: build_pedestrian_loop_truth(duration_s=50.0, fs_hz=100.0),
        "auto": lambda: build_automotive_truth(duration_s=900.0, fs_hz=20.0),
        "flight737": lambda: build_737_lax_sfo_truth(duration_s=2880.0, fs_hz=5.0),
        "bqm": lambda: build_bqm_missile_truth(duration_s=570.0, fs_hz=20.0),
        "st_vib": lambda: build_startracker_truth(mode="vib", duration_s=2.0, fs_hz=1000.0),
        "st_quiet": lambda: build_startracker_truth(mode="quiet", duration_s=2.0, fs_hz=1000.0),
        "st_airplane": lambda: build_startracker_truth(mode="airplane", duration_s=2.0, fs_hz=1000.0),
        "st_heli": lambda: build_startracker_truth(mode="heli", duration_s=2.0, fs_hz=1000.0),
        "adev_soak": lambda: {**build_startracker_truth(mode="quiet", duration_s=600.0, fs_hz=20.0), "name": "adev_soak"},
    }
    seed_salts = {"walk": 7, "auto": 20, "flight737": 73, "bqm": 167, "st_vib": 33, "st_quiet": 46, "st_airplane": 59, "st_heli": 83, "adev_soak": 91}
    default_missions = ["walk", "auto", "flight737", "bqm", "st_vib", "st_quiet", "st_airplane", "st_heli"]
    wanted = default_missions if args.only == "all" else [x.strip() for x in args.only.split(",") if x.strip()]

    for tr_key in wanted:
        tr = all_builders[tr_key]()
        name = tr["name"]
        fs_hz = tr["fs_hz"]
        save_dict = {k: v for k, v in tr.items() if isinstance(v, np.ndarray)}
        np.savez_compressed(out_dir / f"{name}_truth.npz", **save_dict)

        f_norm_g = tr["f_g_shock"] if "f_g_shock" in tr else (np.linalg.norm(tr["f_b"], axis=1) / G0)
        w_true_dps = tr["w_b"] / DEG2RAD
        source_tag = "calibrated_drg_model" if args.offline_model else "live_xczu1cg"
        manifest["datasets"].setdefault(name, {
            "fs_hz": fs_hz,
            "samples": len(tr["t"]),
            "source": source_tag,
            "tiers": {},
        })
        manifest["datasets"][name]["fs_hz"] = fs_hz
        manifest["datasets"][name]["samples"] = len(tr["t"])
        manifest["datasets"][name]["source"] = source_tag

        wanted_tiers = list(TIERS.keys()) if args.tiers == "all" else [x.strip() for x in args.tiers.split(",") if x.strip()]
        for tier_key in wanted_tiers:
            tier_cfg = TIERS[tier_key]
            t0 = time.time()
            w_meas_dps = np.zeros_like(w_true_dps)
            clq_all = np.zeros((len(tr["t"]), 3))
            hold_all = np.zeros((len(tr["t"]), 3), dtype=int)

            hw_meta: dict = {}
            if (not args.offline_model) and use_triad:
                assert client is not None
                w_meas_dps, clq_all, hold_all, hw_meta = run_triad_on_fpga(
                    client, tier_cfg, w_true_dps, f_norm_g, fs_hz,
                    turbo_div=turbo_div,
                    fs_hw_min=args.fs_hw_min,
                    boxcar_log2=args.boxcar_log2,
                    fs_hil_hz=args.fs_hil_hz,
                )
            else:
                for ax in range(3):
                    if args.offline_model:
                        wo, co, ho = run_axis_drg_offline_model(
                            tier_cfg, ax, w_true_dps[:, ax], f_norm_g, fs_hz, seed_salt=seed_salts.get(tr_key, 99)
                        )
                    else:
                        assert client is not None
                        wo, co, ho = run_axis_on_fpga(client, tier_cfg, ax, w_true_dps[:, ax], f_norm_g, fs_hz, turbo_div)
                    w_meas_dps[:, ax] = wo
                    clq_all[:, ax] = co
                    hold_all[:, ax] = ho

            accel_seed = int(hashlib.sha256(f"{name}:{tier_key}".encode("utf-8")).hexdigest()[:8], 16) % (2**31)
            rng = np.random.default_rng(accel_seed)
            f_meas = tr["f_b"] + np.array(tier_cfg["accel_bias_mps2"]) + rng.normal(0.0, tier_cfg["accel_noise_mps2"], tr["f_b"].shape)

            csv_path = out_dir / f"{name}_{tier_key}.csv"
            write_euroc_csv(
                csv_path, tr, w_meas_dps * DEG2RAD, f_meas,
                np.max(np.abs(clq_all), axis=1), np.max(hold_all, axis=1),
            )
            dt_wall = time.time() - t0
            rms_err_dps = float(np.sqrt(np.mean((w_meas_dps - w_true_dps) ** 2)))
            tag = "DRG MODEL" if args.offline_model else "LIVE SILICON"
            hw_str = f" | hw={hw_meta['fs_hw_hz']:.0f}Hz box={hw_meta['boxcar_log2']} UDP={hw_meta['udp_mb']:.2f}MB" if hw_meta else ""
            print(f"  [{tag:12s}] {csv_path.name:36s} | {len(tr['t']):4d}x3 samples | RMS err={rms_err_dps:.4f} dps | {dt_wall:.2f}s wall{hw_str}")
            tier_entry = {
                "csv": csv_path.name,
                "rms_err_dps": round(rms_err_dps, 5),
                "wall_s": round(dt_wall, 2),
                "slew_hold_pct": round(100.0 * float(np.mean(np.max(hold_all, axis=1))), 2),
            }
            if hw_meta:
                tier_entry.update(hw_meta)
            manifest["datasets"][name]["tiers"][tier_key] = tier_entry

    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"\nDatasets updated ({', '.join(wanted)}) -> {out_dir}")


if __name__ == "__main__":
    main()
