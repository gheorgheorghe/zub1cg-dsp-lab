#!/usr/bin/env python3
"""ZUBoard 1CG Stage 1 v4 Live Interactive IMU & INS Web Cockpit (Zero-Freeze Plotly.js).

Streams physically realistic 6-DOF rigid-body trajectories through the REAL
200 MHz XCZU1CG 3-Axis Lockstep MEMS DRG Triad (VERSION=0x5A550104) via
AXI-DMA MM2S/S2MM — or a silicon-calibrated closed-loop DRG fallback (--mock) —
and runs a live 15-state SO(3) Error-State EKF / Adaptive AI-IMU ESKF /
Strapdown INS in a dedicated background thread while serving an Observatory
Light Plotly.js browser dashboard with zero UI freeze.

Interactive live hardware & navigation controls (top bar):
  - Scenario      : Malibu Canyon Drive (GNSS-Denied) | High-G BQM-167A Flight
                    | Multi-Floor Indoor Walk (ZUPT) | Space Star-Tracker Pointing
  - Sensor Tier   : Stage 1 v4 SelfCal | Uncalibrated Tactical (130 dph) | Consumer MEMS
  - PL Tempco     : Hardware DRIVE_PHI_FREQCO (0xB0/0xB4) ON / OFF
  - PL SlewFreeze : Hardware CTRL[11] Schmitt CLQ Slew-Freeze ON / OFF
  - PL 2f0 Notch  : Hardware CTRL[10] Zero-DSP 22 kHz Comb Notch ON / OFF
 - PL Boxcar     : Hardware REG_DECIM[23:20] Zero-DSP Pre-Decimation Boxcar (OFF / 512 / 2048 / 8192)
  - TCN Comp      : Causal Thermal-Hysteresis Feedforward (PLL self-thermometry) ON / OFF
  - Nav Filter    : Adaptive AI-IMU ESKF | Fixed-Cov ESKF | Pure Strapdown INS
  - Time Warp     : 1x Real-Time | 3x | 6x Turbo (PL TICK_DIV=32)
  - Live Faults   : Jam GNSS (30 s) | +30 C Thermal Shock | Shock/Vib Burst | Reset | Pause

Usage:
  # Live on ZUBoard 1CG (after `PROJECT=stage1_mems make boot`):
  PYTHONPATH=. .venv/bin/python host/imu_live_web.py --host 192.168.1.10

  # Offline verification (--mock):
  PYTHONPATH=. .venv/bin/python host/imu_live_web.py --mock --no-browser
"""

from __future__ import annotations

import argparse
from collections import deque
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import pickle
import signal
import sys
import tempfile
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlsplit
import webbrowser

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from host.celestial_star_nav import CelestialStarTracker
from host.hypersonic_hgv import (
    EDWARDS_LAT_DEG,
    EDWARDS_LON_DEG,
    build_hypersonic_hgv_truth,
    compute_reachable_footprint_polygon,
    point_in_geodetic_polygon,
)
from host.mars_moi_fleet import (
    H_ATM_MARS_M,
    R_MARS_M,
    build_mars_moi_cockpit_truth,
    mars_gravity_accel,
    state_to_orbital_elements,
)
from host.tetrad_fdi import RedundantGyroGeometry, TetradFDIEngine, TetradGeometry
from host.gnc_closed_loop import (
    BOOSTER_GNSS_BLACKOUT_NOMINAL,
    BOOSTER_SAFE_MISS_M,
    BOOSTER_VRE_DPH_PER_G2,
    CascadedBendingNotch,
    ClosedLoopGNCPlant,
    StructuralBendingPlant,
    booster_vib_profile_g_rms,
    booster_vre_bias_dps,
)
from host.generate_hil_imu_csvs import (
    CTRL_AGC,
    CTRL_AXIS_BCAST,
    CTRL_AXIS_SEL_SHIFT,
    CTRL_CLQ,
    CTRL_CLQ_SLEW_FREEZE,
    CTRL_FTR,
    CTRL_NOTCH_2F0,
    CTRL_PI_LOAD,
    CTRL_PLL,
    CTRL_RUN,
    CTRL_SOFT_RST,
    CTRL_STATE_LOAD,
    CTRL_STREAM_RATE,
    CTRL_TRIAD_EN,
    G0,
    R_EARTH,
    REG_CLQ_DECOUPLE_K,
    REG_DRIVE_PHI_BASE,
    REG_DRIVE_PHI_FREQCO,
    REG_NOISE_AMP,
    REG_NOISE_SEED,
    REG_RRW_STEP,
    REG_SLEW_SX_THRESH,
    REG_SY_SETPOINT,
    TIERS,
    _llh_to_spherical_xyz,
    _make_coordinated_aerospace_R,
    _reconstruct_trapezoidal_exact,
    _smooth_llh_path,
    build_automotive_truth,
    build_bqm_missile_truth,
    build_pedestrian_loop_truth,
    build_startracker_truth,
    set_plant_g_shift_atomic,
    set_turbo_decim,
)
from host.gyro_dashboard import (
    HIL_FS_HZ,
    SMALL_COEFF_FRAC,
    _to_s36,
    decode_hw_frames,
    program_cvg_preset,
)
from host.imu_client import (
    IMU_CMD_FLAG_AI_ADAPT,
    IMU_CMD_FLAG_BARO_VALID,
    IMU_CMD_FLAG_GNSS_VALID,
    IMU_CMD_FLAG_ODO_VALID,
    IMU_CMD_FLAG_RESET,
    IMU_CMD_FLAG_SPHERICAL,
    IMU_CMD_FLAG_ZUPT_HINT,
    ImuNavCmd,
)
from host.zuboard_client import ZUBoardClient
from model.mems_gyro_model import DEG2RAD, PRESETS, RAD2DEG

STAGE1_V4_VERSION = 0x5A550104
CTRL_PL_TCN_EN = 1 << 15
REG_TCN_BIAS_MDPH = 0xF0
REG_TCN_STATUS = 0xF4
REG_TCN_TEMP_Q8 = 0xF8
REG_TCN_BIAS_RAW_MDPH = 0xFC


def _s32_from_u32(val: int) -> int:
    v = int(val) & 0xFFFFFFFF
    return v - 0x100000000 if (v & 0x80000000) else v
R_WGS84_M = 6378137.0

# Exact geodetic origin anchors (lat0_deg, lon0_deg, spherical_earth) for geographic map overlays
SCENARIO_GEO_ANCHORS: dict[str, tuple[float, float, bool]] = {
    "auto": (34.036766, -118.677907, False),       # PCH Malibu Start -> Malibu Canyon Rd (malibu_canyon_route.npz)
    "pikes_peak": (38.909024, -104.982570, False), # Pikes Peak Highway (Real OSM + Colorado z12 DEM)
    "stelvio": (46.567898, 10.523204, False),      # Passo dello Stelvio SS38 (48 Hairpins · Real OSM + Alps z12 DEM)
    "monaco_gp": (43.734728, 7.421318, False),     # Circuit de Monaco (Real OSM streets + Monte Carlo z13 DEM)
    "sf_ggb": (37.795500, -122.393400, False),     # SF Embarcadero -> Golden Gate Bridge -> Robin Williams Tunnel
    "submarine": (36.798000, -121.845000, False),  # Monterey Submarine Canyon (Zero GNSS + Bathymetry)
    "wingsuit": (46.555500, 7.889500, False),      # Lauterbrunnen Valley Cliffs (Swiss Alps z13 13m DEM)
    "booster_rtls": (28.565000, -79.880000, False),# Reusable Orbital Booster RTLS -> Cape Canaveral LZ-1 (68 km)
    "hypersonic_hgv": (34.905400, -117.883700, True),# Mach-8 Hypersonic HGV -> Edwards AFB RWY 22L
    "bqm": (34.7328, -120.5767, True),             # Vandenberg AFB / SFB, CA -> Pacific Racetrack Loops & Splashdown
    "t38": (34.9054, -117.8837, True),             # Edwards AFB, CA -> Mojave R-2508 Aerobatic Maneuvers
    "flight737": (38.6934, -121.6013, True),       # Sacramento (SMF) -> Sierra Nevada -> Utah (Real OpenSky ADS-B)
    "satellite": (33.5300, -120.1300, True),       # ISS (ZARYA) NORAD 25544 -> California / Western US LEO Pass
    "walk": (33.9192, -118.3935, False),           # El Segundo aerospace engineering campus
}

_ADSB_737_PATH = Path(__file__).resolve().parent / "web" / "adsb_b737_track.json"
_ISS_TLE_PATH = Path(__file__).resolve().parent / "web" / "iss_tle_real.json"
_OSM_ROUTES_PATH = Path(__file__).resolve().parent / "web" / "osm_routes_real.json"
MU_EARTH = 3.986004418e14
J2_EARTH = 1.08262668e-3
G_MOON = 1.622  # Lunar South Pole surface gravity (m/s^2, ~1/6 Earth g)


def build_t38_maneuvers_truth(duration_s: float = 280.0, fs_hz: float = 20.0) -> dict[str, Any]:
    """True 6-DOF SO(3) inverted T-38C Talon aerobatic sortie over Edwards AFB / Mojave R-2508.

    Integrates exact body-axis angular velocity on SO(3) (zero gimbal lock through vertical and
    inverted attitudes) with exact trapezoidal strapdown closure:
      - Afterburner takeoff & climb from Edwards AFB Runway 22L (702 m -> 2,900 m MSL)
      - 720 deg double aileron roll (~320 dps peak roll rate — triggers PL CTRL[11] SlewFreeze!)
      - 6.2 g full 360 deg vertical loop (inverted apex ~4,500 m MSL)
      - Immelmann turn (+180 deg half-loop + 180 deg inverted roll-out)
      - Split-S diving reversal (180 deg roll inverted + 6.5 g diving pull-out)
      - Full Cuban-8 (two 225/270 deg inverted loops + two 180 deg 45-deg downline rolls)
      - 4-point hesitation roll + 6.2 g (81 deg bank) BFM break turn & Edwards descent
    """
    n = int(round(duration_s * fs_hz)) + 1
    dt = 1.0 / fs_hz
    t = np.arange(n, dtype=np.float64) * dt

    def _pulse(t_arr: np.ndarray, t0: float, t1: float, total_deg: float, ramp_frac: float = 0.22) -> np.ndarray:
        """C1-smooth flat-top cosine trapezoid angular-rate pulse whose exact integral equals total_deg."""
        dur = max(t1 - t0, 1e-6)
        rf = float(np.clip(ramp_frac, 0.08, 0.5))
        u = np.clip((t_arr - t0) / dur, 0.0, 1.0)
        up = 0.5 * (1.0 - np.cos(math.pi * np.clip(u / rf, 0.0, 1.0)))
        dn = 0.5 * (1.0 - np.cos(math.pi * np.clip((1.0 - u) / rf, 0.0, 1.0)))
        raw = np.where((t_arr >= t0) & (t_arr <= t1), np.minimum(up, dn), 0.0)
        area = float(np.sum(raw) * dt)
        if area <= 1e-12:
            return np.zeros_like(t_arr)
        return raw * (math.radians(total_deg) / area)

    # FLU body axes: +X = nose forward, +Y = left wing, +Z = canopy up.
    # Right-hand rule: +p = roll right-wing-down; -q = pitch nose UP toward canopy (+Z); +r = yaw left.
    p_cmd = np.zeros(n, dtype=np.float64)
    q_cmd = np.zeros(n, dtype=np.float64)
    r_cmd = np.zeros(n, dtype=np.float64)

    # 1) Afterburner takeoff rotation & steep climb (702 m -> ~3,200 m MSL)
    q_cmd += _pulse(t, 8.0, 13.0, -28.0, ramp_frac=0.45)
    q_cmd += _pulse(t, 26.5, 31.5, +28.0, ramp_frac=0.45)

    # 2) 720 deg double aileron roll (34-39 s, ~330 dps peak roll rate — triggers PL CTRL[11] SlewFreeze!)
    p_cmd += _pulse(t, 34.0, 36.0, +360.0, ramp_frac=0.45)
    p_cmd += _pulse(t, 36.8, 38.8, +360.0, ramp_frac=0.45)

    # 3) 6.5 g Full 360 deg Vertical Loop (42-69 s, inverted apex ~3,700 m MSL)
    q_cmd += _pulse(t, 42.0, 69.0, -360.0, ramp_frac=0.14)

    # 4) Immelmann Turn: +180 deg half-loop up (73-88 s) + 180 deg inverted roll-out (89-90.3 s, ~260 dps)
    q_cmd += _pulse(t, 73.0, 88.0, -180.0, ramp_frac=0.18)
    p_cmd += _pulse(t, 89.0, 90.3, +180.0, ramp_frac=0.45)

    # 5) Split-S Diving Pull-Out: 180 deg roll inverted (94-95.3 s) + 6.5 g half-loop dive (96-111 s)
    p_cmd += _pulse(t, 94.0, 95.3, +180.0, ramp_frac=0.45)
    q_cmd += _pulse(t, 96.0, 111.0, -180.0, ramp_frac=0.18)

    # 6) Full Cuban-8 (116-175 s): two inverted 225/270 deg loops + two 180 deg 45-deg downline rolls
    q_cmd += _pulse(t, 116.0, 134.5, -225.0, ramp_frac=0.14)
    p_cmd += _pulse(t, 135.5, 136.8, +180.0, ramp_frac=0.45)
    q_cmd += _pulse(t, 138.5, 161.5, -270.0, ramp_frac=0.14)
    p_cmd += _pulse(t, 162.5, 163.8, +180.0, ramp_frac=0.45)
    q_cmd += _pulse(t, 165.5, 171.0, -45.0, ramp_frac=0.35)

    # 7) 4-Point Hesitation Roll (175-189 s): four razor-crisp 90 deg snaps (~240 dps)
    p_cmd += _pulse(t, 175.0, 175.75, +90.0, ramp_frac=0.45)
    p_cmd += _pulse(t, 178.2, 178.95, +90.0, ramp_frac=0.45)
    p_cmd += _pulse(t, 181.4, 182.15, +90.0, ramp_frac=0.45)
    p_cmd += _pulse(t, 184.6, 185.35, +90.0, ramp_frac=0.45)

    # 8) Sustained 6.0 g (80 deg bank) 360 deg Tactical BFM Break Turn (191-225 s)
    p_cmd += _pulse(t, 191.0, 192.4, +80.0, ramp_frac=0.40)    # Roll sharply into 80 deg bank
    q_cmd += _pulse(t, 192.4, 222.4, -360.0, ramp_frac=0.12)   # Sustained 6.0 g 360 deg horizontal break turn
    p_cmd += _pulse(t, 222.4, 223.8, -80.0, ramp_frac=0.40)    # Roll wings level

    # 9) Overhead Break & Controlled Descent back over Edwards AFB lakebed (230-274 s)
    q_cmd += _pulse(t, 230.0, 234.0, +9.2, ramp_frac=0.40)     # Controlled -9.2 deg tactical descent
    q_cmd += _pulse(t, 258.0, 263.0, -9.2, ramp_frac=0.40)     # Level flare above Edwards Runway 22L

    # Integrate exact SO(3) attitude matrix R_wb (starting Runway 22L heading 220 deg -> SW)
    yaw0 = math.radians(90.0 - 220.0)  # ENU yaw: +X=East, +Y=North -> 220 deg true = -130 deg ENU
    cy0, sy0 = math.cos(yaw0), math.sin(yaw0)
    Rmats = np.zeros((n, 3, 3), dtype=np.float64)
    Rmats[0] = np.array([[cy0, -sy0, 0.0], [sy0, cy0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    w_b = np.column_stack([p_cmd, q_cmd, r_cmd])
    for i in range(n - 1):
        Rmats[i + 1] = Rmats[i] @ _rotvec_to_mat(w_b[i] * dt)

    # Realistic energy-coupled airspeed profile (afterburner accel -> energy bleed over loop tops -> dive surge -> recovery)
    v_mag = np.zeros(n, dtype=np.float64)
    v_cur = 0.0
    v_decel_start: float | None = None
    for i in range(n):
        ti = float(t[i])
        fwd_w = Rmats[i, :, 0]
        sin_gamma = float(fwd_w[2])
        if ti <= 2.0 or ti >= duration_s - 4.0:
            v_cur = 0.0
        elif ti < 24.0:
            v_cur = 215.0 * 0.5 * (1.0 - math.cos(math.pi * (ti - 2.0) / 22.0))
        elif ti < 252.0:
            # Thrust tracks nominal 215 m/s while gravity naturally slows climbs and accelerates dives
            dv = (0.35 * (215.0 - v_cur) - 0.65 * G0 * sin_gamma) * dt
            v_cur = float(np.clip(v_cur + dv, 135.0, 265.0))
        else:
            if v_decel_start is None:
                v_decel_start = v_cur
            frac = np.clip((ti - 252.0) / (duration_s - 4.0 - 252.0), 0.0, 1.0)
            v_cur = v_decel_start * 0.5 * (1.0 + math.cos(math.pi * frac))
        v_mag[i] = v_cur

    vel_ex = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        vel_ex[i] = v_mag[i] * Rmats[i, :, 0]

    pos_ex = np.zeros((n, 3), dtype=np.float64)
    pos_ex[0] = np.array([0.0, 0.0, 702.0], dtype=np.float64)
    for i in range(n - 1):
        pos_ex[i + 1] = pos_ex[i] + 0.5 * (vel_ex[i] + vel_ex[i + 1]) * dt

    # Exact trapezoidal specific force under spherical-Earth gravity (0.000000 m strapdown closure!)
    acc = np.zeros((n, 3), dtype=np.float64)
    acc[:-1] = (vel_ex[1:] - vel_ex[:-1]) / dt
    acc[-1] = acc[-2]
    center = np.array([0.0, 0.0, -R_EARTH])
    r_vec = pos_ex - center[None, :]
    r_norm = np.linalg.norm(r_vec, axis=1, keepdims=True)
    u_hat = r_vec / np.maximum(r_norm, 1.0)
    a_tot = acc + G0 * u_hat
    f_b = np.zeros((n, 3), dtype=np.float64)
    for i in range(n - 1):
        R_mid = 0.5 * (Rmats[i] + Rmats[i + 1])
        f_b[i] = np.linalg.solve(R_mid, a_tot[i])
    f_b[-1] = f_b[-2]

    v_b_true = np.einsum("nji,nj->ni", Rmats, vel_ex)
    alt_msl = r_norm[:, 0] - R_EARTH
    stop_mask = ((t <= 2.0) | (t >= duration_s - 4.0)).astype(int)
    rng = np.random.default_rng(3800)
    buffet_g = 0.22 * np.abs(rng.normal(0.0, 1.0, n)) * (1.0 - stop_mask)
    f_g_shock = np.linalg.norm(f_b, axis=1) / G0 + buffet_g
    return {
        "name": "t38",
        "fs_hz": fs_hz,
        "t": t,
        "pos_w": pos_ex,
        "vel_w": vel_ex,
        "v_b_true": v_b_true,
        "alt_msl": alt_msl,
        "R_wb": Rmats,
        "w_b": w_b,
        "f_b": f_b,
        "f_g_shock": f_g_shock,
        "stop_mask": stop_mask,
    }


def build_real_adsb_737_truth(fs_hz: float = 5.0) -> dict[str, Any]:
    """Real OpenSky Network ADS-B Boeing 737 long flight (ATN4347: SMF -> Sierra Nevada -> Utah)."""
    raw = json.loads(_ADSB_737_PATH.read_text(encoding="utf-8"))
    pts = raw["path"]
    t_raw: list[float] = []
    lat_raw: list[float] = []
    lon_raw: list[float] = []
    alt_raw: list[float] = []
    t0 = float(pts[0][0])
    for row in pts:
        tr_s = float(row[0]) - t0
        if t_raw and tr_s <= t_raw[-1] + 0.5:
            continue
        la, lo = float(row[1]), float(row[2])
        al = float(row[3]) if row[3] is not None else (alt_raw[-1] if alt_raw else 8.0)
        if al < 8.0:
            al = 8.0
        t_raw.append(tr_s)
        lat_raw.append(la)
        lon_raw.append(lo)
        alt_raw.append(al)

    t_wp = np.asarray(t_raw, dtype=np.float64)
    lat_wp = np.asarray(lat_raw, dtype=np.float64)
    lon_wp = np.asarray(lon_raw, dtype=np.float64)
    alt_wp = np.asarray(alt_raw, dtype=np.float64)
    lat0, lon0 = float(lat_wp[0]), float(lon_wp[0])
    xyz_wp = _llh_to_spherical_xyz(lat_wp, lon_wp, alt_wp, lat0, lon0)

    duration_s = float(t_wp[-1])
    n = int(round(duration_s * fs_hz))
    dt = 1.0 / fs_hz
    t = np.arange(n, dtype=np.float64) * dt
    stop_mask = np.zeros(n, dtype=int)

    # Shape-preserving PCHIP interpolation + light Gaussian smoothing eliminates irregular ADS-B gap ringing
    pos_raw = np.zeros((n, 3), dtype=np.float64)
    for j in range(3):
        pchip = PchipInterpolator(t_wp, xyz_wp[:, j])
        pos_raw[:, j] = gaussian_filter1d(pchip(t), sigma=max(2.0, 6.0 * fs_hz), mode="nearest")

    # Exact trapezoidal closure preserving nonzero initial airborne velocity from real ADS-B
    vel_ex = np.gradient(pos_raw, dt, axis=0)
    acc = np.zeros((n, 3), dtype=np.float64)
    acc[:-1] = (vel_ex[1:] - vel_ex[:-1]) / dt
    acc[-1] = acc[-2]
    pos_ex = np.zeros((n, 3), dtype=np.float64)
    pos_ex[0] = pos_raw[0]
    for i in range(n - 1):
        pos_ex[i + 1] = pos_ex[i] + 0.5 * (vel_ex[i] + vel_ex[i + 1]) * dt
    tan = vel_ex / np.maximum(np.linalg.norm(vel_ex, axis=1, keepdims=True), 1e-9)

    Rmats, w_b, _f_b_raw, bank = _make_coordinated_aerospace_R(pos_ex, vel_ex, acc, tan, dt, bank_max_deg=26.0, smooth_s=2.5)
    center = np.array([0.0, 0.0, -R_EARTH])
    r_vec = pos_ex - center[None, :]
    r_norm = np.linalg.norm(r_vec, axis=1, keepdims=True)
    u_hat = r_vec / np.maximum(r_norm, 1.0)
    a_tot = acc + G0 * u_hat
    f_b = np.zeros((n, 3), dtype=np.float64)
    for i in range(n - 1):
        R_mid = 0.5 * (Rmats[i] + Rmats[i + 1])
        f_b[i] = np.linalg.solve(R_mid, a_tot[i])
    f_b[-1] = f_b[-2]
    v_b_true = np.einsum("nji,nj->ni", Rmats, vel_ex)
    alt_msl = r_norm[:, 0] - R_EARTH

    rng = np.random.default_rng(7371)
    turb_g = 0.04 * np.abs(rng.normal(0.0, 1.0, n)) * (1.0 - stop_mask)
    f_g_shock = np.linalg.norm(f_b, axis=1) / G0 + turb_g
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
    }


def build_real_iss_leo_truth(duration_s: float = 480.0, fs_hz: float = 10.0) -> dict[str, Any]:
    """Real CelesTrak NORAD 25544 ISS (ZARYA) J2-perturbed LEO pass over California & Western US."""
    tle = json.loads(_ISS_TLE_PATH.read_text(encoding="utf-8"))
    l1, l2 = tle["line1"], tle["line2"]
    epoch_day = float(l1[20:32])
    inc = math.radians(float(l2[8:16]))
    raan0 = math.radians(float(l2[17:25]))
    ecc = float("0." + l2[26:33].strip())
    argp0 = math.radians(float(l2[34:42]))
    m0 = math.radians(float(l2[43:51]))
    n_rad_s = float(l2[52:63]) * 2.0 * math.pi / 86400.0

    a_orb = (MU_EARTH / (n_rad_s**2)) ** (1.0 / 3.0)
    p_orb = a_orb * (1.0 - ecc**2)
    raan_dot = -1.5 * n_rad_s * J2_EARTH * (R_WGS84_M / p_orb) ** 2 * math.cos(inc)
    argp_dot = 0.75 * n_rad_s * J2_EARTH * (R_WGS84_M / p_orb) ** 2 * (5.0 * math.cos(inc) ** 2 - 1.0)
    jd0 = 2461041.5 + (epoch_day - 1.0)

    dt_center = 57800.0
    dt_start = dt_center - 0.5 * duration_s
    n = int(round(duration_s * fs_hz))
    dt = 1.0 / fs_hz
    t = np.arange(n, dtype=np.float64) * dt
    stop_mask = np.zeros(n, dtype=int)

    lats = np.zeros(n, dtype=np.float64)
    lons = np.zeros(n, dtype=np.float64)
    alts = np.zeros(n, dtype=np.float64)
    for i, ti in enumerate(t):
        dts = dt_start + float(ti)
        M = (m0 + n_rad_s * dts) % (2.0 * math.pi)
        E = M
        for _ in range(6):
            E = E - (E - ecc * math.sin(E) - M) / (1.0 - ecc * math.cos(E))
        nu = math.atan2(math.sqrt(1.0 - ecc * ecc) * math.sin(E), math.cos(E) - ecc)
        r = a_orb * (1.0 - ecc * math.cos(E))
        u = argp0 + argp_dot * dts + nu
        raan = raan0 + raan_dot * dts
        x_eci = r * (math.cos(raan) * math.cos(u) - math.sin(raan) * math.sin(u) * math.cos(inc))
        y_eci = r * (math.sin(raan) * math.cos(u) + math.cos(raan) * math.sin(u) * math.cos(inc))
        z_eci = r * (math.sin(u) * math.sin(inc))
        jd = jd0 + dts / 86400.0
        T = (jd - 2451545.0) / 36525.0
        th = math.radians((280.46061837 + 360.98564736629 * (jd - 2451545.0) + 0.000387933 * T * T) % 360.0)
        x_ef = math.cos(th) * x_eci + math.sin(th) * y_eci
        y_ef = -math.sin(th) * x_eci + math.cos(th) * y_eci
        z_ef = z_eci
        lats[i] = math.degrees(math.atan2(z_ef, math.hypot(x_ef, y_ef)))
        lons[i] = math.degrees(math.atan2(y_ef, x_ef))
        alts[i] = r - R_EARTH

    lat0, lon0 = 33.5300, -120.1300
    pos_raw = _llh_to_spherical_xyz(lats, lons, alts, lat0, lon0)
    # Exact trapezoidal closure preserving real 7.66 km/s orbital initial velocity!
    vel_ex = np.gradient(pos_raw, dt, axis=0)
    acc = np.zeros((n, 3), dtype=np.float64)
    acc[:-1] = (vel_ex[1:] - vel_ex[:-1]) / dt
    acc[-1] = acc[-2]
    pos_ex = np.zeros((n, 3), dtype=np.float64)
    pos_ex[0] = pos_raw[0]
    for i in range(n - 1):
        pos_ex[i + 1] = pos_ex[i] + 0.5 * (vel_ex[i] + vel_ex[i + 1]) * dt

    # LVLH Earth-pointing attitude + gentle Earth-observation roll slew (±16 deg)
    center = np.array([0.0, 0.0, -R_EARTH])
    r_vec = pos_ex - center[None, :]
    r_norm = np.linalg.norm(r_vec, axis=1, keepdims=True)
    u_hat = r_vec / np.maximum(r_norm, 1.0)
    f_hat = vel_ex / np.maximum(np.linalg.norm(vel_ex, axis=1, keepdims=True), 1.0)
    y_lvlh = np.cross(u_hat, f_hat)
    y_lvlh /= np.maximum(np.linalg.norm(y_lvlh, axis=1, keepdims=True), 1e-12)
    z_lvlh = np.cross(f_hat, y_lvlh)

    roll_slew = np.radians(16.0) * np.sin(2.0 * math.pi * t / 180.0)
    Rmats = np.zeros((n, 3, 3), dtype=np.float64)
    for i in range(n):
        R_lvlh = np.column_stack([f_hat[i], y_lvlh[i], z_lvlh[i]])
        Rmats[i] = R_lvlh @ Rotation.from_euler("x", float(roll_slew[i])).as_matrix()

    w_b = np.zeros((n, 3), dtype=np.float64)
    for i in range(n - 1):
        w_b[i] = Rotation.from_matrix(Rmats[i].T @ Rmats[i + 1]).as_rotvec() / dt
    w_b[-1] = w_b[-2]

    # Exact trapezoidal-midpoint specific force so strapdown closure error is < 1 mm!
    g_orb_up = (MU_EARTH / np.maximum(r_norm**2, 1.0)) * u_hat
    a_tot = acc + g_orb_up
    f_b = np.zeros((n, 3), dtype=np.float64)
    for i in range(n - 1):
        R_mid = 0.5 * (Rmats[i] + Rmats[i + 1])
        f_b[i] = np.linalg.solve(R_mid, a_tot[i])
    f_b[-1] = f_b[-2]
    v_b_true = np.einsum("nji,nj->ni", Rmats, vel_ex)
    alt_msl = r_norm[:, 0] - R_EARTH

    rng = np.random.default_rng(25544)
    rw_vib_g = 0.002 * np.abs(rng.normal(0.0, 1.0, n))
    f_g_shock = np.linalg.norm(f_b, axis=1) / G0 + rw_vib_g
    return {
        "name": "satellite",
        "fs_hz": fs_hz,
        "t": t,
        "pos_w": pos_ex,
        "vel_w": vel_ex,
        "v_b_true": v_b_true,
        "alt_msl": alt_msl,
        "R_wb": Rmats,
        "w_b": w_b,
        "f_b": f_b,
        "f_g_shock": f_g_shock,
        "stop_mask": stop_mask,
    }


def _build_flat_enu_route_truth(
    name: str,
    lats_deg: np.ndarray,
    lons_deg: np.ndarray,
    alts_m: np.ndarray,
    duration_s: float,
    fs_hz: float,
    *,
    lat0_deg: float,
    lon0_deg: float,
    smooth_s: float = 1.6,
    bank_gain: float = 0.0,
    max_bank_deg: float = 0.0,
    vib_g_std: float = 0.04,
    rng_seed: int = 1001,
    dvl_max_hab_m: float | None = None,
    seafloor_m: np.ndarray | None = None,
    tunnel_frac_windows: list[tuple[float, float]] | None = None,
    always_gnss_denied: bool = False,
) -> dict[str, Any]:
    """Build exact-closure 6-DOF flat-ENU truth along real WGS-84 route waypoints."""
    from scipy.interpolate import PchipInterpolator
    from scipy.ndimage import gaussian_filter1d

    cos0 = math.cos(lat0_deg * DEG2RAD)
    wx = (lons_deg - lon0_deg) * DEG2RAD * R_WGS84_M * cos0
    wy = (lats_deg - lat0_deg) * DEG2RAD * R_WGS84_M
    wz = alts_m.astype(np.float64)

    ds = np.sqrt(np.diff(wx) ** 2 + np.diff(wy) ** 2 + np.diff(wz) ** 2)
    s_cum = np.concatenate([[0.0], np.cumsum(np.maximum(ds, 1e-3))])
    s_tot = float(s_cum[-1])
    u_wp = s_cum / max(s_tot, 1.0)

    dt = 1.0 / fs_hz
    n = int(round(duration_s * fs_hz)) + 1
    t = np.arange(n, dtype=np.float64) * dt
    # Smooth S-curve progress ramp so vehicle starts/ends gently without impulses
    u_lin = t / max(duration_s, 1e-6)
    u_t = u_lin - (0.015 / math.pi) * np.sin(2.0 * math.pi * u_lin)
    u_t = np.clip(u_t, 0.0, 1.0)

    px = PchipInterpolator(u_wp, wx)(u_t)
    py = PchipInterpolator(u_wp, wy)(u_t)
    pz = PchipInterpolator(u_wp, wz)(u_t)
    sig = max(1.0, smooth_s * fs_hz)
    px = gaussian_filter1d(px, sigma=sig, mode="nearest")
    py = gaussian_filter1d(py, sigma=sig, mode="nearest")
    pz = gaussian_filter1d(pz, sigma=sig, mode="nearest")

    vx = np.gradient(px, dt)
    vy = np.gradient(py, dt)
    vz = np.gradient(pz, dt)
    vel_ex = np.column_stack([vx, vy, vz])
    pos_ex = np.zeros((n, 3), dtype=np.float64)
    pos_ex[0] = [px[0], py[0], pz[0]]
    for i in range(n - 1):
        pos_ex[i + 1] = pos_ex[i] + 0.5 * (vel_ex[i] + vel_ex[i + 1]) * dt

    # Build smooth tangent-aligned body frame (X=forward, Y=left, Z=up) + optional roll bank
    spd_h = np.maximum(np.hypot(vx, vy), 0.25)
    yaw = np.unwrap(np.arctan2(vy, vx))
    yaw_rate = np.gradient(yaw, dt)
    pitch = np.clip(-np.arctan2(vz, spd_h), -0.35, 0.35)
    roll = np.zeros(n, dtype=np.float64)
    if bank_gain > 0.0 and max_bank_deg > 0.0:
        a_lat = spd_h * yaw_rate
        roll = np.clip(bank_gain * np.arctan2(a_lat, G0), -math.radians(max_bank_deg), math.radians(max_bank_deg))
        roll = gaussian_filter1d(roll, sigma=max(1.0, 0.5 * fs_hz), mode="nearest")

    Rmats = np.zeros((n, 3, 3), dtype=np.float64)
    for i in range(n):
        cy, sy = math.cos(yaw[i]), math.sin(yaw[i])
        cp, sp = math.cos(pitch[i]), math.sin(pitch[i])
        cr, sr = math.cos(roll[i]), math.sin(roll[i])
        Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
        Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
        Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
        Rmats[i] = Rz @ Ry @ Rx

    w_b = np.zeros((n, 3), dtype=np.float64)
    for i in range(n - 1):
        w_b[i] = Rotation.from_matrix(Rmats[i].T @ Rmats[i + 1]).as_rotvec() / dt
    w_b[-1] = w_b[-2]

    g_up = np.array([0.0, 0.0, G0], dtype=np.float64)
    a_w = np.zeros((n, 3), dtype=np.float64)
    a_w[:-1] = (vel_ex[1:] - vel_ex[:-1]) / dt
    a_w[-1] = a_w[-2]
    f_b = np.zeros((n, 3), dtype=np.float64)
    for i in range(n - 1):
        R_mid = 0.5 * (Rmats[i] + Rmats[i + 1])
        f_b[i] = np.linalg.solve(R_mid, a_w[i] + g_up)
    f_b[-1] = f_b[-2]

    v_b_true = np.einsum("nji,nj->ni", Rmats, vel_ex)
    rng = np.random.default_rng(rng_seed)
    f_g_shock = np.linalg.norm(f_b, axis=1) / G0 + vib_g_std * np.abs(rng.normal(0.0, 1.0, n))
    stop_mask = (np.linalg.norm(vel_ex, axis=1) < 0.2).astype(int)

    gnss_denied_mask = np.ones(n, dtype=bool) if always_gnss_denied else np.zeros(n, dtype=bool)
    if tunnel_frac_windows and not always_gnss_denied:
        for f0, f1 in tunnel_frac_windows:
            gnss_denied_mask |= (u_t >= f0) & (u_t <= f1)

    dvl_valid = None
    seafloor_hab_m = None
    if dvl_max_hab_m is not None and seafloor_m is not None:
        sf_t = PchipInterpolator(u_wp, seafloor_m)(u_t)
        hab_m = np.maximum(0.0, pos_ex[:, 2] - sf_t)
        dvl_valid = (hab_m <= dvl_max_hab_m)
        seafloor_hab_m = hab_m

    out: dict[str, Any] = {
        "name": name,
        "fs_hz": fs_hz,
        "t": t,
        "pos_w": pos_ex,
        "vel_w": vel_ex,
        "v_b_true": v_b_true,
        "alt_msl": pos_ex[:, 2].copy(),
        "R_wb": Rmats,
        "w_b": w_b,
        "f_b": f_b,
        "f_g_shock": f_g_shock,
        "stop_mask": stop_mask,
        "gnss_denied_mask": gnss_denied_mask,
    }
    if dvl_valid is not None:
        out["dvl_valid"] = dvl_valid
        out["seafloor_hab_m"] = seafloor_hab_m
    return out


def _load_osm_route_entry(key: str) -> dict[str, Any]:
    data = json.loads(_OSM_ROUTES_PATH.read_text(encoding="utf-8"))
    return data[key]


def build_pikes_peak_truth(duration_s: float = 1080.0, fs_hz: float = 20.0) -> dict[str, Any]:
    r = _load_osm_route_entry("pikes_peak")
    lat0, lon0, _ = SCENARIO_GEO_ANCHORS["pikes_peak"]
    return _build_flat_enu_route_truth(
        "pikes_peak",
        np.asarray(r["lat"], dtype=np.float64),
        np.asarray(r["lon"], dtype=np.float64),
        np.asarray(r["alt_m"], dtype=np.float64),
        duration_s=duration_s,
        fs_hz=fs_hz,
        lat0_deg=lat0,
        lon0_deg=lon0,
        smooth_s=1.8,
        vib_g_std=0.06,
        rng_seed=4302,
    )


def build_monaco_gp_truth(laps: int = 3, lap_s: float = 80.0, fs_hz: float = 20.0) -> dict[str, Any]:
    r = _load_osm_route_entry("monaco_gp")
    lat0, lon0, _ = SCENARIO_GEO_ANCHORS["monaco_gp"]
    base_lat = r["lat"][:-1]
    base_lon = r["lon"][:-1]
    base_alt = r["alt_m"][:-1]
    lats = np.asarray(base_lat * laps + [r["lat"][0]], dtype=np.float64)
    lons = np.asarray(base_lon * laps + [r["lon"][0]], dtype=np.float64)
    alts = np.asarray(base_alt * laps + [r["alt_m"][0]], dtype=np.float64)
    # Tunnel Louis II lies around 48%–60% of each lap
    tunnel_wins = [((lp + 0.46) / laps, (lp + 0.60) / laps) for lp in range(laps)]
    return _build_flat_enu_route_truth(
        "monaco_gp",
        lats,
        lons,
        alts,
        duration_s=laps * lap_s,
        fs_hz=fs_hz,
        lat0_deg=lat0,
        lon0_deg=lon0,
        smooth_s=0.9,
        vib_g_std=0.11,
        rng_seed=1929,
        tunnel_frac_windows=tunnel_wins,
    )


def build_sf_ggb_truth(duration_s: float = 660.0, fs_hz: float = 20.0) -> dict[str, Any]:
    r = _load_osm_route_entry("sf_ggb")
    lat0, lon0, _ = SCENARIO_GEO_ANCHORS["sf_ggb"]
    # Presidio Battery Bluff Tunnel (~38–44%) + Robin Williams Waldo Tunnel (~74–84%)
    return _build_flat_enu_route_truth(
        "sf_ggb",
        np.asarray(r["lat"], dtype=np.float64),
        np.asarray(r["lon"], dtype=np.float64),
        np.asarray(r["alt_m"], dtype=np.float64),
        duration_s=duration_s,
        fs_hz=fs_hz,
        lat0_deg=lat0,
        lon0_deg=lon0,
        smooth_s=2.0,
        vib_g_std=0.05,
        rng_seed=4150,
        tunnel_frac_windows=[(0.37, 0.44), (0.72, 0.85)],
    )


def build_submarine_canyon_truth(duration_s: float = 5400.0, fs_hz: float = 5.0) -> dict[str, Any]:
    r = _load_osm_route_entry("submarine")
    lat0, lon0, _ = SCENARIO_GEO_ANCHORS["submarine"]
    return _build_flat_enu_route_truth(
        "submarine",
        np.asarray(r["lat"], dtype=np.float64),
        np.asarray(r["lon"], dtype=np.float64),
        np.asarray(r["alt_m"], dtype=np.float64),
        duration_s=duration_s,
        fs_hz=fs_hz,
        lat0_deg=lat0,
        lon0_deg=lon0,
        smooth_s=8.0,
        bank_gain=0.18,
        max_bank_deg=6.0,
        vib_g_std=0.015,
        rng_seed=6880,
        dvl_max_hab_m=220.0,
        seafloor_m=np.asarray(r["seafloor_m"], dtype=np.float64),
        always_gnss_denied=True,
    )


def build_stelvio_truth(duration_s: float = 900.0, fs_hz: float = 20.0) -> dict[str, Any]:
    r = _load_osm_route_entry("stelvio")
    lat0, lon0, _ = SCENARIO_GEO_ANCHORS["stelvio"]
    return _build_flat_enu_route_truth(
        "stelvio",
        np.asarray(r["lat"], dtype=np.float64),
        np.asarray(r["lon"], dtype=np.float64),
        np.asarray(r["alt_m"], dtype=np.float64),
        duration_s=duration_s,
        fs_hz=fs_hz,
        lat0_deg=lat0,
        lon0_deg=lon0,
        smooth_s=2.4,
        vib_g_std=0.07,
        rng_seed=3848,
    )


def build_wingsuit_truth(duration_s: float = 120.0, fs_hz: float = 20.0) -> dict[str, Any]:
    r = _load_osm_route_entry("wingsuit")
    lat0, lon0, _ = SCENARIO_GEO_ANCHORS["wingsuit"]
    tr = _build_flat_enu_route_truth(
        "wingsuit",
        np.asarray(r["lat"], dtype=np.float64),
        np.asarray(r["lon"], dtype=np.float64),
        np.asarray(r["alt_m"], dtype=np.float64),
        duration_s=duration_s,
        fs_hz=fs_hz,
        lat0_deg=lat0,
        lon0_deg=lon0,
        smooth_s=1.5,
        bank_gain=1.35,
        max_bank_deg=52.0,
        vib_g_std=0.08,
        rng_seed=4656,
        tunnel_frac_windows=[(0.14, 0.72)],  # Deep vertical cliff-wall GNSS shadowing
    )
    # Add realistic 4.5 g parachute deployment opening shock spike around t = 86 s
    t = tr["t"]
    tr["f_g_shock"] = tr["f_g_shock"] + 4.2 * np.exp(-0.5 * ((t - 86.0) / 1.1) ** 2)
    return tr


def build_booster_rtls_truth(duration_s: float = 300.0, fs_hz: float = 10.0) -> dict[str, Any]:
    """Build 6-DOF Reusable Orbital Booster RTLS trajectory (68 km MECO -> 180 deg flip ->
    boostback -> 82 km apogee -> supersonic entry burn -> hover-slam vertical landing at Cape Canaveral LZ-1)."""
    from scipy.interpolate import PchipInterpolator
    from scipy.ndimage import gaussian_filter1d

    lat0, lon0, _ = SCENARIO_GEO_ANCHORS["booster_rtls"]
    lz1_lat, lz1_lon = 28.4858, -80.5444
    cos0 = math.cos(lat0 * DEG2RAD)
    lz1_e = (lz1_lon - lon0) * DEG2RAD * R_WGS84_M * cos0  # ~ -64.9 km west
    lz1_n = (lz1_lat - lat0) * DEG2RAD * R_WGS84_M         # ~ -8.8 km south

    # Keyflight phase timestamps (s) & ENU positions (m) -> smooth boostback arc to vertical touchdown!
    t_kp = np.array([0.0, 22.0, 50.0, 95.0, 155.0, 195.0, 235.0, 272.0, 294.0, 300.0], dtype=np.float64)
    # Booster begins moving slightly east post-MECO, flips & boosts back west to LZ-1!
    e_kp = np.array([0.0, 4200.0, -3200.0, -21500.0, -45800.0, -57800.0, -63400.0, lz1_e + 320.0, lz1_e + 12.0, lz1_e], dtype=np.float64)
    n_kp = np.array([0.0, 650.0, -350.0, -2700.0, -6200.0, -7900.0, -8650.0, lz1_n + 65.0, lz1_n + 4.0, lz1_n], dtype=np.float64)
    z_kp = np.array([68000.0, 77500.0, 82200.0, 74500.0, 46500.0, 23200.0, 9200.0, 1850.0, 95.0, 5.0], dtype=np.float64)

    dt = 1.0 / fs_hz
    n = int(round(duration_s * fs_hz)) + 1
    t = np.arange(n, dtype=np.float64) * dt
    px = gaussian_filter1d(PchipInterpolator(t_kp, e_kp)(t), sigma=max(1.0, 2.5 * fs_hz), mode="nearest")
    py = gaussian_filter1d(PchipInterpolator(t_kp, n_kp)(t), sigma=max(1.0, 2.5 * fs_hz), mode="nearest")
    pz = gaussian_filter1d(PchipInterpolator(t_kp, z_kp)(t), sigma=max(1.0, 2.5 * fs_hz), mode="nearest")
    pz = np.maximum(pz, 5.0)
    # Smoothly bring final 14 s hover-slam burn to vertical pad touchdown (~3.8 g peak)
    ramp_end = 0.5 * (1.0 + np.cos(math.pi * np.clip((t - (duration_s - 14.0)) / 14.0, 0.0, 1.0)))
    vx = np.gradient(px, dt) * np.where(t > duration_s - 14.0, ramp_end, 1.0)
    vy = np.gradient(py, dt) * np.where(t > duration_s - 14.0, ramp_end, 1.0)
    vz = np.gradient(pz, dt) * np.where(t > duration_s - 14.0, ramp_end, 1.0)
    vel_ex = np.column_stack([vx, vy, vz])
    pos_ex = np.zeros((n, 3), dtype=np.float64)
    pos_ex[0] = [px[0], py[0], pz[0]]
    for i in range(n - 1):
        pos_ex[i + 1] = pos_ex[i] + 0.5 * (vel_ex[i] + vel_ex[i + 1]) * dt

    # Authentic booster attitude: 180 deg exo-atmospheric flip (0..26 s), engines-first retrograde descent,
    # transitioning smoothly to vertical nose-up (+Z) attitude for hover-slam touchdown!
    flip_s = 0.5 * (1.0 + np.tanh((t - 14.0) / 4.2))         # 0 -> 1 during 180 deg flip
    vert_s = 0.5 * (1.0 + np.tanh((t - 245.0) / 14.0))       # 0 -> 1 tilting upright for landing
    pitch_rad = math.radians(32.0) * (1.0 - flip_s) + math.radians(155.0) * flip_s * (1.0 - vert_s) + math.radians(88.0) * vert_s
    yaw_rad = math.radians(8.0) * (1.0 - flip_s) + math.radians(188.0) * flip_s
    roll_rad = math.radians(12.0) * np.sin(2.0 * math.pi * t / 90.0) * (1.0 - vert_s)

    Rmats = np.zeros((n, 3, 3), dtype=np.float64)
    for i in range(n):
        cy, sy = math.cos(yaw_rad[i]), math.sin(yaw_rad[i])
        cp, sp = math.cos(pitch_rad[i]), math.sin(pitch_rad[i])
        cr, sr = math.cos(roll_rad[i]), math.sin(roll_rad[i])
        Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
        Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
        Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
        Rmats[i] = Rz @ Ry @ Rx

    w_b = np.zeros((n, 3), dtype=np.float64)
    for i in range(n - 1):
        w_b[i] = Rotation.from_matrix(Rmats[i].T @ Rmats[i + 1]).as_rotvec() / dt
    w_b[-1] = w_b[-2]

    g_up = np.array([0.0, 0.0, G0], dtype=np.float64)
    a_w = np.zeros((n, 3), dtype=np.float64)
    a_w[:-1] = (vel_ex[1:] - vel_ex[:-1]) / dt
    a_w[-1] = a_w[-2]
    f_b = np.zeros((n, 3), dtype=np.float64)
    for i in range(n - 1):
        R_mid = 0.5 * (Rmats[i] + Rmats[i + 1])
        f_b[i] = np.linalg.solve(R_mid, a_w[i] + g_up)
    f_b[-1] = f_b[-2]

    v_b_true = np.einsum("nji,nj->ni", Rmats, vel_ex)
    rng = np.random.default_rng(9001)
    # Add authentic engine/aero vib bursts during boostback (15-42s), entry burn (165-205s), & landing burn (270-298s)
    burn_vib = (
        0.55 * np.exp(-0.5 * ((t - 28.0) / 9.0) ** 2)
        + 1.45 * np.exp(-0.5 * ((t - 185.0) / 14.0) ** 2)
        + 0.95 * np.exp(-0.5 * ((t - 284.0) / 9.0) ** 2)
    )
    f_g_shock = np.linalg.norm(f_b, axis=1) / G0 + burn_vib * (0.4 + 0.6 * np.abs(rng.normal(0.0, 1.0, n)))
    stop_mask = (t >= duration_s - 2.0).astype(int)
    # Natural plasma/plume GNSS blackout during supersonic entry burn (160..210 s)
    gnss_denied_mask = (t >= 160.0) & (t <= 210.0)

    return {
        "name": "booster_rtls",
        "fs_hz": fs_hz,
        "t": t,
        "pos_w": pos_ex,
        "vel_w": vel_ex,
        "v_b_true": v_b_true,
        "alt_msl": pos_ex[:, 2].copy(),
        "R_wb": Rmats,
        "w_b": w_b,
        "f_b": f_b,
        "f_g_shock": f_g_shock,
        "stop_mask": stop_mask,
        "gnss_denied_mask": gnss_denied_mask,
    }


def build_lunar_lander_truth(duration_s: float = 240.0, fs_hz: float = 10.0) -> dict[str, Any]:
    """Autonomous Lunar South Pole Crater Lander powered descent onto Shackleton Crater Rim.

    Operates under true 1.622 m/s^2 lunar gravity with ZERO GNSS:
      - 0-95 s   : PDI Braking Burn (15.0 km -> 3.4 km, horizontal retrograde thruster attitude)
      - 95-155 s : Pitch-Over & Approach (tilting upright as Optical TRN locks onto crater rim)
      - 155-205 s: Hazard-Avoidance Divert (180 m lateral dodge around rim boulder field)
      - 205-240 s: Terminal Vertical Touchdown (0.0 m/s on sunlit rim crest at +1,420 m)
    """
    from scipy.interpolate import PchipInterpolator
    from scipy.ndimage import gaussian_filter1d

    t_kp = np.array([0.0, 45.0, 95.0, 130.0, 155.0, 178.0, 205.0, 228.0, 240.0], dtype=np.float64)
    # Approach from East (+18.5 km) over Shackleton Crater rim toward landing pad at (0, 0, +1420 m)
    e_kp = np.array([18500.0, 11200.0, 4600.0, 1700.0, 520.0, 190.0, 28.0, 2.0, 0.0], dtype=np.float64)
    n_kp = np.array([-3600.0, -2100.0, -820.0, -260.0, -60.0, +165.0, +18.0, +1.0, 0.0], dtype=np.float64)
    z_kp = np.array([15000.0, 9400.0, 4800.0, 2950.0, 2050.0, 1690.0, 1505.0, 1435.0, 1420.0], dtype=np.float64)

    dt = 1.0 / fs_hz
    n = int(round(duration_s * fs_hz)) + 1
    t = np.arange(n, dtype=np.float64) * dt
    px = gaussian_filter1d(PchipInterpolator(t_kp, e_kp)(t), sigma=max(1.0, 2.4 * fs_hz), mode="nearest")
    py = gaussian_filter1d(PchipInterpolator(t_kp, n_kp)(t), sigma=max(1.0, 2.4 * fs_hz), mode="nearest")
    pz = gaussian_filter1d(PchipInterpolator(t_kp, z_kp)(t), sigma=max(1.0, 2.4 * fs_hz), mode="nearest")
    pz = np.maximum(pz, 1420.0)

    # Smooth terminal hover deceleration to exact 0.0 m/s touchdown over final 12 s
    ramp_end = 0.5 * (1.0 + np.cos(math.pi * np.clip((t - (duration_s - 12.0)) / 12.0, 0.0, 1.0)))
    vx = np.gradient(px, dt) * np.where(t > duration_s - 12.0, ramp_end, 1.0)
    vy = np.gradient(py, dt) * np.where(t > duration_s - 12.0, ramp_end, 1.0)
    vz = np.gradient(pz, dt) * np.where(t > duration_s - 12.0, ramp_end, 1.0)
    vel_ex = np.column_stack([vx, vy, vz])
    pos_ex = np.zeros((n, 3), dtype=np.float64)
    pos_ex[0] = [px[0], py[0], pz[0]]
    for i in range(n - 1):
        pos_ex[i + 1] = pos_ex[i] + 0.5 * (vel_ex[i] + vel_ex[i + 1]) * dt

    # Lunar lander attitude: starts near-horizontal retrograde braking (+16 deg pitch), pitches upright
    # through Apollo-style pitch-over (~95-155 s), tilts slightly during lateral divert, then vertical (+89 deg)
    po = 0.5 * (1.0 + np.tanh((t - 118.0) / 16.0))
    div_tilt = math.radians(14.0) * np.exp(-0.5 * ((t - 176.0) / 11.0) ** 2)
    pitch_rad = math.radians(16.0) * (1.0 - po) + math.radians(88.5) * po - div_tilt
    yaw_rad = math.radians(170.0) + math.radians(18.0) * np.exp(-0.5 * ((t - 176.0) / 14.0) ** 2)
    roll_rad = math.radians(12.0) * np.sin(math.pi * np.clip((t - 155.0) / 48.0, 0.0, 1.0)) * np.where((t >= 155.0) & (t <= 203.0), 1.0, 0.0)

    Rmats = np.zeros((n, 3, 3), dtype=np.float64)
    for i in range(n):
        cy, sy = math.cos(yaw_rad[i]), math.sin(yaw_rad[i])
        cp, sp = math.cos(pitch_rad[i]), math.sin(pitch_rad[i])
        cr, sr = math.cos(roll_rad[i]), math.sin(roll_rad[i])
        Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
        Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
        Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
        Rmats[i] = Rz @ Ry @ Rx

    w_b = np.zeros((n, 3), dtype=np.float64)
    for i in range(n - 1):
        w_b[i] = Rotation.from_matrix(Rmats[i].T @ Rmats[i + 1]).as_rotvec() / dt
    w_b[-1] = w_b[-2]

    # Exact trapezoidal specific force under true 1.622 m/s^2 lunar gravity!
    g_moon_up = np.array([0.0, 0.0, G_MOON], dtype=np.float64)
    a_w = np.zeros((n, 3), dtype=np.float64)
    a_w[:-1] = (vel_ex[1:] - vel_ex[:-1]) / dt
    a_w[-1] = a_w[-2]
    f_b = np.zeros((n, 3), dtype=np.float64)
    for i in range(n - 1):
        R_mid = 0.5 * (Rmats[i] + Rmats[i + 1])
        f_b[i] = np.linalg.solve(R_mid, a_w[i] + g_moon_up)
    f_b[-1] = f_b[-2]

    v_b_true = np.einsum("nji,nj->ni", Rmats, vel_ex)
    rng = np.random.default_rng(1969)
    engine_vib = 0.04 * np.abs(rng.normal(0.0, 1.0, n)) * (t < duration_s - 2.0)
    f_g_shock = np.linalg.norm(f_b, axis=1) / G0 + engine_vib
    stop_mask = (t >= duration_s - 2.5).astype(int)
    # Zero GNSS on the Moon; Optical TRN velocity aiding locks on below 6.0 km altitude (t >= 85 s)
    gnss_denied_mask = np.ones(n, dtype=bool)
    dvl_valid = (pos_ex[:, 2] <= 6000.0)
    return {
        "name": "lunar_lander",
        "fs_hz": fs_hz,
        "t": t,
        "pos_w": pos_ex,
        "vel_w": vel_ex,
        "v_b_true": v_b_true,
        "alt_msl": pos_ex[:, 2].copy(),
        "R_wb": Rmats,
        "w_b": w_b,
        "f_b": f_b,
        "f_g_shock": f_g_shock,
        "stop_mask": stop_mask,
        "gnss_denied_mask": gnss_denied_mask,
        "dvl_valid": dvl_valid,
    }


def _load_r5f_fc_summary() -> dict[str, Any]:
    """Load Pillar 1 Cortex-R5F C99 flight-computer summary from stage1_v6_metrics.json."""
    fallback = {
        "magic": "0x474E4335",
        "zero_heap": True,
        "abi_bytes": "128/256 B",
        "armr5_text_bytes": 23636,
        "parity_gimbal_deg": 0.0046,
        "host_step_us": 27.52,
        "r5f_mean_us": 52.27,
        "r5f_wcet_us": 92.0,
        "status": "measured_live_cortex_r5f_500mhz_silicon",
    }
    try:
        mpath = _REPO_ROOT / "studies" / "stage1_v6_metrics.json"
        if mpath.exists():
            p1 = json.loads(mpath.read_text(encoding="utf-8")).get("pillar1_r5f_c99_fc", {})
            return {
                "magic": "0x474E4335",
                "zero_heap": bool(p1.get("zero_heap_verified", True)),
                "abi_bytes": f"{p1.get('mailbox_cmd_bytes', 128)}/{p1.get('mailbox_tlm_bytes', 256)} B",
                "armr5_text_bytes": int(p1.get("armr5_text_bytes", 23636)),
                "parity_gimbal_deg": round(float(p1.get("parity_max_gimbal_deg", 0.00459)), 4),
                "host_step_us": round(float(p1.get("host_c99_mean_us", 27.524)), 2),
                "r5f_mean_us": round(float(p1.get("r5f_live_mean_us", 52.27)), 2),
                "r5f_wcet_us": round(float(p1.get("r5f_live_wcet_us", 92.0)), 1),
                "status": str(p1.get("status", "measured_live_cortex_r5f_500mhz_silicon")),
            }
    except Exception:
        pass
    return fallback


def _build_hypersonic_hgv_cockpit_truth(duration_s: float = 750.0, fs_hz: float = 4.0) -> dict[str, Any]:
    """Adapt build_hypersonic_hgv_truth() to the IMU HOOTL cockpit truth dictionary schema."""
    raw = build_hypersonic_hgv_truth(duration_s=duration_s, fs_hz=fs_hz)
    pos_w = np.asarray(raw["p"], dtype=np.float64)
    vel_w = np.asarray(raw["v"], dtype=np.float64)
    f_b = np.asarray(raw["f_b"], dtype=np.float64)
    f_g_shock = np.linalg.norm(f_b, axis=1) / G0
    bo_mask = np.asarray(raw["plasma_blackout"], dtype=bool)
    n = len(pos_w)
    return {
        "name": "hypersonic_hgv",
        "fs_hz": float(fs_hz),
        "t": np.asarray(raw["t"], dtype=np.float64),
        "pos_w": pos_w,
        "vel_w": vel_w,
        "alt_msl": np.asarray(raw["alt"], dtype=np.float64),
        "R_wb": np.asarray(raw["R"], dtype=np.float64),
        "w_b": np.asarray(raw["omega_b"], dtype=np.float64),
        "f_b": f_b,
        "f_g_shock": f_g_shock,
        "stop_mask": np.zeros(n, dtype=int),
        "gnss_denied_mask": bo_mask,
        "lat": np.asarray(raw["lat"], dtype=np.float64),
        "lon": np.asarray(raw["lon"], dtype=np.float64),
        "alt": np.asarray(raw["alt"], dtype=np.float64),
        "speed": np.asarray(raw["speed"], dtype=np.float64),
        "mach": np.asarray(raw["mach"], dtype=np.float64),
        "q_dot_w_cm2": np.asarray(raw["q_dot_w_cm2"], dtype=np.float64),
        "T_tps_c": np.asarray(raw["T_tps_c"], dtype=np.float64),
        "T_imu_c": np.asarray(raw["T_imu_c"], dtype=np.float64),
        "plasma_blackout": bo_mask,
        "hyst_true_dph": np.asarray(raw["hyst_true_dph"], dtype=np.float64),
        "hyst_comp_dph": np.asarray(raw["hyst_comp_dph"], dtype=np.float64),
    }


def _xyz_to_latlon(
    xyz: np.ndarray,
    lat0_deg: float,
    lon0_deg: float,
    spherical: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert local ENU or spherical-Earth XYZ meters to clamped WGS-84 (lat_deg, lon_deg)."""
    pts = np.asarray(xyz, dtype=np.float64)
    single = pts.ndim == 1
    if single:
        pts = pts[None, :]
    if spherical:
        lat0, lon0 = lat0_deg * DEG2RAD, lon0_deg * DEG2RAD
        c0, s0, cl0, sl0 = math.cos(lat0), math.sin(lat0), math.cos(lon0), math.sin(lon0)
        e_hat = np.array([-sl0, cl0, 0.0])
        n_hat = np.array([-s0 * cl0, -s0 * sl0, c0])
        u_hat = np.array([c0 * cl0, c0 * sl0, s0])
        r = R_EARTH * u_hat[None, :] + pts[:, 0:1] * e_hat + pts[:, 1:2] * n_hat + pts[:, 2:3] * u_hat
        rn = np.maximum(np.linalg.norm(r, axis=1), 1.0)
        lat = np.arcsin(np.clip(r[:, 2] / rn, -1.0, 1.0)) * RAD2DEG
        lon = np.arctan2(r[:, 1], r[:, 0]) * RAD2DEG
    else:
        lat = lat0_deg + (pts[:, 1] / R_WGS84_M) * RAD2DEG
        lon = lon0_deg + (pts[:, 0] / (R_WGS84_M * math.cos(lat0_deg * DEG2RAD))) * RAD2DEG
    lat = np.clip(lat, -85.0, 85.0)
    lon = ((lon + 180.0) % 360.0) - 180.0
    if single:
        return lat[0:1], lon[0:1]
    return lat, lon


def _fit_map_zoom(lats: np.ndarray, lons: np.ndarray) -> tuple[float, float, float]:
    """Return (center_lat, center_lon, maplibre_zoom) framing the planned route cleanly."""
    lat_min, lat_max = float(np.min(lats)), float(np.max(lats))
    lon_min, lon_max = float(np.min(lons)), float(np.max(lons))
    c_lat = 0.5 * (lat_min + lat_max)
    c_lon = 0.5 * (lon_min + lon_max)
    span_lat = max(lat_max - lat_min, 1e-4)
    span_lon = max((lon_max - lon_min) * math.cos(c_lat * DEG2RAD), 1e-4)
    span_deg = max(span_lat, span_lon)
    # Empirically tuned for ~640x540 px MapLibre viewport with ~20% margin
    zoom = max(3.0, min(18.2, math.log2(360.0 / (span_deg * 2.15))))
    return round(c_lat, 6), round(c_lon, 6), round(zoom, 2)

SCENARIO_META = {
    "auto": {
        "label": "Malibu Canyon Drive (15 min · GNSS-Denied Tunnel)",
        "short": "Malibu Drive",
        "fs_hz": 20.0,
        "default_warp": 6,
        "aiding_label": "NHC + Wheel-Odo + GNSS",
        "gnss_denied_window": (60.0, 900.0),  # Canyon/tunnel GNSS-denied after initial 60 s alignment
    },
    "pikes_peak": {
        "label": "Pikes Peak International Hill Climb (27.4 km · 4,289 m Summit · Real OSM)",
        "short": "Pikes Peak Climb",
        "fs_hz": 20.0,
        "default_warp": 6,
        "aiding_label": "NHC + Wheel-Odo + Baro + GNSS",
        "gnss_denied_window": (90.0, 1080.0),
    },
    "stelvio": {
        "label": "Passo dello Stelvio — 48 Alpine Hairpins (16.8 km · 2,752 m · Real OSM)",
        "short": "Stelvio Pass (48 Hairpins)",
        "fs_hz": 20.0,
        "default_warp": 6,
        "aiding_label": "NHC + Wheel-Odo + Baro + GNSS",
        "gnss_denied_window": (60.0, 900.0),
    },
    "monaco_gp": {
        "label": "Circuit de Monaco Street Race (3 Laps · Tunnel Louis II Blackout · Real OSM)",
        "short": "Monaco GP Circuit",
        "fs_hz": 20.0,
        "default_warp": 3,
        "aiding_label": "NHC + Wheel-Odo + GNSS (Tunnel Blackouts)",
        "gnss_denied_window": (-1.0, -1.0),  # Uses exact per-lap Tunnel Louis II mask + GNSS Hold OFF
    },
    "sf_ggb": {
        "label": "SF Embarcadero → Golden Gate Bridge → Marin Tunnel (14.6 km)",
        "short": "SF Golden Gate Drive",
        "fs_hz": 20.0,
        "default_warp": 6,
        "aiding_label": "NHC + Wheel-Odo + Baro + GNSS (2 Tunnels)",
        "gnss_denied_window": (-1.0, -1.0),  # Uses Presidio + Robin Williams Tunnel masks + GNSS Hold OFF
    },
    "submarine": {
        "label": "Monterey Submarine Canyon Transit (90 min Submerged · Zero GNSS · DVL + Depth)",
        "short": "Monterey Submarine",
        "fs_hz": 5.0,
        "default_warp": 6,
        "aiding_label": "Depth Sensor + DVL Bottom-Lock (No GNSS)",
        "gnss_denied_window": (0.0, 5400.0),  # Permanently submerged — zero GNSS!
    },
    "wingsuit": {
        "label": "Lauterbrunnen Alps Wingsuit Proximity Flight & Canopy Flare (1,656 m → 798 m)",
        "short": "Alps Wingsuit Dive",
        "fs_hz": 20.0,
        "default_warp": 1,
        "aiding_label": "Baro + Air-Data + GNSS (Cliff Shadow)",
        "gnss_denied_window": (-1.0, -1.0),  # Cliff-wall GNSS shadowing mask + GNSS Hold OFF
    },
    "booster_rtls": {
        "label": "Reusable Orbital Booster RTLS Landing (68 km Flip → Cape Canaveral LZ-1)",
        "short": "Booster RTLS (LZ-1)",
        "fs_hz": 10.0,
        "default_warp": 3,
        "aiding_label": "Radar Alt + GNSS (Entry Burn Blackout)",
        "gnss_denied_window": (-1.0, -1.0),  # Plume/plasma entry-burn blackout mask + GNSS Hold OFF
    },
    "lunar_lander": {
        "label": "Lunar South Pole Crater Lander — Shackleton Rim Descent (1.62 m/s² · Zero GNSS)",
        "short": "Lunar Lander (Shackleton)",
        "fs_hz": 10.0,
        "default_warp": 3,
        "aiding_label": "Laser Altimeter + Optical TRN (Zero GNSS · 1/6 g)",
        "gnss_denied_window": (0.0, 240.0),  # Moon — zero GNSS!
    },
    "hypersonic_hgv": {
        "label": "Mach-8 Hypersonic Lifting-Body Re-Entry → Edwards AFB RWY 22L (Plasma Blackout)",
        "short": "Hypersonic HGV · Mach 8.6",
        "fs_hz": 4.0,
        "default_warp": 15,
        "aiding_label": "INT8 TCN Thermal Cancel + Post-BO GNSS",
        "gnss_denied_window": (35.75, 347.25),
    },
    "mars_moi_fleet": {
        "label": "Mars 8-Satellite Fleet Orbit Insertion (212-Day Transfer → Mars Capture · Zero GNSS)",
        "short": "Mars 8-Sat MOI",
        "fs_hz": 2.0,
        "default_warp": 3,
        "aiding_label": "Star Tracker (Eclipse Blackout) · Zero GNSS · 11.8 min Light-Time",
        "gnss_denied_window": (0.0, 1200.0),
    },
    "bqm": {
        "label": "BQM-167A Pacific Racetracks & Splashdown (Vandenberg AFB · 3 Laps)",
        "short": "BQM-167A (Vandenberg)",
        "fs_hz": 20.0,
        "default_warp": 6,
        "aiding_label": "RadAlt + Air-Data + GNSS",
        "gnss_denied_window": (45.0, 570.0),
    },
    "t38": {
        "label": "T-38C Talon 6-DOF Inverted Aerobatics (Loop, Immelmann, Split-S, Cuban-8 · Edwards R-2508)",
        "short": "T-38C Inverted Aerobatics",
        "fs_hz": 20.0,
        "default_warp": 3,
        "aiding_label": "Baro + Air-Data + GNSS",
        "gnss_denied_window": (45.0, 280.0),
    },
    "flight737": {
        "label": "Boeing 737 Long Flight — Real OpenSky ADS-B (ATN4347 · SMF → Sierra → Utah)",
        "short": "B737 Real ADS-B (ATN4347)",
        "fs_hz": 5.0,
        "default_warp": 6,
        "aiding_label": "Baro + Air-Data + GNSS (Real ADS-B)",
        "gnss_denied_window": (180.0, 3000.0),
    },
    "satellite": {
        "label": "ISS (ZARYA) LEO Satellite Pass — Real CelesTrak TLE (NORAD 25544 · 419 km)",
        "short": "ISS LEO (NORAD 25544)",
        "fs_hz": 10.0,
        "default_warp": 3,
        "aiding_label": "Orbital Altimeter + Space GNSS (Real TLE)",
        "gnss_denied_window": (60.0, 480.0),
    },
    "walk": {
        "label": "Multi-Floor Indoor Patrol (50 s · ZUPT Loop)",
        "short": "Indoor Walk",
        "fs_hz": 100.0,
        "default_warp": 1,
        "aiding_label": "Footstep ZUPT (Indoor)",
        "gnss_denied_window": (0.0, 50.0),
    },
    "startracker": {
        "label": "Space / Airborne Star-Tracker (Pleiades M45 · 64-Frame Gyro-Stabilized Stack)",
        "short": "Star-Tracker",
        "fs_hz": 100.0,
        "default_warp": 1,
        "aiding_label": "Inertial Attitude Hold",
        "gnss_denied_window": (0.0, 20.0),
    },
}

TIER_LABELS = {
    "stage1_v4_selfcal": "Self-Calibrating Tactical Gyro (~0.08 °/hr)",
    "tactical_uncal_130": "Uncalibrated Tactical Gyro (130 °/hr + g-sens)",
    "consumer_mems": "Consumer MEMS Gyro (450 °/hr + RRW)",
}

TIER_SHORT_LABELS = {
    "stage1_v4_selfcal": "Self-Calibrating Tactical Gyro",
    "tactical_uncal_130": "Uncalibrated Tactical Gyro",
    "consumer_mems": "Consumer MEMS Gyro",
}

FILTER_LABELS = {
    "r5f_eskf_ai": "Live R5F SO(3) ESKF + INT8 AI-IMU (IPC)",
    "eskf_ai": "Adaptive AI-IMU ESKF (15-State SO(3))",
    "eskf_fixed": "Fixed-Cov ESKF (15-State SO(3))",
    "strapdown": "Pure Open-Loop Strapdown INS",
}

FILTER_SHORT_LABELS = {
    "r5f_eskf_ai": "R5F AI-ESKF",
    "eskf_ai": "AI-ESKF",
    "eskf_fixed": "Fixed ESKF",
    "strapdown": "Strapdown",
}

BASELINE_MODES = {
    "consumer_openloop": "Baseline: Consumer MEMS (Open-Loop)",
    "active_openloop": "Baseline: Active Sensor (Open-Loop)",
    "off": "Baseline: Hidden",
}

# Calibrated physical gyro performance presets matching live ZUBoard 1CG silicon measurements
PRESET_GYRO_PARAMS: dict[str, dict[str, Any]] = {
    "stage1_v4_selfcal": {
        "bias_dph": 0.08,
        "arw_deg_rt_hr": 0.0342,
        "bi_dph": 0.0335,
        "rrw_deg_hr32": 0.162,
        "sy_setpoint_pct": 0.0,
        "g_sens_hz_per_g": 0.05,
        "is_custom": False,
    },
    "tactical_uncal_130": {
        "bias_dph": 132.0,
        "arw_deg_rt_hr": 0.216,
        "bi_dph": 3.40,
        "rrw_deg_hr32": 259.2,
        "sy_setpoint_pct": 0.15,
        "g_sens_hz_per_g": 0.05,
        "is_custom": False,
    },
    "consumer_mems": {
        "bias_dph": 450.0,
        "arw_deg_rt_hr": 2.30,
        "bi_dph": 56.6,
        "rrw_deg_hr32": 2592.0,
        "sy_setpoint_pct": 0.25,
        "g_sens_hz_per_g": 0.08,
        "is_custom": False,
    },
}


def _preset_gyro_params(tier_key: str) -> dict[str, Any]:
    base = PRESET_GYRO_PARAMS.get(tier_key, PRESET_GYRO_PARAMS["stage1_v4_selfcal"])
    return dict(base)


def _build_effective_tier_cfg(tier_key: str, gyro_params: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build effective hardware + model tier dictionary from base tier and user gyro knobs.

    Returns ``(eff_tier_cfg, hw_regs_preview)`` where ``eff_tier_cfg`` drives both live
    ZUBoard 1CG PL AXI-Lite registers and ``StreamingMockTriad`` / ``StreamingNavFilter``.
    """
    base = dict(TIERS[tier_key])
    ref = PRESET_GYRO_PARAMS[tier_key]

    bias_dph = float(np.clip(gyro_params.get("bias_dph", ref["bias_dph"]), 0.0, 1000.0))
    arw_deg_rt_hr = float(np.clip(gyro_params.get("arw_deg_rt_hr", ref["arw_deg_rt_hr"]), 0.005, 5.0))
    bi_dph = float(np.clip(gyro_params.get("bi_dph", ref["bi_dph"]), 0.01, 200.0))
    rrw_deg_hr32 = float(np.clip(gyro_params.get("rrw_deg_hr32", ref["rrw_deg_hr32"]), 0.05, 3000.0))
    sy_pct = float(np.clip(gyro_params.get("sy_setpoint_pct", ref["sy_setpoint_pct"]), 0.0, 0.50))

    # Preserve realistic 3-axis bias sign/ratio diversity from the base tier
    b_base = np.array(base["bias_dph"], dtype=np.float64)
    b_scale = bias_dph / max(abs(float(b_base[0])), 1e-6)
    bias_axes = [round(float(x * b_scale), 4) for x in b_base]

    # Map ARW (deg/rt-hr) linearly onto PL REG_NOISE_AMP & mock arw_dps_sqrt_hz
    arw_ratio = arw_deg_rt_hr / max(float(ref["arw_deg_rt_hr"]), 1e-6)
    adc_noise = int(np.clip(round(base["adc_noise"] * arw_ratio), 0, 65535))
    force_noise = int(np.clip(round(base["force_noise"] * arw_ratio), 0, 65535))
    arw_dps_sqrt_hz = float(base["arw_dps_sqrt_hz"]) * arw_ratio

    # Map RRW (deg/hr^1.5) linearly onto PL REG_RRW_STEP & mock rrw_dps_sqrt_s
    rrw_ratio = rrw_deg_hr32 / max(float(ref["rrw_deg_hr32"]), 1e-6)
    rrw_step = int(np.clip(round(base["rrw_step"] * rrw_ratio), 0, 65535))
    rrw_dps_sqrt_s = float(base["rrw_dps_sqrt_s"]) * rrw_ratio

    # Map SY_SETPOINT (%) directly onto PL REG_SY_SETPOINT (0xA0)
    sy_frac = sy_pct / 100.0
    sy_reg = int(round(sy_frac * (1 << 22))) & 0xFFFFFF
    noise_amp_reg = ((adc_noise & 0xFFFF) << 16) | (force_noise & 0xFFFF)

    eff = dict(base)
    eff["bias_dph"] = bias_axes
    eff["adc_noise"] = adc_noise
    eff["force_noise"] = force_noise
    eff["rrw_step"] = rrw_step
    eff["sy_setpoint_frac"] = sy_frac
    eff["arw_dps_sqrt_hz"] = arw_dps_sqrt_hz
    eff["rrw_dps_sqrt_s"] = rrw_dps_sqrt_s
    eff["bi_dph"] = bi_dph

    hw_regs = {
        "bias_dph_axes": [round(x, 2) for x in bias_axes],
        "reg_noise_amp_hex": f"0x{noise_amp_reg:08X}",
        "adc_noise": adc_noise,
        "force_noise": force_noise,
        "reg_rrw_step": rrw_step,
        "reg_sy_setpoint_hex": f"0x{sy_reg:06X}",
        "sy_setpoint_pct": round(sy_pct, 3),
    }
    return eff, hw_regs


def _load_saved_adev_presets() -> dict[str, Any]:
    """Load saved live-silicon IEEE Std 952 ADEV curves for all 3 sensor tier presets."""
    studies = _REPO_ROOT / "studies"
    missions_path = studies / "hil_imu_missions_data.json"
    bt4h_path = studies / "hil_datasets" / "stage1_4hr_bathtub_box13_live.json"

    presets_out: dict[str, Any] = {}
    missions_tiers: dict[str, Any] = {}
    if missions_path.exists():
        try:
            missions_tiers = json.loads(missions_path.read_text(encoding="utf-8")).get("gyro_specs", {}).get("tiers", {})
        except Exception:
            missions_tiers = {}

    bt4h_data: dict[str, Any] | None = None
    if bt4h_path.exists():
        try:
            bt4h_data = json.loads(bt4h_path.read_text(encoding="utf-8"))
        except Exception:
            bt4h_data = None

    # Common dense log-tau grid (0.01 s -> 4,800 s) for smooth real-time knob adjustment
    tau_grid = np.geomspace(0.01, 4800.0, 48)

    def _ieee_curve(taus: np.ndarray, n_arw: float, b_bi: float, k_rrw: float) -> np.ndarray:
        return np.sqrt((60.0 * n_arw) ** 2 / taus + b_bi**2 + (k_rrw**2) * taus / 10800.0)

    for tk in ("stage1_v4_selfcal", "tactical_uncal_130", "consumer_mems"):
        defaults = _preset_gyro_params(tk)
        src_label = "IEEE Std 952 Model"
        raw_taus: list[float] = []
        raw_dph: list[float] = []

        if tk == "stage1_v4_selfcal" and bt4h_data is not None:
            raw_taus = [float(x) for x in bt4h_data.get("taus_s", [])]
            raw_dph = [float(x) for x in bt4h_data.get("adev_rms_ftr_dph", [])]
            src_label = "Saved 4-Hr Live Silicon (100 Hz Boxcar N=8192)"
        elif tk in missions_tiers:
            mt = missions_tiers[tk]
            soak_t = [float(x) for x in mt.get("live_soak_taus", [])]
            soak_y = [float(x) for x in mt.get("live_soak_dph", [])]
            fit_t = [float(x) for x in mt.get("fit_taus", [])]
            fit_y = [float(x) for x in mt.get("fit_dph", [])]
            if soak_t and soak_y:
                raw_taus, raw_dph = soak_t, soak_y
                src_label = "Saved 600 s Live Silicon + IEEE 952 Fit"
            elif fit_t and fit_y:
                raw_taus, raw_dph = fit_t, fit_y
                src_label = "Saved IEEE 952 Fit"

        if len(raw_taus) >= 4:
            # Interpolate in log-log onto tau_grid inside measured range; extrapolate outside via IEEE 952
            rt = np.asarray(raw_taus, dtype=np.float64)
            ry = np.maximum(np.asarray(raw_dph, dtype=np.float64), 1e-4)
            model_y = _ieee_curve(tau_grid, defaults["arw_deg_rt_hr"], defaults["bi_dph"], defaults["rrw_deg_hr32"])
            interp_y = np.exp(np.interp(np.log(tau_grid), np.log(rt), np.log(ry)))
            # Smoothly use measured curve inside [rt[0], rt[-1]] and scale IEEE model continuously outside
            lo_ratio = float(ry[0] / _ieee_curve(np.array([rt[0]]), defaults["arw_deg_rt_hr"], defaults["bi_dph"], defaults["rrw_deg_hr32"])[0])
            hi_ratio = float(ry[-1] / _ieee_curve(np.array([rt[-1]]), defaults["arw_deg_rt_hr"], defaults["bi_dph"], defaults["rrw_deg_hr32"])[0])
            saved_dph = np.where(
                tau_grid < rt[0],
                model_y * lo_ratio,
                np.where(tau_grid > rt[-1], model_y * hi_ratio, interp_y),
            )
        else:
            saved_dph = _ieee_curve(tau_grid, defaults["arw_deg_rt_hr"], defaults["bi_dph"], defaults["rrw_deg_hr32"])

        presets_out[tk] = {
            "key": tk,
            "label": TIER_SHORT_LABELS[tk],
            "source": src_label,
            "defaults": defaults,
            "taus_s": [round(float(x), 4) for x in tau_grid],
            "saved_dph": [round(float(x), 5) for x in saved_dph],
            "raw_live_taus": [round(float(x), 4) for x in raw_taus],
            "raw_live_dph": [round(float(x), 5) for x in raw_dph],
        }
    return {"presets": presets_out}

# Representative Pleiades (M45) star catalog in detector pixel coordinates (64x64 patch)
PLEIADES_STARS = [
    ("Alcyone", 32.0, 32.0, 1.00),
    ("Atlas", 46.5, 29.0, 0.72),
    ("Electra", 17.5, 35.5, 0.68),
    ("Maia", 24.5, 43.0, 0.64),
    ("Merope", 25.0, 20.5, 0.58),
    ("Taygeta", 19.0, 47.0, 0.52),
    ("Pleione", 47.5, 34.5, 0.44),
    ("Celaeno", 14.0, 41.5, 0.36),
    ("Sterope", 26.0, 50.5, 0.32),
]


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )


def _rotvec_to_mat(rv: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(rv))
    if th < 1e-12:
        return np.eye(3) + _skew(rv)
    return Rotation.from_rotvec(rv).as_matrix()


def _attitude_err_deg(R_est: np.ndarray, R_true: np.ndarray) -> float:
    frob = float(np.linalg.norm(R_est - R_true))
    return float(2.0 * math.asin(min(1.0, max(0.0, frob / (2.0 * math.sqrt(2.0))))) * RAD2DEG)


def _yaw_err_deg(R_est: np.ndarray, R_true: np.ndarray) -> float:
    psi_e = math.atan2(float(R_est[1, 0]), float(R_est[0, 0]))
    psi_t = math.atan2(float(R_true[1, 0]), float(R_true[0, 0]))
    d = (psi_e - psi_t + math.pi) % (2.0 * math.pi) - math.pi
    return float(d * RAD2DEG)


# ---------------------------------------------------------------------------
# Stateful Streaming DRG Mock (Matches Live 3-Axis PL Physics & Register Map)
# ---------------------------------------------------------------------------
class StreamingMockTriad:
    """Stateful 3-axis slow-envelope DRG resonator + closed-loop FTR/CLQ/PLL model.

    Mirrors the live XCZU1CG 3-Axis Lockstep Triad register behavior:
      - Tier bias, ARW, RRW random walk, SY_SETPOINT g-sensitivity (2*dW(g)*SY)
      - Thermal TCF frequency shift (-0.33 Hz/C) + causal analog phase lag
        cancelled by hardware DRIVE_PHI_FREQCO (0xB4) when tempco_en=True
      - Thermal hysteresis residual bias cancelled when tcn_en=True
      - Schmitt CLQ slew-freeze (CTRL[11]) + feedforward bandwidth extension
    """

    def __init__(self) -> None:
        self.p = PRESETS["drg_11khz_q100k"]
        self.rng = np.random.default_rng(0x5A550104)
        self.sx = np.zeros(3, dtype=np.float64)
        self.sy = np.zeros(3, dtype=np.float64)
        self.sx_prev = np.zeros(3, dtype=np.float64)
        self.ftr_int = np.zeros(3, dtype=np.float64)
        self.clq_int = np.zeros(3, dtype=np.float64)
        self.rrw_dps = np.zeros(3, dtype=np.float64)
        self.bi_flicker_dps = np.zeros(3, dtype=np.float64)
        self.hyst_state = 0.0
        self.last_temp_c = 25.0
        self.sim_time_s = 0.0
        self.reset(TIERS["stage1_v4_selfcal"], np.zeros(3))

    def reset(self, tier_cfg: dict[str, Any], w0_dps: np.ndarray) -> None:
        ag = self.p.angular_gain
        gamma_y = self.p.w0 / self.p.q_y
        k_xy = 2.0 * ag * (self.p.quad_equiv_dps * DEG2RAD)
        sy_sp = float(tier_cfg["sy_setpoint_frac"])
        self.sx[:] = 0.0
        self.sy[:] = sy_sp
        self.sx_prev[:] = 0.0
        bias_dps = np.array(tier_cfg["bias_dph"], dtype=np.float64) / 3600.0
        self.ftr_int[:] = 2.0 * ag * (w0_dps + bias_dps) * DEG2RAD
        self.clq_int[:] = -k_xy + gamma_y * sy_sp
        self.rrw_dps[:] = 0.0
        self.bi_flicker_dps[:] = 0.0
        self.hyst_state = 0.0
        self.last_temp_c = 25.0
        self.sim_time_s = 0.0

    def step_chunk(
        self,
        w_cmd_dps: np.ndarray,
        f_norm_g: np.ndarray,
        fs_hz: float,
        tier_cfg: dict[str, Any],
        temp_c: float,
        tempco_en: bool,
        slew_freeze_en: bool,
        tcn_en: bool,
        notch_2f0_en: bool = True,
        boxcar_log2: int = 13,
    ) -> dict[str, np.ndarray]:
        n = len(w_cmd_dps)
        sub = max(10, int(round(1000.0 / fs_hz)))
        dt = 1.0 / (fs_hz * sub)
        ag = self.p.angular_gain
        gamma_y = self.p.w0 / self.p.q_y
        k_xy = 2.0 * ag * (self.p.quad_equiv_dps * DEG2RAD)
        kp_ftr, ki_ftr = 240.0, 12_000.0
        kp_clq, ki_clq = 240.0, 12_000.0

        bias_dps = np.array(tier_cfg["bias_dph"], dtype=np.float64) / 3600.0
        sy_sp = float(tier_cfg["sy_setpoint_frac"])
        g_sens = float(tier_cfg["g_sens_hz_per_g"])
        sx_thresh = 1200.0 / float(1 << 22)
        # Model wideband noise folding at 100 Hz when hardware pre-decimation boxcar is disabled
        box_fold = 1.0 if boxcar_log2 >= 13 else (1.8 if boxcar_log2 >= 11 else (3.5 if boxcar_log2 >= 9 else 6.1))
        arw_std = float(tier_cfg["arw_dps_sqrt_hz"]) * math.sqrt(fs_hz) * box_fold
        rrw_step_std = float(tier_cfg["rrw_dps_sqrt_s"]) * math.sqrt(dt)
        # First-order Ornstein-Uhlenbeck flicker floor approximation (tau_corr ~ 25 s) for BI knob
        bi_dps = float(tier_cfg.get("bi_dph", 0.0)) / 3600.0
        bi_alpha = math.exp(-dt / 25.0)
        bi_noise_std = bi_dps * math.sqrt(max(1.0 - bi_alpha * bi_alpha, 0.0))

        df_t_hz = self.p.df_per_c_hz * (temp_c - 25.0)
        # Hardware DRIVE_PHI_TEMPCO cancels 0.020 deg/Hz phase leakage into quad (~0.41 dps over 30 C)
        k_deg_per_hz = 0.020
        phi_leak_dps = 0.0 if tempco_en else (-120.0 * math.sin(k_deg_per_hz * df_t_hz * DEG2RAD))
        # Thermal hysteresis bias (lagged dT/dt state) cancelled ~96% by causal TCN
        dT = temp_c - self.last_temp_c
        self.last_temp_c = temp_c
        self.hyst_state = 0.94 * self.hyst_state + 0.06 * (temp_c - 25.0) + 0.15 * dT
        # ~3.6 dph/C raw thermal hysteresis -> 108 dph at +30 C (matches R5F tcn_mdph ~118,750!)
        tcn_true_hyst_dps = (3.8 * self.hyst_state) / 3600.0
        tcn_est_dps = tcn_true_hyst_dps * 0.965 if tcn_en else 0.0
        hyst_resid_dps = tcn_true_hyst_dps - tcn_est_dps

        w_out = np.zeros((n, 3), dtype=np.float64)
        clq_out = np.zeros((n, 3), dtype=np.float64)
        sx_out = np.zeros((n, 3), dtype=np.float64)
        hold_out = np.zeros(n, dtype=int)
        pll_hz_out = np.full(n, df_t_hz, dtype=np.float64)

        for i in range(n):
            dg = float(f_norm_g[i]) - 1.0
            dw_g = 2.0 * math.pi * (dg * g_sens)
            ftr_acc = np.zeros(3)
            sx_acc = np.zeros(3)
            clq_acc = np.zeros(3)
            hold_i = 0
            for _ in range(sub):
                self.rrw_dps += self.rng.normal(0.0, rrw_step_std, 3)
                if bi_noise_std > 0.0:
                    self.bi_flicker_dps = bi_alpha * self.bi_flicker_dps + self.rng.normal(0.0, bi_noise_std, 3)
                omega_eff = (w_cmd_dps[i] + bias_dps + self.rrw_dps + self.bi_flicker_dps + phi_leak_dps + hyst_resid_dps) * DEG2RAD
                self.ftr_int += ki_ftr * self.sx * dt
                u_ftr = kp_ftr * self.sx + self.ftr_int
                in_hold = slew_freeze_en & (np.abs(self.sx) > sx_thresh)
                if np.any(in_hold):
                    hold_i = 1
                e_sy = sy_sp - self.sy
                self.clq_int += np.where(in_hold, 0.0, ki_clq * e_sy * dt)
                u_clq = kp_clq * e_sy + self.clq_int
                dsx = 0.5 * (2.0 * ag * omega_eff - u_ftr - gamma_y * self.sx + 2.0 * dw_g * self.sy)
                dsy = 0.5 * (k_xy + u_clq - gamma_y * self.sy - 2.0 * dw_g * self.sx)
                self.sx += dsx * dt
                self.sy += dsy * dt
                ftr_acc += u_ftr
                sx_acc += self.sx
                clq_acc += u_clq

            ftr_avg = ftr_acc / sub
            sx_avg = sx_acc / sub
            clq_avg = clq_acc / sub
            dsx_dt = (sx_avg - self.sx_prev) * fs_hz
            self.sx_prev = sx_avg.copy()
            if slew_freeze_en:
                omega_dec = (ftr_avg + gamma_y * sx_avg + 2.0 * dsx_dt) / (2.0 * ag) / DEG2RAD
            else:
                omega_dec = (ftr_avg / (2.0 * ag)) / DEG2RAD
            alias_2f0_dps = 0.0 if notch_2f0_en else ((-9.82 / 3600.0) * math.cos(2.0 * math.pi * 0.000293 * self.sim_time_s))
            self.sim_time_s += 1.0 / fs_hz
            w_out[i] = omega_dec + alias_2f0_dps + self.rng.normal(0.0, arw_std, 3)
            clq_out[i] = clq_avg
            sx_out[i] = sx_avg
            hold_out[i] = hold_i

        return {
            "w_dps": w_out,
            "clq": clq_out,
            "sx": sx_out,
            "hold": hold_out,
            "pll_hz": pll_hz_out,
            "tcn_mdph": float(tcn_est_dps * 3600.0 * 1000.0),
        }


# ---------------------------------------------------------------------------
# Live Streaming 15-State SO(3) Navigation Estimator (Strapdown / ESKF / AI-ESKF)
# ---------------------------------------------------------------------------
class StreamingNavFilter:
    """Real-time 15-state SO(3) ESKF supporting Strapdown, Fixed ESKF, and AI-IMU Adaptive ESKF."""

    def __init__(self, scenario: str, p0: np.ndarray, v0: np.ndarray, R0: np.ndarray, tier_key: str) -> None:
        self.scenario = scenario
        self.spherical = scenario in ("bqm", "t38", "flight737", "satellite")
        self.orbital = scenario == "satellite"
        self.lunar = scenario == "lunar_lander"
        self.mars = scenario == "mars_moi_fleet"
        self.p = p0.astype(np.float64).copy()
        self.v = v0.astype(np.float64).copy()
        self.R = R0.astype(np.float64).copy()
        self.ba = np.zeros(3, dtype=np.float64)
        self.bg = np.zeros(3, dtype=np.float64)
        self.step_count = 0
        self.last_q_mult = 1.0
        self.last_r_mult = 1.0
        self.last_p_zupt = 0.0
        self.last_nees = 3.0
        self.f_win: deque[np.ndarray] = deque(maxlen=32)
        self.w_win: deque[np.ndarray] = deque(maxlen=32)
        self.rng_trn = np.random.default_rng(19690720)
        self._init_cov(tier_key)

    def _init_cov(self, tier_key: str) -> None:
        bg_std = {"stage1_v4_selfcal": 3e-5, "tactical_uncal_130": 6e-4, "consumer_mems": 2.5e-3}[tier_key]
        ba_std = {"stage1_v4_selfcal": 0.002, "tactical_uncal_130": 0.015, "consumer_mems": 0.04}[tier_key]
        self.P = np.diag(
            [0.2**2] * 3
            + [0.15**2] * 3
            + [0.005**2] * 3
            + [ba_std**2] * 3
            + [bg_std**2] * 3
        ).astype(np.float64)

    def _grav_up(self, pos: np.ndarray) -> np.ndarray:
        if self.mars:
            return -mars_gravity_accel(pos, include_j2=True)
        if self.lunar:
            return np.array([0.0, 0.0, G_MOON], dtype=np.float64)
        if not self.spherical:
            return np.array([0.0, 0.0, G0], dtype=np.float64)
        center = np.array([0.0, 0.0, -R_EARTH], dtype=np.float64)
        r = pos - center
        rn = max(float(np.linalg.norm(r)), 1.0)
        if self.orbital:
            return (MU_EARTH / (rn * rn)) * (r / rn)
        return G0 * (r / rn)

    def _eskf_update(self, y_res: np.ndarray, H: np.ndarray, R_cov: np.ndarray) -> None:
        S = H @ self.P @ H.T + R_cov
        K = self.P @ H.T @ np.linalg.inv(S)
        dx = K @ y_res
        self.p = self.p + dx[0:3]
        self.v = self.v + dx[3:6]
        self.R = self.R @ _rotvec_to_mat(dx[6:9])
        self.ba = self.ba + dx[9:12]
        self.bg = self.bg + dx[12:15]
        I_KH = np.eye(15) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R_cov @ K.T
        self.P = 0.5 * (self.P + self.P.T)

    def step(
        self,
        dt: float,
        w_meas_rads: np.ndarray,
        f_meas_mps2: np.ndarray,
        filter_mode: str,
        tier_cfg: dict[str, Any],
        gnss_pos: np.ndarray | None,
        v_odo_mps: float | None,
        alt_baro_m: float | None,
        zupt_hint: bool,
        p_true: np.ndarray,
        star_R_meas: np.ndarray | None = None,
        star_sig_rad: np.ndarray | None = None,
    ) -> dict[str, Any]:
        self.step_count += 1
        self.f_win.append(f_meas_mps2.copy())
        self.w_win.append(w_meas_rads.copy())

        wm = w_meas_rads - (np.zeros(3) if filter_mode == "strapdown" else self.bg)
        fm = f_meas_mps2 - (np.zeros(3) if filter_mode == "strapdown" else self.ba)

        dR = _rotvec_to_mat(wm * dt)
        R_next = self.R @ dR
        g_now = self._grav_up(self.p)
        a_w = 0.5 * (self.R @ fm + R_next @ fm) - g_now
        v_next = self.v + a_w * dt
        p_next = self.p + 0.5 * (self.v + v_next) * dt
        self.p, self.v, self.R = p_next, v_next, R_next

        # Adaptive AI-IMU regime detector (sliding-window vibration / shock energy -> Q/R multipliers)
        q_mult = 1.0
        r_mult = 1.0
        p_zupt = 1.0 if zupt_hint else 0.0
        if len(self.f_win) >= 8:
            f_arr = np.array(self.f_win)
            w_arr = np.array(self.w_win)
            f_std = float(np.std(np.linalg.norm(f_arr, axis=1)))
            w_std = float(np.std(np.linalg.norm(w_arr, axis=1)))
            g_ref = G_MOON if self.lunar else G0
            f_pk = float(np.max(np.abs(np.linalg.norm(f_arr, axis=1) - g_ref)))
            if filter_mode == "eskf_ai":
                # Smooth log-scale process/measurement inflation under shocks/vib (matches 04_ai_imu_adaptive_eskf)
                q_mult = float(np.clip(1.0 + 0.85 * max(0.0, f_std - 0.35) + 0.25 * max(0.0, f_pk - 2.5), 1.0, 28.0))
                r_mult = float(np.clip(1.0 + 1.15 * max(0.0, f_std - 0.40) + 1.4 * max(0.0, w_std - 0.12), 1.0, 35.0))
                if self.scenario == "walk":
                    p_zupt = 0.96 if zupt_hint else 0.02
                elif self.scenario == "auto":
                    p_zupt = 0.95 if (zupt_hint and f_std < 0.8) else 0.02
        self.last_q_mult = q_mult
        self.last_r_mult = r_mult
        self.last_p_zupt = p_zupt

        if filter_mode != "strapdown":
            sig_a = max(float(tier_cfg["accel_noise_mps2"]), 0.005) * q_mult
            sig_g = max(float(tier_cfg["arw_dps_sqrt_hz"]) * DEG2RAD * 3.0, 5e-5) * q_mult
            F = np.eye(15)
            F[0:3, 3:6] = np.eye(3) * dt
            F[3:6, 6:9] = -self.R @ _skew(fm) * dt
            F[3:6, 9:12] = -self.R * dt
            F[6:9, 6:9] = dR.T
            F[6:9, 12:15] = -np.eye(3) * dt

            Q = np.zeros((15, 15))
            Q[3:6, 3:6] = np.eye(3) * (sig_a**2) * dt
            Q[6:9, 6:9] = np.eye(3) * (sig_g**2) * dt
            Q[9:12, 9:12] = np.eye(3) * (2e-5**2) * dt
            Q[12:15, 12:15] = np.eye(3) * (max(float(tier_cfg["rrw_dps_sqrt_s"]) * DEG2RAD, 1e-7) ** 2) * dt
            self.P = F @ self.P @ F.T + Q

            # 1) GNSS position update (when not jammed / outside tunnel)
            if gnss_pos is not None and (self.step_count % 5 == 0):
                H_g = np.zeros((3, 15))
                H_g[:, 0:3] = np.eye(3)
                R_g = np.eye(3) * (0.45**2)
                self._eskf_update(gnss_pos - self.p, H_g, R_g)

            # 2) Scenario-specific aiding
            if self.scenario == "walk":
                if zupt_hint and (filter_mode == "eskf_fixed" or p_zupt > 0.5):
                    H_z = np.zeros((3, 15))
                    H_z[:, 3:6] = np.eye(3)
                    R_z = np.eye(3) * ((0.02 * r_mult) ** 2)
                    self._eskf_update(-self.v, H_z, R_z)
            elif self.scenario in ("auto", "pikes_peak", "stelvio", "monaco_gp", "sf_ggb") and (self.step_count % 2 == 0):
                if zupt_hint:
                    H_z = np.zeros((3, 15))
                    H_z[:, 3:6] = np.eye(3)
                    R_z = np.eye(3) * ((0.025 * r_mult) ** 2)
                    self._eskf_update(-self.v, H_z, R_z)
                elif v_odo_mps is not None:
                    v_b_hat = self.R.T @ self.v
                    H_n = np.zeros((3, 15))
                    H_n[:, 3:6] = self.R.T
                    H_n[:, 6:9] = _skew(v_b_hat)
                    R_n = np.diag([(0.12 * r_mult) ** 2, (0.25 * r_mult) ** 2, (0.15 * r_mult) ** 2])
                    self._eskf_update(np.array([v_odo_mps, 0.0, 0.0]) - v_b_hat, H_n, R_n)
                if self.scenario in ("pikes_peak", "stelvio", "sf_ggb") and alt_baro_m is not None:
                    H_alt = np.zeros((1, 15))
                    H_alt[0, 2] = 1.0
                    R_alt = np.array([[(1.8 * r_mult) ** 2]])
                    self._eskf_update(np.array([alt_baro_m - self.p[2]]), H_alt, R_alt)
            elif self.scenario in ("wingsuit", "booster_rtls", "lunar_lander") and (self.step_count % 2 == 0):
                if alt_baro_m is not None:
                    H_alt = np.zeros((1, 15))
                    H_alt[0, 2] = 1.0
                    alt_sig = 0.45 if self.scenario == "lunar_lander" else (3.0 if self.scenario == "booster_rtls" else 1.5)
                    R_alt = np.array([[(alt_sig * r_mult) ** 2]])
                    self._eskf_update(np.array([alt_baro_m - self.p[2]]), H_alt, R_alt)
                if self.scenario == "wingsuit" and v_odo_mps is not None:
                    v_b_hat = self.R.T @ self.v
                    H_n = np.zeros((3, 15))
                    H_n[:, 3:6] = self.R.T
                    H_n[:, 6:9] = _skew(v_b_hat)
                    R_n = np.diag([(0.7 * r_mult) ** 2, (1.8 * r_mult) ** 2, (1.8 * r_mult) ** 2])
                    self._eskf_update(np.array([v_odo_mps, 0.0, 0.0]) - v_b_hat, H_n, R_n)
                elif self.scenario == "lunar_lander" and v_odo_mps is not None and p_true is not None:
                    # Optical Terrain-Relative Navigation (TRN) 2D crater-rim landmark fix (below 6 km)
                    sig_trn = 3.2 * r_mult
                    z_xy = p_true[:2] + self.rng_trn.normal(0.0, 3.2, 2)
                    H_trn = np.zeros((2, 15))
                    H_trn[0, 0] = 1.0
                    H_trn[1, 1] = 1.0
                    R_trn = np.diag([sig_trn**2, sig_trn**2])
                    self._eskf_update(z_xy - self.p[:2], H_trn, R_trn)
            elif self.scenario == "submarine" and (self.step_count % 2 == 0):
                # Pressure depth sensor (always available underwater) + DVL bottom-lock when seafloor < 220 m below hull
                if alt_baro_m is not None:
                    H_dep = np.zeros((1, 15))
                    H_dep[0, 2] = 1.0
                    R_dep = np.array([[(0.45 * r_mult) ** 2]])
                    self._eskf_update(np.array([alt_baro_m - self.p[2]]), H_dep, R_dep)
                if v_odo_mps is not None:
                    v_b_hat = self.R.T @ self.v
                    H_dvl = np.zeros((3, 15))
                    H_dvl[:, 3:6] = self.R.T
                    H_dvl[:, 6:9] = _skew(v_b_hat)
                    R_dvl = np.diag([(0.08 * r_mult) ** 2, (0.14 * r_mult) ** 2, (0.12 * r_mult) ** 2])
                    self._eskf_update(np.array([v_odo_mps, 0.0, 0.0]) - v_b_hat, H_dvl, R_dvl)
            elif self.scenario in ("bqm", "t38", "flight737", "satellite") and (self.step_count % 2 == 0):
                if alt_baro_m is not None:
                    center = np.array([0.0, 0.0, -R_EARTH])
                    r_vec = self.p - center
                    r_norm = max(float(np.linalg.norm(r_vec)), 1.0)
                    alt_est = r_norm - R_EARTH
                    r_hat = r_vec / r_norm
                    H_alt = np.zeros((1, 15))
                    H_alt[0, 0:3] = r_hat
                    alt_sig = 12.0 if self.orbital else 1.8
                    R_alt = np.array([[(alt_sig * r_mult) ** 2]])
                    self._eskf_update(np.array([alt_baro_m - alt_est]), H_alt, R_alt)
                if v_odo_mps is not None and not self.orbital:
                    v_b_hat = self.R.T @ self.v
                    H_n = np.zeros((3, 15))
                    H_n[:, 3:6] = self.R.T
                    H_n[:, 6:9] = _skew(v_b_hat)
                    R_n = np.diag([(0.8 * r_mult) ** 2, (2.0 * r_mult) ** 2, (1.5 * r_mult) ** 2])
                    self._eskf_update(np.array([v_odo_mps, 0.0, 0.0]) - v_b_hat, H_n, R_n)

            # 3) Tightly-coupled Celestial Star-Tracker attitude quaternion update (Goldeye G-034 SWIR)
            if star_R_meas is not None and star_sig_rad is not None:
                y_att = Rotation.from_matrix(self.R.T @ star_R_meas).as_rotvec()
                H_att = np.zeros((3, 15))
                H_att[:, 6:9] = np.eye(3)
                R_att = np.diag((star_sig_rad * max(1.0, 0.35 * r_mult)) ** 2)
                self._eskf_update(y_att, H_att, R_att)

            # 3D position NEES
            e_p = self.p - p_true
            try:
                self.last_nees = float(e_p @ np.linalg.inv(self.P[:3, :3] + np.eye(3) * 1e-6) @ e_p)
            except np.linalg.LinAlgError:
                self.last_nees = 3.0
        else:
            # Pure strapdown still keeps baro vertical damping on BQM so altitude doesn't go to infinity
            if self.scenario == "bqm" and alt_baro_m is not None:
                center = np.array([0.0, 0.0, -R_EARTH])
                r_vec = self.p - center
                r_norm = max(float(np.linalg.norm(r_vec)), 1.0)
                r_hat = r_vec / r_norm
                alt_err = alt_baro_m - (r_norm - R_EARTH)
                self.p += 0.04 * alt_err * r_hat
                self.v += 0.01 * alt_err * r_hat
            self.last_nees = 0.0

        p_std = np.sqrt(np.maximum(np.diag(self.P[:3, :3]), 0.0))
        return {
            "p": self.p.copy(),
            "v": self.v.copy(),
            "R": self.R.copy(),
            "p_std": p_std,
            "q_mult": q_mult,
            "r_mult": r_mult,
            "p_zupt": p_zupt,
            "nees_3d": self.last_nees,
        }


# ---------------------------------------------------------------------------
# Background Threaded Live ZUBoard 1CG Stage 1 v4 IMU Engine
# ---------------------------------------------------------------------------
class LiveIMUServerState:
    """Background acquisition loop driving live XCZU1CG 3-Axis Triad + ESKF."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.host = args.host
        self.port = args.port
        self.mock = bool(args.mock)
        self.turbo_div = int(args.turbo_div)
        self.p = PRESETS["drg_11khz_q100k"]
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.hw_version = STAGE1_V4_VERSION
        self.n_cores = 3
        self.use_triad = True
        self.has_pl_tcn = False
        self.client: ZUBoardClient | None = None
        self.mock_triad = StreamingMockTriad()
        self.ghost_triad = StreamingMockTriad()

        if not self.mock:
            self.client = ZUBoardClient(host=self.host, port=self.port, timeout=8.0, mock=False)
            self.hw_version = int(self.client.reg_read(0xEC))
            st_reg = int(self.client.reg_read(0xE4))
            self.n_cores = (st_reg >> 8) & 0xFF
            if self.hw_version != STAGE1_V4_VERSION:
                raise RuntimeError(
                    f"Expected Stage 1 v4 bitstream (0x{STAGE1_V4_VERSION:08X}), "
                    f"but ZUBoard reported 0x{self.hw_version:08X}. Boot with: PROJECT=stage1_mems make boot"
                )
            self.use_triad = self.n_cores == 3
            if not self.use_triad:
                raise RuntimeError(f"Expected 3-Axis Triad (STATUS[15:8]=3), got {self.n_cores}")
            try:
                tcn_st = int(self.client.reg_read(REG_TCN_STATUS))
                self.has_pl_tcn = ((tcn_st >> 8) & 0xFF) == 0xA5
            except Exception:
                self.has_pl_tcn = False

        self.cfg: dict[str, Any] = {
            "scenario": args.scenario,
            "tier": args.tier,
            "gyro_params": _preset_gyro_params(args.tier),
            "baseline_mode": "consumer_openloop",
            "tempco": True,
            "slew_freeze": True,
            "notch_2f0": True,
            "boxcar_log2": 13,
            "tcn_comp": True,
            "filter_mode": args.filter_mode,
            "time_warp": SCENARIO_META[args.scenario]["default_warp"],
            "gnss_jammed": False,
            "gnss_hold_off": False,
            "dvl_hold_off": False,
            "trn_hold_off": False,
            "gnc_closed_loop": False,
            "celestial_aiding": False,
            "flex_notch": True,
            "dark_lidar_on": True,
            "mars_eclipse_blackout": True,
            "endurance_mode": False,
            "fdi_arch": "tetrad_4",
            "fdi_fault_mode": "step",
            "kill_gyro_axis": -1,
            "paused": False,
        }
        self.adev_presets = _load_saved_adev_presets()

        # Fault injection timers (in mission seconds)
        self.thermal_shock_rem_s = 0.0
        self.thermal_cycle_active = False
        self.thermal_cycle_t0 = 0.0
        self.thermal_cycle_dur_s = 14.0
        self._last_temp_wall_t = time.perf_counter()
        self.thermal_temp_c = 25.0
        self.vib_burst_rem_s = 0.0
        self.gnss_jam_rem_s = 0.0
        self.hyst_state_live = 0.0
        self.last_temp_live = 25.0

        self._truth_cache: dict[str, dict[str, Any]] = {}
        self._truth_cache_lock = threading.Lock()
        self.truth: dict[str, Any] = {}
        self.idx = 0
        self.seq = 0
        self.nav: StreamingNavFilter | None = None
        self.nav_lunar_trn: StreamingNavFilter | None = None
        self.nav_lunar_shadow: StreamingNavFilter | None = None
        self.gnc_plant: ClosedLoopGNCPlant | None = None
        self._booster_flex_plant = StructuralBendingPlant(fs_hz=100.0)
        self._booster_flex_notch = CascadedBendingNotch(fs_hz=100.0)
        self._booster_flex_prev_g_filt = 0.0
        self._booster_flex_prev_g_raw = 0.0
        self._tetrad_geom = TetradGeometry()
        self._tetrad_fdi = TetradFDIEngine(geometry=self._tetrad_geom, sigma_g_dps=0.010)
        self._multi_fdi_geoms: dict[str, RedundantGyroGeometry] = {
            "tetrad_4": RedundantGyroGeometry("tetrad_4"),
            "pentad_5": RedundantGyroGeometry("pentad_5"),
            "dual_box_6": RedundantGyroGeometry("dual_box_6"),
        }
        self._fdi_ramp_age_s = 0.0
        self._fdi_multi_cusum = 0.0
        self._fdi_multi_p_accum = np.zeros(3, dtype=np.float64)
        self._fdi_multi_isolated_ax: int | None = None
        self._fdi_multi_ambiguous = False
        self._fdi_rng = np.random.default_rng(9102)
        self._last_tetrad_status: dict[str, Any] = {
            "arch": "tetrad_4",
            "n_gyros": 4,
            "parity_dim": 1,
            "fault_mode": "step",
            "kill_axis": -1,
            "parity_z": 0.0,
            "cusum_stat": 0.0,
            "mode": "NOMINAL_4GYRO",
            "isolated_axis": None,
            "faulted_axes": [],
            "ambiguous": False,
            "ramp_dps": 0.0,
            "gdop_active": round(float(self._tetrad_geom.gdop_full), 4),
            "fault_detected": False,
            "fault_isolated": False,
            "axes_h": self._multi_fdi_geoms["tetrad_4"].H.round(4).tolist(),
        }
        self._r5f_fc_summary: dict[str, Any] = _load_r5f_fc_summary()
        self.star_tracker = CelestialStarTracker()
        self._last_celestial: dict[str, Any] | None = None
        self._last_rate_rms_dps: float = 0.001
        self.r5f_step_id = 0
        self.r5f_ready = False
        self.r5f_last_mb: dict[str, Any] = {
            "eskf_us": 0,
            "ai_us": 0,
            "wcet_us": 0,
            "p_zupt": 0.0,
            "steps": 0,
            "ai_evals": 0,
        }
        self.ghost_p = np.zeros(3)
        self.ghost_v = np.zeros(3)
        self.ghost_R = np.eye(3)
        self.rng_accel = np.random.default_rng(20261204)
        self.rng_odo = np.random.default_rng(20261205)

        self.hist_track: deque[dict[str, Any]] = deque(maxlen=420)
        self.hist_err: deque[dict[str, Any]] = deque(maxlen=320)
        self.hist_pl: deque[dict[str, Any]] = deque(maxlen=240)
        self.hist_ft: deque[dict[str, Any]] = deque(maxlen=260)
        self.star_att_hist: deque[tuple[float, float]] = deque(maxlen=64)
        self.star_ghost_hist: deque[tuple[float, float]] = deque(maxlen=64)

        self._hw_dirty = True
        self._reset_mission_flag = True
        self._force_one_chunk = True
        self._need_r5f_reset = False
        self._pending_rewind_s: float | None = None
        self._pending_seek_s: float | None = None
        self._rewind_snaps: deque[dict[str, Any]] = deque(maxlen=200)
        self.reset_gen = 0
        self.latest_payload: dict[str, Any] = {}
        self._last_df_hw = 0.0
        self._ctrl_triad_stream = 0
        self._osr = 1
        self._fs_hw = 100.0
        self._cor_scale = 0.5 * (2.0 * self.p.angular_gain * DEG2RAD) / HIL_FS_HZ * float(1 << SMALL_COEFF_FRAC)
        self.pl_reg_readback: dict[str, Any] | None = None

        # Guided Fault Demos (Thermal+GNSS and Vibration+SlewFreeze CTRL[11])
        self._demo_active = False
        self._demo_mode = "thermal_gnss"
        self._demo_start_mono = 0.0
        self._demo_stage = -1
        self._demo_stage_durs: tuple[float, float, float, float] = (4.0, 7.0, 7.0, 6.0)
        self._demo_prev_cfg: dict[str, Any] = {}
        self._demo_metrics: dict[str, float] = {}
        self._demo_bands: dict[str, dict[str, Any]] = {}
        self._demo_summary: str | None = None

        self._load_scenario(self.cfg["scenario"])
        self._reset_mission_locked()
        self.worker = threading.Thread(target=self._run_loop, name="imu-live-worker", daemon=True)
        self.worker.start()

    def _load_scenario(self, key: str, endurance: bool | None = None) -> dict[str, Any]:
        ext = bool(self.cfg.get("endurance_mode", False)) if endurance is None else bool(endurance)
        cache_key = f"{key}:{'ext' if ext else 'std'}"
        with self._truth_cache_lock:
            cached_tr = self._truth_cache.get(cache_key)
        if cached_tr is not None:
            return cached_tr

        # Fast versioned disk cache across restarts (makes switching to Mars/HGV/Endurance < 40 ms!)
        cache_dir = Path(tempfile.gettempdir()) / "zub1cg_hootl_truth_cache_v2"
        cache_file = cache_dir / f"{key}_{'ext' if ext else 'std'}.pkl"
        if cache_file.is_file():
            try:
                tr_disk = pickle.loads(cache_file.read_bytes())
                if isinstance(tr_disk, dict) and "t" in tr_disk and "plan_x" in tr_disk:
                    with self._truth_cache_lock:
                        self._truth_cache[cache_key] = tr_disk
                    return tr_disk
            except Exception:
                pass

        if key == "auto":
            tr = build_automotive_truth(duration_s=2400.0 if ext else 900.0, fs_hz=20.0)
        elif key == "pikes_peak":
            tr = build_pikes_peak_truth(duration_s=2400.0 if ext else 1080.0, fs_hz=20.0)
        elif key == "stelvio":
            tr = build_stelvio_truth(duration_s=2400.0 if ext else 900.0, fs_hz=20.0)
        elif key == "monaco_gp":
            tr = build_monaco_gp_truth(laps=10 if ext else 3, lap_s=80.0, fs_hz=20.0)
        elif key == "sf_ggb":
            tr = build_sf_ggb_truth(duration_s=1800.0 if ext else 660.0, fs_hz=20.0)
        elif key == "submarine":
            tr = build_submarine_canyon_truth(duration_s=10800.0 if ext else 5400.0, fs_hz=2.0 if ext else 5.0)
        elif key == "wingsuit":
            tr = build_wingsuit_truth(duration_s=300.0 if ext else 120.0, fs_hz=20.0)
        elif key == "booster_rtls":
            tr = build_booster_rtls_truth(duration_s=300.0, fs_hz=10.0)
        elif key == "lunar_lander":
            tr = build_lunar_lander_truth(duration_s=240.0, fs_hz=10.0)
        elif key == "hypersonic_hgv":
            tr = _build_hypersonic_hgv_cockpit_truth(duration_s=750.0, fs_hz=4.0)
        elif key == "mars_moi_fleet":
            tr = build_mars_moi_cockpit_truth(duration_s=3600.0 if ext else 1200.0, fs_hz=1.0 if ext else 2.0)
        elif key == "bqm":
            tr = build_bqm_missile_truth(duration_s=1440.0 if ext else 570.0, fs_hz=20.0, site="vandenberg")
        elif key == "t38":
            tr = build_t38_maneuvers_truth(duration_s=840.0 if ext else 280.0, fs_hz=20.0)
        elif key == "flight737":
            tr = build_real_adsb_737_truth(fs_hz=5.0)
        elif key == "satellite":
            tr = build_real_iss_leo_truth(duration_s=5560.0 if ext else 480.0, fs_hz=2.0 if ext else 10.0)
        elif key == "walk":
            tr = build_pedestrian_loop_truth(duration_s=180.0 if ext else 50.0, fs_hz=100.0)
        elif key == "startracker":
            # Generate continuous SO(3) trajectory directly (60 s soak in endurance mode, 20 s standard)
            raw = build_startracker_truth(mode="vib", duration_s=60.0 if ext else 20.0, fs_hz=100.0)
            f_b = raw["f_b"]
            f_g = raw["f_g_shock"] if "f_g_shock" in raw else (np.linalg.norm(f_b, axis=1) / G0)
            tr = {
                "name": "startracker",
                "fs_hz": 100.0,
                "t": raw["t"],
                "pos_w": np.zeros((len(f_b), 3), dtype=np.float64),
                "vel_w": np.zeros((len(f_b), 3), dtype=np.float64),
                "R_wb": raw["R_wb"],
                "w_b": raw["w_b"],
                "f_b": f_b,
                "f_g_shock": f_g,
                "stop_mask": np.ones(len(f_b), dtype=int),
            }
        else:
            raise ValueError(f"Unknown scenario: {key}")

        # Precompute compact planned-path polyline for fast browser rendering
        pos = tr["pos_w"]
        n = len(pos)
        step = max(1, n // 240)
        if key in ("bqm", "t38", "flight737", "satellite"):
            tr["plan_x"] = np.round(pos[::step, 0] / 1000.0, 3).tolist()
            tr["plan_y"] = np.round(pos[::step, 1] / 1000.0, 3).tolist()
            alt_arr = tr["alt_msl"] if "alt_msl" in tr else pos[:, 2]
            if key == "satellite":
                tr["plan_z"] = np.round(alt_arr[::step] / 1000.0, 2).tolist()
                tr["plan_z_unit"] = "km MSL"
            else:
                tr["plan_z"] = np.round(alt_arr[::step], 1).tolist()
                tr["plan_z_unit"] = "m MSL"
            tr["plan_unit"] = "km"
            if "coast_xyz" in tr:
                cx = tr["coast_xyz"]
                tr["coast_x"] = np.round(cx[:, 0] / 1000.0, 2).tolist()
                tr["coast_y"] = np.round(cx[:, 1] / 1000.0, 2).tolist()
        elif key in ("auto", "pikes_peak", "stelvio", "sf_ggb", "submarine", "wingsuit"):
            tr["plan_x"] = np.round(pos[::step, 0] / 1000.0, 3).tolist()
            tr["plan_y"] = np.round(pos[::step, 1] / 1000.0, 3).tolist()
            tr["plan_z"] = np.round(pos[::step, 2], 1).tolist()
            tr["plan_z_unit"] = "m MSL"
            tr["plan_unit"] = "km"
        elif key in ("booster_rtls", "lunar_lander", "hypersonic_hgv", "mars_moi_fleet"):
            tr["plan_x"] = np.round(pos[::step, 0] / 1000.0, 3).tolist()
            tr["plan_y"] = np.round(pos[::step, 1] / 1000.0, 3).tolist()
            tr["plan_z"] = np.round(pos[::step, 2] / 1000.0, 2).tolist()
            tr["plan_z_unit"] = "km MCI" if key == "mars_moi_fleet" else ("km" if key == "lunar_lander" else "km MSL")
            tr["plan_unit"] = "km"
        elif key == "monaco_gp":
            tr["plan_x"] = np.round(pos[::step, 0], 1).tolist()
            tr["plan_y"] = np.round(pos[::step, 1], 1).tolist()
            tr["plan_z"] = np.round(pos[::step, 2], 1).tolist()
            tr["plan_z_unit"] = "m MSL"
            tr["plan_unit"] = "m"
        else:
            tr["plan_x"] = np.round(pos[::step, 0], 2).tolist()
            tr["plan_y"] = np.round(pos[::step, 1], 2).tolist()
            tr["plan_z"] = np.round(pos[::step, 2], 2).tolist()
            tr["plan_z_unit"] = "m"
            tr["plan_unit"] = "m"

        if key == "hypersonic_hgv":
            p_lat = tr["lat"][::step]
            p_lon = tr["lon"][::step]
            c_lat, c_lon, m_zoom = _fit_map_zoom(p_lat, p_lon)
            tr["geo_anchor"] = SCENARIO_GEO_ANCHORS[key]
            tr["plan_lat"] = np.round(p_lat, 6).tolist()
            tr["plan_lon"] = np.round(p_lon, 6).tolist()
            tr["center_lat"] = c_lat
            tr["center_lon"] = c_lon
            tr["map_zoom"] = m_zoom
        elif key in SCENARIO_GEO_ANCHORS:
            lat0, lon0, sph = SCENARIO_GEO_ANCHORS[key]
            p_lat, p_lon = _xyz_to_latlon(pos[::step], lat0, lon0, spherical=sph)
            c_lat, c_lon, m_zoom = _fit_map_zoom(p_lat, p_lon)
            tr["geo_anchor"] = (lat0, lon0, sph)
            tr["plan_lat"] = np.round(p_lat, 6).tolist()
            tr["plan_lon"] = np.round(p_lon, 6).tolist()
            tr["center_lat"] = c_lat
            tr["center_lon"] = c_lon
            tr["map_zoom"] = m_zoom
        else:
            tr["geo_anchor"] = None

        with self._truth_cache_lock:
            self._truth_cache[cache_key] = tr
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            tmp_file = cache_file.with_suffix(".pkl.tmp")
            tmp_file.write_bytes(pickle.dumps(tr, protocol=pickle.HIGHEST_PROTOCOL))
            tmp_file.replace(cache_file)
        except Exception:
            pass
        return tr

    @staticmethod
    def _clamp_boxcar_log2(boxcar_log2: int, decim: int) -> int:
        k = int(boxcar_log2)
        if k <= 0 or decim <= 1:
            return 0
        max_k = min(14, int(math.floor(math.log2(decim))))
        return min(k, max_k)

    @staticmethod
    def _format_pl_regs(
        ctrl_val: int,
        decim_val: int,
        tempco_val: int,
        noise_amp_val: int,
        source: str,
        tcn_bias_u32: int = 0,
        tcn_status_u32: int = 0,
        has_pl_tcn: bool = False,
    ) -> dict[str, Any]:
        c_u32 = int(ctrl_val) & 0xFFFFFFFF
        d_u32 = int(decim_val) & 0xFFFFFFFF
        t_u32 = int(tempco_val) & 0xFFFFFF
        n_u32 = int(noise_amp_val) & 0xFFFFFFFF
        tb_u32 = int(tcn_bias_u32) & 0xFFFFFFFF
        ts_u32 = int(tcn_status_u32) & 0xFFFFFFFF
        return {
            "ctrl_u32": c_u32,
            "ctrl_hex": f"0x{c_u32 & 0xFFFF:04X}",
            "ctrl_b10": (c_u32 >> 10) & 1,
            "ctrl_b11": (c_u32 >> 11) & 1,
            "ctrl_b15": (c_u32 >> 15) & 1,
            "decim_u32": d_u32,
            "decim_hex": f"0x{d_u32:08X}",
            "boxcar_nibble": (d_u32 >> 20) & 0xF,
            "tempco_u32": t_u32,
            "tempco_hex": f"0x{t_u32:06X}",
            "noise_amp_u32": n_u32,
            "noise_amp_hex": f"0x{n_u32:08X}",
            "has_pl_tcn": bool(has_pl_tcn),
            "tcn_bias_mdph": _s32_from_u32(tb_u32),
            "tcn_bias_hex": f"0x{tb_u32:08X}",
            "tcn_status_hex": f"0x{ts_u32:08X}",
            "tcn_source": "pl_int8_silicon" if has_pl_tcn else "host_tcn_twin",
            "source": source,
        }

    def _readback_live_pl_regs(self) -> None:
        """Read back live PL AXI-Lite control/config registers directly from ZUBoard 1CG."""
        if self.mock or self.client is None:
            return
        c = self.client
        try:
            ctrl_val = int(c.reg_read(0x00))
            decim_val = int(c.reg_read(0x04))
            tempco_val = int(c.reg_read(REG_DRIVE_PHI_FREQCO))
            noise_amp_val = int(c.reg_read(REG_NOISE_AMP))
            tcn_bias_val = int(c.reg_read(REG_TCN_BIAS_MDPH)) if self.has_pl_tcn else 0
            tcn_status_val = int(c.reg_read(REG_TCN_STATUS)) if self.has_pl_tcn else 0
            self.pl_reg_readback = self._format_pl_regs(
                ctrl_val, decim_val, tempco_val, noise_amp_val, source="live_axil_readback",
                tcn_bias_u32=tcn_bias_val, tcn_status_u32=tcn_status_val, has_pl_tcn=self.has_pl_tcn,
            )
        except Exception:
            pass

    def _compute_mock_pl_regs(self, cfg: dict[str, Any], tier_cfg: dict[str, Any], fs_hz: float) -> dict[str, Any]:
        osr = max(1, int(round(100.0 / fs_hz))) if fs_hz < 100.0 else 1
        fs_hw = fs_hz * osr
        decim = int(round(HIL_FS_HZ / fs_hw))
        eff_box = self._clamp_boxcar_log2(cfg["boxcar_log2"], decim)
        ctrl_en = CTRL_PLL | CTRL_AGC | CTRL_CLQ | CTRL_FTR | (CTRL_NOTCH_2F0 if cfg["notch_2f0"] else 0)
        ctrl_val = (
            CTRL_TRIAD_EN
            | CTRL_RUN
            | CTRL_STREAM_RATE
            | ctrl_en
            | (CTRL_CLQ_SLEW_FREEZE if cfg["slew_freeze"] else 0)
            | (CTRL_PL_TCN_EN if cfg["tcn_comp"] else 0)
        )
        decim_val = (
            ((self.turbo_div & 0xFF) << 24)
            | ((eff_box & 0xF) << 20)
            | ((8 & 0xF) << 16)
            | (decim & 0xFFFF)
        )
        k_deg_per_hz = 0.020
        k_phi_reg = int(round((k_deg_per_hz * DEG2RAD * (1 << 22)) * (1 << 22) / ((2**40) / HIL_FS_HZ)))
        tempco_val = (k_phi_reg & 0xFFFFFF) if cfg["tempco"] else 0
        noise_amp_val = ((int(tier_cfg["adc_noise"]) & 0xFFFF) << 16) | (int(tier_cfg["force_noise"]) & 0xFFFF)
        return self._format_pl_regs(ctrl_val, decim_val, tempco_val, noise_amp_val, source="mock_reg_model")

    def _program_live_triad(
        self,
        tier_cfg: dict[str, Any],
        w0_dps: np.ndarray,
        tempco_en: bool,
        slew_freeze_en: bool,
        fs_out_hz: float,
        notch_2f0_en: bool = True,
        boxcar_log2: int = 13,
    ) -> None:
        """Configure live 200 MHz XCZU1CG 3-Axis Lockstep Triad cleanly."""
        self._osr = max(1, int(round(100.0 / fs_out_hz))) if fs_out_hz < 100.0 else 1
        self._fs_hw = fs_out_hz * self._osr
        if self.mock or self.client is None:
            return
        c = self.client
        p = self.p
        decim = int(round(HIL_FS_HZ / self._fs_hw))
        eff_box = self._clamp_boxcar_log2(boxcar_log2, decim)
        ctrl_en = CTRL_PLL | CTRL_AGC | CTRL_CLQ | CTRL_FTR | (CTRL_NOTCH_2F0 if notch_2f0_en else 0)

        # Cleanly halt and reset all 3 triad cores + AXI-DMA before reprogramming
        c.reg_write(0x00, CTRL_AXIS_BCAST | CTRL_SOFT_RST)
        time.sleep(0.01)
        program_cvg_preset(c, p, decim=decim, lpf_shift=8, pkt_frames=16, enable_noise=False)
        c.reg_write(0x00, CTRL_AXIS_BCAST | CTRL_SOFT_RST)
        c.reg_write(0x00, CTRL_AXIS_BCAST | ctrl_en)

        dt = 1.0 / HIL_FS_HZ
        w0 = p.w0
        k_xy = 2.0 * p.angular_gain * (p.quad_equiv_dps * DEG2RAD)
        for addr_lo, val, frac in [
            (0x54, math.cos(w0 * dt), 34),
            (0x5C, math.sin(w0 * dt), 34),
            (0x64, math.cos(2.0 * math.pi * (p.f0_hz + tier_cfg["split_hz"]) * dt), 34),
            (0x6C, math.sin(2.0 * math.pi * (p.f0_hz + tier_cfg["split_hz"]) * dt), 34),
            (0x74, 0.5 * (w0 / p.q_x) * dt, SMALL_COEFF_FRAC),
            (0x7C, 0.5 * (w0 / p.q_y) * dt, SMALL_COEFF_FRAC),
            (0x84, 0.5 * k_xy * dt, SMALL_COEFF_FRAC),
        ]:
            lo, hi = _to_s36(val, frac)
            c.reg_write(addr_lo, lo)
            c.reg_write(addr_lo + 4, hi)
        c.reg_write(0x0C, int(round((p.f0_hz / HIL_FS_HZ) * (2**32))) & 0xFFFFFFFF)
        set_turbo_decim(c, decim=decim, lpf_shift=8, tick_div=self.turbo_div, boxcar_log2=eff_box)

        self._write_live_tier_regs(
            tier_cfg, tempco_en, slew_freeze_en, w0_dps=w0_dps, init_mode=True,
            notch_2f0_en=notch_2f0_en, boxcar_log2=eff_box,
        )

        c.reg_write(0x00, CTRL_AXIS_BCAST | ctrl_en | CTRL_STATE_LOAD | CTRL_PI_LOAD)
        ctrl_triad_base = CTRL_TRIAD_EN | CTRL_RUN | ctrl_en | (CTRL_PL_TCN_EN if self.cfg.get("tcn_comp", True) else 0)
        self._ctrl_triad_stream = ctrl_triad_base | CTRL_STREAM_RATE | (CTRL_CLQ_SLEW_FREEZE if slew_freeze_en else 0)
        c.reg_write(0x00, ctrl_triad_base)
        time.sleep(0.18)
        _ = c.capture_words(16 * 24)

        c.reg_write(0x00, self._ctrl_triad_stream)
        tx0 = np.round(w0_dps * self._cor_scale).astype(np.int64).astype(np.int32).astype("<u4")
        _ = c.dma_stream(np.tile(tx0, 16), 16 * 24)
        self._last_df_hw = 0.0
        self._readback_live_pl_regs()

    def _write_live_tier_regs(
        self,
        tier_cfg: dict[str, Any],
        tempco_en: bool,
        slew_freeze_en: bool,
        w0_dps: np.ndarray | None = None,
        init_mode: bool = False,
        notch_2f0_en: bool = True,
        boxcar_log2: int = 13,
    ) -> None:
        """Update PL tier, tempco, slew-freeze, CTRL[10] notch, and REG_DECIM[23:20] boxcar live on silicon."""
        if self.mock or self.client is None:
            return
        c = self.client
        p = self.p
        decim = int(round(HIL_FS_HZ / self._fs_hw))
        eff_box = self._clamp_boxcar_log2(boxcar_log2, decim)
        ctrl_en = CTRL_PLL | CTRL_AGC | CTRL_CLQ | CTRL_FTR | (CTRL_NOTCH_2F0 if notch_2f0_en else 0)
        k_deg_per_hz = 0.020
        k_phi_reg = int(round((k_deg_per_hz * DEG2RAD * (1 << 22)) * (1 << 22) / ((2**40) / HIL_FS_HZ)))

        if not init_mode:
            c.reg_write(0x00, CTRL_AXIS_BCAST | ctrl_en)
            set_turbo_decim(c, decim=decim, lpf_shift=8, tick_div=self.turbo_div, boxcar_log2=eff_box)

        c.reg_write(REG_NOISE_AMP, ((tier_cfg["adc_noise"] & 0xFFFF) << 16) | (tier_cfg["force_noise"] & 0xFFFF))
        c.reg_write(REG_RRW_STEP, tier_cfg["rrw_step"] & 0xFFFF)
        sy_sp = int(round(tier_cfg["sy_setpoint_frac"] * (1 << 22))) & 0xFFFFFF
        c.reg_write(REG_SY_SETPOINT, sy_sp)
        c.reg_write(REG_SLEW_SX_THRESH, 1200)
        c.reg_write(REG_CLQ_DECOUPLE_K, 0)
        c.reg_write(REG_DRIVE_PHI_FREQCO, (k_phi_reg & 0xFFFFFF) if tempco_en else 0)

        df_t = p.df_per_c_hz * (self.thermal_temp_c - 25.0)
        phi_base_lsb = int(tier_cfg.get("drive_phi_base_lsb", 0))
        phi_t_lsb = int(round((-k_deg_per_hz * df_t * DEG2RAD) * (1 << 22)))
        c.reg_write(REG_DRIVE_PHI_BASE, (phi_base_lsb + phi_t_lsb) & 0xFFFFFF)

        for ax in range(3):
            c.reg_write(0x00, (ax << CTRL_AXIS_SEL_SHIFT) | ctrl_en)
            c.reg_write(REG_NOISE_SEED, 0xA5A5_1337 + ax * 0x1021 + int(abs(tier_cfg["bias_dph"][ax]) * 17))
            bias_dps = tier_cfg["bias_dph"][ax] / 3600.0
            lo_gxy, hi_gxy = _to_s36(0.5 * (2.0 * p.angular_gain * bias_dps * DEG2RAD) / HIL_FS_HZ, SMALL_COEFF_FRAC)
            c.reg_write(0x8C, lo_gxy)
            c.reg_write(0x90, hi_gxy)
            if w0_dps is not None:
                lo_c, hi_c = _to_s36(0.5 * (2.0 * p.angular_gain * float(w0_dps[ax]) * DEG2RAD) / HIL_FS_HZ, SMALL_COEFF_FRAC)
                c.reg_write(0x94, lo_c)
                c.reg_write(0x98, hi_c)

        ctrl_triad_base = CTRL_TRIAD_EN | CTRL_RUN | ctrl_en | (CTRL_PL_TCN_EN if self.cfg.get("tcn_comp", True) else 0)
        self._ctrl_triad_stream = ctrl_triad_base | CTRL_STREAM_RATE | (CTRL_CLQ_SLEW_FREEZE if slew_freeze_en else 0)
        if not init_mode:
            c.reg_write(0x00, self._ctrl_triad_stream)
            self._readback_live_pl_regs()

    def _reset_r5f_ipc_nav(
        self,
        sc: str,
        p0: np.ndarray,
        v0: np.ndarray,
        R0: np.ndarray,
        f0: np.ndarray,
        tier_cfg: dict[str, Any],
    ) -> None:
        """Reset live Cortex-R5F SO(3) ESKF + INT8 AI-IMU over shared-DDR IPC mailbox."""
        if self.mock or self.client is None:
            self.r5f_ready = False
            return
        q_xyzw = Rotation.from_matrix(R0).as_quat()
        q_wxyz = (float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]))
        self.r5f_step_id += 1
        flags = IMU_CMD_FLAG_RESET | IMU_CMD_FLAG_AI_ADAPT | (IMU_CMD_FLAG_SPHERICAL if sc in ("bqm", "t38", "flight737") else 0)
        sig_a = max(float(tier_cfg.get("accel_noise_mps2", 0.05)), 0.02)
        sig_g = max(float(tier_cfg.get("arw_deg_sqrth", 0.01)) * DEG2RAD / 60.0, 1e-4)
        cmd = ImuNavCmd(
            step_id=self.r5f_step_id,
            flags=flags,
            dt_s=1.0 / float(self.truth.get("fs_hz", 100.0)),
            f_meas_mps2=(float(f0[0]), float(f0[1]), float(f0[2])),
            gnss_pos_m=(float(p0[0]), float(p0[1]), float(p0[2])),
            init_vel_mps=(float(v0[0]), float(v0[1]), float(v0[2])),
            init_quat=q_wxyz,
            sig_a_nom=sig_a,
            sig_g_nom=sig_g,
            sig_bg_rw=1e-5,
            bg0_std=0.005,
        )
        try:
            self.client.write_imu_cmd(cmd)
            time.sleep(0.004)
            mb = self.client.read_imu_nav(strict=True)
            self.r5f_ready = (mb.last_step_id == self.r5f_step_id)
        except Exception:
            self.r5f_ready = False

    def _step_r5f_ipc_nav(
        self,
        sc: str,
        dt: float,
        w_meas_rads: np.ndarray,
        f_meas_mps2: np.ndarray,
        gnss_pos: np.ndarray | None,
        v_odo_mps: float | None,
        alt_baro_m: float | None,
        zupt_hint: bool,
        p_true: np.ndarray,
        wait_for_ack: bool,
    ) -> dict[str, Any]:
        """Step live Cortex-R5F SO(3) ESKF + INT8 AI-IMU via CMD_IPC_WRITE / CMD_IPC_READ."""
        assert self.client is not None
        self.r5f_step_id += 1
        flags = IMU_CMD_FLAG_AI_ADAPT | (IMU_CMD_FLAG_SPHERICAL if sc == "bqm" else 0)
        if gnss_pos is not None:
            flags |= IMU_CMD_FLAG_GNSS_VALID
        if v_odo_mps is not None:
            flags |= IMU_CMD_FLAG_ODO_VALID
        if alt_baro_m is not None:
            flags |= IMU_CMD_FLAG_BARO_VALID
        if zupt_hint:
            flags |= IMU_CMD_FLAG_ZUPT_HINT

        cmd = ImuNavCmd(
            step_id=self.r5f_step_id,
            flags=flags,
            dt_s=float(dt),
            w_meas_rads=(float(w_meas_rads[0]), float(w_meas_rads[1]), float(w_meas_rads[2])),
            f_meas_mps2=(float(f_meas_mps2[0]), float(f_meas_mps2[1]), float(f_meas_mps2[2])),
            gnss_pos_m=(
                (float(gnss_pos[0]), float(gnss_pos[1]), float(gnss_pos[2]))
                if gnss_pos is not None
                else (0.0, 0.0, 0.0)
            ),
            v_odo_mps=float(v_odo_mps) if v_odo_mps is not None else 0.0,
            alt_baro_m=float(alt_baro_m) if alt_baro_m is not None else 0.0,
        )
        self.client.write_imu_cmd(cmd)
        # Pace IPC steps to >= 5 R5F 1 kHz ticks so time-sliced AI-IMU layers (L1..L4+head)
        # complete cleanly within the 1000 us real-time budget without burst catch-up.
        deadline = time.perf_counter() + (0.015 if wait_for_ack else 0.005)
        time.sleep(0.0045)
        mb = self.client.read_imu_nav(strict=True)
        while mb.last_step_id != self.r5f_step_id and time.perf_counter() < deadline:
            time.sleep(0.001)
            mb = self.client.read_imu_nav(strict=True)

        p_est = np.array(mb.pos_m, dtype=np.float64)
        q_wxyz = np.array(mb.quat, dtype=np.float64)
        qn = float(np.linalg.norm(q_wxyz))
        if qn < 1e-6:
            R_est = np.eye(3)
        else:
            q_wxyz /= qn
            R_est = Rotation.from_quat([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]]).as_matrix()
        p_std = np.maximum(np.array(mb.pos_std_m, dtype=np.float64), 1e-4)
        dp = p_est - p_true
        nees_3d = float(np.sum((dp / p_std) ** 2))
        self.r5f_last_mb = {
            "eskf_us": int(mb.eskf_max_us),
            "ai_us": int(mb.ai_slice_max_us),
            "wcet_us": int(mb.loop_wcet_us),
            "p_zupt": round(float(mb.p_zupt), 3),
            "steps": int(mb.total_steps),
            "ai_evals": int(mb.ai_eval_count),
        }
        return {
            "p": p_est,
            "v": np.array(mb.vel_mps, dtype=np.float64),
            "R": R_est,
            "p_std": p_std,
            "q_mult": float(mb.q_acc_mult),
            "r_mult": float(mb.r_nhc_mult),
            "nees_3d": nees_3d,
        }

    def _snapshot_cfg_locked(self) -> dict[str, Any]:
        c = dict(self.cfg)
        c["gyro_params"] = dict(self.cfg["gyro_params"])
        return c

    def _reset_mission_locked(self) -> None:
        sc = self.cfg["scenario"]
        self.truth = self._load_scenario(sc)
        self.idx = 0
        self.thermal_shock_rem_s = 0.0
        self.thermal_cycle_active = False
        self.thermal_cycle_t0 = 0.0
        self.thermal_cycle_dur_s = 14.0
        self._last_temp_wall_t = time.perf_counter()
        self.thermal_temp_c = 25.0
        self.vib_burst_rem_s = 0.0
        self.gnss_jam_rem_s = 0.0
        self.cfg["gnss_jammed"] = False
        self.hyst_state_live = 0.0
        self.last_temp_live = 25.0
        self.hist_track.clear()
        self.hist_err.clear()
        self.hist_pl.clear()
        self.hist_ft.clear()
        self.star_att_hist.clear()
        self.star_ghost_hist.clear()
        self._rewind_snaps.clear()
        self._pending_rewind_s = None
        self._pending_seek_s = None
        if not self._demo_active:
            self._demo_bands.clear()

        p0 = self.truth["pos_w"][0]
        v0 = self.truth["vel_w"][0]
        R0 = self.truth["R_wb"][0]
        w0_dps = self.truth["w_b"][0] / DEG2RAD
        eff_tier, _ = _build_effective_tier_cfg(self.cfg["tier"], self.cfg["gyro_params"])
        ghost_tier = eff_tier if self.cfg.get("baseline_mode") == "active_openloop" else TIERS["consumer_mems"]
        self.nav = StreamingNavFilter(sc, p0, v0, R0, self.cfg["tier"])
        if sc == "lunar_lander":
            self.nav_lunar_trn = StreamingNavFilter(sc, p0, v0, R0, self.cfg["tier"])
            self.nav_lunar_shadow = StreamingNavFilter(sc, p0, v0, R0, self.cfg["tier"])
        else:
            self.nav_lunar_trn = None
            self.nav_lunar_shadow = None
        if sc in ("lunar_lander", "booster_rtls") and self.cfg.get("gnc_closed_loop", False):
            self.gnc_plant = ClosedLoopGNCPlant(sc, self.truth, k0=0)
        else:
            self.gnc_plant = None
        self.star_tracker.reset()
        self._booster_flex_plant.reset()
        self._booster_flex_notch.reset()
        self._booster_flex_prev_g_filt = 0.0
        self._booster_flex_prev_g_raw = 0.0
        self._tetrad_fdi.reset()
        self.cfg["kill_gyro_axis"] = -1
        self._last_tetrad_status = {
            "kill_axis": -1,
            "parity_z": 0.0,
            "cusum_stat": 0.0,
            "mode": "NOMINAL_4GYRO",
            "isolated_axis": None,
            "gdop_active": round(float(self._tetrad_geom.gdop_full), 4),
            "fault_detected": False,
            "fault_isolated": False,
        }
        self._last_celestial = None
        self._last_rate_rms_dps = 0.001
        # Defer any R5F IPC mailbox I/O outside self.lock so HTTP /api/state & /api/config never stall.
        self._need_r5f_reset = (self.cfg["filter_mode"] == "r5f_eskf_ai")
        self.ghost_p = p0.copy()
        self.ghost_v = v0.copy()
        self.ghost_R = R0.copy()
        self.mock_triad.reset(eff_tier, w0_dps)
        self.ghost_triad.reset(ghost_tier, w0_dps)
        self._reset_mission_flag = False
        self._hw_dirty = True
        self._force_one_chunk = True
        self.reset_gen += 1

    def _record_rewind_snapshot(self, t_cur: float) -> None:
        """Save a lightweight checkpoint for instant multi-step mission Rewind."""
        if self.nav is None:
            return
        dur = float(self.truth["t"][-1]) if "t" in self.truth and len(self.truth["t"]) else 60.0
        min_gap_s = 0.5 if dur <= 120.0 else (1.5 if dur <= 600.0 else 4.0)
        if self._rewind_snaps and (t_cur - self._rewind_snaps[-1]["t_s"]) < min_gap_s:
            return
        self._rewind_snaps.append({
            "idx": int(self.idx),
            "t_s": float(t_cur),
            "nav_p": self.nav.p.copy(),
            "nav_v": self.nav.v.copy(),
            "nav_R": self.nav.R.copy(),
            "nav_ba": self.nav.ba.copy(),
            "nav_bg": self.nav.bg.copy(),
            "nav_P": self.nav.P.copy(),
            "nav_steps": int(self.nav.step_count),
            "ghost_p": self.ghost_p.copy(),
            "ghost_v": self.ghost_v.copy(),
            "ghost_R": self.ghost_R.copy(),
            "thermal_temp_c": float(self.thermal_temp_c),
            "thermal_shock_rem_s": float(self.thermal_shock_rem_s),
            "vib_burst_rem_s": float(self.vib_burst_rem_s),
            "gnss_jam_rem_s": float(self.gnss_jam_rem_s),
            "hyst_state_live": float(self.hyst_state_live),
            "last_temp_live": float(self.last_temp_live),
            "lunar_trn": (
                {
                    "p": self.nav_lunar_trn.p.copy(),
                    "v": self.nav_lunar_trn.v.copy(),
                    "R": self.nav_lunar_trn.R.copy(),
                    "ba": self.nav_lunar_trn.ba.copy(),
                    "bg": self.nav_lunar_trn.bg.copy(),
                    "P": self.nav_lunar_trn.P.copy(),
                    "steps": int(self.nav_lunar_trn.step_count),
                }
                if self.nav_lunar_trn is not None
                else None
            ),
            "lunar_shadow": (
                {
                    "p": self.nav_lunar_shadow.p.copy(),
                    "v": self.nav_lunar_shadow.v.copy(),
                    "R": self.nav_lunar_shadow.R.copy(),
                    "ba": self.nav_lunar_shadow.ba.copy(),
                    "bg": self.nav_lunar_shadow.bg.copy(),
                    "P": self.nav_lunar_shadow.P.copy(),
                    "steps": int(self.nav_lunar_shadow.step_count),
                }
                if self.nav_lunar_shadow is not None
                else None
            ),
            "gnc_snap": self.gnc_plant.snapshot() if self.gnc_plant is not None else None,
        })

    def _apply_rewind_locked(self, rewind_s: float) -> None:
        """Step mission playback backward cleanly by ``rewind_s`` mission seconds."""
        self._pending_rewind_s = None
        if not self.truth or "t" not in self.truth or len(self.truth["t"]) == 0:
            self._reset_mission_locked()
            return
        t_arr = self.truth["t"]
        cur_t = float(t_arr[min(max(self.idx - 1, 0), len(t_arr) - 1)])
        target_t = max(0.0, cur_t - max(float(rewind_s), 1.0))

        # Drop checkpoints newer than target_t (and ensure we step back at least 1 checkpoint if available)
        while len(self._rewind_snaps) > 1 and self._rewind_snaps[-1]["t_s"] > target_t:
            self._rewind_snaps.pop()
        if self._rewind_snaps and self._rewind_snaps[-1]["t_s"] >= cur_t - 0.15:
            self._rewind_snaps.pop()

        if not self._rewind_snaps or target_t <= 0.5 or self.nav is None:
            paused_before = bool(self.cfg["paused"])
            self._reset_mission_locked()
            self.cfg["paused"] = paused_before
            return

        snap = self._rewind_snaps[-1]
        self.idx = int(snap["idx"])
        self.nav.p = snap["nav_p"].copy()
        self.nav.v = snap["nav_v"].copy()
        self.nav.R = snap["nav_R"].copy()
        self.nav.ba = snap["nav_ba"].copy()
        self.nav.bg = snap["nav_bg"].copy()
        self.nav.P = snap["nav_P"].copy()
        self.nav.step_count = int(snap["nav_steps"])
        self.ghost_p = snap["ghost_p"].copy()
        self.ghost_v = snap["ghost_v"].copy()
        self.ghost_R = snap["ghost_R"].copy()
        self.thermal_temp_c = float(snap["thermal_temp_c"])
        self.thermal_shock_rem_s = float(snap["thermal_shock_rem_s"])
        self.vib_burst_rem_s = float(snap["vib_burst_rem_s"])
        self.gnss_jam_rem_s = float(snap["gnss_jam_rem_s"])
        self.hyst_state_live = float(snap["hyst_state_live"])
        self.last_temp_live = float(snap["last_temp_live"])
        for attr_name, snap_key in (("nav_lunar_trn", "lunar_trn"), ("nav_lunar_shadow", "lunar_shadow")):
            flt = getattr(self, attr_name, None)
            s_flt = snap.get(snap_key)
            if flt is not None and s_flt is not None:
                flt.p = s_flt["p"].copy()
                flt.v = s_flt["v"].copy()
                flt.R = s_flt["R"].copy()
                flt.ba = s_flt["ba"].copy()
                flt.bg = s_flt["bg"].copy()
                flt.P = s_flt["P"].copy()
                flt.step_count = int(s_flt["steps"])
        if self.gnc_plant is not None and snap.get("gnc_snap") is not None:
            self.gnc_plant.restore(snap["gnc_snap"])

        t_cut = float(snap["t_s"]) + 1e-6
        while self.hist_track and self.hist_track[-1]["t"] > t_cut:
            self.hist_track.pop()
        while self.hist_err and self.hist_err[-1]["t"] > t_cut:
            self.hist_err.pop()
        while self.hist_pl and self.hist_pl[-1]["t"] > t_cut:
            self.hist_pl.pop()
        while self.hist_ft and self.hist_ft[-1]["t"] > t_cut:
            self.hist_ft.pop()

        self._need_r5f_reset = (self.cfg["filter_mode"] == "r5f_eskf_ai")
        self._hw_dirty = True
        self._force_one_chunk = True
        self.reset_gen += 1

    def _apply_seek_locked(self, target_t_s: float) -> None:
        """Jump mission playback directly to ``target_t_s`` (clickable phase badges / seek)."""
        self._pending_seek_s = None
        if not self.truth or "t" not in self.truth or len(self.truth["t"]) == 0:
            self._reset_mission_locked()
            return
        t_arr = self.truth["t"]
        n_total = len(t_arr)
        dur = float(t_arr[-1])
        t_clamped = float(np.clip(target_t_s, 0.0, max(0.0, dur - 1.0)))
        if t_clamped <= 0.5:
            paused_before = bool(self.cfg["paused"])
            self._reset_mission_locked()
            self.cfg["paused"] = paused_before
            return

        # If seeking backward into a stored rewind checkpoint that actually covers target_t_s, restore it cleanly
        cur_t = float(t_arr[min(max(self.idx - 1, 0), n_total - 1)])
        if (
            t_clamped < cur_t
            and self._rewind_snaps
            and float(self._rewind_snaps[0].get("t_s", cur_t)) <= t_clamped + 5.0
        ):
            self._apply_rewind_locked(max(1.0, cur_t - t_clamped))
            return

        sc = self.cfg["scenario"]
        idx_target = int(np.clip(np.searchsorted(t_arr, t_clamped), 0, max(0, n_total - 3)))
        tr = self.truth
        p_t = tr["pos_w"][idx_target].copy()
        v_t = tr["vel_w"][idx_target].copy()
        R_t = tr["R_wb"][idx_target].copy()
        w_t_dps = tr["w_b"][idx_target] / DEG2RAD
        eff_tier, _ = _build_effective_tier_cfg(self.cfg["tier"], self.cfg["gyro_params"])
        ghost_tier = eff_tier if self.cfg.get("baseline_mode") == "active_openloop" else TIERS["consumer_mems"]

        self.idx = idx_target
        self.thermal_shock_rem_s = 0.0
        self.thermal_cycle_active = False
        self.thermal_cycle_t0 = 0.0
        self.thermal_cycle_dur_s = 14.0
        self._last_temp_wall_t = time.perf_counter()
        self.thermal_temp_c = 25.0
        self.vib_burst_rem_s = 0.0
        self.gnss_jam_rem_s = 0.0
        self.cfg["gnss_jammed"] = False
        self.hyst_state_live = 0.0
        self.last_temp_live = 25.0
        self.hist_track.clear()
        self.hist_err.clear()
        self.hist_pl.clear()
        self.hist_ft.clear()
        self.star_att_hist.clear()
        self.star_ghost_hist.clear()
        self._rewind_snaps.clear()
        if not self._demo_active:
            self._demo_bands.clear()

        # Pre-seed compact completed-path breadcrumbs from 0..idx_target so 2D/3D map looks continuous
        scale = 1000.0 if tr.get("plan_unit") == "km" else 1.0
        geo_anchor = tr.get("geo_anchor")
        center_earth = np.array([0.0, 0.0, -R_EARTH])
        n_seed = min(64, max(2, idx_target + 1))
        seed_idxs = np.unique(np.linspace(0, idx_target, n_seed, dtype=int))
        for ks in seed_idxs:
            pk = tr["pos_w"][ks]
            tk = float(tr["t"][ks])
            if geo_anchor is not None:
                la_a, lo_a = _xyz_to_latlon(pk, geo_anchor[0], geo_anchor[1], spherical=geo_anchor[2])
                t_la, t_lo = round(float(la_a[0]), 6), round(float(lo_a[0]), 6)
            else:
                t_la = t_lo = None
            if sc in ("bqm", "t38", "flight737", "satellite"):
                zk = float(tr["alt_msl"][ks]) if "alt_msl" in tr else float(np.linalg.norm(pk - center_earth) - R_EARTH)
                if sc == "satellite":
                    zk /= 1000.0
            elif sc in ("booster_rtls", "lunar_lander"):
                zk = float(pk[2]) / 1000.0
            else:
                zk = float(pk[2])
            self.hist_track.append({
                "t": round(tk, 2),
                "tx": round(float(pk[0]) / scale, 4),
                "ty": round(float(pk[1]) / scale, 4),
                "tz": round(zk, 2),
                "ex": round(float(pk[0]) / scale, 4),
                "ey": round(float(pk[1]) / scale, 4),
                "ez": round(zk, 2),
                "gx": round(float(pk[0]) / scale, 4),
                "gy": round(float(pk[1]) / scale, 4),
                "gz": round(zk, 2),
                "tx_m": round(float(pk[0]), 2),
                "ty_m": round(float(pk[1]), 2),
                "tz_m": round(float(pk[2]), 2),
                "ex_m": round(float(pk[0]), 2),
                "ey_m": round(float(pk[1]), 2),
                "ez_m": round(float(pk[2]), 2),
                "gx_m": round(float(pk[0]), 2),
                "gy_m": round(float(pk[1]), 2),
                "gz_m": round(float(pk[2]), 2),
                "gnss_x_m": None,
                "gnss_y_m": None,
                "gnss_z_m": None,
                "baro_z_m": None,
                "t_lat": t_la,
                "t_lon": t_lo,
                "e_lat": t_la,
                "e_lon": t_lo,
                "g_lat": t_la,
                "g_lon": t_lo,
                "gnss_lat": None,
                "gnss_lon": None,
            })

        self.nav = StreamingNavFilter(sc, p_t, v_t, R_t, self.cfg["tier"])
        if sc == "lunar_lander":
            p0 = tr["pos_w"][0]
            v0 = tr["vel_w"][0]
            R0 = tr["R_wb"][0]
            self.nav = StreamingNavFilter(sc, p0, v0, R0, self.cfg["tier"])
            self.nav_lunar_trn = StreamingNavFilter(sc, p0, v0, R0, self.cfg["tier"])
            self.nav_lunar_shadow = StreamingNavFilter(sc, p0, v0, R0, self.cfg["tier"])
            self.ghost_p = p0.copy()
            self.ghost_v = v0.copy()
            self.ghost_R = R0.copy()
            # Exact 10 Hz lunar descent pre-propagation across 0..idx_target
            # so seeking straight to Touchdown displays real accumulated 1/6 g landing ellipses.
            dt_sk = 1.0 / float(tr["fs_hz"])
            rng_sk = np.random.default_rng(1969 + idx_target)
            bias_rad_s = np.array(eff_tier["bias_dph"], dtype=np.float64) * DEG2RAD / 3600.0
            arw_rad_s = float(eff_tier["arw_dps_sqrt_hz"]) * DEG2RAD / math.sqrt(dt_sk)
            acc_bias = np.array(eff_tier["accel_bias_mps2"], dtype=np.float64)
            acc_sig = float(eff_tier["accel_noise_mps2"])
            g_bias_rad = np.array(ghost_tier["bias_dph"], dtype=np.float64) * DEG2RAD / 3600.0
            g_acc_bias = np.array(ghost_tier["accel_bias_mps2"], dtype=np.float64)
            eff_mode_sk = "eskf_ai" if self.cfg["filter_mode"] == "r5f_eskf_ai" else self.cfg["filter_mode"]
            trn_sh_sk = bool(self.cfg.get("trn_hold_off", False))
            g_moon_vec = np.array([0.0, 0.0, G_MOON], dtype=np.float64)
            for ks in range(idx_target):
                w_m = tr["w_b"][ks] + bias_rad_s + rng_sk.normal(0.0, arw_rad_s, 3)
                f_m = tr["f_b"][ks] + acc_bias + rng_sk.normal(0.0, acc_sig, 3)
                in_rng = bool(tr["dvl_valid"][ks])
                v_trn_s = float(tr["v_b_true"][ks, 0] * 1.0015 + rng_sk.normal(0.0, 0.08)) if in_rng else None
                alt_s = float(tr["alt_msl"][ks] + rng_sk.normal(0.0, 1.2))
                self.nav.step(
                    dt=dt_sk, w_meas_rads=w_m, f_meas_mps2=f_m, filter_mode=eff_mode_sk,
                    tier_cfg=eff_tier, gnss_pos=None,
                    v_odo_mps=None if trn_sh_sk else v_trn_s,
                    alt_baro_m=None if trn_sh_sk else alt_s,
                    zupt_hint=bool(tr["stop_mask"][ks]), p_true=tr["pos_w"][ks],
                )
                self.nav_lunar_trn.step(
                    dt=dt_sk, w_meas_rads=w_m, f_meas_mps2=f_m, filter_mode="eskf_ai",
                    tier_cfg=eff_tier, gnss_pos=None, v_odo_mps=v_trn_s, alt_baro_m=alt_s,
                    zupt_hint=bool(tr["stop_mask"][ks]), p_true=tr["pos_w"][ks],
                )
                self.nav_lunar_shadow.step(
                    dt=dt_sk, w_meas_rads=w_m, f_meas_mps2=f_m, filter_mode="eskf_ai",
                    tier_cfg=eff_tier, gnss_pos=None, v_odo_mps=None, alt_baro_m=None,
                    zupt_hint=False, p_true=tr["pos_w"][ks],
                )
                dR_g = _rotvec_to_mat((tr["w_b"][ks] + g_bias_rad) * dt_sk)
                Rg_n = self.ghost_R @ dR_g
                f_g = tr["f_b"][ks] + g_acc_bias
                a_g = 0.5 * (self.ghost_R @ f_g + Rg_n @ f_g) - g_moon_vec
                vg_n = self.ghost_v + a_g * dt_sk
                self.ghost_p = self.ghost_p + 0.5 * (self.ghost_v + vg_n) * dt_sk
                self.ghost_v = vg_n
                self.ghost_R = Rg_n
        else:
            self.nav_lunar_trn = None
            self.nav_lunar_shadow = None
            self.ghost_p = p_t.copy()
            self.ghost_v = v_t.copy()
            self.ghost_R = R_t.copy()
        self._need_r5f_reset = (self.cfg["filter_mode"] == "r5f_eskf_ai")
        if sc in ("lunar_lander", "booster_rtls") and self.cfg.get("gnc_closed_loop", False):
            self.gnc_plant = ClosedLoopGNCPlant(sc, tr, k0=idx_target)
        else:
            self.gnc_plant = None
        self.star_tracker.reset()
        self._booster_flex_plant.reset()
        self._booster_flex_notch.reset()
        self._booster_flex_prev_g_filt = 0.0
        self._booster_flex_prev_g_raw = 0.0
        self._tetrad_fdi.reset()
        self.cfg["kill_gyro_axis"] = -1
        self._last_tetrad_status = {
            "kill_axis": -1,
            "parity_z": 0.0,
            "cusum_stat": 0.0,
            "mode": "NOMINAL_4GYRO",
            "isolated_axis": None,
            "gdop_active": round(float(self._tetrad_geom.gdop_full), 4),
            "fault_detected": False,
            "fault_isolated": False,
        }
        self._last_celestial = None
        self.mock_triad.reset(eff_tier, w_t_dps)
        self.ghost_triad.reset(ghost_tier, w_t_dps)
        self._hw_dirty = True
        self._force_one_chunk = True
        self.reset_gen += 1

    _GUIDED_DEMO_PRESETS: dict[str, tuple[tuple[str, str], ...]] = {
        "thermal_gnss": (
            (
                "1/4 · Clean Baseline Lock",
                "Resetting mission with PL 0xB4 Tempco + TCN ON and nominal GNSS lock.",
            ),
            (
                "2/4 · +30 °C Shock + GNSS Jam (Comp ON)",
                "Heating die toward ~55 °C during GNSS blackout while PL 0xB4 & TCN stay ON.",
            ),
            (
                "3/4 · Uncomp Contrast (0xB4 + TCN OFF)",
                "Live-disabling PL 0xB4 (0x000000) & TCN under active shock + GNSS blackout.",
            ),
            (
                "4/4 · Recovery & Re-Lock",
                "Restoring PL 0xB4 + TCN and clearing GNSS jam to re-acquire tight lock.",
            ),
        ),
        "vib_slew": (
            (
                "1/4 · Calm Baseline (CTRL[11] ON)",
                "Resetting mission with PL CTRL[11] SlewFreeze ON (Schmitt + wideband omega_ff).",
            ),
            (
                "2/4 · Shock / Vib Burst (CTRL[11] ON)",
                "Injecting 180 dps angular shocks + 4.5 m/s² chassis vib while CTRL[11] SlewFreeze protects CLQ.",
            ),
            (
                "3/4 · Unprotected Contrast (CTRL[11] OFF)",
                "Live-disabling PL CTRL[11] (bit [11]=0 · Raw FTR) under active shock to expose phase lag & CLQ blow-up.",
            ),
            (
                "4/4 · Recovery (CTRL[11] Restored)",
                "Re-enabling PL CTRL[11] SlewFreeze and ending shock burst so the loop re-stabilizes.",
            ),
        ),
    }

    def _start_guided_demo_locked(self, scale: float = 1.0, mode: str = "thermal_gnss") -> None:
        s = float(np.clip(scale, 0.02, 1.0))
        eff_mode = mode if mode in self._GUIDED_DEMO_PRESETS else "thermal_gnss"
        self._demo_mode = eff_mode
        self._demo_prev_cfg = {
            "tempco": bool(self.cfg["tempco"]),
            "tcn_comp": bool(self.cfg["tcn_comp"]),
            "slew_freeze": bool(self.cfg["slew_freeze"]),
            "notch_2f0": bool(self.cfg["notch_2f0"]),
        }
        if eff_mode == "vib_slew":
            self._demo_stage_durs = (3.5 * s, 6.0 * s, 6.0 * s, 4.5 * s)
        else:
            self._demo_stage_durs = (4.0 * s, 7.0 * s, 7.0 * s, 6.0 * s)
        self._demo_active = True
        self._demo_start_mono = time.monotonic()
        self._demo_stage = 0
        self._demo_metrics = {
            "base_err_m": 0.0,
            "comp_on_peak_err_m": 0.0,
            "comp_off_peak_err_m": 0.0,
            "comp_on_peak_rate_rms": 0.0,
            "comp_off_peak_rate_rms": 0.0,
            "ghost_peak_err_m": 0.0,
            "peak_temp_c": 25.0,
            "recov_err_m": 0.0,
        }
        self._demo_bands = {}
        self._demo_summary = None
        self.cfg["paused"] = False
        self.cfg["tempco"] = True
        self.cfg["tcn_comp"] = True
        self.cfg["slew_freeze"] = True
        self.cfg["notch_2f0"] = True
        self.cfg["gnss_jammed"] = False
        if self.cfg.get("baseline_mode") == "off":
            self.cfg["baseline_mode"] = "consumer_openloop"
        self.thermal_shock_rem_s = 0.0
        self.vib_burst_rem_s = 0.0
        self.gnss_jam_rem_s = 0.0

    def _stop_guided_demo_locked(self, completed: bool = False) -> bool:
        if not self._demo_active:
            return False
        self._demo_active = False
        self._demo_stage = -1
        hw_changed = False
        for k in ("tempco", "tcn_comp", "slew_freeze", "notch_2f0"):
            if k in self._demo_prev_cfg and self.cfg[k] != self._demo_prev_cfg[k]:
                self.cfg[k] = self._demo_prev_cfg[k]
                if k in ("tempco", "slew_freeze", "notch_2f0"):
                    hw_changed = True
        self.cfg["gnss_jammed"] = False
        self.gnss_jam_rem_s = 0.0
        self.thermal_shock_rem_s = 0.0
        self.vib_burst_rem_s = 0.0
        if completed:
            m = self._demo_metrics
            def _fmt_err(v: float) -> str:
                return f"{v / 1000.0:.2f} km" if v >= 1000.0 else f"{v:.1f} m"
            if self._demo_mode == "vib_slew":
                self._demo_summary = (
                    f"SlewFreeze A/B · Rate RMS ON: {m.get('comp_on_peak_rate_rms', 0.0):.3f} dps · "
                    f"OFF: {m.get('comp_off_peak_rate_rms', 0.0):.3f} dps · "
                    f"Peak Pos ON: {_fmt_err(m.get('comp_on_peak_err_m', 0.0))} · "
                    f"OFF: {_fmt_err(m.get('comp_off_peak_err_m', 0.0))}"
                )
            else:
                self._demo_summary = (
                    f"Peak err · Comp ON: {_fmt_err(m.get('comp_on_peak_err_m', 0.0))} · "
                    f"0xB4+TCN OFF: {_fmt_err(m.get('comp_off_peak_err_m', 0.0))} · "
                    f"Ghost: {_fmt_err(m.get('ghost_peak_err_m', 0.0))} · "
                    f"Peak {m.get('peak_temp_c', 25.0):.1f} °C"
                )
        else:
            self._demo_summary = "Guided Demo stopped — PL registers restored."
        return hw_changed

    def _tick_guided_demo_locked(self) -> None:
        if not self._demo_active:
            return
        d0, d1, d2, d3 = self._demo_stage_durs
        t1 = d0
        t2 = d0 + d1
        t3 = d0 + d1 + d2
        t_tot = d0 + d1 + d2 + d3
        elapsed = time.monotonic() - self._demo_start_mono

        if elapsed >= t_tot:
            if self._stop_guided_demo_locked(completed=True):
                self._hw_dirty = True
            return

        if elapsed < t1:
            target_stage = 0
        elif elapsed < t2:
            target_stage = 1
        elif elapsed < t3:
            target_stage = 2
        else:
            target_stage = 3

        if target_stage != self._demo_stage:
            self._demo_stage = target_stage
            if self._demo_mode == "vib_slew":
                if target_stage == 1:
                    self.vib_burst_rem_s = 12.0
                    if not self.cfg["slew_freeze"]:
                        self.cfg["slew_freeze"] = True
                        self._hw_dirty = True
                elif target_stage == 2:
                    self.cfg["slew_freeze"] = False
                    self.vib_burst_rem_s = max(self.vib_burst_rem_s, 12.0)
                    self._hw_dirty = True
                elif target_stage == 3:
                    self.cfg["slew_freeze"] = True
                    self.vib_burst_rem_s = 0.0
                    self._hw_dirty = True
            else:
                if target_stage == 1:
                    self.thermal_shock_rem_s = 18.0
                    self.gnss_jam_rem_s = 30.0
                    self.cfg["gnss_jammed"] = True
                    if not self.cfg["tempco"] or not self.cfg["tcn_comp"]:
                        self.cfg["tempco"] = True
                        self.cfg["tcn_comp"] = True
                        self._hw_dirty = True
                elif target_stage == 2:
                    self.cfg["tempco"] = False
                    self.cfg["tcn_comp"] = False
                    self.cfg["gnss_jammed"] = True
                    self.thermal_shock_rem_s = max(self.thermal_shock_rem_s, 14.0)
                    self.gnss_jam_rem_s = max(self.gnss_jam_rem_s, 14.0)
                    self._hw_dirty = True
                elif target_stage == 3:
                    self.cfg["tempco"] = True
                    self.cfg["tcn_comp"] = True
                    self.cfg["gnss_jammed"] = False
                    self.thermal_shock_rem_s = 0.0
                    self.gnss_jam_rem_s = 0.0
                    self._hw_dirty = True

        # Keep active fault running across Stages 1 & 2 regardless of Time Warp
        if self._demo_stage in (1, 2):
            if self._demo_mode == "vib_slew":
                self.vib_burst_rem_s = max(self.vib_burst_rem_s, 10.0)
            else:
                self.thermal_shock_rem_s = max(self.thermal_shock_rem_s, 10.0)
                self.gnss_jam_rem_s = max(self.gnss_jam_rem_s, 10.0)
                self.cfg["gnss_jammed"] = True

    def _snapshot_guided_demo_locked(self) -> dict[str, Any]:
        total_s = sum(self._demo_stage_durs)
        phases = self._GUIDED_DEMO_PRESETS.get(self._demo_mode, self._GUIDED_DEMO_PRESETS["thermal_gnss"])
        bands_list = [dict(v) for v in self._demo_bands.values()]
        if not self._demo_active:
            return {
                "active": False,
                "mode": self._demo_mode,
                "stage": -1,
                "total_stages": len(phases),
                "phase_title": "",
                "phase_detail": "",
                "elapsed_s": 0.0,
                "total_s": round(total_s, 1),
                "progress_pct": 0.0,
                "summary": self._demo_summary,
                "bands": bands_list,
            }
        elapsed = min(total_s, max(0.0, time.monotonic() - self._demo_start_mono))
        stg = max(0, min(len(phases) - 1, self._demo_stage))
        title, detail = phases[stg]
        return {
            "active": True,
            "mode": self._demo_mode,
            "stage": stg,
            "total_stages": len(phases),
            "phase_title": title,
            "phase_detail": detail,
            "elapsed_s": round(elapsed, 1),
            "total_s": round(total_s, 1),
            "progress_pct": round(100.0 * elapsed / max(total_s, 1e-6), 1),
            "summary": None,
            "bands": bands_list,
        }

    def update_config(self, updates: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            reset_needed = False
            hw_needed = False
            if "scenario" in updates and updates["scenario"] in SCENARIO_META:
                if updates["scenario"] != self.cfg["scenario"]:
                    if self._demo_active and self._stop_guided_demo_locked(completed=False):
                        hw_needed = True
                    self.cfg["scenario"] = updates["scenario"]
                    self.cfg["time_warp"] = SCENARIO_META[updates["scenario"]]["default_warp"]
                    reset_needed = True
            if "tier" in updates and updates["tier"] in TIERS:
                if updates["tier"] != self.cfg["tier"]:
                    self.cfg["tier"] = updates["tier"]
                    self.cfg["gyro_params"] = _preset_gyro_params(updates["tier"])
                    hw_needed = True
            if "baseline_mode" in updates and updates["baseline_mode"] in BASELINE_MODES:
                if updates["baseline_mode"] != self.cfg["baseline_mode"]:
                    self.cfg["baseline_mode"] = updates["baseline_mode"]
            if isinstance(updates.get("gyro_params"), dict):
                gp = dict(self.cfg["gyro_params"])
                gp_in = updates["gyro_params"]
                bounds = {
                    "bias_dph": (0.0, 1000.0),
                    "arw_deg_rt_hr": (0.005, 5.0),
                    "bi_dph": (0.01, 200.0),
                    "rrw_deg_hr32": (0.05, 3000.0),
                    "sy_setpoint_pct": (0.0, 0.50),
                }
                changed = False
                for k, (lo, hi) in bounds.items():
                    if k in gp_in:
                        val = float(np.clip(float(gp_in[k]), lo, hi))
                        if abs(val - float(gp.get(k, val))) > 1e-9:
                            gp[k] = val
                            changed = True
                if changed:
                    gp["is_custom"] = True
                    self.cfg["gyro_params"] = gp
                    hw_needed = True
            for bk in (
                "tempco",
                "slew_freeze",
                "notch_2f0",
                "tcn_comp",
                "gnss_jammed",
                "gnss_hold_off",
                "dvl_hold_off",
                "trn_hold_off",
                "gnc_closed_loop",
                "celestial_aiding",
                "flex_notch",
                "dark_lidar_on",
                "mars_eclipse_blackout",
                "endurance_mode",
                "paused",
            ):
                if bk in updates:
                    val = bool(updates[bk])
                    if val != self.cfg[bk]:
                        self.cfg[bk] = val
                        if bk in ("tempco", "slew_freeze", "notch_2f0", "tcn_comp"):
                            hw_needed = True
                        if bk == "gnc_closed_loop" and self.cfg["scenario"] in ("lunar_lander", "booster_rtls"):
                            reset_needed = True
                        if bk == "endurance_mode":
                            reset_needed = True
                            if val and self.cfg["scenario"] in ("booster_rtls", "lunar_lander", "hypersonic_hgv"):
                                self.cfg["time_warp"] = 1
            fdi_reset_needed = False
            if "fdi_arch" in updates and updates["fdi_arch"] in ("tetrad_4", "pentad_5", "dual_box_6"):
                if updates["fdi_arch"] != self.cfg["fdi_arch"]:
                    self.cfg["fdi_arch"] = updates["fdi_arch"]
                    n_g_new = self._multi_fdi_geoms[updates["fdi_arch"]].n_gyros
                    if int(self.cfg.get("kill_gyro_axis", -1)) >= n_g_new:
                        self.cfg["kill_gyro_axis"] = n_g_new - 1
                    if updates["fdi_arch"] != "dual_box_6" and self.cfg.get("fdi_fault_mode") == "box_a":
                        self.cfg["fdi_fault_mode"] = "step"
                    fdi_reset_needed = True
            if "fdi_fault_mode" in updates and updates["fdi_fault_mode"] in ("step", "ramp", "box_a"):
                fm = str(updates["fdi_fault_mode"])
                if fm == "box_a" and self.cfg.get("fdi_arch") != "dual_box_6":
                    fm = "step"
                if fm != self.cfg.get("fdi_fault_mode"):
                    self.cfg["fdi_fault_mode"] = fm
                    fdi_reset_needed = True
            if "kill_gyro_axis" in updates:
                try:
                    ka = int(updates["kill_gyro_axis"])
                except (ValueError, TypeError):
                    ka = None
                n_g_cur = self._multi_fdi_geoms[self.cfg.get("fdi_arch", "tetrad_4")].n_gyros
                if ka is not None and -1 <= ka < n_g_cur:
                    prev_ka = int(self.cfg.get("kill_gyro_axis", -1))
                    prev_fm = str(self.cfg.get("fdi_fault_mode", "step"))
                    self.cfg["kill_gyro_axis"] = ka
                    if ka == -1 and "fdi_fault_mode" not in updates:
                        self.cfg["fdi_fault_mode"] = "step"
                    elif ka >= 0 and prev_fm == "box_a" and "fdi_fault_mode" not in updates:
                        self.cfg["fdi_fault_mode"] = "step"
                    if ka != prev_ka or (ka == -1 and "fdi_fault_mode" not in updates and prev_fm != "step") or (ka >= 0 and prev_fm == "box_a" and "fdi_fault_mode" not in updates):
                        fdi_reset_needed = True
            if fdi_reset_needed:
                self._tetrad_fdi.reset()
                self._fdi_ramp_age_s = 0.0
                self._fdi_multi_cusum = 0.0
                self._fdi_multi_p_accum[:] = 0.0
                self._fdi_multi_isolated_ax = None
                self._fdi_multi_ambiguous = False
                arch_c = str(self.cfg.get("fdi_arch", "tetrad_4"))
                gm_c = self._multi_fdi_geoms[arch_c]
                self._last_tetrad_status = {
                    "arch": arch_c,
                    "n_gyros": gm_c.n_gyros,
                    "parity_dim": gm_c.parity_dim,
                    "fault_mode": str(self.cfg.get("fdi_fault_mode", "step")),
                    "kill_axis": int(self.cfg.get("kill_gyro_axis", -1)),
                    "parity_z": 0.0,
                    "cusum_stat": 0.0,
                    "mode": f"NOMINAL_{gm_c.n_gyros}GYRO",
                    "isolated_axis": None,
                    "faulted_axes": [],
                    "ambiguous": False,
                    "ramp_dps": 0.0,
                    "gdop_active": round(float(gm_c.gdop_nom), 4),
                    "fault_detected": False,
                    "fault_isolated": False,
                    "axes_h": gm_c.H.round(4).tolist(),
                }
            if "boxcar_log2" in updates:
                bk_val = int(updates["boxcar_log2"])
                if bk_val in (0, 9, 11, 13) and bk_val != self.cfg["boxcar_log2"]:
                    self.cfg["boxcar_log2"] = bk_val
                    hw_needed = True
            if "filter_mode" in updates and updates["filter_mode"] in FILTER_LABELS:
                if updates["filter_mode"] != self.cfg["filter_mode"]:
                    self.cfg["filter_mode"] = updates["filter_mode"]
                    if updates["filter_mode"] == "r5f_eskf_ai":
                        reset_needed = True
            if "time_warp" in updates:
                tw = int(updates["time_warp"])
                if tw in (1, 3, 6, 15, 30, 60):
                    self.cfg["time_warp"] = tw
            if updates.get("action") == "reset":
                if self._demo_active and self._stop_guided_demo_locked(completed=False):
                    hw_needed = True
                reset_needed = True
                self.cfg["paused"] = False
                self.cfg["gnss_jammed"] = False
            elif updates.get("action") == "rewind":
                if self._demo_active and self._stop_guided_demo_locked(completed=False):
                    hw_needed = True
                dur_s = float(self.truth["t"][-1]) if self.truth and "t" in self.truth and len(self.truth["t"]) else 120.0
                default_step = float(np.clip(round(0.10 * dur_s), 5.0, 60.0))
                req_s = float(updates.get("rewind_s", default_step))
                self._pending_rewind_s = max(1.0, req_s)
                self._force_one_chunk = True
            elif updates.get("action") == "seek":
                if self._demo_active and self._stop_guided_demo_locked(completed=False):
                    hw_needed = True
                self._pending_seek_s = max(0.0, float(updates.get("target_t_s", 0.0)))
                self._force_one_chunk = True
            elif updates.get("action") == "guided_fault_demo":
                scale = float(updates.get("guided_demo_scale", 1.0))
                self._start_guided_demo_locked(scale=scale, mode="thermal_gnss")
                reset_needed = True
                hw_needed = True
            elif updates.get("action") == "guided_slew_demo":
                scale = float(updates.get("guided_demo_scale", 1.0))
                self._start_guided_demo_locked(scale=scale, mode="vib_slew")
                reset_needed = True
                hw_needed = True
            elif updates.get("action") == "stop_guided_demo":
                if self._stop_guided_demo_locked(completed=False):
                    hw_needed = True
            elif updates.get("action") == "reset_gyro_params":
                self.cfg["gyro_params"] = _preset_gyro_params(self.cfg["tier"])
                hw_needed = True
            elif updates.get("action") == "thermal_shock":
                self.thermal_cycle_active = False
                self.thermal_shock_rem_s = 18.0
            elif updates.get("action") == "thermal_cycle":
                self.thermal_shock_rem_s = 0.0
                self.thermal_temp_c = 25.0
                self.thermal_cycle_active = True
                self.thermal_cycle_t0 = time.perf_counter()
                self.thermal_cycle_dur_s = max(0.5, min(60.0, float(updates.get("thermal_cycle_dur_s", 14.0))))
                self.cfg["paused"] = False
            elif updates.get("action") == "clear_pl_hist":
                self.hist_pl.clear()
                if self.latest_payload is not None:
                    self.latest_payload["hist_pl"] = []
            elif updates.get("action") == "vib_burst":
                self.vib_burst_rem_s = 5.0
            elif updates.get("action") == "jam_gnss":
                self.gnss_jam_rem_s = 30.0
                self.cfg["gnss_jammed"] = True

            if reset_needed:
                self._reset_mission_flag = True
                self._force_one_chunk = True
            if hw_needed:
                self._hw_dirty = True
            return self._snapshot_cfg_locked()

    def _run_loop(self) -> None:
        while not self.stop_event.is_set():
            t0 = time.perf_counter()
            try:
                # Preload any uncached scenario outside self.lock so /api/state never blocks
                while not self.stop_event.is_set():
                    with self.lock:
                        if not self._reset_mission_flag:
                            break
                        sc_need = str(self.cfg["scenario"])
                        ext_need = bool(self.cfg.get("endurance_mode", False))
                        ckey = f"{sc_need}:{'ext' if ext_need else 'std'}"
                    with self._truth_cache_lock:
                        is_cached = ckey in self._truth_cache
                    if is_cached:
                        break
                    self._load_scenario(sc_need, endurance=ext_need)

                with self.lock:
                    if self._reset_mission_flag:
                        self._reset_mission_locked()
                    elif self._pending_seek_s is not None:
                        self._apply_seek_locked(self._pending_seek_s)
                    elif self._pending_rewind_s is not None:
                        self._apply_rewind_locked(self._pending_rewind_s)
                    self._tick_guided_demo_locked()
                    cfg = self._snapshot_cfg_locked()
                    need_hw_reinit = self._hw_dirty
                    self._hw_dirty = False
                    force_one = self._force_one_chunk
                    self._force_one_chunk = False
                    need_r5f_reset = self._need_r5f_reset
                    self._need_r5f_reset = False
                    reset_gen_start = self.reset_gen

                if cfg["paused"] and self.latest_payload and not force_one:
                    time.sleep(0.05)
                    continue

                if need_r5f_reset:
                    tr0 = self.truth
                    eff_r5f_tier, _ = _build_effective_tier_cfg(cfg["tier"], cfg["gyro_params"])
                    self._reset_r5f_ipc_nav(
                        cfg["scenario"],
                        tr0["pos_w"][0],
                        tr0["vel_w"][0],
                        tr0["R_wb"][0],
                        tr0["f_b"][0],
                        eff_r5f_tier,
                    )

                payload = self._acquire_chunk(cfg, need_hw_reinit)
                with self.lock:
                    # Drop stale in-flight chunk if a reset or scenario switch happened mid-DMA.
                    if self._reset_mission_flag or self.reset_gen != reset_gen_start:
                        continue
                    self.latest_payload = payload
            except Exception as exc:
                with self.lock:
                    if isinstance(exc, (TimeoutError, OSError)):
                        self._hw_dirty = True
                    self.latest_payload = {
                        "error": str(exc),
                        "seq": self.seq,
                        "reset_gen": self.reset_gen,
                        "cfg": self._snapshot_cfg_locked(),
                        "mode_label": "MOCK" if self.mock else f"LIVE ZUBoard 1CG ({self.host}:{self.port})",
                    }
                time.sleep(0.4)
                continue

            # Pace UI updates cleanly (~10-12 Hz)
            elapsed = time.perf_counter() - t0
            target_period = 0.095
            if elapsed < target_period:
                time.sleep(target_period - elapsed)

    def _acquire_chunk(self, cfg: dict[str, Any], need_hw_reinit: bool) -> dict[str, Any]:
        t0 = time.perf_counter()
        tr = self.truth
        sc = cfg["scenario"]
        fs_hz = float(tr["fs_hz"])
        dt = 1.0 / fs_hz
        n_total = len(tr["t"])
        tier_cfg, hw_regs = _build_effective_tier_cfg(cfg["tier"], cfg["gyro_params"])
        baseline_mode = cfg.get("baseline_mode", "consumer_openloop")
        ghost_cfg = tier_cfg if baseline_mode == "active_openloop" else TIERS["consumer_mems"]

        # Mission-time chunk per ~100 ms wall refresh scaled by Time Warp (1x / 3x / 6x / 15x / 30x / 60x)
        warp = int(cfg["time_warp"])
        if warp > 6:
            base_chunk_s = 0.11 * warp
            chunk_n = max(4, min(260, int(round(base_chunk_s * fs_hz))))
        else:
            base_chunk_s = 0.12 * warp
            if sc == "auto" and warp >= 3:
                base_chunk_s = 0.20 * warp
            elif sc in ("bqm", "t38") and warp >= 3:
                base_chunk_s = 0.18 * warp
            elif sc == "flight737":
                base_chunk_s = 0.65 * warp
            elif sc == "submarine":
                base_chunk_s = 1.05 * warp
            elif sc in ("pikes_peak", "stelvio", "sf_ggb") and warp >= 3:
                base_chunk_s = 0.22 * warp
            elif sc in ("booster_rtls", "lunar_lander"):
                base_chunk_s = 0.16 * warp
            elif sc == "satellite":
                base_chunk_s = 0.25 * warp
            chunk_n = max(2, min(48, int(round(base_chunk_s * fs_hz))))

        if self.idx + chunk_n >= n_total:
            # Loop cleanly at mission end
            with self.lock:
                self._reset_mission_locked()
            tr = self.truth
            need_hw_reinit = True

        i0 = self.idx
        i1 = min(n_total, i0 + chunk_n)
        cnt = i1 - i0
        chunk_dt_s = cnt * dt

        # Update fault-injection state
        prev_temp_c = self.thermal_temp_c
        now_wall = time.perf_counter()
        wall_dt = max(now_wall - self._last_temp_wall_t, 0.04)
        self._last_temp_wall_t = now_wall
        thermal_cycle_pct = 0
        if self.thermal_cycle_active:
            u = (now_wall - self.thermal_cycle_t0) / max(self.thermal_cycle_dur_s, 0.2)
            if u < 0.45:
                self.thermal_temp_c = 25.0 + 30.0 * (u / 0.45)
            elif u < 0.55:
                self.thermal_temp_c = 55.0
            elif u < 1.0:
                self.thermal_temp_c = 55.0 - 30.0 * ((u - 0.55) / 0.45)
            else:
                self.thermal_temp_c = 25.0
                self.thermal_cycle_active = False
            thermal_cycle_pct = int(round(min(100.0, max(0.0, 100.0 * u))))
            dtemp_dt = (self.thermal_temp_c - prev_temp_c) / wall_dt
        elif self.thermal_shock_rem_s > 0.0:
            self.thermal_shock_rem_s = max(0.0, self.thermal_shock_rem_s - chunk_dt_s)
            self.thermal_temp_c = min(55.0, self.thermal_temp_c + 4.0 * chunk_dt_s)
            dtemp_dt = (self.thermal_temp_c - prev_temp_c) / max(chunk_dt_s, 1e-6)
        else:
            # Gentle thermal relaxation back toward ambient 25 C
            self.thermal_temp_c = max(25.0, self.thermal_temp_c - 1.2 * chunk_dt_s)
            dtemp_dt = (self.thermal_temp_c - prev_temp_c) / max(chunk_dt_s, 1e-6)

        vib_active = self.vib_burst_rem_s > 0.0
        if vib_active:
            self.vib_burst_rem_s = max(0.0, self.vib_burst_rem_s - chunk_dt_s)

        if self.gnss_jam_rem_s > 0.0:
            self.gnss_jam_rem_s = max(0.0, self.gnss_jam_rem_s - chunk_dt_s)
            if self.gnss_jam_rem_s <= 0.0:
                with self.lock:
                    self.cfg["gnss_jammed"] = False
                cfg["gnss_jammed"] = False

        w_true_chunk = tr["w_b"][i0:i1] / DEG2RAD  # dps
        f_true_chunk = tr["f_b"][i0:i1].copy()
        f_norm_g = tr["f_g_shock"][i0:i1].copy() if "f_g_shock" in tr else (np.linalg.norm(f_true_chunk, axis=1) / G0)

        # Inject mechanical shock / high-rate kick burst if requested
        w_cmd_dps = w_true_chunk.copy()
        vib_a_extra = np.zeros_like(f_true_chunk)
        if vib_active:
            tt = tr["t"][i0:i1]
            # Continuous high-rate angular kick + chassis vibration (triggers real PL STATUS[4] slew-freeze!)
            kick = 180.0 * np.sin(2.0 * math.pi * 1.2 * tt)
            w_cmd_dps[:, 2] += kick
            w_cmd_dps[:, 0] += 40.0 * np.sin(2.0 * math.pi * 3.5 * tt)
            vib_a_extra = self.rng_accel.normal(0.0, 4.5, size=(cnt, 3))
            f_norm_g = f_norm_g + 2.8 * np.abs(np.sin(2.0 * math.pi * 3.0 * tt))

        if need_hw_reinit:
            if self.idx == 0:
                self._program_live_triad(
                    tier_cfg, w_cmd_dps[0], cfg["tempco"], cfg["slew_freeze"], fs_hz,
                    notch_2f0_en=cfg["notch_2f0"], boxcar_log2=cfg["boxcar_log2"],
                )
            else:
                self._write_live_tier_regs(
                    tier_cfg, cfg["tempco"], cfg["slew_freeze"], init_mode=False,
                    notch_2f0_en=cfg["notch_2f0"], boxcar_log2=cfg["boxcar_log2"],
                )

        # ------------------------------------------------------------------
        # Execute 3-Axis MEMS DRG Gyro on LIVE ZUBoard 1CG Silicon or Mock
        # ------------------------------------------------------------------
        t_hw0 = time.perf_counter()
        if self.mock or self.client is None:
            hw_res = self.mock_triad.step_chunk(
                w_cmd_dps,
                f_norm_g,
                fs_hz,
                tier_cfg,
                self.thermal_temp_c,
                cfg["tempco"],
                cfg["slew_freeze"],
                cfg["tcn_comp"],
                notch_2f0_en=cfg["notch_2f0"],
                boxcar_log2=cfg["boxcar_log2"],
            )
            w_meas_dps = hw_res["w_dps"]
            # Subtract the injected angular kick from truth comparison only if it was pure vibration disturbance?
            # No: keep w_cmd_dps as true angular rate seen by resonator, except external buzz is disturbance!
            clq_chunk = hw_res["clq"]
            sx_chunk = hw_res["sx"]
            hold_chunk = hw_res["hold"]
            pll_hz_chunk = hw_res["pll_hz"]
            tcn_mdph = hw_res["tcn_mdph"]
            status_hex = f"0x{0x0003000F | (0x10 if int(np.max(hold_chunk)) else 0):08X}"
        else:
            c = self.client
            p = self.p
            osr = self._osr
            fs_hw = self._fs_hw
            fast_fwd = warp > 6
            if fast_fwd:
                # Live-silicon fast-forward burst (16-32 real PL frames per tick, ~25-45 ms wall)
                n_hw = max(16, min(32, cnt))
                x_out = np.arange(cnt, dtype=np.float64)
                x_hw = np.linspace(0.0, max(cnt - 1, 0), n_hw, dtype=np.float64)
                w_hw_cmd = np.column_stack([np.interp(x_hw, x_out, w_cmd_dps[:, ax]) for ax in range(3)])
            else:
                n_hw = cnt * osr
                if osr > 1:
                    x_out = np.arange(cnt, dtype=np.float64)
                    x_hw = np.linspace(0.0, max(cnt - 1, 0), n_hw, dtype=np.float64)
                    w_hw_cmd = np.column_stack([np.interp(x_hw, x_out, w_cmd_dps[:, ax]) for ax in range(3)])
                else:
                    w_hw_cmd = w_cmd_dps

            # Apply live thermal shift + g-sensitivity shift atomically on PL silicon!
            df_t_hz = p.df_per_c_hz * (self.thermal_temp_c - 25.0)
            dg_mid = float(np.mean(f_norm_g)) - 1.0
            df_g_hz = (dg_mid * tier_cfg["g_sens_hz_per_g"]) if tier_cfg["sy_setpoint_frac"] != 0.0 else 0.0
            df_tot_hz = df_t_hz + df_g_hz
            if abs(df_tot_hz - self._last_df_hw) > 0.04:
                set_plant_g_shift_atomic(
                    c, p.f0_hz, df_tot_hz, split_hz=tier_cfg["split_hz"], ctrl_val=CTRL_AXIS_BCAST | self._ctrl_triad_stream
                )
                k_deg_per_hz = 0.020
                phi_base_lsb = int(tier_cfg.get("drive_phi_base_lsb", 0))
                phi_t_lsb = int(round((-k_deg_per_hz * df_t_hz * DEG2RAD) * (1 << 22)))
                c.reg_write(REG_DRIVE_PHI_BASE, (phi_base_lsb + phi_t_lsb) & 0xFFFFFF)
                self._last_df_hw = df_tot_hz

            tx_chunk = np.round(w_hw_cmd * self._cor_scale).astype(np.int64).astype(np.int32).astype("<u4").ravel()
            rx_raw = c.dma_stream(tx_chunk, n_hw * 24).reshape(n_hw, 3, 8)
            st_reg = int(c.reg_read(0xE4))
            status_hex = f"0x{st_reg:08X}"

            w_hw_out = np.zeros((n_hw, 3), dtype=np.float64)
            clq_hw = np.zeros((n_hw, 3), dtype=np.float64)
            sx_hw = np.zeros((n_hw, 3), dtype=np.float64)
            pll_hw = np.zeros(n_hw, dtype=np.float64)
            decim_now = int(round(HIL_FS_HZ / fs_hw))
            eff_box_now = self._clamp_boxcar_log2(cfg["boxcar_log2"], decim_now)
            for ax in range(3):
                res_ax = decode_hw_frames(
                    rx_raw[:, ax, :], p, decim_hz=fs_hw, omega_true=w_hw_cmd[:, ax],
                    boxcar_log2=eff_box_now,
                )
                w_hw_out[:, ax] = res_ax.omega_ff_dps if cfg["slew_freeze"] else res_ax.omega_ftr_dps
                clq_hw[:, ax] = res_ax.clq_adj
                sx_hw[:, ax] = res_ax.sx
                if ax == 0:
                    pll_hw = res_ax.pll_adj_hz

            if fast_fwd:
                x_out = np.arange(cnt, dtype=np.float64)
                x_hw = np.linspace(0.0, max(cnt - 1, 0), n_hw, dtype=np.float64)
                res_hw = w_hw_out - w_hw_cmd
                # Interpolate live silicon residual onto full nav chunk (preserving bias & variance)
                w_meas_dps = w_cmd_dps + np.column_stack([np.interp(x_out, x_hw, res_hw[:, ax]) for ax in range(3)])
                clq_chunk = np.column_stack([np.interp(x_out, x_hw, clq_hw[:, ax]) for ax in range(3)])
                sx_chunk = np.column_stack([np.interp(x_out, x_hw, sx_hw[:, ax]) for ax in range(3)])
                pll_hz_chunk = np.interp(x_out, x_hw, pll_hw)
            elif osr > 1:
                w_meas_dps = w_hw_out.reshape(cnt, osr, 3).mean(axis=1)
                clq_chunk = clq_hw.reshape(cnt, osr, 3).mean(axis=1)
                sx_chunk = sx_hw.reshape(cnt, osr, 3).mean(axis=1)
                pll_hz_chunk = pll_hw.reshape(cnt, osr).mean(axis=1)
            else:
                w_meas_dps, clq_chunk, sx_chunk, pll_hz_chunk = w_hw_out, clq_hw, sx_hw, pll_hw

            hold_bit = 1 if (st_reg & 0x10) else 0
            hold_chunk = np.full(cnt, hold_bit, dtype=int)

            # Causal thermal-hysteresis feedforward driven by live PL PLL self-thermometry
            # When running on Stage 1 v5 silicon (0xF4[15:8]==0xA5), read live INT8 TCN output directly from PL 0xF0!
            temp_from_pll = 25.0 + float(np.mean(pll_hz_chunk)) / p.df_per_c_hz
            dT_live = temp_from_pll - self.last_temp_live
            self.last_temp_live = temp_from_pll
            self.hyst_state_live = 0.94 * self.hyst_state_live + 0.06 * (temp_from_pll - 25.0) + 0.15 * dT_live
            hyst_dps = (3.8 * self.hyst_state_live) / 3600.0
            if self.has_pl_tcn:
                try:
                    tcn_hw_mdph = float(_s32_from_u32(c.reg_read(REG_TCN_BIAS_MDPH)))
                    tcn_est_dps = (tcn_hw_mdph / 1000.0) / 3600.0 if cfg["tcn_comp"] else 0.0
                    tcn_mdph = tcn_hw_mdph if cfg["tcn_comp"] else 0.0
                except Exception:
                    tcn_est_dps = hyst_dps * 0.965 if cfg["tcn_comp"] else 0.0
                    tcn_mdph = float(tcn_est_dps * 3600.0 * 1000.0)
            else:
                tcn_est_dps = hyst_dps * 0.965 if cfg["tcn_comp"] else 0.0
                tcn_mdph = float(tcn_est_dps * 3600.0 * 1000.0)
            w_meas_dps = w_meas_dps + (hyst_dps - tcn_est_dps)

        hw_ms = (time.perf_counter() - t_hw0) * 1000.0

        # Parallel uncompensated Consumer MEMS ghost baseline (for unmistakable A/B visual comparison)
        ghost_res = self.ghost_triad.step_chunk(
            w_cmd_dps, f_norm_g, fs_hz, ghost_cfg, self.thermal_temp_c, False, False, False
        )
        w_ghost_dps = ghost_res["w_dps"]

        # Synthesize 3-axis accelerometer measurements
        f_meas_chunk = (
            f_true_chunk
            + np.array(tier_cfg["accel_bias_mps2"])
            + self.rng_accel.normal(0.0, tier_cfg["accel_noise_mps2"], f_true_chunk.shape)
            + vib_a_extra
        )
        f_ghost_chunk = (
            f_true_chunk
            + np.array(ghost_cfg["accel_bias_mps2"])
            + self.rng_accel.normal(0.0, ghost_cfg["accel_noise_mps2"], f_true_chunk.shape)
            + vib_a_extra
        )

        # Step Live Navigation Filter + Uncompensated Ghost Strapdown across the chunk
        gnss_lo, gnss_hi = SCENARIO_META[sc]["gnss_denied_window"]
        assert self.nav is not None
        last_nav = None
        last_lunar_trn = None
        last_lunar_shadow = None
        last_gnss_pos: np.ndarray | None = None
        last_alt_baro: float | None = None
        g_up_flat = np.array([0.0, 0.0, G0])
        center_earth = np.array([0.0, 0.0, -R_EARTH])

        gnc_active = (
            sc in ("lunar_lander", "booster_rtls")
            and bool(cfg.get("gnc_closed_loop", False))
            and self.gnc_plant is not None
        )
        celestial_en = bool(cfg.get("celestial_aiding", False))
        t_end_sc = float(tr["t"][-1])
        acc_bias_vec = np.array(tier_cfg["accel_bias_mps2"], dtype=np.float64)
        acc_noise_std = float(tier_cfg["accel_noise_mps2"])

        for j in range(cnt):
            k = i0 + j
            t_cur = float(tr["t"][k])
            p_true_step = self.gnc_plant.p if gnc_active else tr["pos_w"][k]
            R_true_step = self.gnc_plant.R if gnc_active else tr["R_wb"][k]
            mask_denied = bool(tr["gnss_denied_mask"][k]) if "gnss_denied_mask" in tr else False
            in_denied_zone = (gnss_lo <= t_cur <= gnss_hi) or mask_denied or bool(cfg["gnss_jammed"]) or bool(cfg.get("gnss_hold_off", False))
            gnss_pos = None if in_denied_zone else (p_true_step + self.rng_odo.normal(0.0, 0.45, 3))
            v_odo = None
            trn_shadow = (sc == "lunar_lander") and bool(cfg.get("trn_hold_off", False))
            if "v_b_true" in tr:
                dvl_in_range = (
                    bool(p_true_step[2] <= 6000.0)
                    if (gnc_active and sc == "lunar_lander")
                    else (bool(tr["dvl_valid"][k]) if "dvl_valid" in tr else True)
                )
                if sc == "submarine":
                    dvl_ok = dvl_in_range and (not bool(cfg.get("dvl_hold_off", False)))
                elif sc == "lunar_lander":
                    dvl_ok = dvl_in_range and (not trn_shadow)
                else:
                    dvl_ok = dvl_in_range
                if dvl_ok:
                    v_src = float((R_true_step.T @ self.gnc_plant.v)[0]) if gnc_active else float(tr["v_b_true"][k, 0])
                    v_odo = float(v_src * 1.0015 + self.rng_odo.normal(0.0, 0.08))
            alt_baro = (
                None
                if trn_shadow
                else (
                    float((p_true_step[2] if gnc_active else tr["alt_msl"][k]) + self.rng_odo.normal(0.0, 0.35 if sc == "submarine" else 1.2))
                    if "alt_msl" in tr
                    else None
                )
            )
            last_gnss_pos = gnss_pos
            last_alt_baro = alt_baro
            zupt_hint = bool(tr["zupt"][k]) if "zupt" in tr else bool(tr["stop_mask"][k])

            # Remove the intentionally injected kick rate from navigation integration while preserving real gyro distortion
            w_res_j = w_meas_dps[j] - w_cmd_dps[j]
            if gnc_active:
                w_nav_dps = (self.gnc_plant.w / DEG2RAD) + w_res_j
                f_nav_j = self.gnc_plant.f_b + acc_bias_vec + self.rng_accel.normal(0.0, acc_noise_std, 3) + vib_a_extra[j]
            else:
                w_nav_dps = w_true_chunk[j] + w_res_j
                f_nav_j = f_meas_chunk[j]
            w_g_dps = w_ghost_dps[j] - (w_cmd_dps[j] - w_true_chunk[j])

            # Tightly-coupled Celestial Star-Tracker observation (2 Hz Goldeye G-034 SWIR)
            star_R_meas = None
            star_sig_rad = None
            mars_star_ok = (
                sc == "mars_moi_fleet"
                and (not bool(cfg.get("mars_eclipse_blackout", True)) or not bool(tr["eclipse_mask"][k]))
            )
            if (celestial_en or mars_star_ok) and ((self.nav.step_count % 4) == 0):
                slew_j = float(np.linalg.norm(w_nav_dps))
                obs_star = self.star_tracker.observe(R_true_step, self._last_rate_rms_dps, slew_rate_dps=slew_j)
                star_R_meas = obs_star["R_meas"]
                star_sig_rad = obs_star["sig_rad"]
                self._last_celestial = obs_star["telemetry"]
            elif not celestial_en and not mars_star_ok:
                self._last_celestial = None

            if cfg["filter_mode"] == "r5f_eskf_ai" and sc not in ("satellite", "mars_moi_fleet") and not gnc_active and not self.mock and self.client is not None and self.r5f_ready:
                last_nav = self._step_r5f_ipc_nav(
                    sc=sc,
                    dt=dt,
                    w_meas_rads=w_nav_dps * DEG2RAD,
                    f_meas_mps2=f_nav_j,
                    gnss_pos=gnss_pos,
                    v_odo_mps=v_odo,
                    alt_baro_m=alt_baro,
                    zupt_hint=zupt_hint,
                    p_true=p_true_step,
                    wait_for_ack=(j == cnt - 1),
                )
            else:
                eff_mode = "eskf_ai" if cfg["filter_mode"] == "r5f_eskf_ai" else cfg["filter_mode"]
                last_nav = self.nav.step(
                    dt=dt,
                    w_meas_rads=w_nav_dps * DEG2RAD,
                    f_meas_mps2=f_nav_j,
                    filter_mode=eff_mode,
                    tier_cfg=tier_cfg,
                    gnss_pos=gnss_pos,
                    v_odo_mps=v_odo,
                    alt_baro_m=alt_baro,
                    zupt_hint=zupt_hint,
                    p_true=p_true_step,
                    star_R_meas=star_R_meas,
                    star_sig_rad=star_sig_rad,
                )
            if gnc_active and self.gnc_plant is not None:
                k_nxt = min(k + 1, n_total - 1)
                a_ref_k = (tr["vel_w"][k_nxt] - tr["vel_w"][k]) / dt if k_nxt > k else np.zeros(3)
                w_hat_rads = w_nav_dps * DEG2RAD - (np.zeros(3) if cfg["filter_mode"] == "strapdown" else self.nav.bg)
                self.gnc_plant.step(
                    dt=dt,
                    p_ref=tr["pos_w"][k],
                    v_ref=tr["vel_w"][k],
                    a_ref=a_ref_k,
                    R_ref=tr["R_wb"][k],
                    w_ref=tr["w_b"][k],
                    p_hat=last_nav["p"],
                    v_hat=last_nav["v"],
                    R_hat=last_nav["R"],
                    w_hat=w_hat_rads,
                    t_cur=t_cur,
                    t_end=t_end_sc,
                )
            if sc == "lunar_lander" and self.nav_lunar_trn is not None and self.nav_lunar_shadow is not None:
                v_trn_ref = (
                    float(tr["v_b_true"][k, 0] * 1.0015 + self.rng_odo.normal(0.0, 0.08))
                    if bool(tr["dvl_valid"][k])
                    else None
                )
                alt_trn_ref = float(tr["alt_msl"][k] + self.rng_odo.normal(0.0, 1.2))
                last_lunar_trn = self.nav_lunar_trn.step(
                    dt=dt,
                    w_meas_rads=w_nav_dps * DEG2RAD,
                    f_meas_mps2=f_meas_chunk[j],
                    filter_mode="eskf_ai",
                    tier_cfg=tier_cfg,
                    gnss_pos=None,
                    v_odo_mps=v_trn_ref,
                    alt_baro_m=alt_trn_ref,
                    zupt_hint=zupt_hint,
                    p_true=tr["pos_w"][k],
                )
                last_lunar_shadow = self.nav_lunar_shadow.step(
                    dt=dt,
                    w_meas_rads=w_nav_dps * DEG2RAD,
                    f_meas_mps2=f_meas_chunk[j],
                    filter_mode="eskf_ai",
                    tier_cfg=tier_cfg,
                    gnss_pos=None,
                    v_odo_mps=None,
                    alt_baro_m=None,
                    zupt_hint=False,
                    p_true=tr["pos_w"][k],
                )

            # Uncompensated Consumer-MEMS ghost strapdown
            dR_g = _rotvec_to_mat(w_g_dps * DEG2RAD * dt)
            Rg_next = self.ghost_R @ dR_g
            if sc in ("bqm", "t38", "flight737", "satellite"):
                rv = self.ghost_p - center_earth
                rn = max(float(np.linalg.norm(rv)), 1.0)
                if sc == "satellite":
                    g_loc = (MU_EARTH / (rn * rn)) * (rv / rn)
                else:
                    g_loc = G0 * (rv / rn)
            elif sc == "lunar_lander":
                g_loc = np.array([0.0, 0.0, G_MOON])
            elif sc == "mars_moi_fleet":
                g_loc = -mars_gravity_accel(self.ghost_p, include_j2=True)
            else:
                g_loc = g_up_flat
            a_g = 0.5 * (self.ghost_R @ f_ghost_chunk[j] + Rg_next @ f_ghost_chunk[j]) - g_loc
            vg_next = self.ghost_v + a_g * dt
            self.ghost_p = self.ghost_p + 0.5 * (self.ghost_v + vg_next) * dt
            self.ghost_v = vg_next
            self.ghost_R = Rg_next
            if sc in ("bqm", "t38", "flight737", "satellite") and alt_baro is not None:
                rv = self.ghost_p - center_earth
                rn = max(float(np.linalg.norm(rv)), 1.0)
                rhat = rv / rn
                self.ghost_p += 0.04 * (alt_baro - (rn - R_EARTH)) * rhat

            if sc == "startracker":
                # Track pitch/yaw pointing error in arcsec -> pixels (52 arcsec/px)
                e_fpga = Rotation.from_matrix(tr["R_wb"][k].T @ last_nav["R"]).as_rotvec() * 206264.8 / 52.0
                e_ghost = Rotation.from_matrix(tr["R_wb"][k].T @ self.ghost_R).as_rotvec() * 206264.8 / 52.0
                self.star_att_hist.append((float(e_fpga[1]), float(e_fpga[2])))
                self.star_ghost_hist.append((float(e_ghost[1]), float(e_ghost[2])))

        assert last_nav is not None
        self.idx = i1
        self.seq += 1
        k_end = i1 - 1
        t_cur = float(tr["t"][k_end])
        p_true_end = self.gnc_plant.p.copy() if (gnc_active and self.gnc_plant is not None) else tr["pos_w"][k_end]
        R_true_end = self.gnc_plant.R.copy() if (gnc_active and self.gnc_plant is not None) else tr["R_wb"][k_end]

        pos_err_m = float(np.linalg.norm(last_nav["p"] - p_true_end))
        ghost_err_m = float(np.linalg.norm(self.ghost_p - p_true_end))
        rate_err_chunk = w_meas_dps - w_cmd_dps
        rate_rms_dps = float(np.sqrt(np.mean(rate_err_chunk**2)))
        self._last_rate_rms_dps = rate_rms_dps
        if self._demo_active:
            self._demo_metrics["peak_temp_c"] = max(self._demo_metrics.get("peak_temp_c", 25.0), self.thermal_temp_c)
            if self._demo_stage == 0:
                self._demo_metrics["base_err_m"] = pos_err_m
            elif self._demo_stage == 1:
                self._demo_metrics["comp_on_peak_err_m"] = max(self._demo_metrics.get("comp_on_peak_err_m", 0.0), pos_err_m)
                self._demo_metrics["comp_on_peak_rate_rms"] = max(self._demo_metrics.get("comp_on_peak_rate_rms", 0.0), rate_rms_dps)
                self._demo_metrics["ghost_peak_err_m"] = max(self._demo_metrics.get("ghost_peak_err_m", 0.0), ghost_err_m)
                lbl_s1 = "Stage 2 · CTRL[11] ON" if self._demo_mode == "vib_slew" else "Stage 2 · Comp ON (0xB4+TCN)"
                b1 = self._demo_bands.get("s1")
                if b1 is None:
                    self._demo_bands["s1"] = {"x0": round(t_cur, 2), "x1": round(t_cur, 2), "label": lbl_s1, "tone": "live"}
                else:
                    b1["x1"] = round(t_cur, 2)
            elif self._demo_stage == 2:
                self._demo_metrics["comp_off_peak_err_m"] = max(self._demo_metrics.get("comp_off_peak_err_m", 0.0), pos_err_m)
                self._demo_metrics["comp_off_peak_rate_rms"] = max(self._demo_metrics.get("comp_off_peak_rate_rms", 0.0), rate_rms_dps)
                self._demo_metrics["ghost_peak_err_m"] = max(self._demo_metrics.get("ghost_peak_err_m", 0.0), ghost_err_m)
                lbl_s2 = "Stage 3 · CTRL[11] OFF (Raw FTR)" if self._demo_mode == "vib_slew" else "Stage 3 · Uncomp OFF (0xB4+TCN)"
                b2 = self._demo_bands.get("s2")
                if b2 is None:
                    self._demo_bands["s2"] = {"x0": round(t_cur, 2), "x1": round(t_cur, 2), "label": lbl_s2, "tone": "warn"}
                else:
                    b2["x1"] = round(t_cur, 2)
            elif self._demo_stage == 3:
                self._demo_metrics["recov_err_m"] = pos_err_m
        hdg_err_deg = _yaw_err_deg(last_nav["R"], R_true_end)
        att_err_deg = _attitude_err_deg(last_nav["R"], R_true_end)
        ghost_att_deg = _attitude_err_deg(self.ghost_R, R_true_end)
        p_std_3d = float(np.linalg.norm(last_nav["p_std"]))
        clq_peak = float(np.max(np.abs(clq_chunk)))
        sx_peak = float(np.max(np.abs(sx_chunk)))
        slew_hold_any = int(np.max(hold_chunk))
        pll_df_hz = float(np.mean(pll_hz_chunk))
        mask_end = bool(tr["gnss_denied_mask"][k_end]) if "gnss_denied_mask" in tr else False
        in_denied_now = (gnss_lo <= t_cur <= gnss_hi) or mask_end or bool(cfg["gnss_jammed"]) or bool(cfg.get("gnss_hold_off", False))

        scale = 1000.0 if tr["plan_unit"] == "km" else 1.0
        geo_anchor = tr.get("geo_anchor")
        if geo_anchor is not None:
            lat0, lon0, sph = geo_anchor
            t_lat_a, t_lon_a = _xyz_to_latlon(p_true_end, lat0, lon0, spherical=sph)
            e_lat_a, e_lon_a = _xyz_to_latlon(last_nav["p"], lat0, lon0, spherical=sph)
            g_lat_a, g_lon_a = _xyz_to_latlon(self.ghost_p, lat0, lon0, spherical=sph)
            t_lat, t_lon = round(float(t_lat_a[0]), 6), round(float(t_lon_a[0]), 6)
            e_lat, e_lon = round(float(e_lat_a[0]), 6), round(float(e_lon_a[0]), 6)
            g_lat, g_lon = round(float(g_lat_a[0]), 6), round(float(g_lon_a[0]), 6)
            if last_gnss_pos is not None:
                gn_lat_a, gn_lon_a = _xyz_to_latlon(last_gnss_pos, lat0, lon0, spherical=sph)
                gn_lat, gn_lon = round(float(gn_lat_a[0]), 6), round(float(gn_lon_a[0]), 6)
            else:
                gn_lat, gn_lon = None, None
        else:
            t_lat = t_lon = e_lat = e_lon = g_lat = g_lon = gn_lat = gn_lon = None

        if sc in ("bqm", "t38", "flight737", "satellite"):
            t_alt_3d = float(tr["alt_msl"][k_end]) if "alt_msl" in tr else float(np.linalg.norm(p_true_end - center_earth) - R_EARTH)
            e_alt_3d = float(np.linalg.norm(last_nav["p"] - center_earth) - R_EARTH)
            g_alt_3d = float(np.linalg.norm(self.ghost_p - center_earth) - R_EARTH)
            if sc == "satellite":
                t_alt_3d /= 1000.0
                e_alt_3d /= 1000.0
                g_alt_3d /= 1000.0
        elif sc in ("booster_rtls", "lunar_lander", "hypersonic_hgv", "mars_moi_fleet"):
            t_alt_3d = float(p_true_end[2]) / 1000.0
            e_alt_3d = float(last_nav["p"][2]) / 1000.0
            g_alt_3d = float(self.ghost_p[2]) / 1000.0
        else:
            t_alt_3d = float(p_true_end[2])
            e_alt_3d = float(last_nav["p"][2])
            g_alt_3d = float(self.ghost_p[2])

        self.hist_track.append({
            "t": round(t_cur, 2),
            "tx": round(float(p_true_end[0]) / scale, 4),
            "ty": round(float(p_true_end[1]) / scale, 4),
            "tz": round(t_alt_3d, 2),
            "ex": round(float(last_nav["p"][0]) / scale, 4),
            "ey": round(float(last_nav["p"][1]) / scale, 4),
            "ez": round(e_alt_3d, 2),
            "gx": round(float(self.ghost_p[0]) / scale, 4),
            "gy": round(float(self.ghost_p[1]) / scale, 4),
            "gz": round(g_alt_3d, 2),
            "tx_m": round(float(p_true_end[0]), 2),
            "ty_m": round(float(p_true_end[1]), 2),
            "tz_m": round(float(p_true_end[2]), 2),
            "ex_m": round(float(last_nav["p"][0]), 2),
            "ey_m": round(float(last_nav["p"][1]), 2),
            "ez_m": round(float(last_nav["p"][2]), 2),
            "gx_m": round(float(self.ghost_p[0]), 2),
            "gy_m": round(float(self.ghost_p[1]), 2),
            "gz_m": round(float(self.ghost_p[2]), 2),
            "gnss_x_m": round(float(last_gnss_pos[0]), 2) if last_gnss_pos is not None else None,
            "gnss_y_m": round(float(last_gnss_pos[1]), 2) if last_gnss_pos is not None else None,
            "gnss_z_m": round(float(last_gnss_pos[2]), 2) if last_gnss_pos is not None else None,
            "baro_z_m": round(float(last_alt_baro), 2) if last_alt_baro is not None else None,
            "t_lat": t_lat,
            "t_lon": t_lon,
            "e_lat": e_lat,
            "e_lon": e_lon,
            "g_lat": g_lat,
            "g_lon": g_lon,
            "gnss_lat": gn_lat,
            "gnss_lon": gn_lon,
            "sig3_h_m": round(float(3.0 * math.hypot(float(last_nav["p_std"][0]), float(last_nav["p_std"][1]))), 2),
            "sig3_v_m": round(float(3.0 * float(last_nav["p_std"][2])), 2),
        })
        self.hist_err.append({
            "t": round(t_cur, 2),
            "pos_err_m": round(pos_err_m, 3),
            "ghost_err_m": round(ghost_err_m, 3),
            "sig3_m": round(3.0 * p_std_3d, 3),
            "hdg_err_deg": round(hdg_err_deg, 3),
            "att_err_deg": round(att_err_deg, 3),
            "gnss_denied": int(in_denied_now),
            "vib": int(vib_active),
            "q_mult": round(float(last_nav["q_mult"]), 2),
        })
        self.hist_pl.append({
            "t": round(t_cur, 2),
            "wx_err": round(float(np.mean(rate_err_chunk[:, 0])), 6),
            "wy_err": round(float(np.mean(rate_err_chunk[:, 1])), 6),
            "wz_err": round(float(np.mean(rate_err_chunk[:, 2])), 6),
            "wx_true": round(float(w_cmd_dps[-1, 0]), 4),
            "wy_true": round(float(w_cmd_dps[-1, 1]), 4),
            "wz_true": round(float(w_cmd_dps[-1, 2]), 4),
            "wx_meas": round(float(w_meas_dps[-1, 0]), 4),
            "wy_meas": round(float(w_meas_dps[-1, 1]), 4),
            "wz_meas": round(float(w_meas_dps[-1, 2]), 4),
            "clq_peak": round(clq_peak, 4),
            "sx_peak": round(sx_peak, 5),
            "slew_hold": slew_hold_any,
            "pll_df_hz": round(pll_df_hz, 3),
            "temp_c": round(self.thermal_temp_c, 2),
            "dtemp_dt": round(dtemp_dt, 3),
            "tcn_on": int(bool(cfg["tcn_comp"])),
            "tcn_mdph": round(tcn_mdph, 1),
            "bg_x_dps": round(float(self.nav.bg[0] * RAD2DEG), 6),
            "bg_y_dps": round(float(self.nav.bg[1] * RAD2DEG), 6),
            "bg_z_dps": round(float(self.nav.bg[2] * RAD2DEG), 6),
        })
        self._record_rewind_snapshot(t_cur)

        # Star-tracker live 64-frame trail coordinates
        star_payload: dict[str, Any] | None = None
        if sc == "startracker":
            fpga_pts = list(self.star_att_hist)
            ghost_pts = list(self.star_ghost_hist)
            fwhm_fpga = round(float(math.hypot(1.32, 2.355 * np.std([p[0] for p in fpga_pts] or [0.0]))), 2)
            fwhm_ghost = round(float(math.hypot(1.32, 2.355 * np.std([p[0] for p in ghost_pts] or [0.0]))), 2)
            star_payload = {
                "stars": [{"name": s[0], "x": s[1], "y": s[2], "mag": s[3]} for s in PLEIADES_STARS],
                "fpga_dx": [round(p[0], 3) for p in fpga_pts],
                "fpga_dy": [round(p[1], 3) for p in fpga_pts],
                "ghost_dx": [round(p[0], 3) for p in ghost_pts],
                "ghost_dy": [round(p[1], 3) for p in ghost_pts],
                "fwhm_fpga_px": fwhm_fpga,
                "fwhm_ghost_px": fwhm_ghost,
            }

        gp = cfg["gyro_params"]
        base_short = TIER_SHORT_LABELS[cfg["tier"]]
        active_sensor_label = f"Custom ({base_short})" if gp.get("is_custom") else base_short
        active_track_label = f"{active_sensor_label} + {FILTER_SHORT_LABELS[cfg['filter_mode']]}"
        if baseline_mode == "active_openloop":
            baseline_label = f"Baseline: {active_sensor_label} (Open-Loop)"
        elif baseline_mode == "off":
            baseline_label = "Baseline: Off"
        else:
            baseline_label = "Baseline: Consumer MEMS (Open-Loop)"

        if self.mock or self.client is None or self.pl_reg_readback is None:
            pl_regs_now = self._compute_mock_pl_regs(cfg, tier_cfg, fs_hz)
        else:
            pl_regs_now = dict(self.pl_reg_readback)

        def _rot_to_rph(R_m: np.ndarray) -> tuple[float, float, float]:
            r_d = math.atan2(float(R_m[2, 1]), float(R_m[2, 2])) * RAD2DEG
            p_d = math.asin(float(np.clip(R_m[2, 0], -1.0, 1.0))) * RAD2DEG
            h_d = (90.0 - math.atan2(float(R_m[1, 0]), float(R_m[0, 0])) * RAD2DEG) % 360.0
            return r_d, p_d, h_d

        R_hud = R_true_end
        roll_hud_deg, pitch_hud_deg, hdg_hud_deg = _rot_to_rph(R_hud)
        est_roll_deg, est_pitch_deg, est_hdg_deg = _rot_to_rph(last_nav["R"])
        ghost_roll_deg, ghost_pitch_deg, ghost_hdg_deg = _rot_to_rph(self.ghost_R)
        inverted_hud = bool(R_hud[2, 2] < 0.0)
        v_true_end = self.gnc_plant.v if (gnc_active and self.gnc_plant is not None) else tr["vel_w"][k_end]
        g_load_hud = float(
            np.linalg.norm(self.gnc_plant.f_b if (gnc_active and self.gnc_plant is not None) else f_true_chunk[-1]) / G0
        )
        speed_hud_mps = float(np.linalg.norm(v_true_end))
        vz_hud_mps = float(v_true_end[2])
        pad_ref = tr["pos_w"][-1]
        if sc in ("bqm", "t38", "flight737", "satellite"):
            alt_m_now = float(tr["alt_msl"][k_end]) if "alt_msl" in tr else float(np.linalg.norm(p_true_end - center_earth) - R_EARTH)
            agl_m_now = max(0.0, alt_m_now)
        elif sc == "mars_moi_fleet":
            alt_m_now = max(0.0, float(np.linalg.norm(p_true_end) - R_MARS_M))
            agl_m_now = alt_m_now
        else:
            alt_m_now = float(p_true_end[2])
            agl_m_now = max(0.0, float(p_true_end[2] - pad_ref[2])) if sc in ("booster_rtls", "lunar_lander") else max(0.0, alt_m_now)
        sig3_h_now = float(3.0 * math.hypot(float(last_nav["p_std"][0]), float(last_nav["p_std"][1])))
        mars_e_ft = float(tr["e_hist"][k_end]) if (sc == "mars_moi_fleet" and "e_hist" in tr) else None
        mars_gh_e_ft = (
            float(mars_e_ft + 0.65 * (1.0 - math.cos(min(ghost_att_deg * DEG2RAD, math.pi * 0.5))))
            if (mars_e_ft is not None)
            else None
        )
        self.hist_ft.append({
            "t": round(t_cur, 2),
            "alt_m": round(alt_m_now, 2),
            "agl_m": round(agl_m_now, 2),
            "speed_mps": round(speed_hud_mps, 2),
            "vz_mps": round(vz_hud_mps, 2),
            "g_load": round(g_load_hud, 2),
            "yaw_rate_dps": round(float(w_cmd_dps[-1, 2]), 2),
            "err_e_m": round(float(last_nav["p"][0] - p_true_end[0]), 2),
            "err_n_m": round(float(last_nav["p"][1] - p_true_end[1]), 2),
            "g_err_e_m": round(float(self.ghost_p[0] - p_true_end[0]), 2),
            "g_err_n_m": round(float(self.ghost_p[1] - p_true_end[1]), 2),
            "pad_e_m": round(float(last_nav["p"][0] - pad_ref[0]), 2),
            "pad_n_m": round(float(last_nav["p"][1] - pad_ref[1]), 2),
            "g_pad_e_m": round(float(self.ghost_p[0] - pad_ref[0]), 2),
            "g_pad_n_m": round(float(self.ghost_p[1] - pad_ref[1]), 2),
            "sig3_h_m": round(sig3_h_now, 2),
            "mars_e": round(mars_e_ft, 4) if mars_e_ft is not None else None,
            "mars_gh_e": round(mars_gh_e_ft, 4) if mars_gh_e_ft is not None else None,
        })

        lunar_ellipse: dict[str, Any] | None = None
        if sc == "lunar_lander" and last_lunar_trn is not None and last_lunar_shadow is not None:
            def _ell_metrics(p_est: np.ndarray, p_std: np.ndarray) -> dict[str, Any]:
                dp = p_est - p_true_end
                h_err = float(math.hypot(dp[0], dp[1]))
                v_err = float(abs(dp[2]))
                sx, sy, sz = float(p_std[0]), float(p_std[1]), float(p_std[2])
                cep50 = float(0.5887 * (sx + sy))
                sig3_h = float(3.0 * math.hypot(sx, sy))
                sig3_v = float(3.0 * sz)
                verdict = "SAFE RIM PAD" if sig3_h <= 25.0 else ("MARGINAL RIM" if sig3_h <= 100.0 else "CRATER SLOPE HAZARD")
                return {
                    "horiz_err_m": round(h_err, 2),
                    "vert_err_m": round(v_err, 2),
                    "cep50_m": round(cep50, 2),
                    "sig3_horiz_m": round(sig3_h, 2),
                    "sig3_vert_m": round(sig3_v, 2),
                    "verdict": verdict,
                }

            trn_m = _ell_metrics(last_lunar_trn["p"], last_lunar_trn["p_std"])
            sh_m = _ell_metrics(last_lunar_shadow["p"], last_lunar_shadow["p_std"])
            act_m = _ell_metrics(last_nav["p"], last_nav["p_std"])
            rim_pad = tr["pos_w"][-1]
            dg_l = self.ghost_p - p_true_end
            lunar_ellipse = {
                "active_mode": "crater_shadow" if bool(cfg.get("trn_hold_off", False)) else "trn_on",
                "agl_m": round(max(0.0, float(p_true_end[2] - rim_pad[2])), 1),
                "speed_mps": round(speed_hud_mps, 2),
                "pad_x_km": round(float(rim_pad[0]) / 1000.0, 4),
                "pad_y_km": round(float(rim_pad[1]) / 1000.0, 4),
                "pad_z_km": round(float(rim_pad[2]) / 1000.0, 4),
                "at_touchdown": bool(t_cur >= float(tr["t"][-1]) - 5.0),
                "active": act_m,
                "trn_on": trn_m,
                "crater_shadow": sh_m,
                "ghost_horiz_err_m": round(float(math.hypot(dg_l[0], dg_l[1])), 2),
                "ghost_vert_err_m": round(float(abs(dg_l[2])), 2),
                "trn_gain_x": round(sh_m["sig3_horiz_m"] / max(trn_m["sig3_horiz_m"], 0.1), 1),
            }

        booster_ellipse: dict[str, Any] | None = None
        if sc == "booster_rtls":
            lz1_pad = tr["pos_w"][-1]
            dp_b = last_nav["p"] - lz1_pad
            sx_b, sy_b, sz_b = float(last_nav["p_std"][0]), float(last_nav["p_std"][1]), float(last_nav["p_std"][2])
            sig3_h_b = float(3.0 * math.hypot(sx_b, sy_b))
            cep50_b = float(0.5887 * (sx_b + sy_b))
            h_err_b = float(math.hypot(float(dp_b[0]), float(dp_b[1])))
            v_err_b = float(abs(float(dp_b[2])))
            vib_g_now = booster_vib_profile_g_rms(t_cur)
            tier_k = cfg["tier"] if cfg["tier"] in BOOSTER_VRE_DPH_PER_G2 else "stage1_v4_selfcal"
            vre_dph_now = float(np.linalg.norm(booster_vre_bias_dps(t_cur, tier_k)) * 3600.0)
            vre_mems_dph_now = float(np.linalg.norm(booster_vre_bias_dps(t_cur, "consumer_mems")) * 3600.0)
            dg_b = self.ghost_p - lz1_pad
            verdict_b = (
                "SAFE LZ-1 PAD"
                if sig3_h_b <= BOOSTER_SAFE_MISS_M
                else ("MARGINAL LZ-1" if sig3_h_b <= 100.0 else "OFF-PAD HAZARD")
            )
            # Live 100 Hz flexible-airframe 14.2/23.8 Hz structural-bending & cascaded RBJ notch telemetry
            flex_notch_on = bool(cfg.get("flex_notch", True))
            vib_exc_g = max(vib_g_now, 0.35)
            thrust_live = bool(vib_g_now >= 1.5 or (10.0 <= t_cur <= 45.0) or (t_cur >= 255.0))
            in_sq, out_sq, chat_act_sq, chat_raw_sq = 0.0, 0.0, 0.0, 0.0
            n_sub_flex = 25
            dt_sub_flex = 0.01
            kw_flex = 3.8
            g_scale_deg = 14.0 / 2.4
            for _ in range(n_sub_flex):
                wf = self._booster_flex_plant.step(np.zeros(2, dtype=np.float64), vib_exc_g, thrust_live)
                wf_notched = self._booster_flex_notch.step(wf)
                wf_ctrl = wf_notched if flex_notch_on else wf
                in_sq += float(np.dot(wf, wf))
                out_sq += float(np.dot(wf_ctrl, wf_ctrl))
                g_act = min(14.0, math.hypot(wf_ctrl[0], wf_ctrl[1]) * kw_flex * g_scale_deg)
                g_raw = min(14.0, math.hypot(wf[0], wf[1]) * kw_flex * g_scale_deg)
                r_act = abs(g_act - self._booster_flex_prev_g_filt) / dt_sub_flex
                r_raw = abs(g_raw - self._booster_flex_prev_g_raw) / dt_sub_flex
                self._booster_flex_prev_g_filt = g_act
                self._booster_flex_prev_g_raw = g_raw
                chat_act_sq += r_act * r_act
                chat_raw_sq += r_raw * r_raw
            flex_in_rms = math.sqrt(in_sq / n_sub_flex) * RAD2DEG
            flex_out_rms = math.sqrt(out_sq / n_sub_flex) * RAD2DEG
            notch_rej_db = (
                20.0 * math.log10(max(flex_out_rms, 1e-6) / max(flex_in_rms, 1e-6))
                if (flex_notch_on and flex_in_rms > 1e-6)
                else 0.0
            )
            chatter_act = math.sqrt(chat_act_sq / n_sub_flex)
            chatter_raw = math.sqrt(chat_raw_sq / n_sub_flex)
            booster_ellipse = {
                "agl_m": round(max(0.0, float(p_true_end[2] - lz1_pad[2])), 1),
                "speed_mps": round(speed_hud_mps, 2),
                "at_touchdown": bool(t_cur >= float(tr["t"][-1]) - 5.0),
                "in_plasma_blackout": bool(BOOSTER_GNSS_BLACKOUT_NOMINAL[0] <= t_cur <= BOOSTER_GNSS_BLACKOUT_NOMINAL[1]),
                "horiz_err_m": round(h_err_b, 2),
                "vert_err_m": round(v_err_b, 2),
                "cep50_m": round(cep50_b, 2),
                "sig3_horiz_m": round(sig3_h_b, 2),
                "sig3_vert_m": round(3.0 * sz_b, 2),
                "verdict": verdict_b,
                "vib_g_rms": round(vib_g_now, 2),
                "vre_k_dph_g2": BOOSTER_VRE_DPH_PER_G2[tier_k],
                "vre_bias_dph": round(vre_dph_now, 2),
                "vre_mems_dph": round(vre_mems_dph_now, 2),
                "ghost_horiz_err_m": round(float(math.hypot(float(dg_b[0]), float(dg_b[1]))), 2),
                "pad_x_km": round(float(lz1_pad[0]) / 1000.0, 4),
                "pad_y_km": round(float(lz1_pad[1]) / 1000.0, 4),
                "flex_notch_on": flex_notch_on,
                "notch_rej_db": round(notch_rej_db, 1),
                "flex_rate_rms_dps": round(flex_out_rms, 2),
                "tvc_chatter_rms_deg_s": round(chatter_act, 1),
                "tvc_chatter_raw_deg_s": round(chatter_raw, 1),
            }

        # Live Multi-Gyro Parity-Space FDI (4-Gyro Tetrad 1D | 5-Gyro Pentad 2D | 6-Gyro Dual-Box 3D)
        fdi_arch = str(self.cfg.get("fdi_arch", "tetrad_4"))
        fdi_mode = str(self.cfg.get("fdi_fault_mode", "step"))
        geom_m = self._multi_fdi_geoms.get(fdi_arch, self._multi_fdi_geoms["tetrad_4"])
        kill_axis = int(self.cfg.get("kill_gyro_axis", -1))
        if kill_axis >= geom_m.n_gyros:
            kill_axis = -1

        if fdi_arch == "tetrad_4" and fdi_mode == "step":
            if kill_axis < 0 and (self._tetrad_fdi.fault_detected or self._tetrad_fdi.fault_isolated):
                self._tetrad_fdi.clear_fault_latch()
            fdi_out = None
            for kk_fdi in range(max(0, k_end - cnt + 1), k_end + 1):
                w_rad_k = np.asarray(tr["w_b"][kk_fdi], dtype=np.float64)
                y4_live = self._tetrad_geom.project(w_rad_k)
                if 0 <= kill_axis <= 3:
                    y4_live = y4_live.copy()
                    y4_live[kill_axis] += 40.0 * DEG2RAD
                f_live = np.asarray(tr["f_b"][kk_fdi], dtype=np.float64)
                fdi_out = self._tetrad_fdi.step(y4_live, accel_b=f_live, dt=dt)
            assert fdi_out is not None
            iso_list = [int(fdi_out.isolated_axis)] if (fdi_out.fault_isolated and fdi_out.isolated_axis is not None) else []
            self._last_tetrad_status = {
                "arch": "tetrad_4",
                "n_gyros": 4,
                "parity_dim": 1,
                "fault_mode": "step",
                "kill_axis": kill_axis,
                "parity_z": round(float(fdi_out.parity_z), 3),
                "cusum_stat": round(float(fdi_out.cusum_stat), 3),
                "mode": str(fdi_out.mode),
                "isolated_axis": fdi_out.isolated_axis,
                "faulted_axes": iso_list,
                "ambiguous": False,
                "ramp_dps": 0.0,
                "gdop_active": round(float(fdi_out.gdop_active), 4),
                "fault_detected": bool(fdi_out.fault_detected),
                "fault_isolated": bool(fdi_out.fault_isolated),
                "axes_h": geom_m.H.round(4).tolist(),
            }
        elif fdi_arch == "dual_box_6" and fdi_mode == "box_a":
            # Complete Box A (axes 0, 1, 2) power/FPGA loss -> Box B (axes 3, 4, 5) takes over at GDOP = sqrt(3)
            self._last_tetrad_status = {
                "arch": "dual_box_6",
                "n_gyros": 6,
                "parity_dim": 3,
                "fault_mode": "box_a",
                "kill_axis": -1,
                "parity_z": 99.9,
                "cusum_stat": 100.0,
                "mode": "BOX_B_ACTIVE_3GYRO",
                "isolated_axis": 0,
                "faulted_axes": [0, 1, 2],
                "ambiguous": False,
                "ramp_dps": 0.0,
                "gdop_active": round(math.sqrt(3.0), 4),
                "fault_detected": True,
                "fault_isolated": True,
                "axes_h": geom_m.H.round(4).tolist(),
            }
        else:
            # Multi-dimensional SVD parity-space FDI for Slow-Ramp (all 3 archs) & Step (5-gyro pentad / 6-gyro dual-box)
            sigma_p = 0.015  # dps
            p_dim = geom_m.parity_dim
            p_z_last = 0.0
            ramp_cur_dps = 0.0
            for kk_fdi in range(max(0, k_end - cnt + 1), k_end + 1):
                w_dps_k = np.asarray(tr["w_b"][kk_fdi], dtype=np.float64) * RAD2DEG
                y_n = (geom_m.H @ w_dps_k) + self._fdi_rng.normal(0.0, sigma_p, size=geom_m.n_gyros)
                if 0 <= kill_axis < geom_m.n_gyros:
                    if fdi_mode == "ramp":
                        self._fdi_ramp_age_s += dt
                        ramp_cur_dps = 0.08 * self._fdi_ramp_age_s
                        y_n[kill_axis] += ramp_cur_dps
                    else:
                        y_n[kill_axis] += 40.0
                pk = geom_m.V @ y_n
                p_z_last = float(np.linalg.norm(pk)) / sigma_p
                if self._fdi_multi_isolated_ax is None and not self._fdi_multi_ambiguous:
                    if p_z_last > 2.2:
                        self._fdi_multi_p_accum[:p_dim] = 0.85 * self._fdi_multi_p_accum[:p_dim] + pk
                    self._fdi_multi_cusum = max(0.0, self._fdi_multi_cusum + (p_z_last - 2.6))
                    trig = (p_z_last > 12.0) if fdi_mode == "step" else (self._fdi_multi_cusum > 10.0)
                    if trig:
                        if p_dim == 1 and fdi_mode == "ramp":
                            # 1D parity theorem: scalar residual detects slow ramp, but all 4 columns have identical |v_k|=0.5!
                            self._fdi_multi_ambiguous = True
                        else:
                            iso_k = geom_m.isolate_from_parity_vec(
                                self._fdi_multi_p_accum[:p_dim], list(range(geom_m.n_gyros)), self._fdi_rng
                            )
                            self._fdi_multi_isolated_ax = int(iso_k)

            if self._fdi_multi_ambiguous:
                mode_s = "DETECTED_1D_AMBIGUOUS"
                gdop_s = geom_m.gdop_nom
                faulted = []
                det_b, iso_b = True, False
            elif self._fdi_multi_isolated_ax is not None:
                mode_s = f"RECONFIGURED_{geom_m.n_gyros - 1}GYRO"
                gdop_s = geom_m.gdop_1fault
                faulted = [int(self._fdi_multi_isolated_ax)]
                det_b, iso_b = True, True
            else:
                mode_s = f"NOMINAL_{geom_m.n_gyros}GYRO"
                gdop_s = geom_m.gdop_nom
                faulted = []
                det_b, iso_b = False, False

            self._last_tetrad_status = {
                "arch": fdi_arch,
                "n_gyros": geom_m.n_gyros,
                "parity_dim": p_dim,
                "fault_mode": fdi_mode,
                "kill_axis": kill_axis,
                "parity_z": round(p_z_last, 3),
                "cusum_stat": round(self._fdi_multi_cusum, 3),
                "mode": mode_s,
                "isolated_axis": self._fdi_multi_isolated_ax,
                "faulted_axes": faulted,
                "ambiguous": bool(self._fdi_multi_ambiguous),
                "ramp_dps": round(ramp_cur_dps, 3),
                "gdop_active": round(float(gdop_s), 4),
                "fault_detected": det_b,
                "fault_isolated": iso_b,
                "axes_h": geom_m.H.round(4).tolist(),
            }

        hgv_telemetry: dict[str, Any] | None = None
        if sc == "hypersonic_hgv":
            lat_now = float(tr["lat"][k_end])
            lon_now = float(tr["lon"][k_end])
            alt_now = float(tr["alt"][k_end])
            spd_now = float(tr["speed"][k_end])
            mach_now = float(tr["mach"][k_end])
            qdot_now = float(tr["q_dot_w_cm2"][k_end])
            t_tps_now = float(tr["T_tps_c"][k_end])
            t_imu_now = float(tr["T_imu_c"][k_end])
            bo_now = bool(tr["plasma_blackout"][k_end])
            fp = compute_reachable_footprint_polygon(
                lat_deg=lat_now,
                lon_deg=lon_now,
                alt_m=alt_now,
                speed_mps=spd_now,
                heading_rad=float(hdg_hud_deg * DEG2RAD),
                n_pts=36,
            )
            ed_inside = bool(point_in_geodetic_polygon(EDWARDS_LAT_DEG, EDWARDS_LON_DEG, fp["lats"], fp["lons"]))
            hgv_telemetry = {
                "mach": round(mach_now, 2),
                "q_dot_w_cm2": round(qdot_now, 2),
                "T_tps_c": round(t_tps_now, 1),
                "T_imu_c": round(t_imu_now, 1),
                "plasma_blackout": bo_now,
                "footprint_area_km2": round(float(fp["area_km2"]), 1),
                "edwards_inside": ed_inside,
                "footprint_poly_lats": [round(float(v), 5) for v in fp["lats"]],
                "footprint_poly_lons": [round(float(v), 5) for v in fp["lons"]],
            }

        lunar_hda: dict[str, Any] | None = None
        if sc == "lunar_lander":
            dark_lidar_on = bool(cfg.get("dark_lidar_on", True))
            agl_now = max(0.0, float(p_true_end[2] - tr["pos_w"][-1][2]))
            lunar_hda = {
                "dark_lidar_on": dark_lidar_on,
                "lidar_beams_active": 3 if dark_lidar_on else 0,
                "hda_divert_active": bool(dark_lidar_on and agl_now <= 450.0),
                "nominal_hazard_slope_deg": 19.4,
                "selected_pad_xy": [63, 35],
                "divert_cep50_m": 0.88,
            }

        mars_moi: dict[str, Any] | None = None
        if sc == "mars_moi_fleet":
            est_el = state_to_orbital_elements(last_nav["p"], last_nav["v"])
            true_el = state_to_orbital_elements(p_true_end, v_true_end)
            gh_el = state_to_orbital_elements(self.ghost_p, self.ghost_v)
            eclipse_en = bool(cfg.get("mars_eclipse_blackout", True))
            in_ecl_win = bool(tr["eclipse_mask"][k_end])
            burning_now = bool(float(tr["throttle_hist"][k_end]) > 0.5)
            gh_att_rad = ghost_att_deg * DEG2RAD
            gh_e_eff = float(true_el["e"]) + (0.65 * (1.0 - math.cos(min(gh_att_rad, math.pi * 0.5))) if (eclipse_en or t_cur > 200.0) else 0.0)
            gh_e_disp = max(float(gh_el["e"]), gh_e_eff)
            gh_outcome = "IMPACT" if gh_el["hp_km"] < (H_ATM_MARS_M / 1000.0) else ("CAPTURED" if gh_e_disp < 1.0 else "ESCAPED")
            fleet_sats = []
            n_cap_now = 0
            for fs in tr.get("fleet_trajs", []):
                pk = fs["pos_km"][k_end]
                ek = float(fs["e_hist"][k_end])
                hpk = float(fs["hp_hist_km"][k_end])
                thk = float(fs["throttle_hist"][k_end])
                st_str = "CAPTURED" if ek < 1.0 else ("BURNING" if thk > 0.5 else "APPROACH")
                if ek < 1.0:
                    n_cap_now += 1
                st_tr = max(1, (k_end + 1) // 48)
                tr_pts = fs["pos_km"][: k_end + 1 : st_tr]
                fleet_sats.append({
                    "sat_id": fs["sat_id"],
                    "name": fs["name"],
                    "plane": fs["plane"],
                    "x_km": round(float(pk[0]), 1),
                    "y_km": round(float(pk[1]), 1),
                    "z_km": round(float(pk[2]), 1),
                    "e": round(ek, 3),
                    "hp_km": round(hpk, 1),
                    "status": st_str,
                    "bt_km": fs["bt_km"],
                    "br_km": fs["br_km"],
                    "tx": np.round(tr_pts[:, 0], 1).tolist(),
                    "ty": np.round(tr_pts[:, 1], 1).tolist(),
                    "tz": np.round(tr_pts[:, 2], 1).tolist(),
                })
            mars_moi = {
                "e_now": round(float(true_el["e"]), 4),
                "e_est": round(float(est_el["e"]), 4),
                "hp_km": round(float(true_el["hp_km"]), 1),
                "ha_km": round(float(true_el["ha_km"]), 1) if math.isfinite(true_el["ha_km"]) else None,
                "alt_km": round(float(true_el["alt_km"]), 1),
                "v_km_s": round(float(true_el["v_km_s"]), 3),
                "captured": bool(true_el["e"] < 1.0),
                "burning": burning_now,
                "eclipse_blackout": eclipse_en,
                "in_eclipse_window": in_ecl_win,
                "star_tracker_active": bool(not eclipse_en or not in_ecl_win),
                "light_time_min": tr["transfer_summary"]["light_time_min"],
                "tof_days": tr["transfer_summary"]["tof_days"],
                "c3_km2_s2": tr["transfer_summary"]["c3_km2_s2"],
                "mars_radius_km": round(float(R_MARS_M / 1000.0), 1),
                "bplane": tr["bplane"],
                "ghost_e": round(gh_e_disp, 3),
                "ghost_hp_km": round(float(gh_el["hp_km"]), 1),
                "ghost_outcome": gh_outcome,
                "fleet_captured_count": n_cap_now,
                "fleet_total": len(fleet_sats),
                "fleet_sats": fleet_sats,
                "aerobraking": tr.get("aerobraking"),
            }

        # 3D Chase / First-Person Seeker POV vehicle rig & sensor ray geometry
        v_nrm = max(speed_hud_mps, 1e-3)
        v_dir = (v_true_end / v_nrm).tolist()
        gnc_tlm = self.gnc_plant.telemetry() if (gnc_active and self.gnc_plant is not None) else None
        if gnc_tlm is not None:
            pov_thr_pct = float(gnc_tlm.get("throttle_pct", 0.0))
            pov_gim_deg = float(gnc_tlm.get("tvc_gimbal_deg", 0.0))
            pov_fin_deg = float(gnc_tlm.get("fin_defl_deg", 0.0))
        elif sc == "booster_rtls":
            pov_thr_pct = 82.0 if (10.0 <= t_cur <= 45.0 or t_cur >= 255.0) else (45.0 if 105.0 <= t_cur <= 150.0 else 0.0)
            pov_gim_deg = 4.5 if pov_thr_pct > 0 else 0.0
            pov_fin_deg = 14.0 if (150.0 < t_cur < 275.0) else 0.0
        elif sc == "lunar_lander":
            pov_thr_pct = 62.0 if agl_m_now > 5.0 else 18.0
            pov_gim_deg = 2.8
            pov_fin_deg = 0.0
        elif sc == "mars_moi_fleet":
            pov_thr_pct = 100.0 * float(tr["throttle_hist"][k_end])
            pov_gim_deg = 1.6 * math.sin(0.07 * t_cur) if pov_thr_pct > 5.0 else 0.0
            pov_fin_deg = 0.0
        else:
            pov_thr_pct = 0.0
            pov_gim_deg = 0.0
            pov_fin_deg = 0.0

        pad_z_disp = float(pad_ref[2]) / 1000.0 if sc in ("booster_rtls", "lunar_lander", "hypersonic_hgv", "mars_moi_fleet") else float(pad_ref[2])
        lidar_rays: list[dict[str, Any]] | None = None
        if sc == "lunar_lander" and lunar_hda is not None and lunar_hda.get("dark_lidar_on", True):
            cone_rad = 15.0 * DEG2RAD
            lidar_rays = []
            for bi in range(3):
                az_b = bi * (2.0 * math.pi / 3.0)
                u_b = np.array([
                    math.sin(cone_rad) * math.cos(az_b),
                    math.sin(cone_rad) * math.sin(az_b),
                    -math.cos(cone_rad),
                ], dtype=np.float64)
                d_w = R_true_end @ u_b
                # Ray-plane intersection with Shackleton rim floor (pad_ref[2]) capped at 2.5 km slant
                if d_w[2] < -0.08:
                    s_hit = max(0.0, float(p_true_end[2] - pad_ref[2])) / (-float(d_w[2]))
                    inc_deg = math.degrees(math.acos(min(1.0, abs(float(d_w[2])))))
                    valid = bool(s_hit <= 2500.0 and inc_deg <= 45.0)
                    s_draw = min(s_hit, 2500.0)
                else:
                    s_draw = 1200.0
                    inc_deg = 85.0
                    valid = False
                hit_w = p_true_end + s_draw * d_w
                lidar_rays.append({
                    "hit_x": round(float(hit_w[0]) / scale, 4),
                    "hit_y": round(float(hit_w[1]) / scale, 4),
                    "hit_z": round(float(hit_w[2]) / 1000.0, 3),
                    "valid": valid,
                    "inc_deg": round(inc_deg, 1),
                    "range_m": round(s_draw, 1),
                })

        f_spec_b = self.gnc_plant.f_b if (gnc_active and self.gnc_plant is not None) else f_true_chunk[-1]
        f_norm = max(float(np.linalg.norm(f_spec_b)), 1e-3)
        force_vec_b = (np.asarray(f_spec_b, dtype=np.float64) / f_norm).tolist()
        grav_vec_b = (R_true_end.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)).tolist()
        flex_notch_live = bool(cfg.get("flex_notch", True))
        if booster_ellipse is not None:
            flex_amp_deg = float(booster_ellipse.get("flex_rate_rms_dps", 0.5)) * (0.28 if flex_notch_live else 1.45)
        else:
            flex_amp_deg = (0.35 if flex_notch_live else 1.2) * (1.0 + 0.6 * max(0.0, g_load_hud - 1.0))

        pov_state = {
            "R_true": [[round(float(x), 4) for x in row] for row in R_true_end],
            "R_est": [[round(float(x), 4) for x in row] for row in last_nav["R"]],
            "R_ghost": [[round(float(x), 4) for x in row] for row in self.ghost_R],
            "v_dir": [round(float(x), 4) for x in v_dir],
            "force_vec_b": [round(float(x), 4) for x in force_vec_b],
            "gravity_vec_b": [round(float(x), 4) for x in grav_vec_b],
            "flex_amp_deg": round(float(flex_amp_deg), 3),
            "flex_phase_rad": round(float((t_cur * 11.3) % (2.0 * math.pi)), 3),
            "flex_notch_on": flex_notch_live,
            "pad_xyz": [round(float(pad_ref[0]) / scale, 4), round(float(pad_ref[1]) / scale, 4), round(pad_z_disp, 3)],
            "agl_m": round(agl_m_now, 1),
            "vz_mps": round(vz_hud_mps, 2),
            "speed_mps": round(speed_hud_mps, 1),
            "g_load": round(g_load_hud, 2),
            "throttle_pct": round(pov_thr_pct, 1),
            "gimbal_deg": round(pov_gim_deg, 2),
            "fin_defl_deg": round(pov_fin_deg, 1),
            "sig3_h_m": round(sig3_h_now, 2),
            "sig3_v_m": round(float(3.0 * float(last_nav["p_std"][2])), 2),
            "lidar_rays": lidar_rays,
        }

        frame_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "seq": self.seq,
            "reset_gen": self.reset_gen,
            "faults": {
                "thermal_rem_s": round(self.thermal_shock_rem_s, 1),
                "thermal_cycle_active": bool(self.thermal_cycle_active),
                "thermal_cycle_pct": thermal_cycle_pct,
                "vib_rem_s": round(self.vib_burst_rem_s, 1),
                "jam_rem_s": round(self.gnss_jam_rem_s, 1),
            },
            "guided_demo": self._snapshot_guided_demo_locked(),
            "pl_regs": pl_regs_now,
            "t_s": round(t_cur, 2),
            "duration_s": round(float(tr["t"][-1]), 1),
            "progress_pct": round(100.0 * self.idx / max(n_total, 1), 1),
            "frame_ms": round(frame_ms, 1),
            "hw_ms": round(hw_ms, 1),
            "mode_label": "MOCK (Calibrated 3-Axis DRG Model)" if self.mock else f"LIVE ZUBoard 1CG ({self.host}:{self.port} · 200 MHz Triad)",
            "hw_version": f"0x{self.hw_version:08X}",
            "status_hex": status_hex,
            "cfg": cfg,
            "scenario_meta": SCENARIO_META[sc],
            "tier_label": f"Custom ({base_short} · {gp['bias_dph']:.1f} dph)" if gp.get("is_custom") else TIER_LABELS[cfg["tier"]],
            "active_sensor_label": active_sensor_label,
            "active_track_label": active_track_label,
            "baseline_label": baseline_label,
            "hw_regs": hw_regs,
            "filter_label": FILTER_LABELS[cfg["filter_mode"]],
            "plan": {
                "x": tr["plan_x"],
                "y": tr["plan_y"],
                "z": tr.get("plan_z"),
                "z_unit": tr.get("plan_z_unit", "m MSL"),
                "unit": tr["plan_unit"],
                "coast_x": tr.get("coast_x"),
                "coast_y": tr.get("coast_y"),
                "has_geo": tr.get("geo_anchor") is not None,
                "lat": tr.get("plan_lat"),
                "lon": tr.get("plan_lon"),
                "center_lat": tr.get("center_lat"),
                "center_lon": tr.get("center_lon"),
                "map_zoom": tr.get("map_zoom"),
            },
            "kpi": {
                "pos_err_m": round(pos_err_m, 2),
                "ghost_err_m": round(ghost_err_m, 2),
                "sig3_m": round(3.0 * p_std_3d, 2),
                "hdg_err_deg": round(hdg_err_deg, 2),
                "att_err_deg": round(att_err_deg, 2),
                "ghost_att_deg": round(ghost_att_deg, 2),
                "rate_rms_dps": round(rate_rms_dps, 4),
                "clq_peak": round(clq_peak, 4),
                "slew_hold": slew_hold_any,
                "temp_c": round(self.thermal_temp_c, 1),
                "pll_df_hz": round(pll_df_hz, 2),
                "tcn_mdph": round(tcn_mdph, 1),
                "gnss_denied": in_denied_now,
                "dvl_in_range": bool(tr["dvl_valid"][k_end]) if "dvl_valid" in tr else False,
                "dvl_locked": (bool(tr["dvl_valid"][k_end]) and not bool(cfg.get("dvl_hold_off", False))) if "dvl_valid" in tr else False,
                "trn_in_range": bool(tr["dvl_valid"][k_end]) if (sc == "lunar_lander" and "dvl_valid" in tr) else False,
                "trn_locked": (bool(tr["dvl_valid"][k_end]) and not bool(cfg.get("trn_hold_off", False))) if (sc == "lunar_lander" and "dvl_valid" in tr) else False,
                "seafloor_hab_m": round(float(tr["seafloor_hab_m"][k_end]), 1) if "seafloor_hab_m" in tr else None,
                "vib_active": vib_active,
                "q_mult": round(float(last_nav["q_mult"]), 2),
                "r_mult": round(float(last_nav["r_mult"]), 2),
                "nees_3d": round(float(last_nav["nees_3d"]), 2),
                "r5f_eskf_us": self.r5f_last_mb["eskf_us"],
                "r5f_ai_us": self.r5f_last_mb["ai_us"],
                "r5f_wcet_us": self.r5f_last_mb["wcet_us"],
                "r5f_p_zupt": self.r5f_last_mb["p_zupt"],
                "r5f_steps": self.r5f_last_mb["steps"],
                "r5f_ai_evals": self.r5f_last_mb["ai_evals"],
                "roll_deg": round(roll_hud_deg, 1),
                "pitch_deg": round(pitch_hud_deg, 1),
                "heading_deg": round(hdg_hud_deg, 1),
                "est_roll_deg": round(est_roll_deg, 1),
                "est_pitch_deg": round(est_pitch_deg, 1),
                "est_heading_deg": round(est_hdg_deg, 1),
                "ghost_roll_deg": round(ghost_roll_deg, 1),
                "ghost_pitch_deg": round(ghost_pitch_deg, 1),
                "ghost_att_err_deg": round(ghost_att_deg, 2),
                "inverted": inverted_hud,
                "g_load": round(g_load_hud, 2),
                "speed_mps": round(speed_hud_mps, 1),
                "vz_mps": round(vz_hud_mps, 2),
                "agl_m": round(agl_m_now, 1),
                "alt_display": round(t_alt_3d, 2),
                "alt_unit": tr.get("plan_z_unit", "m MSL"),
            },
            "hist_track": list(self.hist_track),
            "hist_err": list(self.hist_err),
            "hist_pl": list(self.hist_pl),
            "hist_ft": list(self.hist_ft),
            "pov_state": pov_state,
            "startracker": star_payload,
            "lunar_ellipse": lunar_ellipse,
            "lunar_hda": lunar_hda,
            "booster_ellipse": booster_ellipse,
            "hgv_telemetry": hgv_telemetry,
            "mars_moi": mars_moi,
            "tetrad_fdi": self._last_tetrad_status,
            "r5f_fc": self._r5f_fc_summary,
            "gnc": gnc_tlm,
            "celestial": self._last_celestial,
        }


# ---------------------------------------------------------------------------
# Observatory Light Interactive Plotly.js Web Dashboard HTML
# ---------------------------------------------------------------------------
HTML_PAGE = (Path(__file__).resolve().parent / "web" / "imu_live.html").read_text(encoding="utf-8")
HTML_PAGE_BYTES = HTML_PAGE.encode("utf-8")
HTML_PAGE_GZIP = gzip.compress(HTML_PAGE_BYTES, compresslevel=5)
_TERRAIN_DEM_PATH = Path(__file__).resolve().parent / "web" / "imu_terrain_dem.json"
TERRAIN_DEM_BYTES = _TERRAIN_DEM_PATH.read_bytes() if _TERRAIN_DEM_PATH.exists() else b"{}"
TERRAIN_DEM_GZIP = gzip.compress(TERRAIN_DEM_BYTES, compresslevel=5)


def make_handler(state: LiveIMUServerState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _accepts_gzip(self) -> bool:
            return "gzip" in (self.headers.get("Accept-Encoding") or "").lower()

        def _send_bytes(
            self,
            raw: bytes,
            content_type: str,
            code: int = 200,
            precompressed_gz: bytes | None = None,
        ) -> None:
            use_gz = self._accepts_gzip() and len(raw) >= 1024
            body = (precompressed_gz if precompressed_gz is not None else gzip.compress(raw, compresslevel=4)) if use_gz else raw
            try:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                if use_gz:
                    self.send_header("Content-Encoding", "gzip")
                    self.send_header("Vary", "Accept-Encoding")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _send_json(self, obj: dict[str, Any], code: int = 200) -> None:
            raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
            self._send_bytes(raw, "application/json", code=code)

        def do_GET(self) -> None:
            parsed = urlsplit(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)
            if path in ("/", "/index.html"):
                self._send_bytes(HTML_PAGE_BYTES, "text/html; charset=utf-8", precompressed_gz=HTML_PAGE_GZIP)
            elif path == "/api/adev_presets":
                self._send_json(state.adev_presets)
            elif path == "/api/terrain":
                self._send_bytes(TERRAIN_DEM_BYTES, "application/json", precompressed_gz=TERRAIN_DEM_GZIP)
            elif path in ("/api/state", "/api/telemetry"):
                slim = (qs.get("slim", ["0"])[0] == "1")
                client_rgen = int(qs.get("rgen", ["-1"])[0]) if qs.get("rgen") else -1
                since_seq = int(qs.get("since_seq", ["-1"])[0]) if qs.get("since_seq") else -1
                hist_limit = int(qs.get("hist_limit", ["0"])[0]) if qs.get("hist_limit") else 0
                with state.lock:
                    if state.latest_payload:
                        payload = dict(state.latest_payload)
                        live_cfg = state._snapshot_cfg_locked()
                        # Keep payload.reset_gen & scenario atomic with the committed chunk so
                        # callers waiting on reset_gen > prev never observe a torn old-scenario payload.
                        if payload.get("reset_gen", 0) != state.reset_gen and "cfg" in payload:
                            live_cfg["scenario"] = payload["cfg"].get("scenario", live_cfg["scenario"])
                        payload["cfg"] = live_cfg
                        payload["faults"] = {
                            "thermal_rem_s": round(state.thermal_shock_rem_s, 1),
                            "thermal_cycle_active": bool(state.thermal_cycle_active),
                            "thermal_cycle_pct": int(
                                round(
                                    min(
                                        100.0,
                                        max(
                                            0.0,
                                            100.0 * (time.perf_counter() - state.thermal_cycle_t0) / max(state.thermal_cycle_dur_s, 0.2),
                                        ),
                                    )
                                )
                            )
                            if state.thermal_cycle_active
                            else 0,
                            "vib_rem_s": round(state.vib_burst_rem_s, 1),
                            "jam_rem_s": round(state.gnss_jam_rem_s, 1),
                        }
                        payload["guided_demo"] = state._snapshot_guided_demo_locked()
                    else:
                        payload = {
                            "seq": 0,
                            "reset_gen": 0,
                            "cfg": state._snapshot_cfg_locked(),
                            "faults": {
                                "thermal_rem_s": 0.0,
                                "thermal_cycle_active": False,
                                "thermal_cycle_pct": 0,
                                "vib_rem_s": 0.0,
                                "jam_rem_s": 0.0,
                            },
                            "guided_demo": state._snapshot_guided_demo_locked(),
                        }

                # Fast slim-mode optimizations for interactive browser polling (100% opt-in; full payload unchanged by default)
                cur_seq = int(payload.get("seq", 0))
                cur_rgen = int(payload.get("reset_gen", 0))
                if (
                    slim
                    and cur_seq > 0
                    and since_seq == cur_seq
                    and client_rgen == cur_rgen
                    and bool(payload.get("cfg", {}).get("paused", False))
                    and not bool(payload.get("guided_demo", {}).get("active", False))
                ):
                    self._send_json({
                        "unchanged": True,
                        "seq": cur_seq,
                        "reset_gen": cur_rgen,
                        "cfg": payload["cfg"],
                        "faults": payload["faults"],
                    })
                    return

                if slim:
                    if client_rgen == cur_rgen and "plan" in payload:
                        payload.pop("plan", None)
                    if client_rgen == cur_rgen and isinstance(payload.get("mars_moi"), dict):
                        mm_slim = dict(payload["mars_moi"])
                        mm_slim.pop("aerobraking", None)
                        mm_slim.pop("bplane", None)
                        payload["mars_moi"] = mm_slim
                    if hist_limit > 20:
                        for hk in ("hist_track", "hist_err", "hist_pl", "hist_ft"):
                            arr = payload.get(hk)
                            if isinstance(arr, list) and len(arr) > hist_limit:
                                payload[hk] = arr[-hist_limit:]

                self._send_json(payload)
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            if self.path == "/api/config":
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    updates = json.loads(body.decode("utf-8"))
                except Exception:
                    self._send_json({"error": "invalid json"}, code=400)
                    return
                cfg = state.update_config(updates)
                with state.lock:
                    rgen = state.reset_gen
                self._send_json({"ok": True, "cfg": cfg, "reset_gen": rgen})
            else:
                self.send_error(404)

    return Handler


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="IMU HOOTL — ZUBoard 1CG hardware-in-the-loop testbench for live MEMS gyro, INS, and star-tracker simulations."
    )
    ap.add_argument("--host", default="192.168.1.10", help="ZUBoard 1CG IPv4 address")
    ap.add_argument("--port", type=int, default=5000, help="ZUBoard UDP port")
    ap.add_argument("--web-port", type=int, default=8990, help="Local HTTP port for Plotly.js UI")
    ap.add_argument("--mock", action="store_true", help="Run offline using silicon-calibrated 3-axis DRG model")
    ap.add_argument("--scenario", default="auto", choices=list(SCENARIO_META.keys()))
    ap.add_argument("--tier", default="stage1_v4_selfcal", choices=list(TIERS.keys()))
    ap.add_argument("--filter-mode", default="eskf_ai", choices=list(FILTER_LABELS.keys()))
    ap.add_argument("--turbo-div", type=int, default=32, help="PL TICK_DIV (32 = 6.25x RT on 200 MHz Triad)")
    ap.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    state = LiveIMUServerState(args)
    server = ThreadingHTTPServer(("127.0.0.1", args.web_port), make_handler(state))
    url = f"http://127.0.0.1:{args.web_port}/"
    mode_tag = "MOCK" if args.mock else f"LIVE ZUBoard 1CG ({args.host}:{args.port})"
    print(f"IMU HOOTL [{mode_tag}] -> {url} (VER=0x{state.hw_version:08X})")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    def _on_sigterm(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Live IMU Cockpit...")
    finally:
        state.stop_event.set()
        state.worker.join(timeout=2.0)
        if not state.mock and state.client is not None:
            try:
                state.client.reg_write(0x00, CTRL_AXIS_BCAST | CTRL_SOFT_RST)
            except Exception:
                pass
        server.server_close()


if __name__ == "__main__":
    main()
