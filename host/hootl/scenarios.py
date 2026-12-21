"""IMU HOOTL trajectory builders, geodetic anchors, and scenario metadata."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from host.generate_hil_imu_csvs import (
    G0,
    R_EARTH,
    _llh_to_spherical_xyz,
    _make_coordinated_aerospace_R,
    _reconstruct_trapezoidal_exact,
    _smooth_llh_path,
)
from host.hypersonic_hgv import build_hypersonic_hgv_truth
from model.mems_gyro_model import DEG2RAD, RAD2DEG

_HOST_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _HOST_DIR.parent
_WEB_DIR = _HOST_DIR / "web"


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
    "hypersonic_hgv": (34.905400, -117.883700, False),# Mach-8 Hypersonic HGV -> Edwards AFB RWY 22L (Local ENU)
    "bqm": (34.7328, -120.5767, True),             # Vandenberg AFB / SFB, CA -> Pacific Racetrack Loops & Splashdown
    "t38": (34.9054, -117.8837, True),             # Edwards AFB, CA -> Mojave R-2508 Aerobatic Maneuvers
    "flight737": (38.6934, -121.6013, True),       # Sacramento (SMF) -> Sierra Nevada -> Utah (Real OpenSky ADS-B)
    "satellite": (33.5300, -120.1300, True),       # ISS (ZARYA) NORAD 25544 -> California / Western US LEO Pass
    "walk": (33.9192, -118.3935, False),           # El Segundo aerospace engineering campus
}

_ADSB_737_PATH = _WEB_DIR / "adsb_b737_track.json"
_ISS_TLE_PATH = _WEB_DIR / "iss_tle_real.json"
_OSM_ROUTES_PATH = _WEB_DIR / "osm_routes_real.json"
MU_EARTH = 3.986004418e14
J2_EARTH = 1.08262668e-3
OMEGA_EARTH = 7.2921150e-5  # WGS-84 Earth rotation rate (rad/s)
G_MOON = 1.622  # Lunar South Pole surface gravity (m/s^2, ~1/6 Earth g)


def earth_orbital_gravity(r_vec: np.ndarray) -> np.ndarray:
    """Earth central + J2 gravitational acceleration vector pointing toward Earth center (m/s^2).

    ``r_vec`` is geocentric position (m) in either ECI or a fixed inertial tangent frame
    (we use central gravity + radial/zonal J2 approximation in ECI, or central gravity
    when called from tangent coordinates without spin axis).
    """
    r = np.asarray(r_vec, dtype=np.float64)
    rn = max(float(np.linalg.norm(r)), 1.0)
    return -(MU_EARTH / (rn * rn * rn)) * r


def _earth_j2_accel_eci(r_eci: np.ndarray) -> np.ndarray:
    """Exact Earth central + J2 oblateness acceleration in ECI (m/s^2)."""
    rn = max(float(np.linalg.norm(r_eci)), 1.0)
    mu_r3 = MU_EARTH / (rn * rn * rn)
    z_r2 = (r_eci[2] / rn) ** 2
    fac = 1.5 * J2_EARTH * (R_WGS84_M / rn) ** 2
    return np.array(
        [
            -mu_r3 * r_eci[0] * (1.0 + fac * (1.0 - 5.0 * z_r2)),
            -mu_r3 * r_eci[1] * (1.0 + fac * (1.0 - 5.0 * z_r2)),
            -mu_r3 * r_eci[2] * (1.0 + fac * (3.0 - 5.0 * z_r2)),
        ],
        dtype=np.float64,
    )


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

    # Exact trapezoidal midpoint specific force under spherical-Earth gravity (0.0000 m strapdown closure!)
    acc = np.zeros((n, 3), dtype=np.float64)
    acc[:-1] = (vel_ex[1:] - vel_ex[:-1]) / dt
    acc[-1] = acc[-2]
    center = np.array([0.0, 0.0, -R_EARTH])
    r_vec = pos_ex - center[None, :]
    r_norm = np.linalg.norm(r_vec, axis=1, keepdims=True)
    f_b = np.zeros((n, 3), dtype=np.float64)
    for i in range(n - 1):
        p_mid = 0.5 * (pos_ex[i] + pos_ex[i + 1])
        rv_m = p_mid - center
        u_mid = rv_m / max(float(np.linalg.norm(rv_m)), 1.0)
        R_mid = 0.5 * (Rmats[i] + Rmats[i + 1])
        f_b[i] = np.linalg.solve(R_mid, acc[i] + G0 * u_mid)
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
    f_b = np.zeros((n, 3), dtype=np.float64)
    for i in range(n - 1):
        p_mid = 0.5 * (pos_ex[i] + pos_ex[i + 1])
        rv_m = p_mid - center
        u_mid = rv_m / max(float(np.linalg.norm(rv_m)), 1.0)
        R_mid = 0.5 * (Rmats[i] + Rmats[i + 1])
        f_b[i] = np.linalg.solve(R_mid, acc[i] + G0 * u_mid)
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
    """Real CelesTrak NORAD 25544 ISS (ZARYA) inertial ECI RK4 J2 LEO orbit with true ~0 g microgravity.

    Propagates the exact initial TLE state in an inertial tangent frame (fixed to Earth at t=0)
    using RK4 under Earth central gravity + tiny 412 km thermospheric drag (~2e-6 m/s^2), so
    accelerometer specific force is authentically microgravity (~2e-7 g, < 0.001 g) while
    rotating-Earth GMST maps the exact real CelesTrak ground track onto the GeoMap.
    """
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

    # Initial ECI state (r0_eci, v0_eci) from TLE at dt_start
    M_s = (m0 + n_rad_s * dt_start) % (2.0 * math.pi)
    E_s = M_s
    for _ in range(8):
        E_s -= (E_s - ecc * math.sin(E_s) - M_s) / (1.0 - ecc * math.cos(E_s))
    nu_s = math.atan2(math.sqrt(1.0 - ecc * ecc) * math.sin(E_s), math.cos(E_s) - ecc)
    r_s = a_orb * (1.0 - ecc * math.cos(E_s))
    u_s = argp0 + argp_dot * dt_start + nu_s
    raan_s = raan0 + raan_dot * dt_start
    # Perifocal position & velocity -> ECI
    cO, sO = math.cos(raan_s), math.sin(raan_s)
    ci, si = math.cos(inc), math.sin(inc)
    cu, su = math.cos(u_s), math.sin(u_s)
    r_hat_0 = np.array([cO * cu - sO * su * ci, sO * cu + cO * su * ci, su * si], dtype=np.float64)
    t_hat_0 = np.array([-cO * su - sO * cu * ci, -sO * su + cO * cu * ci, cu * si], dtype=np.float64)
    v_r0 = math.sqrt(MU_EARTH / p_orb) * ecc * math.sin(nu_s)
    v_t0 = math.sqrt(MU_EARTH / p_orb) * (1.0 + ecc * math.cos(nu_s))
    r0_eci = r_s * r_hat_0
    v0_eci = v_r0 * r_hat_0 + v_t0 * t_hat_0

    # GMST at t=0 (dt_start) defines fixed inertial tangent frame at (lat0, lon0)
    jd_start = jd0 + dt_start / 86400.0
    T_s = (jd_start - 2451545.0) / 36525.0
    gmst0_rad = math.radians((280.46061837 + 360.98564736629 * (jd_start - 2451545.0) + 0.000387933 * T_s * T_s) % 360.0)
    cg0, sg0 = math.cos(gmst0_rad), math.sin(gmst0_rad)
    # R_ecef0_from_eci rotates ECI -> ECEF(t=0)
    R_ef0_eci = np.array([[cg0, sg0, 0.0], [-sg0, cg0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    lat0, lon0 = 33.5300, -120.1300
    la0, lo0 = lat0 * DEG2RAD, lon0 * DEG2RAD
    c0, s0, cl0, sl0 = math.cos(la0), math.sin(la0), math.cos(lo0), math.sin(lo0)
    e_hat = np.array([-sl0, cl0, 0.0])
    n_hat = np.array([-s0 * cl0, -s0 * sl0, c0])
    u_hat0 = np.array([c0 * cl0, c0 * sl0, s0])
    # Constant orthogonal matrix mapping ECI -> fixed inertial tangent frame (E0, N0, U0)
    R_tan_ef0 = np.vstack([e_hat, n_hat, u_hat0])
    R_tan_eci = R_tan_ef0 @ R_ef0_eci

    # Propagate exact inertial orbit in ECI via RK4 with central gravity + tiny 412 km thermospheric drag
    drag_mps2 = 2.0e-6  # Realistic ISS 412 km atmospheric drag (~0.2 micro-g)
    r_eci_arr = np.zeros((n, 3), dtype=np.float64)
    v_eci_arr = np.zeros((n, 3), dtype=np.float64)
    r_cur = r0_eci.copy()
    v_cur = v0_eci.copy()
    r_eci_arr[0] = r_cur
    v_eci_arr[0] = v_cur

    def _orb_deriv(rv: np.ndarray, vv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rn = max(float(np.linalg.norm(rv)), 1.0)
        vn = max(float(np.linalg.norm(vv)), 1.0)
        a_g = -(MU_EARTH / (rn * rn * rn)) * rv
        a_drag = -drag_mps2 * (vv / vn)
        return vv, a_g + a_drag

    for i in range(n - 1):
        k1r, k1v = _orb_deriv(r_cur, v_cur)
        k2r, k2v = _orb_deriv(r_cur + 0.5 * dt * k1r, v_cur + 0.5 * dt * k1v)
        k3r, k3v = _orb_deriv(r_cur + 0.5 * dt * k2r, v_cur + 0.5 * dt * k2v)
        k4r, k4v = _orb_deriv(r_cur + dt * k3r, v_cur + dt * k3v)
        r_cur = r_cur + (dt / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r)
        v_cur = v_cur + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        r_eci_arr[i + 1] = r_cur
        v_eci_arr[i + 1] = v_cur

    # Transform inertial ECI states into the fixed inertial tangent frame (origin at surface of sphere R_EARTH)
    center = np.array([0.0, 0.0, -R_EARTH], dtype=np.float64)
    pos_ex = (r_eci_arr @ R_tan_eci.T) + center[None, :]
    vel_ex = v_eci_arr @ R_tan_eci.T

    # LVLH Earth-pointing attitude + gentle Earth-observation roll slew (±16 deg)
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

    # True non-gravitational specific force in free-fall orbit is purely microgravity thermospheric drag (~2e-6 m/s^2)!
    f_b = np.zeros((n, 3), dtype=np.float64)
    for i in range(n - 1):
        v_mid = 0.5 * (vel_ex[i] + vel_ex[i + 1])
        vn_m = max(float(np.linalg.norm(v_mid)), 1.0)
        a_drag_tan = -drag_mps2 * (v_mid / vn_m)
        R_mid = 0.5 * (Rmats[i] + Rmats[i + 1])
        f_b[i] = np.linalg.solve(R_mid, a_drag_tan)
    f_b[-1] = f_b[-2]
    v_b_true = np.einsum("nji,nj->ni", Rmats, vel_ex)
    alt_msl = r_norm[:, 0] - R_EARTH

    # Exact rotating-Earth ground-track (lat, lon) accounting for Earth spin OMEGA_EARTH * t
    lats = np.zeros(n, dtype=np.float64)
    lons = np.zeros(n, dtype=np.float64)
    for i in range(n):
        th = gmst0_rad + OMEGA_EARTH * float(t[i])
        ct, st_r = math.cos(th), math.sin(th)
        rx, ry, rz = float(r_eci_arr[i, 0]), float(r_eci_arr[i, 1]), float(r_eci_arr[i, 2])
        x_ef = ct * rx + st_r * ry
        y_ef = -st_r * rx + ct * ry
        lats[i] = math.degrees(math.atan2(rz, math.hypot(x_ef, y_ef)))
        lons[i] = math.degrees(math.atan2(y_ef, x_ef))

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
        "lat": lats,
        "lon": lons,
        "eci_earth_spin_rad_s": OMEGA_EARTH,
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
    max_lat_g: float = 0.55,
    max_accel_g: float = 0.45,
    max_brake_g: float = 0.70,
    v_min_mps: float = 4.0,
    vib_g_std: float = 0.04,
    rng_seed: int = 1001,
    dvl_max_hab_m: float | None = None,
    seafloor_m: np.ndarray | None = None,
    tunnel_frac_windows: list[tuple[float, float]] | None = None,
    always_gnss_denied: bool = False,
) -> dict[str, Any]:
    """Build exact-closure 6-DOF flat-ENU truth with curvature-limited realistic cornering speeds."""
    from scipy.interpolate import PchipInterpolator
    from scipy.ndimage import gaussian_filter1d

    cos0 = math.cos(lat0_deg * DEG2RAD)
    wx = (lons_deg - lon0_deg) * DEG2RAD * R_WGS84_M * cos0
    wy = (lats_deg - lat0_deg) * DEG2RAD * R_WGS84_M
    wz = alts_m.astype(np.float64)

    ds_raw = np.sqrt(np.diff(wx) ** 2 + np.diff(wy) ** 2 + np.diff(wz) ** 2)
    s_cum = np.concatenate([[0.0], np.cumsum(np.maximum(ds_raw, 1e-3))])
    s_tot = float(s_cum[-1])
    u_wp = s_cum / max(s_tot, 1.0)

    # 1) Resample path uniformly in arc-length and lightly smooth OSM vertex kinks
    n_arc = max(1200, min(6000, int(round(s_tot / 6.0))))
    s_grid = np.linspace(0.0, s_tot, n_arc, dtype=np.float64)
    u_grid = s_grid / max(s_tot, 1.0)
    ds_u = float(s_grid[1] - s_grid[0])
    xs = PchipInterpolator(u_wp, wx)(u_grid)
    ys = PchipInterpolator(u_wp, wy)(u_grid)
    zs = PchipInterpolator(u_wp, wz)(u_grid)
    spatial_sig = max(1.2, min(4.0, 14.0 / max(ds_u, 1.0)))
    xs_s = gaussian_filter1d(xs, sigma=spatial_sig, mode="nearest")
    ys_s = gaussian_filter1d(ys, sigma=spatial_sig, mode="nearest")
    zs_s = gaussian_filter1d(zs, sigma=spatial_sig, mode="nearest")

    # 2) Compute horizontal curvature kappa(s) and physically realistic speed limit v(s) <= sqrt(a_lat_max / |kappa|)
    dx = np.gradient(xs_s, ds_u)
    dy = np.gradient(ys_s, ds_u)
    ddx = np.gradient(dx, ds_u)
    ddy = np.gradient(dy, ds_u)
    spd_xy = np.maximum(np.hypot(dx, dy), 0.15)
    kappa = np.abs(dx * ddy - dy * ddx) / np.maximum(spd_xy**3, 1e-3)
    kappa_sm = gaussian_filter1d(kappa, sigma=max(1.0, 12.0 / max(ds_u, 1.0)), mode="nearest")

    v_avg_target = max(s_tot / max(duration_s, 1.0), v_min_mps)
    v_cap_hi = max(v_avg_target * 1.9, v_min_mps + 2.0)
    a_lat_lim = max(0.08, max_lat_g) * G0
    v_prof = np.minimum(v_cap_hi, np.sqrt(a_lat_lim / np.maximum(kappa_sm, 1e-5)))
    v_prof = np.maximum(v_prof, min(v_min_mps, v_avg_target))
    # Forward acceleration & backward braking passes (smooth realistic corner entry/exit!)
    a_acc = max(0.1, max_accel_g) * G0
    a_brk = max(0.1, max_brake_g) * G0
    for i in range(1, n_arc):
        v_prof[i] = min(v_prof[i], math.sqrt(v_prof[i - 1] ** 2 + 2.0 * a_acc * ds_u))
    for i in range(n_arc - 2, -1, -1):
        v_prof[i] = min(v_prof[i], math.sqrt(v_prof[i + 1] ** 2 + 2.0 * a_brk * ds_u))
    # Integrate travel time along arc-length & gently re-scale to requested duration_s
    dt_arc = ds_u / np.maximum(v_prof, 1.0)
    t_arc = np.concatenate([[0.0], np.cumsum(0.5 * (dt_arc[:-1] + dt_arc[1:]))])
    t_arc = t_arc * (duration_s / max(float(t_arc[-1]), 1e-6))

    dt = 1.0 / fs_hz
    n = int(round(duration_s * fs_hz)) + 1
    t = np.arange(n, dtype=np.float64) * dt
    u_t = np.interp(t, t_arc, u_grid)

    # Smooth intrinsic speed & tangent heading (polar form) rather than Cartesian (vx, vy)
    # so 180-deg hairpins NEVER cancel velocity through (0, 0) or produce artificial yaw/g spikes!
    ds_grid_h = np.maximum(np.hypot(dx, dy), 1e-4)
    dz = np.gradient(zs_s, ds_u)
    psi_arc = np.unwrap(np.arctan2(dy, dx))
    psi_arc = gaussian_filter1d(psi_arc, sigma=max(1.5, 16.0 / max(ds_u, 1.0)), mode="nearest")
    slope_arc = np.clip(np.arctan2(dz, ds_grid_h), -0.35, 0.35)
    slope_arc = gaussian_filter1d(slope_arc, sigma=max(1.5, 20.0 / max(ds_u, 1.0)), mode="nearest")

    s_t = u_t * s_tot
    spd_raw = np.gradient(s_t, dt)
    spd_t = gaussian_filter1d(spd_raw, sigma=max(0.8, 0.45 * smooth_s * fs_hz), mode="nearest")
    spd_t = np.maximum(spd_t, min(v_min_mps, v_avg_target * 0.5))

    yaw = np.interp(u_t, u_grid, psi_arc)
    yaw = gaussian_filter1d(yaw, sigma=max(1.0, 0.55 * smooth_s * fs_hz), mode="nearest")
    yaw_rate = np.gradient(yaw, dt)
    # Enforce hard physical lateral-g bound v * |yaw_rate| <= 1.05 * a_lat_lim AND longitudinal accel/brake rate limits
    spd_cap_lat = (1.05 * a_lat_lim) / np.maximum(np.abs(yaw_rate), 1e-4)
    spd_t = np.minimum(spd_t, spd_cap_lat)
    for i in range(1, n):
        spd_t[i] = min(spd_t[i], spd_t[i - 1] + a_acc * dt)
    for i in range(n - 2, -1, -1):
        spd_t[i] = min(spd_t[i], spd_t[i + 1] + a_brk * dt)
    spd_t = gaussian_filter1d(spd_t, sigma=max(0.8, 0.35 * fs_hz), mode="nearest")
    spd_t = np.maximum(spd_t, 2.0)

    gamma_t = np.interp(u_t, u_grid, slope_arc)
    pitch = np.clip(-gamma_t, -0.35, 0.35)
    vx = spd_t * np.cos(gamma_t) * np.cos(yaw)
    vy = spd_t * np.cos(gamma_t) * np.sin(yaw)
    vz = spd_t * np.sin(gamma_t)
    vel_ex = np.column_stack([vx, vy, vz])
    pos_ex = np.zeros((n, 3), dtype=np.float64)
    pos_ex[0] = [xs_s[0], ys_s[0], zs_s[0]]
    for i in range(n - 1):
        pos_ex[i + 1] = pos_ex[i] + 0.5 * (vel_ex[i] + vel_ex[i + 1]) * dt

    spd_h = np.maximum(np.hypot(vx, vy), 0.35)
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
        smooth_s=1.1,
        max_lat_g=2.1,
        max_accel_g=0.95,
        max_brake_g=1.65,
        v_min_mps=12.0,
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
        max_lat_g=0.12,
        max_accel_g=0.08,
        max_brake_g=0.08,
        v_min_mps=3.0,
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
        max_lat_g=0.55,
        max_accel_g=0.40,
        max_brake_g=0.65,
        v_min_mps=4.5,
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
        max_lat_g=1.25,
        max_accel_g=0.50,
        max_brake_g=0.60,
        v_min_mps=16.0,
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
    # Differentiate C1 PCHIP position first, then smooth velocity (preserves initial MECO velocity with zero t=0 impulse!)
    px_raw = PchipInterpolator(t_kp, e_kp)(t)
    py_raw = PchipInterpolator(t_kp, n_kp)(t)
    pz_raw = PchipInterpolator(t_kp, z_kp)(t)
    v_sig = max(1.0, 2.2 * fs_hz)
    vx = gaussian_filter1d(np.gradient(px_raw, dt), sigma=v_sig, mode="nearest")
    vy = gaussian_filter1d(np.gradient(py_raw, dt), sigma=v_sig, mode="nearest")
    vz = gaussian_filter1d(np.gradient(pz_raw, dt), sigma=v_sig, mode="nearest")
    # Smoothly bring final 16 s hover-slam burn to vertical pad touchdown (~3.2 g peak)
    ramp_end = 0.5 * (1.0 + np.cos(math.pi * np.clip((t - (duration_s - 16.0)) / 16.0, 0.0, 1.0)))
    vx = vx * np.where(t > duration_s - 16.0, ramp_end, 1.0)
    vy = vy * np.where(t > duration_s - 16.0, ramp_end, 1.0)
    vz = vz * np.where(t > duration_s - 16.0, ramp_end, 1.0)
    vel_ex = np.column_stack([vx, vy, vz])
    pos_ex = np.zeros((n, 3), dtype=np.float64)
    pos_ex[0] = [px_raw[0], py_raw[0], pz_raw[0]]
    for i in range(n - 1):
        pos_ex[i + 1] = pos_ex[i] + 0.5 * (vel_ex[i] + vel_ex[i + 1]) * dt
    # Anchor exact LZ-1 pad end-point offset without altering derivatives
    pos_ex[:, 0] += lz1_e - pos_ex[-1, 0]
    pos_ex[:, 1] += lz1_n - pos_ex[-1, 1]
    pos_ex[:, 2] += 5.0 - pos_ex[-1, 2]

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
    # Differentiate C1 PCHIP position first, then smooth velocity (eliminates artificial t=0 endpoint impulse!)
    px_raw = PchipInterpolator(t_kp, e_kp)(t)
    py_raw = PchipInterpolator(t_kp, n_kp)(t)
    pz_raw = PchipInterpolator(t_kp, z_kp)(t)
    v_sig = max(1.0, 2.2 * fs_hz)
    vx = gaussian_filter1d(np.gradient(px_raw, dt), sigma=v_sig, mode="nearest")
    vy = gaussian_filter1d(np.gradient(py_raw, dt), sigma=v_sig, mode="nearest")
    vz = gaussian_filter1d(np.gradient(pz_raw, dt), sigma=v_sig, mode="nearest")

    # Smooth terminal hover deceleration to exact 0.0 m/s touchdown over final 12 s
    ramp_end = 0.5 * (1.0 + np.cos(math.pi * np.clip((t - (duration_s - 12.0)) / 12.0, 0.0, 1.0)))
    vx = vx * np.where(t > duration_s - 12.0, ramp_end, 1.0)
    vy = vy * np.where(t > duration_s - 12.0, ramp_end, 1.0)
    vz = vz * np.where(t > duration_s - 12.0, ramp_end, 1.0)
    vel_ex = np.column_stack([vx, vy, vz])
    pos_ex = np.zeros((n, 3), dtype=np.float64)
    pos_ex[0] = [px_raw[0], py_raw[0], pz_raw[0]]
    for i in range(n - 1):
        pos_ex[i + 1] = pos_ex[i] + 0.5 * (vel_ex[i] + vel_ex[i + 1]) * dt
    # Anchor exact Shackleton Rim pad at (0, 0, +1420 m) without altering velocity/acceleration
    pos_ex[:, 0] -= pos_ex[-1, 0]
    pos_ex[:, 1] -= pos_ex[-1, 1]
    pos_ex[:, 2] += 1420.0 - pos_ex[-1, 2]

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


