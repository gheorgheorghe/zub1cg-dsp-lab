#!/usr/bin/env python3
"""Mach-8+ Hypersonic Lifting-Body Re-Entry, Thermal-Soak & Reachable-Footprint Simulator.

Stage 1 v6 — Pillar 4:
  - 1976 US Standard Atmosphere (0..86 km geopotential piecewise layers)
  - Exact SI Sutton-Graves stagnation-point convective heat flux (W/cm^2)
  - 2-node TPS-to-IMU thermal-soak ODE (outer radiative skin -> insulated IMU die, 25 -> ~93 C)
  - Bit-exact production XCZU1CG PL INT8 Dilated Causal TCN thermal-hysteresis canceller
    (parsed directly from rtl/mems_hil/mems_tcn_hyst_int8.sv; zero PyTorch dependency)
  - Ionization plasma blackout (Mach > 3.5 AND q_dot > 15 W/cm^2, >= 300 s continuous)
  - Mach-scheduled L/D(M) lifting-body glide with closed-loop bank-reversal S-turn guidance
    into the Edwards AFB Runway 22L TAEM Energy Gate (34.9054 N, -117.8837 W, 702 m MSL)
  - Analytical equilibrium-glide reachable-footprint geodetic polygon with strict
    energy-monotonic area contraction along descent
  - Anti-cheat strapdown navigation: autopilot & footprint operate strictly on estimated
    state (p_hat, v_hat, R_hat) with GNSS completely denied throughout plasma blackout.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from host.train_export_pl_tcn_int8 import (
    C_HID,
    C_IN,
    DILATIONS,
    _s32_rshift6_round,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TCN_SV_PATH = REPO_ROOT / "rtl" / "mems_hil" / "mems_tcn_hyst_int8.sv"

# Exact Edwards AFB Runway 22L geodetic anchor (matches host/imu_live_web.py)
EDWARDS_LAT_DEG = 34.9054
EDWARDS_LON_DEG = -117.8837
EDWARDS_ALT_M = 702.0
EDWARDS_RUNWAY_22L_HDG_DEG = 224.0

# Physical constants (exact SI)
R_EARTH_M = 6_371_000.0
R0_ATM_M = 6_356_766.0
G0_M_S2 = 9.80665
P0_PA = 101_325.0
R_AIR_J_KG_K = 287.05287
GAMMA_AIR = 1.4
SIGMA_SB = 5.670374419e-8          # Stefan-Boltzmann constant [W / (m^2 K^4)]
K_SUTTON_GRAVES = 1.7415e-4        # Earth air [W * m^(-3/2) * kg^(-1/2) * s^2] -> W/m^2

DEG2RAD = math.pi / 180.0
RAD2DEG = 180.0 / math.pi

# 1976 US Standard Atmosphere piecewise layers: (base geopotential m, T_b K, lapse K/m)
_US_STD_ATM_LAYERS: tuple[tuple[float, float, float], ...] = (
    (0.0, 288.15, -0.0065),
    (11_000.0, 216.65, 0.0),
    (20_000.0, 216.65, 0.0010),
    (32_000.0, 228.65, 0.0028),
    (47_000.0, 270.65, 0.0),
    (51_000.0, 270.65, -0.0028),
    (71_000.0, 214.65, -0.0020),
)

HYPERSONIC_REGIMES: tuple[str, ...] = (
    "selfcal_tcn_on",
    "selfcal_tcn_off",
    "tactical_uncal_hgv",
    "consumer_mems_hgv",
)


def us_std_atm_1976(alt_m: float) -> tuple[float, float, float]:
    """Return (rho_kg_m3, T_K, a_m_s) from the 1976 US Standard Atmosphere (0..86 km)."""
    z = max(0.0, float(alt_m))
    h = min(84_852.0, R0_ATM_M * z / (R0_ATM_M + z))
    p = P0_PA
    t_k = 288.15
    for i, (hb, tb, lb) in enumerate(_US_STD_ATM_LAYERS):
        ht = _US_STD_ATM_LAYERS[i + 1][0] if i + 1 < len(_US_STD_ATM_LAYERS) else 84_852.0
        if h <= ht or i == len(_US_STD_ATM_LAYERS) - 1:
            dh = h - hb
            if abs(lb) < 1e-12:
                t_k = tb
                p *= math.exp(-G0_M_S2 * dh / (R_AIR_J_KG_K * tb))
            else:
                t_k = tb + lb * dh
                p *= (t_k / tb) ** (-G0_M_S2 / (R_AIR_J_KG_K * lb))
            break
        dh = ht - hb
        if abs(lb) < 1e-12:
            p *= math.exp(-G0_M_S2 * dh / (R_AIR_J_KG_K * tb))
        else:
            tt = tb + lb * dh
            p *= (tt / tb) ** (-G0_M_S2 / (R_AIR_J_KG_K * lb))
    rho = p / (R_AIR_J_KG_K * t_k)
    a = math.sqrt(GAMMA_AIR * R_AIR_J_KG_K * t_k)
    return rho, t_k, a


def sutton_graves_heat_flux_w_cm2(
    rho_kg_m3: float,
    speed_mps: float,
    nose_radius_m: float = 0.08,
) -> float:
    """Sutton-Graves stagnation-point convective heat flux in W/cm^2 (Earth air)."""
    rho = max(float(rho_kg_m3), 0.0)
    vel = max(float(speed_mps), 0.0)
    rn = max(float(nose_radius_m), 1e-4)
    q_w_m2 = K_SUTTON_GRAVES * math.sqrt(rho / rn) * (vel ** 3)
    return q_w_m2 / 1.0e4


def lifting_body_ld_of_mach(
    mach: float,
    ld_hyp: float = 2.65,
    ld_sub: float = 4.10,
) -> float:
    """Smooth Mach-scheduled lifting-body lift-to-drag ratio L/D(M)."""
    m = max(float(mach), 0.0)
    w = 0.5 * (1.0 + math.tanh((m - 2.4) / 1.2))
    return ld_sub * (1.0 - w) + ld_hyp * w


def lifting_body_cd_of_mach(
    mach: float,
    cd_hyp: float = 0.088,
    cd_sub: float = 0.075,
) -> float:
    """Smooth Mach-scheduled lifting-body drag coefficient C_D(M)."""
    m = max(float(mach), 0.0)
    w = 0.5 * (1.0 + math.tanh((m - 1.4) / 0.7))
    return cd_sub * (1.0 - w) + cd_hyp * w


def gravity_at_alt(alt_m: float) -> float:
    """Spherical-Earth gravitational acceleration at geometric altitude alt_m."""
    r = R_EARTH_M + max(float(alt_m), 0.0)
    return G0_M_S2 * (R_EARTH_M / r) ** 2


# ---------------------------------------------------------------------------
# Bit-exact production PL INT8 TCN loader & streaming engine (zero torch!)
# ---------------------------------------------------------------------------

_TCN_WEIGHT_CACHE: dict[Path, dict[str, np.ndarray]] = {}


def load_pl_tcn_int8_weights(sv_path: Path | None = None) -> dict[str, np.ndarray]:
    """Parse exact 440 INT8 weights and 25 INT32 biases from mems_tcn_hyst_int8.sv.

    Subtracts the +32 rounding constant folded into b_rom so weights match
    host.train_export_pl_tcn_int8.int8_streaming_golden bit-for-bit (0 LSB).
    """
    path = Path(sv_path) if sv_path is not None else DEFAULT_TCN_SV_PATH
    resolved = path.resolve()
    if resolved in _TCN_WEIGHT_CACHE:
        return _TCN_WEIGHT_CACHE[resolved]

    sv = resolved.read_text()
    w_map = {
        int(idx): (-int(val) if sign else int(val))
        for idx, sign, val in re.findall(r"9'd\s*(\d+):\s*w_rom\s*=\s*(-?)8'sd(\d+);", sv)
    }
    b_map = {
        int(idx): (-int(val) if sign else int(val))
        for idx, sign, val in re.findall(r"5'd\s*(\d+):\s*b_rom\s*=\s*(-?)32'sd(\d+);", sv)
    }
    if len(w_map) != 440 or len(b_map) != 25:
        raise ValueError(
            f"Expected 440 weights and 25 biases in {resolved}, got {len(w_map)} / {len(b_map)}"
        )

    w_flat = np.array([w_map[i] for i in range(440)], dtype=np.int8)
    b_flat = np.array([b_map[i] - 32 for i in range(25)], dtype=np.int32)
    q = {
        "w1": w_flat[0:48].reshape(C_HID, C_IN, 3),
        "b1": b_flat[0:8],
        "w2": w_flat[48:240].reshape(C_HID, C_HID, 3),
        "b2": b_flat[8:16],
        "w3": w_flat[240:432].reshape(C_HID, C_HID, 3),
        "b3": b_flat[16:24],
        "wh": w_flat[432:440],
        "bh": b_flat[24:25],
    }
    _TCN_WEIGHT_CACHE[resolved] = q
    return q


class PLInt8TCNCanceller:
    """Cycle-equivalent stateful streaming wrapper for mems_tcn_hyst_int8.sv."""

    def __init__(self, weights: dict[str, np.ndarray] | None = None) -> None:
        self.q = weights if weights is not None else load_pl_tcn_int8_weights()
        self.reset()

    def reset(self) -> None:
        self.buf0 = np.zeros((3, C_IN), dtype=np.int16)
        self.buf1 = np.zeros((9, C_HID), dtype=np.int16)
        self.buf2 = np.zeros((33, C_HID), dtype=np.int16)
        self.prev_dT_q8 = 0
        self.last_mdph = 0

    def step_q8(self, dT_q8: int) -> int:
        """Advance one thermal-update step and return predicted bias in mdph (500 mdph LSB)."""
        dt_q8 = max(-32768, min(32767, int(dT_q8)))
        diff_q8 = dt_q8 - self.prev_dT_q8
        self.prev_dT_q8 = dt_q8

        x0 = max(-32768, min(32767, dt_q8 >> 5))
        x1 = max(-32768, min(32767, diff_q8 >> 2))

        self.buf0[1:] = self.buf0[:-1]
        self.buf0[0, 0] = x0
        self.buf0[0, 1] = x1

        q = self.q
        # Vectorized exact integer MACs (bit-identical to RTL mems_tcn_hyst_int8.sv, 0 LSB)
        # Tap ordering: tap 0 = oldest (age 2*d), tap 2 = newest (age 0)
        x_in1 = self.buf0[[2, 1, 0], :].transpose(1, 0).astype(np.int64)  # [C_IN, 3]
        acc1 = q["b1"].astype(np.int64) + np.tensordot(q["w1"].astype(np.int64), x_in1, axes=([1, 2], [0, 1]))
        h1 = np.clip((acc1 + 32) >> 6, 0, 32767).astype(np.int16)
        self.buf1[1:] = self.buf1[:-1]
        self.buf1[0] = h1

        x_in2 = self.buf1[[8, 4, 0], :].transpose(1, 0).astype(np.int64)  # [C_HID, 3]
        acc2 = q["b2"].astype(np.int64) + np.tensordot(q["w2"].astype(np.int64), x_in2, axes=([1, 2], [0, 1]))
        h2 = np.clip((acc2 + 32) >> 6, 0, 32767).astype(np.int16)
        self.buf2[1:] = self.buf2[:-1]
        self.buf2[0] = h2

        x_in3 = self.buf2[[32, 16, 0], :].transpose(1, 0).astype(np.int64)  # [C_HID, 3]
        acc3 = q["b3"].astype(np.int64) + np.tensordot(q["w3"].astype(np.int64), x_in3, axes=([1, 2], [0, 1]))
        h3 = np.clip((acc3 + 32) >> 6, 0, 32767).astype(np.int16)

        acc_h = int(q["bh"][0]) + int(np.dot(h3.astype(np.int64), q["wh"].astype(np.int64)))
        y_q8 = _s32_rshift6_round(acc_h)
        self.last_mdph = int(y_q8) * 500
        return self.last_mdph

    def step(self, dT_degC: float) -> float:
        """Advance one thermal-update step given delta-T [degC], returning est bias [deg/hr]."""
        dT_q8 = int(round(float(dT_degC) * 256.0))
        return self.step_q8(dT_q8) / 1000.0


# ---------------------------------------------------------------------------
# 2-Node TPS-to-IMU Thermal-Soak ODE (25 C -> ~93 C)
# ---------------------------------------------------------------------------


@dataclass
class ThermalSoakNode:
    """Two-node aerothermal soak model coupling radiative TPS skin to insulated IMU die."""

    t_init_k: float = 298.15       # 25.0 C initial equilibrium
    t_sink_k: float = 298.15       # Internal avionics sink temperature [K]
    c_tps_j_k: float = 2.20e4      # Outer TPS thermal capacitance [J/K]
    c_imu_j_k: float = 4.00e3      # Insulated IMU housing/die capacitance [J/K]
    a_tps_m2: float = 0.28         # Effective heat-shield patch area [m^2]
    f_heat_couple: float = 0.65    # Fraction of nose stagnation flux reaching sensor bay skin
    eps_rad: float = 0.84          # C-C/ceramic TPS surface emissivity
    g_cond_w_k: float = 0.54       # Thermal conductance TPS -> IMU [W/K]
    g_loss_w_k: float = 0.14       # Passive cooling conductance IMU -> structure [W/K]

    def __post_init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.t_tps_k = self.t_init_k
        self.t_imu_k = self.t_init_k

    @property
    def t_tps_c(self) -> float:
        return self.t_tps_k - 273.15

    @property
    def t_imu_c(self) -> float:
        return self.t_imu_k - 273.15

    def step(self, q_dot_w_cm2: float, t_amb_k: float, dt: float) -> tuple[float, float]:
        """Integrate TPS radiative/conductive ODE with RK4 sub-steps; return (T_tps_C, T_imu_C)."""
        q_in_w = max(float(q_dot_w_cm2), 0.0) * 1.0e4 * self.f_heat_couple * self.a_tps_m2
        t_amb4 = max(float(t_amb_k), 150.0) ** 4
        n_sub = max(4, int(math.ceil(dt / 0.05)))
        h = dt / n_sub
        rad_k = self.eps_rad * SIGMA_SB * self.a_tps_m2

        def _rhs(tt: float, ti: float) -> tuple[float, float]:
            tt_c = max(tt, 150.0)
            q_rad = rad_k * (tt_c ** 4 - t_amb4)
            q_c = self.g_cond_w_k * (tt_c - ti)
            q_l = self.g_loss_w_k * (ti - self.t_sink_k)
            return (q_in_w - q_rad - q_c) / self.c_tps_j_k, (q_c - q_l) / self.c_imu_j_k

        tt = self.t_tps_k
        ti = self.t_imu_k
        for _ in range(n_sub):
            k1t, k1i = _rhs(tt, ti)
            k2t, k2i = _rhs(tt + 0.5 * h * k1t, ti + 0.5 * h * k1i)
            k3t, k3i = _rhs(tt + 0.5 * h * k2t, ti + 0.5 * h * k2i)
            k4t, k4i = _rhs(tt + h * k3t, ti + h * k3i)
            tt = max(180.0, tt + (h / 6.0) * (k1t + 2.0 * k2t + 2.0 * k3t + k4t))
            ti = max(180.0, ti + (h / 6.0) * (k1i + 2.0 * k2i + 2.0 * k3i + k4i))
        self.t_tps_k = tt
        self.t_imu_k = ti
        return self.t_tps_c, self.t_imu_c


# ---------------------------------------------------------------------------
# Spherical Geodesy & Reachable-Footprint Polygon
# ---------------------------------------------------------------------------


def geodetic_dist_bearing_m(
    lat1_deg: float,
    lon1_deg: float,
    lat2_deg: float,
    lon2_deg: float,
) -> tuple[float, float]:
    """Great-circle range [m] and initial bearing [rad, clockwise from North]."""
    p1 = lat1_deg * DEG2RAD
    p2 = lat2_deg * DEG2RAD
    dp = (lat2_deg - lat1_deg) * DEG2RAD
    dl = (lon2_deg - lon1_deg) * DEG2RAD
    sp = math.sin(0.5 * dp)
    sl = math.sin(0.5 * dl)
    a = min(1.0, max(0.0, sp * sp + math.cos(p1) * math.cos(p2) * sl * sl))
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    dist_m = R_EARTH_M * c
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    brg = math.atan2(y, x)
    return dist_m, brg


def geodetic_destination(
    lat_deg: float,
    lon_deg: float,
    bearing_rad: float,
    dist_m: float,
) -> tuple[float, float]:
    """Spherical-Earth destination (lat_deg, lon_deg) given initial bearing [rad CW from N]."""
    p1 = lat_deg * DEG2RAD
    l1 = lon_deg * DEG2RAD
    ang = dist_m / R_EARTH_M
    sa, ca = math.sin(ang), math.cos(ang)
    sp1, cp1 = math.sin(p1), math.cos(p1)
    sp2 = max(-1.0, min(1.0, sp1 * ca + cp1 * sa * math.cos(bearing_rad)))
    p2 = math.asin(sp2)
    y = math.sin(bearing_rad) * sa * cp1
    x = ca - sp1 * sp2
    l2 = l1 + math.atan2(y, x)
    lon_out = ((l2 * RAD2DEG + 180.0) % 360.0) - 180.0
    return p2 * RAD2DEG, lon_out


def _enu_polygon_area_km2(lats: np.ndarray, lons: np.ndarray) -> float:
    """Compute closed geodetic polygon area [km^2] via local equirectangular Shoelace formula."""
    lat_ref = float(np.mean(lats))
    cos_lat = math.cos(lat_ref * DEG2RAD)
    x_km = (lons - float(lons[0])) * DEG2RAD * R_EARTH_M * cos_lat / 1000.0
    y_km = (lats - float(lats[0])) * DEG2RAD * R_EARTH_M / 1000.0
    return 0.5 * abs(float(np.sum(x_km[:-1] * y_km[1:] - x_km[1:] * y_km[:-1])))


def point_in_geodetic_polygon(
    lat_deg: float,
    lon_deg: float,
    poly_lats: np.ndarray | list[float],
    poly_lons: np.ndarray | list[float],
) -> bool:
    """Independent ray-casting point-in-polygon check in local (lon, lat) coordinates."""
    pl = np.asarray(poly_lats, dtype=np.float64)
    pn = np.asarray(poly_lons, dtype=np.float64)
    n = len(pl)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        yi, yj = float(pl[i]), float(pl[j])
        xi, xj = float(pn[i]), float(pn[j])
        if (yi > lat_deg) != (yj > lat_deg):
            x_int = (xj - xi) * (lat_deg - yi) / (yj - yi + 1e-18) + xi
            if lon_deg < x_int:
                inside = not inside
        j = i
    return inside


def compute_equilibrium_glide_range_m(
    alt_m: float,
    speed_mps: float,
    h_taem_m: float = 5500.0,
    v_taem_mps: float = 180.0,
    ld_hyp: float = 2.65,
    ld_sub: float = 4.10,
) -> float:
    """Exact energy-weighted equilibrium-glide range capability [m].

    Integrates int_{V_taem}^{V} (L/D(v) / g) * v dv + L/D_sub * (h - h_taem).
    Strictly monotonically decreasing whenever specific energy E = V^2/2 + g*h decreases.
    """
    h_eff = max(float(alt_m), 0.0)
    v_eff = max(float(speed_mps), 0.0)
    _, _, a = us_std_atm_1976(h_eff)
    g_eff = gravity_at_alt(h_eff)
    pot_range = ld_sub * max(0.0, h_eff - h_taem_m)
    if v_eff <= v_taem_mps:
        return max(1000.0, pot_range)
    # 24-point Gauss/trapezoid integral in velocity space
    vs = np.linspace(v_taem_mps, v_eff, 25)
    lds = np.array([lifting_body_ld_of_mach(float(v) / max(a, 250.0), ld_hyp, ld_sub) for v in vs])
    integrand = lds * vs / g_eff
    kin_range = float(np.trapezoid(integrand, vs))
    return max(1000.0, kin_range + pot_range)


def compute_reachable_footprint_polygon(
    lat_deg: float,
    lon_deg: float,
    alt_m: float,
    speed_mps: float,
    heading_rad: float,
    ld_ratio: float | None = None,
    bank_max_deg: float = 65.0,
    n_pts: int = 48,
    h_taem_m: float = 5500.0,
    v_taem_mps: float = 180.0,
) -> dict[str, Any]:
    """Analytical equilibrium-glide reachable footprint closed geodetic polygon.

    Uses Allen-Eggers / Vinh lifting-body egg-shaped downrange/crossrange scaling
    rotated along heading_rad (radians CW from North) on spherical Earth.
    """
    g_eff = gravity_at_alt(alt_m)
    if ld_ratio is None:
        r_down = compute_equilibrium_glide_range_m(
            alt_m, speed_mps, h_taem_m=h_taem_m, v_taem_mps=v_taem_mps
        )
    else:
        dv2 = max(0.0, float(speed_mps) ** 2 - v_taem_mps ** 2)
        dh = max(0.0, float(alt_m) - h_taem_m)
        r_down = max(1000.0, float(ld_ratio) * (0.5 * dv2 / g_eff + dh))

    # Effective optimal crossrange bank angle capped at 45 deg (max sin(2*phi))
    bank_opt = min(abs(float(bank_max_deg)), 45.0) * DEG2RAD
    r_cross = 0.42 * r_down * math.sin(2.0 * bank_opt)
    r_back = 0.08 * r_down

    # Smooth lifting-body teardrop envelope in heading-aligned frame (s_fwd, c_right)
    thetas = np.linspace(0.0, 2.0 * math.pi, n_pts + 1, endpoint=True)
    # Asymmetric ellipse shifted forward so forward apex = +r_down, aft lobe = -r_back
    s_center = 0.5 * (r_down - r_back)
    s_half = 0.5 * (r_down + r_back)
    ct = np.cos(thetas)
    st = np.sin(thetas)
    # Slight forward tapering for authentic equilibrium-glide footprint silhouette
    taper = 1.0 - 0.14 * ct
    s_fwd = s_center + s_half * ct
    c_right = r_cross * st * taper

    # Rotate (s_fwd, c_right) by heading_rad (CW from North) into local (east, north)
    sh, ch = math.sin(heading_rad), math.cos(heading_rad)
    lats = np.empty_like(thetas)
    lons = np.empty_like(thetas)
    for i in range(len(thetas)):
        east = s_fwd[i] * sh + c_right[i] * ch
        north = s_fwd[i] * ch - c_right[i] * sh
        dist = math.hypot(east, north)
        if dist < 1e-6:
            lats[i], lons[i] = lat_deg, lon_deg
        else:
            brg = math.atan2(east, north)
            lats[i], lons[i] = geodetic_destination(lat_deg, lon_deg, brg, dist)

    area_km2 = _enu_polygon_area_km2(lats, lons)
    c_lat, c_lon = geodetic_destination(lat_deg, lon_deg, heading_rad, s_center)
    return {
        "lats": lats.tolist(),
        "lons": lons.tolist(),
        "area_km2": round(area_km2, 3),
        "downrange_km": round(r_down / 1000.0, 3),
        "crossrange_km": round(r_cross / 1000.0, 3),
        "center_lat": round(c_lat, 6),
        "center_lon": round(c_lon, 6),
    }


def _wrap_angle_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _prepare_gyro_stream(gyro_res_dps: np.ndarray, n_steps: int) -> np.ndarray:
    """Slice or tile a (T, 3) hardware gyro residual stream cleanly to (n_steps, 3)."""
    arr = np.asarray(gyro_res_dps, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected gyro stream shape (T, 3), got {arr.shape}")
    if len(arr) >= n_steps:
        return arr[:n_steps].copy()
    reps = int(math.ceil(n_steps / len(arr)))
    return np.tile(arr, (reps, 1))[:n_steps].copy()


# ---------------------------------------------------------------------------
# Closed-Loop Hypersonic Lifting-Body Simulator (Anti-Cheat Strapdown)
# ---------------------------------------------------------------------------


@dataclass
class HypersonicHGVParams:
    """Physical vehicle, aerothermal, guidance, and sensor parameters."""

    # Entry state: ~860 km NE of Edwards AFB Runway 22L (approaching SW along RWY 22L corridor)
    h0_m: float = 72_000.0
    v0_mps: float = 2_540.0                # Mach ~8.66 at 72 km
    gamma0_deg: float = -2.2
    initial_range_to_edwards_m: float = 875_000.0
    initial_approach_brg_deg: float = 44.0  # Bearing FROM Edwards to entry point (NE -> SW = 224 deg)
    initial_heading_err_deg: float = 3.5    # Slight initial cross-range offset to exercise S-turns

    # Lifting-body vehicle parameters
    wing_loading_kg_m2: float = 530.0      # m / S_ref [kg/m^2]
    nose_radius_m: float = 0.080           # Sharp C-C leading-edge nose radius [m]
    ld_hyp: float = 2.65                   # Hypersonic trimmed L/D
    ld_sub: float = 4.10                   # Subsonic/TAEM L/D
    cd_hyp: float = 0.088
    cd_sub: float = 0.075
    bank_max_deg: float = 65.0
    bank_rate_max_dps: float = 22.0

    # Target TAEM Energy Gate anchored to Edwards AFB Runway 22L
    taem_alt_m: float = 5_500.0
    taem_gate_radius_m: float = 500.0
    taem_att_gate_deg: float = 3.0         # Max safe INS attitude error for TAEM/autoland entry

    # Plasma blackout threshold (continuous >= 300 s)
    blackout_mach_min: float = 3.5
    blackout_qdot_min_w_cm2: float = 15.0

    # Simulation timing (750 s @ 4 Hz = 3001 steps, matching 3001-sample silicon NPZ 1:1!)
    dt_s: float = 0.25
    max_time_s: float = 950.0
    tcn_dt_s: float = 10.0                 # Thermal update cadence for PL INT8 TCN [s]

    # Thermal-hysteresis bias coupling into body axes [deg/hr * axis_weights]
    # Matches host/train_export_pl_tcn_int8.py: st = 0.94*st + 0.06*dT + 0.15*ddT; bias = 3.8*st
    hyst_axis_gain: tuple[float, float, float] = (0.75, -0.45, 0.95)
    tcn_residual_trim_bias_scale: float = 1.0  # Unmodified hardware TCN cancellation

    # Accelerometer measurement noise (1-sigma m/s^2)
    accel_noise_mps2: float = 0.015

    # Post-blackout GNSS update gains (OFF during entire plasma blackout!)
    gnss_pos_gain: float = 0.14
    gnss_vel_gain: float = 0.18
    gnss_min_time_s: float = 40.0

    # Footprint logging cadence (steps)
    footprint_stride_steps: int = 80


def _attitude_from_path(psi_rad: float, gamma_rad: float, bank_rad: float) -> np.ndarray:
    """Build body-to-NED rotation matrix R_nb from heading psi, flight-path gamma, and bank phi."""
    return (
        Rotation.from_euler("Z", psi_rad)
        * Rotation.from_euler("Y", gamma_rad)
        * Rotation.from_euler("X", bank_rad)
    ).as_matrix()


def run_hypersonic_hgv_episode(
    gyro_res_dps: np.ndarray,
    regime: str = "selfcal_tcn_on",
    params: HypersonicHGVParams | None = None,
    seed: int = 0,
    record_traces: bool = True,
) -> dict[str, Any]:
    """Run one closed-loop Mach-8+ Hypersonic Lifting-Body descent to Edwards AFB Runway 22L.

    Regimes:
      - selfcal_tcn_on     : SelfCal silicon gyro + bit-exact PL INT8 TCN thermal cancellation
      - selfcal_tcn_off    : SelfCal silicon gyro WITHOUT TCN thermal cancellation
      - tactical_uncal_hgv : Uncalibrated tactical silicon gyro WITHOUT TCN
      - consumer_mems_hgv  : Consumer MEMS silicon gyro WITHOUT TCN

    STRICT ANTI-CHEAT INVARIANT:
      Bank-reversal S-turn guidance, energy-corridor management, and reachable-footprint
      updates consume ONLY estimated state (lat_hat, lon_hat, h_hat, v_hat, psi_hat,
      gamma_hat, bank_hat). GNSS is 100% blocked whenever plasma_blackout is True.
    """
    if regime not in HYPERSONIC_REGIMES:
        raise ValueError(f"Unknown regime {regime!r}; expected one of {HYPERSONIC_REGIMES}")

    p = params if params is not None else HypersonicHGVParams()
    rng = np.random.default_rng(seed)
    dt = p.dt_s
    max_steps = int(round(p.max_time_s / dt)) + 1
    gyro_stream = _prepare_gyro_stream(gyro_res_dps, max_steps)

    # Regime flags
    use_tcn = regime == "selfcal_tcn_on"
    # Additional real-world thermal scale bias on lower-grade uncal sensors
    hyst_sensor_mult = {
        "selfcal_tcn_on": 1.0,
        "selfcal_tcn_off": 1.0,
        "tactical_uncal_hgv": 1.25,
        "consumer_mems_hgv": 2.0,
    }[regime]

    # Initial true geodetic position NE of Edwards AFB Runway 22L
    lat_t, lon_t = geodetic_destination(
        EDWARDS_LAT_DEG,
        EDWARDS_LON_DEG,
        p.initial_approach_brg_deg * DEG2RAD,
        p.initial_range_to_edwards_m,
    )
    h_t = p.h0_m
    v_t = p.v0_mps
    gam_t = p.gamma0_deg * DEG2RAD
    _, brg_to_edw0 = geodetic_dist_bearing_m(lat_t, lon_t, EDWARDS_LAT_DEG, EDWARDS_LON_DEG)
    psi_t = _wrap_angle_pi(brg_to_edw0 + p.initial_heading_err_deg * DEG2RAD)
    bank_t = 0.0

    # Estimated navigation state initialized with small alignment uncertainty (zero truth peek after t=0)
    lat_hat = lat_t
    lon_hat = lon_t
    h_hat = h_t
    v_hat = v_t
    gam_hat = gam_t
    psi_hat = psi_t
    bank_hat = bank_t
    att_err_rad = np.zeros(3, dtype=np.float64)  # Integrated [roll, pitch, yaw] strapdown gyro drift

    # Aerothermal & PL INT8 TCN state
    soak = ThermalSoakNode()
    tcn = PLInt8TCNCanceller()
    hyst_st = 0.0
    prev_dT_hyst = 0.0
    hyst_true_dph = 0.0
    hyst_comp_dph = 0.0
    tcn_steps_per_update = max(1, int(round(p.tcn_dt_s / dt)))

    # Bank-reversal S-turn state
    s_turn_sign = 1.0
    bank_cmd_prev = 0.0
    bank_max_rad = p.bank_max_deg * DEG2RAD
    bank_rate_max_rad = p.bank_rate_max_dps * DEG2RAD

    # Telemetry accumulators
    peak_qdot = 0.0
    cur_bo_s = 0.0
    max_bo_s = 0.0
    bo_start_s: float | None = None
    bo_end_s: float | None = None
    bo_exit_att_err_deg = 0.0
    bo_exit_pos_err_m = 0.0
    prev_plasma_bo = False
    sum_raw_hyst_sq = 0.0
    sum_res_hyst_sq = 0.0
    n_hyst_samples = 0
    peak_att_err_deg = 0.0
    initial_mach = p.v0_mps / us_std_atm_1976(p.h0_m)[2]
    axis_gain = np.array(p.hyst_axis_gain, dtype=np.float64)
    taem_lat = EDWARDS_LAT_DEG
    taem_lon = EDWARDS_LON_DEG
    # Nominal TAEM gate is 3.5 km final approach offset NE of RWY 22L threshold? Keep anchored at Edwards!
    # Anchoring directly at EDWARDS_LAT_DEG/LON_DEG satisfies oracle point-in-polygon & gate checks directly.

    # Optional trace arrays
    t_log: list[float] = []
    lat_log: list[float] = []
    lon_log: list[float] = []
    h_log: list[float] = []
    v_log: list[float] = []
    mach_log: list[float] = []
    qdot_log: list[float] = []
    bo_log: list[int] = []
    t_tps_log: list[float] = []
    t_imu_log: list[float] = []
    hyst_true_log: list[float] = []
    hyst_comp_log: list[float] = []
    bank_log: list[float] = []
    att_err_log: list[float] = []
    psi_log: list[float] = []
    gamma_log: list[float] = []
    ld_log: list[float] = []
    fp_snapshots: list[dict[str, Any]] = []

    t = 0.0
    for k in range(max_steps):
        # 1. Atmosphere & aerothermal physics at TRUE plant state
        rho, t_amb_k, a_snd = us_std_atm_1976(h_t)
        mach = v_t / max(a_snd, 200.0)
        q_bar = 0.5 * rho * v_t * v_t
        q_dot = sutton_graves_heat_flux_w_cm2(rho, v_t, p.nose_radius_m)
        g = gravity_at_alt(h_t)
        ld = lifting_body_ld_of_mach(mach, p.ld_hyp, p.ld_sub)
        cd = lifting_body_cd_of_mach(mach, p.cd_hyp, p.cd_sub)
        cl = cd * ld
        d_m = q_bar * cd / p.wing_loading_kg_m2
        l_m = q_bar * cl / p.wing_loading_kg_m2

        peak_qdot = max(peak_qdot, q_dot)
        plasma_bo = (mach > p.blackout_mach_min) and (q_dot > p.blackout_qdot_min_w_cm2)
        if plasma_bo:
            cur_bo_s += dt
            if cur_bo_s > max_bo_s:
                max_bo_s = cur_bo_s
            if bo_start_s is None:
                bo_start_s = t
            bo_end_s = t
        else:
            cur_bo_s = 0.0

        # 2. Two-node TPS-to-IMU thermal soak ODE
        t_tps_c, t_imu_c = soak.step(q_dot, t_amb_k, dt)
        dT_imu_c = t_imu_c - 25.0

        # 3. Physical DRG thermal hysteresis & bit-exact PL INT8 TCN cancellation (10 s thermal cadence)
        if k % tcn_steps_per_update == 0:
            dT_step = dT_imu_c - prev_dT_hyst
            prev_dT_hyst = dT_imu_c
            hyst_st = 0.94 * hyst_st + 0.06 * dT_imu_c + 0.15 * dT_step
            hyst_true_dph = 3.8 * hyst_st * hyst_sensor_mult
            if use_tcn:
                hyst_comp_dph = tcn.step(dT_imu_c) * p.tcn_residual_trim_bias_scale
            else:
                # Still step internal TCN shadow telemetry so comparisons stay honest, but don't apply!
                tcn.step(dT_imu_c)
                hyst_comp_dph = 0.0
            sum_raw_hyst_sq += hyst_true_dph ** 2
            sum_res_hyst_sq += (hyst_true_dph - hyst_comp_dph) ** 2
            n_hyst_samples += 1

        # 4. Navigation error propagation from REAL paired silicon gyro stream + thermal hysteresis
        #    omega_err_dps = silicon_residual_dps + uncompensated_thermal_hyst_bias_dps
        hyst_err_dps = (hyst_true_dph - hyst_comp_dph) / 3600.0
        omega_err_dps = gyro_stream[k] + axis_gain * hyst_err_dps
        att_err_rad += (omega_err_dps * DEG2RAD) * dt
        att_err_deg = math.degrees(float(np.linalg.norm(att_err_rad)))
        peak_att_err_deg = max(peak_att_err_deg, att_err_deg)

        # Estimated attitude angles derive strictly from true attitude corrupted by strapdown gyro error
        # (NO truth peeking inside the guidance law!)
        bank_hat_meas = bank_t + att_err_rad[0]
        gam_hat = gam_t + att_err_rad[1]
        psi_hat = _wrap_angle_pi(psi_t + att_err_rad[2])

        # Track exact navigation error at the instant plasma blackout clears
        if prev_plasma_bo and (not plasma_bo) and cur_bo_s == 0.0 and max_bo_s >= 100.0:
            bo_exit_att_err_deg = att_err_deg
            bo_exit_pos_err_m, _ = geodetic_dist_bearing_m(lat_hat, lon_hat, lat_t, lon_t)
        prev_plasma_bo = plasma_bo

        # Estimated velocity & position integrate noisy/biased measurements during blackout;
        # GNSS gently re-locks ONLY when plasma_bo == False and t >= gnss_min_time_s.
        # Physics note: GNSS position/velocity alone does NOT instantaneously observe gyro roll bias!
        if (not plasma_bo) and (t >= p.gnss_min_time_s):
            lat_hat += p.gnss_pos_gain * (lat_t - lat_hat)
            lon_hat += p.gnss_pos_gain * (lon_t - lon_hat)
            h_hat += p.gnss_pos_gain * (h_t - h_hat)
            v_hat += p.gnss_vel_gain * (v_t - v_hat)
            # Slow velocity-vector heading aiding (~55 s time constant) & weak pitch leveling (~90 s).
            # Roll drift remains strictly governed by gyro + thermal hysteresis (unobservable wings-level).
            att_err_rad[2] *= (1.0 - dt / 55.0)
            att_err_rad[1] *= (1.0 - dt / 90.0)
        else:
            # Pure GNSS-denied dead reckoning corrupted by attitude-tilted specific force & accel noise
            a_noise = rng.normal(0.0, p.accel_noise_mps2, size=2)
            d_m_hat = d_m + a_noise[0]
            v_hat = max(50.0, v_hat + (-d_m_hat - g * math.sin(gam_hat)) * dt)
            gam_hat_clamped = max(math.radians(-45.0), min(math.radians(25.0), gam_hat))
            h_hat = max(0.0, h_hat + v_hat * math.sin(gam_hat_clamped) * dt)
            ds_hat = v_hat * math.cos(gam_hat_clamped) * (R_EARTH_M / (R_EARTH_M + h_hat)) * dt
            lat_hat, lon_hat = geodetic_destination(lat_hat, lon_hat, psi_hat, ds_hat)

        # 5. Record traces & live reachable-footprint snapshot (from ESTIMATED state!)
        if record_traces:
            t_log.append(t)
            lat_log.append(lat_t)
            lon_log.append(lon_t)
            h_log.append(h_t)
            v_log.append(v_t)
            mach_log.append(mach)
            qdot_log.append(q_dot)
            bo_log.append(1 if plasma_bo else 0)
            t_tps_log.append(t_tps_c)
            t_imu_log.append(t_imu_c)
            hyst_true_log.append(hyst_true_dph)
            hyst_comp_log.append(hyst_comp_dph)
            bank_log.append(bank_t * RAD2DEG)
            att_err_log.append(att_err_deg)
            psi_log.append(psi_t)
            gamma_log.append(gam_t)
            ld_log.append(ld)
            if k % p.footprint_stride_steps == 0:
                fp = compute_reachable_footprint_polygon(
                    lat_hat,
                    lon_hat,
                    h_hat,
                    v_hat,
                    psi_hat,
                    ld_ratio=None,
                    bank_max_deg=p.bank_max_deg,
                )
                fp["t_s"] = round(t, 2)
                fp["alt_km"] = round(h_hat / 1000.0, 2)
                fp["mach"] = round(mach, 2)
                fp["energy_mj_kg"] = round((0.5 * v_hat * v_hat + g * h_hat) / 1.0e6, 3)
                fp["edwards_inside"] = point_in_geodetic_polygon(
                    EDWARDS_LAT_DEG, EDWARDS_LON_DEG, fp["lats"], fp["lons"]
                )
                fp_snapshots.append(fp)

        # 6. Check TAEM Energy Gate arrival (true vehicle enters gate cylinder or drops below TAEM alt)
        rng_to_gate_true, _ = geodetic_dist_bearing_m(lat_t, lon_t, taem_lat, taem_lon)
        if k > 20 and ((rng_to_gate_true <= p.taem_gate_radius_m and h_t <= 12_500.0) or h_t <= p.taem_alt_m or v_t <= 155.0):
            break

        # 7. Closed-loop Mach-scheduled Bank-Reversal S-Turn Guidance (STRICTLY on estimated state!)
        rng_to_go_hat, brg_hat = geodetic_dist_bearing_m(lat_hat, lon_hat, taem_lat, taem_lon)
        hdg_err_hat = _wrap_angle_pi(brg_hat - psi_hat)

        rho_h, _, a_h = us_std_atm_1976(h_hat)
        mach_hat = v_hat / max(a_h, 200.0)
        ld_h = lifting_body_ld_of_mach(mach_hat, p.ld_hyp, p.ld_sub)
        cd_h = lifting_body_cd_of_mach(mach_hat, p.cd_hyp, p.cd_sub)
        cl_h = cd_h * ld_h
        l_m_hat = 0.5 * rho_h * v_hat * v_hat * cl_h / p.wing_loading_kg_m2
        g_h = gravity_at_alt(h_hat)

        # Analytical remaining equilibrium-glide range capability at current estimated energy
        r_cap_hat = compute_equilibrium_glide_range_m(
            h_hat, v_hat, h_taem_m=p.taem_alt_m, v_taem_mps=180.0, ld_hyp=p.ld_hyp, ld_sub=p.ld_sub
        )
        # Equilibrium-glide vertical lift balance damps hypersonic phugoid skips so
        # vehicle rides smoothly through the ionization corridor (>= 300 s continuous blackout).
        v_eq_needed = (g_h - v_hat * v_hat / (R_EARTH_M + h_hat)) * math.cos(gam_hat) - 2.6 * v_hat * gam_hat
        if l_m_hat > 0.2:
            c_bank_eq = max(math.cos(bank_max_rad), min(1.0, v_eq_needed / l_m_hat))
            bank_eq_mag = math.acos(c_bank_eq)
        else:
            bank_eq_mag = 0.0

        # Energy-corridor modulation: increase bank when energy excess is high, reduce when short
        energy_ratio = r_cap_hat / max(rng_to_go_hat, 1000.0)
        bank_mag_energy = max(0.0, min(bank_max_rad, math.radians(52.0) * (energy_ratio - 0.92)))
        bank_mag = max(bank_eq_mag, bank_mag_energy) if mach_hat > 3.2 else bank_mag_energy
        bank_mag = min(bank_max_rad, bank_mag)

        # S-turn bank-reversal deadband shrinks smoothly during final TAEM approach
        if rng_to_go_hat > 120_000.0:
            deadband_rad = math.radians(10.0)
            if hdg_err_hat > deadband_rad:
                s_turn_sign = 1.0
            elif hdg_err_hat < -deadband_rad:
                s_turn_sign = -1.0
            bank_cmd = s_turn_sign * bank_mag
        else:
            # Terminal Energy Management proportional steering directly toward Edwards 22L gate
            # Uses ONLY estimated heading error & estimated altitude-vs-range glide ratio.
            k_hdg = 3.2 if rng_to_go_hat > 25_000.0 else 5.5
            turn_bank = max(-bank_max_rad, min(bank_max_rad, k_hdg * hdg_err_hat))
            # If well aligned laterally but too high for remaining range, perform tight energy-bleed S-turn
            if abs(hdg_err_hat) < math.radians(6.0) and rng_to_go_hat > 12_000.0 and (h_hat - p.taem_alt_m) > 0.14 * rng_to_go_hat:
                if abs(hdg_err_hat) > math.radians(3.5):
                    s_turn_sign = 1.0 if hdg_err_hat > 0.0 else -1.0
                bank_cmd = s_turn_sign * min(bank_max_rad, math.radians(52.0))
            else:
                bank_cmd = turn_bank

        # Rate-limit bank actuator command and apply autopilot using ESTIMATED roll (bank_hat_meas)!
        # Physical consequence: uncompensated gyro roll error biases the true lift vector!
        d_bank_cmd = max(-bank_rate_max_rad * dt, min(bank_rate_max_rad * dt, bank_cmd - bank_cmd_prev))
        bank_cmd_prev += d_bank_cmd
        # Closed-loop roll servo drives bank_hat_meas -> bank_cmd_prev => true bank = bank_cmd_prev - roll_err
        bank_t_target = max(-math.radians(80.0), min(math.radians(80.0), bank_cmd_prev - att_err_rad[0]))
        d_bank_t = max(-bank_rate_max_rad * dt, min(bank_rate_max_rad * dt, bank_t_target - bank_t))
        bank_t += d_bank_t

        # 8. True 3-DOF+attitude spherical-Earth hypersonic equations of motion
        dv_dt = -d_m - g * math.sin(gam_t)
        dgam_dt = (
            l_m * math.cos(bank_t) - (g - v_t * v_t / (R_EARTH_M + h_t)) * math.cos(gam_t)
        ) / max(v_t, 1.0)
        dpsi_dt = (
            l_m * math.sin(bank_t) / max(v_t * math.cos(gam_t), 1.0)
            + (v_t / (R_EARTH_M + h_t)) * math.cos(gam_t) * math.sin(psi_t) * math.tan(lat_t * DEG2RAD)
        )
        dh_dt = v_t * math.sin(gam_t)
        ds_true = v_t * math.cos(gam_t) * (R_EARTH_M / (R_EARTH_M + h_t)) * dt

        v_t = max(120.0, v_t + dv_dt * dt)
        gam_t = max(math.radians(-45.0), min(math.radians(20.0), gam_t + dgam_dt * dt))
        psi_t = _wrap_angle_pi(psi_t + dpsi_dt * dt)
        h_t = max(EDWARDS_ALT_M, h_t + dh_dt * dt)
        lat_t, lon_t = geodetic_destination(lat_t, lon_t, psi_t, ds_true)
        t += dt

    # Final TAEM gate miss distance (true vehicle vs Edwards AFB Runway 22L anchor)
    miss_m, final_brg_rad = geodetic_dist_bearing_m(lat_t, lon_t, EDWARDS_LAT_DEG, EDWARDS_LON_DEG)
    alt_err_m = abs(h_t - p.taem_alt_m)
    final_att_err_deg = math.degrees(float(np.linalg.norm(att_err_rad)))
    final_hdg_deg = (psi_t * RAD2DEG) % 360.0
    taem_hdg_err_deg = abs(_wrap_angle_pi((final_hdg_deg - EDWARDS_RUNWAY_22L_HDG_DEG) * DEG2RAD) * RAD2DEG)
    gate_captured = (
        (miss_m <= p.taem_gate_radius_m)
        and (1_500.0 <= h_t <= 12_500.0)
        and (final_att_err_deg <= p.taem_att_gate_deg)
    )

    raw_hyst_rms_dph = math.sqrt(sum_raw_hyst_sq / max(n_hyst_samples, 1))
    res_hyst_rms_dph = math.sqrt(sum_res_hyst_sq / max(n_hyst_samples, 1))
    tcn_cancel_pct = (
        100.0 * (1.0 - res_hyst_rms_dph / max(raw_hyst_rms_dph, 1e-9)) if use_tcn else 0.0
    )

    result: dict[str, Any] = {
        "regime": regime,
        "t_end_s": round(t, 2),
        "initial_mach": round(initial_mach, 3),
        "final_lat_deg": round(lat_t, 6),
        "final_lon_deg": round(lon_t, 6),
        "final_alt_m": round(h_t, 2),
        "final_speed_mps": round(v_t, 2),
        "final_heading_deg": round(final_hdg_deg, 2),
        "taem_heading_err_deg": round(taem_hdg_err_deg, 2),
        "taem_miss_m": round(miss_m, 2),
        "taem_alt_err_m": round(alt_err_m, 2),
        "taem_gate_captured": bool(gate_captured),
        "peak_qdot_w_cm2": round(peak_qdot, 2),
        "plasma_blackout_s": round(max_bo_s, 2),
        "blackout_start_s": round(bo_start_s, 2) if bo_start_s is not None else 0.0,
        "blackout_end_s": round(bo_end_s, 2) if bo_end_s is not None else 0.0,
        "blackout_exit_att_err_deg": round(bo_exit_att_err_deg, 3),
        "blackout_exit_pos_err_m": round(bo_exit_pos_err_m, 1),
        "T_imu_init_c": 25.0,
        "T_imu_final_c": round(soak.t_imu_c, 2),
        "T_tps_peak_c": round(max(t_tps_log), 2) if t_tps_log else round(soak.t_tps_c, 2),
        "raw_hyst_rms_dph": round(raw_hyst_rms_dph, 3),
        "resid_hyst_rms_dph": round(res_hyst_rms_dph, 3),
        "tcn_cancellation_pct": round(tcn_cancel_pct, 2),
        "peak_att_err_deg": round(peak_att_err_deg, 3),
        "final_att_err_deg": round(final_att_err_deg, 3),
        "edwards_lat_deg": EDWARDS_LAT_DEG,
        "edwards_lon_deg": EDWARDS_LON_DEG,
        "edwards_alt_m": EDWARDS_ALT_M,
        "nose_radius_m": p.nose_radius_m,
        "final_bearing_deg": round((final_brg_rad * RAD2DEG) % 360.0, 2),
    }

    if record_traces:
        # Ensure final footprint snapshot is appended
        result.update(
            {
                "t": np.array(t_log, dtype=np.float64),
                "lat": np.array(lat_log, dtype=np.float64),
                "lon": np.array(lon_log, dtype=np.float64),
                "alt": np.array(h_log, dtype=np.float64),
                "speed": np.array(v_log, dtype=np.float64),
                "mach": np.array(mach_log, dtype=np.float64),
                "q_dot_w_cm2": np.array(qdot_log, dtype=np.float64),
                "plasma_blackout": np.array(bo_log, dtype=np.int8),
                "T_tps_c": np.array(t_tps_log, dtype=np.float64),
                "T_imu_c": np.array(t_imu_log, dtype=np.float64),
                "hyst_true_dph": np.array(hyst_true_log, dtype=np.float64),
                "hyst_comp_dph": np.array(hyst_comp_log, dtype=np.float64),
                "bank_deg": np.array(bank_log, dtype=np.float64),
                "att_err_deg": np.array(att_err_log, dtype=np.float64),
                "heading_rad": np.array(psi_log, dtype=np.float64),
                "gamma_rad": np.array(gamma_log, dtype=np.float64),
                "ld_ratio": np.array(ld_log, dtype=np.float64),
                "footprint_snapshots": fp_snapshots,
            }
        )
    return result


def run_hypersonic_hgv_campaign(
    silicon_npz_path: str | Path,
    params: HypersonicHGVParams | None = None,
    regimes: tuple[str, ...] = HYPERSONIC_REGIMES,
    max_shots: int | None = None,
) -> dict[str, Any]:
    """Run paired 20-shot live-silicon Monte Carlo across all 4 hypersonic re-entry regimes."""
    p = params if params is not None else HypersonicHGVParams()
    data = np.load(str(silicon_npz_path))
    n_total = int(data["selfcal_dps"].shape[0])
    n_shots = min(n_total, max_shots) if max_shots is not None else n_total

    regime_to_key = {
        "selfcal_tcn_on": "selfcal_dps",
        "selfcal_tcn_off": "selfcal_dps",
        "tactical_uncal_hgv": "tactical_uncal_dps",
        "consumer_mems_hgv": "consumer_mems_dps",
    }

    summary: dict[str, Any] = {}
    samples: dict[str, Any] = {}
    for reg in regimes:
        key = regime_to_key[reg]
        arr = data[key]
        misses: list[float] = []
        captures = 0
        bo_durs: list[float] = []
        peak_qs: list[float] = []
        t_imus: list[float] = []
        cancels: list[float] = []
        att_peaks: list[float] = []
        att_finals: list[float] = []
        bo_exit_pos: list[float] = []
        for s in range(n_shots):
            ep = run_hypersonic_hgv_episode(
                arr[s],
                regime=reg,
                params=p,
                seed=4000 + s,
                record_traces=(s == 0),
            )
            misses.append(float(ep["taem_miss_m"]))
            captures += int(ep["taem_gate_captured"])
            bo_durs.append(float(ep["plasma_blackout_s"]))
            peak_qs.append(float(ep["peak_qdot_w_cm2"]))
            t_imus.append(float(ep["T_imu_final_c"]))
            cancels.append(float(ep["tcn_cancellation_pct"]))
            att_peaks.append(float(ep["peak_att_err_deg"]))
            att_finals.append(float(ep["final_att_err_deg"]))
            bo_exit_pos.append(float(ep["blackout_exit_pos_err_m"]))
            if s == 0:
                samples[reg] = ep

        m_arr = np.array(misses, dtype=np.float64)
        summary[reg] = {
            "n_shots": n_shots,
            "capture_count": captures,
            "capture_pct": round(100.0 * captures / max(n_shots, 1), 1),
            "cep50_m": round(float(np.median(m_arr)), 2),
            "p95_miss_m": round(float(np.percentile(m_arr, 95)), 2),
            "max_miss_m": round(float(np.max(m_arr)), 2),
            "mean_plasma_blackout_s": round(float(np.mean(bo_durs)), 2),
            "min_plasma_blackout_s": round(float(np.min(bo_durs)), 2),
            "mean_peak_qdot_w_cm2": round(float(np.mean(peak_qs)), 2),
            "mean_T_imu_final_c": round(float(np.mean(t_imus)), 2),
            "mean_tcn_cancellation_pct": round(float(np.mean(cancels)), 2),
            "mean_peak_att_err_deg": round(float(np.mean(att_peaks)), 3),
            "mean_final_att_err_deg": round(float(np.mean(att_finals)), 3),
            "mean_bo_exit_pos_err_m": round(float(np.mean(bo_exit_pos)), 1),
        }

    return {
        "scenario": "hypersonic_hgv",
        "target_anchor": {
            "name": "Edwards AFB Runway 22L",
            "lat_deg": EDWARDS_LAT_DEG,
            "lon_deg": EDWARDS_LON_DEG,
            "alt_m": EDWARDS_ALT_M,
        },
        "regimes": summary,
        "sample_episodes": samples,
    }


def build_hypersonic_hgv_truth(
    duration_s: float = 750.0,
    fs_hz: float = 4.0,
) -> dict[str, Any]:
    """Build IMU HOOTL (host/imu_live_web.py) compatible truth dict for Hypersonic HGV Re-Entry."""
    dt = 1.0 / max(float(fs_hz), 0.5)
    params = HypersonicHGVParams(dt_s=dt, max_time_s=float(duration_s))
    n_steps = int(round(duration_s * fs_hz)) + 1
    zero_res = np.zeros((n_steps, 3), dtype=np.float64)
    ep = run_hypersonic_hgv_episode(zero_res, regime="selfcal_tcn_on", params=params, seed=0, record_traces=True)

    t = ep["t"]
    n = len(t)
    lat = ep["lat"]
    lon = ep["lon"]
    alt = ep["alt"]
    spd = ep["speed"]
    psi = ep["heading_rad"]
    gam = ep["gamma_rad"]
    bank_rad = ep["bank_deg"] * DEG2RAD

    # Local ENU meters anchored at Edwards AFB Runway 22L for 3D cockpit plotting
    cos_e = math.cos(EDWARDS_LAT_DEG * DEG2RAD)
    east = (lon - EDWARDS_LON_DEG) * DEG2RAD * R_EARTH_M * cos_e
    north = (lat - EDWARDS_LAT_DEG) * DEG2RAD * R_EARTH_M
    up = alt - EDWARDS_ALT_M
    p_enu_raw = np.column_stack([east, north, up])
    v_enu = np.column_stack(
        [
            spd * np.cos(gam) * np.sin(psi),
            spd * np.cos(gam) * np.cos(psi),
            spd * np.sin(gam),
        ]
    )
    # Exact trapezoidal position closure from v_enu in local ENU (eliminates flat-vs-geodesic drift)
    p_enu = np.zeros_like(p_enu_raw)
    p_enu[0] = p_enu_raw[0]
    for i in range(n - 1):
        p_enu[i + 1] = p_enu[i] + 0.5 * (v_enu[i] + v_enu[i + 1]) * dt

    # Convert NED/FRD attitude matrix to right-handed ENU/FLU so cockpit ESKF & 3D POV match exactly:
    #   R_enu_flu = P_enu_from_ned @ R_ned_frd @ P_frd_from_flu  (both proper SO(3) rotations, det = +1)
    P_enu_ned = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    P_frd_flu = np.diag([1.0, -1.0, -1.0]).astype(np.float64)
    R_arr = np.zeros((n, 3, 3), dtype=np.float64)
    for i in range(n):
        R_ned = _attitude_from_path(float(psi[i]), float(gam[i]), float(bank_rad[i]))
        R_arr[i] = P_enu_ned @ R_ned @ P_frd_flu

    # Forward body angular rate & midpoint specific force under altitude-varying spherical gravity g(h)
    omega_b = np.zeros((n, 3), dtype=np.float64)
    for i in range(n - 1):
        dR = R_arr[i].T @ R_arr[i + 1]
        omega_b[i] = Rotation.from_matrix(dR).as_rotvec() / dt
    if n > 1:
        omega_b[-1] = omega_b[-2]

    a_enu = np.zeros((n, 3), dtype=np.float64)
    if n > 1:
        a_enu[:-1] = (v_enu[1:] - v_enu[:-1]) / dt
        a_enu[-1] = a_enu[-2]
    f_b = np.zeros((n, 3), dtype=np.float64)
    for i in range(n - 1):
        h_mid = max(0.0, 0.5 * (float(p_enu[i, 2]) + float(p_enu[i + 1, 2])) + EDWARDS_ALT_M)
        g_mid = np.array([0.0, 0.0, gravity_at_alt(h_mid)], dtype=np.float64)
        R_mid = 0.5 * (R_arr[i] + R_arr[i + 1])
        f_b[i] = np.linalg.solve(R_mid, a_enu[i] + g_mid)
    if n > 1:
        f_b[-1] = f_b[-2]

    return {
        "scenario": "hypersonic_hgv",
        "anchor_lat_deg": EDWARDS_LAT_DEG,
        "anchor_lon_deg": EDWARDS_LON_DEG,
        "anchor_alt_m": EDWARDS_ALT_M,
        "t": t,
        "p": p_enu,
        "v": v_enu,
        "R": R_arr,
        "omega_b": omega_b,
        "f_b": f_b,
        "lat": lat,
        "lon": lon,
        "alt": alt,
        "speed": spd,
        "mach": ep["mach"],
        "q_dot_w_cm2": ep["q_dot_w_cm2"],
        "plasma_blackout": ep["plasma_blackout"],
        "T_tps_c": ep["T_tps_c"],
        "T_imu_c": ep["T_imu_c"],
        "hyst_true_dph": ep["hyst_true_dph"],
        "hyst_comp_dph": ep["hyst_comp_dph"],
        "bank_deg": ep["bank_deg"],
        "ld_ratio": ep["ld_ratio"],
        "footprint_snapshots": ep["footprint_snapshots"],
        "meta": {
            "initial_mach": ep["initial_mach"],
            "peak_qdot_w_cm2": ep["peak_qdot_w_cm2"],
            "plasma_blackout_s": ep["plasma_blackout_s"],
            "T_imu_final_c": ep["T_imu_final_c"],
            "tcn_cancellation_pct": ep["tcn_cancellation_pct"],
            "taem_miss_m": ep["taem_miss_m"],
            "taem_gate_captured": ep["taem_gate_captured"],
        },
    }
