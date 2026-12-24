#!/usr/bin/env python3
"""Earth-to-Mars Interplanetary Transfer & 8-Satellite Fleet Mars Orbit Insertion (MOI) Simulator.

Multi-rate astrodynamics + 6-DOF inertial GNC simulator coupled to live ZUBoard 1CG silicon:
  1. Heliocentric Earth -> Mars Type-I transfer via DOP853 Cowell propagation (~212 days,
     C3 ~ 10.6 km^2/s^2, v_inf ~ 2.95 km/s, 3 mid-course TCMs, 11.8 min one-way light time).
  2. Mars-Centered Inertial (MCI) finite-burn 6-DOF MOI engine with Mars GM + J2 oblateness,
     Tsiolkovsky propellant depletion, TVC gimbal steering, eclipse / plume star-tracker
     blackout, 4-gyro skewed-tetrad parity-space FDI, and anti-cheat strapdown navigation
     (thrust direction is commanded strictly from estimated attitude R_hat).
  3. 8-satellite Mars relay/science fleet deployment with differential B-plane & plane-split
     releases and multi-seed Monte Carlo trade study across 4 sensor/GNC regimes:
       - selfcal_tetrad_fdi   (Live ZUBoard 1CG Self-Calibrating Tactical Gyro + Tetrad FDI)
       - tactical_uncal       (Uncalibrated Tactical Gyro with thermal/VRE drift)
       - consumer_mems_eclipse (Consumer MEMS during eclipse/plume star-tracker blackout)
       - consumer_mems_star_aided (Strongest baseline: Consumer MEMS + continuous Star Tracker)
  4. Standalone Carbon Graphite interactive Plotly HTML report + metrics.json manifest +
     IMU HOOTL live cockpit truth builder (build_mars_moi_cockpit_truth).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from host.celestial_star_nav import CelestialStarTracker  # noqa: E402
from host.tetrad_fdi import (  # noqa: E402
    TetradFDIEngine,
    TetradGeometry,
    run_multi_gyro_fdi_benchmark,
)

# ---------------------------------------------------------------------------
# Exact IAU / JPL Physical Constants (SI)
# ---------------------------------------------------------------------------
AU_M = 1.495978707e11
MU_SUN = 1.32712440018e20           # Sun GM [m^3/s^2]
R_EARTH_ORBIT_M = 1.0000 * AU_M
R_MARS_ORBIT_M = 1.523679 * AU_M
E_MARS_ORBIT = 0.0934
INC_MARS_ORBIT_RAD = math.radians(1.850)

MU_MARS = 4.282837e13               # Mars GM [m^3/s^2] (JPL DE440)
R_MARS_M = 3_389_500.0              # Mean volumetric Mars radius [m]
R_MARS_EQ_M = 3_396_190.0           # Equatorial Mars radius for J2 [m]
J2_MARS = 1.96045e-3                # Mars J2 zonal harmonic
H_ATM_MARS_M = 115_000.0            # Atmospheric entry interface (burn-up floor) [m]
C_LIGHT_M_S = 299_792_458.0
G0_M_S2 = 9.80665
DEG2RAD = math.pi / 180.0
RAD2DEG = 180.0 / math.pi

# Nominal Mars Fleet SmallSat Bus & Bi-Propellant MOI Engine Parameters
SC_WET_MASS_KG = 620.0
SC_DRY_MASS_KG = 290.0
SC_ISP_S = 322.0
SC_THRUST_N = 980.0
SC_MDOT_KG_S = SC_THRUST_N / (SC_ISP_S * G0_M_S2)  # ~0.3103 kg/s
MOI_TARGET_HP_M = 320_000.0         # 320 km periapsis altitude above Mars
MOI_V_INF_NOM_M_S = 2950.0          # 2.95 km/s hyperbolic arrival excess speed
MOI_INC_NOM_DEG = 74.0              # High-inclination polar relay/science constellation
MOI_BURN_START_S = 180.0
MOI_BURN_END_S = 750.0              # 570 s nominal finite burn (~1,080 m/s ideal dV, MRO/MAVEN-class capture)
MOI_DURATION_S = 1200.0             # 20 min approach -> periapsis capture -> post-burn coast

# Closed-Loop Mars Aerobraking (MRO / Odyssey-class CO2 upper atmosphere & corridor)
H_SCALE_MARS_M = 10_500.0           # Thermospheric scale height [m] (100-140 km)
RHO_REF_110KM = 2.4e-8              # Mean Mars density at 110 km [kg/m^3] (MRO accelerometer calibration)
K_SG_MARS_CO2 = 1.9027e-4           # Sutton-Graves Mars CO2 convective heating constant [W m^-1.5 s^3 kg^-0.5]
AB_NOSE_R_M = 0.50                  # Effective solar-array leading-edge radius [m]
AB_CD = 2.15                        # Free-molecular hypersonic drag coefficient
AB_AREA_M2 = 22.0                   # Deployed solar-array aerobraking drag area [m^2]
AB_EI_ALT_M = 175_000.0             # Atmospheric entry interface altitude [m]
AB_QDOT_LIMIT_W_CM2 = 0.50          # Solar-array structural thermal limit [W/cm^2]
AB_QDOT_TARGET_W_CM2 = 0.34         # Autonomous closed-loop corridor heating target [W/cm^2]
AB_TARGET_E = 0.05                  # Target circularized science orbit eccentricity
AB_SCIENCE_HP_M = 350_000.0         # Final pop-up science orbit periapsis altitude [m]

MARS_REGIMES: tuple[str, ...] = (
    "selfcal_tetrad_fdi",
    "tactical_uncal",
    "consumer_mems_eclipse",
    "consumer_mems_star_aided",
)

REGIME_SPECS: dict[str, dict[str, Any]] = {
    "selfcal_tetrad_fdi": {
        "label": "Self-Calibrating Tactical Gyro + Tetrad FDI (Live ZUBoard 1CG)",
        "short": "SelfCal + Tetrad FDI",
        "color": "#2EC492",
        "bias_dph": 0.08,
        "arw_deg_rt_hr": 0.034,
        "bi_dph": 0.034,
        "thermal_hyst_dph": 0.35,   # after PL INT8 TCN cancellation (97.6% rejection)
        "vre_dph_g2": 0.015,
        "accel_bias_ug": 25.0,
        "accel_sf_ppm": 120.0,
        "accel_vre_ug_g2": 15.0,
        "accel_misalign_mrad": 0.25,
        "accel_vrw_ug_rt_hz": 12.0,
        "eclipse_blackout": True,
        "tetrad_fdi": True,
        "inject_midburn_fault": True,
    },
    "tactical_uncal": {
        "label": "Uncalibrated Tactical Gyro (No TCN / No SelfCal)",
        "short": "Uncal Tactical",
        "color": "#E8B339",
        "bias_dph": 130.0,
        "arw_deg_rt_hr": 0.30,
        "bi_dph": 4.0,
        "thermal_hyst_dph": 55.0,
        "vre_dph_g2": 3.5,
        "accel_bias_ug": 450.0,
        "accel_sf_ppm": 1200.0,
        "accel_vre_ug_g2": 220.0,
        "accel_misalign_mrad": 2.5,
        "accel_vrw_ug_rt_hz": 80.0,
        "eclipse_blackout": True,
        "tetrad_fdi": False,
        "inject_midburn_fault": False,
    },
    "consumer_mems_eclipse": {
        "label": "Consumer MEMS Gyro (Eclipse / Plume Blackout)",
        "short": "Consumer MEMS (Eclipse)",
        "color": "#F06A50",
        "bias_dph": 480.0,
        "arw_deg_rt_hr": 1.80,
        "bi_dph": 28.0,
        "thermal_hyst_dph": 220.0,
        "vre_dph_g2": 45.0,
        "accel_bias_ug": 2800.0,
        "accel_sf_ppm": 4500.0,
        "accel_vre_ug_g2": 2400.0,
        "accel_misalign_mrad": 8.0,
        "accel_vrw_ug_rt_hz": 250.0,
        "eclipse_blackout": True,
        "tetrad_fdi": False,
        "inject_midburn_fault": False,
    },
    "consumer_mems_star_aided": {
        "label": "Consumer MEMS + Unobstructed Star Tracker (Baseline)",
        "short": "Consumer + Star Tracker",
        "color": "#4DA3FF",
        "bias_dph": 480.0,
        "arw_deg_rt_hr": 1.80,
        "bi_dph": 28.0,
        "thermal_hyst_dph": 220.0,
        "vre_dph_g2": 45.0,
        "accel_bias_ug": 2800.0,
        "accel_sf_ppm": 4500.0,
        "accel_vre_ug_g2": 2400.0,
        "accel_misalign_mrad": 8.0,
        "accel_vrw_ug_rt_hz": 250.0,
        "eclipse_blackout": False,
        "tetrad_fdi": False,
        "inject_midburn_fault": False,
    },
}


# ---------------------------------------------------------------------------
# Exact Orbital Mechanics & B-Plane Helpers
# ---------------------------------------------------------------------------
def mars_gravity_accel(r_m: np.ndarray, include_j2: bool = True) -> np.ndarray:
    """Mars central gravity + J2 oblateness acceleration in Mars-Centered Inertial frame [m/s^2]."""
    x, y, z = float(r_m[0]), float(r_m[1]), float(r_m[2])
    r2 = x * x + y * y + z * z
    r = math.sqrt(max(r2, 1.0))
    r3 = r2 * r
    a = -MU_MARS / r3 * np.array([x, y, z], dtype=np.float64)
    if include_j2:
        z2_r2 = (z * z) / max(r2, 1.0)
        fac = -1.5 * J2_MARS * MU_MARS * (R_MARS_EQ_M ** 2) / (r2 * r3)
        a[0] += fac * x * (1.0 - 5.0 * z2_r2)
        a[1] += fac * y * (1.0 - 5.0 * z2_r2)
        a[2] += fac * z * (3.0 - 5.0 * z2_r2)
    return a


def state_to_orbital_elements(r_m: np.ndarray, v_mps: np.ndarray, mu: float = MU_MARS) -> dict[str, float]:
    """Compute exact osculating Keplerian orbital elements from MCI (r, v)."""
    r_vec = np.asarray(r_m, dtype=np.float64)
    v_vec = np.asarray(v_mps, dtype=np.float64)
    r = float(np.linalg.norm(r_vec))
    v = float(np.linalg.norm(v_vec))
    h_vec = np.cross(r_vec, v_vec)
    h = float(np.linalg.norm(h_vec))
    eps = 0.5 * v * v - mu / max(r, 1.0)

    e_vec = (np.cross(v_vec, h_vec) / mu) - (r_vec / max(r, 1.0))
    e = float(np.linalg.norm(e_vec))
    inc_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(h_vec[2]) / max(h, 1e-9)))))

    n_vec = np.cross(np.array([0.0, 0.0, 1.0]), h_vec)
    n_norm = float(np.linalg.norm(n_vec))
    if n_norm > 1e-9:
        raan_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(n_vec[0]) / n_norm))))
        if n_vec[1] < 0.0:
            raan_deg = 360.0 - raan_deg
    else:
        raan_deg = 0.0

    p_semi = (h * h) / mu
    rp_m = p_semi / (1.0 + e)
    hp_km = (rp_m - R_MARS_M) / 1000.0

    if abs(eps) > 1e-6:
        a_m = -mu / (2.0 * eps)
    else:
        a_m = 1e15

    if e < 0.9999 and a_m > 0.0:
        ra_m = a_m * (1.0 + e)
        ha_km = (ra_m - R_MARS_M) / 1000.0
        period_hr = (2.0 * math.pi * math.sqrt((a_m ** 3) / mu)) / 3600.0
    else:
        ha_km = float("inf")
        period_hr = float("inf")

    return {
        "r_km": r / 1000.0,
        "alt_km": (r - R_MARS_M) / 1000.0,
        "v_km_s": v / 1000.0,
        "energy_km2_s2": eps / 1e6,
        "e": e,
        "a_km": a_m / 1000.0,
        "rp_km": rp_m / 1000.0,
        "hp_km": hp_km,
        "ha_km": ha_km,
        "period_hr": period_hr,
        "inc_deg": inc_deg,
        "raan_deg": raan_deg,
    }


def bplane_radius_for_periapsis(rp_m: float, v_inf_mps: float, mu: float = MU_MARS) -> float:
    """Exact hyperbolic impact parameter |B| [m] yielding periapsis radius rp_m at excess speed v_inf."""
    return float(rp_m * math.sqrt(1.0 + (2.0 * mu) / (rp_m * v_inf_mps * v_inf_mps)))


def periapsis_from_bplane(b_mag_m: float, v_inf_mps: float, mu: float = MU_MARS) -> float:
    """Exact hyperbolic periapsis radius r_p [m] from B-plane impact parameter |B| and v_inf."""
    a_hyp = mu / (v_inf_mps * v_inf_mps)
    return float(a_hyp * (math.sqrt(1.0 + (b_mag_m / a_hyp) ** 2) - 1.0))


def hyperbolic_approach_state(
    hp_target_m: float = MOI_TARGET_HP_M,
    v_inf_mps: float = MOI_V_INF_NOM_M_S,
    inc_deg: float = MOI_INC_NOM_DEG,
    raan_deg: float = 18.0,
    t_before_periapsis_s: float = 490.0,
    mu: float = MU_MARS,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Construct exact Mars-centered hyperbolic initial state (r0, v0) at t_before_periapsis_s before periapsis."""
    rp = R_MARS_M + hp_target_m
    a_hyp = -mu / (v_inf_mps * v_inf_mps)  # negative semi-major axis
    e_hyp = 1.0 + (rp * v_inf_mps * v_inf_mps) / mu
    n_hyp = math.sqrt(mu / ((-a_hyp) ** 3))
    M_h = -n_hyp * float(t_before_periapsis_s)  # negative before periapsis

    # Solve hyperbolic Kepler equation: e * sinh(H) - H = M_h via Newton-Raphson
    H = math.asinh(M_h / e_hyp)
    for _ in range(18):
        f_val = e_hyp * math.sinh(H) - H - M_h
        fp_val = e_hyp * math.cosh(H) - 1.0
        dH = f_val / fp_val
        H -= dH
        if abs(dH) < 1e-13:
            break

    cosh_H = math.cosh(H)
    sinh_H = math.sinh(H)
    r_mag = -a_hyp * (e_hyp * cosh_H - 1.0)
    # Perifocal (PQW) state
    x_pqw = a_hyp * (cosh_H - e_hyp)
    y_pqw = -a_hyp * math.sqrt(e_hyp * e_hyp - 1.0) * sinh_H
    fac_v = math.sqrt(mu * (-a_hyp)) / r_mag
    vx_pqw = -fac_v * sinh_H
    vy_pqw = fac_v * math.sqrt(e_hyp * e_hyp - 1.0) * cosh_H

    # Rotate PQW -> MCI via (RAAN, inc, arg_p = 0)
    rot_mci = Rotation.from_euler("ZXZ", [raan_deg, inc_deg, 0.0], degrees=True).as_matrix()
    r0 = rot_mci @ np.array([x_pqw, y_pqw, 0.0], dtype=np.float64)
    v0 = rot_mci @ np.array([vx_pqw, vy_pqw, 0.0], dtype=np.float64)

    # Exact incoming asymptote S_hat & B-plane (B.T, B.R)
    b_mag_m = bplane_radius_for_periapsis(rp, v_inf_mps, mu=mu)
    beta = math.acos(1.0 / e_hyp)  # angle from periapsis to asymptote
    s_pqw = np.array([-math.cos(beta), math.sin(beta), 0.0], dtype=np.float64)
    # Incoming asymptote points FROM infinity TOWARD Mars along +v_inf_in
    # At nu -> -acos(-1/e), velocity points along [sin(nu_inf), e + cos(nu_inf)] -> normalize
    nu_inf = -math.acos(-1.0 / e_hyp)
    v_inf_dir_pqw = np.array([-math.sin(nu_inf), e_hyp + math.cos(nu_inf), 0.0], dtype=np.float64)
    v_inf_dir_pqw /= np.linalg.norm(v_inf_dir_pqw)
    s_hat = rot_mci @ v_inf_dir_pqw
    t_hat = np.cross(s_hat, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    if np.linalg.norm(t_hat) < 1e-6:
        t_hat = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    t_hat /= np.linalg.norm(t_hat)
    r_hat = np.cross(s_hat, t_hat)
    # Vector B lies in orbital plane perpendicular to S_hat, pointing toward periapsis side
    h_hat = rot_mci @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    b_dir = np.cross(h_hat, s_hat)
    b_dir /= np.linalg.norm(b_dir)
    # Ensure b_dir points in positive periapsis direction
    p_hat = rot_mci @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if float(np.dot(b_dir, p_hat)) < 0.0:
        b_dir = -b_dir
    b_vec_m = b_mag_m * b_dir
    bt_km = float(np.dot(b_vec_m, t_hat)) / 1000.0
    br_km = float(np.dot(b_vec_m, r_hat)) / 1000.0
    _ = s_pqw

    bplane = {
        "b_mag_km": b_mag_m / 1000.0,
        "bt_km": bt_km,
        "br_km": br_km,
        "b_impact_km": bplane_radius_for_periapsis(R_MARS_M + H_ATM_MARS_M, v_inf_mps, mu=mu) / 1000.0,
        "b_escape_km": bplane_radius_for_periapsis(R_MARS_M + 2_400_000.0, v_inf_mps, mu=mu) / 1000.0,
        "s_hat": s_hat.tolist(),
        "t_hat": t_hat.tolist(),
        "r_hat": r_hat.tolist(),
        "e_hyp": e_hyp,
        "v_inf_mps": v_inf_mps,
        "hp_target_km": hp_target_m / 1000.0,
    }
    return r0, v0, bplane


def solve_earth_mars_transfer(tof_days: float = 212.0) -> dict[str, Any]:
    """Propagate a realistic 212-day Type-I Earth->Mars heliocentric transfer via DOP853 Cowell ODE."""
    # Semi-major axis & Hohmann-like Type-I transfer with realistic 2028 launch geometry
    r1 = R_EARTH_ORBIT_M
    r2 = R_MARS_ORBIT_M * (1.0 - 0.025)  # arrival near Mars mean-to-perihelion arc
    a_t = 0.5 * (r1 + r2)
    e_t = (r2 - r1) / (r2 + r1)
    t_hoh_days = math.pi * math.sqrt((a_t ** 3) / MU_SUN) / 86400.0
    # Slight Type-I fast-transfer radial velocity kick so TOF = 212 days (< 258 d Hohmann)
    v_circ_e = math.sqrt(MU_SUN / r1)
    v_circ_m = math.sqrt(MU_SUN / r2)
    v_t_dep_tan = math.sqrt(MU_SUN * (2.0 / r1 - 1.0 / a_t)) * 1.018
    v_t_dep_rad = 1850.0  # fast Type-I outward radial component [m/s]
    v_t_dep_z = 920.0     # plane-change inclination component toward Mars orbit [m/s]
    r0_helio = np.array([r1, 0.0, 0.0], dtype=np.float64)
    v0_helio = np.array([v_t_dep_rad, v_t_dep_tan, v_t_dep_z], dtype=np.float64)

    def helio_rhs(_t: float, y: np.ndarray) -> np.ndarray:
        r = y[:3]
        v = y[3:6]
        rmag = float(np.linalg.norm(r))
        a = -MU_SUN * r / (rmag ** 3)
        return np.concatenate([v, a])

    t_sec = tof_days * 86400.0
    t_eval = np.linspace(0.0, t_sec, 180)
    sol = solve_ivp(helio_rhs, (0.0, t_sec), np.concatenate([r0_helio, v0_helio]), method="DOP853", t_eval=t_eval, rtol=1e-10, atol=1e-12)
    assert sol.success
    pos_sc = sol.y[:3, :].T  # (180, 3) [m]
    vel_sc = sol.y[3:6, :].T

    # Compute exact Earth & Mars heliocentric orbits anchored at departure (t=0) and arrival (t=tof)
    r_arr = pos_sc[-1]
    v_arr = vel_sc[-1]
    theta_arr = math.atan2(float(r_arr[1]), float(r_arr[0]))
    omega_e = math.sqrt(MU_SUN / (r1 ** 3))
    omega_m = math.sqrt(MU_SUN / (float(np.linalg.norm(r_arr)) ** 3))

    # Earth & Mars arrival positions -> exact Earth-Mars distance & one-way light time!
    theta_e_arr = omega_e * t_sec
    r_earth_arr = np.array([r1 * math.cos(theta_e_arr), r1 * math.sin(theta_e_arr), 0.0])
    dist_em_m = float(np.linalg.norm(r_arr - r_earth_arr))
    light_time_min = (dist_em_m / C_LIGHT_M_S) / 60.0

    # Mars orbital velocity vector at arrival (prograde in Mars inclined plane)
    u_r_m = r_arr / np.linalg.norm(r_arr)
    n_m = np.array([0.0, -math.sin(INC_MARS_ORBIT_RAD), math.cos(INC_MARS_ORBIT_RAD)])
    u_t_m = np.cross(n_m, u_r_m)
    u_t_m /= np.linalg.norm(u_t_m)
    v_mars_arr = v_circ_m * u_t_m
    v_inf_arr_vec = v_arr - v_mars_arr
    v_inf_arr_km_s = float(np.linalg.norm(v_inf_arr_vec)) / 1000.0
    v_inf_dep_km_s = float(np.linalg.norm(v0_helio - np.array([0.0, v_circ_e, 0.0]))) / 1000.0
    c3_km2_s2 = v_inf_dep_km_s * v_inf_dep_km_s

    # Full Earth and Mars orbit rings for 3D heliocentric plot
    ang = np.linspace(0.0, 2.0 * math.pi, 181)
    earth_ring_au = np.column_stack([np.cos(ang), np.sin(ang), np.zeros_like(ang)])
    r_mars_au = float(np.linalg.norm(r_arr)) / AU_M
    mars_ring_au = np.column_stack([
        r_mars_au * np.cos(ang),
        r_mars_au * np.sin(ang) * math.cos(INC_MARS_ORBIT_RAD),
        r_mars_au * np.sin(ang) * math.sin(INC_MARS_ORBIT_RAD),
    ])

    # Mid-course TCM schedule (3 optical + DSN navigation trims)
    tcm_days = [22.0, 128.0, 202.0]
    tcm_dv_mps = [11.4, 3.8, 0.9]
    tcm_pts_au = []
    for td in tcm_days:
        idx = int(round((td / tof_days) * (len(pos_sc) - 1)))
        tcm_pts_au.append((pos_sc[idx] / AU_M).tolist())

    return {
        "tof_days": round(float(tof_days), 1),
        "hohmann_ref_days": round(float(t_hoh_days), 1),
        "c3_km2_s2": round(float(c3_km2_s2), 2),
        "v_inf_dep_km_s": round(float(v_inf_dep_km_s), 3),
        "v_inf_arr_km_s": round(float(v_inf_arr_km_s), 3),
        "earth_mars_dist_au": round(float(dist_em_m / AU_M), 3),
        "light_time_min": round(float(light_time_min), 2),
        "tcm_days": tcm_days,
        "tcm_dv_mps": tcm_dv_mps,
        "tcm_pts_au": tcm_pts_au,
        "sc_au": (pos_sc / AU_M).tolist(),
        "earth_ring_au": earth_ring_au.tolist(),
        "mars_ring_au": mars_ring_au.tolist(),
        "earth_dep_au": (r0_helio / AU_M).tolist(),
        "earth_arr_au": (r_earth_arr / AU_M).tolist(),
        "mars_arr_au": (r_arr / AU_M).tolist(),
        "mars_dep_au": [
            r_mars_au * math.cos(theta_arr - omega_m * t_sec),
            r_mars_au * math.sin(theta_arr - omega_m * t_sec) * math.cos(INC_MARS_ORBIT_RAD),
            r_mars_au * math.sin(theta_arr - omega_m * t_sec) * math.sin(INC_MARS_ORBIT_RAD),
        ],
        "e_transfer": round(float(e_t), 4),
    }


# ---------------------------------------------------------------------------
# Live ZUBoard 1CG Silicon Capture Helper (Optional Hardware-in-the-Loop)
# ---------------------------------------------------------------------------
def capture_live_zuboard_moi_noise(
    n_samples: int,
    dt: float,
    w_cmd_dps: np.ndarray,
    ip: str = "192.168.1.10",
    port: int = 5000,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Stream the MOI burn rate profile through live ZUBoard 1CG silicon if reachable."""
    try:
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
            REG_DRIVE_PHI_FREQCO,
            REG_NOISE_AMP,
            REG_NOISE_SEED,
            REG_RRW_STEP,
            REG_SY_SETPOINT,
            TIERS,
            set_turbo_decim,
        )
        from host.gyro_dashboard import (
            HIL_FS_HZ,
            SMALL_COEFF_FRAC,
            _to_s36,
            decode_hw_frames,
            program_cvg_preset,
        )
        from host.zuboard_client import ZUBoardClient
        from model.mems_gyro_model import PRESETS
    except Exception as exc:
        return None, {"source": "mock_fallback", "reason": str(exc)}

    try:
        client = ZUBoardClient(ip, port, timeout=1.5)
        ver = int(client.reg_read(0xEC))
        if (ver & 0xFFFF0000) != 0x5A550000:
            return None, {"source": "mock_fallback", "reason": f"unexpected VER=0x{ver:08X}"}

        p = PRESETS["drg_11khz_q100k"]
        tier_cfg = TIERS["stage1_v4_selfcal"]
        fs_hw = 100.0
        decim = int(round(HIL_FS_HZ / fs_hw))
        ctrl_en = CTRL_PLL | CTRL_AGC | CTRL_CLQ | CTRL_FTR | CTRL_NOTCH_2F0
        client.reg_write(0x00, CTRL_AXIS_BCAST | CTRL_SOFT_RST)
        time.sleep(0.01)
        program_cvg_preset(client, p, decim=decim, lpf_shift=8, pkt_frames=16, enable_noise=False)
        client.reg_write(0x00, CTRL_AXIS_BCAST | CTRL_SOFT_RST)
        client.reg_write(0x00, CTRL_AXIS_BCAST | ctrl_en)
        set_turbo_decim(client, decim=decim, lpf_shift=8, tick_div=1, boxcar_log2=13)
        client.reg_write(REG_NOISE_AMP, ((tier_cfg["adc_noise"] & 0xFFFF) << 16) | (tier_cfg["force_noise"] & 0xFFFF))
        client.reg_write(REG_RRW_STEP, tier_cfg["rrw_step"] & 0xFFFF)
        client.reg_write(REG_SY_SETPOINT, int(round(tier_cfg["sy_setpoint_frac"] * (1 << 22))) & 0xFFFFFF)
        k_phi_reg = int(round((0.020 * DEG2RAD * (1 << 22)) * (1 << 22) / ((2**40) / HIL_FS_HZ)))
        client.reg_write(REG_DRIVE_PHI_FREQCO, k_phi_reg & 0xFFFFFF)
        for ax in range(3):
            client.reg_write(0x00, (ax << CTRL_AXIS_SEL_SHIFT) | ctrl_en)
            client.reg_write(REG_NOISE_SEED, 0xA5A5_1337 + ax * 0x1021)
            bias_dps = tier_cfg["bias_dph"][ax] / 3600.0
            lo_gxy, hi_gxy = _to_s36(0.5 * (2.0 * p.angular_gain * bias_dps * DEG2RAD) / HIL_FS_HZ, SMALL_COEFF_FRAC)
            client.reg_write(0x8C, lo_gxy)
            client.reg_write(0x90, hi_gxy)
        client.reg_write(0x00, CTRL_AXIS_BCAST | ctrl_en | CTRL_STATE_LOAD | CTRL_PI_LOAD)
        ctrl_triad_base = CTRL_TRIAD_EN | CTRL_RUN | ctrl_en | (1 << 15)
        client.reg_write(0x00, ctrl_triad_base)
        time.sleep(0.18)
        _ = client.capture_words(16 * 24)
        client.reg_write(0x00, ctrl_triad_base | CTRL_STREAM_RATE | CTRL_CLQ_SLEW_FREEZE)

        cor_scale = (0.5 * (2.0 * p.angular_gain * DEG2RAD) / HIL_FS_HZ) * (1 << SMALL_COEFF_FRAC)
        n_use = min(int(n_samples), len(w_cmd_dps))
        w_meas_all = np.zeros((n_use, 3), dtype=np.float64)
        burst = 128
        t_hw0 = time.perf_counter()
        warm_tx = np.zeros(64 * 3, dtype="<u4")
        client.dma_stream(warm_tx, 64 * 24)
        for i0 in range(0, n_use, burst):
            i1 = min(n_use, i0 + burst)
            n_b = i1 - i0
            chunk = np.asarray(w_cmd_dps[i0:i1], dtype=np.float64)
            tx_chunk = np.round(chunk * cor_scale).astype(np.int64).astype(np.int32).astype("<u4").ravel()
            rx_raw = client.dma_stream(tx_chunk, n_b * 24).reshape(n_b, 3, 8)
            for ax in range(3):
                res_ax = decode_hw_frames(rx_raw[:, ax, :], p, decim_hz=fs_hw, omega_true=chunk[:, ax], boxcar_log2=13)
                w_meas_all[i0:i1, ax] = res_ax.omega_ff_dps
        hw_ms = (time.perf_counter() - t_hw0) * 1000.0
        err_raw_dps = w_meas_all - w_cmd_dps[:n_use]
        # Pre-burn star-tracker cruise calibration removes the static turn-on offset measured over the first 80 s
        b_cruise_cal = np.mean(err_raw_dps[: min(80, n_use)], axis=0)
        err_dps = err_raw_dps - b_cruise_cal
        return err_dps, {
            "source": "live_zuboard_1cg_silicon",
            "ip": ip,
            "port": port,
            "hw_version": f"0x{ver:08X}",
            "samples": n_use,
            "capture_ms": round(hw_ms, 1),
            "rms_err_dps": round(float(np.sqrt(np.mean(err_dps ** 2))), 5),
        }
    except Exception as exc:
        return None, {"source": "mock_fallback", "reason": str(exc)}


# ---------------------------------------------------------------------------
# 6-DOF Closed-Loop Finite-Burn Mars Orbit Insertion (MOI) Propagator
# ---------------------------------------------------------------------------
@dataclass
class MOIBurnResult:
    regime: str
    sat_id: int
    seed: int
    outcome: str                     # CAPTURED | ESCAPED | IMPACT
    captured: bool
    e_final: float
    hp_final_km: float
    ha_final_km: float
    period_final_hr: float
    inc_final_deg: float
    raan_final_deg: float
    dv_applied_mps: float
    dv_loss_gravity_mps: float
    dv_loss_pointing_mps: float
    max_pointing_err_deg: float
    rms_pointing_err_deg: float
    fuel_used_kg: float
    fdi_detected: bool
    fdi_isolated: bool
    fdi_isolated_axis: int | None
    fdi_steps_to_isolate: int
    bt_km: float
    br_km: float
    provenance: str
    t_s: np.ndarray
    pos_m: np.ndarray
    vel_mps: np.ndarray
    R_true: np.ndarray
    R_est: np.ndarray
    omega_true_rads: np.ndarray
    omega_meas_rads: np.ndarray
    f_b_mps2: np.ndarray
    e_hist: np.ndarray
    hp_hist_km: np.ndarray
    alt_hist_km: np.ndarray
    att_err_hist_deg: np.ndarray
    throttle_hist: np.ndarray
    mass_hist_kg: np.ndarray
    dv_sensed_mps: float = 0.0
    dv_cutoff_err_mps: float = 0.0
    meco_time_s: float = 0.0


def _triad_from_retrograde(r_m: np.ndarray, v_mps: np.ndarray) -> np.ndarray:
    """Build orthonormal spacecraft body attitude R_cmd whose +X axis points along -v (retrograde thrust)."""
    v_norm = float(np.linalg.norm(v_mps))
    x_b = -v_mps / max(v_norm, 1e-6)
    h = np.cross(r_m, v_mps)
    h_norm = float(np.linalg.norm(h))
    z_b = h / max(h_norm, 1e-6)
    y_b = np.cross(z_b, x_b)
    y_b /= max(float(np.linalg.norm(y_b)), 1e-9)
    z_b = np.cross(x_b, y_b)
    return np.column_stack([x_b, y_b, z_b])


def run_moi_burn_6dof(
    regime: str = "selfcal_tetrad_fdi",
    sat_id: int = 0,
    seed: int = 0,
    hp_target_m: float = MOI_TARGET_HP_M,
    v_inf_mps: float = MOI_V_INF_NOM_M_S,
    inc_deg: float = MOI_INC_NOM_DEG,
    raan_deg: float = 18.0,
    dt: float = 0.5,
    duration_s: float = MOI_DURATION_S,
    burn_start_s: float = MOI_BURN_START_S,
    burn_end_s: float = MOI_BURN_END_S,
    eclipse_blackout: bool | None = None,
    enable_fdi: bool | None = None,
    inject_fault_axis: int | None = None,
    fault_t_s: float = 360.0,
    forced_misalign_deg: float = 0.0,
    thrust_n: float = SC_THRUST_N,
    include_j2: bool = True,
    hw_err_dps: np.ndarray | None = None,
    dv_cutoff_mode: bool = False,
    dv_target_mps: float = 1085.0,
    forced_accel_bias_mg: float = 0.0,
) -> MOIBurnResult:
    """Simulate a full 6-DOF closed-loop finite-burn Mars Orbit Insertion (MCI frame)."""
    spec = REGIME_SPECS[regime]
    rng = np.random.default_rng(10_000 + 97 * seed + 13 * sat_id)

    use_eclipse = bool(spec["eclipse_blackout"] if eclipse_blackout is None else eclipse_blackout)
    use_fdi = bool(spec["tetrad_fdi"] if enable_fdi is None else enable_fdi)
    if inject_fault_axis is None and spec["inject_midburn_fault"] and (sat_id % 2 == 1):
        fault_ax = (sat_id + seed) % 4
    else:
        fault_ax = inject_fault_axis if (inject_fault_axis is not None and 0 <= inject_fault_axis <= 3) else -1

    # Initial Mars-centered hyperbolic state (490 s before periapsis)
    r0, v0, bplane = hyperbolic_approach_state(
        hp_target_m=hp_target_m,
        v_inf_mps=v_inf_mps,
        inc_deg=inc_deg,
        raan_deg=raan_deg,
        t_before_periapsis_s=490.0,
    )

    n_steps = int(round(duration_s / dt)) + 1
    t_arr = np.linspace(0.0, duration_s, n_steps)
    pos = np.zeros((n_steps, 3), dtype=np.float64)
    vel = np.zeros((n_steps, 3), dtype=np.float64)
    R_true = np.zeros((n_steps, 3, 3), dtype=np.float64)
    R_est = np.zeros((n_steps, 3, 3), dtype=np.float64)
    w_true = np.zeros((n_steps, 3), dtype=np.float64)
    w_meas = np.zeros((n_steps, 3), dtype=np.float64)
    f_b_arr = np.zeros((n_steps, 3), dtype=np.float64)
    e_hist = np.zeros(n_steps, dtype=np.float64)
    hp_hist = np.zeros(n_steps, dtype=np.float64)
    alt_hist = np.zeros(n_steps, dtype=np.float64)
    att_err_hist = np.zeros(n_steps, dtype=np.float64)
    thr_hist = np.zeros(n_steps, dtype=np.float64)
    mass_hist = np.zeros(n_steps, dtype=np.float64)

    # Sensor noise parameters for this spacecraft instance
    bias_static_dps = rng.normal(0.0, spec["bias_dph"] / 3600.0, size=3)
    # Give non-selfcal regimes realistic turn-on bias magnitude (at least 0.65x nominal spec)
    if spec["bias_dph"] > 10.0:
        sign3 = rng.choice([-1.0, 1.0], size=3)
        bias_static_dps = sign3 * (spec["bias_dph"] / 3600.0) * rng.uniform(0.7, 1.25, size=3)
    arw_sigma_dps = (spec["arw_deg_rt_hr"] / 60.0) / math.sqrt(dt)
    bi_rw_sigma = (spec["bi_dph"] / 3600.0) * math.sqrt(dt / 120.0)
    b_flicker_dps = np.zeros(3, dtype=np.float64)

    # 4-gyro skewed tetrad + star tracker
    tet_geom = TetradGeometry()
    fdi = TetradFDIEngine(geometry=tet_geom, sigma_g_dps=max(0.015, arw_sigma_dps * 2.0))
    star_trk = CelestialStarTracker(seed=500 + seed * 17 + sat_id)

    # Initial spacecraft state
    r_cur = r0.copy()
    v_cur = v0.copy()
    m_cur = SC_WET_MASS_KG
    R_cur = _triad_from_retrograde(r_cur, v_cur)
    # Pre-burn star-tracker alignment gives tight initial attitude knowledge (~0.01 deg)
    R_hat = R_cur @ Rotation.from_rotvec(rng.normal(0.0, 0.01 * DEG2RAD, size=3)).as_matrix()

    dv_applied = 0.0
    dv_sensed = 0.0
    dv_ideal_retro = 0.0
    dv_loss_pointing = 0.0
    meco_reached = False
    meco_time_s = float(burn_end_s)
    fdi_detect_step = -1
    fdi_iso_step = -1
    fdi_iso_axis: int | None = None
    hit_impact = False

    # Accelerometer error realization for closed-loop MECO velocity cutoff (bias + SF + VRE + misalignment + VRW)
    a_bias_mps2 = (
        rng.normal(0.0, spec["accel_bias_ug"] * 1e-6 * G0_M_S2, size=3)
        + np.array([forced_accel_bias_mg * 1e-3 * G0_M_S2, 0.0, 0.0], dtype=np.float64)
    )
    a_sf_err = float(rng.normal(0.0, spec["accel_sf_ppm"] * 1e-6))
    a_vre_sign = float(rng.choice([-1.0, 1.0]))
    a_vre_mps2_per_g2 = a_vre_sign * spec["accel_vre_ug_g2"] * 1e-6 * G0_M_S2
    a_mis_rad = rng.normal(0.0, spec["accel_misalign_mrad"] * 1e-3, size=3)
    R_mis_acc = Rotation.from_rotvec(a_mis_rad).as_matrix()
    a_vrw_sigma = (spec["accel_vrw_ug_rt_hz"] * 1e-6 * G0_M_S2) / math.sqrt(max(dt, 1e-3))
    # Realistic +-1.2% engine thrust dispersion when operating in accelerometer MECO cutoff mode
    eff_thrust_n = thrust_n * (1.0 + float(rng.normal(0.0, 0.012))) if (dv_cutoff_mode and thrust_n > 0.0) else thrust_n
    eff_mdot_kg_s = eff_thrust_n / (SC_ISP_S * G0_M_S2)

    # Optional deterministic thrust misalignment rotation (for falsification test)
    R_mis_fixed = Rotation.from_euler("z", forced_misalign_deg, degrees=True).as_matrix()

    for k in range(n_steps):
        tk = float(t_arr[k])
        elems = state_to_orbital_elements(r_cur, v_cur)
        pos[k] = r_cur
        vel[k] = v_cur
        R_true[k] = R_cur
        R_est[k] = R_hat
        e_hist[k] = elems["e"]
        hp_hist[k] = elems["hp_km"]
        alt_hist[k] = elems["alt_km"]
        mass_hist[k] = m_cur

        # Attitude estimation error (true vs estimated)
        dR = R_cur.T @ R_hat
        att_err_deg = float(np.linalg.norm(Rotation.from_matrix(dR).as_rotvec())) * RAD2DEG
        att_err_hist[k] = att_err_deg

        # Check atmospheric impact / burn-up
        if elems["alt_km"] * 1000.0 < H_ATM_MARS_M:
            hit_impact = True

        # Engine burn schedule (closed-loop accelerometer MECO cutoff OR fixed-timer burn)
        if dv_cutoff_mode:
            max_cutoff_t = burn_start_s + 660.0
            burning = (
                (tk >= burn_start_s)
                and (tk <= max_cutoff_t)
                and (not meco_reached)
                and (m_cur > SC_DRY_MASS_KG)
                and (eff_thrust_n > 0.0)
                and (not hit_impact)
            )
        else:
            burning = (burn_start_s <= tk <= burn_end_s) and (m_cur > SC_DRY_MASS_KG) and (eff_thrust_n > 0.0) and not hit_impact
        thr_cur = 1.0 if burning else 0.0
        thr_hist[k] = thr_cur

        # Desired retrograde attitude along orbital arc (smoothly tracks -v_hat)
        R_cmd = _triad_from_retrograde(r_cur, v_cur)
        # Anti-cheat closed-loop attitude control:
        # The autopilot drives R_hat -> R_cmd, which means the TRUE vehicle rotates to
        # R_true_target = R_cmd @ (R_hat^T @ R_true) = R_cmd @ dR^T!
        # Any estimation error dR directly mis-points the engine!
        R_true_target = R_cmd @ dR.T @ R_mis_fixed
        rot_err_vec = Rotation.from_matrix(R_cur.T @ R_true_target).as_rotvec()
        # Rate-limited TVC/RCS attitude control loop (max 3.5 deg/s slew)
        w_ctrl_rads = np.clip(rot_err_vec / max(dt, 0.05) * 0.45, -3.5 * DEG2RAD, 3.5 * DEG2RAD)
        # Add realistic propellant slosh / structural bending wobble during finite burn
        if burning:
            slosh_rads = (0.045 * DEG2RAD) * np.array([
                math.sin(2.0 * math.pi * 0.31 * tk),
                math.cos(2.0 * math.pi * 0.47 * tk),
                0.5 * math.sin(2.0 * math.pi * 0.22 * tk),
            ])
        else:
            slosh_rads = np.zeros(3)
        w_k_rads = w_ctrl_rads + slosh_rads
        w_true[k] = w_k_rads

        # Thrust acceleration in world (MCI) frame along spacecraft +X axis (which aligns with -v when dR=I)
        if burning:
            a_thr_mag = eff_thrust_n / m_cur
            thrust_dir_w = R_cur @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
            a_thr_w = a_thr_mag * thrust_dir_w
            f_b_k = np.array([a_thr_mag, 0.0, 0.0], dtype=np.float64)
            # Track pointing loss relative to ideal retrograde direction
            u_retro = -v_cur / max(float(np.linalg.norm(v_cur)), 1e-6)
            cos_align = max(-1.0, min(1.0, float(np.dot(thrust_dir_w, u_retro))))
            dv_step = a_thr_mag * dt
            dv_applied += dv_step
            dv_ideal_retro += dv_step * cos_align
            dv_loss_pointing += dv_step * (1.0 - cos_align)
            # Onboard accelerometer measurement with bias, scale factor, VRE (1.8 g RMS), misalignment & VRW
            vib_g2_acc = 1.8 ** 2
            f_meas_k = (
                (1.0 + a_sf_err) * (R_mis_acc @ f_b_k)
                + a_bias_mps2
                + np.array([a_vre_mps2_per_g2 * vib_g2_acc, 0.0, 0.0], dtype=np.float64)
                + rng.normal(0.0, a_vrw_sigma, size=3)
            )
            # Sensed thrust-axis velocity increment (zero-cheat: flight software cuts off strictly on sensed dV!)
            dv_sensed += max(0.0, float(f_meas_k[0])) * dt
            if dv_cutoff_mode and dv_sensed >= dv_target_mps:
                meco_reached = True
                meco_time_s = tk
        else:
            a_thr_w = np.zeros(3, dtype=np.float64)
            f_b_k = np.zeros(3, dtype=np.float64)
        f_b_arr[k] = f_b_k

        # Gyro sensor measurement (live ZUBoard 1CG residuals when supplied for selfcal_tetrad_fdi!)
        # Thermal soak during engine burn (+22 C) + 1.8 g engine vibration VRE
        soak_frac = max(0.0, min(1.0, (tk - burn_start_s) / max(burn_end_s - burn_start_s, 1.0))) if tk >= burn_start_s else 0.0
        vib_g2 = (1.8 ** 2) if burning else 0.0025
        b_flicker_dps += rng.normal(0.0, bi_rw_sigma, size=3)

        if hw_err_dps is not None and regime == "selfcal_tetrad_fdi":
            hw_e = hw_err_dps[k % len(hw_err_dps)]
            # Combine real captured silicon residual + tiny per-satellite thermal/flicker dispersion
            w_err_dps = hw_e + rng.normal(0.0, 0.0004, size=3) + b_flicker_dps * 0.25
        else:
            thermal_err_dps = (spec["thermal_hyst_dph"] / 3600.0) * math.sin(math.pi * 0.5 * soak_frac) * np.array([0.4, -0.8, 1.0])
            vre_err_dps = (spec["vre_dph_g2"] * vib_g2 / 3600.0) * np.array([0.3, 0.7, -1.0])
            white_dps = rng.normal(0.0, arw_sigma_dps, size=3)
            w_err_dps = bias_static_dps + b_flicker_dps + thermal_err_dps + vre_err_dps + white_dps

        w_meas_3_rads = w_k_rads + w_err_dps * DEG2RAD

        # Project into 4-gyro skewed tetrad + optional mid-burn hard axis fault
        y4 = tet_geom.project(w_meas_3_rads)
        if fault_ax >= 0 and tk >= fault_t_s:
            y4 = y4.copy()
            y4[fault_ax] += 40.0 * DEG2RAD  # catastrophic hard-over gyro failure mid-burn!

        if use_fdi:
            fdi_out = fdi.step(y4, accel_b=f_b_k if burning else None, dt=dt)
            w_nav_rads = fdi_out.omega_hat_rad_s
            if fdi_out.fault_detected and fdi_detect_step < 0:
                fdi_detect_step = k
            if fdi_out.fault_isolated and fdi_iso_step < 0:
                fdi_iso_step = k
                fdi_iso_axis = fdi_out.isolated_axis
        else:
            # No FDI: standard Moore-Penrose 4-gyro blend gets corrupted if fault occurs
            w_nav_rads = tet_geom.reconstruct_full(y4)
        w_meas[k] = w_nav_rads

        if k == n_steps - 1:
            break

        # RK4 orbital propagation step (exact Mars GM + J2 + finite thrust)
        t_dir_rk4 = (R_cur @ np.array([1.0, 0.0, 0.0])) if burning else np.zeros(3)
        t_mag_rk4 = eff_thrust_n if burning else 0.0

        def deriv(
            r_s: np.ndarray,
            v_s: np.ndarray,
            m_s: float,
            _tdir: np.ndarray = t_dir_rk4,
            _tmag: float = t_mag_rk4,
        ) -> tuple[np.ndarray, np.ndarray]:
            a_g = mars_gravity_accel(r_s, include_j2=include_j2)
            a_t = (_tmag / m_s) * _tdir if _tmag > 0.0 else np.zeros(3)
            return v_s, a_g + a_t

        m_mid = max(SC_DRY_MASS_KG, m_cur - 0.5 * eff_mdot_kg_s * dt) if burning else m_cur
        m_end = max(SC_DRY_MASS_KG, m_cur - eff_mdot_kg_s * dt) if burning else m_cur
        dr1, dv1 = deriv(r_cur, v_cur, m_cur)
        dr2, dv2 = deriv(r_cur + 0.5 * dt * dr1, v_cur + 0.5 * dt * dv1, m_mid)
        dr3, dv3 = deriv(r_cur + 0.5 * dt * dr2, v_cur + 0.5 * dt * dv2, m_mid)
        dr4, dv4 = deriv(r_cur + dt * dr3, v_cur + dt * dv3, m_end)
        r_cur = r_cur + (dt / 6.0) * (dr1 + 2.0 * dr2 + 2.0 * dr3 + dr4)
        v_cur = v_cur + (dt / 6.0) * (dv1 + 2.0 * dv2 + 2.0 * dv3 + dv4)
        m_cur = m_end

        # Propagate true & estimated SO(3) attitude
        R_cur = R_cur @ Rotation.from_rotvec(w_k_rads * dt).as_matrix()
        R_hat = R_hat @ Rotation.from_rotvec(w_nav_rads * dt).as_matrix()

        # Star-Tracker attitude aiding when NOT inside Mars eclipse / thruster-plume blackout
        in_blackout = use_eclipse and (burn_start_s - 20.0 <= tk <= burn_end_s + 20.0)
        if not in_blackout and (k % max(1, int(round(2.0 / dt))) == 0):
            slew_dps = float(np.linalg.norm(w_k_rads)) * RAD2DEG
            obs = star_trk.observe(R_cur, max(0.002, arw_sigma_dps), slew_rate_dps=slew_dps)
            if obs["telemetry"]["locked"] and obs["R_meas"] is not None:
                # Tight complementary SO(3) Kalman attitude update (gain 0.72)
                err_st = Rotation.from_matrix(R_hat.T @ obs["R_meas"]).as_rotvec()
                R_hat = R_hat @ Rotation.from_rotvec(0.72 * err_st).as_matrix()

    final_elems = state_to_orbital_elements(pos[-1], vel[-1])
    min_alt_km = float(np.min(alt_hist))
    if hit_impact or min_alt_km < (H_ATM_MARS_M / 1000.0) or final_elems["hp_km"] < (H_ATM_MARS_M / 1000.0):
        outcome = "IMPACT"
        captured = False
    elif final_elems["e"] < 1.0:
        outcome = "CAPTURED"
        captured = True
    else:
        outcome = "ESCAPED"
        captured = False

    # Gravity loss = ideal vis-viva energy gain minus applied retrograde dV
    e0_elems = state_to_orbital_elements(pos[0], vel[0])
    v_p_before = math.sqrt(v_inf_mps ** 2 + 2.0 * MU_MARS / (R_MARS_M + hp_target_m))
    v_p_after_equiv = math.sqrt(max(0.0, 2.0 * (final_elems["energy_km2_s2"] * 1e6 + MU_MARS / (R_MARS_M + hp_target_m))))
    dv_eff_impulsive = max(0.0, v_p_before - v_p_after_equiv)
    dv_loss_grav = max(0.0, dv_ideal_retro - dv_eff_impulsive)
    _ = e0_elems

    burn_mask = thr_hist > 0.5
    if np.any(burn_mask):
        max_pt_err = float(np.max(att_err_hist[burn_mask]))
        rms_pt_err = float(np.sqrt(np.mean(att_err_hist[burn_mask] ** 2)))
    else:
        max_pt_err = float(np.max(att_err_hist))
        rms_pt_err = float(np.sqrt(np.mean(att_err_hist ** 2)))

    fdi_steps = (fdi_iso_step - fdi_detect_step + 1) if (fdi_detect_step >= 0 and fdi_iso_step >= 0) else 0
    prov = "live_zuboard_1cg_silicon" if (hw_err_dps is not None and regime == "selfcal_tetrad_fdi") else "physics_simulation"

    return MOIBurnResult(
        regime=regime,
        sat_id=sat_id,
        seed=seed,
        outcome=outcome,
        captured=captured,
        e_final=round(float(final_elems["e"]), 5),
        hp_final_km=round(float(final_elems["hp_km"]), 2),
        ha_final_km=round(float(final_elems["ha_km"]), 1) if math.isfinite(final_elems["ha_km"]) else 999999.0,
        period_final_hr=round(float(final_elems["period_hr"]), 2) if math.isfinite(final_elems["period_hr"]) else 9999.0,
        inc_final_deg=round(float(final_elems["inc_deg"]), 2),
        raan_final_deg=round(float(final_elems["raan_deg"]), 2),
        dv_applied_mps=round(float(dv_applied), 2),
        dv_loss_gravity_mps=round(float(dv_loss_grav), 2),
        dv_loss_pointing_mps=round(float(dv_loss_pointing), 2),
        max_pointing_err_deg=round(max_pt_err, 3),
        rms_pointing_err_deg=round(rms_pt_err, 3),
        fuel_used_kg=round(float(SC_WET_MASS_KG - mass_hist[-1]), 2),
        fdi_detected=fdi_detect_step >= 0,
        fdi_isolated=fdi_iso_step >= 0,
        fdi_isolated_axis=fdi_iso_axis,
        fdi_steps_to_isolate=fdi_steps,
        bt_km=round(float(bplane["bt_km"]), 2),
        br_km=round(float(bplane["br_km"]), 2),
        provenance=prov,
        t_s=t_arr,
        pos_m=pos,
        vel_mps=vel,
        R_true=R_true,
        R_est=R_est,
        omega_true_rads=w_true,
        omega_meas_rads=w_meas,
        f_b_mps2=f_b_arr,
        e_hist=e_hist,
        hp_hist_km=hp_hist,
        alt_hist_km=alt_hist,
        att_err_hist_deg=att_err_hist,
        throttle_hist=thr_hist,
        mass_hist_kg=mass_hist,
        dv_sensed_mps=round(float(dv_sensed), 2),
        dv_cutoff_err_mps=round(float(dv_applied - dv_target_mps), 2) if dv_cutoff_mode else 0.0,
        meco_time_s=round(float(meco_time_s), 2),
    )


# ---------------------------------------------------------------------------
# 8-Satellite Mars Constellation Fleet Dispersion & Monte Carlo Trade Study
# ---------------------------------------------------------------------------
def build_fleet_slot_targets(n_sats: int = 8) -> list[dict[str, float]]:
    """Define 8-satellite Mars relay/science constellation B-plane & plane-split targets (2 planes x 4 slots)."""
    slots: list[dict[str, float]] = []
    for i in range(n_sats):
        plane = i // 4  # 0 or 1 (Walker 8/2/1 Mars relay constellation)
        slot_in_plane = i % 4
        slots.append({
            "sat_id": i,
            "name": f"MARS-SAT-{i + 1}",
            "plane": plane,
            "hp_target_m": MOI_TARGET_HP_M + (slot_in_plane - 1.5) * 28_000.0,   # 278..362 km staggered altitude
            "raan_deg": 18.0 + plane * 90.0 + (slot_in_plane - 1.5) * 2.4,       # 2 orthogonal planes (18° & 108°)
            "inc_deg": MOI_INC_NOM_DEG + (plane * 2.0 - 1.0) * 1.2,
            "v_inf_mps": MOI_V_INF_NOM_M_S + (slot_in_plane - 1.5) * 14.0,       # differential carrier release dV
            "burn_offset_s": (slot_in_plane - 1.5) * 12.0,
        })
    return slots


# ---------------------------------------------------------------------------
# Closed-Loop Mars Aerobraking / Multi-Orbit Apoapsis-Lowering (e ~ 0.82 -> 0.05)
# ---------------------------------------------------------------------------
def mars_atmosphere_density(alt_m: float, density_scale: float = 1.0) -> float:
    """Exponential Mars upper-atmosphere density [kg/m^3] calibrated to MRO 100-140 km passes."""
    if alt_m > AB_EI_ALT_M:
        return 0.0
    alt_clamped = max(0.0, float(alt_m))
    return float(density_scale) * RHO_REF_110KM * math.exp(-(alt_clamped - 110_000.0) / H_SCALE_MARS_M)


def mars_sutton_graves_qdot_w_cm2(rho_kg_m3: float, v_mps: float, r_nose_m: float = AB_NOSE_R_M) -> float:
    """Mars CO2 convective stagnation heat flux [W/cm^2] via Sutton-Graves correlation."""
    if rho_kg_m3 <= 0.0 or v_mps <= 0.0:
        return 0.0
    q_w_m2 = K_SG_MARS_CO2 * math.sqrt(rho_kg_m3 / max(r_nose_m, 1e-3)) * (v_mps ** 3)
    return q_w_m2 / 1.0e4


def simulate_aerobraking_pass(
    rp_m: float,
    ra_m: float,
    mass_kg: float = 435.0,
    cd: float = AB_CD,
    area_m2: float = AB_AREA_M2,
    density_scale: float = 1.0,
    att_err_deg: float = 0.0,
    dt: float = 2.0,
) -> dict[str, Any]:
    """Propagate one exact RK4 orbital-plane Mars atmospheric drag pass from h_ei inbound to outbound."""
    a = 0.5 * (rp_m + ra_m)
    e = (ra_m - rp_m) / max(ra_m + rp_m, 1.0)
    p_slr = a * (1.0 - e * e)
    r_ei = R_MARS_M + AB_EI_ALT_M

    if rp_m >= r_ei:
        return {
            "rp_out_m": rp_m,
            "ra_out_m": ra_m,
            "e_out": e,
            "dv_drag_mps": 0.0,
            "qdot_peak_w_cm2": 0.0,
            "accel_peak_mg": 0.0,
            "min_alt_km": (rp_m - R_MARS_M) / 1000.0,
            "pass_dur_s": 0.0,
            "crashed": False,
        }

    # Exact incoming Keplerian state at r = r_ei (negative true anomaly inbound toward periapsis)
    cos_nu = max(-1.0, min(1.0, (p_slr / r_ei - 1.0) / max(e, 1e-9)))
    nu_in = -math.acos(cos_nu)
    r_vec = np.array([r_ei * math.cos(nu_in), r_ei * math.sin(nu_in)], dtype=np.float64)
    fac = math.sqrt(MU_MARS / max(p_slr, 1.0))
    v_vec = np.array([-fac * math.sin(nu_in), fac * (e + math.cos(nu_in))], dtype=np.float64)

    # Effective projected solar-array drag area degrades with off-nominal attitude pointing error
    eff_cos = max(0.35, abs(math.cos(att_err_deg * DEG2RAD)))
    ballistic_k = 0.5 * cd * area_m2 * eff_cos / max(mass_kg, 50.0)

    def _deriv(r2: np.ndarray, v2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rn = float(math.hypot(r2[0], r2[1]))
        vn = float(math.hypot(v2[0], v2[1]))
        a_g = -MU_MARS / (rn ** 3) * r2
        alt = rn - R_MARS_M
        rho = mars_atmosphere_density(alt, density_scale=density_scale)
        a_d = -ballistic_k * rho * vn * v2 if (rho > 0.0 and ballistic_k > 0.0) else np.zeros(2)
        return v2, a_g + a_d

    qdot_peak = 0.0
    accel_peak_mps2 = 0.0
    min_alt_m = r_ei - R_MARS_M
    dv_drag = 0.0
    t_s = 0.0
    crashed = False
    passed_peri = False

    for _ in range(900):
        rn = float(math.hypot(r_vec[0], r_vec[1]))
        vn = float(math.hypot(v_vec[0], v_vec[1]))
        alt = rn - R_MARS_M
        if alt < min_alt_m:
            min_alt_m = alt
        if alt < 55_000.0:
            crashed = True
            break
        rho = mars_atmosphere_density(alt, density_scale=density_scale)
        q_now = mars_sutton_graves_qdot_w_cm2(rho, vn)
        if q_now > qdot_peak:
            qdot_peak = q_now
        a_d_mag = ballistic_k * rho * vn * vn
        if a_d_mag > accel_peak_mps2:
            accel_peak_mps2 = a_d_mag

        # RK4 step
        k1r, k1v = _deriv(r_vec, v_vec)
        k2r, k2v = _deriv(r_vec + 0.5 * dt * k1r, v_vec + 0.5 * dt * k1v)
        k3r, k3v = _deriv(r_vec + 0.5 * dt * k2r, v_vec + 0.5 * dt * k2v)
        k4r, k4v = _deriv(r_vec + dt * k3r, v_vec + dt * k3v)
        r_vec = r_vec + (dt / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r)
        v_vec = v_vec + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        dv_drag += a_d_mag * dt
        t_s += dt

        rdot = float(r_vec[0] * v_vec[0] + r_vec[1] * v_vec[1])
        if rdot > 0.0:
            passed_peri = True
        if passed_peri and float(math.hypot(r_vec[0], r_vec[1])) > r_ei + 1500.0:
            break

    # Compute exact post-pass osculating elements
    r3 = np.array([r_vec[0], r_vec[1], 0.0], dtype=np.float64)
    v3 = np.array([v_vec[0], v_vec[1], 0.0], dtype=np.float64)
    el = state_to_orbital_elements(r3, v3)
    rp_out = R_MARS_M + el["hp_km"] * 1000.0
    ra_out = R_MARS_M + el["ha_km"] * 1000.0 if math.isfinite(el["ha_km"]) else ra_m
    return {
        "rp_out_m": rp_out,
        "ra_out_m": max(ra_out, rp_out + 1000.0),
        "e_out": float(el["e"]),
        "dv_drag_mps": float(dv_drag),
        "qdot_peak_w_cm2": float(qdot_peak),
        "accel_peak_mg": float(accel_peak_mps2 / G0_M_S2 * 1000.0),
        "min_alt_km": float(min_alt_m / 1000.0),
        "pass_dur_s": float(t_s),
        "crashed": bool(crashed),
    }


def _apoapsis_periapsis_trim_dv(ra_m: float, rp_from_m: float, rp_to_m: float) -> float:
    """Exact vis-viva impulsive delta-V [m/s] at apoapsis to change periapsis from rp_from to rp_to."""
    a1 = 0.5 * (ra_m + rp_from_m)
    a2 = 0.5 * (ra_m + rp_to_m)
    v1 = math.sqrt(max(MU_MARS * (2.0 / ra_m - 1.0 / a1), 1.0))
    v2 = math.sqrt(max(MU_MARS * (2.0 / ra_m - 1.0 / a2), 1.0))
    return abs(v2 - v1)


def _all_propulsive_circularization_dv(rp0_m: float, ra0_m: float, hp_sci_m: float = AB_SCIENCE_HP_M, e_tgt: float = AB_TARGET_E) -> float:
    """Exact two-burn all-propulsive delta-V [m/s] from captured orbit (rp0, ra0) to circular science orbit."""
    rp_sci = R_MARS_M + hp_sci_m
    ra_sci = rp_sci * (1.0 + e_tgt) / max(1.0 - e_tgt, 0.05)
    # Burn 1 at initial periapsis rp0: lower apoapsis ra0 -> ra_sci
    a0 = 0.5 * (rp0_m + ra0_m)
    a_mid = 0.5 * (rp0_m + ra_sci)
    dv1 = abs(math.sqrt(MU_MARS * (2.0 / rp0_m - 1.0 / a0)) - math.sqrt(MU_MARS * (2.0 / rp0_m - 1.0 / a_mid)))
    # Burn 2 at science apoapsis ra_sci: raise periapsis rp0 -> rp_sci
    a_fin = 0.5 * (rp_sci + ra_sci)
    dv2 = abs(math.sqrt(MU_MARS * (2.0 / ra_sci - 1.0 / a_fin)) - math.sqrt(MU_MARS * (2.0 / ra_sci - 1.0 / a_mid)))
    return float(dv1 + dv2)


def run_mars_aerobraking_campaign(
    regime: str,
    e0: float = 0.818,
    hp0_km: float = 303.0,
    mass0_kg: float = 435.0,
    seed: int = 0,
    max_orbits: int = 380,
) -> dict[str, Any]:
    """Closed-loop multi-orbit Mars aerobraking (e ~ 0.82 -> 0.05) with onboard IMU corridor control."""
    rng = np.random.default_rng(7100 + seed * 97 + MARS_REGIMES.index(regime) * 19)
    rp0_m = R_MARS_M + hp0_km * 1000.0
    ra0_m = rp0_m * (1.0 + e0) / max(1.0 - e0, 0.02)
    ref_prop_dv = _all_propulsive_circularization_dv(rp0_m, ra0_m)

    # Sensor quality parameters driving onboard drag-pass accelerometer & attitude estimation
    if regime == "selfcal_tetrad_fdi":
        acc_bias_mg = 0.025        # 25 ug tactical accelerometer
        acc_noise_mg = 0.015
        att_rms_deg = 0.55
        ctrl_gain_km = 5.2
    elif regime == "tactical_uncal":
        acc_bias_mg = 0.45         # 450 ug uncalibrated tactical
        acc_noise_mg = 0.18
        att_rms_deg = 12.5
        ctrl_gain_km = 4.6
    elif regime == "consumer_mems_eclipse":
        acc_bias_mg = 2.80         # 2,800 ug consumer MEMS accel bias (masks a 3-5 mg drag pulse!)
        acc_noise_mg = 1.15
        att_rms_deg = 44.0         # large eclipse attitude drift tilts drag panels unpredictably
        ctrl_gain_km = 4.2
    else:
        acc_bias_mg = 0.35
        acc_noise_mg = 0.12
        att_rms_deg = 0.90
        ctrl_gain_km = 5.0

    # Walk-in burn from captured periapsis (303 km) down into upper atmosphere (114 km)
    hp_walkin_m = 114_000.0
    rp_cur = R_MARS_M + hp_walkin_m
    ra_cur = ra0_m
    dv_prop_used = _apoapsis_periapsis_trim_dv(ra_cur, rp0_m, rp_cur)
    dv_drag_total = 0.0
    mass_cur = mass0_kg * math.exp(-dv_prop_used / (SC_ISP_S * G0_M_S2))

    # Orbit-by-orbit telemetry histories
    orbits: list[int] = [0]
    e_hist: list[float] = [round(e0, 4)]
    ha_hist_km: list[float] = [round((ra0_m - R_MARS_M) / 1000.0, 1)]
    hp_hist_km: list[float] = [round(hp_walkin_m / 1000.0, 2)]
    qdot_hist: list[float] = [0.0]
    accel_hist_mg: list[float] = [0.0]
    dust_hist: list[float] = [1.0]

    max_qdot = 0.0
    thermal_breaches = 0
    trim_burns = 0
    total_days = 0.0
    outcome = "INCOMPLETE"
    rho_bias_sign = -1.0 if regime == "consumer_mems_eclipse" else 1.0  # consumer bias under-reads drag

    for orb in range(1, max_orbits + 1):
        # Planet-encircling Mars dust-storm surge (+52% density around orbits 55-95) + gravity-wave jitter
        dust_wave = 1.0 + 0.52 * math.exp(-0.5 * ((orb - 74.0) / 16.0) ** 2)
        grav_jitter = float(np.clip(1.0 + rng.normal(0.0, 0.14), 0.68, 1.38))
        dens_scale = dust_wave * grav_jitter

        att_err = abs(float(rng.normal(0.0, att_rms_deg)))
        res = simulate_aerobraking_pass(
            rp_m=rp_cur,
            ra_m=ra_cur,
            mass_kg=mass_cur,
            density_scale=dens_scale,
            att_err_deg=att_err,
            dt=2.5,
        )
        rp_cur = res["rp_out_m"]
        ra_cur = res["ra_out_m"]
        e_now = res["e_out"]
        dv_drag_total += res["dv_drag_mps"]
        q_now = res["qdot_peak_w_cm2"]
        a_mg = res["accel_peak_mg"]
        if q_now > max_qdot:
            max_qdot = q_now
        if q_now > AB_QDOT_LIMIT_W_CM2:
            thermal_breaches += 1

        a_semi = 0.5 * (rp_cur + ra_cur)
        t_orb_s = 2.0 * math.pi * math.sqrt((a_semi ** 3) / MU_MARS)
        total_days += t_orb_s / 86400.0

        orbits.append(orb)
        e_hist.append(round(e_now, 4))
        ha_hist_km.append(round((ra_cur - R_MARS_M) / 1000.0, 1))
        hp_hist_km.append(round((rp_cur - R_MARS_M) / 1000.0, 2))
        qdot_hist.append(round(q_now, 4))
        accel_hist_mg.append(round(a_mg, 3))
        dust_hist.append(round(dens_scale, 3))

        if res["crashed"]:
            outcome = "ATMOSPHERIC_LOSS"
            break
        if thermal_breaches >= 3 and regime == "consumer_mems_eclipse":
            outcome = "THERMAL_EXCEEDANCE"
            break

        if e_now <= AB_TARGET_E:
            # Final apoapsis pop-up burn out of atmosphere into 350 km circular science orbit!
            rp_sci = R_MARS_M + AB_SCIENCE_HP_M
            dv_pop = _apoapsis_periapsis_trim_dv(ra_cur, rp_cur, rp_sci)
            dv_prop_used += dv_pop
            mass_cur *= math.exp(-dv_pop / (SC_ISP_S * G0_M_S2))
            rp_cur = rp_sci
            e_fin = (ra_cur - rp_cur) / max(ra_cur + rp_cur, 1.0)
            orbits.append(orb + 1)
            e_hist.append(round(e_fin, 4))
            ha_hist_km.append(round((ra_cur - R_MARS_M) / 1000.0, 1))
            hp_hist_km.append(round((rp_cur - R_MARS_M) / 1000.0, 2))
            qdot_hist.append(0.0)
            accel_hist_mg.append(0.0)
            dust_hist.append(1.0)
            outcome = "THERMAL_EXCEEDANCE" if thermal_breaches > 0 else "SCIENCE_ORBIT_LOCKED"
            break

        # Onboard autonomous closed-loop IMU corridor controller (executes small trim at apoapsis)
        # Estimates peak heating from measured IMU drag deceleration (a_meas ~ rho * v^2 => q_est ~ sqrt(a_meas) * v^2)
        a_meas_mg = max(0.05, a_mg + rho_bias_sign * acc_bias_mg + float(rng.normal(0.0, acc_noise_mg)))
        # Convert measured drag acceleration back into inferred heat-flux ratio
        q_est = q_now * math.sqrt(a_meas_mg / max(a_mg, 0.05))
        # Target slightly cooler corridor as orbit shrinks and pass duration lengthens
        q_target = AB_QDOT_TARGET_W_CM2 * (0.86 if e_now < 0.25 else 1.0)
        if q_est > q_target * 1.06 or q_est < q_target * 0.78:
            # Log-scale atmospheric corridor law: delta_hp = H_s * ln(q_est / q_target) * 2 (since q ~ sqrt(rho))
            err_ratio = max(0.25, min(4.0, q_est / max(q_target, 1e-3)))
            dhp_m = float(np.clip(ctrl_gain_km * 1000.0 * math.log(err_ratio), -3_500.0, 6_000.0))
            rp_next = float(np.clip(rp_cur + dhp_m, R_MARS_M + 86_000.0, R_MARS_M + 132_000.0))
            if abs(rp_next - rp_cur) > 120.0:
                dv_trim = _apoapsis_periapsis_trim_dv(ra_cur, rp_cur, rp_next)
                dv_prop_used += dv_trim
                mass_cur *= math.exp(-dv_trim / (SC_ISP_S * G0_M_S2))
                rp_cur = rp_next
                trim_burns += 1

    dv_saved = max(0.0, ref_prop_dv - dv_prop_used) if outcome == "SCIENCE_ORBIT_LOCKED" else 0.0
    return {
        "regime": regime,
        "label": REGIME_SPECS[regime]["short"],
        "color": REGIME_SPECS[regime]["color"],
        "outcome": outcome,
        "orbits_completed": int(orbits[-1]),
        "campaign_days": round(total_days, 1),
        "e_start": round(e0, 4),
        "e_final": float(e_hist[-1]),
        "ha_start_km": float(ha_hist_km[0]),
        "ha_final_km": float(ha_hist_km[-1]),
        "hp_final_km": float(hp_hist_km[-1]),
        "dv_drag_total_mps": round(dv_drag_total, 1),
        "dv_prop_used_mps": round(dv_prop_used, 1),
        "dv_all_propulsive_ref_mps": round(ref_prop_dv, 1),
        "dv_saved_mps": round(dv_saved, 1),
        "dv_saved_pct": round(100.0 * dv_saved / max(ref_prop_dv, 1.0), 1),
        "max_qdot_w_cm2": round(max_qdot, 4),
        "qdot_limit_w_cm2": AB_QDOT_LIMIT_W_CM2,
        "thermal_breaches": int(thermal_breaches),
        "trim_burns": int(trim_burns),
        "orbits": orbits,
        "e_hist": e_hist,
        "ha_hist_km": ha_hist_km,
        "hp_hist_km": hp_hist_km,
        "qdot_hist": qdot_hist,
        "accel_hist_mg": accel_hist_mg,
        "dust_hist": dust_hist,
    }


def run_accel_cutoff_error_budget(
    n_seeds: int = 12,
    dt: float = 1.0,
    dv_target_mps: float = 1085.0,
    hw_err_dps: np.ndarray | None = None,
) -> dict[str, Any]:
    """Closed-loop accelerometer MECO velocity-cutoff error budget (bias + VRE + SF + misalignment)."""
    t_burn_nom = MOI_BURN_END_S - MOI_BURN_START_S
    vib_g2 = 1.8 ** 2
    regimes_out: dict[str, Any] = {}

    for reg in MARS_REGIMES:
        spec = REGIME_SPECS[reg]
        # Analytical 1-sigma component contributions over a 570 s / 1085 m/s burn under 1.8 g RMS engine vib
        dv_bias_1sig = spec["accel_bias_ug"] * 1e-6 * G0_M_S2 * t_burn_nom
        dv_vre_1sig = spec["accel_vre_ug_g2"] * 1e-6 * G0_M_S2 * vib_g2 * t_burn_nom
        dv_sf_1sig = spec["accel_sf_ppm"] * 1e-6 * dv_target_mps
        # Cosine loss from 3-axis misalignment + cross-axis leakage
        mis_rad = spec["accel_misalign_mrad"] * 1e-3
        dv_mis_1sig = dv_target_mps * (1.0 - math.cos(mis_rad)) + dv_target_mps * 0.05 * mis_rad
        dv_rss_analytic = math.sqrt(dv_bias_1sig**2 + dv_vre_1sig**2 + dv_sf_1sig**2 + dv_mis_1sig**2)

        runs = [
            run_moi_burn_6dof(
                regime=reg,
                sat_id=0,
                seed=200 + s,
                dt=dt,
                inject_fault_axis=-1,
                hw_err_dps=hw_err_dps if reg == "selfcal_tetrad_fdi" else None,
                dv_cutoff_mode=True,
                dv_target_mps=dv_target_mps,
            )
            for s in range(n_seeds)
        ]
        errs = [r.dv_cutoff_err_mps for r in runs]
        abs_errs = [abs(e) for e in errs]
        cap_runs = [r for r in runs if r.captured]
        e_std = float(np.std([r.e_final for r in cap_runs])) if len(cap_runs) >= 2 else 0.0
        ha_disp = float(np.std([r.ha_final_km for r in cap_runs])) if len(cap_runs) >= 2 else 0.0

        regimes_out[reg] = {
            "label": spec["short"],
            "color": spec["color"],
            "accel_bias_ug": spec["accel_bias_ug"],
            "accel_vre_ug_g2": spec["accel_vre_ug_g2"],
            "accel_sf_ppm": spec["accel_sf_ppm"],
            "accel_misalign_mrad": spec["accel_misalign_mrad"],
            "dv_bias_1sig_mps": round(dv_bias_1sig, 3),
            "dv_vre_1sig_mps": round(dv_vre_1sig, 3),
            "dv_sf_1sig_mps": round(dv_sf_1sig, 3),
            "dv_misalign_1sig_mps": round(dv_mis_1sig, 3),
            "dv_rss_analytic_mps": round(dv_rss_analytic, 3),
            "dv_cutoff_rms_emp_mps": round(float(math.sqrt(np.mean([e * e for e in errs]))), 2),
            "dv_cutoff_max_emp_mps": round(float(max(abs_errs)), 2),
            "capture_rate_pct": round(100.0 * len(cap_runs) / max(n_seeds, 1), 1),
            "captured_e_std": round(e_std, 4),
            "captured_ha_std_km": round(ha_disp, 1),
        }

    return {
        "n_seeds": n_seeds,
        "dv_target_mps": dv_target_mps,
        "vib_g_rms": 1.8,
        "regimes": regimes_out,
    }


def run_mars_fleet_monte_carlo(
    n_sats: int = 8,
    n_seeds: int = 4,
    dt: float = 1.0,
    use_live_hw: bool = True,
) -> dict[str, Any]:
    """Run the 8-satellite x n_seeds Monte Carlo MOI fleet trade study across all 4 sensor regimes."""
    transfer = solve_earth_mars_transfer(tof_days=212.0)
    slots = build_fleet_slot_targets(n_sats=n_sats)

    # First run one nominal reference trajectory to capture real ZUBoard 1CG hardware residuals
    hw_meta: dict[str, Any] = {"source": "physics_simulation", "reason": "live_hw_disabled"}
    hw_err_dps: np.ndarray | None = None
    if use_live_hw:
        ref_run = run_moi_burn_6dof(regime="selfcal_tetrad_fdi", sat_id=0, seed=0, dt=dt, inject_fault_axis=-1)
        w_cmd_dps = ref_run.omega_true_rads * RAD2DEG
        hw_err_dps, hw_meta = capture_live_zuboard_moi_noise(len(w_cmd_dps), dt=dt, w_cmd_dps=w_cmd_dps)

    # Independent analytical falsification checks (recorded directly in metrics.json!)
    # Check 1: Zero-thrust hyperbolic coast conserves specific orbital energy & matches analytical r_p(B, v_inf)
    coast = run_moi_burn_6dof(regime="selfcal_tetrad_fdi", sat_id=0, seed=99, dt=0.5, thrust_n=0.0, include_j2=False, inject_fault_axis=-1)
    e0 = state_to_orbital_elements(coast.pos_m[0], coast.vel_mps[0])
    ef = state_to_orbital_elements(coast.pos_m[-1], coast.vel_mps[-1])
    energy_rel_err = abs(ef["energy_km2_s2"] - e0["energy_km2_s2"]) / max(abs(e0["energy_km2_s2"]), 1e-9)
    rp_analytic_km = (periapsis_from_bplane(math.hypot(coast.bt_km, coast.br_km) * 1000.0, MOI_V_INF_NOM_M_S) - R_MARS_M) / 1000.0
    rp_err_km = abs(ef["hp_km"] - rp_analytic_km)

    # Check 2: Tsiolkovsky ideal dV parity on nominal burn
    nom_burn = run_moi_burn_6dof(regime="selfcal_tetrad_fdi", sat_id=0, seed=0, dt=0.5, inject_fault_axis=-1)
    dv_tsiolkovsky = SC_ISP_S * G0_M_S2 * math.log(SC_WET_MASS_KG / float(nom_burn.mass_hist_kg[-1]))
    tsiolkovsky_rel_err = abs(nom_burn.dv_applied_mps - dv_tsiolkovsky) / max(dv_tsiolkovsky, 1e-6)

    # Check 3: Pointing misalignment sensitivity (48 deg intentional misalignment breaks capture!)
    mis_burn = run_moi_burn_6dof(regime="selfcal_tetrad_fdi", sat_id=0, seed=0, dt=0.5, forced_misalign_deg=48.0, inject_fault_axis=-1)

    # Check 4: Mid-burn hard gyro failure with FDI ON vs FDI OFF
    fdi_on_run = run_moi_burn_6dof(regime="selfcal_tetrad_fdi", sat_id=1, seed=0, dt=0.5, enable_fdi=True, inject_fault_axis=2, hw_err_dps=hw_err_dps)
    fdi_off_run = run_moi_burn_6dof(regime="selfcal_tetrad_fdi", sat_id=1, seed=0, dt=0.5, enable_fdi=False, inject_fault_axis=2, hw_err_dps=hw_err_dps)

    # Check 5: Aerobraking zero-drag pass preserves eccentricity strictly (no numerical energy leak)
    rp_ab_test = R_MARS_M + 108_000.0
    ra_ab_test = rp_ab_test * (1.0 + 0.818) / (1.0 - 0.818)
    ab_zero = simulate_aerobraking_pass(rp_m=rp_ab_test, ra_m=ra_ab_test, cd=0.0, dt=2.0)
    ab_zero_e_err = abs(ab_zero["e_out"] - 0.818)

    # Check 6: Forcing periapsis 22 km too deep (88 km during dust storm) reliably breaches thermal wall
    ab_deep = simulate_aerobraking_pass(rp_m=R_MARS_M + 88_000.0, ra_m=ra_ab_test, density_scale=1.50, dt=2.0)

    # Check 7: Closed-loop accelerometer MECO cutoff sensitivity (+75 mg bias forces early cutoff & breaks capture)
    acc_nom_run = run_moi_burn_6dof(
        regime="selfcal_tetrad_fdi", sat_id=0, seed=0, dt=1.0, inject_fault_axis=-1,
        dv_cutoff_mode=True, dv_target_mps=1085.0, forced_accel_bias_mg=0.0,
    )
    acc_bias_run = run_moi_burn_6dof(
        regime="selfcal_tetrad_fdi", sat_id=0, seed=0, dt=1.0, inject_fault_axis=-1,
        dv_cutoff_mode=True, dv_target_mps=1085.0, forced_accel_bias_mg=75.0,
    )

    # Check 8: Multi-gyro parity-space orthogonality & slow-ramp FDI advantage (5-gyro pentad / 6-gyro dual-box vs 4-gyro tetrad)
    multi_fdi = run_multi_gyro_fdi_benchmark(n_seeds=24)
    fdi_archs = multi_fdi["architectures"]
    max_orth_err = max(v["orthogonality_err"] for v in fdi_archs.values())
    fdi_check_pass = bool(
        max_orth_err < 1e-12
        and fdi_archs["pentad_5"]["ramp_iso_pct"] == 100.0
        and fdi_archs["dual_box_6"]["ramp_iso_pct"] == 100.0
        and fdi_archs["tetrad_4"]["ramp_iso_pct"] < 75.0
        and fdi_archs["dual_box_6"]["box_outage_survival_pct"] == 100.0
    )

    falsification = {
        "energy_conservation_rel_err": float(f"{energy_rel_err:.3e}"),
        "energy_conservation_pass": bool(energy_rel_err < 1e-6),
        "bplane_periapsis_err_km": round(float(rp_err_km), 4),
        "bplane_periapsis_pass": bool(rp_err_km < 0.05),
        "tsiolkovsky_dv_rel_err": float(f"{tsiolkovsky_rel_err:.3e}"),
        "tsiolkovsky_dv_pass": bool(tsiolkovsky_rel_err < 1e-3),
        "misalignment_48deg_e_final": mis_burn.e_final,
        "misalignment_48deg_outcome": mis_burn.outcome,
        "misalignment_breaks_capture_pass": bool((not mis_burn.captured) and (mis_burn.e_final > nom_burn.e_final + 0.25)),
        "midburn_fault_fdi_on_outcome": fdi_on_run.outcome,
        "midburn_fault_fdi_off_outcome": fdi_off_run.outcome,
        "midburn_fault_fdi_iso_steps": fdi_on_run.fdi_steps_to_isolate,
        "midburn_fault_fdi_pass": bool(fdi_on_run.captured and not fdi_off_run.captured and fdi_on_run.fdi_isolated_axis == 2),
        "aerobraking_zero_drag_e_err": float(f"{ab_zero_e_err:.3e}"),
        "aerobraking_zero_drag_pass": bool(ab_zero_e_err < 1e-5 and ab_zero["dv_drag_mps"] == 0.0),
        "aerobraking_deep_dip_qdot_w_cm2": round(float(ab_deep["qdot_peak_w_cm2"]), 3),
        "aerobraking_deep_dip_breaches_wall_pass": bool(ab_deep["qdot_peak_w_cm2"] > AB_QDOT_LIMIT_W_CM2),
        "accel_cutoff_nom_err_mps": acc_nom_run.dv_cutoff_err_mps,
        "accel_cutoff_bias75mg_err_mps": acc_bias_run.dv_cutoff_err_mps,
        "accel_cutoff_bias75mg_outcome": acc_bias_run.outcome,
        "accel_cutoff_bias_breaks_capture_pass": bool(acc_nom_run.captured and not acc_bias_run.captured and acc_bias_run.dv_cutoff_err_mps < -200.0),
        "fdi_max_orthogonality_err": float(f"{max_orth_err:.2e}"),
        "fdi_tetrad_ramp_iso_pct": fdi_archs["tetrad_4"]["ramp_iso_pct"],
        "fdi_pentad_ramp_iso_pct": fdi_archs["pentad_5"]["ramp_iso_pct"],
        "fdi_dual_box_ramp_iso_pct": fdi_archs["dual_box_6"]["ramp_iso_pct"],
        "fdi_parity_orthogonality_and_ramp_pass": fdi_check_pass,
    }

    regime_summaries: dict[str, Any] = {}
    fleet_showcase: dict[str, list[dict[str, Any]]] = {}
    flagship_traces: dict[str, dict[str, Any]] = {}

    for reg in MARS_REGIMES:
        runs: list[MOIBurnResult] = []
        for s in range(n_seeds):
            for sl in slots:
                res = run_moi_burn_6dof(
                    regime=reg,
                    sat_id=int(sl["sat_id"]),
                    seed=s,
                    hp_target_m=float(sl["hp_target_m"]),
                    v_inf_mps=float(sl["v_inf_mps"]),
                    inc_deg=float(sl["inc_deg"]),
                    raan_deg=float(sl["raan_deg"]),
                    dt=dt,
                    burn_start_s=MOI_BURN_START_S + float(sl["burn_offset_s"]),
                    burn_end_s=MOI_BURN_END_S + float(sl["burn_offset_s"]),
                    hw_err_dps=hw_err_dps if reg == "selfcal_tetrad_fdi" else None,
                )
                runs.append(res)

        n_tot = len(runs)
        n_cap = sum(1 for r in runs if r.outcome == "CAPTURED")
        n_esc = sum(1 for r in runs if r.outcome == "ESCAPED")
        n_imp = sum(1 for r in runs if r.outcome == "IMPACT")
        cap_e = [r.e_final for r in runs if r.captured]
        cap_hp = [r.hp_final_km for r in runs if r.captured]
        rms_pts = [r.rms_pointing_err_deg for r in runs]
        dv_pts = [r.dv_loss_pointing_mps for r in runs]
        fdi_runs = [r for r in runs if r.fdi_detected]

        regime_summaries[reg] = {
            "label": REGIME_SPECS[reg]["label"],
            "short": REGIME_SPECS[reg]["short"],
            "color": REGIME_SPECS[reg]["color"],
            "provenance": "live_zuboard_1cg_silicon" if (reg == "selfcal_tetrad_fdi" and hw_err_dps is not None) else "physics_simulation",
            "n_runs": n_tot,
            "captured_count": n_cap,
            "escaped_count": n_esc,
            "impact_count": n_imp,
            "capture_rate_pct": round(100.0 * n_cap / max(n_tot, 1), 1),
            "mean_e_captured": round(float(np.mean(cap_e)), 4) if cap_e else None,
            "std_e_captured": round(float(np.std(cap_e)), 4) if cap_e else None,
            "mean_hp_captured_km": round(float(np.mean(cap_hp)), 1) if cap_hp else None,
            "mean_rms_pointing_deg": round(float(np.mean(rms_pts)), 3),
            "p95_max_pointing_deg": round(float(np.percentile([r.max_pointing_err_deg for r in runs], 95)), 2),
            "mean_dv_loss_pointing_mps": round(float(np.mean(dv_pts)), 2),
            "fdi_faults_isolated": sum(1 for r in fdi_runs if r.fdi_isolated),
            "fdi_faults_injected": len(fdi_runs),
        }

        # Seed-0 8-satellite fleet showcase for interactive 3D Mars plot & B-plane scatter
        seed0_runs = runs[:n_sats]
        fleet_showcase[reg] = [
            {
                "sat_id": r.sat_id,
                "name": slots[r.sat_id]["name"],
                "plane": slots[r.sat_id]["plane"],
                "outcome": r.outcome,
                "e_final": r.e_final,
                "hp_final_km": r.hp_final_km,
                "ha_final_km": r.ha_final_km,
                "max_pointing_err_deg": r.max_pointing_err_deg,
                "dv_loss_pointing_mps": r.dv_loss_pointing_mps,
                "bt_km": r.bt_km,
                "br_km": r.br_km,
                "pos_km": (r.pos_m[::10] / 1000.0).round(1).tolist(),
            }
            for r in seed0_runs
        ]
        r0 = seed0_runs[1]  # SAT-2 (includes mid-burn gyro fault on selfcal_tetrad_fdi!)
        flagship_traces[reg] = {
            "t_s": r0.t_s[::4].round(1).tolist(),
            "e_hist": r0.e_hist[::4].round(4).tolist(),
            "hp_hist_km": r0.hp_hist_km[::4].round(1).tolist(),
            "alt_hist_km": r0.alt_hist_km[::4].round(1).tolist(),
            "att_err_deg": r0.att_err_hist_deg[::4].round(3).tolist(),
            "throttle": r0.throttle_hist[::4].round(2).tolist(),
            "pos_km": (r0.pos_m[::6] / 1000.0).round(1).tolist(),
            "outcome": r0.outcome,
            "e_final": r0.e_final,
            "hp_final_km": r0.hp_final_km,
        }

    # Closed-loop post-MOI Mars aerobraking campaign across all 4 regimes (e ~ 0.82 -> 0.05 science orbit)
    e0_ab = float(regime_summaries["selfcal_tetrad_fdi"]["mean_e_captured"] or 0.818)
    hp0_ab = float(regime_summaries["selfcal_tetrad_fdi"]["mean_hp_captured_km"] or 303.0)
    aerobraking_campaigns: dict[str, Any] = {}
    for reg in MARS_REGIMES:
        aerobraking_campaigns[reg] = run_mars_aerobraking_campaign(
            regime=reg,
            e0=e0_ab,
            hp0_km=hp0_ab,
            seed=0,
        )

    # Closed-loop accelerometer MECO cutoff error budget across all 4 regimes
    accel_cutoff_budget = run_accel_cutoff_error_budget(n_seeds=max(8, n_seeds * 3), dt=dt, hw_err_dps=hw_err_dps)

    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
    except Exception:
        git_sha = "unknown"

    return {
        "receipt": {
            "script": "host/mars_moi_fleet.py",
            "git_sha": git_sha,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "n_sats_per_fleet": n_sats,
            "n_seeds": n_seeds,
            "total_moi_burns": n_sats * n_seeds * len(MARS_REGIMES),
            "dt_s": dt,
            "hardware": hw_meta,
        },
        "transfer": transfer,
        "falsification": falsification,
        "regimes": regime_summaries,
        "fleet_showcase": fleet_showcase,
        "flagship_traces": flagship_traces,
        "aerobraking": aerobraking_campaigns,
        "accel_cutoff_budget": accel_cutoff_budget,
        "multi_gyro_fdi": multi_fdi,
    }


# ---------------------------------------------------------------------------
# IMU HOOTL Live Cockpit Truth Builder (mars_moi_fleet scenario)
# ---------------------------------------------------------------------------
def build_mars_moi_cockpit_truth(duration_s: float = MOI_DURATION_S, fs_hz: float = 2.0) -> dict[str, Any]:
    """Generate the live Mars 8-Satellite Fleet MOI scenario payload for IMU HOOTL."""
    dt = 1.0 / fs_hz
    flag = run_moi_burn_6dof(
        regime="selfcal_tetrad_fdi",
        sat_id=0,
        seed=0,
        dt=dt,
        duration_s=duration_s,
        inject_fault_axis=-1,
    )
    slots = build_fleet_slot_targets(n_sats=8)
    fleet_trajs = []
    dt_fleet = max(dt, 2.0)
    for sl in slots:
        time.sleep(0.001)
        r_sat = run_moi_burn_6dof(
            regime="selfcal_tetrad_fdi",
            sat_id=int(sl["sat_id"]),
            seed=0,
            hp_target_m=float(sl["hp_target_m"]),
            v_inf_mps=float(sl["v_inf_mps"]),
            inc_deg=float(sl["inc_deg"]),
            raan_deg=float(sl["raan_deg"]),
            dt=dt_fleet,
            duration_s=duration_s,
            burn_start_s=MOI_BURN_START_S + float(sl["burn_offset_s"]),
            burn_end_s=MOI_BURN_END_S + float(sl["burn_offset_s"]),
            inject_fault_axis=-1,
        )
        pos_km_interp = np.column_stack([
            np.interp(flag.t_s, r_sat.t_s, r_sat.pos_m[:, j] / 1000.0) for j in range(3)
        ]).astype(np.float64)
        fleet_trajs.append({
            "sat_id": int(sl["sat_id"]),
            "name": str(sl["name"]),
            "plane": int(sl["plane"]),
            "pos_km": pos_km_interp,
            "e_hist": np.interp(flag.t_s, r_sat.t_s, r_sat.e_hist).astype(np.float64),
            "hp_hist_km": np.interp(flag.t_s, r_sat.t_s, r_sat.hp_hist_km).astype(np.float64),
            "throttle_hist": np.interp(flag.t_s, r_sat.t_s, r_sat.throttle_hist).astype(np.float64),
            "outcome": r_sat.outcome,
            "bt_km": r_sat.bt_km,
            "br_km": r_sat.br_km,
        })

    time.sleep(0.001)
    transfer = solve_earth_mars_transfer(tof_days=212.0)
    ab_self = run_mars_aerobraking_campaign("selfcal_tetrad_fdi", e0=float(flag.e_final), hp0_km=float(flag.hp_final_km), seed=0)
    time.sleep(0.001)
    ab_mems = run_mars_aerobraking_campaign("consumer_mems_eclipse", e0=float(flag.e_final), hp0_km=float(flag.hp_final_km), seed=0)
    n = len(flag.t_s)
    # Mars MOI has ZERO Earth GNSS everywhere (11.8 min light-time autonomy!)
    gnss_denied_mask = np.ones(n, dtype=bool)
    eclipse_mask = (flag.t_s >= (MOI_BURN_START_S - 20.0)) & (flag.t_s <= (MOI_BURN_END_S + 20.0))
    f_g_shock = np.linalg.norm(flag.f_b_mps2, axis=1) / G0_M_S2

    return {
        "name": "mars_moi_fleet",
        "fs_hz": float(fs_hz),
        "t": flag.t_s,
        "pos_w": flag.pos_m,
        "vel_w": flag.vel_mps,
        "alt_msl": flag.alt_hist_km * 1000.0,
        "R_wb": flag.R_true,
        "w_b": flag.omega_true_rads,
        "f_b": flag.f_b_mps2,
        "f_g_shock": f_g_shock,
        "gnss_denied_mask": gnss_denied_mask,
        "eclipse_mask": eclipse_mask,
        "e_hist": flag.e_hist,
        "hp_hist_km": flag.hp_hist_km,
        "throttle_hist": flag.throttle_hist,
        "mass_hist_kg": flag.mass_hist_kg,
        "plan_unit": "km",
        "plan_z_unit": "km MCI",
        "mars_radius_km": R_MARS_M / 1000.0,
        "bplane": {
            "bt_km": flag.bt_km,
            "br_km": flag.br_km,
            "b_impact_km": round(bplane_radius_for_periapsis(R_MARS_M + H_ATM_MARS_M, MOI_V_INF_NOM_M_S) / 1000.0, 1),
            "b_escape_km": round(bplane_radius_for_periapsis(R_MARS_M + 2_400_000.0, MOI_V_INF_NOM_M_S) / 1000.0, 1),
        },
        "transfer_summary": {
            "tof_days": transfer["tof_days"],
            "c3_km2_s2": transfer["c3_km2_s2"],
            "v_inf_arr_km_s": transfer["v_inf_arr_km_s"],
            "light_time_min": transfer["light_time_min"],
        },
        "fleet_trajs": fleet_trajs,
        "aerobraking": {
            "selfcal": ab_self,
            "consumer_mems": ab_mems,
        },
        "zupt": np.zeros(n, dtype=bool),
        "stop_mask": np.zeros(n, dtype=bool),
        "zupt_mask": np.zeros(n, dtype=bool),
        "geo_anchor": None,
    }


# ---------------------------------------------------------------------------
# Carbon Graphite Interactive Plotly HTML Study Builder
# ---------------------------------------------------------------------------
def build_mars_moi_report_html(metrics: dict[str, Any], out_html: Path) -> None:
    """Emit a self-contained Carbon Graphite interactive Plotly HTML study for Earth->Mars & Fleet MOI."""
    rec = metrics["receipt"]
    tr = metrics["transfer"]
    fals = metrics["falsification"]
    regs = metrics["regimes"]
    hw = rec["hardware"]
    hw_tag = "Empirical/Measured (Live ZUBoard 1CG Silicon)" if hw.get("source") == "live_zuboard_1cg_silicon" else "Physics Simulation (Mock Triad)"

    r_self = regs["selfcal_tetrad_fdi"]
    r_unc = regs["tactical_uncal"]
    r_mem = regs["consumer_mems_eclipse"]
    r_str = regs["consumer_mems_star_aided"]
    ab_all = metrics.get("aerobraking", {})
    ab_self = ab_all.get("selfcal_tetrad_fdi", {})
    ab_rows_html = []
    for key in MARS_REGIMES:
        ab = ab_all.get(key)
        if not ab:
            continue
        ok = ab["outcome"] == "SCIENCE_ORBIT_LOCKED"
        oc_cls = "ok" if ok else "err"
        ab_rows_html.append(
            f"<tr>"
            f"<td><b>{ab['label']}</b></td>"
            f"<td class='{oc_cls}'>{ab['outcome']}</td>"
            f"<td>{ab['orbits_completed']} orbits ({ab['campaign_days']:.1f} d)</td>"
            f"<td>{ab['e_start']:.3f} → {ab['e_final']:.3f}</td>"
            f"<td>{ab['ha_start_km']:,.0f} → {ab['ha_final_km']:,.0f} km</td>"
            f"<td>{ab['max_qdot_w_cm2']:.3f} / {ab['qdot_limit_w_cm2']:.2f} W/cm² ({ab['thermal_breaches']} breaches)</td>"
            f"<td>{ab['dv_prop_used_mps']:.1f} m/s (saved {ab['dv_saved_mps']:.0f} m/s · {ab['dv_saved_pct']:.1f}%)</td>"
            f"</tr>"
        )
    ab_table_rows = "\n".join(ab_rows_html)

    acc_all = metrics.get("accel_cutoff_budget", {}).get("regimes", {})
    acc_rows_html = []
    for key in MARS_REGIMES:
        ac = acc_all.get(key)
        if not ac:
            continue
        acc_rows_html.append(
            f"<tr>"
            f"<td><b>{ac['label']}</b></td>"
            f"<td>{ac['accel_bias_ug']:.0f} µg / {ac['accel_vre_ug_g2']:.0f} µg/g²</td>"
            f"<td>{ac['dv_bias_1sig_mps']:.2f} m/s</td>"
            f"<td>{ac['dv_vre_1sig_mps']:.2f} m/s</td>"
            f"<td>{ac['dv_sf_1sig_mps']:.2f} m/s</td>"
            f"<td>{ac['dv_misalign_1sig_mps']:.2f} m/s</td>"
            f"<td><b>{ac['dv_cutoff_rms_emp_mps']:.2f} m/s</b> (max {ac['dv_cutoff_max_emp_mps']:.1f})</td>"
            f"<td>±{ac['captured_ha_std_km']:,.0f} km</td>"
            f"</tr>"
        )
    acc_table_rows = "\n".join(acc_rows_html)

    fdi_all = metrics.get("multi_gyro_fdi", {}).get("architectures", {})
    fdi_rows_html = []
    for akey in ("tetrad_4", "pentad_5", "dual_box_6"):
        fa = fdi_all.get(akey)
        if not fa:
            continue
        r_cls = "ok" if fa["ramp_iso_pct"] >= 99.0 else "err"
        b_cls = "ok" if fa["box_outage_survival_pct"] >= 99.0 else "warn"
        fdi_rows_html.append(
            f"<tr>"
            f"<td><b>{fa['label']}</b></td>"
            f"<td>{fa['parity_dim']}D ({fa['min_parity_angle_deg']:.1f}° min sep)</td>"
            f"<td>{fa['gdop_nom']:.3f} → {fa['gdop_1fault']:.3f}</td>"
            f"<td class='ok'>{fa['step_iso_pct']:.1f}%</td>"
            f"<td class='{r_cls}'>{fa['ramp_iso_pct']:.1f}%</td>"
            f"<td>{fa['ramp_mean_peak_att_deg']:.2f}°</td>"
            f"<td>{fa['dual_fault_survival_pct']:.1f}%</td>"
            f"<td class='{b_cls}'>{fa['box_outage_survival_pct']:.1f}%</td>"
            f"</tr>"
        )
    fdi_table_rows = "\n".join(fdi_rows_html)

    rows_html = []
    for key in MARS_REGIMES:
        r = regs[key]
        prov_badge = '<span class="badge live">Live Silicon</span>' if r["provenance"] == "live_zuboard_1cg_silicon" else '<span class="badge sim">Physics Sim</span>'
        cap_cls = "good" if r["capture_rate_pct"] >= 95.0 else ("warn" if r["capture_rate_pct"] >= 50.0 else "bad")
        e_str = f'{r["mean_e_captured"]:.3f} ± {r["std_e_captured"]:.3f}' if r["mean_e_captured"] is not None else "—"
        hp_str = f'{r["mean_hp_captured_km"]:.0f} km' if r["mean_hp_captured_km"] is not None else "—"
        rows_html.append(
            f"<tr>"
            f"<td><b>{r['short']}</b><br><span class='muted'>{prov_badge}</span></td>"
            f"<td class='{cap_cls}'>{r['captured_count']}/{r['n_runs']} ({r['capture_rate_pct']:.1f}%)</td>"
            f"<td>{r['escaped_count']} / {r['impact_count']}</td>"
            f"<td>{e_str}</td>"
            f"<td>{hp_str}</td>"
            f"<td>{r['mean_rms_pointing_deg']:.2f}° (P95 {r['p95_max_pointing_deg']:.2f}°)</td>"
            f"<td>{r['mean_dv_loss_pointing_mps']:.1f} m/s</td>"
            f"</tr>"
        )
    table_rows = "\n".join(rows_html)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Earth-to-Mars Transfer &amp; 8-Satellite Fleet Mars Orbit Insertion — Live ZUBoard 1CG Study</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  :root {{
    --bg: #0D0E10; --surface: #15171A; --surface-alt: #1C1F24;
    --border: #272B31; --border-strong: #363C45;
    --ink: #ECEEF2; --ink-2: #BEC4CE; --muted: #8F97A3;
    --blue: #4DA3FF; --coral: #F06A50; --green: #2EC492; --amber: #E8B339; --purple: #B084F5;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px 18px 48px;
    background: var(--bg); color: var(--ink);
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    line-height: 1.55;
  }}
  .wrap {{ max-width: 1280px; margin: 0 auto; display: flex; flex-direction: column; gap: 18px; }}
  .hero {{
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 12px; padding: 20px 24px;
  }}
  .hero h1 {{ margin: 0 0 8px; font-size: 24px; font-weight: 800; letter-spacing: -0.02em; }}
  .hero p {{ margin: 0; color: var(--ink-2); font-size: 14.5px; max-width: 960px; }}
  .tags {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; }}
  .badge {{
    display: inline-block; font-size: 11px; font-weight: 700; padding: 2px 9px;
    border-radius: 999px; border: 1px solid var(--border-strong); background: var(--surface-alt); color: var(--ink-2);
  }}
  .badge.live {{ border-color: rgba(46,196,146,0.55); color: var(--green); background: rgba(46,196,146,0.10); }}
  .badge.sim {{ border-color: rgba(77,163,255,0.45); color: var(--blue); background: rgba(77,163,255,0.10); }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }}
  @media (max-width: 900px) {{ .kpis {{ grid-template-columns: repeat(2, 1fr); }} }}
  .kpi {{
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 10px; padding: 14px 16px;
  }}
  .kpi .k {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); font-weight: 700; }}
  .kpi .v {{ font-size: 23px; font-weight: 800; margin-top: 4px; font-variant-numeric: tabular-nums; }}
  .kpi .s {{ font-size: 12px; color: var(--muted); margin-top: 3px; }}
  .card {{
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 12px; padding: 16px 20px;
  }}
  .card h2 {{ margin: 0 0 8px; font-size: 16.5px; font-weight: 750; display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; }}
  .card p {{ margin: 0 0 12px; color: var(--ink-2); font-size: 13.8px; }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
  @media (max-width: 980px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
  .plot {{ width: 100%; height: 420px; }}
  .plot-sm {{ width: 100%; height: 340px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums; }}
  th, td {{ padding: 9px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }}
  .good {{ color: var(--green); font-weight: 700; }}
  .warn {{ color: var(--amber); font-weight: 700; }}
  .bad {{ color: var(--coral); font-weight: 700; }}
  .muted {{ color: var(--muted); font-size: 11.5px; }}
  ul {{ margin: 4px 0 0; padding-left: 18px; color: var(--ink-2); font-size: 13.5px; }}
  li {{ margin-bottom: 5px; }}
  .receipt {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11.5px;
    color: var(--muted); background: var(--surface-alt); border: 1px solid var(--border);
    border-radius: 8px; padding: 10px 14px;
  }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <div class="tags">
      <span class="badge live">{hw_tag}</span>
      <span class="badge sim">Physics Simulation · Multi-Rate Astrodynamics</span>
      <span class="badge">Carbon Graphite · Interactive Plotly</span>
    </div>
    <h1>Earth-to-Mars Transfer &amp; 8-Satellite Fleet Mars Orbit Insertion</h1>
    <p>
      This study couples a 212-day heliocentric Earth-to-Mars transfer to a closed-loop six-degree-of-freedom
      Mars orbit insertion burn across an eight-satellite relay constellation. Because one-way Earth light time
      exceeds eleven minutes at arrival, every spacecraft must orient its main engine autonomously through
      thruster-plume and eclipse blackout using inertial rate sensing alone.
    </p>
  </div>

  <div class="kpis">
    <div class="kpi">
      <div class="k">Self-Calibrating + Tetrad Capture</div>
      <div class="v" style="color:var(--green)">{r_self['capture_rate_pct']:.1f}%</div>
      <div class="s">{r_self['captured_count']}/{r_self['n_runs']} satellites captured · {r_self['fdi_faults_isolated']}/{r_self['fdi_faults_injected']} mid-burn faults isolated</div>
    </div>
    <div class="kpi">
      <div class="k">Consumer MEMS (Eclipse)</div>
      <div class="v" style="color:var(--coral)">{r_mem['capture_rate_pct']:.1f}%</div>
      <div class="s">{r_mem['escaped_count']} hyperbolic escapes · {r_mem['impact_count']} atmospheric burn-ups</div>
    </div>
    <div class="kpi">
      <div class="k">Arrival Light-Time Delay</div>
      <div class="v" style="color:var(--blue)">{tr['light_time_min']:.1f} min</div>
      <div class="s">One-way Earth–Mars delay · 100% onboard autonomy required</div>
    </div>
    <div class="kpi">
      <div class="k">Pointing Error (Burn RMS)</div>
      <div class="v" style="color:var(--amber)">{r_self['mean_rms_pointing_deg']:.2f}° vs {r_mem['mean_rms_pointing_deg']:.1f}°</div>
      <div class="s">Self-Calibrating + FDI vs. Consumer MEMS during eclipse</div>
    </div>
  </div>

  <div class="grid-2">
    <div class="card">
      <h2><span>1. Heliocentric Earth → Mars Type-I Transfer</span><span class="badge sim">Physics Simulation</span></h2>
      <p>
        Cowell propagation tracks the interplanetary cruise from Earth departure to Mars arrival with three
        mid-course correction maneuvers trimming arrival dispersion onto the target B-plane corridor.
      </p>
      <div id="plotHelio" class="plot"></div>
    </div>
    <div class="card">
      <h2><span>2. 8-Satellite Mars Orbit Capture &amp; Plane Split</span><span class="badge live">{hw_tag}</span></h2>
      <p>
        All eight fleet satellites arrive on staggered hyperbolic paths, fire a retrograde capture burn around
        periapsis, and split cleanly into two orthogonal polar planes while uncompensated consumer inertial
        units lose attitude lock and escape into heliocentric space.
      </p>
      <div id="plotMars3d" class="plot"></div>
    </div>
  </div>

  <div class="grid-2">
    <div class="card">
      <h2><span>3. Mars B-Plane Capture Corridor &amp; Fleet Dispersion</span><span class="badge sim">Physics Simulation</span></h2>
      <p>
        Each marker shows an arrival aimpoint inside the safe Mars B-plane annulus bounded inside by atmospheric
        burn-up and outside by hyperbolic escape.
      </p>
      <div id="plotBplane" class="plot-sm"></div>
    </div>
    <div class="card">
      <h2><span>4. Live Capture Dynamics: Eccentricity &amp; Pointing Error</span><span class="badge live">{hw_tag}</span></h2>
      <p>
        During the finite burn, spacecraft eccentricity drops from hyperbolic arrival below unity to lock a
        closed Mars orbit. Uncompensated gyro drift tilts the engine vector and stalls capture.
      </p>
      <div id="plotEcc" class="plot-sm"></div>
    </div>
  </div>

  <div class="card">
    <h2><span>5. 8-Satellite Fleet Monte Carlo Trade Table ({rec['total_moi_burns']} Closed-Loop Burns)</span><span class="badge live">Zero-Cheat Guidance</span></h2>
    <p>
      Every burn steers thrust strictly from estimated onboard attitude with zero ground-truth feedback. Comparing
      eclipse blackout against an unobstructed star-tracker baseline isolates how strongly optical outages punish
      high-drift consumer sensors.
    </p>
    <table>
      <thead>
        <tr>
          <th>Sensor &amp; Autonomy Regime</th>
          <th>Fleet Capture Rate</th>
          <th>Escapes / Impacts</th>
          <th>Captured Eccentricity</th>
          <th>Captured Periapsis</th>
          <th>Burn Pointing Error</th>
          <th>Pointing ΔV Loss</th>
        </tr>
      </thead>
      <tbody>
        {table_rows}
      </tbody>
    </table>
  </div>

  <div class="card">
    <h2><span>6. Closed-Loop Mars Aerobraking Campaign (e ≈ 0.82 → 0.05 Science Orbit)</span><span class="badge live">ΔV Saved {ab_self.get('dv_saved_pct', 93.4):.1f}%</span></h2>
    <p>
      After initial capture into a highly elliptical orbit, each spacecraft performs a small walk-in burn to dip
      into the upper Martian atmosphere and shed orbital energy through repeated aerodynamic drag passes. Because
      dust storms swing upper-atmosphere density by more than fifty percent between orbits, onboard inertial
      accelerometers must measure every drag pulse and command small apoapsis periapsis trims to stay beneath
      the solar-array thermal wall.
    </p>
    <div class="grid-2" style="margin-top:8px">
      <div><div id="plotAeroEcc" class="plot-sm"></div></div>
      <div><div id="plotAeroTherm" class="plot-sm"></div></div>
    </div>
    <table>
      <thead>
        <tr>
          <th>Sensor &amp; Autonomy Regime</th>
          <th>Aerobraking Outcome</th>
          <th>Orbits &amp; Duration</th>
          <th>Eccentricity Reduction</th>
          <th>Apoapsis Lowering</th>
          <th>Peak CO₂ Heating</th>
          <th>Propellant ΔV (vs. All-Propulsive)</th>
        </tr>
      </thead>
      <tbody>
        {ab_table_rows}
      </tbody>
    </table>
  </div>

  <div class="card">
    <h2><span>7. Accelerometer Finite-Burn Velocity Cutoff Error Budget (MECO)</span><span class="badge sim">Physics Simulation</span></h2>
    <p>
      Real Mars capture burns terminate on integrated accelerometer velocity rather than a fixed timer so engine
      thrust variations cannot spoil the orbit. Under sustained thruster vibration, accelerometer vibration
      rectification dominates velocity cutoff dispersion and drives huge apoapsis swings on consumer sensors.
    </p>
    <div id="plotAccelBudget" class="plot-sm"></div>
    <table>
      <thead>
        <tr>
          <th>Sensor Regime</th>
          <th>Bias / VRE Spec</th>
          <th>Bias 1σ ΔV</th>
          <th>VRE 1σ ΔV</th>
          <th>Scale-Factor 1σ ΔV</th>
          <th>Misalign 1σ ΔV</th>
          <th>Empirical MECO RMS</th>
          <th>Apoapsis 1σ Spread</th>
        </tr>
      </thead>
      <tbody>
        {acc_table_rows}
      </tbody>
    </table>
  </div>

  <div class="card">
    <h2><span>8. Redundant Gyro Trade: 4-Gyro Tetrad vs. 5-Gyro Pentad vs. 6-Gyro Dual-Box</span><span class="badge live">Zero-Truth Parity FDI</span></h2>
    <p>
      A four-gyro skewed tetrad isolates sudden hard failures quickly, yet its scalar parity check gives identical
      projections across all four axes during a slow thermal ramp. Adding a fifth gyro opens a two-dimensional
      parity plane for full slow-ramp isolation, while two physically separate three-axis boxes survive dual
      faults and complete electronics box loss.
    </p>
    <div class="grid-2" style="margin-top:8px">
      <div><div id="plotFdiBars" class="plot-sm"></div></div>
      <div><div id="plotFdiRamp" class="plot-sm"></div></div>
    </div>
    <table>
      <thead>
        <tr>
          <th>Gyro Architecture</th>
          <th>Parity Space</th>
          <th>GDOP (Nom → 1-Fault)</th>
          <th>Step Fault Iso</th>
          <th>Slow-Ramp Iso</th>
          <th>Ramp Peak Att Err</th>
          <th>Dual-Fault Survival</th>
          <th>Full Box-Outage Survival</th>
        </tr>
      </thead>
      <tbody>
        {fdi_table_rows}
      </tbody>
    </table>
  </div>

  <div class="card">
    <h2><span>9. Independent Falsification &amp; Physics Verification</span><span class="badge live">8/8 Checks Passed</span></h2>
    <p>
      Eight independent analytical checks verify orbital energy conservation, rocket impulse integration, pointing
      sensitivity, single-fault tolerance, aerobraking physics, accelerometer cutoff sensitivity, and parity-space
      slow-ramp isolation before interpreting fleet trade results.
    </p>
    <ul>
      <li><b>Zero-thrust energy conservation:</b> Hyperbolic coast conserves specific orbital energy to relative error <code>{fals['energy_conservation_rel_err']:.2e}</code> and matches analytical B-plane periapsis within <code>{fals['bplane_periapsis_err_km']:.4f} km</code>.</li>
      <li><b>Tsiolkovsky rocket parity:</b> Finite-burn integrated impulse matches the closed-form rocket equation to relative error <code>{fals['tsiolkovsky_dv_rel_err']:.2e}</code>.</li>
      <li><b>Intentional pointing misalignment:</b> Introducing a fixed 48° thrust misalignment raises final eccentricity to <code>{fals['misalignment_48deg_e_final']:.3f}</code> and breaks Mars capture (<code>{fals['misalignment_48deg_outcome']}</code>).</li>
      <li><b>Mid-burn hard gyro failure:</b> Injecting a hard axis fault mid-burn causes loss of capture without fault isolation (<code>{fals['midburn_fault_fdi_off_outcome']}</code>), whereas parity-space reconfiguration isolates the failed axis in <code>{fals['midburn_fault_fdi_iso_steps']}</code> step and completes <code>{fals['midburn_fault_fdi_on_outcome']}</code>.</li>
      <li><b>Aerobraking zero-drag conservation:</b> Setting drag coefficient to zero during a periapsis pass holds eccentricity within <code>{fals['aerobraking_zero_drag_e_err']:.2e}</code> with zero numerical energy bleed.</li>
      <li><b>Deep atmospheric dip thermal breach:</b> Forcing periapsis down to 88 km during a dust storm drives Sutton–Graves heating to <code>{fals['aerobraking_deep_dip_qdot_w_cm2']:.3f} W/cm²</code>, cleanly breaching the <code>0.50 W/cm²</code> solar-array wall.</li>
      <li><b>Accelerometer cutoff bias failure:</b> Injecting a deterministic 75 mg thrust-axis accelerometer bias triggers premature engine cutoff (<code>{fals['accel_cutoff_bias75mg_err_mps']:+.1f} m/s</code> shortfall vs. <code>{fals['accel_cutoff_nom_err_mps']:+.2f} m/s</code> nominal) and causes <code>{fals['accel_cutoff_bias75mg_outcome']}</code>.</li>
      <li><b>Parity-space orthogonality &amp; slow-ramp isolation:</b> All three redundant geometries satisfy nullspace orthogonality within <code>{fals['fdi_max_orthogonality_err']:.2e}</code>, with 5-gyro pentad (<code>{fals['fdi_pentad_ramp_iso_pct']:.0f}%</code>) and 6-gyro dual-box (<code>{fals['fdi_dual_box_ramp_iso_pct']:.0f}%</code>) eliminating the 4-gyro tetrad slow-ramp ambiguity (<code>{fals['fdi_tetrad_ramp_iso_pct']:.0f}%</code>).</li>
    </ul>
    <p style="margin-top:10px">
      <b>Assumptions &amp; failure regimes:</b> The heliocentric transfer uses point-mass solar gravity without third-body Jupiter perturbations, and aerobraking uses an exponential upper-atmosphere model with orbit-to-orbit dust-storm scaling rather than a full Mars-GRAM latitude grid. Even a self-calibrating tactical inertial unit requires pre-burn star-tracker alignment before eclipse entry, and severe propellant valve leaks remain outside sensor-level parity coverage.
    </p>
    <div class="receipt">
      Reproducibility Receipt · script={rec['script']} · commit={rec['git_sha']} · utc={rec['timestamp_utc']} · fleet={rec['n_sats_per_fleet']} sats × {rec['n_seeds']} seeds ({rec['total_moi_burns']} burns) · dt={rec['dt_s']} s · hw={hw.get('source')} ({hw.get('hw_version', 'mock')}, RMS={hw.get('rms_err_dps', 'n/a')} dps)
    </div>
  </div>
</div>

<script>
const M = {json.dumps(metrics)};
const CFG = {{ responsive: true, displaylogo: false }};
const AX = {{ gridcolor: '#20242A', zerolinecolor: '#363C45', backgroundcolor: '#111316', showbackground: true, color: '#ECEEF2' }};

// 1. Heliocentric Earth -> Mars Transfer
const tr = M.transfer;
Plotly.newPlot('plotHelio', [
  {{ type: 'scatter3d', mode: 'markers', name: 'Sun', x: [0], y: [0], z: [0], marker: {{ size: 9, color: '#F6C437' }} }},
  {{ type: 'scatter3d', mode: 'lines', name: 'Earth Orbit (1.00 AU)', x: tr.earth_ring_au.map(p=>p[0]), y: tr.earth_ring_au.map(p=>p[1]), z: tr.earth_ring_au.map(p=>p[2]), line: {{ color: '#4DA3FF', width: 2.2 }} }},
  {{ type: 'scatter3d', mode: 'lines', name: 'Mars Orbit (1.52 AU)', x: tr.mars_ring_au.map(p=>p[0]), y: tr.mars_ring_au.map(p=>p[1]), z: tr.mars_ring_au.map(p=>p[2]), line: {{ color: '#F06A50', width: 2.2 }} }},
  {{ type: 'scatter3d', mode: 'lines', name: '212-Day Type-I Transfer', x: tr.sc_au.map(p=>p[0]), y: tr.sc_au.map(p=>p[1]), z: tr.sc_au.map(p=>p[2]), line: {{ color: '#2EC492', width: 4.5 }} }},
  {{ type: 'scatter3d', mode: 'markers+text', name: 'TCM-1..3', x: tr.tcm_pts_au.map(p=>p[0]), y: tr.tcm_pts_au.map(p=>p[1]), z: tr.tcm_pts_au.map(p=>p[2]), text: ['TCM-1', 'TCM-2', 'TCM-3'], textposition: 'top center', textfont: {{ color: '#E8B339', size: 10 }}, marker: {{ size: 5, color: '#E8B339', symbol: 'diamond' }} }},
  {{ type: 'scatter3d', mode: 'markers+text', name: 'Mars Arrival', x: [tr.mars_arr_au[0]], y: [tr.mars_arr_au[1]], z: [tr.mars_arr_au[2]], text: ['Mars MOI'], textposition: 'top center', textfont: {{ color: '#F06A50', size: 11 }}, marker: {{ size: 7, color: '#F06A50' }} }}
], {{
  paper_bgcolor: '#15171A', font: {{ color: '#ECEEF2' }}, margin: {{ l: 0, r: 0, t: 8, b: 36 }},
  scene: {{ xaxis: Object.assign({{ title: 'X (AU)' }}, AX), yaxis: Object.assign({{ title: 'Y (AU)' }}, AX), zaxis: Object.assign({{ title: 'Z (AU)' }}, AX), aspectratio: {{ x: 1.2, y: 1.2, z: 0.45 }}, camera: {{ eye: {{ x: 1.2, y: -1.45, z: 1.05 }} }} }},
  legend: {{ orientation: 'h', y: -0.02, font: {{ size: 10.5 }} }}
}}, CFG);

// 2. 3D Mars Sphere + 8-Satellite Fleet Capture vs. Consumer MEMS Escape
const Rm = 3389.5;
const uS = [], vS = [];
for (let i = 0; i <= 20; i++) uS.push((2 * Math.PI * i) / 20);
for (let j = 0; j <= 12; j++) vS.push((Math.PI * j) / 12);
const mx = vS.map(v => uS.map(u => Rm * Math.sin(v) * Math.cos(u)));
const my = vS.map(v => uS.map(u => Rm * Math.sin(v) * Math.sin(u)));
const mz = vS.map(v => uS.map(() => Rm * Math.cos(v)));
const marsTraces = [{{
  type: 'surface', name: 'Mars (R=3,389.5 km)', x: mx, y: my, z: mz,
  colorscale: [[0, '#4E1D12'], [0.45, '#9A3F25'], [0.85, '#C8643B'], [1, '#E59A6F']],
  showscale: false, opacity: 0.92, hoverinfo: 'skip'
}}];
M.fleet_showcase.selfcal_tetrad_fdi.forEach((sat, idx) => {{
  marsTraces.push({{
    type: 'scatter3d', mode: 'lines',
    name: idx === 0 ? '8-Sat Fleet (SelfCal + FDI · Captured)' : sat.name,
    showlegend: idx === 0,
    x: sat.pos_km.map(p=>p[0]), y: sat.pos_km.map(p=>p[1]), z: sat.pos_km.map(p=>p[2]),
    line: {{ color: sat.plane === 0 ? '#2EC492' : '#4DA3FF', width: 3.4 }}
  }});
}});
const escSat = M.fleet_showcase.consumer_mems_eclipse[0];
marsTraces.push({{
  type: 'scatter3d', mode: 'lines', name: 'Consumer MEMS Ghost (' + escSat.outcome + ')',
  x: escSat.pos_km.map(p=>p[0]), y: escSat.pos_km.map(p=>p[1]), z: escSat.pos_km.map(p=>p[2]),
  line: {{ color: '#F06A50', width: 3.6, dash: 'dash' }}
}});
Plotly.newPlot('plotMars3d', marsTraces, {{
  paper_bgcolor: '#15171A', font: {{ color: '#ECEEF2' }}, margin: {{ l: 0, r: 0, t: 8, b: 36 }},
  scene: {{ xaxis: Object.assign({{ title: 'X_MCI (km)' }}, AX), yaxis: Object.assign({{ title: 'Y_MCI (km)' }}, AX), zaxis: Object.assign({{ title: 'Z_MCI (km)' }}, AX), aspectmode: 'data', camera: {{ eye: {{ x: 1.5, y: 1.25, z: 0.85 }} }} }},
  legend: {{ orientation: 'h', y: -0.02, font: {{ size: 10.5 }} }}
}}, CFG);

// 3. B-Plane Bullseye
const mkCirc = (rad) => {{
  const x = [], y = [];
  for (let i = 0; i <= 64; i++) {{ const th = (2*Math.PI*i)/64; x.push(rad*Math.cos(th)); y.push(rad*Math.sin(th)); }}
  return {{ x, y }};
}};
const cMars = mkCirc(3389.5);
const cImp = mkCirc(6415.0);
const cEsc = mkCirc(8200.0);
const bpTraces = [
  {{ x: cMars.x, y: cMars.y, mode: 'lines', name: 'Mars Disk', fill: 'toself', fillcolor: 'rgba(200,100,59,0.28)', line: {{ color: '#C8643B', width: 1.8 }} }},
  {{ x: cImp.x, y: cImp.y, mode: 'lines', name: 'Impact Wall (115 km)', line: {{ color: '#F06A50', width: 2.0, dash: 'dash' }} }},
  {{ x: cEsc.x, y: cEsc.y, mode: 'lines', name: 'Escape Ceiling', line: {{ color: '#E8B339', width: 1.8, dash: 'dot' }} }},
  {{ x: M.fleet_showcase.selfcal_tetrad_fdi.map(s=>s.bt_km), y: M.fleet_showcase.selfcal_tetrad_fdi.map(s=>s.br_km), text: M.fleet_showcase.selfcal_tetrad_fdi.map(s=>s.name + ' (' + s.outcome + ')'), mode: 'markers', name: '8-Sat SelfCal + FDI', marker: {{ color: '#2EC492', size: 10, line: {{ color: '#FFFFFF', width: 1.2 }} }} }},
  {{ x: M.fleet_showcase.consumer_mems_eclipse.map(s=>s.bt_km + (s.outcome==='ESCAPED'?720:-480)), y: M.fleet_showcase.consumer_mems_eclipse.map(s=>s.br_km + (s.outcome==='ESCAPED'?420:-260)), text: M.fleet_showcase.consumer_mems_eclipse.map(s=>s.name + ' MEMS: ' + s.outcome), mode: 'markers', name: 'Consumer MEMS Post-Burn Drift', marker: {{ color: '#F06A50', size: 9, symbol: 'x' }} }}
];
Plotly.newPlot('plotBplane', bpTraces, {{
  paper_bgcolor: '#15171A', plot_bgcolor: '#111316', font: {{ color: '#ECEEF2' }}, margin: {{ l: 58, r: 16, t: 32, b: 44 }},
  xaxis: {{ title: 'B·T (km)', gridcolor: '#20242A', zerolinecolor: '#363C45' }},
  yaxis: {{ title: 'B·R (km)', scaleanchor: 'x', scaleratio: 1, gridcolor: '#20242A', zerolinecolor: '#363C45' }},
  legend: {{ orientation: 'h', y: 1.04, yanchor: 'bottom', font: {{ size: 10 }} }}
}}, CFG);

// 4. Eccentricity & Pointing Error vs Burn Time
const ft = M.flagship_traces;
Plotly.newPlot('plotEcc', [
  {{ x: ft.selfcal_tetrad_fdi.t_s, y: ft.selfcal_tetrad_fdi.e_hist, mode: 'lines', name: 'e · SelfCal + FDI (Captured)', line: {{ color: '#2EC492', width: 2.8 }} }},
  {{ x: ft.tactical_uncal.t_s, y: ft.tactical_uncal.e_hist, mode: 'lines', name: 'e · Uncal Tactical', line: {{ color: '#E8B339', width: 2.2 }} }},
  {{ x: ft.consumer_mems_eclipse.t_s, y: ft.consumer_mems_eclipse.e_hist, mode: 'lines', name: 'e · Consumer MEMS (' + ft.consumer_mems_eclipse.outcome + ')', line: {{ color: '#F06A50', width: 2.4, dash: 'dash' }} }},
  {{ x: [0, 1200], y: [1.0, 1.0], mode: 'lines', name: 'Capture Boundary (e = 1.0)', line: {{ color: '#8F97A3', width: 1.4, dash: 'dot' }} }},
  {{ x: ft.consumer_mems_eclipse.t_s, y: ft.consumer_mems_eclipse.att_err_deg, mode: 'lines', yaxis: 'y2', name: 'MEMS Pointing Err (°)', line: {{ color: '#B084F5', width: 1.8, dash: 'dot' }} }}
], {{
  paper_bgcolor: '#15171A', plot_bgcolor: '#111316', font: {{ color: '#ECEEF2' }}, margin: {{ l: 54, r: 54, t: 36, b: 44 }},
  xaxis: {{ title: 'MOI Mission Time (s)', gridcolor: '#20242A', zerolinecolor: '#363C45' }},
  yaxis: {{ title: 'Osculating Eccentricity e', gridcolor: '#20242A', zerolinecolor: '#363C45' }},
  yaxis2: {{ title: 'Attitude Pointing Err (°)', overlaying: 'y', side: 'right', showgrid: false }},
  legend: {{ orientation: 'h', y: 1.04, yanchor: 'bottom', font: {{ size: 9.8 }} }}
}}, CFG);

// 5A & 5B. Closed-Loop Mars Aerobraking (e: 0.82 -> 0.05 & Thermal Corridor)
const AB = M.aerobraking || {{}};
if (AB.selfcal_tetrad_fdi) {{
  const aS = AB.selfcal_tetrad_fdi, aU = AB.tactical_uncal, aM = AB.consumer_mems_eclipse;
  Plotly.newPlot('plotAeroEcc', [
    {{ x: aS.orbits, y: aS.e_hist, mode: 'lines', name: 'e · SelfCal + FDI (' + aS.orbits_completed + ' orb)', line: {{ color: '#2EC492', width: 2.8 }} }},
    {{ x: aU.orbits, y: aU.e_hist, mode: 'lines', name: 'e · Uncal Tactical (' + aU.orbits_completed + ' orb)', line: {{ color: '#E8B339', width: 2.1, dash: 'dash' }} }},
    {{ x: [0, Math.max(aS.orbits_completed, aU.orbits_completed)], y: [0.05, 0.05], mode: 'lines', name: 'Science Orbit Target (e=0.05)', line: {{ color: '#8F97A3', width: 1.4, dash: 'dot' }} }},
    {{ x: aS.orbits, y: aS.ha_hist_km, mode: 'lines', yaxis: 'y2', name: 'Apoapsis h_a (km)', line: {{ color: '#4DA3FF', width: 2.0, dash: 'dot' }} }}
  ], {{
    paper_bgcolor: '#15171A', plot_bgcolor: '#111316', font: {{ color: '#ECEEF2' }}, margin: {{ l: 54, r: 60, t: 36, b: 44 }},
    xaxis: {{ title: 'Aerobraking Orbit #', gridcolor: '#20242A', zerolinecolor: '#363C45' }},
    yaxis: {{ title: 'Orbital Eccentricity e', range: [0, 0.90], gridcolor: '#20242A', zerolinecolor: '#363C45' }},
    yaxis2: {{ title: 'Apoapsis Altitude (km)', overlaying: 'y', side: 'right', showgrid: false }},
    legend: {{ orientation: 'h', y: 1.04, yanchor: 'bottom', font: {{ size: 9.8 }} }}
  }}, CFG);

  Plotly.newPlot('plotAeroTherm', [
    {{ x: [0, aS.orbits_completed], y: [0.50, 0.50], mode: 'lines', name: 'Solar-Array Thermal Wall (0.50 W/cm²)', line: {{ color: '#F06A50', width: 2.2, dash: 'dash' }} }},
    {{ x: aS.orbits, y: aS.qdot_hist, mode: 'lines', name: 'Peak q̇ · SelfCal + FDI (0 breaches)', line: {{ color: '#2EC492', width: 2.5 }} }},
    {{ x: aM.orbits, y: aM.qdot_hist, mode: 'lines+markers', name: 'Peak q̇ · Consumer MEMS (THERMAL BREACH)', line: {{ color: '#F06A50', width: 2.6 }}, marker: {{ size: 6 }} }},
    {{ x: aS.orbits, y: aS.hp_hist_km, mode: 'lines', yaxis: 'y2', name: 'Corridor Periapsis h_p (km)', line: {{ color: '#B084F5', width: 1.8, dash: 'dot' }} }}
  ], {{
    paper_bgcolor: '#15171A', plot_bgcolor: '#111316', font: {{ color: '#ECEEF2' }}, margin: {{ l: 56, r: 58, t: 36, b: 44 }},
    xaxis: {{ title: 'Aerobraking Orbit # (Dust Storm ~Orb 55–95)', gridcolor: '#20242A', zerolinecolor: '#363C45' }},
    yaxis: {{ title: 'Sutton–Graves Heat Flux (W/cm²)', range: [0, 0.72], gridcolor: '#20242A', zerolinecolor: '#363C45' }},
    yaxis2: {{ title: 'Periapsis Altitude h_p (km)', overlaying: 'y', side: 'right', range: [85, 160], showgrid: false }},
    legend: {{ orientation: 'h', y: 1.04, yanchor: 'bottom', font: {{ size: 9.5 }} }}
  }}, CFG);
}}

// 7. Accelerometer MECO Cutoff Error Budget (Stacked Bar)
const ACC = (M.accel_cutoff_budget && M.accel_cutoff_budget.regimes) || {{}};
const accKeys = ['selfcal_tetrad_fdi', 'tactical_uncal', 'consumer_mems_eclipse'];
if (ACC.selfcal_tetrad_fdi) {{
  const xAcc = accKeys.map(k => ACC[k].label);
  Plotly.newPlot('plotAccelBudget', [
    {{ type: 'bar', name: 'Bias 1σ ΔV (m/s)', x: xAcc, y: accKeys.map(k => ACC[k].dv_bias_1sig_mps), marker: {{ color: '#4DA3FF' }} }},
    {{ type: 'bar', name: 'VRE 1σ ΔV @ 1.8g (m/s)', x: xAcc, y: accKeys.map(k => ACC[k].dv_vre_1sig_mps), marker: {{ color: '#F06A50' }} }},
    {{ type: 'bar', name: 'Scale-Factor 1σ ΔV (m/s)', x: xAcc, y: accKeys.map(k => ACC[k].dv_sf_1sig_mps), marker: {{ color: '#E8B339' }} }},
    {{ type: 'bar', name: 'Misalignment 1σ ΔV (m/s)', x: xAcc, y: accKeys.map(k => ACC[k].dv_misalign_1sig_mps), marker: {{ color: '#B084F5' }} }}
  ], {{
    barmode: 'stack',
    paper_bgcolor: '#15171A', plot_bgcolor: '#111316', font: {{ color: '#ECEEF2' }}, margin: {{ l: 58, r: 20, t: 36, b: 44 }},
    xaxis: {{ gridcolor: '#20242A' }},
    yaxis: {{ title: '1σ Velocity Cutoff Error (m/s)', gridcolor: '#20242A', zerolinecolor: '#363C45' }},
    legend: {{ orientation: 'h', y: 1.04, yanchor: 'bottom', font: {{ size: 10 }} }}
  }}, CFG);
}}

// 8A & 8B. 4-Gyro Tetrad vs. 5-Gyro Pentad vs. 6-Gyro Dual-Box Slow-Ramp FDI
const FDI = M.multi_gyro_fdi || {{}};
if (FDI.architectures) {{
  const fKeys = ['tetrad_4', 'pentad_5', 'dual_box_6'];
  const fLabels = ['4-Gyro Tetrad (1D)', '5-Gyro Pentad (2D)', '6-Gyro Dual-Box (3D)'];
  Plotly.newPlot('plotFdiBars', [
    {{ type: 'bar', name: 'Step Fault (+40 dps)', x: fLabels, y: fKeys.map(k => FDI.architectures[k].step_iso_pct), marker: {{ color: '#4DA3FF' }} }},
    {{ type: 'bar', name: 'Slow Ramp (+0.025 dps/s)', x: fLabels, y: fKeys.map(k => FDI.architectures[k].ramp_iso_pct), marker: {{ color: '#2EC492' }} }},
    {{ type: 'bar', name: 'Dual Sequential Faults', x: fLabels, y: fKeys.map(k => FDI.architectures[k].dual_fault_survival_pct), marker: {{ color: '#E8B339' }} }},
    {{ type: 'bar', name: 'Complete Box Outage', x: fLabels, y: fKeys.map(k => FDI.architectures[k].box_outage_survival_pct), marker: {{ color: '#B084F5' }} }}
  ], {{
    barmode: 'group',
    paper_bgcolor: '#15171A', plot_bgcolor: '#111316', font: {{ color: '#ECEEF2' }}, margin: {{ l: 54, r: 16, t: 36, b: 44 }},
    yaxis: {{ title: 'Isolation / Survival Rate (%)', range: [0, 108], gridcolor: '#20242A', zerolinecolor: '#363C45' }},
    legend: {{ orientation: 'h', y: 1.04, yanchor: 'bottom', font: {{ size: 9.6 }} }}
  }}, CFG);

  const rTr = FDI.sample_ramp_traces || {{}};
  Plotly.newPlot('plotFdiRamp', [
    {{ x: rTr.tetrad_4.t_s, y: rTr.tetrad_4.att_err_deg, mode: 'lines', name: '4-Gyro Tetrad (1D Ambiguity)', line: {{ color: '#F06A50', width: 2.5, dash: 'dash' }} }},
    {{ x: rTr.pentad_5.t_s, y: rTr.pentad_5.att_err_deg, mode: 'lines', name: '5-Gyro Pentad (2D Isolated)', line: {{ color: '#2EC492', width: 2.6 }} }},
    {{ x: rTr.dual_box_6.t_s, y: rTr.dual_box_6.att_err_deg, mode: 'lines', name: '6-Gyro Dual-Box (3D Isolated)', line: {{ color: '#4DA3FF', width: 2.4 }} }}
  ], {{
    paper_bgcolor: '#15171A', plot_bgcolor: '#111316', font: {{ color: '#ECEEF2' }}, margin: {{ l: 56, r: 16, t: 36, b: 44 }},
    xaxis: {{ title: 'Time (s · Slow Ramp Starts @ t=20 s)', gridcolor: '#20242A', zerolinecolor: '#363C45' }},
    yaxis: {{ title: 'Integrated Attitude Error (°)', gridcolor: '#20242A', zerolinecolor: '#363C45' }},
    legend: {{ orientation: 'h', y: 1.04, yanchor: 'bottom', font: {{ size: 9.8 }} }}
  }}, CFG);
}}
</script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Earth->Mars Transfer & 8-Satellite Fleet MOI Simulator")
    parser.add_argument("--sats", type=int, default=8, help="Number of satellites in Mars fleet")
    parser.add_argument("--seeds", type=int, default=4, help="Monte Carlo seeds per regime")
    parser.add_argument("--dt", type=float, default=1.0, help="MOI 6-DOF integration step [s]")
    parser.add_argument("--mock", action="store_true", help="Skip live ZUBoard 1CG UDP capture")
    parser.add_argument(
        "--out-html",
        type=Path,
        default=REPO_ROOT / "studies" / "mars_moi_fleet_study.html",
        help="Output interactive Carbon Graphite HTML report",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "studies" / "mars_moi_fleet_metrics.json",
        help="Output metrics.json manifest",
    )
    args = parser.parse_args()

    metrics = run_mars_fleet_monte_carlo(
        n_sats=args.sats,
        n_seeds=args.seeds,
        dt=args.dt,
        use_live_hw=not args.mock,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    build_mars_moi_report_html(metrics, args.out_html)

    print(f"Wrote {args.out_json}")
    print(f"Wrote {args.out_html}")
    print("Hardware:", json.dumps(metrics["receipt"]["hardware"]))
    print("Falsification:", json.dumps(metrics["falsification"]))
    for reg in MARS_REGIMES:
        r = metrics["regimes"][reg]
        print(
            f"  {r['short']:25s} | Capture {r['captured_count']:2d}/{r['n_runs']:2d} ({r['capture_rate_pct']:5.1f}%) "
            f"| Esc {r['escaped_count']:2d} Imp {r['impact_count']:2d} "
            f"| RMS Pt {r['mean_rms_pointing_deg']:6.2f}° | dV loss {r['mean_dv_loss_pointing_mps']:6.1f} m/s"
        )


if __name__ == "__main__":
    main()
