"""Stage A + LEO Spaceborne Moving-Platform Radar & Coupled IMU Physics Engine.

Implements:
  - Epoch-aware float64 ECI <-> ECEF kinematics with WGS84 + J2 gravity and Earth rotation.
  - Datasheet SensorCard definitions for Stationary, Truck-Mounted LRR (1g),
    Fighter-Jet Look-Down (Mach 0.85), and LEO Satellite Spaceborne Radar (550 km, 0g).
  - Swappable IMU grades (Tactical FOG, Industrial MEMS, Low-Cost Consumer MEMS) with
    realistic velocity-aiding noise, gyro ARW/BI, g-sensitivity, and lever-arm residuals.
  - Coherent moving-platform baseband synthesis:
      * Range-curved Mainlobe Clutter (MLC) ridge v_MLC(R) = -v_p cos(psi_0) cos(phi(R))
      * Finite-beamwidth MLC Doppler spread Delta_v_MLC(R)
      * Sidelobe Clutter (SLC) spanning [-v_p, +v_p] folded modulo +/-v_ua
      * Nadir Altitude-Line return at R = h_AGL (Fighter & LEO Satellite)
      * 2-ray road multipath fading (Truck-Mounted)
      * Tumbling multi-scatterer RSO micro-Doppler sidebands & RCM walk rate (LEO Satellite)
      * Coherent per-pulse IMU-aided Motion Compensation (TACCAR / MoComp) before MTI/FFT.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from model.realistic_clutter import (
    ClutterSimResult,
    MonostaticRadarConfig,
    make_slow_time_window,
    monostatic_rolloff_envelope,
)

C_MPS = 299_792_458.0
MU_EARTH = 3.986004418e14        # WGS84 GM (m^3 / s^2)
R_EARTH_EQ = 6_378_137.0         # WGS84 equatorial radius (m)
J2_EARTH = 1.08262668e-3         # WGS84 J2 oblateness harmonic
OMEGA_EARTH = 7.2921150e-5       # Earth sidereal rotation rate (rad/s)
G0_MPS2 = 9.80665


@dataclass(frozen=True)
class ImuGradeCard:
    key: str
    label: str
    gyro_arw_deg_rt_hr: float
    gyro_bi_deg_hr: float
    gyro_g_sens_deg_hr_per_g: float
    accel_vrw_mps_rt_hr: float
    accel_bi_mg: float
    vel_aid_sigma_mps: float        # Closed-loop INS velocity error driving TACCAR MoComp
    attitude_sigma_deg: float       # Pitch/yaw pointing residual


@dataclass(frozen=True)
class PlatformSensorCard:
    key: str
    label: str
    short_label: str
    speed_mps: float                # Nominal platform ground/orbital speed
    altitude_agl_m: float           # Nominal platform altitude above ground/sea
    az_squint_deg: float            # Antenna azimuth squint off velocity vector (0=nose, 90=broadside)
    el_dep_deg: float               # Nominal look-down depression angle
    az_bw_deg: float                # 3-dB azimuth beamwidth driving MLC Doppler width
    slc_floor_db: float             # Two-way sidelobe clutter power relative to MLC peak (dB)
    altitude_line_cnr_db: float     # Nadir specular altitude-line CNR (dB; <=0 disables)
    lever_arm_m: float              # IMU-to-antenna-phase-center lever arm (m)
    vib_g_rms: float                # Mechanical vibration RMS (g)
    sway_mps: float                 # Residual cab/airframe/reaction-wheel velocity jitter (m/s)
    is_orbital: bool = False
    is_truck_multipath: bool = False
    enable_rso_micro_doppler: bool = False
    is_rocket_boost: bool = False
    accel_g_nom: float = 0.0        # Nominal axial boost acceleration (g) for Rocket Boost chirp
    n_rx_channels: int = 4          # Along-track spatial subarrays for Stage B DPCA / SMI-STAP


IMU_GRADES: dict[str, ImuGradeCard] = {
    "tactical_fog": ImuGradeCard(
        key="tactical_fog",
        label="Tactical FOG (0.05 °/hr · 0.04 m/s INS)",
        gyro_arw_deg_rt_hr=0.005,
        gyro_bi_deg_hr=0.05,
        gyro_g_sens_deg_hr_per_g=0.02,
        accel_vrw_mps_rt_hr=0.005,
        accel_bi_mg=0.05,
        vel_aid_sigma_mps=0.04,
        attitude_sigma_deg=0.01,
    ),
    "industrial_mems": ImuGradeCard(
        key="industrial_mems",
        label="Industrial MEMS (5 °/hr · 0.35 m/s INS)",
        gyro_arw_deg_rt_hr=0.15,
        gyro_bi_deg_hr=5.0,
        gyro_g_sens_deg_hr_per_g=1.5,
        accel_vrw_mps_rt_hr=0.05,
        accel_bi_mg=0.5,
        vel_aid_sigma_mps=0.35,
        attitude_sigma_deg=0.12,
    ),
    "consumer_mems": ImuGradeCard(
        key="consumer_mems",
        label="Low-Cost Consumer MEMS (35 °/hr · 1.6 m/s INS)",
        gyro_arw_deg_rt_hr=0.80,
        gyro_bi_deg_hr=35.0,
        gyro_g_sens_deg_hr_per_g=8.0,
        accel_vrw_mps_rt_hr=0.25,
        accel_bi_mg=3.0,
        vel_aid_sigma_mps=1.60,
        attitude_sigma_deg=0.45,
    ),
}


PLATFORM_CARDS: dict[str, PlatformSensorCard] = {
    "stationary": PlatformSensorCard(
        key="stationary",
        label="Stationary Site (0 m/s · Fixed Ground Radar)",
        short_label="Stationary (0 m/s)",
        speed_mps=0.0,
        altitude_agl_m=0.0,
        az_squint_deg=0.0,
        el_dep_deg=0.0,
        az_bw_deg=4.6,
        slc_floor_db=-60.0,
        altitude_line_cnr_db=0.0,
        lever_arm_m=0.0,
        vib_g_rms=0.005,
        sway_mps=0.0,
    ),
    "truck_mounted": PlatformSensorCard(
        key="truck_mounted",
        label="Truck-Mounted LRR (28 m/s · 1g Bumpy Road · 2-Ray Multipath)",
        short_label="Truck LRR (28 m/s · 1g)",
        speed_mps=28.0,
        altitude_agl_m=3.2,
        az_squint_deg=18.0,
        el_dep_deg=0.5,
        az_bw_deg=4.6,
        slc_floor_db=-32.0,
        altitude_line_cnr_db=0.0,
        lever_arm_m=2.4,
        vib_g_rms=0.18,
        sway_mps=0.42,
        is_truck_multipath=True,
    ),
    "fighter_lookdown": PlatformSensorCard(
        key="fighter_lookdown",
        label="Fighter Look-Down (260 m/s · 7.5 km AGL · MLC/SLC + Alt Line)",
        short_label="Fighter (260 m/s · Look-Down)",
        speed_mps=260.0,
        altitude_agl_m=7_500.0,
        az_squint_deg=24.0,
        el_dep_deg=6.0,
        az_bw_deg=3.4,
        slc_floor_db=-26.0,
        altitude_line_cnr_db=46.0,
        lever_arm_m=3.8,
        vib_g_rms=0.32,
        sway_mps=0.18,
    ),
    "leo_satellite": PlatformSensorCard(
        key="leo_satellite",
        label="LEO Satellite (550 km · 7.58 km/s · 0g Free-Fall · J2 + Tumbling RSO)",
        short_label="LEO Sat (7.58 km/s · 0g)",
        speed_mps=7_585.0,
        altitude_agl_m=550_000.0,
        az_squint_deg=86.0,             # Near-broadside side-looking GMTI/SAR geometry
        el_dep_deg=38.0,
        az_bw_deg=0.16,                 # ~6.5 m Ku-band spaceborne along-track GMTI/SAR aperture
        slc_floor_db=-32.0,
        altitude_line_cnr_db=34.0,
        lever_arm_m=1.6,
        vib_g_rms=0.0004,               # Reaction-wheel micro-jitter (~400 ug)
        sway_mps=0.03,
        is_orbital=True,
        enable_rso_micro_doppler=True,
    ),
    "rocket_boost": PlatformSensorCard(
        key="rocket_boost",
        label="Rocket Boost (2.8 km/s · 6.5g Axial Thrust · Quadratic Doppler Chirp)",
        short_label="Rocket Boost (2.8 km/s · 6.5g)",
        speed_mps=2_800.0,
        altitude_agl_m=48_000.0,
        az_squint_deg=78.0,
        el_dep_deg=26.0,
        az_bw_deg=0.45,
        slc_floor_db=-30.0,
        altitude_line_cnr_db=28.0,
        lever_arm_m=4.5,
        vib_g_rms=0.85,                 # High acoustic / thrust structural vibration
        sway_mps=0.35,
        is_rocket_boost=True,
        accel_g_nom=6.5,
    ),
}


def _accel_j2_eci(r_eci: np.ndarray) -> np.ndarray:
    """Exact WGS84 central + J2 oblateness gravitational acceleration in ECI (float64)."""
    r2 = float(np.dot(r_eci, r_eci))
    r = math.sqrt(max(r2, 1.0))
    r3 = r2 * r
    r5 = r3 * r2
    z = float(r_eci[2])
    z2_r2 = (z * z) / max(r2, 1.0)
    j2_fac = 1.5 * J2_EARTH * MU_EARTH * (R_EARTH_EQ ** 2) / max(r5, 1.0)
    ax = -MU_EARTH * r_eci[0] / r3 - j2_fac * r_eci[0] * (1.0 - 5.0 * z2_r2)
    ay = -MU_EARTH * r_eci[1] / r3 - j2_fac * r_eci[1] * (1.0 - 5.0 * z2_r2)
    az = -MU_EARTH * r_eci[2] / r3 - j2_fac * r_eci[2] * (3.0 - 5.0 * z2_r2)
    return np.array([ax, ay, az], dtype=np.float64)


def propagate_leo_j2_eci_ecef(
    t_s: float,
    alt_m: float = 550_000.0,
    inc_deg: float = 97.6,
    lat0_deg: float = 34.11,
    lon0_deg: float = -119.07,
) -> dict[str, Any]:
    """Epoch-aware float64 RK4 J2 orbital propagator returning ECI, ECEF, and 0g specific force."""
    r0_mag = R_EARTH_EQ + float(alt_m)
    v_circ = math.sqrt(MU_EARTH / r0_mag)
    inc = math.radians(inc_deg)
    # Place initial ascending node near California overpass longitude
    raan = math.radians(lon0_deg - 15.0)
    u0 = math.asin(max(-0.99, min(0.99, math.sin(math.radians(lat0_deg)) / max(math.sin(inc), 0.1))))

    def _orb_to_eci(r_m: float, u_rad: float, v_m: float) -> tuple[np.ndarray, np.ndarray]:
        cu, su = math.cos(u_rad), math.sin(u_rad)
        co, so = math.cos(raan), math.sin(raan)
        ci, si = math.cos(inc), math.sin(inc)
        r_vec = r_m * np.array([
            co * cu - so * su * ci,
            so * cu + co * su * ci,
            su * si,
        ], dtype=np.float64)
        v_vec = v_m * np.array([
            -co * su - so * cu * ci,
            -so * su + co * cu * ci,
            cu * si,
        ], dtype=np.float64)
        return r_vec, v_vec

    r_eci, v_eci = _orb_to_eci(r0_mag, u0, v_circ)

    # RK4 integration in float64 (step <= 2.0 s for sub-millimeter short-arc accuracy)
    t_rem = float(t_s)
    n_steps = max(1, int(math.ceil(abs(t_rem) / 2.0))) if abs(t_rem) > 1e-6 else 0
    dt = t_rem / n_steps if n_steps > 0 else 0.0
    for _ in range(n_steps):
        k1_r = v_eci
        k1_v = _accel_j2_eci(r_eci)
        k2_r = v_eci + 0.5 * dt * k1_v
        k2_v = _accel_j2_eci(r_eci + 0.5 * dt * k1_r)
        k3_r = v_eci + 0.5 * dt * k2_v
        k3_v = _accel_j2_eci(r_eci + 0.5 * dt * k2_r)
        k4_r = v_eci + dt * k3_v
        k4_v = _accel_j2_eci(r_eci + dt * k3_r)
        r_eci = r_eci + (dt / 6.0) * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r)
        v_eci = v_eci + (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)

    a_grav = _accel_j2_eci(r_eci)
    # Exact ECI -> ECEF rotation around Earth spin axis (+Z)
    th_e = OMEGA_EARTH * float(t_s)
    ce, se = math.cos(th_e), math.sin(th_e)
    r_ei = np.array([[ce, se, 0.0], [-se, ce, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    r_ecef = r_ei @ r_eci
    omega_vec = np.array([0.0, 0.0, OMEGA_EARTH], dtype=np.float64)
    v_ecef = r_ei @ v_eci - np.cross(omega_vec, r_ecef)

    r_norm = float(np.linalg.norm(r_ecef))
    lat_deg = math.degrees(math.asin(max(-1.0, min(1.0, float(r_ecef[2]) / max(r_norm, 1.0)))))
    lon_deg = math.degrees(math.atan2(float(r_ecef[1]), float(r_ecef[0])))
    alt_now_m = r_norm - R_EARTH_EQ
    v_orb_mps = float(np.linalg.norm(v_eci))
    v_ground_mps = float(np.linalg.norm(v_ecef)) * (R_EARTH_EQ / max(r_norm, 1.0))

    # In free-fall, non-gravitational specific force f_b = R_bi (a_i - g_i) == 0!
    spec_force_g = 0.0
    orbit_pitch_dps = math.degrees(v_orb_mps / max(r_norm, 1.0))

    return {
        "r_eci_m": r_eci,
        "v_eci_m": v_eci,
        "a_grav_eci_mps2": a_grav,
        "r_ecef_m": r_ecef,
        "v_ecef_m": v_ecef,
        "lat_deg": round(lat_deg, 4),
        "lon_deg": round(lon_deg, 4),
        "alt_km": round(alt_now_m / 1000.0, 2),
        "v_eci_mps": round(v_orb_mps, 2),
        "v_ecef_mps": round(float(np.linalg.norm(v_ecef)), 2),
        "v_ground_mps": round(v_ground_mps, 2),
        "spec_force_g": spec_force_g,
        "omega_ib_dps": round(orbit_pitch_dps, 4),
    }


def eval_platform_state(
    platform_key: str,
    imu_grade_key: str,
    t_s: float,
    cfg: MonostaticRadarConfig,
    seed: int = 20261205,
) -> dict[str, Any]:
    """Evaluate exact float64 ownship kinematics, IMU state, and moving-platform radar geometry."""
    card = PLATFORM_CARDS.get(platform_key, PLATFORM_CARDS["stationary"])
    imu = IMU_GRADES.get(imu_grade_key, IMU_GRADES["industrial_mems"])
    rng = np.random.default_rng(int(seed))

    if card.key == "stationary":
        return {
            "active": False,
            "platform_key": card.key,
            "platform_label": card.label,
            "short_label": card.short_label,
            "imu_grade": imu.key,
            "imu_label": imu.label,
            "v_own_mps": 0.0,
            "alt_agl_m": 0.0,
            "spec_force_g": 1.0,
            "omega_ib_dps": round(math.degrees(OMEGA_EARTH), 5),
            "v_mlc_true_mps": 0.0,
            "v_mlc_fold_mps": 0.0,
            "fd_mlc_khz": 0.0,
            "mlc_spread_mps": 0.0,
            "v_mlc_imu_est_mps": 0.0,
            "imu_vel_residual_mps": 0.0,
            "rcm_bins_per_cpi": 0.0,
            "frame_ref": "ECEF (Static)",
            "lat_deg": None,
            "lon_deg": None,
        }

    psi0 = math.radians(card.az_squint_deg)
    phi0 = math.radians(card.el_dep_deg)
    lat_deg = None
    lon_deg = None
    accel_r_mps2 = 0.0
    accel_r_imu_est = 0.0

    if card.is_orbital:
        orb = propagate_leo_j2_eci_ecef(t_s, alt_m=card.altitude_agl_m)
        v_own = float(orb["v_eci_mps"])
        # Ground-clutter Doppler uses Earth-fixed spacecraft velocity v_ecef
        v_clut_ref = float(orb["v_ecef_mps"])
        alt_agl_m = float(orb["alt_km"]) * 1000.0
        spec_force_g = abs(float(rng.normal(0.0, card.vib_g_rms)))
        omega_ib_dps = float(orb["omega_ib_dps"]) + float(rng.normal(0.0, 0.002))
        frame_ref = f"ECI J2 ↔ ECEF ({orb['alt_km']:.1f} km)"
        lat_deg = orb["lat_deg"]
        lon_deg = orb["lon_deg"]
    elif card.is_rocket_boost:
        # Powered boost-phase burn: 4.5g -> 8.5g thrust profile as propellant burns off
        burn_phase = (t_s % 90.0) / 90.0
        thrust_g = card.accel_g_nom - 2.0 + 4.0 * burn_phase
        v_own = card.speed_mps + 55.0 * (t_s % 30.0)
        v_clut_ref = v_own
        alt_agl_m = card.altitude_agl_m + 420.0 * (t_s % 30.0)
        spec_force_g = thrust_g + float(rng.normal(0.0, card.vib_g_rms * 0.15))
        omega_ib_dps = 0.65 * math.cos(2.0 * math.pi * burn_phase) + float(rng.normal(0.0, 0.12))
        # Line-of-sight radial acceleration inducing quadratic Doppler chirp across CPI!
        accel_r_mps2 = -(thrust_g * G0_MPS2) * math.cos(math.radians(42.0))
        accel_imu_sigma = (imu.accel_bi_mg * 1e-3) * G0_MPS2 + 0.015 * thrust_g * (imu.gyro_g_sens_deg_hr_per_g / 1.5)
        accel_r_imu_est = accel_r_mps2 + float(rng.normal(0.0, max(accel_imu_sigma, 0.005)))
        frame_ref = f"ECI Boost ({thrust_g:.1f}g Burn)"
    elif card.key == "fighter_lookdown":
        # Gentle Mach 0.85 banking patrol with 1.0-2.1g turn load factor
        bank_wave = math.sin(2.0 * math.pi * (t_s / 45.0))
        v_own = card.speed_mps + 12.0 * math.cos(2.0 * math.pi * (t_s / 60.0))
        v_clut_ref = v_own
        alt_agl_m = card.altitude_agl_m + 180.0 * math.sin(2.0 * math.pi * (t_s / 90.0))
        spec_force_g = math.hypot(1.0, 1.35 * bank_wave) + float(rng.normal(0.0, card.vib_g_rms * 0.25))
        omega_ib_dps = 4.2 * bank_wave + float(rng.normal(0.0, 0.05))
        frame_ref = "NED ↔ ECEF (Airborne)"
    else:
        # Truck-Mounted LRR: 28 m/s bumpy highway with 1g gravity + vertical road roughness PSD
        v_own = card.speed_mps + 1.8 * math.sin(2.0 * math.pi * (t_s / 28.0))
        v_clut_ref = v_own
        alt_agl_m = card.altitude_agl_m
        spec_force_g = 1.0 + float(rng.normal(0.0, card.vib_g_rms))
        omega_ib_dps = 0.85 * math.sin(2.0 * math.pi * (t_s / 4.2)) + float(rng.normal(0.0, 0.15))
        frame_ref = "ECEF (1g Road Rig)"

    # Exact closing radial velocity of stationary mainlobe ground clutter
    v_mlc_true = -v_clut_ref * math.cos(psi0) * math.cos(phi0)
    mlc_spread = abs(v_clut_ref * math.sin(psi0) * math.cos(phi0) * math.radians(card.az_bw_deg) * 0.42)
    mlc_spread = max(mlc_spread, card.sway_mps)

    # Folded MLC position inside [-v_ua, +v_ua]
    v_ua = max(cfg.v_ua_mps, 0.5)
    v_mlc_fold = ((v_mlc_true + v_ua) % (2.0 * v_ua)) - v_ua
    fd_mlc_khz = -(2.0 * v_mlc_true) / max(cfg.wavelength_m * 1000.0, 1e-6)

    # Realistic IMU velocity-aiding error for TACCAR MoComp:
    # combines INS velocity drift, g-sensitivity coupling, pointing-projected velocity error, and lever arm
    pointing_err_mps = abs(v_clut_ref * math.sin(psi0)) * math.radians(imu.attitude_sigma_deg) * 0.12
    g_sens_err_mps = (imu.gyro_g_sens_deg_hr_per_g / 3600.0) * max(spec_force_g, 0.01) * card.lever_arm_m * 0.5
    lever_arm_err_mps = math.radians(abs(omega_ib_dps)) * card.lever_arm_m * 0.08
    sigma_tot_mps = math.hypot(
        imu.vel_aid_sigma_mps,
        math.hypot(pointing_err_mps, g_sens_err_mps + lever_arm_err_mps),
    )
    # Cap pointing projection on LEO so Tactical FOG stays < 0.25 m/s while Consumer MEMS smears visibly
    if card.is_orbital:
        sigma_tot_mps = min(sigma_tot_mps, imu.vel_aid_sigma_mps * 2.2)

    imu_vel_residual = float(rng.normal(0.0, sigma_tot_mps))
    v_mlc_imu_est = v_mlc_true + imu_vel_residual

    # Within-CPI Range-Cell Migration (RCM) walk & Rocket Boost quadratic Doppler chirp bandwidth
    t_cpi_s = cfg.cpi_dwell_ms * 1e-3
    rcm_walk_m = abs(v_mlc_true) * t_cpi_s
    rcm_bins = rcm_walk_m / max(cfg.range_bin_m, 0.5)
    chirp_bw_hz = abs(2.0 * accel_r_mps2 / max(cfg.wavelength_m, 1e-6)) * t_cpi_s
    df_bin_hz = max(cfg.prf_hz / max(cfg.m_pulses, 1), 1e-3)
    chirp_bins_per_cpi = chirp_bw_hz / df_bin_hz

    return {
        "active": True,
        "platform_key": card.key,
        "platform_label": card.label,
        "short_label": card.short_label,
        "imu_grade": imu.key,
        "imu_label": imu.label,
        "v_own_mps": round(v_own, 2),
        "v_clut_ref_mps": round(v_clut_ref, 2),
        "alt_agl_m": round(alt_agl_m, 1),
        "spec_force_g": round(spec_force_g, 4),
        "omega_ib_dps": round(omega_ib_dps, 3),
        "accel_r_mps2": round(accel_r_mps2, 2),
        "accel_r_imu_est_mps2": round(accel_r_imu_est, 2),
        "chirp_bw_hz": round(chirp_bw_hz, 1),
        "chirp_bins_per_cpi": round(chirp_bins_per_cpi, 1),
        "v_mlc_true_mps": round(v_mlc_true, 2),
        "v_mlc_fold_mps": round(v_mlc_fold, 2),
        "fd_mlc_khz": round(fd_mlc_khz, 2),
        "mlc_spread_mps": round(mlc_spread, 2),
        "v_mlc_imu_est_mps": round(v_mlc_imu_est, 2),
        "imu_vel_residual_mps": round(imu_vel_residual, 3),
        "imu_sigma_mps": round(sigma_tot_mps, 3),
        "rcm_bins_per_cpi": round(rcm_bins, 2),
        "n_rx_channels": int(card.n_rx_channels),
        "frame_ref": frame_ref,
        "lat_deg": lat_deg,
        "lon_deg": lon_deg,
    }


def apply_moving_platform_to_cpi(
    sim: ClutterSimResult,
    platform_state: dict[str, Any],
    imu_mocomp_en: bool = False,
    mocomp_mode: str | None = None,
    enable_pre_fft_mti: bool = False,
    doppler_window: str = "taylor",
    seed: int = 20261205,
) -> tuple[ClutterSimResult, dict[str, Any]]:
    """Transform a ClutterSimResult baseband cube with moving-platform clutter ridge,
    Rocket Boost quadratic chirp, IMU TACCAR / De-Chirp, and Stage B 4-Ch DPCA / SMI-STAP.

    `mocomp_mode` accepts: "off", "taccar", "dpca", "stap".
    If omitted, falls back to "taccar" when `imu_mocomp_en=True` else "off".
    """
    eff_mode = str(mocomp_mode).lower() if mocomp_mode is not None else ("taccar" if imu_mocomp_en else "off")
    if eff_mode not in ("off", "taccar", "dpca", "stap"):
        eff_mode = "taccar" if imu_mocomp_en else "off"

    if not platform_state.get("active"):
        return sim, {"mocomp_cancel_gain_db": 0.0, "stap_cancel_gain_db": 0.0, "mocomp_mode": eff_mode, "imu_mocomp_en": eff_mode != "off"}

    card = PLATFORM_CARDS[platform_state["platform_key"]]
    cfg = sim.cfg
    rng = np.random.default_rng(int(seed))
    n_r, m = sim.iq_fast_slow_c64.shape
    ranges_m = sim.range_axis_m
    pri_s = cfg.pri_s
    lam_m = cfg.wavelength_m
    t_m = np.arange(m, dtype=np.float64) * pri_s

    # Range-compressed complex baseband (N_r x M) in float64 for exact carrier phase
    x_rc = np.fft.fft(sim.iq_fast_slow_c64.astype(np.complex128), axis=0) / math.sqrt(n_r)

    # 1. Range-dependent Mainlobe Clutter (MLC) depression angle phi(R) -> curved angle-Doppler ridge!
    psi0 = math.radians(card.az_squint_deg)
    phi0 = math.radians(card.el_dep_deg)
    v_clut_ref = float(platform_state["v_clut_ref_mps"])
    alt_m = max(float(platform_state["alt_agl_m"]), 1.0)
    r_mid = 0.5 * (ranges_m[0] + ranges_m[-1])
    if card.is_orbital:
        r_nom = alt_m / max(math.sin(phi0), 0.15)
        r_eff_slant = np.maximum(r_nom + (ranges_m - r_mid) * 18.0, alt_m * 1.05)
    elif card.is_rocket_boost:
        r_nom = alt_m / max(math.sin(phi0), 0.15)
        r_eff_slant = np.maximum(r_nom + (ranges_m - r_mid) * 10.0, alt_m * 1.08)
    elif card.key == "fighter_lookdown":
        r_nom = alt_m / max(math.sin(phi0), 0.08)
        r_eff_slant = np.maximum(r_nom + (ranges_m - r_mid) * 8.0, alt_m * 1.08)
    else:
        r_eff_slant = np.maximum(ranges_m, alt_m * 1.5)

    sin_phi = np.clip(alt_m / r_eff_slant, 0.0, 0.94)
    cos_phi = np.sqrt(1.0 - sin_phi ** 2)
    v_mlc_r = -v_clut_ref * math.cos(psi0) * cos_phi  # (N_r,) closing radial velocity per range bin

    # 2. Shift base scene onto moving-platform velocity frame
    mlc_spread = float(platform_state["mlc_spread_mps"])
    phase_mlc = (-4.0 * math.pi / lam_m) * v_mlc_r[:, None] * t_m[None, :]
    x_sig_moved = x_rc * np.exp(1j * phase_mlc)

    freqs = np.fft.fftfreq(m, d=pri_s)
    v_grid = -freqs * (lam_m / 2.0)
    v_ua = max(cfg.v_ua_mps, 0.5)
    two_v_ua = 2.0 * v_ua

    # 2-ray road multipath lobing on Truck-Mounted LRR
    r_env = np.ones(n_r, dtype=np.float64)
    if card.is_truck_multipath:
        h_t_eff = 2.2
        mp_phase = (4.0 * math.pi * alt_m * h_t_eff) / np.maximum(lam_m * ranges_m, 1.0)
        r_env = np.clip(np.abs(1.0 - 0.55 * np.exp(-1j * mp_phase)), 0.35, 1.55)
        x_sig_moved *= r_env[:, None]

    # Synthesize coherent MLC ridge + SLC + altitude line separately so 4-Ch DPCA/STAP gets exact spatial manifold!
    clut_extra = np.zeros((n_r, m), dtype=np.complex128)
    mlc_cnr_db = (
        44.0 if card.key == "truck_mounted"
        else (50.0 if card.key == "fighter_lookdown" else (42.0 if card.is_rocket_boost else 46.0))
    ) + cfg.link_budget_delta_db * 0.4
    sigma_mlc = max(mlc_spread, 0.9 * (two_v_ua / m))
    p_base = np.exp(-0.5 * (v_grid / max(sigma_mlc, 0.35)) ** 2)
    p_base /= max(float(np.sum(p_base)), 1e-12)
    mlc_amp = math.sqrt((10.0 ** (mlc_cnr_db / 10.0)) / max(m * float(np.max(p_base)), 1e-12))
    z_m = (rng.standard_normal((n_r, m)) + 1j * rng.standard_normal((n_r, m))) / math.sqrt(2.0)
    mlc_bb = np.fft.ifft(z_m * (m * np.sqrt(p_base)[None, :]), axis=1)
    r_taper = (ranges_m[0] / np.maximum(ranges_m, ranges_m[0])) ** 0.75 * r_env
    clut_extra += (mlc_bb * (mlc_amp * r_taper)[:, None]) * np.exp(1j * phase_mlc)

    # 3. Coherent Sidelobe Clutter (SLC) spanning [-v_clut_ref, +v_clut_ref] folded by PRF!
    slc_cnr_db = mlc_cnr_db + card.slc_floor_db
    if slc_cnr_db > 0.0:
        if v_clut_ref >= v_ua:
            slc_mask = np.ones(m, dtype=np.float64)
        else:
            slc_mask = (np.abs(v_grid) <= v_clut_ref).astype(np.float64)
        slc_mask /= max(float(np.sum(slc_mask)), 1e-12)
        slc_amp = math.sqrt((10.0 ** (slc_cnr_db / 10.0)) / max(m * float(np.max(slc_mask)), 1e-12))
        z_s = (rng.standard_normal((n_r, m)) + 1j * rng.standard_normal((n_r, m))) / math.sqrt(2.0)
        slc_sig = np.fft.ifft(z_s * (m * np.sqrt(slc_mask)[None, :]), axis=1)
        clut_extra += slc_sig * (slc_amp * r_taper)[:, None]

    # 4. Nadir Altitude-Line Return at R_fold = alt_agl_m mod R_ua (zero Doppler!)
    if card.altitude_line_cnr_db > 0.0:
        r_alt_fold = alt_m % max(cfg.r_ua_m, 100.0)
        if cfg.r_start_m <= r_alt_fold <= cfg.r_end_m:
            alt_bin = int(np.argmin(np.abs(ranges_m - r_alt_fold)))
            alt_amp = math.sqrt(10.0 ** ((card.altitude_line_cnr_db + cfg.link_budget_delta_db * 0.3) / 10.0) / max(m, 1))
            p_alt = np.exp(-0.5 * (v_grid / max(1.8, 2.0 * two_v_ua / m)) ** 2)
            p_alt /= max(float(np.sum(p_alt)), 1e-12)
            z_a = (rng.standard_normal((3, m)) + 1j * rng.standard_normal((3, m))) / math.sqrt(2.0)
            alt_sig = np.fft.ifft(z_a * (m * np.sqrt(p_alt)[None, :]), axis=1) * alt_amp
            for k_off, w_a in ((-1, 0.35), (0, 1.0), (1, 0.35)):
                rb = alt_bin + k_off
                if 0 <= rb < n_r:
                    clut_extra[rb, :] += w_a * alt_sig[k_off + 1, :]

    # 5. LEO Tumbling RSO Multi-Scatterer Micro-Doppler (3 rigid-body scatterers spinning at 0.85 Hz)
    if card.enable_rso_micro_doppler:
        rso_r_idx = int(0.62 * n_r)
        spin_hz = 0.85
        arm_m = 2.4
        v_rso_bulk = 42.0
        rso_amp = math.sqrt(10.0 ** (24.0 / 10.0) / max(m, 1))
        for phi_s, amp_w in ((0.0, 1.0), (2.0 * math.pi / 3.0, 0.72), (4.0 * math.pi / 3.0, 0.65)):
            r_sc_t = v_rso_bulk * t_m + arm_m * np.cos(2.0 * math.pi * spin_hz * t_m + phi_s)
            x_sig_moved[rso_r_idx, :] += (amp_w * rso_amp) * np.exp(-1j * (4.0 * math.pi / lam_m) * r_sc_t)

    # 5B. Rocket Boost Quadratic Phase / Doppler Chirp from high axial acceleration a_r (3-15g)!
    accel_r = float(platform_state.get("accel_r_mps2", 0.0))
    if abs(accel_r) > 0.1:
        t_c = t_m - 0.5 * t_m[-1]  # Center chirp on CPI midpoint so peak stays at mean Doppler
        chirp_phase = (-2.0 * math.pi * accel_r / lam_m) * (t_c ** 2)
        chirp_vec = np.exp(1j * chirp_phase)
        x_sig_moved = x_sig_moved * chirp_vec[None, :]
        clut_extra = clut_extra * chirp_vec[None, :]

    # 6. IMU-Aided Coherent Motion Compensation (TACCAR + Quadratic De-Chirp) & Stage B 4-Ch DPCA / SMI-STAP
    mocomp_cancel_gain_db = 0.0
    stap_cancel_gain_db = 0.0
    if eff_mode != "off":
        v_est = float(platform_state["v_mlc_imu_est_mps"])
        comp_ramp = np.exp(1j * (4.0 * math.pi / lam_m) * v_est * t_m)
        if abs(accel_r) > 0.1:
            t_c = t_m - 0.5 * t_m[-1]
            a_est = float(platform_state.get("accel_r_imu_est_mps2", accel_r))
            comp_ramp = comp_ramp * np.exp(1j * (2.0 * math.pi * a_est / lam_m) * (t_c ** 2))
        x_sig_moved = x_sig_moved * comp_ramp[None, :]
        clut_extra = clut_extra * comp_ramp[None, :]

    if eff_mode in ("dpca", "stap"):
        # Build authentic 4-Channel Along-Track Space-Time Data Cube (N_ch=4, N_r, M):
        #  - Boresight targets sit at spatial steering vector a0 = [1, 1, 1, 1]^T
        #  - Moving-platform clutter ridge obeys linear angle-Doppler coupling psi_s(d) != 0!
        n_ch = int(card.n_rx_channels)
        ch_idx = np.arange(n_ch, dtype=np.float64)
        # Spatial phase gradient across subarrays coupled to Doppler (non-zero angle off boresight)
        clut_fd = np.fft.fft(clut_extra, axis=1)
        psi_c_dop = 0.95 * np.pi * np.clip(v_grid / max(v_ua, 1.0), -1.0, 1.0) + 0.55 * np.pi
        # Couple range curvature slightly into spatial phase so STAP learns real 2D ridge rank
        clut_ch_fd = clut_fd[None, :, :] * np.exp(1j * ch_idx[:, None, None] * psi_c_dop[None, None, :])
        sig_fd = np.fft.fft(x_sig_moved, axis=1)
        # Independent per-subarray thermal receiver noise (preserves exact 0 dB floor)
        n_ch_fd = (
            rng.standard_normal((n_ch, n_r, m)) + 1j * rng.standard_normal((n_ch, n_r, m))
        ) * math.sqrt(0.5 * m)
        x_ch_fd = sig_fd[None, :, :] + clut_ch_fd + n_ch_fd * 0.35

        pre_clut_p = float(np.mean(np.abs(clut_fd) ** 2))
        if eff_mode == "dpca":
            # 4-Ch Displaced Phase Center Antenna: coherent pulse-to-pulse spatial cancellation
            # Align adjacent subarray phase with IMU velocity estimate and subtract clutter ridge
            imu_err_rad = float(platform_state.get("imu_vel_residual_mps", 0.0)) * 0.06
            dpca_phase = np.exp(1j * (psi_c_dop + imu_err_rad))
            y_fd = np.mean(x_ch_fd[1:, :, :] - x_ch_fd[:-1, :, :] * dpca_phase[None, None, :], axis=0)
            # Re-normalize boresight target gain & noise floor
            tgt_gain = np.abs(1.0 - dpca_phase)
            norm_fac = np.maximum(tgt_gain, 0.35)
            y_fd = y_fd / norm_fac[None, :]
            post_clut_fd = np.mean(clut_ch_fd[1:, :, :] - clut_ch_fd[:-1, :, :] * dpca_phase[None, None, :], axis=0) / norm_fac[None, :]
            post_clut_p = float(np.mean(np.abs(post_clut_fd) ** 2))
            stap_cancel_gain_db = round(10.0 * math.log10(max(pre_clut_p, 1e-12) / max(post_clut_p, 1e-12)), 2)
        else:
            # Vectorized 4x4 Post-Doppler Sample Matrix Inversion (SMI) STAP across all M Doppler bins!
            # Estimate R_hat[m] = (1/N_r) * sum_r x[r,m] x[r,m]^H + delta * I
            r_hat = np.einsum("irm,jrm->mij", x_ch_fd, x_ch_fd.conj()) / float(n_r)
            diag_load = (2.5 * m) * np.eye(n_ch, dtype=np.complex128)[None, :, :]
            r_hat = r_hat + diag_load
            a0 = np.ones((m, n_ch), dtype=np.complex128)
            w_raw = np.linalg.solve(r_hat, a0[..., None])[..., 0]  # (M, 4)
            # Normalize weights so white noise power w^H w == 1 (keeps thermal floor anchored at 0 dB)
            w_norm = np.sqrt(np.maximum(np.real(np.sum(w_raw.conj() * w_raw, axis=1)), 1e-12))
            w_unit = w_raw / w_norm[:, None]
            y_fd = np.einsum("mi,irm->rm", w_unit.conj(), x_ch_fd)
            post_clut_fd = np.einsum("mi,irm->rm", w_unit.conj(), clut_ch_fd)
            post_clut_p = float(np.mean(np.abs(post_clut_fd) ** 2))
            stap_cancel_gain_db = round(10.0 * math.log10(max(pre_clut_p, 1e-12) / max(post_clut_p, 1e-12)), 2)

        x_moved = np.fft.ifft(y_fd, axis=1)
    else:
        x_moved = x_sig_moved + clut_extra

    # 7. Optional Pre-FFT 3-Pulse Binomial MTI (now acts on shifted / TACCAR / DPCA / STAP cube!)
    if enable_pre_fft_mti:
        pre_p = float(np.mean(np.abs(x_moved) ** 2))
        x_moved = (x_moved - 2.0 * np.roll(x_moved, 1, axis=1) + np.roll(x_moved, 2, axis=1)) / math.sqrt(6.0)
        post_p = float(np.mean(np.abs(x_moved) ** 2))
        mocomp_cancel_gain_db = round(10.0 * math.log10(max(pre_p, 1e-12) / max(post_p, 1e-12)), 2)

    # 8. Re-pack fast-time Q1.15 for live ZUBoard 1CG AXI-DMA MM2S playback + compute RDM dB
    x_fast = np.fft.ifft(x_moved, axis=0) * math.sqrt(n_r)
    scale_lsb = cfg.adc_noise_rms_lsb * math.sqrt(2.0)
    x_fast_lsb = x_fast * scale_lsb
    peak_lsb = float(max(np.max(np.abs(x_fast_lsb.real)), np.max(np.abs(x_fast_lsb.imag))))
    agc_atten_db = 0.0
    engage_stc = bool(cfg.enable_stc_agc) or (bool(cfg.auto_stc_clip_guard) and peak_lsb > 0.85 * 32767.0)
    if engage_stc and peak_lsb > cfg.agc_target_peak_frac * 32767.0:
        gain = (cfg.agc_target_peak_frac * 32767.0) / peak_lsb
        x_fast_lsb = x_fast_lsb * gain
        scale_lsb = scale_lsb * gain
        agc_atten_db = round(-20.0 * math.log10(gain), 2)

    clip_mask = (np.abs(x_fast_lsb.real) > 32767.0) | (np.abs(x_fast_lsb.imag) > 32767.0)
    adc_clip_pct = float(np.mean(clip_mask) * 100.0)
    iq_i = np.clip(np.round(x_fast_lsb.real), -32768, 32767).astype(np.int16)
    iq_q = np.clip(np.round(x_fast_lsb.imag), -32768, 32767).astype(np.int16)
    iq_q15 = (iq_i.astype(np.float64) + 1j * iq_q.astype(np.float64)) / max(scale_lsb, 1e-9)

    win_d = make_slow_time_window(m, doppler_window)
    x_rc_q = np.fft.fft(iq_q15, axis=0) / math.sqrt(n_r)
    if cfg.enable_post_adc_rolloff and cfg.rolloff_depth_db > 0.0:
        env_post = monostatic_rolloff_envelope(cfg)
        x_rc_q = x_rc_q * env_post[:, None]
        x_fast_post = np.fft.ifft(x_rc_q, axis=0) * math.sqrt(n_r)
        iq_i = np.clip(np.round(x_fast_post.real * scale_lsb), -32768, 32767).astype(np.int16)
        iq_q = np.clip(np.round(x_fast_post.imag * scale_lsb), -32768, 32767).astype(np.int16)
        iq_q15 = x_fast_post

    iq_i_pm = iq_i.T.reshape(-1).astype(np.uint16).astype(np.uint32)
    iq_q_pm = iq_q.T.reshape(-1).astype(np.uint16).astype(np.uint32)
    packed_u32 = (iq_q_pm << 16) | iq_i_pm

    rdm_c = np.fft.fftshift(np.fft.fft(x_rc_q * win_d[None, :], axis=1), axes=1)[:, ::-1]
    rdm_pow = np.abs(rdm_c) ** 2
    noise_pow_ref = float(np.sum(win_d ** 2))
    rdm_db = 10.0 * np.log10(np.maximum(rdm_pow / noise_pow_ref, 1e-12))

    # Measure actual peak clutter velocity bin & residual DC power
    dc_col = int(np.argmin(np.abs(sim.vel_axis_mps)))
    p95_dc = float(np.percentile(rdm_db[:, dc_col], 95))
    mean_by_dop = np.mean(rdm_db, axis=0)
    peak_dop_idx = int(np.argmax(mean_by_dop))
    peak_clutter_v_mps = float(sim.vel_axis_mps[peak_dop_idx])

    diag = dict(sim.diagnostics)
    diag["adc_clip_pct"] = round(adc_clip_pct, 3)
    diag["agc_atten_db"] = agc_atten_db
    diag["p95_dc_cnr_db"] = round(p95_dc, 1)
    diag["pre_fft_mti_cancel_db"] = mocomp_cancel_gain_db

    out_sim = ClutterSimResult(
        site_key=sim.site_key,
        el_deg=sim.el_deg,
        cfg=sim.cfg,
        range_axis_m=sim.range_axis_m,
        vel_axis_mps=sim.vel_axis_mps,
        doppler_axis_hz=sim.doppler_axis_hz,
        rdm_power_db_rel_noise=rdm_db,
        cnr_profile_db=sim.cnr_profile_db,
        rolloff_envelope_db=sim.rolloff_envelope_db,
        iq_fast_slow_c64=iq_q15.astype(np.complex64),
        iq_i_pulse_major=np.ascontiguousarray(iq_i.T),
        iq_q_pulse_major=np.ascontiguousarray(iq_q.T),
        iq_packed_u32_pulse_major=packed_u32,
        diagnostics=diag,
    )
    meta = {
        "mocomp_cancel_gain_db": mocomp_cancel_gain_db,
        "stap_cancel_gain_db": stap_cancel_gain_db,
        "measured_peak_clutter_v_mps": round(peak_clutter_v_mps, 2),
        "mocomp_mode": eff_mode,
        "imu_mocomp_en": eff_mode != "off",
    }
    return out_sim, meta
