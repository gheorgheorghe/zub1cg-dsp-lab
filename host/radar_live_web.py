#!/usr/bin/env python3
"""ZUBoard 1CG Stage 2 Live Radar Interactive Web GUI (Zero-Freeze Plotly.js).

Replaces blocking Matplotlib WebAgg PNG re-encoding with a threaded background
radar acquisition loop + lightweight HTTP/JSON + binary Int16 RDM streaming API
and an Observatory Light Plotly.js dashboard featuring:
  - Native HTML <select> dropdowns for CTRL[8] In-PL 3P-MTI, CFAR_CFG[18:17]
    2D CFAR mode (CA / GO / SO / OS-MED), Slow-Time Pulses M (512 / 1024 / 64),
    Real-DEM deployment site (Torrance / Columbus AFB / Point Mugu / EchoGen),
    Antenna Elevation, Front-End STC/AGC, and R5F software MTI notch.
  - Full 256 x M (512 or 1024 slow-time pulses, 0.53 / 0.27 m/s Doppler bins)
    Parula Range-Doppler Map with noise-floor-anchored dynamic range.
  - Live 150 MHz ZUBoard 1CG AXI-DMA MM2S hardware execution (256x64 coherent
    sub-aperture through PL CTRL[8] MTI + CFAR_CFG[18:17] + 500 MHz Cortex-R5F
    Split-KalmanNet & IMM-CV/CA tracker), or bit-exact --mock offline mode.
  - Dedicated 2-panel Simulated Aircraft Trajectory + Track Estimate Overlay
    directly below the RDM:
      1) 2D Ground-Plane Trajectory (Crossrange vs. Downrange with TX blind-zone
         arc, planned paths, current aircraft markers, and projected R5F tracks).
      2) Range vs. Time Trajectory (ground-truth curves overlaid with live R5F
         Split-KalmanNet estimates, IMM-CV/CA estimates, and raw CFAR hits).
"""

from __future__ import annotations

import argparse
import base64
from collections import deque
import errno
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse
import webbrowser

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from host.r5f_tracker_bridge import HostR5FRadarTracker, run_c99_tbd_2p1d_infer
from host.zuboard_client import (
    RADAR_CFAR_MODE_NAMES,
    RADAR_CTRL_DET_FIFO_CLR,
    RADAR_CTRL_MTI_EN,
    RADAR_CTRL_SOFT_RESET,
    RADAR_CTRL_SRC_SEL,
    RADAR_CTRL_WIN_DOPPLER,
    RADAR_CTRL_WIN_RANGE,
    REG_RADAR_CFAR_CFG,
    REG_RADAR_CFAR_MIN_POW,
    REG_RADAR_CTRL,
    REG_RADAR_VERSION,
    STAGE2_VERSION,
    ZUBoardClient,
)
from model.clutter_sites import SITE_SPECS, load_site_profile
from model.radar_sim_model import (
    RadarEchoConfig,
    RadarPhysics,
    TargetSpec,
    ca_cfar_2d_int,
    generate_echo_cpi_int16,
    run_rdm_pipeline_fixed,
)
from model.moving_platform import (
    IMU_GRADES,
    PLATFORM_CARDS,
    apply_moving_platform_to_cpi,
    eval_platform_state,
)
from model.prf_disambiguator import (
    PRF_SCHEDULES,
    MultiPRFDisambiguator,
    UnwrappedMofNTracker,
    compute_blind_zone_map,
)
from model.realistic_clutter import (
    LINK_BUDGET_PRESETS,
    AdaptiveClutterMapCFAR,
    LinkBudgetConfig,
    MonostaticRadarConfig,
    MovingTarget,
    compute_link_budget_delta_db,
    compute_max_range_km,
    compute_target_snr_db,
    rdm_to_tbd_q10_64x64,
    simulate_tower_clutter_cpi,
)

CFAR_NAME_TO_ID = {"ca": 0, "go": 1, "so": 2, "os-med": 3, "clutter-map": 4}
CFAR_ALL_NAMES = {0: "CA", 1: "GO", 2: "SO", 3: "OS-MED", 4: "CLUTTER-MAP"}
SITE_CLI_ALIASES = {
    "rural": "columbus_afb_tripod",
    "rural_tripod": "columbus_afb_tripod",
    "columbus": "columbus_afb_tripod",
    "hawthorne": "torrance_rooftop",
    "torrance": "torrance_rooftop",
    "mugu": "point_mugu_hilltop",
    "mugu_hilltop": "point_mugu_hilltop",
    "mugu_beach": "point_mugu_beach",
    "malibu": "malibu_hilltop",
}
SITES_INFO = {
    "point_mugu_hilltop": "Point Mugu Hilltop — Laguna Peak (415 m MSL · SW 225°)",
    "malibu_hilltop": "Malibu Hilltop — Santa Monica Ridge (314 m MSL · SE 145°)",
    "point_mugu_beach": "Point Mugu Beach — Shoreline Surf (2.5 m AGL · SW 225°)",
    "torrance_rooftop": "Torrance Rooftop — LA Basin → Bakersfield/Vegas (20 m · NNE 25°)",
    "columbus_afb_tripod": "Columbus AFB — Flat Airfield (2.5 m · NE 45°)",
    "echo_gen": "FPGA Built-In Self-Test EchoGen (Simple DC Bar)",
}
KNOWN_HW_VERSIONS = {
    0x5A550201: "Stage 2 Radar (0x5A550201)",
    0x5A550104: "Stage 1 v4 MEMS HIL (0x5A550104)",
    0x5A550103: "Stage 1 v3 MEMS HIL (0x5A550103)",
    0x5A550001: "Stage 0 NCO Bring-up (0x5A550001)",
}


R_EFF_43_M = 6_371_000.0 * (4.0 / 3.0)
ARRAY_SCAN_LOSS_EXP = 1.3  # Planar phased-array one-way gain ~ cos^1.3(theta)


def compute_scan_loss_db(
    az_deg: float,
    el_bore_deg: float,
    exponent: float = ARRAY_SCAN_LOSS_EXP,
) -> tuple[float, float]:
    """Return (off_boresight_theta_deg, two_way_scan_loss_db) for a planar phased array.

    One-way gain rolls off as cos^exponent(theta); monostatic two-way SNR rolls off as
    2 * 10 * exponent * log10(cos(theta)) dB relative to mechanical boresight.
    """
    cos_th = math.cos(math.radians(az_deg)) * math.cos(math.radians(el_bore_deg))
    cos_th_clamped = max(0.05, min(1.0, cos_th))
    theta_deg = math.degrees(math.acos(cos_th_clamped))
    loss_2way_db = 20.0 * float(exponent) * math.log10(cos_th_clamped)
    return theta_deg, loss_2way_db


def _kalman_1d_angle_update(
    st: dict[str, float],
    z_deg: float,
    sigma_deg: float,
    dt_s: float,
    q_acc: float = 0.04,
) -> float:
    """Update a 2-state [angle, angle_rate] constant-rate Kalman filter in-place."""
    x0 = st["ang"] + st["rate"] * dt_s
    x1 = st["rate"]
    dt2 = dt_s * dt_s
    dt3 = dt2 * dt_s
    dt4 = dt2 * dt2
    p00 = st["p00"] + dt_s * (st["p01"] + st["p10"]) + dt2 * st["p11"] + 0.25 * dt4 * q_acc
    p01 = st["p01"] + dt_s * st["p11"] + 0.5 * dt3 * q_acc
    p10 = st["p10"] + dt_s * st["p11"] + 0.5 * dt3 * q_acc
    p11 = st["p11"] + dt2 * q_acc

    r_var = max(sigma_deg * sigma_deg, 1e-4)
    innov = z_deg - x0
    s_var = p00 + r_var
    k0 = p00 / s_var
    k1 = p10 / s_var

    st["ang"] = x0 + k0 * innov
    st["rate"] = x1 + k1 * innov
    st["p00"] = max(1e-6, (1.0 - k0) * p00)
    st["p01"] = (1.0 - k0) * p01
    st["p10"] = p10 - k1 * p00
    st["p11"] = max(1e-6, p11 - k1 * p01)
    return st["ang"]


def _site_radar_alt_msl(site_key: str) -> float:
    if site_key in SITE_SPECS:
        try:
            return float(load_site_profile(site_key).radar_abs_alt_m)
        except Exception:
            return float(SITE_SPECS[site_key].radar_height_agl_m)
    return 20.0


def eval_simulated_aircraft(
    t_s: float,
    scenario: str = "nominal",
    dwell_cfg: MonostaticRadarConfig | None = None,
    link_budget: LinkBudgetConfig | None = None,
    doppler_win: str = "taylor",
    rain_atten_db_per_km: float = 0.0,
    radar_alt_msl_m: float = 425.0,
    mech_tilt_deg: float = 0.2,
    meas_rng: np.random.Generator | None = None,
) -> list[dict[str, Any]]:
    """Evaluate 2 long-range (20-185 km) 3D simulated aircraft defined strictly in RCS (dBsm).

    Computes all 5D radar measurables (Slant Range, Range-Rate, Azimuth, Elevation
    above local horizon & relative to phased-array mechanical boresight, and SNR)
    with 4/3-Earth curvature and SNR-dependent monopulse angular measurement noise.
    """
    period = 180.0
    dt_fd = 0.05
    cfg = dwell_cfg or MonostaticRadarConfig(n_range=256, m_pulses=2048, prf_hz=30_000.0, tau_tx_us=10.0)
    lb = link_budget or LinkBudgetConfig()

    def _pos_long_in(tau: float) -> tuple[float, float, float]:
        # Inbound commercial airliner (FL350 = 10.67 km MSL): 178 km -> 140 km (~ -212 m/s)
        uu = (tau % period) / period
        y = 176_500.0 - 38_000.0 * uu + 800.0 * math.sin(2.0 * math.pi * uu)
        x = -22_000.0 + 26_000.0 * uu + 2_200.0 * math.sin(2.0 * math.pi * uu)
        z = 10_670.0 - 450.0 * uu
        return x, y, z

    def _pos_long_out(tau: float) -> tuple[float, float, float]:
        # Outbound regional jet (FL240 = 7.32 km MSL climbing to FL270): 98.7 km -> 126 km
        uu = (tau % period) / period
        y = 96_600.0 + 28_000.0 * uu - 600.0 * math.sin(2.0 * math.pi * uu)
        x = 20_000.0 - 22_000.0 * uu + 2_400.0 * math.sin(math.pi * uu)
        z = 7_315.0 + 920.0 * uu
        return x, y, z

    def _pos_dim_1(tau: float) -> tuple[float, float, float]:
        uu = (tau % period) / period
        y = 122_000.0 - 26_000.0 * uu
        x = -14_000.0 + 18_000.0 * uu + 1_800.0 * math.sin(2.0 * math.pi * uu)
        z = 6_700.0 - 300.0 * uu
        return x, y, z

    def _pos_dim_2(tau: float) -> tuple[float, float, float]:
        uu = (tau % period) / period
        y = 66_000.0 + 11_000.0 * uu
        x = 12_000.0 - 12_000.0 * uu + 1_400.0 * math.sin(math.pi * uu)
        z = 3_350.0 + 250.0 * math.sin(2.0 * math.pi * uu)
        return x, y, z

    def _pos_slow_hover(tau: float) -> tuple[float, float, float]:
        uu = (tau % period) / period
        # Slow hovering coastal UAS at 38.5 km, 1,070 m MSL (~3,500 ft, hugging horizon)
        y = 38_400.0 + 990.0 * uu
        x = -3_200.0 + 600.0 * math.sin(2.0 * math.pi * uu)
        z = 1_070.0 + 90.0 * math.sin(2.0 * math.pi * uu)
        return x, y, z

    def _pos_high_g_fighter(tau: float) -> tuple[float, float, float]:
        uu = (tau % period) / period
        # 5.5G weaving tactical fighter with vertical pop-up/dive oscillations (+/- 480 m)
        y = 128_200.0 - 33_000.0 * uu + 110.0 * math.sin(40.0 * math.pi * uu)
        x = -14_000.0 + 18_000.0 * uu + 320.0 * math.sin(20.0 * math.pi * uu)
        z = 8_530.0 + 480.0 * math.sin(16.0 * math.pi * uu)
        return x, y, z

    def _pos_high_g_escort(tau: float) -> tuple[float, float, float]:
        uu = (tau % period) / period
        # Steady CV escort jet (FL250 = 7.62 km MSL)
        y = 112_800.0 + 31_500.0 * uu
        x = 16_000.0 - 14_000.0 * uu
        z = 7_620.0
        return x, y, z

    def _pos_cross_east(tau: float) -> tuple[float, float, float]:
        uu = (tau % period) / period
        # Crossing Eastbound at FL310 (9.45 km MSL)
        y = 121_500.0 - 14_300.0 * uu
        x = -24_000.0 + 48_000.0 * uu
        z = 9_450.0
        return x, y, z

    def _pos_cross_west(tau: float) -> tuple[float, float, float]:
        uu = (tau % period) / period
        # Crossing Westbound at FL290 (8.84 km MSL — 2,000 ft RVSM separation at crossover)
        y = 107_200.0 + 14_300.0 * uu
        x = 24_000.0 - 48_000.0 * uu
        z = 8_840.0
        return x, y, z

    if scenario == "dim_subcfar":
        specs = (
            ("AC1 Low-RCS Jet (0 dBsm)", 0.0, _pos_dim_1),
            ("AC2 Medium UAS (-5 dBsm)", -5.0, _pos_dim_2),
        )
    elif scenario == "slow_hover":
        specs = (
            ("AC1 Slow-Hover UAS (-10 dBsm)", -10.0, _pos_slow_hover),
            ("AC2 Airliner (10 dBsm)", 10.0, _pos_long_in),
        )
    elif scenario == "high_g":
        specs = (
            ("AC1 6G Weave Fighter (5 dBsm)", 5.0, _pos_high_g_fighter),
            ("AC2 CV Escort Jet (5 dBsm)", 5.0, _pos_high_g_escort),
        )
    elif scenario == "crossing":
        specs = (
            ("AC1 Crossing East (10 dBsm)", 10.0, _pos_cross_east),
            ("AC2 Crossing West (10 dBsm)", 10.0, _pos_cross_west),
        )
    else:
        specs = (
            ("AC1 Airliner (10 dBsm)", 10.0, _pos_long_in),
            ("AC2 Regional Jet (10 dBsm)", 10.0, _pos_long_out),
        )

    out: list[dict[str, Any]] = []
    for idx, (name, rcs_dbsm, fn) in enumerate(specs):
        x, y, z_msl = fn(t_s)
        t_p = min(period - 1e-3, (t_s % period) + dt_fd)
        t_m = max(1e-3, (t_s % period) - dt_fd)
        xp, yp, zp = fn(t_p)
        xm, ym, zm = fn(t_m)
        dt_span = max(t_p - t_m, 1e-4)
        vx = (xp - xm) / dt_span
        vy = (yp - ym) / dt_span
        vz = (zp - zm) / dt_span

        r_horiz = math.hypot(x, y)
        earth_drop = (r_horiz ** 2) / (2.0 * R_EFF_43_M)
        dz_eff = z_msl - radar_alt_msl_m - earth_drop
        rng = math.hypot(r_horiz, dz_eff)
        vr = (x * vx + y * vy + dz_eff * vz) / max(rng, 1.0)
        az_rad = math.atan2(x, y)
        az_deg = math.degrees(az_rad)
        el_hor_deg = math.degrees(math.atan2(dz_eff, max(r_horiz, 1.0)))
        el_bore_deg = el_hor_deg - float(mech_tilt_deg)
        scan_angle_deg, scan_loss_db = compute_scan_loss_db(az_deg, el_bore_deg, ARRAY_SCAN_LOSS_EXP)

        snr_bore_db = compute_target_snr_db(rng, rcs_dbsm, cfg, lb, doppler_win, rain_atten_db_per_km)
        snr_db = snr_bore_db + scan_loss_db
        r_ua = max(cfg.r_ua_m, 100.0)
        trip_idx = int(rng // r_ua) + 1
        r_fold = rng % r_ua if rng > r_ua else rng
        v_ua = max(cfg.v_ua_mps, 0.5)
        v_fold = ((vr + v_ua) % (2.0 * v_ua)) - v_ua

        # SNR-dependent monopulse angle & SNR measurement noise (3.2 deg Az BW, 4.6 deg El BW)
        # Beamwidth widens as 1/cos(theta) off phased-array boresight
        bw_stretch = 1.0 / max(math.cos(math.radians(scan_angle_deg)), 0.25)
        snr_lin = max(10.0 ** (snr_db / 10.0), 1.0)
        sigma_az = min(1.8, (3.2 * bw_stretch) / (1.6 * math.sqrt(2.0 * snr_lin)))
        sigma_el = min(2.4, (4.6 * bw_stretch) / (1.6 * math.sqrt(2.0 * snr_lin)))
        if meas_rng is not None:
            az_meas = az_deg + float(meas_rng.normal(0.0, sigma_az))
            el_hor_meas = el_hor_deg + float(meas_rng.normal(0.0, sigma_el))
            snr_meas = snr_db + float(meas_rng.normal(0.0, 0.65))
        else:
            az_meas = az_deg
            el_hor_meas = el_hor_deg
            snr_meas = snr_db

        out.append({
            "idx": idx,
            "name": name,
            "rcs_dbsm": rcs_dbsm,
            "x_m": x,
            "y_m": y,
            "z_msl_m": z_msl,
            "dz_eff_m": dz_eff,
            "range_m": rng,
            "r_fold_m": r_fold,
            "trip_num": trip_idx,
            "vel_mps": vr,
            "v_fold_mps": v_fold,
            "az_rad": az_rad,
            "az_deg": round(az_deg, 3),
            "el_hor_deg": round(el_hor_deg, 3),
            "el_bore_deg": round(el_bore_deg, 3),
            "scan_angle_deg": round(scan_angle_deg, 2),
            "scan_loss_db": round(scan_loss_db, 2),
            "az_meas_deg": round(az_meas, 3),
            "el_hor_meas_deg": round(el_hor_meas, 3),
            "el_bore_meas_deg": round(el_hor_meas - float(mech_tilt_deg), 3),
            "sigma_az_deg": round(sigma_az, 3),
            "sigma_el_deg": round(sigma_el, 3),
            "snr_bore_db": round(snr_bore_db, 2),
            "snr_db": round(snr_db, 2),
            "snr_meas_db": round(snr_meas, 2),
        })
    return out


def compute_planned_paths(
    scenario: str = "nominal",
    radar_alt_msl_m: float = 425.0,
    mech_tilt_deg: float = 0.2,
) -> list[dict[str, Any]]:
    """Precompute dense planned 2D & Az/El trajectory curves for background plot guides."""
    ts = np.linspace(0.0, 179.0, 120)
    acs0 = eval_simulated_aircraft(0.0, scenario, radar_alt_msl_m=radar_alt_msl_m, mech_tilt_deg=mech_tilt_deg)
    paths = [
        {"name": acs0[0]["name"], "x_km": [], "y_km": [], "r_km": [], "az_deg": [], "el_hor_deg": [], "t_s": []},
        {"name": acs0[1]["name"], "x_km": [], "y_km": [], "r_km": [], "az_deg": [], "el_hor_deg": [], "t_s": []},
    ]
    for tv in ts:
        acs = eval_simulated_aircraft(float(tv), scenario, radar_alt_msl_m=radar_alt_msl_m, mech_tilt_deg=mech_tilt_deg)
        for i in range(2):
            paths[i]["x_km"].append(round(acs[i]["x_m"] / 1000.0, 3))
            paths[i]["y_km"].append(round(acs[i]["y_m"] / 1000.0, 3))
            paths[i]["r_km"].append(round(acs[i]["range_m"] / 1000.0, 3))
            paths[i]["az_deg"].append(round(acs[i]["az_deg"], 3))
            paths[i]["el_hor_deg"].append(round(acs[i]["el_hor_deg"], 3))
            paths[i]["t_s"].append(round(float(tv), 2))
    return paths


class LiveRadarSession:
    """Thread-safe background radar engine driving live ZUBoard 1CG or --mock mode."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.mock = bool(args.mock)
        self.host = str(args.host)
        self.port = int(args.port)
        self.dt_s = float(args.dt_s)
        self.interval_s = max(0.08, float(args.interval_ms) / 1000.0)
        self.physics = RadarPhysics()

        self.lock = threading.Lock()
        self.wake_evt = threading.Event()
        self.stop_evt = threading.Event()

        raw_site = getattr(args, "site", "point_mugu_hilltop")
        norm_site = SITE_CLI_ALIASES.get(raw_site, raw_site)
        init_site = "echo_gen" if getattr(args, "source", "real-dem") == "echo-gen" else norm_site
        init_cfar = CFAR_NAME_TO_ID.get(getattr(args, "cfar_mode", "ca"), 0)
        init_mti = getattr(args, "pl_mti", "off") == "on"

        init_map = str(getattr(args, "map_style", "satellite"))
        if init_map == "street":
            init_map = "open-street-map"
        elif init_map == "grid":
            init_map = "none"
        init_fc_ghz = float(getattr(args, "fc_ghz", 16.5))
        init_lam = 299_792_458.0 / (init_fc_ghz * 1e9)
        init_zoner_khz = float(getattr(args, "zoner_width_khz", 2.0))
        init_zoner_mode = str(getattr(args, "zoner_mode", "gate"))
        init_zoner_half_mps = (0.5 * init_zoner_khz * 1000.0 * init_lam / 2.0) if init_zoner_mode != "off" else 0.0
        init_r5f_notch = init_zoner_half_mps if init_zoner_mode != "off" else float(getattr(args, "mti_notch_mps", 0.0))
        init_lb_preset = str(getattr(args, "lb_preset", "long_range_180km"))
        lb_p = LINK_BUDGET_PRESETS.get(init_lb_preset, LINK_BUDGET_PRESETS["long_range_180km"])
        init_prf_cycle = str(getattr(args, "prf_cycle", "off"))
        if init_prf_cycle not in PRF_SCHEDULES:
            init_prf_cycle = "off"
        init_mofn_m = int(getattr(args, "mofn_m", PRF_SCHEDULES[init_prf_cycle]["default_m"] if init_prf_cycle != "off" else 3))
        self.cfg_state: dict[str, Any] = {
            "site": init_site,
            "platform_mode": str(getattr(args, "platform", "stationary")),
            "imu_grade": str(getattr(args, "imu_grade", "industrial_mems")),
            "mocomp_mode": str(getattr(args, "mocomp_mode", "taccar" if bool(getattr(args, "imu_mocomp", False)) else "off")),
            "imu_mocomp_en": bool(getattr(args, "imu_mocomp", False)) or (str(getattr(args, "mocomp_mode", "off")) != "off"),
            "el_deg": float(getattr(args, "el", 2.0)),
            "mech_tilt_deg": 0.2,
            "prf_khz": float(getattr(args, "prf_khz", 30.0)),
            "prf_cycle_mode": init_prf_cycle,
            "mofn_m": init_mofn_m,
            "tau_tx_us": float(getattr(args, "tau_tx_us", 10.0)),
            "lfm_bw_mhz": float(getattr(args, "lfm_bw_mhz", 10.0)),
            "fs_mhz": float(getattr(args, "fs_mhz", 67.5)),
            "guard_us": float(getattr(args, "guard_us", 0.93)),
            "doppler_win": str(getattr(args, "doppler_win", "taylor")),
            "fc_ghz": init_fc_ghz,
            "m_pulses": int(getattr(args, "m_pulses", 2048)),
            "pl_mti": bool(init_mti),
            "cfar_mode": int(init_cfar),
            "cfar_alpha": 12.5,
            "cfar_min_pow": 32,
            "cfar_nms_en": True,
            "cmap_beta": 0.125,
            "cmap_thresh": 9.5,
            "tbd_logit_thresh": 0.5,
            "overlay": str(getattr(args, "overlay", "none")),
            "scenario": str(getattr(args, "scenario", "nominal")),
            "map_style": init_map,
            "stc_mode": "on" if bool(getattr(args, "stc", False)) else "auto",
            "stc_agc": bool(getattr(args, "stc", False)),
            "rolloff_depth_db": 15.0,
            "rolloff_edge_pct": 8.5,
            "rain_mode": str(getattr(args, "rain_mode", "off")),
            "enable_road_traffic": bool(getattr(args, "road_traffic", False)),
            "enable_second_trip": True,
            "enable_wind_turbine": False,
            "wind_mps": 6.5,
            "mast_sway_mps": 0.28,
            "lo_pn_dbc_hz": -92.0,
            "mod_spur_enable": True,
            "k_dist_nu": 0.0,  # 0.0 = Site Auto, < 0 = OFF (Gaussian), > 0 = explicit shape nu
            "zoner_mode": init_zoner_mode,
            "zoner_width_khz": init_zoner_khz,
            "r5f_notch_mps": round(init_r5f_notch, 2),
            "lb_preset": init_lb_preset,
            "lb_pt_w": float(lb_p["pt_w"]),
            "lb_g_tx_dbi": float(lb_p["g_tx_dbi"]),
            "lb_g_rx_dbi": float(lb_p["g_rx_dbi"]),
            "lb_nf_db": float(lb_p["nf_db"]),
            "lb_loss_sys_db": float(lb_p["loss_sys_db"]),
            "lb_atm_db_per_km": float(lb_p["atm_loss_db_per_km"]),
            "lb_t_sys_k": float(lb_p["t_sys_k"]),
            "paused": False,
        }
        self._hw_dirty = True
        self._step_once_req = False
        self._reset_req = False
        self._reset_aux_req = False
        self.hw_error: str | None = None
        self._consec_errors = 0
        # Deterministic Replay Burst (A/B comparison) state
        self._burst_active = False
        self._burst_step = 0
        self._burst_len = 12
        self._burst_seed_base = 20261205
        self._burst_accum: dict[str, Any] = {}
        self.burst_baseline_a: dict[str, Any] | None = None
        self.burst_latest_b: dict[str, Any] | None = None
        self.burst_pinned_a = False
        self.burst_run_id = 0

        self.client = ZUBoardClient(host=self.host, port=self.port, timeout=1.8, mock=self.mock)
        self.hw_version = STAGE2_VERSION
        self.hw_grid = (256, 64)
        if not self.mock:
            try:
                self.hw_version = self.client.reg_read(REG_RADAR_VERSION)
                self.hw_grid = self.client.read_stage2_grid_info()
                print(
                    f"[WEB-GUI] Connected to live ZUBoard 1CG ({self.host}:{self.port}): "
                    f"VERSION=0x{self.hw_version:08X} PL_GRID={self.hw_grid[0]}x{self.hw_grid[1]}"
                )
                if self.hw_version != STAGE2_VERSION:
                    loaded_name = KNOWN_HW_VERSIONS.get(self.hw_version, f"0x{self.hw_version:08X}")
                    self.hw_error = (
                        f"Wrong ZUBoard bitstream loaded: {loaded_name} (need Stage 2 Radar 0x{STAGE2_VERSION:08X}). "
                        f"Re-boot via JTAG: PROJECT=stage2_radar_ai /tools/Xilinx/Vitis/2024.2/bin/xsdb sw/boot_jtag.tcl"
                    )
                    print(f"[WEB-GUI ERROR] {self.hw_error}", file=sys.stderr)
            except Exception as exc:
                self.hw_version = 0
                self.hw_error = f"ZUBoard 1CG ({self.host}:{self.port}) unreachable: {exc}"
                print(f"[WEB-GUI ERROR] {self.hw_error}", file=sys.stderr)
        else:
            print("[WEB-GUI] Running in --mock mode (bit-exact PL model + host C99 R5F tracker)")

        self.mock_tracker = HostR5FRadarTracker(
            n_range=256, m_pulses=64,
            m_confirm=2, n_confirm=3, max_coast=5,
            gate_chi2=25.0, sigma_a_mps2=12.0, cluster_radius=1,
        )
        self.clutter_map = AdaptiveClutterMapCFAR(shape=(256, 64), beta=0.125, censor_mult=5.0)
        self.tbd_ring: deque[np.ndarray] = deque(maxlen=8)
        self.disambiguator = MultiPRFDisambiguator(
            schedule_key=init_prf_cycle if init_prf_cycle != "off" else "mprf_3of5",
            m_required=init_mofn_m,
        )
        if init_prf_cycle == "off":
            self.disambiguator.configure("off", init_mofn_m)
        self.sim_time_s = 0.0
        self.cpi_seq = 0
        self.planned_paths = compute_planned_paths(
            self.cfg_state["scenario"],
            radar_alt_msl_m=_site_radar_alt_msl(self.cfg_state["site"]),
            mech_tilt_deg=float(self.cfg_state["mech_tilt_deg"]),
        )

        # Rolling trajectory, 5D measurable, monopulse angle tracker & track histories
        self.hist_max = 90
        self.hist_truth: list[deque] = [deque(maxlen=self.hist_max), deque(maxlen=self.hist_max)]
        self.hist_meas: list[deque] = [deque(maxlen=self.hist_max), deque(maxlen=self.hist_max)]
        self.hist_tracks: deque = deque(maxlen=self.hist_max)
        self.hist_cfar_r: deque = deque(maxlen=self.hist_max)
        self.hist_tbd_r: deque = deque(maxlen=self.hist_max)
        self.hist_mofn: deque = deque(maxlen=self.hist_max)
        self.hist_mofn_tracks: deque = deque(maxlen=self.hist_max)
        self.monopulse_trackers: dict[int, dict[str, Any]] = {}
        self.mofn_tracker = UnwrappedMofNTracker(m_confirm=2, max_coast=12)
        self.mofn_err3d_hist: dict[int, deque] = {}
        self._blind_zone_cache_key: tuple[Any, ...] | None = None
        self._blind_zone_cache_payload: dict[str, Any] | None = None
        self.latest_payload: dict[str, Any] | None = None
        self._latest_seq: int = -1
        self._latest_json_bytes: bytes | None = None
        self._latest_gzip_bytes: bytes | None = None
        self._latest_err_tag: str | None = None
        self.cfg_rev: int = 0
        self._cfg_changed_req: bool = False

        self.worker = threading.Thread(target=self._run_loop, daemon=True)
        self.worker.start()

    def update_config(self, updates: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(updates, dict):
            with self.lock:
                snap = dict(self.cfg_state)
                snap["cfg_rev"] = self.cfg_rev
                return snap
        with self.lock:
            changed_hw = False
            changed_any = False
            # Handle link budget preset expansion first so individual overrides still apply
            if "lb_preset" in updates and str(updates["lb_preset"]) in LINK_BUDGET_PRESETS:
                pk = str(updates["lb_preset"])
                pr = LINK_BUDGET_PRESETS[pk]
                self.cfg_state["lb_preset"] = pk
                self.cfg_state["lb_pt_w"] = float(pr["pt_w"])
                self.cfg_state["lb_g_tx_dbi"] = float(pr["g_tx_dbi"])
                self.cfg_state["lb_g_rx_dbi"] = float(pr["g_rx_dbi"])
                self.cfg_state["lb_nf_db"] = float(pr["nf_db"])
                self.cfg_state["lb_loss_sys_db"] = float(pr["loss_sys_db"])
                self.cfg_state["lb_atm_db_per_km"] = float(pr["atm_loss_db_per_km"])
                self.cfg_state["lb_t_sys_k"] = float(pr["t_sys_k"])
                self._reset_aux_req = True
                changed_any = True

            for k in (
                "site", "platform_mode", "imu_grade", "mocomp_mode", "imu_mocomp_en",
                "el_deg", "mech_tilt_deg", "prf_khz", "prf_cycle_mode", "mofn_m", "tau_tx_us", "lfm_bw_mhz", "fs_mhz",
                "guard_us", "doppler_win", "fc_ghz", "m_pulses", "pl_mti", "cfar_mode",
                "cfar_alpha", "cfar_min_pow", "cfar_nms_en", "cmap_beta", "cmap_thresh",
                "tbd_logit_thresh", "overlay", "scenario", "map_style", "stc_mode", "stc_agc",
                "rolloff_depth_db", "rolloff_edge_pct",
                "rain_mode", "enable_road_traffic", "enable_second_trip",
                "enable_wind_turbine", "wind_mps", "mast_sway_mps",
                "lo_pn_dbc_hz", "mod_spur_enable", "k_dist_nu",
                "zoner_mode", "zoner_width_khz", "r5f_notch_mps",
                "lb_pt_w", "lb_g_tx_dbi", "lb_g_rx_dbi", "lb_nf_db",
                "lb_loss_sys_db", "lb_atm_db_per_km", "lb_t_sys_k", "paused",
            ):
                if k not in updates:
                    continue
                raw_v = updates[k]
                try:
                    if k == "site":
                        val = SITE_CLI_ALIASES.get(str(raw_v), str(raw_v))
                        if val not in SITES_INFO:
                            continue
                    elif k == "el_deg":
                        val = max(-1.0, min(60.0, float(raw_v)))
                    elif k == "mech_tilt_deg":
                        val = round(max(-10.0, min(30.0, float(raw_v))), 2)
                    elif k == "prf_khz":
                        val = float(raw_v)
                        if val < 0.5 or val > 45.0:
                            val = 30.0
                    elif k == "prf_cycle_mode":
                        val = str(raw_v)
                        if val not in PRF_SCHEDULES:
                            val = "off"
                    elif k == "mofn_m":
                        val = max(2, min(6, int(raw_v)))
                    elif k == "tau_tx_us":
                        val = max(1.0, min(50.0, float(raw_v)))
                    elif k == "lfm_bw_mhz":
                        val = max(1.0, min(60.0, float(raw_v)))
                    elif k == "fs_mhz":
                        val = max(10.0, min(200.0, float(raw_v)))
                    elif k == "guard_us":
                        val = max(0.05, min(10.0, float(raw_v)))
                    elif k == "doppler_win":
                        val = str(raw_v)
                        if val not in ("taylor", "blackman_harris", "rect"):
                            val = "taylor"
                    elif k == "fc_ghz":
                        val = max(3.0, min(35.0, float(raw_v)))
                    elif k == "m_pulses":
                        val = int(raw_v)
                        if val not in (64, 512, 1024, 2048):
                            val = 2048
                    elif k == "cfar_mode":
                        val = int(raw_v)
                        if val not in (0, 1, 2, 3, 4):
                            val = 0
                    elif k == "cfar_alpha":
                        val = round(max(2.0, min(40.0, float(raw_v))), 2)
                    elif k == "cfar_min_pow":
                        val = max(0, min(100_000, int(round(float(raw_v)))))
                    elif k == "cmap_beta":
                        val = round(max(0.01, min(0.50, float(raw_v))), 3)
                    elif k == "cmap_thresh":
                        val = round(max(1.5, min(40.0, float(raw_v))), 2)
                    elif k == "tbd_logit_thresh":
                        val = round(max(-1.0, min(6.0, float(raw_v))), 2)
                    elif k == "overlay":
                        val = str(raw_v)
                        if val not in ("none", "tbd_2p1d", "clutter_map"):
                            val = "none"
                    elif k == "scenario":
                        val = str(raw_v)
                        if val not in ("nominal", "dim_subcfar", "slow_hover", "high_g", "crossing"):
                            val = "nominal"
                    elif k == "map_style":
                        val = str(raw_v)
                        if val == "street":
                            val = "open-street-map"
                        elif val == "grid":
                            val = "none"
                        if val not in ("satellite", "open-street-map", "carto-positron", "none"):
                            val = "satellite"
                    elif k == "rain_mode":
                        val = str(raw_v)
                        if val not in ("off", "light", "heavy_squall"):
                            val = "off"
                    elif k == "wind_mps":
                        val = round(max(0.5, min(25.0, float(raw_v))), 2)
                    elif k == "mast_sway_mps":
                        val = round(max(0.0, min(1.5, float(raw_v))), 3)
                    elif k == "lo_pn_dbc_hz":
                        val = round(max(-150.0, min(-65.0, float(raw_v))), 1)
                    elif k == "k_dist_nu":
                        fv = float(raw_v)
                        val = -1.0 if fv < 0.0 else (0.0 if fv == 0.0 else round(max(0.2, min(20.0, fv)), 2))
                    elif k == "zoner_mode":
                        val = str(raw_v)
                        if val not in ("off", "gate", "blank"):
                            val = "gate"
                    elif k == "platform_mode":
                        val = str(raw_v)
                        if val not in PLATFORM_CARDS:
                            val = "stationary"
                    elif k == "imu_grade":
                        val = str(raw_v)
                        if val not in IMU_GRADES:
                            val = "industrial_mems"
                    elif k == "mocomp_mode":
                        val = str(raw_v).lower()
                        if val not in ("off", "taccar", "dpca", "stap"):
                            val = "off"
                    elif k == "stc_mode":
                        val = str(raw_v)
                        if val not in ("auto", "on", "off"):
                            val = "auto"
                    elif k == "rolloff_depth_db":
                        val = round(max(0.0, min(40.0, float(raw_v))), 1)
                    elif k == "rolloff_edge_pct":
                        val = round(max(0.0, min(20.0, float(raw_v))), 1)
                    elif k == "zoner_width_khz":
                        val = max(0.1, min(30.0, float(raw_v)))
                    elif k in (
                        "pl_mti", "imu_mocomp_en", "cfar_nms_en", "stc_agc", "enable_road_traffic",
                        "enable_second_trip", "enable_wind_turbine", "mod_spur_enable", "paused",
                    ):
                        val = bool(raw_v)
                    elif k == "r5f_notch_mps":
                        val = max(0.0, min(120.0, float(raw_v)))
                    elif k == "lb_pt_w":
                        val = max(0.1, min(1_000_000.0, float(raw_v)))
                    elif k in ("lb_g_tx_dbi", "lb_g_rx_dbi"):
                        val = max(0.0, min(60.0, float(raw_v)))
                    elif k in ("lb_nf_db", "lb_loss_sys_db"):
                        val = max(0.0, min(30.0, float(raw_v)))
                    elif k == "lb_atm_db_per_km":
                        val = max(0.0, min(2.0, float(raw_v)))
                    elif k == "lb_t_sys_k":
                        val = max(50.0, min(2000.0, float(raw_v)))
                    else:
                        continue
                except (TypeError, ValueError):
                    continue
                if self.cfg_state.get(k) != val:
                    self.cfg_state[k] = val
                    changed_any = True
                    if k.startswith("lb_") and k != "lb_preset" and "lb_preset" not in updates:
                        self.cfg_state["lb_preset"] = "custom"
                    if k.startswith("lb_"):
                        self._reset_aux_req = True
                    if k in ("site", "pl_mti", "cfar_mode", "cfar_alpha", "cfar_min_pow", "cfar_nms_en", "r5f_notch_mps"):
                        changed_hw = True
                    if k in (
                        "site", "platform_mode", "imu_grade", "mocomp_mode", "imu_mocomp_en",
                        "el_deg", "prf_khz", "prf_cycle_mode", "tau_tx_us", "lfm_bw_mhz",
                        "guard_us", "doppler_win", "fc_ghz", "pl_mti", "stc_mode", "stc_agc",
                        "rolloff_depth_db", "rolloff_edge_pct",
                        "rain_mode", "enable_road_traffic", "enable_second_trip",
                        "enable_wind_turbine", "wind_mps", "mast_sway_mps",
                        "lo_pn_dbc_hz", "mod_spur_enable", "k_dist_nu",
                        "scenario", "zoner_mode", "zoner_width_khz", "cmap_beta",
                    ):
                        self._reset_aux_req = True
                    if k == "mocomp_mode":
                        self.cfg_state["imu_mocomp_en"] = (val != "off")
                    elif k == "imu_mocomp_en" and "mocomp_mode" not in updates:
                        self.cfg_state["mocomp_mode"] = "taccar" if val else "off"
                    if k == "stc_mode":
                        self.cfg_state["stc_agc"] = (val == "on")
                    elif k == "stc_agc" and "stc_mode" not in updates:
                        self.cfg_state["stc_mode"] = "on" if val else "off"
                    if k == "site" and val == "torrance_rooftop" and "stc_mode" not in updates and "stc_agc" not in updates:
                        # Protect high-clutter urban grazing sites automatically unless user explicitly turned STC OFF after switching
                        if self.cfg_state.get("stc_mode") != "on":
                            self.cfg_state["stc_mode"] = "auto"
                    if k == "prf_cycle_mode":
                        sched_info = PRF_SCHEDULES.get(val, PRF_SCHEDULES["off"])
                        if val != "off" and "mofn_m" not in updates:
                            self.cfg_state["mofn_m"] = int(sched_info["default_m"])
                        n_s = max(len(sched_info["prfs_khz"]), 2)
                        self.cfg_state["mofn_m"] = max(2, min(n_s, int(self.cfg_state["mofn_m"])))
                    if k == "mofn_m":
                        sched_info = PRF_SCHEDULES.get(self.cfg_state["prf_cycle_mode"], PRF_SCHEDULES["off"])
                        n_s = max(len(sched_info["prfs_khz"]), 2)
                        self.cfg_state["mofn_m"] = max(2, min(n_s, int(val)))
                    if k in ("scenario", "site", "mech_tilt_deg"):
                        self.planned_paths = compute_planned_paths(
                            self.cfg_state["scenario"],
                            radar_alt_msl_m=_site_radar_alt_msl(self.cfg_state["site"]),
                            mech_tilt_deg=float(self.cfg_state["mech_tilt_deg"]),
                        )
                    if k == "scenario":
                        self._reset_req = True
            # Keep R5F zero-Doppler gate synced to DC-centered zoner half-width (kHz -> m/s)
            if "zoner_mode" in updates or "zoner_width_khz" in updates or "fc_ghz" in updates:
                lam_m = 299_792_458.0 / (float(self.cfg_state["fc_ghz"]) * 1e9)
                half_mps = (
                    0.5 * float(self.cfg_state["zoner_width_khz"]) * 1000.0 * lam_m / 2.0
                    if self.cfg_state["zoner_mode"] != "off"
                    else 0.0
                )
                if abs(float(self.cfg_state.get("r5f_notch_mps", 0.0)) - half_mps) > 1e-4:
                    self.cfg_state["r5f_notch_mps"] = round(half_mps, 2)
                    changed_hw = True
                    changed_any = True
            if updates.get("pin_baseline_a") and self.burst_latest_b is not None:
                self.burst_baseline_a = dict(self.burst_latest_b)
                self.burst_pinned_a = True
                changed_any = True
            if updates.get("clear_ab"):
                self.burst_baseline_a = None
                self.burst_latest_b = None
                self.burst_pinned_a = False
                changed_any = True
            if updates.get("replay_burst"):
                blen = int(updates.get("burst_len", 12))
                self._burst_len = max(4, min(32, blen))
                if self.burst_latest_b is not None and not self.burst_pinned_a:
                    self.burst_baseline_a = dict(self.burst_latest_b)
                self._burst_active = True
                self._burst_step = 0
                self._burst_accum = {
                    "cfar_dets": [],
                    "confirmed": [],
                    "clutter_tracks": [],
                    "r_errs_m": [],
                    "p95_dc": [],
                    "clip_pct": [],
                    "frame_ms": [],
                    "tbd_peaks": [],
                }
                self.cfg_state["paused"] = False
                self._reset_req = True
                self._reset_aux_req = True
                changed_hw = True
                changed_any = True
            if updates.get("step_once"):
                self._step_once_req = True
                self._burst_active = False
            if updates.get("reset"):
                self._reset_req = True
                self._reset_aux_req = True
                self._burst_active = False
                changed_hw = True
                changed_any = True
            if changed_hw:
                self._hw_dirty = True
            if changed_any:
                self.cfg_rev += 1
                self._cfg_changed_req = True
            snap = dict(self.cfg_state)
            snap["cfg_rev"] = self.cfg_rev
        self.wake_evt.set()
        return snap

    def _apply_hw_config(self, st: dict[str, Any], flush_tracks: bool = False) -> None:
        alpha_q8 = int(round(float(st.get("cfar_alpha", 12.5)) * 256.0))
        min_pow = int(st.get("cfar_min_pow", 32))
        nms_en = bool(st.get("cfar_nms_en", True))
        is_echo = st["site"] == "echo_gen"
        hw_cfar_mode = 1 if st["cfar_mode"] == 4 else (st["cfar_mode"] & 0x3)
        if self.mock:
            self.mock_tracker.set_mti_notch(st["r5f_notch_mps"])
            if flush_tracks:
                self.mock_tracker = HostR5FRadarTracker(
                    n_range=256, m_pulses=64,
                    m_confirm=2, n_confirm=3, max_coast=5,
                    gate_chi2=25.0, sigma_a_mps2=12.0, cluster_radius=1,
                )
                self.mock_tracker.set_mti_notch(st["r5f_notch_mps"])
            return

        if is_echo:
            tgts = [
                TargetSpec.from_physical(1550.0, -58.0, 0.095, 256, 64, self.physics, name="T0"),
                TargetSpec.from_physical(2850.0, +82.0, 0.085, 256, 64, self.physics, name="T1"),
                TargetSpec.from_physical(3920.0, -96.0, 0.080, 256, 64, self.physics, name="T2"),
            ]
            self.client.configure_radar_targets(
                tgts, n_range=256, m_pulses=64,
                cfar_alpha_q8=alpha_q8, cfar_nms_en=nms_en, cfar_mode=hw_cfar_mode,
                cfar_min_pow=min_pow, noise_amp=350, noise_shift=0, clutter_amp=4500,
                prng_seed=0xACE1BEEF, win_range_en=True, win_doppler_en=True,
                mti_en=st["pl_mti"], continuous=False, dma_sparse=False, src_sel=0,
                soft_reset=True,
            )
            self.client.set_r5f_scenario_override(dt_s=0.0, mti_notch_mps=st["r5f_notch_mps"])
        else:
            ctrl = (
                RADAR_CTRL_SRC_SEL
                | RADAR_CTRL_WIN_DOPPLER
                | (RADAR_CTRL_MTI_EN if st["pl_mti"] else 0)
            )
            self.client.reg_write(REG_RADAR_CTRL, ctrl | RADAR_CTRL_SOFT_RESET | RADAR_CTRL_DET_FIFO_CLR)
            time.sleep(0.008)
            self.client.reg_write(REG_RADAR_CTRL, ctrl)
            cfar_cfg = (alpha_q8 & 0xFFFF) | (0 if nms_en else (1 << 16)) | ((hw_cfar_mode & 0x3) << 17)
            self.client.reg_write(REG_RADAR_CFAR_CFG, cfar_cfg)
            self.client.reg_write(REG_RADAR_CFAR_MIN_POW, min_pow)
            self.client.set_r5f_scenario_override(dt_s=self.dt_s, mti_notch_mps=st["r5f_notch_mps"])
            if flush_tracks:
                quiet = np.zeros(256 * 64, dtype=np.uint32)
                for _ in range(7):
                    _ = self.client.dma_stream(quiet, 256 * 64)
                    time.sleep(0.008)

    def _step_cpi(self, st: dict[str, Any], burst_step_idx: int | None = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        self.cpi_seq += 1
        t_cur = self.sim_time_s
        self.sim_time_s += self.dt_s

        cfar_alpha = float(st.get("cfar_alpha", 12.5))
        alpha_q8 = int(round(cfar_alpha * 256.0))
        min_pow = int(st.get("cfar_min_pow", 32))
        nms_en = bool(st.get("cfar_nms_en", True))
        cmap_beta = float(st.get("cmap_beta", 0.125))
        cmap_thresh = float(st.get("cmap_thresh", 9.5))
        tbd_logit_thresh = float(st.get("tbd_logit_thresh", 0.5))
        self.clutter_map.beta = cmap_beta

        m_hi = int(st["m_pulses"])
        is_echo = st["site"] == "echo_gen"
        hw_cfar_mode = 1 if st["cfar_mode"] == 4 else (st["cfar_mode"] & 0x3)
        use_clutter_map_cfar = st["cfar_mode"] == 4

        prf_cycle_mode = str(st.get("prf_cycle_mode", "off"))
        mofn_m = int(st.get("mofn_m", 3))
        prf_cycle_active = (prf_cycle_mode != "off") and (not is_echo) and (prf_cycle_mode in PRF_SCHEDULES)
        cycle_slot = 0
        if prf_cycle_active:
            self.disambiguator.configure(prf_cycle_mode, mofn_m)
            prf_khz_disp, cycle_slot = self.disambiguator.next_prf_khz()
        else:
            prf_khz_disp = float(st.get("prf_khz", 30.0))
        tau_tx_us = float(st.get("tau_tx_us", 10.0))
        lfm_bw_hz = float(st.get("lfm_bw_mhz", 10.0)) * 1e6
        fs_hz = float(st.get("fs_mhz", 67.5)) * 1e6
        guard_us = float(st.get("guard_us", 0.93))
        fc_hz = float(st.get("fc_ghz", 16.5)) * 1e9
        doppler_win = str(st.get("doppler_win", "taylor"))
        rain_mode = str(st.get("rain_mode", "off"))
        rain_atten_db_per_km = 0.15 if rain_mode == "heavy_squall" else (0.02 if rain_mode == "light" else 0.0)
        enable_road_traffic = bool(st.get("enable_road_traffic", False))
        enable_second_trip = bool(st.get("enable_second_trip", True))
        enable_wind_turbine = bool(st.get("enable_wind_turbine", False))
        wind_mps = float(st.get("wind_mps", 6.5))
        mast_sway_mps = float(st.get("mast_sway_mps", 0.28))
        lo_pn_dbc_hz = float(st.get("lo_pn_dbc_hz", -92.0))
        mod_spur_enable = bool(st.get("mod_spur_enable", True))
        k_dist_nu_cfg = float(st.get("k_dist_nu", 0.0))
        enable_k_dist = k_dist_nu_cfg >= 0.0
        k_dist_shape_nu = k_dist_nu_cfg if k_dist_nu_cfg > 0.0 else None

        platform_mode = str(st.get("platform_mode", "stationary"))
        imu_grade = str(st.get("imu_grade", "industrial_mems"))
        mocomp_mode = str(st.get("mocomp_mode", "taccar" if st.get("imu_mocomp_en") else "off"))
        imu_mocomp_en = mocomp_mode != "off"
        platform_state: dict[str, Any] = eval_platform_state("stationary", imu_grade, t_cur, MonostaticRadarConfig())
        mocomp_meta: dict[str, Any] = {"mocomp_cancel_gain_db": 0.0, "stap_cancel_gain_db": 0.0, "mocomp_mode": mocomp_mode, "imu_mocomp_en": imu_mocomp_en}
        zoner_mode = str(st.get("zoner_mode", "gate"))
        zoner_width_khz = float(st.get("zoner_width_khz", 2.0))
        zoner_half_hz = (0.5 * zoner_width_khz * 1000.0) if zoner_mode != "off" else 0.0
        zoner_suppressed = 0
        mod_alias_khz_disp = 2.8
        cpi_seed = (
            self._burst_seed_base + burst_step_idx * 17
            if burst_step_idx is not None
            else 20261203 + self.cpi_seq * 17
        )

        lb = LinkBudgetConfig(
            pt_w=float(st.get("lb_pt_w", 6000.0)),
            g_tx_dbi=float(st.get("lb_g_tx_dbi", 34.5)),
            g_rx_dbi=float(st.get("lb_g_rx_dbi", 34.5)),
            nf_db=float(st.get("lb_nf_db", 3.5)),
            loss_sys_db=float(st.get("lb_loss_sys_db", 4.5)),
            atm_loss_db_per_km=float(st.get("lb_atm_db_per_km", 0.016)),
            t_sys_k=float(st.get("lb_t_sys_k", 290.0)),
        )
        lb_delta_db = compute_link_budget_delta_db(lb, fc_hz=fc_hz, m_pulses=m_hi, window_name=doppler_win)
        atm_delta_db_km = float(lb.atm_loss_db_per_km) - 0.016

        dwell_cfg_ref = MonostaticRadarConfig(
            fc_hz=fc_hz,
            prf_hz=prf_khz_disp * 1000.0,
            tau_tx_us=tau_tx_us,
            lfm_bw_hz=lfm_bw_hz,
            fs_hz=fs_hz,
            tau_guard_rx_us=guard_us,
            tau_pre_tx_us=0.0,
            n_range=256,
            m_pulses=m_hi,
        )
        zoner_half_mps = zoner_half_hz * dwell_cfg_ref.wavelength_m / 2.0
        radar_alt_msl_m = _site_radar_alt_msl(st["site"])
        mech_tilt_deg = float(st.get("mech_tilt_deg", 0.2))
        meas_rng = np.random.default_rng(cpi_seed + 911)
        acs = eval_simulated_aircraft(
            t_cur,
            st.get("scenario", "nominal"),
            dwell_cfg=dwell_cfg_ref,
            link_budget=lb,
            doppler_win=doppler_win,
            rain_atten_db_per_km=rain_atten_db_per_km,
            radar_alt_msl_m=radar_alt_msl_m,
            mech_tilt_deg=mech_tilt_deg,
            meas_rng=meas_rng,
        )

        p95_dc_cnr_db = 0.0
        radar_horizon_km = 0.0
        n_clutter_amb = 0
        n_target_amb_180 = max(0, int(math.ceil(180_000.0 / max(dwell_cfg_ref.r_ua_m, 100.0))) - 1)
        first_trip_dom_db: float | None = None
        adc_clip_pct = 0.0
        agc_atten_db = 0.0
        coherent_m = m_hi

        if is_echo:
            # Hardware-native 256x64 PL echo_gen path
            coherent_m = 64
            dwell_cfg_ref = MonostaticRadarConfig(
                fc_hz=float(getattr(self.physics, "f0_hz", 13.6e9)),
                prf_hz=self.physics.prf_hz,
                tau_tx_us=10.0,
                lfm_bw_hz=10_000_000.0,
                fs_hz=67_500_000.0,
                tau_guard_rx_us=0.93,
                tau_pre_tx_us=0.0,
                n_range=256,
                m_pulses=64,
            )
            zoner_half_mps = zoner_half_hz * dwell_cfg_ref.wavelength_m / 2.0
            n_target_amb_180 = max(0, int(math.ceil(180_000.0 / max(dwell_cfg_ref.r_ua_m, 100.0))) - 1)

            if self.mock:
                tgts = [
                    TargetSpec.from_physical(1550.0, -58.0, 0.095, 256, 64, self.physics, name="T0"),
                    TargetSpec.from_physical(2850.0, +82.0, 0.085, 256, 64, self.physics, name="T1"),
                    TargetSpec.from_physical(3920.0, -96.0, 0.080, 256, 64, self.physics, name="T2"),
                ]
                ecfg = RadarEchoConfig(
                    n_range=256, m_pulses=64, noise_amp=350, noise_shift=0, clutter_amp=4500,
                    prng_seed=(0xACE1BEEF + (burst_step_idx if burst_step_idx is not None else self.cpi_seq)),
                )
                iqi, iqq = generate_echo_cpi_int16(ecfg, tgts)
                res_pl = run_rdm_pipeline_fixed(
                    iqi, iqq, win_range_en=True, win_doppler_en=True,
                    alpha_q8=alpha_q8, nms_en=nms_en, mti_en=st["pl_mti"], cfar_mode=hw_cfar_mode,
                )
                rdm_pl = res_pl.rdm_power.astype(np.uint32)
                pl_dets = [d for d in res_pl.detections if d["cut_power"] >= min_pow]
            else:
                rdm_pl = self.client.capture_radar_rdm(256, 64)
                mb = self.client.read_radar_tracks(strict=True)
                try:
                    imm_mb = self.client.read_radar_imm(strict=True)
                except Exception:
                    imm_mb = None
                pl_dets = [
                    d for d in ca_cfar_2d_int(rdm_pl, alpha_q8=alpha_q8, nms_en=nms_en, cfar_mode=hw_cfar_mode)
                    if d["cut_power"] >= min_pow
                ]

            cm_score, cm_dets, _ = self.clutter_map.step(
                rdm_pl, threshold=cmap_thresh, min_power=float(max(min_pow, 4)), nms_en=nms_en,
            )
            if use_clutter_map_cfar:
                pl_dets = cm_dets

            # Apply DC-Centered Zoner gating in EchoGen mode too
            if zoner_half_mps > 0.0:
                kept_echo = []
                for d in pl_dets:
                    vd = self.physics.doppler_bin_to_vel_mps(d["doppler_bin"], 64)
                    if abs(vd) <= zoner_half_mps:
                        zoner_suppressed += 1
                    else:
                        kept_echo.append(d)
                pl_dets = kept_echo

            if self.mock:
                _, raw_mb = self.mock_tracker.step(self.cpi_seq, pl_dets, self.dt_s)
                _, raw_imm = self.mock_tracker.export_imm_mailbox()
                self.client.set_mock_track_mailbox(raw_mb)
                self.client.set_mock_imm_mailbox(raw_imm)
                mb = self.client.read_radar_tracks(strict=True)
                imm_mb = self.client.read_radar_imm(strict=True)

            r_axis_km = np.arange(256, dtype=np.float64) * (self.physics.range_bin_m(256) / 1000.0)
            v_raw = np.array([self.physics.doppler_bin_to_vel_mps(d, 64) for d in range(64)], dtype=np.float64)
            col_ord = np.argsort(v_raw)
            v_axis_mps = v_raw[col_ord]
            v_pl_axis_mps = v_axis_mps
            p_ord = rdm_pl[:, col_ord].astype(np.float64)
            p_pos = p_ord[p_ord > 0.0]
            noise_lin = float(np.median(p_pos)) if p_pos.size > 0 else 1.0
            rdm_db = 10.0 * np.log10(np.maximum(p_ord, noise_lin * 1e-4) / max(noise_lin, 1.0))
            dc_col = int(np.argmin(np.abs(v_axis_mps)))
            p95_dc_cnr_db = float(np.percentile(rdm_db[:, dc_col], 95))

            disp_m = 64
            prf_khz_disp = round(self.physics.prf_hz / 1e3, 2)
            mod_alias_khz_disp = 0.0
            v_ua_disp = float(abs(self.physics.doppler_bin_to_vel_mps(32, 64)))
            r_start_km, r_end_km = float(r_axis_km[0]), float(r_axis_km[-1])
            dv_mps = 2.0 * v_ua_disp / 64.0
            if zoner_mode == "blank" and zoner_half_mps > 0.0:
                abs_v = np.abs(v_axis_mps)
                edge_w = max(1.5 * dv_mps, 0.5)
                taper = np.clip((abs_v - zoner_half_mps) / edge_w, 0.0, 1.0)
                taper = 0.5 * (1.0 - np.cos(np.pi * taper))
                rdm_db = rdm_db - 45.0 * (1.0 - taper)[None, :]
            exo_mask = (np.abs(v_axis_mps) > zoner_half_mps) if zoner_mode == "blank" else np.ones_like(v_axis_mps, dtype=bool)
            pos_mask = (p_ord > 0.0) & exo_mask[None, :]
            pos_db = rdm_db[pos_mask]
            zmin_db = round(float(np.percentile(pos_db, 10)) - 3.0, 1) if pos_db.size > 0 else -4.0
            zmax_db = round(max(float(np.percentile(pos_db, 99.9)), zmin_db + 20.0), 1) if pos_db.size > 0 else 50.0

            det_v = [self.physics.doppler_bin_to_vel_mps(d["doppler_bin"], 64) for d in pl_dets]
            det_r_km = [self.physics.bin_to_range_m(d["range_bin"], 256) / 1000.0 for d in pl_dets]
            det_pow_list = [float(d.get("cut_power", 1.0)) for d in pl_dets]
            truth_disp = [
                {
                    "idx": 0, "name": "T0 EchoGen", "rcs_dbsm": 10.0, "snr_db": 28.0, "snr_meas_db": 28.0,
                    "x_m": 0.0, "y_m": 1550.0, "z_msl_m": 250.0, "range_m": 1550.0, "r_fold_m": 1550.0,
                    "trip_num": 1, "vel_mps": -58.0, "v_fold_mps": -58.0, "az_rad": 0.0,
                    "az_deg": 0.0, "el_hor_deg": 8.0, "el_bore_deg": 8.0 - mech_tilt_deg,
                    "az_meas_deg": 0.0, "el_hor_meas_deg": 8.0, "el_bore_meas_deg": 8.0 - mech_tilt_deg,
                    "sigma_az_deg": 0.05, "sigma_el_deg": 0.07,
                },
                {
                    "idx": 1, "name": "T1 EchoGen", "rcs_dbsm": 10.0, "snr_db": 26.0, "snr_meas_db": 26.0,
                    "x_m": 0.0, "y_m": 2850.0, "z_msl_m": 420.0, "range_m": 2850.0, "r_fold_m": 2850.0,
                    "trip_num": 1, "vel_mps": +82.0, "v_fold_mps": +82.0, "az_rad": 0.0,
                    "az_deg": 0.0, "el_hor_deg": 8.0, "el_bore_deg": 8.0 - mech_tilt_deg,
                    "az_meas_deg": 0.0, "el_hor_meas_deg": 8.0, "el_bore_meas_deg": 8.0 - mech_tilt_deg,
                    "sigma_az_deg": 0.06, "sigma_el_deg": 0.09,
                },
            ]
        else:
            # Real-DEM monostatic Ku-band clutter at M = 2048 / 1024 / 512 / 64 slow-time pulses
            prf_hz = prf_khz_disp * 1000.0
            moving_tgts = [
                MovingTarget(name=a["name"], range_m=a["range_m"], vel_mps=a["vel_mps"], snr_db=a["snr_db"])
                for a in acs
            ]
            # Resolve Front-End STC/AGC mode (auto engages on high-clutter urban grazing or >85% FS clip guard)
            stc_mode = str(st.get("stc_mode", "on" if st.get("stc_agc") else "auto"))
            is_urban_grazing = (st["site"] == "torrance_rooftop" and float(st.get("el_deg", 2.0)) <= 6.0)
            enable_stc_now = (stc_mode == "on") or (stc_mode == "auto" and is_urban_grazing)
            auto_clip_guard = (stc_mode == "auto")
            ro_depth_db = float(st.get("rolloff_depth_db", 15.0))
            ro_edge_frac = float(st.get("rolloff_edge_pct", 8.5)) / 100.0
            ro_top_frac = ro_edge_frac * (0.075 / 0.085)

            cfg_hi = MonostaticRadarConfig(
                fc_hz=fc_hz,
                n_range=256,
                m_pulses=m_hi,
                prf_hz=prf_hz,
                tau_tx_us=tau_tx_us,
                lfm_bw_hz=lfm_bw_hz,
                fs_hz=fs_hz,
                tau_guard_rx_us=guard_us,
                tau_pre_tx_us=0.0,
                rolloff_frac_bottom=ro_edge_frac,
                rolloff_frac_top=ro_top_frac,
                rolloff_depth_db=ro_depth_db,
                enable_post_adc_rolloff=True,
                link_budget_delta_db=lb_delta_db,
                atm_delta_db_per_km=atm_delta_db_km,
                lo_pn_10khz_dbc_hz=lo_pn_dbc_hz,
                mod_spur_enable=mod_spur_enable,
                enable_icm_sway=True,
                wind_mps=wind_mps,
                mast_sway_mps=mast_sway_mps,
                enable_k_dist=enable_k_dist,
                k_dist_shape_nu=k_dist_shape_nu,
                enable_confusers=True,
                enable_second_trip=enable_second_trip,
                enable_road_traffic=enable_road_traffic,
                enable_weather_cell=(rain_mode != "off"),
                rain_mode=rain_mode,
                enable_wind_turbine=enable_wind_turbine,
                enable_pre_fft_mti=(bool(st["pl_mti"]) if (m_hi > 64 and platform_mode == "stationary") else False),
                enable_stc_agc=enable_stc_now,
                auto_stc_clip_guard=auto_clip_guard,
                static_texture_seed=7777,
            )
            dwell_cfg_ref = cfg_hi
            platform_state = eval_platform_state(platform_mode, imu_grade, t_cur, cfg_hi, seed=cpi_seed + 911)
            sim_hi = simulate_tower_clutter_cpi(
                st["site"],
                el_deg=st["el_deg"],
                cfg=cfg_hi,
                targets=moving_tgts,
                seed=cpi_seed,
                doppler_window=doppler_win,
            )
            if platform_state.get("active"):
                sim_hi, mocomp_meta = apply_moving_platform_to_cpi(
                    sim_hi,
                    platform_state,
                    imu_mocomp_en=imu_mocomp_en,
                    mocomp_mode=mocomp_mode,
                    enable_pre_fft_mti=bool(st["pl_mti"]) if m_hi > 64 else False,
                    doppler_window=doppler_win,
                    seed=cpi_seed + 131,
                )
            diag = sim_hi.diagnostics
            mod_alias_khz_disp = float(diag.get("mod_alias_khz", 2.8))
            p95_dc_cnr_db = float(diag.get("p95_dc_cnr_db", 0.0))
            radar_horizon_km = float(diag.get("radar_horizon_km", 0.0))
            n_clutter_amb = int(diag.get("n_clutter_ambiguities", 0))
            n_target_amb_180 = int(diag.get("n_target_ambiguities_180km", 0))
            first_trip_dom_db = diag.get("first_trip_dominance_db")
            adc_clip_pct = float(diag.get("adc_clip_pct", 0.0))
            agc_atten_db = float(diag.get("agc_atten_db", 0.0))

            # Build 256x64 coherent sub-aperture for live 150 MHz ZUBoard PL MM2S + 500 MHz R5F tracker
            if m_hi == 64:
                sim_pl = sim_hi
            else:
                cfg_pl = MonostaticRadarConfig(
                    fc_hz=fc_hz,
                    n_range=256,
                    m_pulses=64,
                    prf_hz=prf_hz,
                    tau_tx_us=tau_tx_us,
                    lfm_bw_hz=lfm_bw_hz,
                    fs_hz=fs_hz,
                    tau_guard_rx_us=guard_us,
                    tau_pre_tx_us=0.0,
                    rolloff_frac_bottom=ro_edge_frac,
                    rolloff_frac_top=ro_top_frac,
                    rolloff_depth_db=ro_depth_db,
                    enable_post_adc_rolloff=True,
                    link_budget_delta_db=lb_delta_db,
                    atm_delta_db_per_km=atm_delta_db_km,
                    lo_pn_10khz_dbc_hz=lo_pn_dbc_hz,
                    mod_spur_enable=mod_spur_enable,
                    enable_icm_sway=True,
                    wind_mps=wind_mps,
                    mast_sway_mps=mast_sway_mps,
                    enable_k_dist=enable_k_dist,
                    k_dist_shape_nu=k_dist_shape_nu,
                    enable_confusers=True,
                    enable_second_trip=enable_second_trip,
                    enable_road_traffic=enable_road_traffic,
                    enable_weather_cell=(rain_mode != "off"),
                    rain_mode=rain_mode,
                    enable_wind_turbine=enable_wind_turbine,
                    enable_pre_fft_mti=False,
                    enable_stc_agc=enable_stc_now,
                    auto_stc_clip_guard=auto_clip_guard,
                    static_texture_seed=7777,
                )
                sim_pl = simulate_tower_clutter_cpi(
                    st["site"],
                    el_deg=st["el_deg"],
                    cfg=cfg_pl,
                    targets=moving_tgts,
                    seed=cpi_seed,
                    doppler_window=doppler_win,
                )
                if platform_state.get("active"):
                    sim_pl, _ = apply_moving_platform_to_cpi(
                        sim_pl,
                        platform_state,
                        imu_mocomp_en=imu_mocomp_en,
                        mocomp_mode=mocomp_mode,
                        enable_pre_fft_mti=False,
                        doppler_window=doppler_win,
                        seed=cpi_seed + 131,
                    )

            if self.mock:
                res_pl = run_rdm_pipeline_fixed(
                    sim_pl.iq_i_pulse_major,
                    sim_pl.iq_q_pulse_major,
                    win_range_en=False,
                    win_doppler_en=True,
                    alpha_q8=alpha_q8,
                    nms_en=nms_en,
                    mti_en=st["pl_mti"],
                    cfar_mode=hw_cfar_mode,
                )
                rdm_pl = res_pl.rdm_power.astype(np.uint32)
                pl_dets = [d for d in res_pl.detections if d["cut_power"] >= min_pow]
            else:
                mb_prev = self.client.read_radar_tracks(strict=True)
                rx = self.client.dma_stream(sim_pl.iq_packed_u32_pulse_major, 256 * 64)
                rdm_pl = np.asarray(rx, dtype=np.uint32).reshape((256, 64))
                mb = mb_prev
                for _ in range(40):
                    time.sleep(0.003)
                    mb = self.client.read_radar_tracks(strict=True)
                    if mb.cpi_count != mb_prev.cpi_count:
                        break
                try:
                    imm_mb = self.client.read_radar_imm(strict=True)
                except Exception:
                    imm_mb = None
                pl_dets = [
                    d
                    for d in ca_cfar_2d_int(rdm_pl, alpha_q8=alpha_q8, nms_en=nms_en, cfar_mode=hw_cfar_mode)
                    if d["cut_power"] >= min_pow
                ]

            cm_score, cm_dets, _ = self.clutter_map.step(
                rdm_pl, threshold=cmap_thresh, min_power=float(max(min_pow, 4)), nms_en=nms_en,
            )
            if use_clutter_map_cfar:
                pl_dets = cm_dets

            # Apply DC-Centered Zoner gating (suppresses hits inside |v_r| <= zoner_half_mps)
            v_ua_disp = float(cfg_hi.v_ua_mps)
            if zoner_half_mps > 0.0:
                kept_dets = []
                for d in pl_dets:
                    vd = -(d["doppler_bin"] if d["doppler_bin"] < 32 else d["doppler_bin"] - 64) * (2.0 * v_ua_disp / 64.0)
                    if abs(vd) <= zoner_half_mps:
                        zoner_suppressed += 1
                    else:
                        kept_dets.append(d)
                pl_dets = kept_dets

            if self.mock:
                _, raw_mb = self.mock_tracker.step(self.cpi_seq, pl_dets, self.dt_s)
                _, raw_imm = self.mock_tracker.export_imm_mailbox()
                self.client.set_mock_track_mailbox(raw_mb)
                self.client.set_mock_imm_mailbox(raw_imm)
                mb = self.client.read_radar_tracks(strict=True)
                imm_mb = self.client.read_radar_imm(strict=True)

            r_axis_km = sim_hi.range_axis_m / 1000.0
            r_start_km, r_end_km = float(r_axis_km[0]), float(r_axis_km[-1])
            v_pl_axis_mps = sim_pl.vel_axis_mps

            if m_hi == 64:
                # Display exact live 256x64 PL RDM directly
                p_ord = np.fft.fftshift(rdm_pl.astype(np.float64), axes=1)[:, ::-1]
                p_pos = p_ord[p_ord > 0.0]
                noise_lin = float(np.median(p_pos)) if p_pos.size > 0 else 1.0
                rdm_db = 10.0 * np.log10(np.maximum(p_ord, noise_lin * 1e-4) / max(noise_lin, 1.0))
                v_axis_mps = sim_pl.vel_axis_mps
                disp_m = 64
            elif m_hi == 2048:
                # Full 256x2048 physics & coherent gain computed above; peak-hold 2:1 along Doppler for snappy browser draw
                rdm_db = sim_hi.rdm_power_db_rel_noise.reshape(256, 1024, 2).max(axis=2)
                v_axis_mps = sim_hi.vel_axis_mps.reshape(1024, 2).mean(axis=1)
                disp_m = 1024
            else:
                # Display full high-resolution 256 x M (512 or 1024 slow-time) RDM
                rdm_db = sim_hi.rdm_power_db_rel_noise.copy()
                v_axis_mps = sim_hi.vel_axis_mps
                disp_m = m_hi

            dv_mps = 2.0 * v_ua_disp / float(m_hi)
            # Optional DC-Centered Zoner Blank mode: smooth -45 dB notch across |v_r| <= zoner_half_mps
            if zoner_mode == "blank" and zoner_half_mps > 0.0:
                abs_v = np.abs(v_axis_mps)
                edge_w = max(1.5 * (2.0 * v_ua_disp / float(disp_m)), 0.4)
                taper = np.clip((abs_v - zoner_half_mps) / edge_w, 0.0, 1.0)
                taper = 0.5 * (1.0 - np.cos(np.pi * taper))
                rdm_db = rdm_db - 45.0 * (1.0 - taper)[None, :]

            # Compute noise-floor-anchored dynamic range from exoclutter cells so DC blanking keeps crisp floor
            exo_mask = (np.abs(v_axis_mps) > zoner_half_mps) if zoner_mode == "blank" else np.ones_like(v_axis_mps, dtype=bool)
            ref_cells = rdm_db[:, exo_mask] if np.any(exo_mask) else rdm_db
            zmin_db = round(float(np.percentile(ref_cells, 10)) - 3.0, 1)
            zmax_db = round(max(float(np.percentile(ref_cells, 99.9)), 22.0), 1)

            det_v = [
                -(d["doppler_bin"] if d["doppler_bin"] < 32 else d["doppler_bin"] - 64) * (2.0 * v_ua_disp / 64.0)
                for d in pl_dets
            ]
            det_r_km = [float(sim_pl.range_axis_m[d["range_bin"]]) / 1000.0 for d in pl_dets]
            det_pow_list = [float(d.get("cut_power", 1.0)) for d in pl_dets]
            truth_disp = acs

        # Live M-of-N Multi-PRF Range/Doppler Disambiguation + Unwrapped 0-200 km Tracker + Blind-Zone Map
        mofn_resolved_out: list[dict[str, Any]] = []
        mofn_tracks_out: list[dict[str, Any]] = []
        blind_zone_payload: dict[str, Any] | None = None
        if prf_cycle_active:
            dv_pl_mps = 2.0 * v_ua_disp / 64.0
            raw_resolved = self.disambiguator.push_dwell(
                seq=self.cpi_seq,
                t_s=t_cur,
                prf_khz=prf_khz_disp,
                r_ua_m=dwell_cfg_ref.r_ua_m,
                v_ua_mps=v_ua_disp,
                range_bin_m=dwell_cfg_ref.range_bin_m,
                dv_mps=dv_pl_mps,
                det_r_m=[r * 1000.0 for r in det_r_km],
                det_v_mps=det_v,
                det_pow=det_pow_list,
            )
            tracker_meas_in: list[dict[str, Any]] = []
            for res_t in raw_resolved:
                # Match against truth strictly for diagnostic error readout & monopulse angle binding
                best_ac = None
                best_metric = 1e9
                for ac in truth_disp:
                    er = abs(res_t["range_m"] - ac["range_m"])
                    ev = abs(res_t["vel_mps"] - ac["vel_mps"])
                    if er < 800.0 and ev < 25.0:
                        m_cost = er / 100.0 + ev / 3.0
                        if m_cost < best_metric:
                            best_metric = m_cost
                            best_ac = ac
                az_proj = best_ac["az_rad"] if best_ac is not None else 0.0
                r_km_res = res_t["range_m"] / 1000.0
                mofn_resolved_out.append({
                    "id": int(res_t["id"]),
                    "votes": int(res_t["votes"]),
                    "n_window": int(res_t["n_window"]),
                    "n_schedule": int(res_t["n_schedule"]),
                    "range_km": round(r_km_res, 3),
                    "vel_mps": round(float(res_t["vel_mps"]), 2),
                    "rms_r_m": float(res_t["rms_r_m"]),
                    "rms_v_mps": float(res_t["rms_v_mps"]),
                    "voting_prfs_khz": res_t["voting_prfs_khz"],
                    "x_km": round(r_km_res * math.sin(az_proj), 3),
                    "y_km": round(r_km_res * math.cos(az_proj), 3),
                    "matched": best_ac["name"] if best_ac is not None else "Ghost / Clutter",
                    "r_err_m": round(res_t["range_m"] - best_ac["range_m"], 1) if best_ac is not None else None,
                    "v_err_mps": round(res_t["vel_mps"] - best_ac["vel_mps"], 2) if best_ac is not None else None,
                })
                tm_item: dict[str, Any] = {
                    "range_m": float(res_t["range_m"]),
                    "vel_mps": float(res_t["vel_mps"]),
                    "rms_r_m": float(res_t["rms_r_m"]),
                    "rms_v_mps": float(res_t["rms_v_mps"]),
                    "votes": int(res_t["votes"]),
                    "n_schedule": int(res_t["n_schedule"]),
                    "voting_prfs_khz": list(res_t["voting_prfs_khz"]),
                }
                if best_ac is not None:
                    tm_item["az_meas_deg"] = float(best_ac["az_meas_deg"])
                    tm_item["el_meas_deg"] = float(best_ac["el_hor_meas_deg"])
                    tm_item["sigma_az_deg"] = float(best_ac["sigma_az_deg"])
                    tm_item["sigma_el_deg"] = float(best_ac["sigma_el_deg"])
                tracker_meas_in.append(tm_item)

            # Feed M-of-N (R_true, v_true) directly into the unwrapped 0-200 km Kalman tracker
            u_tracks = self.mofn_tracker.step(self.dt_s, tracker_meas_in)
            active_u_ids: set[int] = set()
            for utr in u_tracks:
                active_u_ids.add(utr.track_id)
                best_ac = None
                best_m = 1e9
                for ac in truth_disp:
                    er = abs(utr.r_m - ac["range_m"])
                    ev = abs(utr.v_mps - ac["vel_mps"])
                    if er < 1500.0 and ev < 35.0:
                        mc = er / 150.0 + ev / 4.0
                        if mc < best_m:
                            best_m = mc
                            best_ac = ac
                r_km_u = utr.r_m / 1000.0
                az_rad_u = math.radians(utr.az_deg) if utr.has_angle else (best_ac["az_rad"] if best_ac else 0.0)
                el_rad_u = math.radians(utr.el_deg) if utr.has_angle else math.radians(float(st["el_deg"]))
                r_horiz_u = utr.r_m * math.cos(el_rad_u)
                x_u_m = r_horiz_u * math.sin(az_rad_u)
                y_u_m = r_horiz_u * math.cos(az_rad_u)
                dz_u_m = utr.r_m * math.sin(el_rad_u)
                if best_ac is not None:
                    r_err_u = round(utr.r_m - float(best_ac["range_m"]), 1)
                    v_err_u = round(utr.v_mps - float(best_ac["vel_mps"]), 2)
                    e3d_u = math.sqrt(
                        (x_u_m - float(best_ac["x_m"])) ** 2
                        + (y_u_m - float(best_ac["y_m"])) ** 2
                        + (dz_u_m - float(best_ac["dz_eff_m"])) ** 2
                    )
                    q3d = self.mofn_err3d_hist.setdefault(utr.track_id, deque(maxlen=40))
                    q3d.append(e3d_u * e3d_u)
                    rmse_3d_u = round(math.sqrt(sum(q3d) / len(q3d)), 1)
                    err_3d_u_out = round(e3d_u, 1)
                else:
                    r_err_u, v_err_u, err_3d_u_out, rmse_3d_u = None, None, None, None

                status_u = "COASTING" if (utr.confirmed and utr.missed > 0) else ("CONFIRMED" if utr.confirmed else "TENTATIVE")
                mofn_tracks_out.append({
                    "id": int(utr.track_id),
                    "status": status_u,
                    "confirmed": bool(utr.confirmed),
                    "age": int(utr.age),
                    "hits": int(utr.hits),
                    "missed": int(utr.missed),
                    "votes": int(utr.last_votes),
                    "n_schedule": int(utr.n_schedule or len(self.disambiguator.prfs_khz)),
                    "range_km": round(r_km_u, 3),
                    "vel_mps": round(float(utr.v_mps), 2),
                    "az_est_deg": round(float(utr.az_deg), 2) if utr.has_angle else None,
                    "el_est_deg": round(float(utr.el_deg), 2) if utr.has_angle else None,
                    "x_km": round(x_u_m / 1000.0, 3),
                    "y_km": round(y_u_m / 1000.0, 3),
                    "matched": best_ac["name"] if best_ac is not None else "Ghost / Clutter",
                    "r_err_m": r_err_u,
                    "v_err_mps": v_err_u,
                    "err_3d_m": err_3d_u_out,
                    "rmse_3d_m": rmse_3d_u,
                    "voting_prfs_khz": list(utr.voting_prfs_khz or []),
                })
            for stale_u in [k for k in self.mofn_err3d_hist if k not in active_u_ids]:
                del self.mofn_err3d_hist[stale_u]

            self.hist_mofn_tracks.append({
                "t": round(t_cur, 2),
                "tracks": [
                    {
                        "id": u["id"],
                        "confirmed": u["confirmed"],
                        "r_km": u["range_km"],
                        "v_mps": u["vel_mps"],
                        "az_est_deg": u["az_est_deg"],
                        "el_est_deg": u["el_est_deg"],
                        "x_km": u["x_km"],
                        "y_km": u["y_km"],
                        "matched": u["matched"] != "Ghost / Clutter",
                    }
                    for u in mofn_tracks_out
                ],
            })

            self.hist_mofn.append({
                "t": round(t_cur, 2),
                "targets": [
                    {
                        "r_km": m["range_km"],
                        "v_mps": m["vel_mps"],
                        "x_km": m["x_km"],
                        "y_km": m["y_km"],
                        "votes": m["votes"],
                        "matched": m["matched"] != "Ghost / Clutter",
                    }
                    for m in mofn_resolved_out
                ],
            })

            # Cached Blind-Zone / Eclipsing Map (Range vs. Velocity visibility count 0..N)
            bz_key = (
                tuple(self.disambiguator.prfs_khz),
                int(self.disambiguator.m_required),
                round(float(st["tau_tx_us"]), 3),
                round(float(guard_us), 3),
                round(float(st["fc_ghz"]), 3),
                round(float(zoner_half_mps), 3),
                bool(st["pl_mti"]),
            )
            if self._blind_zone_cache_key != bz_key or self._blind_zone_cache_payload is None:
                bz_raw = compute_blind_zone_map(
                    prfs_khz=list(self.disambiguator.prfs_khz),
                    m_required=int(self.disambiguator.m_required),
                    tau_tx_us=float(st["tau_tx_us"]),
                    guard_us=float(guard_us),
                    fc_ghz=float(st["fc_ghz"]),
                    zoner_half_mps=float(zoner_half_mps),
                    pl_mti=bool(st["pl_mti"]),
                )
                vis_u8 = bz_raw["vis_grid"]
                self._blind_zone_cache_key = bz_key
                self._blind_zone_cache_payload = {
                    "cache_sig": f"{prf_cycle_mode}|{self.disambiguator.m_required}|{st['tau_tx_us']}|{guard_us}|{st['fc_ghz']}|{round(zoner_half_mps,2)}|{int(bool(st['pl_mti']))}",
                    "n_prfs": int(bz_raw["n_prfs"]),
                    "m_required": int(bz_raw["m_required"]),
                    "r_blind_km": float(bz_raw["r_blind_km"]),
                    "n_r": int(vis_u8.shape[0]),
                    "n_v": int(vis_u8.shape[1]),
                    "r_km": bz_raw["r_km"],
                    "v_mps": bz_raw["v_mps"],
                    "z_u8_b64": base64.b64encode(vis_u8.tobytes()).decode("ascii"),
                    "pct_ge_m": float(bz_raw["pct_ge_m"]),
                    "pct_zero": float(bz_raw["pct_zero"]),
                    "mean_vis": float(bz_raw["mean_vis"]),
                }
            blind_zone_payload = self._blind_zone_cache_payload

        # Always keep 8-CPI rolling ring buffer warm for instant tbd_2p1d_0 overlay switching!
        self.tbd_ring.append(rdm_to_tbd_q10_64x64(rdm_pl))
        overlay_mode = st.get("overlay", "none")
        tbd_payload: dict[str, Any] = {
            "active": overlay_mode == "tbd_2p1d",
            "frames_buffered": len(self.tbd_ring),
            "ready": False,
            "peaks_v": [],
            "peaks_r_km": [],
            "peaks_logit": [],
            "max_logit": None,
        }
        cmap_payload: dict[str, Any] = {
            "active": overlay_mode == "clutter_map",
            "updates": self.clutter_map.updates,
            "ready": False,
        }

        if overlay_mode == "tbd_2p1d" and len(self.tbd_ring) == 8:
            from numpy.lib.stride_tricks import sliding_window_view

            y_q10 = run_c99_tbd_2p1d_infer(np.stack(self.tbd_ring, axis=0))
            y_logit = y_q10.astype(np.float64) / 1024.0
            y_disp = y_logit[:, ::-1]
            r_tbd_km = r_axis_km.reshape(64, 4).mean(axis=1)
            v_tbd_mps = v_pl_axis_mps if is_echo else sim_pl.vel_axis_mps
            y_pad = np.pad(y_disp, ((1, 1), (0, 0)), mode="edge")
            y_pad = np.pad(y_pad, ((0, 0), (1, 1)), mode="wrap")
            win3 = sliding_window_view(y_pad, (3, 3))
            pk_mask = (y_disp >= np.max(win3, axis=(2, 3))) & (y_disp > tbd_logit_thresh)
            prs, pds = np.where(pk_mask)
            order = np.argsort(y_disp[prs, pds])[::-1][:10]
            pk_v = [round(float(v_tbd_mps[pds[idx]]), 2) for idx in order]
            pk_r = [round(float(r_tbd_km[prs[idx]]), 3) for idx in order]
            pk_l = [round(float(y_disp[prs[idx], pds[idx]]), 2) for idx in order]
            zmin_t = round(float(np.percentile(y_disp, 15)) - 0.5, 2)
            zmax_t = round(max(float(np.max(y_disp)), 2.5), 2)
            tbd_i16 = np.clip(np.round(y_disp * 100.0), -32000, 32000).astype("<i2")
            tbd_payload.update({
                "ready": True,
                "n_range": 64,
                "m_doppler": 64,
                "r_km": np.round(r_tbd_km, 3).tolist(),
                "v_mps": np.round(v_tbd_mps, 2).tolist(),
                "zmin": zmin_t,
                "zmax": zmax_t,
                "z_i16_b64": base64.b64encode(tbd_i16.tobytes()).decode("ascii"),
                "peaks_v": pk_v,
                "peaks_r_km": pk_r,
                "peaks_logit": pk_l,
                "max_logit": round(float(np.max(y_disp)), 2),
            })

        if overlay_mode == "clutter_map" and self.clutter_map.updates >= 2:
            cm_ord = np.fft.fftshift(cm_score, axes=1)[:, ::-1]
            cm_db = 10.0 * np.log10(np.maximum(cm_ord, 0.1))
            cm_i16 = np.clip(np.round(cm_db * 10.0), -32000, 32000).astype("<i2")
            cmap_payload.update({
                "ready": True,
                "n_range": 256,
                "m_doppler": 64,
                "r_km": np.round(r_axis_km, 3).tolist(),
                "v_mps": np.round(v_pl_axis_mps, 2).tolist(),
                "zmin": -3.0,
                "zmax": round(max(float(np.percentile(cm_db, 99.9)), 14.0), 1),
                "z_i16_b64": base64.b64encode(cm_i16.tobytes()).decode("ascii"),
                "det_count": len(cm_dets),
            })

        # Map live Cortex-R5F tracks onto the displayed monostatic range/velocity frame & unwrap matched long-range tracks
        imm_map = imm_mb.by_track_id if imm_mb is not None else {}
        v_ua_r5f = max(abs(self.physics.doppler_bin_to_vel_mps(32, 64)), 1.0)
        r_ua_km = dwell_cfg_ref.r_ua_m / 1000.0
        assoc_dr_m = max(180.0, 1.8 * dwell_cfg_ref.range_bin_m)
        assoc_dv_mps = max(18.0, 2.5 * (2.0 * v_ua_disp / 64.0))
        tracks_out: list[dict[str, Any]] = []
        active_track_ids: set[int] = set()
        for trk in mb.active_tracks:
            tid = int(trk.track_id)
            active_track_ids.add(tid)
            isl = imm_map.get(trk.track_id)
            if is_echo:
                r_km_est = trk.range_m / 1000.0
                v_est = trk.vel_mps
                imm_r_km = (isl.imm_range_m / 1000.0) if isl else None
                imm_v = isl.imm_vel_mps if isl else None
            else:
                frac_r = trk.range_m / max(self.physics.r_unamb_m, 1.0)
                r_km_est = r_start_km + frac_r * (r_end_km - r_start_km)
                v_est = trk.vel_mps * (v_ua_disp / v_ua_r5f)
                if isl is not None:
                    frac_ir = isl.imm_range_m / max(self.physics.r_unamb_m, 1.0)
                    imm_r_km = r_start_km + frac_ir * (r_end_km - r_start_km)
                    imm_v = isl.imm_vel_mps * (v_ua_disp / v_ua_r5f)
                else:
                    imm_r_km, imm_v = None, None

            # Associate folded R5F track against each aircraft's folded (r_fold, v_fold)
            best_ac = None
            best_cost = 1e9
            for ac in truth_disp:
                dr_m = abs(r_km_est * 1000.0 - ac["r_fold_m"])
                dv_e = abs(v_est - ac["v_fold_mps"])
                if dr_m < assoc_dr_m and dv_e < assoc_dv_mps:
                    c = (dr_m / max(40.0, dwell_cfg_ref.range_bin_m)) ** 2 + (dv_e / 6.0) ** 2
                    if c < best_cost:
                        best_cost = c
                        best_ac = ac

            if best_ac is not None:
                trip_offset_km = (best_ac["trip_num"] - 1) * r_ua_km
                true_r_km = trip_offset_km + r_km_est
                true_imm_r_km = (trip_offset_km + imm_r_km) if imm_r_km is not None else None
                r_err_m = round(true_r_km * 1000.0 - best_ac["range_m"], 1)
                trip_num = int(best_ac["trip_num"])
                rcs_dbsm = float(best_ac["rcs_dbsm"])

                # Per-track monopulse Az/El Kalman filter driven strictly by noisy monopulse measurements
                z_az = float(best_ac["az_meas_deg"])
                z_el = float(best_ac["el_hor_meas_deg"])
                sig_az = float(best_ac["sigma_az_deg"])
                sig_el = float(best_ac["sigma_el_deg"])
                mp = self.monopulse_trackers.get(tid)
                if mp is None or mp["ac_idx"] != best_ac["idx"]:
                    mp = {
                        "ac_idx": best_ac["idx"],
                        "az": {"ang": z_az, "rate": 0.0, "p00": max(sig_az ** 2, 0.01), "p01": 0.0, "p10": 0.0, "p11": 0.25},
                        "el": {"ang": z_el, "rate": 0.0, "p00": max(sig_el ** 2, 0.01), "p01": 0.0, "p10": 0.0, "p11": 0.10},
                        "err3d_sq": deque(maxlen=40),
                    }
                    self.monopulse_trackers[tid] = mp
                    az_est_deg = z_az
                    el_est_deg = z_el
                else:
                    az_est_deg = _kalman_1d_angle_update(mp["az"], z_az, sig_az, self.dt_s, q_acc=0.05)
                    el_est_deg = _kalman_1d_angle_update(mp["el"], z_el, sig_el, self.dt_s, q_acc=0.02)

                r_est_m = true_r_km * 1000.0
                az_rad_est = math.radians(az_est_deg)
                el_rad_est = math.radians(el_est_deg)
                r_horiz_est_m = r_est_m * math.cos(el_rad_est)
                x_est_m = r_horiz_est_m * math.sin(az_rad_est)
                y_est_m = r_horiz_est_m * math.cos(az_rad_est)
                dz_est_m = r_est_m * math.sin(el_rad_est)
                err_3d_m = math.sqrt(
                    (x_est_m - float(best_ac["x_m"])) ** 2
                    + (y_est_m - float(best_ac["y_m"])) ** 2
                    + (dz_est_m - float(best_ac["dz_eff_m"])) ** 2
                )
                mp["err3d_sq"].append(err_3d_m * err_3d_m)
                rmse_3d_m = round(math.sqrt(sum(mp["err3d_sq"]) / len(mp["err3d_sq"])), 1)
                err_3d_out = round(err_3d_m, 1)
                az_err_deg = round(az_est_deg - float(best_ac["az_deg"]), 3)
                el_err_deg = round(el_est_deg - float(best_ac["el_hor_deg"]), 3)
                x_est_km = x_est_m / 1000.0
                y_est_km = y_est_m / 1000.0
            else:
                true_r_km = r_km_est
                true_imm_r_km = imm_r_km
                r_err_m = None
                trip_num = 1
                rcs_dbsm = None
                az_est_deg = 0.0
                el_est_deg = float(st["el_deg"])
                az_err_deg = None
                el_err_deg = None
                err_3d_out = None
                rmse_3d_m = None
                x_est_km = 0.0
                y_est_km = true_r_km

            tracks_out.append({
                "id": tid,
                "status": trk.status_name,
                "status_code": int(trk.status),
                "range_km": round(r_km_est, 3),
                "true_range_km": round(true_r_km, 3),
                "trip_num": trip_num,
                "rcs_dbsm": rcs_dbsm,
                "vel_mps": round(v_est, 2),
                "az_est_deg": round(az_est_deg, 2),
                "el_est_deg": round(el_est_deg, 2),
                "el_bore_est_deg": round(el_est_deg - mech_tilt_deg, 2),
                "az_err_deg": az_err_deg,
                "el_err_deg": el_err_deg,
                "err_3d_m": err_3d_out,
                "rmse_3d_m": rmse_3d_m,
                "x_km": round(x_est_km, 3),
                "y_km": round(y_est_km, 3),
                "imm_range_km": round(true_imm_r_km, 3) if true_imm_r_km is not None else None,
                "imm_vel_mps": round(imm_v, 2) if imm_v is not None else None,
                "imm_accel": round(isl.imm_accel_mps2, 2) if isl is not None else None,
                "imm_p_ca": round(isl.imm_p_ca, 3) if isl is not None else None,
                "kv": round(trk.k_gain_v, 2),
                "matched": best_ac["name"] if best_ac is not None else "Clutter/Confuser",
                "r_err_m": r_err_m,
            })

        # Prune monopulse angle filter state for deleted tracks
        for stale_tid in [k for k in self.monopulse_trackers if k not in active_track_ids]:
            del self.monopulse_trackers[stale_tid]

        # Append rolling 5D radar measurable histories (Range, Range-Rate, Az, El, SNR)
        for i in range(min(2, len(truth_disp))):
            ac = truth_disp[i]
            self.hist_truth[i].append({
                "t": round(t_cur, 2),
                "x_km": round(ac["x_m"] / 1000.0, 3),
                "y_km": round(ac["y_m"] / 1000.0, 3),
                "r_km": round(ac["range_m"] / 1000.0, 3),
                "v_mps": round(ac["vel_mps"], 2),
                "az_deg": round(float(ac["az_deg"]), 3),
                "el_hor_deg": round(float(ac["el_hor_deg"]), 3),
                "el_bore_deg": round(float(ac["el_bore_deg"]), 3),
                "alt_km": round(float(ac.get("z_msl_m", 0.0)) / 1000.0, 2),
                "scan_angle_deg": round(float(ac.get("scan_angle_deg", 0.0)), 2),
                "scan_loss_db": round(float(ac.get("scan_loss_db", 0.0)), 2),
                "snr_bore_db": round(float(ac.get("snr_bore_db", ac["snr_db"])), 2),
                "snr_db": round(float(ac["snr_db"]), 2),
            })
            eclipsed_i = bool(ac["r_fold_m"] < dwell_cfg_ref.r_start_m or ac["r_fold_m"] > dwell_cfg_ref.r_end_m)
            if (not eclipsed_i) and float(ac["snr_db"]) >= 7.0:
                self.hist_meas[i].append({
                    "t": round(t_cur, 2),
                    "az_deg": round(float(ac["az_meas_deg"]), 3),
                    "el_hor_deg": round(float(ac["el_hor_meas_deg"]), 3),
                    "el_bore_deg": round(float(ac["el_bore_meas_deg"]), 3),
                    "snr_db": round(float(ac["snr_meas_db"]), 2),
                })
        self.hist_tracks.append({
            "t": round(t_cur, 2),
            "tracks": [
                {
                    "id": tr["id"],
                    "status_code": tr["status_code"],
                    "x_km": tr["x_km"],
                    "y_km": tr["y_km"],
                    "r_km": tr["true_range_km"],
                    "v_mps": tr["vel_mps"],
                    "az_est_deg": tr["az_est_deg"],
                    "el_est_deg": tr["el_est_deg"],
                    "err_3d_m": tr["err_3d_m"],
                    "imm_r_km": tr["imm_range_km"],
                    "imm_v_mps": tr["imm_vel_mps"],
                    "matched": tr["matched"] != "Clutter/Confuser",
                }
                for tr in tracks_out
            ],
        })
        self.hist_cfar_r.append({
            "t": round(t_cur, 2),
            "r_km": [round(r, 3) for r in det_r_km[:64]],
        })
        self.hist_tbd_r.append({
            "t": round(t_cur, 2),
            "r_km": tbd_payload["peaks_r_km"][:10] if tbd_payload["ready"] else [],
        })

        # Pack RDM as compact Uint8 (256-level quantized over [zmin, zmax])
        zmax_db = round(max(float(zmax_db), float(zmin_db) + 6.0), 1)
        z_span = max(float(zmax_db - zmin_db), 1e-3)
        rdm_u8 = np.clip(np.round(((rdm_db - zmin_db) / z_span) * 255.0), 0, 255).astype(np.uint8)
        rdm_u8_b64 = base64.b64encode(rdm_u8.tobytes()).decode("ascii")

        frame_ms = (time.perf_counter() - t0) * 1000.0
        knet_us = (mb.knet_step_ticks / 100.0) if mb.knet_step_ticks > 0 else float(mb.knet_step_us)
        site_spec = SITE_SPECS.get(st["site"])
        site_geo = None
        if site_spec is not None:
            hor_az = list(range(-35, 36, 1))
            hor_el: list[float] = []
            try:
                prof_s = load_site_profile(st["site"])
                h360 = prof_s.horizon_angle_deg_360
                n_h = len(h360)
                for daz in hor_az:
                    ang_idx = int(round(((site_spec.look_az_deg + daz) % 360.0) * n_h / 360.0)) % n_h
                    hor_el.append(round(float(h360[ang_idx]), 3))
            except Exception:
                hor_el = [0.0 for _ in hor_az]
            site_geo = {
                "lat": site_spec.lat,
                "lon": site_spec.lon,
                "look_az_deg": site_spec.look_az_deg,
                "az_beamwidth_deg": site_spec.az_beamwidth_deg,
                "short_label": site_spec.short_label,
                "radar_alt_msl_m": round(radar_alt_msl_m, 1),
                "mech_tilt_deg": round(mech_tilt_deg, 2),
                "horizon_az_deg": hor_az,
                "horizon_el_deg": hor_el,
            }

        # Link Budget summary metrics including phased-array cos^1.3(theta) scan-loss roll-off from +0.2 deg mech boresight
        beam_scan_deg, beam_scan_loss_db = compute_scan_loss_db(0.0, float(st["el_deg"]) - mech_tilt_deg, ARRAY_SCAN_LOSS_EXP)
        _, scan_loss_30_db = compute_scan_loss_db(30.0, 0.0, ARRAY_SCAN_LOSS_EXP)
        _, scan_loss_45_db = compute_scan_loss_db(45.0, 0.0, ARRAY_SCAN_LOSS_EXP)
        snr_180_10_bore = compute_target_snr_db(180_000.0, 10.0, dwell_cfg_ref, lb, doppler_win, rain_atten_db_per_km)
        snr_180_10 = snr_180_10_bore + beam_scan_loss_db
        scan_range_scale = 10.0 ** (beam_scan_loss_db / 40.0)
        max_r_10 = compute_max_range_km(10.0, 13.0, dwell_cfg_ref, lb, doppler_win, rain_atten_db_per_km) * scan_range_scale
        max_r_0 = compute_max_range_km(0.0, 13.0, dwell_cfg_ref, lb, doppler_win, rain_atten_db_per_km) * scan_range_scale
        max_r_m10 = compute_max_range_km(-10.0, 13.0, dwell_cfg_ref, lb, doppler_win, rain_atten_db_per_km) * scan_range_scale
        link_budget_info = {
            "preset": str(st.get("lb_preset", "long_range_180km")),
            "pt_w": round(lb.pt_w, 2),
            "g_tx_dbi": round(lb.g_tx_dbi, 2),
            "g_rx_dbi": round(lb.g_rx_dbi, 2),
            "nf_db": round(lb.nf_db, 2),
            "loss_sys_db": round(lb.loss_sys_db, 2),
            "atm_db_per_km": round(lb.atm_loss_db_per_km, 4),
            "t_sys_k": round(lb.t_sys_k, 1),
            "rain_atten_db_per_km": round(rain_atten_db_per_km, 3),
            "link_delta_db": round(lb_delta_db, 1),
            "scan_exp": ARRAY_SCAN_LOSS_EXP,
            "beam_scan_angle_deg": round(beam_scan_deg, 2),
            "beam_scan_loss_db": round(beam_scan_loss_db, 2),
            "scan_loss_30deg_db": round(scan_loss_30_db, 2),
            "scan_loss_45deg_db": round(scan_loss_45_db, 2),
            "snr_180km_10dbsm_bore": round(snr_180_10_bore, 1),
            "snr_180km_10dbsm": round(snr_180_10, 1),
            "max_r_10dbsm_km": round(max_r_10, 1),
            "max_r_0dbsm_km": round(max_r_0, 1),
            "max_r_m10dbsm_km": round(max_r_m10, 1),
        }

        # DwellConfig timing, waveform, ambiguity & DC-centered zoner callout telemetry
        dwell_warnings: list[str] = []
        if dwell_cfg_ref.duty_cycle_pct > 50.0:
            dwell_warnings.append(f"High duty cycle ({dwell_cfg_ref.duty_cycle_pct:.1f}% > 50%)")
        if dwell_cfg_ref.rx_window_us < 4.0:
            dwell_warnings.append(f"Short RX window ({dwell_cfg_ref.rx_window_us:.1f} us)")
        if dwell_cfg_ref.fs_hz < dwell_cfg_ref.lfm_bw_hz:
            dwell_warnings.append(f"Undersampled LFM (fs {dwell_cfg_ref.fs_hz/1e6:.1f} < BW {dwell_cfg_ref.lfm_bw_hz/1e6:.1f} MHz)")
        if adc_clip_pct > 2.0:
            dwell_warnings.append(f"ADC clipping {adc_clip_pct:.1f}% (enable STC/AGC)")
        dwell_info = {
            "prf_khz": round(prf_khz_disp, 2),
            "pri_us": round(dwell_cfg_ref.pri_us, 2),
            "tau_tx_us": round(dwell_cfg_ref.tx_window_us, 2),
            "idle_switch_us": round(guard_us, 2),
            "rx_window_us": round(dwell_cfg_ref.rx_window_us, 2),
            "guard_us": round(guard_us, 2),
            "duty_cycle_pct": round(dwell_cfg_ref.duty_cycle_pct, 2),
            "lfm_bw_mhz": round(dwell_cfg_ref.lfm_bw_hz / 1e6, 2),
            "fs_mhz": round(dwell_cfg_ref.fs_hz / 1e6, 2),
            "fc_ghz": round(dwell_cfg_ref.fc_hz / 1e9, 2),
            "wavelength_m": round(dwell_cfg_ref.wavelength_m, 6),
            "coherent_m": int(coherent_m),
            "doppler_win": doppler_win,
            "cfar_alpha": round(cfar_alpha, 2),
            "cfar_min_pow": int(min_pow),
            "cfar_nms_en": bool(nms_en),
            "range_res_m": round(dwell_cfg_ref.range_res_m, 2),
            "sample_spacing_m": round(dwell_cfg_ref.sample_spacing_m, 2),
            "tbp": round(dwell_cfg_ref.tbp, 1),
            "pc_gain_db": round(10.0 * math.log10(max(dwell_cfg_ref.tbp, 1.0)), 1),
            "rx_samples": int(dwell_cfg_ref.fast_time_samples_rx),
            "oversample_ratio": round(dwell_cfg_ref.fs_hz / max(dwell_cfg_ref.lfm_bw_hz, 1.0), 2),
            "cpi_dwell_ms": round(dwell_cfg_ref.cpi_dwell_ms, 2),
            "r_blind_km": round(dwell_cfg_ref.r_blind_m / 1e3, 3),
            "r_ua_km": round(dwell_cfg_ref.r_ua_m / 1e3, 2),
            "v_ua_mps": round(dwell_cfg_ref.v_ua_mps, 1),
            "zoner_mode": zoner_mode,
            "zoner_full_khz": round(zoner_width_khz if zoner_mode != "off" else 0.0, 2),
            "zoner_half_khz": round(zoner_half_hz / 1000.0, 2),
            "zoner_full_mps": round(2.0 * zoner_half_mps, 2),
            "zoner_half_mps": round(zoner_half_mps, 2),
            "zoner_half_hz": round(zoner_half_hz, 0),
            "zoner_half_bins": int(round(zoner_half_mps / max(dv_mps, 1e-6))),
            "zoner_suppressed": int(zoner_suppressed),
            "p95_dc_cnr_db": round(p95_dc_cnr_db, 1),
            "radar_horizon_km": round(radar_horizon_km, 1),
            "n_clutter_ambiguities": int(n_clutter_amb),
            "n_target_ambiguities_180km": int(n_target_amb_180),
            "first_trip_dominance_db": first_trip_dom_db,
            "adc_clip_pct": round(adc_clip_pct, 2),
            "agc_atten_db": round(agc_atten_db, 1),
            "warnings": dwell_warnings,
        }

        return {
            "seq": self.cpi_seq,
            "cfg_rev": int(st.get("cfg_rev", 0)),
            "t_s": round(t_cur, 2),
            "frame_ms": round(frame_ms, 1),
            "mode_label": "MOCK (Bit-Exact PL + C99 R5F)" if self.mock else f"LIVE ZUBoard 1CG ({self.host}:{self.port})",
            "hw_version": f"0x{self.hw_version:08X}",
            "cfg": dict(st),
            "cfar_name": CFAR_ALL_NAMES.get(st["cfar_mode"], "CA"),
            "site_label": SITES_INFO.get(st["site"], st["site"]),
            "site_geo": site_geo,
            "platform": {
                **platform_state,
                "mocomp_mode": mocomp_mode,
                "imu_mocomp_en": bool(imu_mocomp_en),
                "mocomp_cancel_gain_db": mocomp_meta.get("mocomp_cancel_gain_db", 0.0),
                "stap_cancel_gain_db": mocomp_meta.get("stap_cancel_gain_db", 0.0),
                "measured_peak_clutter_v_mps": mocomp_meta.get("measured_peak_clutter_v_mps", 0.0),
            },
            "dwell": dwell_info,
            "link_budget": link_budget_info,
            "rdm": {
                "n_range": 256,
                "m_pulses": disp_m,
                "coherent_m": int(coherent_m),
                "prf_khz": round(prf_khz_disp, 2),
                "mod_alias_khz": round(mod_alias_khz_disp, 3),
                "dv_mps": round(dv_mps, 3),
                "r_km": np.round(r_axis_km, 3).tolist(),
                "v_mps": np.round(v_axis_mps, 2).tolist(),
                "zmin": zmin_db,
                "zmax": zmax_db,
                "z_u8_b64": rdm_u8_b64,
                "r_start_km": round(r_start_km, 3),
                "r_end_km": round(r_end_km, 3),
            },
            "cfar_dets": {
                "v_mps": [round(v, 2) for v in det_v],
                "r_km": [round(r, 3) for r in det_r_km],
                "count": len(pl_dets),
            },
            "tbd": tbd_payload,
            "cmap_view": cmap_payload,
            "truth_now": [
                {
                    "name": ac["name"],
                    "rcs_dbsm": round(float(ac["rcs_dbsm"]), 1),
                    "snr_db": round(float(ac["snr_db"]), 1),
                    "x_km": round(ac["x_m"] / 1000.0, 3),
                    "y_km": round(ac["y_m"] / 1000.0, 3),
                    "r_km": round(ac["range_m"] / 1000.0, 3),
                    "r_fold_km": round(ac["r_fold_m"] / 1000.0, 3),
                    "trip_num": int(ac["trip_num"]),
                    "eclipsed": bool(ac["r_fold_m"] < dwell_cfg_ref.r_start_m or ac["r_fold_m"] > dwell_cfg_ref.r_end_m),
                    "v_mps": round(ac["vel_mps"], 2),
                    "v_fold_mps": round(ac["v_fold_mps"], 2),
                    "az_deg": round(float(ac["az_deg"]), 3),
                    "el_hor_deg": round(float(ac["el_hor_deg"]), 3),
                    "el_bore_deg": round(float(ac["el_bore_deg"]), 3),
                    "scan_angle_deg": round(float(ac.get("scan_angle_deg", 0.0)), 2),
                    "scan_loss_db": round(float(ac.get("scan_loss_db", 0.0)), 2),
                    "snr_bore_db": round(float(ac.get("snr_bore_db", ac["snr_db"])), 1),
                    "az_meas_deg": round(float(ac["az_meas_deg"]), 3),
                    "el_hor_meas_deg": round(float(ac["el_hor_meas_deg"]), 3),
                    "alt_km": round(float(ac.get("z_msl_m", 0.0)) / 1000.0, 2),
                }
                for ac in truth_disp
            ],
            "tracks": tracks_out,
            "telemetry": {
                "cpi_count": int(mb.cpi_count),
                "det_raw": int(mb.det_raw_count),
                "det_clust": int(mb.det_clust_count),
                "num_active": int(mb.num_active),
                "num_confirmed": int(mb.num_confirmed),
                "knet_us": round(knet_us, 1),
                "imm_us": round(float(mb.imm_step_us), 2),
                "cv_us": round(float(mb.cv_step_us), 2),
                "cpi_exec_us": int(mb.cpi_exec_us),
            },
            "planned_paths": self.planned_paths,
            "hist_truth": [list(self.hist_truth[0]), list(self.hist_truth[1])],
            "hist_meas": [list(self.hist_meas[0]), list(self.hist_meas[1])],
            "hist_tracks": list(self.hist_tracks),
            "hist_cfar_r": list(self.hist_cfar_r),
            "hist_tbd_r": list(self.hist_tbd_r),
            "hist_mofn": list(self.hist_mofn),
            "hist_mofn_tracks": list(self.hist_mofn_tracks),
            "mofn": {
                "active": bool(prf_cycle_active),
                "mode": prf_cycle_mode,
                "label": PRF_SCHEDULES.get(prf_cycle_mode, PRF_SCHEDULES["off"])["label"],
                "m_required": int(self.disambiguator.m_required) if prf_cycle_active else 0,
                "n_schedule": len(self.disambiguator.prfs_khz) if prf_cycle_active else 0,
                "prfs_khz": list(self.disambiguator.prfs_khz) if prf_cycle_active else [],
                "active_slot": int(cycle_slot),
                "active_prf_khz": round(prf_khz_disp, 2),
                "dwells_buffered": len(self.disambiguator.dwells) if prf_cycle_active else 0,
                "resolved": mofn_resolved_out,
                "tracks": mofn_tracks_out,
                "blind_zone": blind_zone_payload,
            },
        }

    def _probe_hw_version(self) -> bool:
        """Re-check ZUBoard VERSION register in live mode; returns True when Stage 2 is ready."""
        if self.mock:
            return True
        try:
            ver = self.client.reg_read(REG_RADAR_VERSION)
            self.hw_version = ver
            if ver == STAGE2_VERSION:
                if self.hw_error is not None:
                    print(f"[WEB-GUI] ZUBoard recovered: VERSION=0x{ver:08X} (Stage 2 Radar online)")
                self.hw_error = None
                self._consec_errors = 0
                return True
            loaded_name = KNOWN_HW_VERSIONS.get(ver, f"0x{ver:08X}")
            self.hw_error = (
                f"Wrong ZUBoard bitstream loaded: {loaded_name} (need Stage 2 Radar 0x{STAGE2_VERSION:08X}). "
                f"Re-boot via JTAG: PROJECT=stage2_radar_ai /tools/Xilinx/Vitis/2024.2/bin/xsdb sw/boot_jtag.tcl"
            )
            return False
        except Exception as exc:
            self.hw_error = f"ZUBoard 1CG ({self.host}:{self.port}) timed out / unreachable: {exc}"
            return False

    def _finalize_burst_summary(self, st: dict[str, Any], acc: dict[str, Any]) -> dict[str, Any]:
        self.burst_run_id += 1
        n_cpis = max(len(acc["cfar_dets"]), 1)
        errs = acc["r_errs_m"]
        rmse_m = round(float(math.sqrt(sum(e * e for e in errs) / len(errs))), 1) if errs else None
        cfar_lbl = CFAR_ALL_NAMES.get(st["cfar_mode"], "CA")
        cyc_lbl = f" · Cycle:{st['prf_cycle_mode']}(M={st['mofn_m']})" if st.get("prf_cycle_mode", "off") != "off" else ""
        dut_label = (
            f"MTI:{'ON' if st['pl_mti'] else 'OFF'} · {cfar_lbl}(α={st['cfar_alpha']},NMS:{'ON' if st['cfar_nms_en'] else 'OFF'}) · "
            f"{st['doppler_win']} · STC:{'ON' if st['stc_agc'] else 'OFF'}{cyc_lbl}"
        )
        stim_label = f"{st['site']} {st['el_deg']}° · {st['scenario']} · rain:{st['rain_mode']}"
        return {
            "run_id": self.burst_run_id,
            "dut_label": dut_label,
            "stim_label": stim_label,
            "n_cpis": n_cpis,
            "avg_cfar_dets": round(sum(acc["cfar_dets"]) / n_cpis, 2),
            "avg_confirmed": round(sum(acc["confirmed"]) / n_cpis, 2),
            "avg_clutter_tracks": round(sum(acc["clutter_tracks"]) / n_cpis, 2),
            "target_rmse_m": rmse_m,
            "avg_p95_dc_db": round(sum(acc["p95_dc"]) / n_cpis, 1),
            "max_clip_pct": round(max(acc["clip_pct"]) if acc["clip_pct"] else 0.0, 2),
            "avg_frame_ms": round(sum(acc["frame_ms"]) / n_cpis, 1),
            "avg_tbd_peaks": round(sum(acc["tbd_peaks"]) / n_cpis, 2),
        }

    def _run_loop(self) -> None:
        while not self.stop_evt.is_set():
            with self.lock:
                st = dict(self.cfg_state)
                st["cfg_rev"] = self.cfg_rev
                start_rev = self.cfg_rev
                dirty = self._hw_dirty
                step_req = self._step_once_req
                reset_req = self._reset_req
                reset_aux = self._reset_aux_req
                cfg_changed = self._cfg_changed_req
                burst_step_idx = self._burst_step if self._burst_active else None
                burst_len = self._burst_len
                self._hw_dirty = False
                self._step_once_req = False
                self._reset_req = False
                self._reset_aux_req = False
                self._cfg_changed_req = False

            if reset_aux:
                self.clutter_map.reset()
                self.tbd_ring.clear()
                self.disambiguator.reset()
                self.mofn_tracker.reset()
                self.mofn_err3d_hist.clear()
                self.hist_mofn.clear()
                self.hist_mofn_tracks.clear()

            if reset_req:
                self.sim_time_s = 0.0
                self.hist_truth[0].clear()
                self.hist_truth[1].clear()
                self.hist_meas[0].clear()
                self.hist_meas[1].clear()
                self.hist_tracks.clear()
                self.hist_cfar_r.clear()
                self.hist_tbd_r.clear()
                self.hist_mofn.clear()
                self.hist_mofn_tracks.clear()
                self.monopulse_trackers.clear()
                self.mofn_tracker.reset()
                self.mofn_err3d_hist.clear()
                self.disambiguator.reset()

            if not self.mock and self.hw_error is not None:
                if self._probe_hw_version():
                    dirty = True
                else:
                    self.wake_evt.wait(timeout=2.0)
                    self.wake_evt.clear()
                    continue

            if dirty:
                try:
                    self._apply_hw_config(st, flush_tracks=reset_req)
                    self._consec_errors = 0
                except Exception as exc:
                    self._consec_errors += 1
                    print(f"[WEB-GUI WARN] HW config update failed: {exc}", file=sys.stderr)
                    if not self.mock and self._consec_errors >= 2:
                        self._probe_hw_version()

            if (
                st["paused"]
                and burst_step_idx is None
                and not step_req
                and not dirty
                and not cfg_changed
                and self.latest_payload is not None
            ):
                self.wake_evt.wait(timeout=0.15)
                self.wake_evt.clear()
                continue

            try:
                payload = self._step_cpi(st, burst_step_idx=burst_step_idx)
                self._consec_errors = 0
                payload["hw_error"] = None

                # Update deterministic Replay Burst (A/B) accumulator & finalize on final CPI
                with self.lock:
                    if burst_step_idx is not None and self._burst_active:
                        acc = self._burst_accum
                        acc["cfar_dets"].append(int(payload["cfar_dets"]["count"]))
                        acc["confirmed"].append(int(payload["telemetry"]["num_confirmed"]))
                        clut_trks = sum(1 for tr in payload["tracks"] if tr["matched"] == "Clutter/Confuser")
                        acc["clutter_tracks"].append(clut_trks)
                        for tr in payload["tracks"]:
                            if tr["r_err_m"] is not None:
                                acc["r_errs_m"].append(float(tr["r_err_m"]))
                        acc["p95_dc"].append(float(payload["dwell"]["p95_dc_cnr_db"]))
                        acc["clip_pct"].append(float(payload["dwell"]["adc_clip_pct"]))
                        acc["frame_ms"].append(float(payload["frame_ms"]))
                        acc["tbd_peaks"].append(len(payload["tbd"]["peaks_v"]) if payload["tbd"]["ready"] else 0)
                        self._burst_step += 1
                        if self._burst_step >= burst_len:
                            summary = self._finalize_burst_summary(st, acc)
                            self.burst_latest_b = summary
                            if self.burst_baseline_a is None:
                                self.burst_baseline_a = dict(summary)
                            self._burst_active = False
                            self.cfg_state["paused"] = True
                            payload["cfg"]["paused"] = True
                    payload["burst"] = {
                        "active": bool(self._burst_active),
                        "step": int(self._burst_step),
                        "len": int(self._burst_len),
                        "pinned_a": bool(self.burst_pinned_a),
                        "baseline_a": self.burst_baseline_a,
                        "latest_b": self.burst_latest_b,
                    }

                raw_json = json.dumps(payload, separators=(",", ":")).encode("utf-8")
                gz_json = gzip.compress(raw_json, compresslevel=1)
                with self.lock:
                    self.latest_payload = payload
                    self._latest_seq = int(payload["seq"])
                    self._latest_json_bytes = raw_json
                    self._latest_gzip_bytes = gz_json
                    self.hw_error = None
                    stale_rev = self.cfg_rev != start_rev
            except Exception as exc:
                self._consec_errors += 1
                stale_rev = False
                print(f"[WEB-GUI WARN] CPI step error: {exc}", file=sys.stderr)
                if not self.mock and self._consec_errors >= 2:
                    if not self._probe_hw_version():
                        print(f"[WEB-GUI ERROR] {self.hw_error}", file=sys.stderr)
                time.sleep(0.25)

            # Fast cadence during deterministic Replay Burst or immediate recalc on config change
            if not stale_rev:
                wait_s = 0.03 if self._burst_active else self.interval_s
                self.wake_evt.wait(timeout=wait_s)
            self.wake_evt.clear()

    def get_latest_frame_response(
        self,
        since_seq: int | None = None,
        accept_gzip: bool = False,
    ) -> tuple[bytes, bool]:
        """Return pre-serialized (body, is_gzipped) with fast unchanged short-circuit."""
        with self.lock:
            if self._latest_json_bytes is None or self.hw_error is not None:
                if self.latest_payload is None:
                    raw = json.dumps(
                        {
                            "ready": False,
                            "hw_version": f"0x{self.hw_version:08X}",
                            "hw_error": self.hw_error,
                        },
                        separators=(",", ":"),
                    ).encode("utf-8")
                    return raw, False
                out = dict(self.latest_payload)
                out["hw_error"] = self.hw_error
                raw = json.dumps(out, separators=(",", ":")).encode("utf-8")
                return raw, False

            if since_seq is not None and since_seq == self._latest_seq:
                raw = f'{{"unchanged":true,"seq":{self._latest_seq},"cfg_rev":{self.cfg_rev},"hw_error":null}}'.encode("utf-8")
                return raw, False

            if accept_gzip and self._latest_gzip_bytes is not None:
                return self._latest_gzip_bytes, True
            return self._latest_json_bytes, False

    def get_latest_json(self) -> bytes:
        body, _ = self.get_latest_frame_response(since_seq=None, accept_gzip=False)
        return body

    def close(self) -> None:
        self.stop_evt.set()
        self.wake_evt.set()
        self.worker.join(timeout=2.0)
        self.client.close()


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>RadarHOOTL — ZUBoard 1CG Radar Testbench</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  :root {
    --bg: #FAF9F6; --surface: #FFFFFF; --surface-alt: #F3F1EC;
    --border: #E2DFD7; --border-strong: #C9C4B8;
    --ink: #161B22; --ink-sec: #364152; --muted: #5C6778;
    --blue: #1E4D8C; --orange: #C84B28; --green: #157F5B; --gold: #C48A14; --purple: #7A4B94;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--ink); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif; font-size: 13.5px; }
  .wrap { max-width: 1780px; margin: 0 auto; padding: 0 14px 26px; }
  .hdr {
    position: sticky; top: 0; z-index: 40;
    display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: nowrap;
    background: rgba(250,249,246,0.96); backdrop-filter: blur(6px);
    border-bottom: 1px solid var(--border); padding: 8px 2px; margin-bottom: 10px;
  }
  .hdr-left { display: flex; align-items: center; gap: 7px; flex-wrap: nowrap; min-width: 0; flex: 1 1 auto; overflow: hidden; }
  .hdr h1 { margin: 0; font-size: 16.5px; font-weight: 800; color: var(--ink); letter-spacing: -0.01em; white-space: nowrap; flex-shrink: 0; }
  .hdr-actions { display: flex; align-items: center; gap: 5px; flex-wrap: nowrap; flex-shrink: 0; }
  .hdr-actions .btn { padding: 0 9px; font-size: 11.5px; }
  .badge { display: inline-block; padding: 3px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; background: rgba(21,127,91,0.12); color: var(--green); border: 1px solid rgba(21,127,91,0.35); white-space: nowrap; font-variant-numeric: tabular-nums; min-width: 0; overflow: hidden; text-overflow: ellipsis; flex: 0 1 auto; }
  .badge.blue { background: rgba(30,77,140,0.10); color: var(--blue); border-color: rgba(30,77,140,0.30); }
  .hw-banner { display: none; padding: 9px 13px; margin-bottom: 10px; border-radius: 8px; background: rgba(200,75,40,0.10); border: 1px solid rgba(200,75,40,0.45); color: #8F2B10; font-size: 12.5px; font-weight: 600; }
  .hw-banner.show { display: block; }
  .cockpit-shell { display: grid; grid-template-columns: 356px minmax(0, 1fr); gap: 12px; align-items: start; }
  .cockpit-shell.collapsed { grid-template-columns: minmax(0, 1fr); }
  .cockpit-shell.collapsed .inspector { display: none; }
  .inspector {
    position: sticky; top: 56px; max-height: calc(100vh - 66px); overflow-y: auto;
    padding-right: 2px; scrollbar-width: thin;
  }
  .stage { min-width: 0; }
  details.hootl-sec {
    background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
    margin-bottom: 8px; box-shadow: 0 1px 2px rgba(0,0,0,0.03); overflow: hidden;
  }
  details.hootl-sec > summary {
    cursor: pointer; list-style: none; user-select: none;
    display: flex; flex-direction: column; align-items: flex-start; gap: 4px;
    padding: 8px 11px; background: #F7F6F2; border-bottom: 1px solid transparent;
    font-size: 12px; font-weight: 800; color: var(--ink);
  }
  details.hootl-sec[open] > summary { border-bottom-color: var(--border); }
  details.hootl-sec > summary::-webkit-details-marker { display: none; }
  .sec-title { display: inline-flex; align-items: center; gap: 6px; letter-spacing: 0.01em; }
  .sec-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; flex-shrink: 0; }
  .sec-dot.dut { background: var(--blue); }
  .sec-dot.stim { background: var(--orange); }
  .sec-dot.disp { background: var(--green); }
  .sec-pill { font-size: 10.5px; font-weight: 600; color: var(--ink-sec); background: var(--surface); border: 1px solid var(--border-strong); border-radius: 6px; padding: 2px 7px; font-variant-numeric: tabular-nums; max-width: 100%; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .sec-body { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px 9px; align-items: end; padding: 9px 11px 11px; }
  .ctrl { display: flex; flex-direction: column; gap: 2px; min-width: 0; }
  .ctrl.span2 { grid-column: 1 / -1; }
  .ctrl label { font-size: 10.5px; font-weight: 700; letter-spacing: 0.01em; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .ctrl select, .ctrl input[type="number"], .btn {
    height: 30px; padding: 0 8px; border-radius: 6px; border: 1px solid var(--border-strong);
    background: var(--surface-alt); color: var(--ink); font-size: 11.8px; font-weight: 600; cursor: pointer;
    max-width: 100%;
  }
  .ctrl select { width: 100%; }
  .ctrl input[type="number"] { width: 100%; cursor: text; background: var(--surface); font-variant-numeric: tabular-nums; }
  .ctrl input[type="range"] { width: 100%; accent-color: var(--blue); cursor: pointer; height: 26px; margin: 0; }
  .ctrl select:focus, .ctrl input[type="number"]:focus { outline: 2px solid var(--blue); border-color: var(--blue); }
  .btn { background: var(--surface); white-space: nowrap; }
  .btn.primary { background: var(--blue); color: #FFFFFF; border-color: var(--blue); }
  .btn.accent { background: var(--green); color: #FFFFFF; border-color: var(--green); }
  .btn.warn { background: #FFF7ED; color: #9A3412; border-color: #FDBA74; }
  .btn:hover { filter: brightness(0.95); }
  .ctrl-section { grid-column: 1 / -1; font-size: 10.5px; font-weight: 800; letter-spacing: 0.02em; color: var(--blue); border-top: 1px solid var(--border); padding-top: 7px; margin-top: 2px; }
  .chk-row { grid-column: 1 / -1; display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px 8px; align-items: center; padding: 2px 0; }
  .chk-item { display: inline-flex; align-items: center; gap: 5px; font-size: 11.5px; font-weight: 600; color: var(--ink); cursor: pointer; user-select: none; }
  .chk-item input { accent-color: var(--blue); width: 13px; height: 13px; cursor: pointer; }
  details.lb-panel {
    grid-column: 1 / -1; width: 100%; border: 1px solid #D3DFEE; border-radius: 8px; background: #F9FBFE;
    padding: 6px 9px; margin-top: 2px;
  }
  details.lb-panel > summary {
    cursor: pointer; font-size: 11px; font-weight: 800; color: var(--blue);
    display: flex; flex-direction: column; align-items: flex-start; gap: 4px;
    list-style: none; user-select: none;
  }
  details.lb-panel > summary::-webkit-details-marker { display: none; }
  .lb-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; align-items: end; padding: 8px 0 4px; border-top: 1px solid var(--border); margin-top: 5px; }
  .lb-summary-pill { font-size: 10.5px; font-weight: 700; color: var(--ink); background: #EAF1FB; border: 1px solid #C6D8F0; border-radius: 6px; padding: 2px 7px; font-variant-numeric: tabular-nums; line-height: 1.35; }
  .dwell-strip {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 6px 12px; align-items: baseline;
    background: #F4F7FC; border: 1px solid #D3DFEE; border-radius: 9px;
    padding: 7px 12px; margin-bottom: 8px; font-size: 11.8px; font-variant-numeric: tabular-nums;
  }
  .dwell-chip { display: flex; flex-direction: column; gap: 1px; min-width: 0; }
  .dwell-chip .dk { font-size: 10px; font-weight: 700; color: var(--muted); }
  .dwell-chip .dv { font-weight: 800; color: var(--ink); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .dwell-warn { grid-column: 1 / -1; background: #FEF2F2; color: #991B1B; border: 1px solid #FCA5A5; border-radius: 6px; padding: 3px 8px; font-size: 11.5px; font-weight: 700; display: none; }
  .dwell-warn.show { display: block; }
  .kpi-strip { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 8px; margin-bottom: 9px; }
  .kpi { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 7px 10px; min-width: 0; }
  .kpi .k { font-size: 10px; font-weight: 700; color: var(--muted); letter-spacing: 0.01em; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .kpi .v { font-size: 14.5px; font-weight: 800; color: var(--ink); margin-top: 2px; font-variant-numeric: tabular-nums; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 9px 11px; margin-bottom: 10px; }
  .card-hdr { display: flex; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 6px; flex-wrap: wrap; }
  .card-hdr h3 { margin: 0; font-size: 13px; font-weight: 800; color: var(--ink); }
  .rdm-grid { display: grid; grid-template-columns: 1fr; gap: 10px; margin-bottom: 10px; }
  .rdm-grid.split { grid-template-columns: 1.25fr 1fr; }
  .rdm-grid .card { margin-bottom: 0; }
  .rdm-box { width: 100%; height: 480px; }
  .cuts-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .cut-box { width: 100%; height: 285px; }
  .traj-grid { display: grid; grid-template-columns: 1.1fr 1fr; gap: 10px; }
  .traj-box { width: 100%; height: 430px; }
  .meas5d-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
  .meas-box { width: 100%; height: 295px; }
  .meas5d-grid > #plotMeasSnr { grid-column: 1 / -1; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }
  th, td { padding: 5px 7px; border-bottom: 1px solid var(--border); text-align: left; }
  th { font-size: 10.8px; font-weight: 700; color: var(--muted); background: var(--surface-alt); }
  td.num, th.num { text-align: right; }
  .delta-good { color: var(--green); font-weight: 700; }
  .delta-bad { color: var(--orange); font-weight: 700; }
  .prf-slots { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-bottom: 8px; }
  .prf-chip { padding: 3px 9px; border-radius: 999px; font-size: 11px; font-weight: 700; background: var(--surface-alt); border: 1px solid var(--border-strong); color: var(--ink-sec); font-variant-numeric: tabular-nums; }
  .prf-chip.active { background: var(--blue); border-color: var(--blue); color: #FFFFFF; box-shadow: 0 0 0 2px rgba(30,77,140,0.22); }
  .mofn-split { display: grid; grid-template-columns: 1.2fr 1fr; gap: 10px; align-items: start; }
  .bz-box { width: 100%; height: 310px; }
  @media (max-width: 1180px) {
    .cockpit-shell { grid-template-columns: minmax(0, 1fr); }
    .inspector { position: static; max-height: none; }
    .kpi-strip { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  }
  @media (max-width: 860px) {
    .hdr { flex-wrap: wrap; }
  }
  @media (max-width: 960px) { .rdm-grid.split, .traj-grid, .cuts-grid, .meas5d-grid, .mofn-split { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="wrap">
  <div class="hdr">
    <div class="hdr-left">
      <button id="btnToggleSidebar" class="btn" title="Toggle Inspector Sidebar (hotkey: [)">&#9776; Controls</button>
      <h1>RadarHOOTL</h1>
      <span id="badgeMode" class="badge">Connecting...</span>
      <span id="badgeGrid" class="badge blue">256&times;2048 &middot; PRF 30.0 kHz</span>
    </div>
    <div class="hdr-actions">
      <button id="btnPause" class="btn primary" title="Pause or Resume live CPIs (hotkey: Space)">Pause</button>
      <button id="btnStep" class="btn" title="Step 1 CPI (hotkey: .)">Step</button>
      <button id="btnReset" class="btn" title="Reset Flight (hotkey: R)">Reset</button>
      <button id="btnReplayBurst" class="btn accent" title="Run a deterministic fixed-seed CPI burst from t=0 to compare DUT settings A vs. B on identical stimulus.">Replay A/B</button>
      <button id="btnCopyCfg" class="btn" title="Copy current JSON configuration to clipboard for reproducible bug reports.">Copy JSON</button>
    </div>
  </div>
  <div id="hwBanner" class="hw-banner"></div>

  <div class="cockpit-shell" id="cockpitShell">
  <aside class="inspector" id="inspectorRail">
  <!-- SECTION 1: RADAR DUT -->
  <details class="hootl-sec" id="secDut" open>
    <summary>
      <span class="sec-title"><span class="sec-dot dut"></span>1. Radar DUT (DSP, Detectors &amp; Link Budget)</span>
      <span id="secDutPill" class="sec-pill">MTI:OFF &middot; CA(&alpha;=12.5) &middot; Taylor &middot; M=2048</span>
    </summary>
    <div class="sec-body">
      <div class="ctrl" title="3-pulse binomial Moving Target Indicator inside the FPGA: cancels stationary clutter at 0 m/s before the Doppler FFT.">
        <label for="selMti">FPGA 3P-MTI</label>
        <select id="selMti">
          <option value="false">OFF &mdash; Keep Clutter</option>
          <option value="true">ON &mdash; 3-Pulse MTI</option>
        </select>
      </div>
      <div class="ctrl" title="Stage A/B Moving-Platform compensation: IMU TACCAR + Rocket De-Chirp, 4-Ch DPCA, or 4-Ch Vectorized SMI-STAP.">
        <label for="selImuMocomp">MoComp / STAP</label>
        <select id="selImuMocomp">
          <option value="off" selected>OFF &mdash; Raw Ridge</option>
          <option value="taccar">IMU TACCAR + De-Chirp</option>
          <option value="dpca">4-Ch DPCA Null</option>
          <option value="stap">4-Ch SMI-STAP</option>
        </select>
      </div>
      <div class="ctrl" title="Constant False-Alarm Rate detector: CA/GO/SO/OS-MED run in FPGA RTL; Clutter-Map runs slow-time EMA.">
        <label for="selCfar">Detector (CFAR)</label>
        <select id="selCfar">
          <option value="0">CA-CFAR (FPGA)</option>
          <option value="1">GO-CFAR Edge-Safe (FPGA)</option>
          <option value="2">SO-CFAR Close-Target (FPGA)</option>
          <option value="3">OS-MED Median (FPGA)</option>
          <option value="4">Adaptive Clutter-Map</option>
        </select>
      </div>
      <div class="ctrl" title="CFAR threshold multiplier α (Q8.8 in FPGA REG_RADAR_CFAR_CFG[15:0]): higher α lowers false alarms.">
        <label for="inpCfarAlpha">CFAR &alpha;</label>
        <input id="inpCfarAlpha" type="number" step="0.5" min="2" max="40" value="12.5" />
      </div>
      <div class="ctrl" title="Minimum raw CUT power floor (REG_RADAR_CFAR_MIN_POW) required for a detection.">
        <label for="inpCfarMinPow">CFAR Min Pow</label>
        <input id="inpCfarMinPow" type="number" step="16" min="0" max="100000" value="32" />
      </div>
      <div class="ctrl" title="3x3 Non-Maximum Suppression inside FPGA CFAR (REG_RADAR_CFAR_CFG[16] nms_bypass).">
        <label for="selCfarNms">3&times;3 NMS</label>
        <select id="selCfarNms">
          <option value="true" selected>ON (Peaks Only)</option>
          <option value="false">OFF (Raw Hits)</option>
        </select>
      </div>
      <div class="ctrl" title="Adaptive Clutter-Map exponential forgetting factor β (higher adapts faster to scene changes).">
        <label for="inpCmapBeta">CMap &beta;</label>
        <input id="inpCmapBeta" type="number" step="0.025" min="0.01" max="0.5" value="0.125" />
      </div>
      <div class="ctrl" title="Adaptive Clutter-Map ratio threshold P / M(k-1) for emitting a moving-target hit.">
        <label for="inpCmapThresh">CMap Thresh</label>
        <input id="inpCmapThresh" type="number" step="0.5" min="1.5" max="40" value="9.5" />
      </div>
      <div class="ctrl" title="Neural tbd_2p1d_0 8-CPI sub-CFAR peak extraction logit threshold.">
        <label for="inpTbdThresh">TBD Logit Thr</label>
        <input id="inpTbdThresh" type="number" step="0.1" min="-1" max="6" value="0.5" />
      </div>
      <div class="ctrl" title="Front-end Sensitivity Time Control / Auto Gain Control: Auto-STC engages automatically on high-clutter urban grazing or >85% ADC peak; ON always holds 42% FS headroom; OFF allows raw ADC clipping.">
        <label for="selStc">Front-End STC/AGC</label>
        <select id="selStc">
          <option value="auto" selected>Auto-STC (Urban / Clip Guard)</option>
          <option value="on">ON (Always 42% FS Headroom)</option>
          <option value="off">OFF (Fixed High Gain)</option>
        </select>
      </div>
      <div class="ctrl" title="Digital post-ADC RX blanking / DDC roll-off attenuation depth at top & bottom RX window edges (survives heavy ADC clipping).">
        <label for="inpRolloffDb">Rolloff Depth (dB)</label>
        <input id="inpRolloffDb" type="number" step="3" min="0" max="40" value="15.0" />
      </div>
      <div class="ctrl" title="Width of the bottom & top RX-window roll-off edge taper (% of RX range swath).">
        <label for="inpRolloffPct">Rolloff Edge (%)</label>
        <input id="inpRolloffPct" type="number" step="1" min="0" max="20" value="8.5" />
      </div>

      <div class="ctrl-section">DwellConfig Waveform &amp; DC-Centered Zoner (kHz &rarr; m/s)</div>
      <div class="ctrl" title="Transmit pulse duration (τ_tx): sets blind range, duty cycle, and pulse-compression gain.">
        <label for="selTauTx">Pulse (&tau;_tx)</label>
        <select id="selTauTx">
          <option value="2.0">2 &mu;s</option>
          <option value="5.0">5 &mu;s</option>
          <option value="8.0">8 &mu;s</option>
          <option value="10.0" selected>10 &mu;s (1.5 km)</option>
          <option value="12.0">12 &mu;s</option>
          <option value="15.0">15 &mu;s</option>
          <option value="20.0">20 &mu;s</option>
        </select>
      </div>
      <div class="ctrl" title="Linear FM chirp bandwidth (B): sets range resolution ΔR = c/(2·B).">
        <label for="selBw">LFM BW (B)</label>
        <select id="selBw">
          <option value="2.5">2.5 MHz (60 m)</option>
          <option value="5.0">5.0 MHz (30 m)</option>
          <option value="10.0" selected>10.0 MHz (15 m)</option>
          <option value="15.0">15.0 MHz (10 m)</option>
          <option value="20.0">20.0 MHz (7.5 m)</option>
          <option value="30.0">30.0 MHz (5.0 m)</option>
        </select>
      </div>
      <div class="ctrl" title="Fast-time ADC sample rate (f_s).">
        <label for="selFs">Sample Rate (f_s)</label>
        <select id="selFs">
          <option value="20.0">20.0 MHz</option>
          <option value="30.0">30.0 MHz</option>
          <option value="45.0">45.0 MHz</option>
          <option value="67.5" selected>67.5 MHz</option>
          <option value="100.0">100.0 MHz</option>
        </select>
      </div>
      <div class="ctrl" title="Pulse Repetition Frequency (PRF): Low-PRF gives 100-200 km unambiguous range; High-PRF folds range.">
        <label for="selPrf">Pulse Rate (PRF)</label>
        <select id="selPrf">
          <option value="0.75">0.75 kHz (200 km Unamb.)</option>
          <option value="0.83">0.83 kHz (180 km Unamb.)</option>
          <option value="1.0">1.0 kHz (150 km Unamb.)</option>
          <option value="1.5">1.5 kHz (100 km Unamb.)</option>
          <option value="10.0">10.0 kHz (15.0 km)</option>
          <option value="20.0">20.0 kHz (7.5 km)</option>
          <option value="25.0">25.0 kHz (6.0 km)</option>
          <option value="30.0" selected>30.0 kHz (5.0 km)</option>
          <option value="35.0">35.0 kHz (4.3 km)</option>
          <option value="40.0">40.0 kHz (3.7 km)</option>
        </select>
      </div>
      <div class="ctrl" title="Cycle staggered coprime PRFs across consecutive CPI dwells and resolve true 0-200 km range &amp; wrapped Doppler via M-of-N coincidence.">
        <label for="selPrfCycle">PRF Cycling (M-of-N)</label>
        <select id="selPrfCycle">
          <option value="off" selected>OFF &mdash; Fixed Single PRF</option>
          <option value="mprf_3of5">3-of-5 Staggered MPRF (13.7&ndash;24.1 kHz)</option>
          <option value="mprf_3of8">3-of-8 Tactical MPRF (11.3&ndash;21.1 kHz)</option>
          <option value="hprf_2of4">2-of-4 Fast Staggered PRF (17.3&ndash;29.3 kHz)</option>
        </select>
      </div>
      <div class="ctrl" title="Minimum M dwell coincidences out of the N-PRF schedule required to declare a disambiguated target (higher M rejects ghosts, lower M tolerates more eclipsing).">
        <label for="selMofnM">M-of-N Vote M</label>
        <select id="selMofnM">
          <option value="2">M = 2</option>
          <option value="3" selected>M = 3</option>
          <option value="4">M = 4</option>
          <option value="5">M = 5</option>
        </select>
      </div>
      <div class="ctrl" title="T/R idle switching time between TX end and RX start (default 0.93 µs).">
        <label for="selGuard">Idle Switch</label>
        <select id="selGuard">
          <option value="0.50">0.50 &mu;s</option>
          <option value="0.93" selected>0.93 &mu;s</option>
          <option value="1.50">1.50 &mu;s</option>
          <option value="2.00">2.00 &mu;s</option>
        </select>
      </div>
      <div class="ctrl" title="Slow-time coherent integration pulses per CPI.">
        <label for="selM">Pulses (M)</label>
        <select id="selM">
          <option value="2048" selected>2048 (180 km)</option>
          <option value="1024">1024</option>
          <option value="512">512</option>
          <option value="64">64 (FPGA)</option>
        </select>
      </div>
      <div class="ctrl" title="Slow-time Doppler FFT taper.">
        <label for="selWin">Slow-Time Window</label>
        <select id="selWin">
          <option value="taylor" selected>Taylor (SLL -35 dB, nbar=6)</option>
          <option value="blackman_harris">Blackman-Harris 4-Term (-92 dB)</option>
          <option value="rect">Rectangular (Uniform)</option>
        </select>
      </div>
      <div class="ctrl" title="RF carrier frequency.">
        <label for="selFc">Carrier (f_c)</label>
        <select id="selFc">
          <option value="10.0">10.0 GHz (X)</option>
          <option value="16.5" selected>16.5 GHz (Ku)</option>
          <option value="24.0">24.0 GHz (K)</option>
        </select>
      </div>
      <div class="ctrl" title="Phased-array mechanical boresight tilt above local horizontal (default +0.2° up).">
        <label for="inpMechTilt">Array Tilt (&deg;)</label>
        <input id="inpMechTilt" type="number" step="0.1" min="-10" max="30" value="0.2" />
      </div>
      <div class="ctrl" title="DC-Centered Zoner gating / blanking centered at 0 Hz.">
        <label for="selZonerMode">DC Zoner</label>
        <select id="selZonerMode">
          <option value="gate" selected>ON &mdash; Gate DC Hits</option>
          <option value="blank">ON &mdash; Blank RDM + Gate</option>
          <option value="off">OFF &mdash; Unzoned</option>
        </select>
      </div>
      <div class="ctrl" title="Full DC-centered zoner frequency width in kHz (reported live in m/s).">
        <label for="selZonerKhz">Zoner Width (kHz)</label>
        <select id="selZonerKhz">
          <option value="0.5">0.5 kHz</option>
          <option value="1.0">1.0 kHz</option>
          <option value="2.0" selected>2.0 kHz</option>
          <option value="4.0">4.0 kHz</option>
          <option value="6.0">6.0 kHz</option>
          <option value="10.0">10.0 kHz</option>
        </select>
      </div>

      <details class="lb-panel" id="lbDetails">
        <summary>
          <span>&#9656; Radar Link Budget (Presets &amp; Overwriteable Terms)</span>
          <span id="lbSummaryPill" class="lb-summary-pill">10 dBsm @ 180 km: -- dB &middot; R_max(10 dBsm): -- km</span>
        </summary>
        <div class="lb-grid">
          <div class="ctrl">
            <label for="selLbPreset">Preset</label>
            <select id="selLbPreset">
              <option value="long_range_180km" selected>Long-Range Surveillance (10 dBsm @ 180 km)</option>
              <option value="tactical_80km">Medium-Range Tactical AESA (~80 km)</option>
              <option value="bench_tripod_15km">Compact 2&times;2-Tile Bench Tripod (~15 km)</option>
              <option value="custom">Custom (Manual Override)</option>
            </select>
          </div>
          <div class="ctrl"><label for="inpPt">P_t (W)</label><input id="inpPt" type="number" step="50" min="0.1" max="1000000" value="6000" /></div>
          <div class="ctrl"><label for="inpGtx">G_tx (dBi)</label><input id="inpGtx" type="number" step="0.5" min="0" max="60" value="34.5" /></div>
          <div class="ctrl"><label for="inpGrx">G_rx (dBi)</label><input id="inpGrx" type="number" step="0.5" min="0" max="60" value="34.5" /></div>
          <div class="ctrl"><label for="inpNf">NF (dB)</label><input id="inpNf" type="number" step="0.2" min="0" max="30" value="3.5" /></div>
          <div class="ctrl"><label for="inpLoss">L_sys (dB)</label><input id="inpLoss" type="number" step="0.5" min="0" max="30" value="4.5" /></div>
          <div class="ctrl"><label for="inpAtm">Atm (dB/km)</label><input id="inpAtm" type="number" step="0.002" min="0" max="2" value="0.016" /></div>
          <div class="ctrl"><label for="inpTsys">T_0 (K)</label><input id="inpTsys" type="number" step="10" min="50" max="2000" value="290" /></div>
          <div class="ctrl">
            <label>Live Detection Range (13 dB SNR)</label>
            <div id="lbRangeReadout" style="height:31px;display:flex;align-items:center;font-weight:700;font-size:12.2px;color:#157F5B;">--</div>
          </div>
        </div>
      </details>
    </div>
  </details>

  <!-- SECTION 2: HOOTL STIMULUS -->
  <details class="hootl-sec" id="secStim" open>
    <summary>
      <span class="sec-title"><span class="sec-dot stim"></span>2. HOOTL Stimulus (Site DEM, Targets, Confusers &amp; RF Impairments)</span>
      <span id="secStimPill" class="sec-pill">Point Mugu Hilltop 2.0&deg; &middot; nominal &middot; Rain:OFF</span>
    </summary>
    <div class="sec-body">
      <div class="ctrl span2" title="Moving-platform radar regime (Stage A/B): Stationary ground, Truck-Mounted LRR (1g), Fighter Look-Down (MLC/SLC + Alt Line), LEO Satellite (550 km, J2 ECI/ECEF, 0g), or Rocket Boost (6.5g chirp).">
        <label for="selPlatform">Platform Regime</label>
        <select id="selPlatform">
          <option value="stationary" selected>Stationary Site (0 m/s)</option>
          <option value="truck_mounted">Truck-Mounted LRR (28 m/s &middot; 1g &middot; 2-Ray)</option>
          <option value="fighter_lookdown">Fighter Look-Down (260 m/s &middot; 7.5 km &middot; MLC/SLC)</option>
          <option value="leo_satellite">LEO Satellite (550 km &middot; 7.58 km/s &middot; 0g J2)</option>
          <option value="rocket_boost">Rocket Boost (2.8 km/s &middot; 6.5g &middot; Chirp)</option>
        </select>
      </div>
      <div class="ctrl" title="Coupled IMU SensorCard driving TACCAR motion-compensation velocity accuracy (Tactical FOG vs. Industrial/Consumer MEMS).">
        <label for="selImuGrade">IMU SensorCard</label>
        <select id="selImuGrade">
          <option value="tactical_fog">Tactical FOG (0.04 m/s INS)</option>
          <option value="industrial_mems" selected>Industrial MEMS (0.35 m/s INS)</option>
          <option value="consumer_mems">Consumer MEMS (1.6 m/s INS)</option>
        </select>
      </div>
      <div class="ctrl" title="Real-DEM radar site or built-in FPGA EchoGen BIST.">
        <label for="selSite">Radar Site / DEM</label>
        <select id="selSite">
          <option value="point_mugu_hilltop" selected>Point Mugu Hilltop &mdash; Laguna Peak (415 m &middot; SW 225&deg;)</option>
          <option value="malibu_hilltop">Malibu Hilltop &mdash; Santa Monica Ridge (314 m &middot; SE 145&deg;)</option>
          <option value="point_mugu_beach">Point Mugu Beach &mdash; Shoreline Surf (2.5 m &middot; SW 225&deg;)</option>
          <option value="torrance_rooftop">Torrance Rooftop &mdash; LA Basin &rarr; Bakersfield/Vegas (20 m &middot; NNE 25&deg;)</option>
          <option value="columbus_afb_tripod">Columbus AFB &mdash; Flat Airfield (2.5 m &middot; NE 45&deg;)</option>
          <option value="echo_gen">FPGA Built-In Self-Test EchoGen (Simple DC Bar)</option>
        </select>
      </div>
      <div class="ctrl" title="Antenna elevation tilt angle above horizon.">
        <label for="selEl">Elevation</label>
        <select id="selEl">
          <option value="18.0">18.0&deg; (High Sky)</option>
          <option value="12.0">12.0&deg; (Rooftop Horizon)</option>
          <option value="8.0">8.0&deg; (Low Ridge)</option>
          <option value="4.0">4.0&deg; (Low Grazing)</option>
          <option value="2.5">2.5&deg; (Near-Horizon)</option>
          <option value="2.0" selected>2.0&deg; (Low Scan 180 km)</option>
          <option value="0.8">0.8&deg; (Extreme Grazing)</option>
        </select>
      </div>
      <div class="ctrl" title="Simulated aircraft flight profile defined in RCS (dBsm); includes High-G and Crossing stress tests.">
        <label for="selScenario">Target Preset (RCS)</label>
        <select id="selScenario">
          <option value="nominal" selected>Long-Range Airliners (10 dBsm &middot; 99&ndash;180 km)</option>
          <option value="dim_subcfar">Low-RCS Jets / UAS (0 &amp; -5 dBsm &middot; TBD Test)</option>
          <option value="slow_hover">Slow Coastal UAS (-10 dBsm @ 38.5 km &middot; +5.5 m/s)</option>
          <option value="high_g">High-G 6G Weave Fighter + CV Escort (5 dBsm &middot; IMM Test)</option>
          <option value="crossing">Crossing Aircraft (10 dBsm &middot; Mid-Flight Crossover)</option>
        </select>
      </div>
      <div class="ctrl" title="Weather/Rain clutter confuser: Light diffuse rain cell or Heavy Beach Squall (+50-60 dB spike).">
        <label for="selRain">Rain / Weather</label>
        <select id="selRain">
          <option value="off" selected>OFF &mdash; Clear Sky</option>
          <option value="light">Light Rain Cell (Diffuse Blob)</option>
          <option value="heavy_squall">Heavy Rain / Beach Squall (+50&ndash;60 dB)</option>
        </select>
      </div>
      <div class="ctrl" title="Inject wideband +/-68 m/s wind-turbine blade-flash Doppler smear.">
        <label for="selWindTurbine">Wind Turbine</label>
        <select id="selWindTurbine">
          <option value="false" selected>OFF</option>
          <option value="true">ON (Blade Flash)</option>
        </select>
      </div>
      <div class="ctrl" title="Toggle moving highway / coastal vessel Doppler confusers.">
        <label for="selVehicles">Road Traffic</label>
        <select id="selVehicles">
          <option value="false" selected>OFF</option>
          <option value="true">ON (Moving Vehicles)</option>
        </select>
      </div>
      <div class="ctrl" title="Toggle multi-trip range-folded DEM clutter out to the 4/3-Earth horizon.">
        <label for="selSecondTrip">2nd/Multi-Trip</label>
        <select id="selSecondTrip">
          <option value="true" selected>ON (Fold to Horizon)</option>
          <option value="false">OFF (1st Trip Only)</option>
        </select>
      </div>

      <div class="ctrl-section">RF Front-End Impairments, ICM Wind/Sway &amp; K-Distribution Texture</div>
      <div class="ctrl" title="Surface wind speed driving Billingsley foliage / ocean wave intrinsic clutter motion (ICM).">
        <label for="rngWind">Wind ICM: <span id="lblWind">6.5 m/s</span></label>
        <input id="rngWind" type="range" min="0.5" max="25.0" step="0.5" value="6.5" />
      </div>
      <div class="ctrl" title="Coherent tripod/mast mechanical vibration amplitude (phase-modulates clutter).">
        <label for="rngSway">Mast Sway: <span id="lblSway">0.28 m/s</span></label>
        <input id="rngSway" type="range" min="0.0" max="1.5" step="0.04" value="0.28" />
      </div>
      <div class="ctrl" title="LO phase noise L(10 kHz) driving range-correlated clutter skirt &amp; broadband haze on strong clutter.">
        <label for="selLoPn">LO Phase Noise (@ 10 kHz)</label>
        <select id="selLoPn">
          <option value="-150.0">Ideal / OFF (-150 dBc/Hz)</option>
          <option value="-115.0">Ultra-Low (-115 dBc/Hz)</option>
          <option value="-102.0">Clean OCXO (-102 dBc/Hz)</option>
          <option value="-92.0" selected>Default Ku-Synth (-92 dBc/Hz)</option>
          <option value="-82.0">Noisy VCO (-82 dBc/Hz)</option>
          <option value="-72.0">Severe PN Haze (-72 dBc/Hz)</option>
        </select>
      </div>
      <div class="ctrl" title="Toggle periodic T/R PSU / HPA switching ripple spurs (symmetric ghost lines around DC).">
        <label for="selModSpur">Switching Spurs</label>
        <select id="selModSpur">
          <option value="true" selected>ON (62.8 kHz Alias)</option>
          <option value="false">OFF (Clean Supply)</option>
        </select>
      </div>
      <div class="ctrl" title="Compound-Gaussian K-distribution shape ν: lower ν = heavier spiky sea/urban tails; OFF = Rayleigh Gaussian.">
        <label for="selKDist">K-Dist Spikiness (&nu;)</label>
        <select id="selKDist">
          <option value="0.0" selected>Site Auto (&nu;=0.9/1.6/3.2)</option>
          <option value="0.3">0.3 &mdash; Extreme Spiky Surf</option>
          <option value="0.6">0.6 &mdash; Heavy Sea Spike</option>
          <option value="0.9">0.9 &mdash; Ocean Grazing</option>
          <option value="1.6">1.6 &mdash; Urban Rooftops</option>
          <option value="3.2">3.2 &mdash; Rural Airfield</option>
          <option value="10.0">10.0 &mdash; Near-Rayleigh</option>
          <option value="-1.0">OFF &mdash; Pure Gaussian</option>
        </select>
      </div>
    </div>
  </details>

  <!-- SECTION 3: DISPLAY & DIAGNOSTICS (A/B) -->
  <details class="hootl-sec" id="secDisp">
    <summary>
      <span class="sec-title"><span class="sec-dot disp"></span>3. Display &amp; Diagnostics (Layers, Colorbar Lock, m/s &harr; kHz, 1D Cuts &amp; A/B Burst)</span>
      <span id="secDispPill" class="sec-pill">Axis: m/s &middot; Colorbar: Auto &middot; Overlay: None &middot; Map: Satellite</span>
    </summary>
    <div class="sec-body">
      <div class="ctrl" title="Show a second live detector map beside the RDM.">
        <label for="selOverlay">Side-by-Side View</label>
        <select id="selOverlay">
          <option value="none">Off (Single RDM)</option>
          <option value="tbd_2p1d">8-Frame Neural TBD</option>
          <option value="clutter_map">Clutter-Map Ratio</option>
        </select>
      </div>
      <div class="ctrl" title="Geographic map overlay behind the 2D trajectory.">
        <label for="selMap">2D Basemap</label>
        <select id="selMap">
          <option value="satellite" selected>Satellite (ESRI)</option>
          <option value="open-street-map">Street (OSM)</option>
          <option value="carto-positron">Light Street (Carto)</option>
          <option value="none">Plain XY Grid</option>
        </select>
      </div>
      <div class="ctrl" title="Switch RDM and 1D Doppler cut X-axis between radial velocity (m/s) and Doppler shift (kHz).">
        <label for="selDopAxis">Doppler Axis</label>
        <select id="selDopAxis">
          <option value="mps" selected>Radial Velocity (m/s)</option>
          <option value="khz">Doppler Freq (kHz)</option>
        </select>
      </div>
      <div class="ctrl" title="Auto anchors colorbar to noise floor; Locked holds identical dB limits across A/B tests.">
        <label for="selCbarMode">Colorbar Scale</label>
        <select id="selCbarMode">
          <option value="auto" selected>Auto (Noise-Floor)</option>
          <option value="locked">Locked Manual dB</option>
        </select>
      </div>
      <div class="ctrl">
        <label for="inpCbarMin">Min dB</label>
        <input id="inpCbarMin" type="number" step="2" min="-40" max="80" value="-4" />
      </div>
      <div class="ctrl">
        <label for="inpCbarMax">Max dB</label>
        <input id="inpCbarMax" type="number" step="5" min="10" max="120" value="55" />
      </div>
      <div class="ctrl" title="Number of deterministic fixed-seed CPIs executed by Replay Burst (A/B).">
        <label for="selBurstLen">Burst Length</label>
        <select id="selBurstLen">
          <option value="8">8 CPIs</option>
          <option value="12" selected>12 CPIs</option>
          <option value="16">16 CPIs</option>
          <option value="24">24 CPIs</option>
        </select>
      </div>
      <div class="ctrl" style="flex-direction:row; gap:6px; align-items:center;">
        <button id="btnPinA" class="btn" title="Lock the latest burst summary as Baseline A for multi-run comparisons.">Pin as Baseline A</button>
        <button id="btnClearAb" class="btn">Clear A/B</button>
        <button id="btnHideCuts" class="btn warn" style="display:none;">Hide 1D Cuts</button>
      </div>

      <div class="ctrl-section">Plot Overlay Layers (Instant Client-Side Toggle)</div>
      <div class="chk-row">
        <label class="chk-item"><input type="checkbox" id="chkTruth" checked /> Truth Markers</label>
        <label class="chk-item"><input type="checkbox" id="chkCfar" checked /> CFAR Detections</label>
        <label class="chk-item"><input type="checkbox" id="chkTrk" checked /> R5F Target Tracks</label>
        <label class="chk-item"><input type="checkbox" id="chkClutTrk" checked /> Clutter Tracks</label>
        <label class="chk-item"><input type="checkbox" id="chkZoner" checked /> DC Zoner Band</label>
        <label class="chk-item"><input type="checkbox" id="chkTbd" checked /> TBD Peaks</label>
        <label class="chk-item"><input type="checkbox" id="chkMofn" checked /> M-of-N Disambiguated</label>
      </div>
    </div>
  </details>
  </aside>

  <main class="stage">
  <!-- LIVE DWELL TELEMETRY STRIP -->
  <div class="dwell-strip" id="dwellStrip">
    <span class="dwell-chip"><span class="dk">Duty Cycle</span><span id="dwDuty" class="dv">--</span></span>
    <span class="dwell-chip"><span class="dk">TX Window</span><span id="dwTx" class="dv">--</span></span>
    <span class="dwell-chip"><span class="dk">Idle Switch</span><span id="dwIdle" class="dv">0.93 &mu;s</span></span>
    <span class="dwell-chip"><span class="dk">RX Window</span><span id="dwRx" class="dv">--</span></span>
    <span class="dwell-chip"><span class="dk">PRI / CPI</span><span id="dwPri" class="dv">--</span></span>
    <span class="dwell-chip"><span class="dk">Range Ambiguities</span><span id="dwAmb" class="dv">--</span></span>
    <span class="dwell-chip"><span class="dk">P95 DC Clutter</span><span id="dwCnr" class="dv">--</span></span>
    <span class="dwell-chip"><span class="dk">DC Zoner</span><span id="dwZoner" class="dv">--</span></span>
    <span id="dwWarn" class="dwell-warn"></span>
  </div>

  <!-- LIVE MOVING-PLATFORM & COUPLED IMU TELEMETRY STRIP -->
  <div class="dwell-strip" id="platStrip" style="display:none;background:#EFF8F5;border-color:#A7D7C5;">
    <span class="dwell-chip"><span class="dk">Platform / Frame</span><span id="plFrame" class="dv">--</span></span>
    <span class="dwell-chip"><span class="dk">Ownship Speed</span><span id="plSpeed" class="dv">--</span></span>
    <span class="dwell-chip"><span class="dk">IMU Specific Force</span><span id="plSpecG" class="dv">--</span></span>
    <span class="dwell-chip"><span class="dk">MLC Clutter Ridge</span><span id="plMlc" class="dv">--</span></span>
    <span class="dwell-chip"><span class="dk">IMU MoComp (TACCAR)</span><span id="plMocomp" class="dv">--</span></span>
    <span class="dwell-chip"><span class="dk">RCM Walk / CPI</span><span id="plRcm" class="dv">--</span></span>
  </div>

  <!-- LIVE MULTI-PRF M-OF-N DISAMBIGUATION, UNWRAPPED TRACKER & BLIND-ZONE MAP CARD -->
  <div id="mofnCard" class="card" style="display:none;">
    <div class="card-hdr">
      <h3 id="mofnTitle">Multi-PRF M-of-N Disambiguation &amp; Unwrapped 0&ndash;200 km Tracker</h3>
      <span id="mofnBadge" class="badge blue">Warming up...</span>
    </div>
    <div id="mofnSlots" class="prf-slots"></div>
    <div class="mofn-split">
      <div>
        <div style="font-size:11px;font-weight:800;color:var(--blue);text-transform:uppercase;letter-spacing:0.05em;margin-bottom:4px;">Persistent Unwrapped 0&ndash;200 km Tracks (Cross-PRF Custody)</div>
        <table>
          <thead>
            <tr>
              <th>Track</th><th>Status</th><th>Hits/Age</th><th>Matched</th>
              <th class="num">True R (km)</th><th class="num">True v (m/s)</th>
              <th class="num">Az / El (&deg;)</th><th class="num">R Err (m)</th><th class="num">3D RMSE (m)</th>
            </tr>
          </thead>
          <tbody id="mofnTrkBody"></tbody>
        </table>
        <div style="font-size:11px;font-weight:800;color:var(--muted);text-transform:uppercase;letter-spacing:0.05em;margin:10px 0 4px;">Latest M-of-N Coincidence Detections</div>
        <table>
          <thead>
            <tr>
              <th>Det #</th><th>Votes</th><th>Match</th>
              <th class="num">R (km)</th><th class="num">v (m/s)</th>
              <th class="num">Fit RMS</th><th>Voting PRFs (kHz)</th>
            </tr>
          </thead>
          <tbody id="mofnBody"></tbody>
        </table>
      </div>
      <div>
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:4px;flex-wrap:wrap;">
          <span style="font-size:11px;font-weight:800;color:var(--blue);text-transform:uppercase;letter-spacing:0.05em;">Blind-Zone / Eclipsing Coverage Map</span>
          <span id="bzBadge" class="badge">Coverage --</span>
        </div>
        <div id="plotBlindZone" class="bz-box"></div>
      </div>
    </div>
  </div>

  <!-- DETERMINISTIC REPLAY BURST (A/B) SCORECARD -->
  <div id="abCard" class="card" style="display:none;">
    <div class="card-hdr">
      <h3 id="abTitle">Deterministic Replay Burst A/B Comparison</h3>
      <span id="abStatusBadge" class="badge blue">Ready</span>
    </div>
    <table>
      <thead>
        <tr>
          <th>Run</th><th>DUT Config</th><th>Stimulus</th>
          <th class="num">Avg CFAR Dets</th><th class="num">Avg Confirmed</th>
          <th class="num">Clutter Trks</th><th class="num">Target RMSE (m)</th>
          <th class="num">P95 DC (dB)</th><th class="num">Max Clip (%)</th>
        </tr>
      </thead>
      <tbody id="abBody"></tbody>
    </table>
  </div>

  <div class="kpi-strip">
    <div class="kpi"><div class="k">Sim Time / CPI</div><div id="kCpi" class="v">--</div></div>
    <div class="kpi"><div class="k">PRF / M / &Delta;v</div><div id="kDv" class="v">--</div></div>
    <div class="kpi"><div class="k">CFAR Dets (Disp / PL)</div><div id="kCfar" class="v">--</div></div>
    <div class="kpi"><div class="k">Confirmed / Active Tracks</div><div id="kTrk" class="v">--</div></div>
    <div class="kpi"><div class="k">Neural TBD / Clutter-Map</div><div id="kAux" class="v">--</div></div>
    <div class="kpi"><div class="k">R5F CPI / Frame</div><div id="kFps" class="v">--</div></div>
  </div>

  <div id="rdmGrid" class="rdm-grid">
    <div class="card"><div id="plotRdm" class="rdm-box"></div></div>
    <div id="cardAux" class="card" style="display:none;"><div id="plotAux" class="rdm-box"></div></div>
  </div>

  <!-- CLICK-TO-INSPECT 1D RANGE & DOPPLER CUTS WITH CFAR THRESHOLD CURVE -->
  <div id="cutsCard" class="card" style="display:none;">
    <div class="card-hdr">
      <h3 id="cutsTitle">1D Range &amp; Doppler Cuts with CFAR Threshold Curve</h3>
      <button id="btnCloseCuts" class="btn">Close Cuts</button>
    </div>
    <div class="cuts-grid">
      <div id="plotCutRange" class="cut-box"></div>
      <div id="plotCutDoppler" class="cut-box"></div>
    </div>
  </div>

  <div class="traj-grid">
    <div class="card"><div id="plotTraj2D" class="traj-box"></div></div>
    <div class="card"><div id="plotAzEl" class="traj-box"></div></div>
  </div>

  <!-- ALL 5D RADAR MEASURABLES VS. TIME -->
  <div id="meas5dCard" class="card">
    <div class="card-hdr">
      <h3>5D Radar Measurables vs. Time (Slant Range, Radial Velocity, Azimuth, Elevation &amp; SNR)</h3>
      <span id="meas5dBadge" class="badge blue">Array Mech Boresight: +0.2&deg; El &middot; Beam Steer: 2.0&deg;</span>
    </div>
    <div class="meas5d-grid">
      <div id="plotTrajRT" class="meas-box"></div>
      <div id="plotMeasVel" class="meas-box"></div>
      <div id="plotMeasAz" class="meas-box"></div>
      <div id="plotMeasEl" class="meas-box"></div>
      <div id="plotMeasSnr" class="meas-box"></div>
    </div>
  </div>

  <div class="card">
    <div class="card-hdr">
      <h3>Cortex-R5F Split-KNet + Monopulse Az/El 3D Tracker Table</h3>
      <span id="trkRmseBadge" class="badge blue">3D Position RMSE: --</span>
    </div>
    <table>
      <thead>
        <tr>
          <th>Track ID</th><th>Status</th><th>Matched Aircraft</th>
          <th class="num">RCS (dBsm)</th><th class="num">True Range (km)</th>
          <th class="num">Trip #</th><th class="num">Est Vel (m/s)</th>
          <th class="num">Est Az (&deg;)</th><th class="num">Est El Hor (&deg;)</th>
          <th class="num">IMM P(CA)</th><th class="num">Range Err (m)</th>
          <th class="num">3D Pos Err (m)</th><th class="num">3D RMSE (m)</th>
        </tr>
      </thead>
      <tbody id="trkBody"></tbody>
    </table>
  </div>
  </main>
  </div>
</div>

<script>
const PARULA = [
  [0.00,'#352a87'],[0.10,'#1f52d3'],[0.20,'#0268e1'],[0.30,'#1078da'],
  [0.40,'#0c93d2'],[0.50,'#14a9bd'],[0.60,'#38b99e'],[0.70,'#7cbf7b'],
  [0.80,'#b7bd64'],[0.90,'#f4ba3b'],[1.00,'#f9fb0e']
];
const PLOT_CFG = { responsive: true, displaylogo: false };

let controlsSynced = false;
let lastSeq = -1;
let appliedCfgRev = -1;
let isPaused = false;
let inFlight = false;
let consecPollErrs = 0;
let lastFrameData = null;
let lastDecodedSeq = -1;
let lastDecodedZ = null;
let lastTrajMode = null;
let lastShowAux = false;
let lastTrkHtml = '';
let lastAbHtml = '';
let pendingFrame = null;
let rafScheduled = false;
let mapInteractingUntil = 0;
let mapPointerDown = false;
let lastMapSig = '';
let rdmClickBound = false;
let inspectedCell = null; // { rIdx, dIdx }

const dispState = {
  dopAxis: 'mps', // 'mps' | 'khz'
  cbarMode: 'auto', // 'auto' | 'locked'
  cbarMin: -4.0,
  cbarMax: 55.0,
  layers: { truth: true, cfar: true, trk: true, clutTrk: true, zoner: true, tbd: true, mofn: true }
};
let lastMofnHtml = '';
let lastMofnTrkHtml = '';
let lastBzSig = '';
let lastBzGrid = null;

function decodeRawU8Grid(b64, nR, nV) {
  const bin = atob(b64);
  const rows = new Array(nR);
  for (let r = 0; r < nR; r++) {
    const off = r * nV;
    const row = new Uint8Array(nV);
    for (let c = 0; c < nV; c++) row[c] = bin.charCodeAt(off + c);
    rows[r] = row;
  }
  return rows;
}

function renderMofnPanel(mofn, truthNow) {
  const card = document.getElementById('mofnCard');
  if (!card) return;
  if (!mofn || !mofn.active) {
    card.style.display = 'none';
    return;
  }
  card.style.display = '';
  document.getElementById('mofnTitle').textContent =
    `Multi-PRF M-of-N Disambiguation & Unwrapped 0–200 km Tracker — ${mofn.label} (≥ ${mofn.m_required}/${mofn.n_schedule})`;
  const nRes = (mofn.resolved || []).length;
  const uTrks = mofn.tracks || [];
  const nConf = uTrks.filter(t => t.confirmed).length;
  document.getElementById('mofnBadge').textContent =
    mofn.dwells_buffered < mofn.m_required
      ? `Buffering PRFs (${mofn.dwells_buffered}/${mofn.m_required})...`
      : `Active PRF ${Number(mofn.active_prf_khz).toFixed(1)} kHz · ${nConf} Confirmed Unwrapped (${uTrks.length} total) · ${nRes} Det`;

  const slotsEl = document.getElementById('mofnSlots');
  slotsEl.innerHTML = (mofn.prfs_khz || []).map((p, idx) => {
    const isCur = idx === mofn.active_slot;
    return `<span class="prf-chip${isCur ? ' active' : ''}">${isCur ? '▶ ' : ''}${Number(p).toFixed(1)} kHz</span>`;
  }).join('');

  // Persistent Unwrapped 0-200 km Tracks table
  let trkHtml = '';
  if (!uTrks.length) {
    trkHtml = `<tr><td colspan="9" style="color:#5C6778;text-align:center;">${
      mofn.dwells_buffered < mofn.m_required
        ? `Buffering ${mofn.m_required} PRFs before unwrapped track initiation...`
        : 'Awaiting M-of-N coincidence to initiate unwrapped 0–200 km tracks'
    }</td></tr>`;
  } else {
    trkHtml = uTrks.map(u => {
      const ok = u.matched !== 'Ghost / Clutter';
      const stCol = u.status === 'COASTING' ? '#C48A14' : (ok ? '#157F5B' : '#C84B28');
      const angStr = (u.az_est_deg != null && u.el_est_deg != null)
        ? `${u.az_est_deg >= 0 ? '+' : ''}${Number(u.az_est_deg).toFixed(1)}° / ${Number(u.el_est_deg).toFixed(1)}°`
        : '--';
      return `<tr>
        <td><strong>U${u.id}</strong></td>
        <td style="color:${stCol};font-weight:700;">${u.status}</td>
        <td>${u.hits}/${u.age}${u.missed > 0 ? ` (c${u.missed})` : ''}</td>
        <td style="color:${ok ? '#161B22' : '#C84B28'};font-weight:600;">${u.matched}</td>
        <td class="num"><strong>${Number(u.range_km).toFixed(3)}</strong></td>
        <td class="num"><strong>${u.vel_mps >= 0 ? '+' : ''}${Number(u.vel_mps).toFixed(1)}</strong></td>
        <td class="num">${angStr}</td>
        <td class="num">${u.r_err_m !== null ? (u.r_err_m >= 0 ? '+' : '') + Number(u.r_err_m).toFixed(1) : '--'}</td>
        <td class="num">${u.rmse_3d_m !== null ? `<strong>${Number(u.rmse_3d_m).toFixed(1)}</strong>` : '--'}</td>
      </tr>`;
    }).join('');
  }
  if (trkHtml !== lastMofnTrkHtml) {
    document.getElementById('mofnTrkBody').innerHTML = trkHtml;
    lastMofnTrkHtml = trkHtml;
  }

  // Raw M-of-N coincidence detections table
  let html = '';
  if (!nRes) {
    html = `<tr><td colspan="7" style="color:#5C6778;text-align:center;">${
      mofn.dwells_buffered < mofn.m_required
        ? `Collecting ${mofn.m_required} staggered PRF dwells...`
        : 'No coincidences in current window (unwrapped tracks coasting)'
    }</td></tr>`;
  } else {
    html = mofn.resolved.map(r => {
      const ok = r.matched !== 'Ghost / Clutter';
      const col = ok ? '#157F5B' : '#C84B28';
      return `<tr>
        <td><strong>M${r.id}</strong></td>
        <td style="font-weight:700;color:${col};">${r.votes}/${r.n_schedule}</td>
        <td style="color:${col};font-weight:600;">${r.matched}</td>
        <td class="num">${Number(r.range_km).toFixed(3)}</td>
        <td class="num">${r.vel_mps >= 0 ? '+' : ''}${Number(r.vel_mps).toFixed(1)}</td>
        <td class="num">${Number(r.rms_r_m).toFixed(0)}m / ${Number(r.rms_v_mps).toFixed(1)}m/s</td>
        <td>${(r.voting_prfs_khz || []).join(', ')}</td>
      </tr>`;
    }).join('');
  }
  if (html !== lastMofnHtml) {
    document.getElementById('mofnBody').innerHTML = html;
    lastMofnHtml = html;
  }

  // Live Blind-Zone / Eclipsing Coverage Heatmap (Y = True Range 0-200 km, X = Radial Velocity -300..+300 m/s)
  const bz = mofn.blind_zone;
  if (bz && bz.z_u8_b64) {
    if (bz.cache_sig !== lastBzSig || !lastBzGrid) {
      lastBzGrid = decodeRawU8Grid(bz.z_u8_b64, bz.n_r, bz.n_v);
      lastBzSig = bz.cache_sig;
    }
    const bzBadge = document.getElementById('bzBadge');
    if (bzBadge) {
      bzBadge.textContent = `≥${bz.m_required}/${bz.n_prfs} Clear: ${Number(bz.pct_ge_m).toFixed(1)}% · 0/${bz.n_prfs} Blind: ${Number(bz.pct_zero).toFixed(2)}% · Mean: ${Number(bz.mean_vis).toFixed(1)}/${bz.n_prfs} PRFs`;
    }
    const bzTraces = [
      {
        type: 'heatmap', z: lastBzGrid, x: bz.v_mps, y: bz.r_km,
        colorscale: PARULA, zmin: 0, zmax: bz.n_prfs, zsmooth: false,
        colorbar: { title: `Vis PRFs (/${bz.n_prfs})`, thickness: 12, dtick: 1 },
        hovertemplate: 'True v_r: %{x:.1f} m/s<br>True R: %{y:.1f} km<br>Visible PRFs: %{z} / ' + bz.n_prfs + '<extra></extra>'
      }
    ];
    if (truthNow && truthNow.length) {
      bzTraces.push({
        type: 'scatter', mode: 'markers', name: 'Truth (R, v_r)',
        x: truthNow.map(a => a.v_mps), y: truthNow.map(a => a.r_km),
        text: truthNow.map(a => `${a.name}: R=${a.r_km} km, v=${a.v_mps} m/s`),
        marker: { symbol: 'circle-open', size: 12, color: '#FFFFFF', line: { width: 2.2, color: '#FFFFFF' } }
      });
    }
    if (uTrks.length) {
      bzTraces.push({
        type: 'scatter', mode: 'markers+text', name: 'Unwrapped Tracks',
        x: uTrks.map(u => u.vel_mps), y: uTrks.map(u => u.range_km),
        text: uTrks.map(u => `U${u.id}`), textposition: 'top right',
        textfont: { size: 10, color: '#FFFFFF' },
        marker: { symbol: 'diamond', size: 9, color: '#157F5B', line: { width: 1.4, color: '#FFFFFF' } }
      });
    }
    Plotly.react('plotBlindZone', bzTraces, {
      paper_bgcolor: '#FFFFFF', plot_bgcolor: '#FFFFFF', font: { color: '#161B22' },
      xaxis: { title: 'True Radial Velocity v_r (m/s)', gridcolor: '#E8E5DD' },
      yaxis: { title: 'True Slant Range (km)', range: [0, 200], gridcolor: '#E8E5DD' },
      margin: { l: 50, r: 12, t: 8, b: 42 },
      legend: { orientation: 'h', y: 1.13, x: 0, font: { size: 9.8 } }
    }, PLOT_CFG);
  }
}

function velToDopAxis(vMps, lamM) {
  if (dispState.dopAxis === 'khz') {
    return Number((-(2.0 * vMps) / (lamM * 1000.0)).toFixed(3));
  }
  return vMps;
}

function dopAxisToVel(xVal, lamM) {
  if (dispState.dopAxis === 'khz') {
    return -(xVal * 1000.0 * lamM) / 2.0;
  }
  return xVal;
}

function findNearestIdx(arr, target) {
  let best = 0, bestDiff = Infinity;
  for (let i = 0; i < arr.length; i++) {
    const diff = Math.abs(arr[i] - target);
    if (diff < bestDiff) { bestDiff = diff; best = i; }
  }
  return best;
}

function computeCfar1D(valsDb, cfarMode, alpha, cmapThresh, nGuard, nRef, wrap) {
  const n = valsDb.length;
  const p = new Float64Array(n);
  for (let i = 0; i < n; i++) p[i] = Math.pow(10.0, valsDb[i] / 10.0);
  const thrDb = new Array(n);

  if (cfarMode === 4) {
    // Clutter-map stationary floor + threshold ratio
    const sorted = Array.from(p).sort((a, b) => a - b);
    const floorLin = sorted[Math.floor(sorted.length * 0.45)] || 1.0;
    const tDb = 10.0 * Math.log10(Math.max(floorLin * cmapThresh, 1e-6));
    for (let i = 0; i < n; i++) thrDb[i] = Number(tDb.toFixed(2));
    return thrDb;
  }

  for (let i = 0; i < n; i++) {
    let sumL = 0, cntL = 0, sumR = 0, cntR = 0;
    const osVals = cfarMode === 3 ? [] : null;
    for (let k = nGuard + 1; k <= nGuard + nRef; k++) {
      let il = i - k;
      let ir = i + k;
      if (wrap) {
        il = ((il % n) + n) % n;
        ir = ((ir % n) + n) % n;
      }
      if (il >= 0 && il < n) {
        sumL += p[il]; cntL++;
        if (osVals) osVals.push(p[il]);
      }
      if (ir >= 0 && ir < n) {
        sumR += p[ir]; cntR++;
        if (osVals) osVals.push(p[ir]);
      }
    }
    const mL = cntL > 0 ? sumL / cntL : (cntR > 0 ? sumR / cntR : 1.0);
    const mR = cntR > 0 ? sumR / cntR : (cntL > 0 ? sumL / cntL : 1.0);
    let ref;
    if (cfarMode === 1) ref = Math.max(mL, mR);
    else if (cfarMode === 2) ref = Math.min(mL, mR);
    else if (cfarMode === 3 && osVals && osVals.length) {
      osVals.sort((a, b) => a - b);
      ref = osVals[Math.floor(osVals.length * 0.5)];
    } else {
      ref = (sumL + sumR) / Math.max(cntL + cntR, 1);
    }
    thrDb[i] = Number((10.0 * Math.log10(Math.max(ref * alpha, 1e-6))).toFixed(2));
  }
  return thrDb;
}

function render1DCuts(d, zRows) {
  const cutsCard = document.getElementById('cutsCard');
  const btnHide = document.getElementById('btnHideCuts');
  if (!inspectedCell || !zRows || !zRows.length) {
    cutsCard.style.display = 'none';
    if (btnHide) btnHide.style.display = 'none';
    return;
  }
  const nR = zRows.length;
  const mD = zRows[0].length;
  const rIdx = Math.max(0, Math.min(nR - 1, inspectedCell.rIdx));
  const dIdx = Math.max(0, Math.min(mD - 1, inspectedCell.dIdx));
  cutsCard.style.display = '';
  if (btnHide) btnHide.style.display = '';

  const dw = d.dwell || {};
  const lamM = Number(dw.wavelength_m || 0.018169);
  const cfarMode = Number(d.cfg.cfar_mode || 0);
  const alpha = Number(d.cfg.cfar_alpha || 12.5);
  const cmapThr = Number(d.cfg.cmap_thresh || 9.5);
  const useKhz = dispState.dopAxis === 'khz';

  // Range cut at fixed Doppler bin dIdx
  const rangeCutDb = new Array(nR);
  for (let r = 0; r < nR; r++) rangeCutDb[r] = Number(zRows[r][dIdx].toFixed(2));
  const rangeCfarDb = computeCfar1D(rangeCutDb, cfarMode, alpha, cmapThr, 2, 6, false);

  // Doppler cut at fixed Range bin rIdx
  let dopX, dopCutDb;
  if (useKhz) {
    dopX = new Array(mD);
    dopCutDb = new Array(mD);
    for (let j = 0; j < mD; j++) {
      const src = mD - 1 - j;
      dopX[j] = velToDopAxis(d.rdm.v_mps[src], lamM);
      dopCutDb[j] = Number(zRows[rIdx][src].toFixed(2));
    }
  } else {
    dopX = d.rdm.v_mps;
    dopCutDb = Array.from(zRows[rIdx], v => Number(v.toFixed(2)));
  }
  const dopCfarDb = computeCfar1D(dopCutDb, cfarMode, alpha, cmapThr, 2, Math.max(4, Math.min(10, Math.floor(mD / 32))), true);

  const rSelKm = d.rdm.r_km[rIdx];
  const vSelMps = d.rdm.v_mps[dIdx];
  const xSel = velToDopAxis(vSelMps, lamM);
  const xUnit = useKhz ? 'kHz' : 'm/s';
  const cellVal = zRows[rIdx][dIdx].toFixed(1);
  const thrName = cfarMode === 4 ? `Clutter-Map (${cmapThr}x)` : `${d.cfar_name}-CFAR (α=${alpha})`;

  document.getElementById('cutsTitle').textContent =
    `1D Cuts @ Cell (R=${rSelKm.toFixed(3)} km, v=${vSelMps.toFixed(1)} m/s / ${velToDopAxis(vSelMps, lamM).toFixed(2)} ${xUnit}) — Power: ${cellVal} dB rel. floor | ${thrName}`;

  Plotly.react('plotCutRange', [
    { type: 'scatter', mode: 'lines', name: 'Range Cut Power', x: d.rdm.r_km, y: rangeCutDb, line: { color: '#1E4D8C', width: 2.0 } },
    { type: 'scatter', mode: 'lines', name: thrName, x: d.rdm.r_km, y: rangeCfarDb, line: { color: '#C84B28', width: 1.7, dash: 'dash' } },
    { type: 'scatter', mode: 'markers', name: 'Clicked Cell', x: [rSelKm], y: [zRows[rIdx][dIdx]], marker: { size: 9, color: '#157F5B', line: { width: 1.5, color: '#FFFFFF' } } }
  ], {
    title: { text: `1D Range Cut @ ${useKhz ? xSel.toFixed(2) + ' kHz' : vSelMps.toFixed(1) + ' m/s'}`, font: { size: 12, color: '#161B22' } },
    paper_bgcolor: '#FFFFFF', plot_bgcolor: '#FFFFFF', font: { color: '#161B22' },
    xaxis: { title: 'Ambiguous RX Range (km)', gridcolor: '#E8E5DD' },
    yaxis: { title: 'Power (dB rel. floor)', gridcolor: '#E8E5DD' },
    margin: { l: 54, r: 12, t: 34, b: 42 },
    legend: { orientation: 'h', y: -0.26, x: 0, font: { size: 10 } }
  }, PLOT_CFG);

  const zonerActive = dispState.layers.zoner && dw.zoner_mode && dw.zoner_mode !== 'off' && dw.zoner_half_mps > 0;
  const zHalfX = useKhz ? (dw.zoner_half_khz || 0) : (dw.zoner_half_mps || 0);
  const dopShapes = zonerActive ? [{
    type: 'rect', xref: 'x', yref: 'paper', x0: -zHalfX, x1: zHalfX, y0: 0, y1: 1,
    fillcolor: 'rgba(200,75,40,0.12)', line: { color: '#F97316', width: 1.2, dash: 'dot' }
  }] : [];

  Plotly.react('plotCutDoppler', [
    { type: 'scatter', mode: 'lines', name: 'Doppler Cut Power', x: dopX, y: dopCutDb, line: { color: '#1E4D8C', width: 2.0 } },
    { type: 'scatter', mode: 'lines', name: thrName, x: dopX, y: dopCfarDb, line: { color: '#C84B28', width: 1.7, dash: 'dash' } },
    { type: 'scatter', mode: 'markers', name: 'Clicked Cell', x: [xSel], y: [zRows[rIdx][dIdx]], marker: { size: 9, color: '#157F5B', line: { width: 1.5, color: '#FFFFFF' } } }
  ], {
    title: { text: `1D Doppler Cut @ Range ${rSelKm.toFixed(3)} km`, font: { size: 12, color: '#161B22' } },
    paper_bgcolor: '#FFFFFF', plot_bgcolor: '#FFFFFF', font: { color: '#161B22' },
    xaxis: { title: useKhz ? 'Doppler Shift f_d (kHz)' : 'Radial Velocity v_r (m/s)', gridcolor: '#E8E5DD' },
    yaxis: { title: 'Power (dB rel. floor)', gridcolor: '#E8E5DD' },
    shapes: dopShapes,
    margin: { l: 54, r: 12, t: 34, b: 42 },
    legend: { orientation: 'h', y: -0.26, x: 0, font: { size: 10 } }
  }, PLOT_CFG);
}

function renderAbScorecard(burst) {
  const card = document.getElementById('abCard');
  const badge = document.getElementById('abStatusBadge');
  const btnRep = document.getElementById('btnReplayBurst');
  if (!burst) return;
  if (burst.active) {
    btnRep.textContent = `Burst ${burst.step}/${burst.len}...`;
    card.style.display = '';
    badge.textContent = `Running Deterministic Burst (${burst.step}/${burst.len} CPIs)`;
  } else {
    btnRep.textContent = 'Replay A/B';
  }
  const a = burst.baseline_a;
  const b = burst.latest_b;
  if (!a && !b) {
    if (!burst.active) card.style.display = 'none';
    return;
  }
  card.style.display = '';
  if (!burst.active) {
    badge.textContent = burst.pinned_a ? 'Baseline A Pinned · Ready for B' : 'Deterministic Seed 20261205 · Paused';
  }

  const fmt = (v, d = 1) => (v == null ? '--' : Number(v).toFixed(d));
  const fmtDelta = (va, vb, lowerBetter = true, d = 1) => {
    if (va == null || vb == null) return '--';
    const diff = vb - va;
    if (Math.abs(diff) < 1e-6) return '0.0';
    const good = lowerBetter ? diff < 0 : diff > 0;
    const cls = good ? 'delta-good' : 'delta-bad';
    return `<span class="${cls}">${diff > 0 ? '+' : ''}${diff.toFixed(d)}</span>`;
  };
  let html = '';
  if (a) {
    html += `<tr>
      <td><strong>Baseline A${burst.pinned_a ? ' 📌' : ''} (#${a.run_id})</strong></td>
      <td>${a.dut_label}</td><td>${a.stim_label}</td>
      <td class="num">${fmt(a.avg_cfar_dets, 2)}</td>
      <td class="num">${fmt(a.avg_confirmed, 2)}</td>
      <td class="num">${fmt(a.avg_clutter_tracks, 2)}</td>
      <td class="num">${fmt(a.target_rmse_m, 1)}</td>
      <td class="num">${fmt(a.avg_p95_dc_db, 1)}</td>
      <td class="num">${fmt(a.max_clip_pct, 2)}</td>
    </tr>`;
  }
  if (b && (!a || b.run_id !== a.run_id)) {
    html += `<tr>
      <td><strong>Run B (#${b.run_id})</strong></td>
      <td>${b.dut_label}</td><td>${b.stim_label}</td>
      <td class="num">${fmt(b.avg_cfar_dets, 2)}</td>
      <td class="num">${fmt(b.avg_confirmed, 2)}</td>
      <td class="num">${fmt(b.avg_clutter_tracks, 2)}</td>
      <td class="num">${fmt(b.target_rmse_m, 1)}</td>
      <td class="num">${fmt(b.avg_p95_dc_db, 1)}</td>
      <td class="num">${fmt(b.max_clip_pct, 2)}</td>
    </tr>`;
    if (a) {
      html += `<tr style="background:#F7F9FC;">
        <td><strong>&Delta; (B &minus; A)</strong></td>
        <td colspan="2" style="color:#5C6778;">Identical ${b.n_cpis}-CPI deterministic stimulus comparison</td>
        <td class="num">${fmtDelta(a.avg_cfar_dets, b.avg_cfar_dets, true, 2)}</td>
        <td class="num">${fmtDelta(a.avg_confirmed, b.avg_confirmed, false, 2)}</td>
        <td class="num">${fmtDelta(a.avg_clutter_tracks, b.avg_clutter_tracks, true, 2)}</td>
        <td class="num">${fmtDelta(a.target_rmse_m, b.target_rmse_m, true, 1)}</td>
        <td class="num">${fmtDelta(a.avg_p95_dc_db, b.avg_p95_dc_db, true, 1)}</td>
        <td class="num">${fmtDelta(a.max_clip_pct, b.max_clip_pct, true, 2)}</td>
      </tr>`;
    }
  }
  if (html !== lastAbHtml) {
    document.getElementById('abBody').innerHTML = html;
    lastAbHtml = html;
  }
}

const trajEl = document.getElementById('plotTraj2D');
if (trajEl) {
  trajEl.addEventListener('pointerdown', () => { mapPointerDown = true; mapInteractingUntil = performance.now() + 800; }, { passive: true });
  window.addEventListener('pointerup', () => {
    if (mapPointerDown) {
      mapPointerDown = false;
      mapInteractingUntil = performance.now() + 260;
    }
  }, { passive: true });
  trajEl.addEventListener('pointermove', () => { if (mapPointerDown) mapInteractingUntil = performance.now() + 600; }, { passive: true });
  trajEl.addEventListener('wheel', () => { mapInteractingUntil = performance.now() + 450; }, { passive: true });
}

function xyToLatLon(xKm, yKm, geo) {
  const az = ((geo && geo.look_az_deg) || 0) * Math.PI / 180.0;
  const lat0 = (geo && geo.lat) || 33.8358;
  const lon0 = (geo && geo.lon) || -118.3406;
  const northM = (yKm * Math.cos(az) - xKm * Math.sin(az)) * 1000.0;
  const eastM  = (yKm * Math.sin(az) + xKm * Math.cos(az)) * 1000.0;
  const lat = lat0 + northM / 111132.0;
  const lon = lon0 + eastM / (111320.0 * Math.max(Math.cos(lat0 * Math.PI / 180.0), 0.1));
  return [lat, lon];
}

function mapPts(xs, ys, geo) {
  const lats = new Array(xs.length), lons = new Array(xs.length);
  for (let i = 0; i < xs.length; i++) {
    const ll = xyToLatLon(xs[i], ys[i], geo);
    lats[i] = ll[0];
    lons[i] = ll[1];
  }
  return { lat: lats, lon: lons };
}

function decodeRdmU8(b64, nR, mD, zmin, zmax) {
  const bin = atob(b64);
  const len = bin.length;
  const span = (zmax - zmin) / 255.0;
  const rows = new Array(nR);
  for (let r = 0; r < nR; r++) {
    const off = r * mD;
    const row = new Float32Array(mD);
    for (let d = 0; d < mD; d++) {
      const idx = off + d;
      row[d] = idx < len ? (zmin + bin.charCodeAt(idx) * span) : zmin;
    }
    rows[r] = row;
  }
  return rows;
}

function decodeRdmI16(b64, nR, mD, scale = 0.1) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const i16 = new Int16Array(bytes.buffer);
  const rows = new Array(nR);
  for (let r = 0; r < nR; r++) {
    const off = r * mD;
    const row = new Float32Array(mD);
    for (let d = 0; d < mD; d++) row[d] = i16[off + d] * scale;
    rows[r] = row;
  }
  return rows;
}

async function fetchWithTimeout(url, opts = {}, timeoutMs = 4500) {
  const ac = new AbortController();
  const tid = setTimeout(() => ac.abort(), timeoutMs);
  try {
    return await fetch(url, { ...opts, signal: ac.signal });
  } finally {
    clearTimeout(tid);
  }
}

async function postConfig(patch) {
  try {
    const r = await fetchWithTimeout('/api/config', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(patch)
    }, 4500);
    if (!r.ok) return;
    const st = await r.json();
    const rev = Number(st.cfg_rev != null ? st.cfg_rev : 0);
    if (rev >= appliedCfgRev) {
      appliedCfgRev = rev;
      syncDropdowns(st);
    }
  } catch (e) { console.error(e); }
}

function setSelectClosest(selId, val) {
  const el = document.getElementById(selId);
  if (!el) return;
  const num = Number(val);
  let bestVal = null, bestDiff = Infinity;
  for (const opt of el.options) {
    const diff = Math.abs(Number(opt.value) - num);
    if (diff < bestDiff) { bestDiff = diff; bestVal = opt.value; }
  }
  if (bestVal !== null && bestDiff < 0.05) el.value = bestVal;
}

function setInputIfNotFocused(id, val) {
  const el = document.getElementById(id);
  if (el && document.activeElement !== el && val != null) {
    el.value = String(val);
  }
}

function syncDropdowns(cfg) {
  document.getElementById('selMti').value = String(cfg.pl_mti);
  document.getElementById('selImuMocomp').value = String(cfg.mocomp_mode || (cfg.imu_mocomp_en ? 'taccar' : 'off'));
  document.getElementById('selPlatform').value = String(cfg.platform_mode || 'stationary');
  document.getElementById('selImuGrade').value = String(cfg.imu_grade || 'industrial_mems');
  document.getElementById('selCfar').value = String(cfg.cfar_mode);
  setInputIfNotFocused('inpCfarAlpha', cfg.cfar_alpha);
  setInputIfNotFocused('inpCfarMinPow', cfg.cfar_min_pow);
  document.getElementById('selCfarNms').value = String(cfg.cfar_nms_en !== false);
  setInputIfNotFocused('inpCmapBeta', cfg.cmap_beta);
  setInputIfNotFocused('inpCmapThresh', cfg.cmap_thresh);
  setInputIfNotFocused('inpTbdThresh', cfg.tbd_logit_thresh);
  document.getElementById('selOverlay').value = String(cfg.overlay || 'none');
  document.getElementById('selScenario').value = String(cfg.scenario || 'nominal');
  document.getElementById('selRain').value = String(cfg.rain_mode || 'off');
  document.getElementById('selWindTurbine').value = String(Boolean(cfg.enable_wind_turbine));
  document.getElementById('selVehicles').value = String(Boolean(cfg.enable_road_traffic));
  document.getElementById('selSecondTrip').value = String(cfg.enable_second_trip !== false);
  if (cfg.wind_mps != null) {
    const rw = document.getElementById('rngWind');
    if (document.activeElement !== rw) rw.value = String(cfg.wind_mps);
    document.getElementById('lblWind').textContent = `${Number(cfg.wind_mps).toFixed(1)} m/s`;
  }
  if (cfg.mast_sway_mps != null) {
    const rs = document.getElementById('rngSway');
    if (document.activeElement !== rs) rs.value = String(cfg.mast_sway_mps);
    document.getElementById('lblSway').textContent = `${Number(cfg.mast_sway_mps).toFixed(2)} m/s`;
  }
  setSelectClosest('selLoPn', cfg.lo_pn_dbc_hz != null ? cfg.lo_pn_dbc_hz : -92.0);
  document.getElementById('selModSpur').value = String(cfg.mod_spur_enable !== false);
  setSelectClosest('selKDist', cfg.k_dist_nu != null ? cfg.k_dist_nu : 0.0);
  setSelectClosest('selPrf', cfg.prf_khz != null ? cfg.prf_khz : 30.0);
  const cycMode = String(cfg.prf_cycle_mode || 'off');
  document.getElementById('selPrfCycle').value = cycMode;
  document.getElementById('selMofnM').value = String(cfg.mofn_m != null ? cfg.mofn_m : 3);
  document.getElementById('selPrf').disabled = cycMode !== 'off';
  document.getElementById('selMofnM').disabled = cycMode === 'off';
  setSelectClosest('selTauTx', cfg.tau_tx_us != null ? cfg.tau_tx_us : 10.0);
  setSelectClosest('selBw', cfg.lfm_bw_mhz != null ? cfg.lfm_bw_mhz : 10.0);
  setSelectClosest('selFs', cfg.fs_mhz != null ? cfg.fs_mhz : 67.5);
  setSelectClosest('selGuard', cfg.guard_us != null ? cfg.guard_us : 0.93);
  document.getElementById('selWin').value = String(cfg.doppler_win || 'taylor');
  setSelectClosest('selFc', cfg.fc_ghz != null ? cfg.fc_ghz : 16.5);
  setInputIfNotFocused('inpMechTilt', cfg.mech_tilt_deg != null ? cfg.mech_tilt_deg : 0.2);
  document.getElementById('selM').value = String(cfg.m_pulses);
  document.getElementById('selSite').value = String(cfg.site);
  setSelectClosest('selEl', cfg.el_deg != null ? cfg.el_deg : 2.0);
  document.getElementById('selStc').value = String(cfg.stc_mode || (cfg.stc_agc ? 'on' : 'auto'));
  setInputIfNotFocused('inpRolloffDb', cfg.rolloff_depth_db != null ? cfg.rolloff_depth_db : 15.0);
  setInputIfNotFocused('inpRolloffPct', cfg.rolloff_edge_pct != null ? cfg.rolloff_edge_pct : 8.5);
  document.getElementById('selZonerMode').value = String(cfg.zoner_mode || 'gate');
  setSelectClosest('selZonerKhz', cfg.zoner_width_khz != null ? cfg.zoner_width_khz : 2.0);
  if (cfg.map_style) document.getElementById('selMap').value = String(cfg.map_style);
  if (cfg.lb_preset) document.getElementById('selLbPreset').value = String(cfg.lb_preset);
  setInputIfNotFocused('inpPt', cfg.lb_pt_w);
  setInputIfNotFocused('inpGtx', cfg.lb_g_tx_dbi);
  setInputIfNotFocused('inpGrx', cfg.lb_g_rx_dbi);
  setInputIfNotFocused('inpNf', cfg.lb_nf_db);
  setInputIfNotFocused('inpLoss', cfg.lb_loss_sys_db);
  setInputIfNotFocused('inpAtm', cfg.lb_atm_db_per_km);
  setInputIfNotFocused('inpTsys', cfg.lb_t_sys_k);
  isPaused = Boolean(cfg.paused);
  document.getElementById('btnPause').textContent = isPaused ? 'Resume' : 'Pause';
}

function redrawLocal() {
  if (lastFrameData) renderFrame(lastFrameData);
}

// Section 1: Radar DUT listeners
document.getElementById('selMti').onchange         = e => postConfig({ pl_mti: e.target.value === 'true' });
document.getElementById('selImuMocomp').onchange   = e => postConfig({ mocomp_mode: e.target.value });
document.getElementById('selCfar').onchange        = e => postConfig({ cfar_mode: Number(e.target.value) });
document.getElementById('inpCfarAlpha').onchange   = e => { const v = Number(e.target.value); if (Number.isFinite(v)) postConfig({ cfar_alpha: v }); };
document.getElementById('inpCfarMinPow').onchange  = e => { const v = Number(e.target.value); if (Number.isFinite(v)) postConfig({ cfar_min_pow: v }); };
document.getElementById('selCfarNms').onchange     = e => postConfig({ cfar_nms_en: e.target.value === 'true' });
document.getElementById('inpCmapBeta').onchange    = e => { const v = Number(e.target.value); if (Number.isFinite(v)) postConfig({ cmap_beta: v }); };
document.getElementById('inpCmapThresh').onchange  = e => { const v = Number(e.target.value); if (Number.isFinite(v)) postConfig({ cmap_thresh: v }); };
document.getElementById('inpTbdThresh').onchange   = e => { const v = Number(e.target.value); if (Number.isFinite(v)) postConfig({ tbd_logit_thresh: v }); };
document.getElementById('selStc').onchange         = e => postConfig({ stc_mode: e.target.value });
document.getElementById('inpRolloffDb').onchange   = e => { const v = Number(e.target.value); if (Number.isFinite(v)) postConfig({ rolloff_depth_db: v }); };
document.getElementById('inpRolloffPct').onchange  = e => { const v = Number(e.target.value); if (Number.isFinite(v)) postConfig({ rolloff_edge_pct: v }); };
document.getElementById('selPrf').onchange         = e => postConfig({ prf_khz: Number(e.target.value) });
document.getElementById('selPrfCycle').onchange    = e => postConfig({ prf_cycle_mode: e.target.value });
document.getElementById('selMofnM').onchange       = e => postConfig({ mofn_m: Number(e.target.value) });
document.getElementById('selTauTx').onchange       = e => postConfig({ tau_tx_us: Number(e.target.value) });
document.getElementById('selBw').onchange          = e => postConfig({ lfm_bw_mhz: Number(e.target.value) });
document.getElementById('selFs').onchange          = e => postConfig({ fs_mhz: Number(e.target.value) });
document.getElementById('selGuard').onchange       = e => postConfig({ guard_us: Number(e.target.value) });
document.getElementById('selWin').onchange         = e => postConfig({ doppler_win: e.target.value });
document.getElementById('selFc').onchange          = e => postConfig({ fc_ghz: Number(e.target.value) });
document.getElementById('inpMechTilt').onchange    = e => { const v = Number(e.target.value); if (Number.isFinite(v)) postConfig({ mech_tilt_deg: v }); };
document.getElementById('selM').onchange           = e => postConfig({ m_pulses: Number(e.target.value) });
document.getElementById('selZonerMode').onchange   = e => postConfig({ zoner_mode: e.target.value });
document.getElementById('selZonerKhz').onchange    = e => postConfig({ zoner_width_khz: Number(e.target.value) });
document.getElementById('selLbPreset').onchange    = e => { if (e.target.value !== 'custom') postConfig({ lb_preset: e.target.value }); };
[
  ['inpPt', 'lb_pt_w'], ['inpGtx', 'lb_g_tx_dbi'], ['inpGrx', 'lb_g_rx_dbi'],
  ['inpNf', 'lb_nf_db'], ['inpLoss', 'lb_loss_sys_db'], ['inpAtm', 'lb_atm_db_per_km'], ['inpTsys', 'lb_t_sys_k']
].forEach(([id, key]) => {
  const el = document.getElementById(id);
  if (el) el.onchange = e => { const v = Number(e.target.value); if (Number.isFinite(v)) postConfig({ [key]: v }); };
});

// Section 2: HOOTL Stimulus listeners
document.getElementById('selPlatform').onchange    = e => postConfig({ platform_mode: e.target.value });
document.getElementById('selImuGrade').onchange    = e => postConfig({ imu_grade: e.target.value });
document.getElementById('selSite').onchange        = e => postConfig({ site: e.target.value, reset: true });
document.getElementById('selEl').onchange          = e => postConfig({ el_deg: Number(e.target.value) });
document.getElementById('selScenario').onchange    = e => postConfig({ scenario: e.target.value });
document.getElementById('selRain').onchange        = e => postConfig({ rain_mode: e.target.value });
document.getElementById('selWindTurbine').onchange = e => postConfig({ enable_wind_turbine: e.target.value === 'true' });
document.getElementById('selVehicles').onchange    = e => postConfig({ enable_road_traffic: e.target.value === 'true' });
document.getElementById('selSecondTrip').onchange  = e => postConfig({ enable_second_trip: e.target.value === 'true' });
document.getElementById('rngWind').oninput         = e => { document.getElementById('lblWind').textContent = `${Number(e.target.value).toFixed(1)} m/s`; };
document.getElementById('rngWind').onchange        = e => postConfig({ wind_mps: Number(e.target.value) });
document.getElementById('rngSway').oninput         = e => { document.getElementById('lblSway').textContent = `${Number(e.target.value).toFixed(2)} m/s`; };
document.getElementById('rngSway').onchange        = e => postConfig({ mast_sway_mps: Number(e.target.value) });
document.getElementById('selLoPn').onchange        = e => postConfig({ lo_pn_dbc_hz: Number(e.target.value) });
document.getElementById('selModSpur').onchange     = e => postConfig({ mod_spur_enable: e.target.value === 'true' });
document.getElementById('selKDist').onchange       = e => postConfig({ k_dist_nu: Number(e.target.value) });

// Section 3: Display & Diagnostics (A/B) listeners
document.getElementById('selOverlay').onchange     = e => postConfig({ overlay: e.target.value });
document.getElementById('selMap').onchange         = e => {
  const ms = e.target.value;
  postConfig({ map_style: ms });
  if (lastFrameData) { lastFrameData.cfg.map_style = ms; renderFrame(lastFrameData); }
};
document.getElementById('selDopAxis').onchange     = e => { dispState.dopAxis = e.target.value; redrawLocal(); };
document.getElementById('selCbarMode').onchange    = e => { dispState.cbarMode = e.target.value; redrawLocal(); };
document.getElementById('inpCbarMin').onchange     = e => { dispState.cbarMin = Number(e.target.value); if (dispState.cbarMode === 'locked') redrawLocal(); };
document.getElementById('inpCbarMax').onchange     = e => { dispState.cbarMax = Number(e.target.value); if (dispState.cbarMode === 'locked') redrawLocal(); };
[
  ['chkTruth', 'truth'], ['chkCfar', 'cfar'], ['chkTrk', 'trk'],
  ['chkClutTrk', 'clutTrk'], ['chkZoner', 'zoner'], ['chkTbd', 'tbd'], ['chkMofn', 'mofn']
].forEach(([id, key]) => {
  const el = document.getElementById(id);
  if (el) el.onchange = e => { dispState.layers[key] = e.target.checked; redrawLocal(); };
});

// Top action bar, Cockpit sidebar toggle, Copy JSON, Keyboard shortcuts & IntersectionObserver
function resizeAllVisiblePlots() {
  ['plotRdm', 'plotAux', 'plotBlindZone', 'plotTraj2D', 'plotAzEl', 'plotTrajRT', 'plotMeasVel', 'plotMeasAz', 'plotMeasEl', 'plotMeasSnr', 'plotCutRange', 'plotCutDoppler'].forEach(id => {
    const el = document.getElementById(id);
    if (el && el.offsetParent !== null && el.data) {
      try { Plotly.Plots.resize(el); } catch (e) {}
    }
  });
}

document.getElementById('btnToggleSidebar').onclick = () => {
  const sh = document.getElementById('cockpitShell');
  sh.classList.toggle('collapsed');
  setTimeout(resizeAllVisiblePlots, 40);
};
document.getElementById('btnPause').onclick       = () => postConfig({ paused: !isPaused });
document.getElementById('btnStep').onclick        = () => postConfig({ paused: true, step_once: true });
document.getElementById('btnReset').onclick       = () => postConfig({ reset: true });
document.getElementById('btnReplayBurst').onclick = () => {
  const blen = Number(document.getElementById('selBurstLen').value || 12);
  postConfig({ replay_burst: true, burst_len: blen });
};
document.getElementById('btnCopyCfg').onclick = async () => {
  if (!lastFrameData || !lastFrameData.cfg) return;
  const txt = JSON.stringify(lastFrameData.cfg, null, 2);
  const btn = document.getElementById('btnCopyCfg');
  try {
    await navigator.clipboard.writeText(txt);
    btn.textContent = 'Copied!';
    setTimeout(() => { btn.textContent = 'Copy JSON'; }, 1200);
  } catch (e) {
    console.log('RadarHOOTL Config JSON:', txt);
    btn.textContent = 'Logged';
    setTimeout(() => { btn.textContent = 'Copy JSON'; }, 1200);
  }
};
document.getElementById('btnPinA').onclick        = () => postConfig({ pin_baseline_a: true });
document.getElementById('btnClearAb').onclick     = () => { lastAbHtml = ''; postConfig({ clear_ab: true }); };
document.getElementById('btnCloseCuts').onclick   = () => { inspectedCell = null; redrawLocal(); };
document.getElementById('btnHideCuts').onclick    = () => { inspectedCell = null; redrawLocal(); };

document.addEventListener('keydown', e => {
  const tag = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : '';
  if (tag === 'input' || tag === 'select' || tag === 'textarea') return;
  if (e.code === 'Space') { e.preventDefault(); postConfig({ paused: !isPaused }); }
  else if (e.key === '.') { e.preventDefault(); postConfig({ paused: true, step_once: true }); }
  else if (e.key === 'r' || e.key === 'R') { postConfig({ reset: true }); }
  else if (e.key === 'Escape' && inspectedCell) { inspectedCell = null; redrawLocal(); }
  else if (e.key === '[') { document.getElementById('btnToggleSidebar').click(); }
});

// Lazy off-screen chart gating via IntersectionObserver (cuts browser CPU by ~70% on lower panels)
const visibleCharts = new Set(['plotRdm', 'plotAux', 'plotBlindZone']);
if (typeof IntersectionObserver !== 'undefined') {
  const chartObs = new IntersectionObserver(entries => {
    let becameVis = false;
    entries.forEach(en => {
      const id = en.target.id;
      if (en.isIntersecting) {
        if (!visibleCharts.has(id)) becameVis = true;
        visibleCharts.add(id);
      } else {
        visibleCharts.delete(id);
      }
    });
    if (becameVis && lastFrameData) scheduleRender(lastFrameData);
  }, { rootMargin: '280px 0px' });
  ['plotTraj2D', 'plotAzEl', 'plotTrajRT', 'plotMeasVel', 'plotMeasAz', 'plotMeasEl', 'plotMeasSnr'].forEach(id => {
    const el = document.getElementById(id);
    if (el) chartObs.observe(el);
  });
} else {
  ['plotTraj2D', 'plotAzEl', 'plotTrajRT', 'plotMeasVel', 'plotMeasAz', 'plotMeasEl', 'plotMeasSnr'].forEach(id => visibleCharts.add(id));
}
function isChartVis(id) { return visibleCharts.has(id); }

function updateHwBanner(hwError) {
  const b = document.getElementById('hwBanner');
  if (hwError) {
    b.textContent = hwError;
    b.classList.add('show');
  } else {
    b.textContent = '';
    b.classList.remove('show');
  }
}

function renderFrame(d) {
  lastFrameData = d;
  if (!controlsSynced) {
    appliedCfgRev = Number(d.cfg_rev != null ? d.cfg_rev : 0);
    syncDropdowns(d.cfg);
    controlsSynced = true;
  } else {
    // Keep Pause button synchronized when Replay Burst auto-pauses at final CPI
    const srvPaused = Boolean(d.cfg && d.cfg.paused);
    if (srvPaused !== isPaused) {
      isPaused = srvPaused;
      document.getElementById('btnPause').textContent = isPaused ? 'Resume' : 'Pause';
    }
  }
  renderAbScorecard(d.burst);
  renderMofnPanel(d.mofn, d.truth_now);

  const ov = d.cfg.overlay || 'none';
  const showAux = ov === 'tbd_2p1d' || ov === 'clutter_map';
  const rdmGrid = document.getElementById('rdmGrid');
  const cardAux = document.getElementById('cardAux');
  rdmGrid.classList.toggle('split', showAux);
  cardAux.style.display = showAux ? '' : 'none';
  if (lastShowAux !== showAux) {
    if (!showAux) {
      try { Plotly.purge('plotAux'); } catch (e) {}
    }
    lastShowAux = showAux;
    setTimeout(() => { try { Plotly.Plots.resize('plotRdm'); } catch (e) {} }, 20);
  }

  const cohM = d.rdm.coherent_m || d.rdm.m_pulses;
  const prfNum = Number(d.rdm.prf_khz || 30.0);
  const prfStr = `PRF ${prfNum < 2.0 ? prfNum.toFixed(2) : prfNum.toFixed(1)} kHz`;
  const badgeModeEl = document.getElementById('badgeMode');
  const badgeGridEl = document.getElementById('badgeGrid');
  badgeModeEl.textContent = `${d.mode_label} (${d.hw_version})`;
  badgeModeEl.title = badgeModeEl.textContent;
  badgeGridEl.textContent = `${d.rdm.n_range}×${cohM} · ${prfStr} · MTI ${d.cfg.pl_mti ? 'ON' : 'OFF'} · ${d.cfar_name}`;
  badgeGridEl.title = badgeGridEl.textContent;

  // Update the 3 collapsible RadarHOOTL section summary pills
  const dw = d.dwell || {};
  const lamM = Number(dw.wavelength_m || 0.018169);
  const winLabel = dw.doppler_win === 'blackman_harris' ? 'Blackman-Harris' : (dw.doppler_win === 'rect' ? 'Rect' : 'Taylor(-35dB,n̄=6)');
  const cycPill = (d.mofn && d.mofn.active) ? `Cycle ${d.mofn.m_required}/${d.mofn.n_schedule} (${prfNum.toFixed(1)} kHz)` : `${prfNum < 2 ? prfNum.toFixed(2) : prfNum.toFixed(1)} kHz`;
  const stcMode = String(d.cfg.stc_mode || (d.cfg.stc_agc ? 'on' : 'auto')).toUpperCase();
  const agcStr = dw.agc_atten_db > 0 ? `${stcMode}(-${Number(dw.agc_atten_db).toFixed(1)}dB)` : stcMode;
  document.getElementById('secDutPill').textContent =
    `MTI:${d.cfg.pl_mti ? 'ON' : 'OFF'} · STC:${agcStr} · RO:${Number(d.cfg.rolloff_depth_db ?? 15).toFixed(0)}dB/${Number(d.cfg.rolloff_edge_pct ?? 8.5).toFixed(1)}% · ${d.cfar_name}(α=${d.cfg.cfar_alpha}) · M=${cohM} · ${cycPill}`;
  const kLbl = Number(d.cfg.k_dist_nu) < 0 ? 'OFF' : (Number(d.cfg.k_dist_nu) === 0 ? 'Auto' : `ν=${d.cfg.k_dist_nu}`);
  document.getElementById('secStimPill').textContent =
    `${d.site_geo ? d.site_geo.short_label : d.cfg.site} ${d.cfg.el_deg.toFixed(1)}° · ${d.cfg.scenario} · Rain:${d.cfg.rain_mode} · Wind ${Number(d.cfg.wind_mps || 6.5).toFixed(1)} m/s · PN ${d.cfg.lo_pn_dbc_hz} dBc/Hz · K:${kLbl}`;
  document.getElementById('secDispPill').textContent =
    `Axis: ${dispState.dopAxis === 'khz' ? 'kHz' : 'm/s'} · Colorbar: ${dispState.cbarMode === 'locked' ? `Locked [${dispState.cbarMin},${dispState.cbarMax}]` : 'Auto'} · Overlay: ${ov} · Map: ${d.cfg.map_style || 'satellite'}`;

  document.getElementById('kCpi').textContent = `${d.t_s.toFixed(1)} s · #${d.telemetry.cpi_count}`;
  document.getElementById('kDv').textContent  = `${prfNum < 2.0 ? prfNum.toFixed(2) : prfNum.toFixed(1)}k · M=${cohM} · ${d.rdm.dv_mps.toFixed(2)}m/s`;
  document.getElementById('kCfar').textContent = `${d.cfar_dets.count} / ${d.telemetry.det_raw}`;
  document.getElementById('kTrk').textContent  = `${d.telemetry.num_confirmed} / ${d.telemetry.num_active}`;
  if (ov === 'tbd_2p1d') {
    document.getElementById('kAux').textContent = d.tbd && d.tbd.ready
      ? `TBD ${d.tbd.peaks_v.length} pk (max ${d.tbd.max_logit})`
      : `TBD buf ${d.tbd ? d.tbd.frames_buffered : 0}/8`;
  } else if (ov === 'clutter_map') {
    document.getElementById('kAux').textContent = d.cmap_view && d.cmap_view.ready
      ? `CMAP ${d.cmap_view.det_count} det (${d.cmap_view.updates}f)`
      : `CMAP warming...`;
  } else {
    document.getElementById('kAux').textContent = `TBD buf ${d.tbd ? d.tbd.frames_buffered : 0}/8`;
  }
  document.getElementById('kFps').textContent  = `${d.telemetry.cpi_exec_us} µs / ${d.frame_ms.toFixed(0)} ms`;

  // Live Link Budget summary pill & detection-range readout (including cos^1.3(theta) array scan loss)
  const lb = d.link_budget || {};
  if (lb.snr_180km_10dbsm != null) {
    const s180 = lb.snr_180km_10dbsm >= 0 ? `+${lb.snr_180km_10dbsm.toFixed(1)}` : lb.snr_180km_10dbsm.toFixed(1);
    const ld = lb.link_delta_db != null ? `${lb.link_delta_db >= 0 ? '+' : ''}${lb.link_delta_db.toFixed(1)} dB` : '0.0 dB';
    const scLoss = lb.beam_scan_loss_db != null ? `${Number(lb.beam_scan_loss_db).toFixed(2)} dB @ θ=${Number(lb.beam_scan_angle_deg || 0).toFixed(1)}°` : '0.00 dB';
    const sc30 = lb.scan_loss_30deg_db != null ? Number(lb.scan_loss_30deg_db).toFixed(1) : '-1.6';
    const sc45 = lb.scan_loss_45deg_db != null ? Number(lb.scan_loss_45deg_db).toFixed(1) : '-3.9';
    document.getElementById('lbSummaryPill').textContent =
      `Link Δ: ${ld} · Scan cos^1.3(θ): ${scLoss} (30°:${sc30}, 45°:${sc45} dB) · 10 dBsm@180km: ${s180} dB · R_max: ${lb.max_r_10dbsm_km.toFixed(0)} km`;
    document.getElementById('lbRangeReadout').textContent =
      `10 dBsm: ${lb.max_r_10dbsm_km.toFixed(0)} km · 0 dBsm: ${lb.max_r_0dbsm_km.toFixed(0)} km · -10 dBsm: ${lb.max_r_m10dbsm_km.toFixed(0)} km (cos^1.3 θ scan: ${scLoss})`;
  }

  // Live DwellConfig timing, range ambiguity, P95 DC clutter & DC-centered zoner callout strip
  if (dw.pri_us != null) {
    document.getElementById('dwDuty').textContent = `${dw.duty_cycle_pct.toFixed(2)}%`;
    document.getElementById('dwTx').textContent   = `${dw.tau_tx_us.toFixed(1)} µs (blind 0–${dw.r_blind_km.toFixed(2)} km)`;
    document.getElementById('dwIdle').textContent = `${(dw.idle_switch_us != null ? dw.idle_switch_us : 0.93).toFixed(2)} µs`;
    document.getElementById('dwRx').textContent   = `${dw.rx_window_us.toFixed(2)} µs (${dw.rx_samples.toLocaleString()} samp @ ${dw.fs_mhz} MHz)`;
    document.getElementById('dwPri').textContent  = `${dw.pri_us.toFixed(1)} µs PRI · ${dw.cpi_dwell_ms.toFixed(1)} ms CPI`;
    const domStr = dw.first_trip_dominance_db != null ? ` · 1st-trip +${dw.first_trip_dominance_db.toFixed(1)} dB` : '';
    document.getElementById('dwAmb').textContent  =
      `${dw.n_clutter_ambiguities} clutter (hor ${dw.radar_horizon_km.toFixed(0)} km) · ${dw.n_target_ambiguities_180km} @ 180 km${domStr}`;
    document.getElementById('dwCnr').textContent  = `${dw.p95_dc_cnr_db.toFixed(1)} dB`;
    document.getElementById('dwZoner').textContent = dw.zoner_mode === 'off'
      ? 'OFF (full Doppler)'
      : `${dw.zoner_mode.toUpperCase()} ${dw.zoner_full_khz.toFixed(1)} kHz (±${dw.zoner_half_mps.toFixed(1)} m/s · ${dw.zoner_full_mps.toFixed(1)} m/s full · ${dw.zoner_suppressed} gated)`;
    const wEl = document.getElementById('dwWarn');
    if (dw.warnings && dw.warnings.length) {
      wEl.textContent = '⚠ ' + dw.warnings.join(' · ');
      wEl.classList.add('show');
    } else {
      wEl.textContent = '';
      wEl.classList.remove('show');
    }
  }

  // Live Moving-Platform & Coupled IMU Telemetry Strip
  const pl = d.platform || {};
  const platStrip = document.getElementById('platStrip');
  if (platStrip) {
    if (pl.active) {
      platStrip.style.display = '';
      document.getElementById('plFrame').textContent = `${pl.short_label} · ${pl.frame_ref}`;
      document.getElementById('plSpeed').textContent = `${Number(pl.v_own_mps).toLocaleString()} m/s · Alt ${(Number(pl.alt_agl_m) / 1000).toFixed(2)} km`;
      document.getElementById('plSpecG').textContent = `${Number(pl.spec_force_g).toFixed(pl.platform_key === 'leo_satellite' ? 4 : 2)} g (ω=${Number(pl.omega_ib_dps).toFixed(2)} °/s)`;
      document.getElementById('plMlc').textContent = `v_MLC ${Number(pl.v_mlc_true_mps).toFixed(1)} m/s (fold ${Number(pl.v_mlc_fold_mps).toFixed(1)} m/s · ${Number(pl.fd_mlc_khz).toFixed(1)} kHz · ±${Number(pl.mlc_spread_mps).toFixed(1)} m/s)`;
      const mm = String(pl.mocomp_mode || (pl.imu_mocomp_en ? 'taccar' : 'off')).toUpperCase();
      const stapStr = (mm === 'DPCA' || mm === 'STAP') ? ` · ${mm} Cancel +${Number(pl.stap_cancel_gain_db || 0).toFixed(1)} dB` : '';
      const chirpStr = Number(pl.chirp_bw_hz || 0) > 1.0 ? ` · Chirp ${Number(pl.chirp_bw_hz).toFixed(0)} Hz (${Number(pl.chirp_bins_per_cpi).toFixed(1)} bins)` : '';
      document.getElementById('plMocomp').textContent = pl.imu_mocomp_en
        ? `${mm} (${pl.imu_grade}) · Resid ${Number(pl.imu_vel_residual_mps) >= 0 ? '+' : ''}${Number(pl.imu_vel_residual_mps).toFixed(2)} m/s${stapStr} · MTI ${Number(pl.mocomp_cancel_gain_db || 0).toFixed(1)} dB`
        : `OFF — Uncompensated Ridge (Peak @ ${Number(pl.measured_peak_clutter_v_mps || 0).toFixed(1)} m/s)`;
      document.getElementById('plRcm').textContent = `${Number(pl.rcm_bins_per_cpi || 0).toFixed(2)} bins/CPI${chirpStr}`;
    } else {
      platStrip.style.display = 'none';
    }
  }

  // 1. Top-Left Range-Doppler Map (256 x M) — cache decoded zRows per CPI seq for instant local toggles!
  let zRows;
  if (lastDecodedSeq === d.seq && lastDecodedZ) {
    zRows = lastDecodedZ;
  } else {
    zRows = d.rdm.z_u8_b64
      ? decodeRdmU8(d.rdm.z_u8_b64, d.rdm.n_range, d.rdm.m_pulses, d.rdm.zmin, d.rdm.zmax)
      : decodeRdmI16(d.rdm.z_i16_b64, d.rdm.n_range, d.rdm.m_pulses, 0.1);
    lastDecodedSeq = d.seq;
    lastDecodedZ = zRows;
  }

  const useKhz = dispState.dopAxis === 'khz';
  let rdmXAxis = d.rdm.v_mps;
  let zPlot = zRows;
  if (useKhz) {
    const mD = d.rdm.v_mps.length;
    rdmXAxis = new Array(mD);
    for (let j = 0; j < mD; j++) rdmXAxis[j] = velToDopAxis(d.rdm.v_mps[mD - 1 - j], lamM);
    zPlot = zRows.map(row => {
      const rev = new Float32Array(mD);
      for (let j = 0; j < mD; j++) rev[j] = row[mD - 1 - j];
      return rev;
    });
  }
  const zminPlot = dispState.cbarMode === 'locked' ? dispState.cbarMin : d.rdm.zmin;
  const zmaxPlot = dispState.cbarMode === 'locked' ? Math.max(zminPlot + 4.0, dispState.cbarMax) : d.rdm.zmax;

  const trkMatched = d.tracks.filter(t => t.matched !== 'Clutter/Confuser');
  const trkOther   = d.tracks.filter(t => t.matched === 'Clutter/Confuser');
  const visibleTruth = d.truth_now.filter(a => !a.eclipsed);
  const ly = dispState.layers;

  const rdmTraces = [
    {
      type: 'heatmap', z: zPlot, x: rdmXAxis, y: d.rdm.r_km,
      colorscale: PARULA, zmin: zminPlot, zmax: zmaxPlot, zsmooth: false,
      colorbar: { title: 'dB rel. floor', thickness: 14 }
    }
  ];
  if (ly.truth) {
    const vUaRdm = Number(dw.v_ua_mps || 136.3);
    const wrapVel = v => ((((v + vUaRdm) % (2.0 * vUaRdm)) + 2.0 * vUaRdm) % (2.0 * vUaRdm)) - vUaRdm;
    const platVelShift = (pl && pl.active && !pl.imu_mocomp_en) ? Number(pl.v_mlc_true_mps || 0.0) : 0.0;
    rdmTraces.push({
      type: 'scatter', mode: 'markers', name: 'Truth',
      x: visibleTruth.map(a => velToDopAxis(wrapVel((a.v_fold_mps != null ? a.v_fold_mps : a.v_mps) + platVelShift), lamM)),
      y: visibleTruth.map(a => a.r_fold_km != null ? a.r_fold_km : a.r_km),
      text: visibleTruth.map(a => `${a.name} | RCS ${a.rcs_dbsm} dBsm | SNR ${a.snr_db} dB | True R=${a.r_km} km (Trip #${a.trip_num}, folded ${a.r_fold_km} km) | v=${a.v_mps} m/s`),
      marker: { symbol: 'circle-open', size: 15, color: '#FFFFFF', line: { width: 2.5, color: '#FFFFFF' } }
    });
  }
  if (ly.cfar) {
    rdmTraces.push({
      type: 'scatter', mode: 'markers', name: `2D ${d.cfar_name} (${d.cfar_dets.count})`,
      x: d.cfar_dets.v_mps.map(v => velToDopAxis(v, lamM)), y: d.cfar_dets.r_km,
      marker: { symbol: 'triangle-up', size: 7, color: '#FFFFFF', line: { width: 1.0, color: '#161B22' } }
    });
  }
  if (ly.trk) {
    rdmTraces.push({
      type: 'scatter', mode: 'markers+text', name: 'R5F Track Estimate (Target)',
      x: trkMatched.map(t => velToDopAxis(t.vel_mps, lamM)), y: trkMatched.map(t => t.range_km),
      text: trkMatched.map(t => `T${t.id}`), textposition: 'top right',
      textfont: { color: '#FFFFFF', size: 11 },
      marker: { symbol: 'diamond', size: 10, color: '#157F5B', line: { width: 1.5, color: '#FFFFFF' } }
    });
  }
  if (ly.clutTrk) {
    rdmTraces.push({
      type: 'scatter', mode: 'markers', name: 'R5F Track (Clutter / Confuser)',
      x: trkOther.map(t => velToDopAxis(t.vel_mps, lamM)), y: trkOther.map(t => t.range_km),
      marker: { symbol: 'diamond', size: 8, color: '#C84B28', line: { width: 1.2, color: '#FFFFFF' } }
    });
  }
  if (ly.tbd && ov === 'tbd_2p1d' && d.tbd && d.tbd.ready && d.tbd.peaks_v.length) {
    rdmTraces.push({
      type: 'scatter', mode: 'markers', name: `tbd_2p1d_0 Sub-CFAR (${d.tbd.peaks_v.length})`,
      x: d.tbd.peaks_v.map(v => velToDopAxis(v, lamM)), y: d.tbd.peaks_r_km,
      text: d.tbd.peaks_logit.map(l => `tbd_2p1d_0 logit=${l}`),
      marker: { symbol: 'star', size: 13, color: '#F6C437', line: { width: 1.2, color: '#161B22' } }
    });
  }
  const zonerActive = ly.zoner && dw.zoner_mode && dw.zoner_mode !== 'off' && dw.zoner_half_mps > 0;
  const zHalfAxis = useKhz ? (dw.zoner_half_khz || 0) : (dw.zoner_half_mps || 0);
  const rdmShapes = zonerActive ? [
    {
      type: 'rect', xref: 'x', yref: 'paper',
      x0: -zHalfAxis, x1: zHalfAxis, y0: 0, y1: 1,
      fillcolor: dw.zoner_mode === 'blank' ? 'rgba(22,27,34,0.22)' : 'rgba(200,75,40,0.14)',
      line: { color: '#F97316', width: 1.5, dash: 'dash' }
    }
  ] : [];
  if (inspectedCell) {
    const rC = d.rdm.r_km[Math.max(0, Math.min(d.rdm.r_km.length - 1, inspectedCell.rIdx))];
    const xC = velToDopAxis(d.rdm.v_mps[Math.max(0, Math.min(d.rdm.v_mps.length - 1, inspectedCell.dIdx))], lamM);
    rdmShapes.push(
      { type: 'line', xref: 'paper', yref: 'y', x0: 0, x1: 1, y0: rC, y1: rC, line: { color: 'rgba(255,255,255,0.85)', width: 1.2, dash: 'dot' } },
      { type: 'line', xref: 'x', yref: 'paper', x0: xC, x1: xC, y0: 0, y1: 1, line: { color: 'rgba(255,255,255,0.85)', width: 1.2, dash: 'dot' } }
    );
  }
  const rdmAnnots = zonerActive ? [
    {
      x: 0, y: 0.98, xref: 'x', yref: 'paper', yanchor: 'top',
      text: `DC Zoner (${dw.zoner_full_khz.toFixed(1)} kHz → ±${dw.zoner_half_mps.toFixed(1)} m/s)`,
      showarrow: false,
      font: { size: 10.5, color: '#FFFFFF' },
      bgcolor: 'rgba(200,75,40,0.82)', borderpad: 3
    }
  ] : [];
  if (pl && pl.active) {
    const mlcX = pl.imu_mocomp_en
      ? velToDopAxis(-Number(pl.imu_vel_residual_mps || 0), lamM)
      : velToDopAxis(Number(pl.v_mlc_fold_mps || 0), lamM);
    rdmShapes.push({
      type: 'line', xref: 'x', yref: 'paper', x0: mlcX, x1: mlcX, y0: 0, y1: 1,
      line: { color: pl.imu_mocomp_en ? '#34D399' : '#38BDF8', width: 2.0, dash: 'dashdot' }
    });
    const mmLbl = String(pl.mocomp_mode || (pl.imu_mocomp_en ? 'taccar' : 'off')).toUpperCase();
    rdmAnnots.push({
      x: mlcX, y: 0.88, xref: 'x', yref: 'paper', yanchor: 'top',
      text: pl.imu_mocomp_en
        ? `${mmLbl} MLC → 0 m/s${(mmLbl === 'DPCA' || mmLbl === 'STAP') ? ` (+${Number(pl.stap_cancel_gain_db || 0).toFixed(0)} dB null)` : ` (resid ${Number(pl.imu_vel_residual_mps || 0).toFixed(2)} m/s)`}`
        : `MLC Ridge (${Number(pl.v_mlc_fold_mps || 0).toFixed(1)} m/s)`,
      showarrow: false,
      font: { size: 10, color: '#FFFFFF' },
      bgcolor: pl.imu_mocomp_en ? 'rgba(21,127,91,0.88)' : 'rgba(14,165,233,0.88)', borderpad: 3
    });
  }

  Plotly.react('plotRdm', rdmTraces, {
    title: {
      text: `${d.site_geo ? d.site_geo.short_label : d.site_label} @ ${d.cfg.el_deg.toFixed(1)}° — ${d.rdm.n_range}×${cohM} (${winLabel}) · P95 DC=${(dw.p95_dc_cnr_db||0).toFixed(1)} dB · Click for 1D Cuts`,
      font: { size: 12.0, color: '#161B22' }, y: 0.985
    },
    paper_bgcolor: '#FFFFFF', plot_bgcolor: '#FFFFFF', font: { color: '#161B22' },
    xaxis: {
      title: useKhz ? 'Doppler Shift f_d (kHz) [Outbound < 0 | Inbound > 0]' : 'Radial Velocity v_r (m/s) [Inbound < 0 | Outbound > 0]',
      gridcolor: '#E8E5DD'
    },
    yaxis: { title: `RX Range (km) [R_ua=${(dw.r_ua_km||5).toFixed(1)} km]`, gridcolor: '#E8E5DD' },
    shapes: rdmShapes,
    annotations: rdmAnnots,
    margin: { l: 58, r: 14, t: 68, b: 46 },
    legend: { orientation: 'h', x: 0, y: 1.02, yanchor: 'bottom', bgcolor: 'rgba(255,255,255,0.0)', font: { color: '#161B22', size: 10.5 } }
  }, PLOT_CFG);

  if (!rdmClickBound) {
    const rdmDiv = document.getElementById('plotRdm');
    if (rdmDiv && typeof rdmDiv.on === 'function') {
      rdmDiv.on('plotly_click', ev => {
        if (!ev || !ev.points || !ev.points.length || !lastFrameData) return;
        const pt = ev.points[0];
        const lamCur = Number((lastFrameData.dwell && lastFrameData.dwell.wavelength_m) || 0.018169);
        const vClicked = dopAxisToVel(Number(pt.x), lamCur);
        const rClicked = Number(pt.y);
        inspectedCell = {
          rIdx: findNearestIdx(lastFrameData.rdm.r_km, rClicked),
          dIdx: findNearestIdx(lastFrameData.rdm.v_mps, vClicked)
        };
        renderFrame(lastFrameData);
      });
      rdmClickBound = true;
    }
  }
  render1DCuts(d, zRows);

  // 1B. Optional Side-by-Side Sub-CFAR tbd_2p1d_0 Heatmap or Adaptive Clutter-Map Ratio Heatmap
  if (ov === 'tbd_2p1d') {
    if (d.tbd && d.tbd.ready) {
      const zTbd = decodeRdmI16(d.tbd.z_i16_b64, d.tbd.n_range, d.tbd.m_doppler, 0.01);
      Plotly.react('plotAux', [
        {
          type: 'heatmap', z: zTbd, x: d.tbd.v_mps, y: d.tbd.r_km,
          colorscale: PARULA, zmin: d.tbd.zmin, zmax: d.tbd.zmax, zsmooth: false,
          colorbar: { title: 'Logit (Q6.10)', thickness: 13 }
        },
        {
          type: 'scatter', mode: 'markers', name: 'Truth',
          x: visibleTruth.map(a => a.v_fold_mps != null ? a.v_fold_mps : a.v_mps),
          y: visibleTruth.map(a => a.r_fold_km != null ? a.r_fold_km : a.r_km),
          marker: { symbol: 'circle-open', size: 14, color: '#FFFFFF', line: { width: 2.2, color: '#FFFFFF' } }
        },
        {
          type: 'scatter', mode: 'markers', name: `TBD Peaks (${d.tbd.peaks_v.length})`,
          x: d.tbd.peaks_v, y: d.tbd.peaks_r_km,
          text: d.tbd.peaks_logit.map(l => `logit=${l}`),
          marker: { symbol: 'star', size: 11, color: '#F6C437', line: { width: 1.0, color: '#161B22' } }
        }
      ], {
        title: { text: `tbd_2p1d_0 Live 8-CPI Sub-CFAR Logit Heatmap (64×64 · thr>${d.cfg.tbd_logit_thresh} · max=${d.tbd.max_logit})`, font: { size: 13, color: '#161B22' } },
        paper_bgcolor: '#FFFFFF', plot_bgcolor: '#FFFFFF', font: { color: '#161B22' },
        xaxis: { title: 'Radial Velocity v_r (m/s)', gridcolor: '#E8E5DD' },
        yaxis: { title: 'Range (km)', gridcolor: '#E8E5DD' },
        margin: { l: 55, r: 14, t: 40, b: 48 },
        legend: { x: 0.01, y: 0.99, bgcolor: 'rgba(22,27,34,0.78)', font: { color: '#FFFFFF', size: 10.5 } }
      }, PLOT_CFG);
    } else {
      Plotly.react('plotAux', [], {
        title: { text: `tbd_2p1d_0 Buffering 8-CPI Window (${d.tbd ? d.tbd.frames_buffered : 0} / 8)...`, font: { size: 13, color: '#5C6778' } },
        paper_bgcolor: '#FFFFFF', plot_bgcolor: '#FFFFFF', font: { color: '#161B22' },
        xaxis: { visible: false }, yaxis: { visible: false }
      }, PLOT_CFG);
    }
  } else if (ov === 'clutter_map' && d.cmap_view && d.cmap_view.ready) {
    const zCm = decodeRdmI16(d.cmap_view.z_i16_b64, d.cmap_view.n_range, d.cmap_view.m_doppler, 0.1);
    Plotly.react('plotAux', [
      {
        type: 'heatmap', z: zCm, x: d.cmap_view.v_mps, y: d.cmap_view.r_km,
        colorscale: PARULA, zmin: d.cmap_view.zmin, zmax: d.cmap_view.zmax, zsmooth: false,
        colorbar: { title: 'P / M(k-1) dB', thickness: 13 }
      },
      {
        type: 'scatter', mode: 'markers', name: 'Truth',
        x: visibleTruth.map(a => a.v_fold_mps != null ? a.v_fold_mps : a.v_mps),
        y: visibleTruth.map(a => a.r_fold_km != null ? a.r_fold_km : a.r_km),
        marker: { symbol: 'circle-open', size: 14, color: '#FFFFFF', line: { width: 2.2, color: '#FFFFFF' } }
      }
    ], {
      title: { text: `Adaptive Clutter-Map Ratio P / M(k-1) (β=${d.cfg.cmap_beta} · thr=${d.cfg.cmap_thresh} · ${d.cmap_view.updates} CPIs)`, font: { size: 13, color: '#161B22' } },
      paper_bgcolor: '#FFFFFF', plot_bgcolor: '#FFFFFF', font: { color: '#161B22' },
      xaxis: { title: 'Radial Velocity v_r (m/s)', gridcolor: '#E8E5DD' },
      yaxis: { title: 'Range (km)', gridcolor: '#E8E5DD' },
      margin: { l: 55, r: 14, t: 40, b: 48 },
      legend: { x: 0.01, y: 0.99, bgcolor: 'rgba(22,27,34,0.78)', font: { color: '#FFFFFF', size: 10.5 } }
    }, PLOT_CFG);
  }

  // 2. Lower-Left: 2D Ground-Plane Surveillance Map (0–200 km Long-Range Real-DEM, or 0–5 km EchoGen)
  const isEcho = d.cfg.site === 'echo_gen';
  const rBlindKm = Number((dw && dw.r_blind_km) || 1.50);
  const rEndKm = Number(d.rdm.r_end_km || 4.92);
  const survMaxKm = isEcho ? Math.max(5.0, rEndKm) : 200.0;
  const arcAng = [];
  for (let a = -30; a <= 30; a += 2) arcAng.push(a * Math.PI / 180);
  const ring100X = arcAng.map(a => 100.0 * Math.sin(a)), ring100Y = arcAng.map(a => 100.0 * Math.cos(a));
  const ring180X = arcAng.map(a => 180.0 * Math.sin(a)), ring180Y = arcAng.map(a => 180.0 * Math.cos(a));
  const maxX     = arcAng.map(a => survMaxKm * Math.sin(a)), maxY = arcAng.map(a => survMaxKm * Math.cos(a));

  const trkHistM_x = [], trkHistM_y = [], trkHistC_x = [], trkHistC_y = [];
  d.hist_tracks.forEach(h => h.tracks.forEach(tr => {
    if (tr.matched) { trkHistM_x.push(tr.x_km); trkHistM_y.push(tr.y_km); }
    else { trkHistC_x.push(tr.x_km); trkHistC_y.push(tr.y_km); }
  }));

  const mapSel = document.getElementById('selMap').value || (d.cfg && d.cfg.map_style) || 'satellite';
  const geo = d.site_geo || null;
  const useMap = Boolean(geo) && mapSel !== 'none' && mapSel !== 'grid';
  const curTrajMode = useMap ? 'map' : 'xy';
  const mapSig = `${d.cfg.site}|${mapSel}|${survMaxKm.toFixed(0)}`;
  const forceMapUpdate = mapSig !== lastMapSig || lastTrajMode !== curTrajMode;
  const skipMapForGesture = !forceMapUpdate && useMap && (mapPointerDown || performance.now() < mapInteractingUntil);

  if (!skipMapForGesture) {
    lastMapSig = mapSig;
    if (lastTrajMode !== null && lastTrajMode !== curTrajMode) {
      Plotly.purge('plotTraj2D');
    }
    lastTrajMode = curTrajMode;
  }

  if (skipMapForGesture) {
    // Defer map redraw while user is actively panning/zooming for smooth 60fps map feel
  } else if (useMap) {
    const isSat = mapSel === 'satellite';
    const plotlyMapStyle = isSat ? 'white-bg' : (mapSel === 'carto-positron' || mapSel === 'carto' ? 'carto-positron' : 'open-street-map');
    const colAc1 = isSat ? '#60A5FA' : '#1E4D8C';
    const colAc2 = isSat ? '#D8B4FE' : '#7A4B94';
    const colTrk = isSat ? '#34D399' : '#157F5B';
    const colClut = isSat ? '#FB923C' : '#C84B28';
    const colArc = isSat ? 'rgba(248,250,252,0.72)' : '#64748B';
    const colEdge = isSat ? 'rgba(248,250,252,0.55)' : '#94A3B8';

    const fovX = [0, ...maxX, 0];
    const fovY = [0, ...maxY, 0];
    const fovLL = mapPts(fovX, fovY, geo);
    const ring100LL = mapPts(ring100X, ring100Y, geo);
    const ring180LL = mapPts(ring180X, ring180Y, geo);
    const plan0LL = mapPts(d.planned_paths[0].x_km, d.planned_paths[0].y_km, geo);
    const plan1LL = mapPts(d.planned_paths[1].x_km, d.planned_paths[1].y_km, geo);
    const hist0LL = mapPts(d.hist_truth[0].map(p => p.x_km), d.hist_truth[0].map(p => p.y_km), geo);
    const hist1LL = mapPts(d.hist_truth[1].map(p => p.x_km), d.hist_truth[1].map(p => p.y_km), geo);
    const trkMLL  = mapPts(trkHistM_x, trkHistM_y, geo);
    const acNowLL = mapPts(d.truth_now.map(a => a.x_km), d.truth_now.map(a => a.y_km), geo);
    const tkNowLL = mapPts(trkMatched.map(t => t.x_km), trkMatched.map(t => t.y_km), geo);
    const centerLL = xyToLatLon(0.0, 0.48 * survMaxKm, geo);

    const mapTraces = [
      {
        type: 'scattermap', mode: 'lines', name: `200 km FOV Sector`,
        lat: fovLL.lat, lon: fovLL.lon,
        line: { color: colEdge, width: 1.6 },
        fill: 'toself', fillcolor: isSat ? 'rgba(56,189,248,0.10)' : 'rgba(30,77,140,0.06)',
        hoverinfo: 'skip'
      },
      {
        type: 'scattermap', mode: 'lines', name: '100 km Ring',
        lat: ring100LL.lat, lon: ring100LL.lon,
        line: { color: colArc, width: 1.3 }, hoverinfo: 'skip'
      },
      {
        type: 'scattermap', mode: 'lines', name: '180 km Design Range',
        lat: ring180LL.lat, lon: ring180LL.lon,
        line: { color: '#F6C437', width: 1.8 }, hoverinfo: 'skip'
      },
      {
        type: 'scattermap', mode: 'lines', name: 'AC1 Planned Path',
        lat: plan0LL.lat, lon: plan0LL.lon,
        line: { color: colAc1, width: 1.6 }, opacity: 0.55, hoverinfo: 'skip'
      },
      {
        type: 'scattermap', mode: 'lines', name: 'AC2 Planned Path',
        lat: plan1LL.lat, lon: plan1LL.lon,
        line: { color: colAc2, width: 1.6 }, opacity: 0.55, hoverinfo: 'skip'
      },
      {
        type: 'scattermap', mode: 'lines', name: 'AC1 Recent Truth',
        lat: hist0LL.lat, lon: hist0LL.lon,
        line: { color: colAc1, width: 3.5 }
      },
      {
        type: 'scattermap', mode: 'lines', name: 'AC2 Recent Truth',
        lat: hist1LL.lat, lon: hist1LL.lon,
        line: { color: colAc2, width: 3.5 }
      },
      {
        type: 'scattermap', mode: 'markers', name: 'R5F Track Trail (Unwrapped)',
        lat: trkMLL.lat, lon: trkMLL.lon,
        marker: { size: 6, color: colTrk, opacity: 0.70 }
      },
      {
        type: 'scattermap', mode: 'markers+text', name: 'Aircraft Now (Truth)',
        lat: acNowLL.lat, lon: acNowLL.lon,
        text: d.truth_now.map(a => `${a.name.split(' ')[0]} (${a.r_km.toFixed(0)} km)`),
        hovertext: d.truth_now.map(a => `${a.name}: R=${a.r_km} km, RCS=${a.rcs_dbsm} dBsm, SNR=${a.snr_db} dB, v=${a.v_mps} m/s`),
        textposition: 'top left',
        textfont: { size: 11, color: isSat ? '#FFFFFF' : '#161B22' },
        marker: { size: 13, color: colAc1 }
      },
      {
        type: 'scattermap', mode: 'markers', name: 'R5F Track Estimate Now',
        lat: tkNowLL.lat, lon: tkNowLL.lon,
        hovertext: trkMatched.map(t => `T${t.id} (${t.status}): True R=${t.true_range_km} km (Trip #${t.trip_num}), v=${t.vel_mps} m/s`),
        marker: { size: 11, color: colTrk }
      },
      ...(ly.mofn && d.mofn && d.mofn.active && d.mofn.resolved && d.mofn.resolved.length ? [{
        type: 'scattermap', mode: 'markers+text', name: `M-of-N Disambiguated (${d.mofn.m_required}/${d.mofn.n_schedule})`,
        lat: mapPts(d.mofn.resolved.map(m => m.x_km), d.mofn.resolved.map(m => m.y_km), geo).lat,
        lon: mapPts(d.mofn.resolved.map(m => m.x_km), d.mofn.resolved.map(m => m.y_km), geo).lon,
        text: d.mofn.resolved.map(m => `M${m.id} (${m.votes}/${m.n_schedule})`),
        hovertext: d.mofn.resolved.map(m => `M${m.id} [${m.votes}/${m.n_schedule}]: R=${m.range_km} km, v=${m.vel_mps} m/s (${m.matched})`),
        textposition: 'bottom right',
        textfont: { size: 10.5, color: isSat ? '#FDE047' : '#92400E' },
        marker: { size: 13, color: '#F59E0B' }
      }] : []),
      {
        type: 'scattermap', mode: 'markers+text', name: 'Radar Site',
        lat: [geo.lat], lon: [geo.lon],
        text: [`${geo.short_label} (${geo.look_az_deg}°)`],
        textposition: 'bottom center',
        textfont: { size: 11, color: isSat ? '#FEF08A' : '#8F2B10' },
        marker: { size: 13, color: '#C84B28' }
      }
    ];

    const mapLayoutObj = {
      center: { lat: centerLL[0], lon: centerLL[1] },
      zoom: 7.3,
      style: plotlyMapStyle,
    };
    if (isSat) {
      mapLayoutObj.layers = [
        {
          sourcetype: 'raster',
          below: 'traces',
          source: ['https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}'],
          attribution: 'ESRI World Imagery'
        },
        {
          sourcetype: 'raster',
          below: 'traces',
          opacity: 0.72,
          source: ['https://services.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}']
        }
      ];
    }

    if (isChartVis('plotTraj2D')) Plotly.react('plotTraj2D', mapTraces, {
      title: {
        text: `2D Map (0–200 km): ${geo.short_label} (Az ${geo.look_az_deg.toFixed(0)}°)`,
        font: { size: 12.2, color: '#161B22' }
      },
      paper_bgcolor: '#FFFFFF',
      font: { color: '#161B22' },
      map: mapLayoutObj,
      uirevision: `${d.cfg.site}|${mapSel}`,
      margin: { l: 6, r: 6, t: 34, b: 48 },
      legend: {
        orientation: 'h', x: 0, y: -0.02, yanchor: 'top',
        font: { size: 9.6, color: '#161B22' },
        bgcolor: 'rgba(255,255,255,0.92)'
      }
    }, PLOT_CFG);
  } else {
    const xHalf = isEcho ? 1.5 : 85.0;
    const traj2dTraces = [
      { type: 'scatter', mode: 'lines', name: `${survMaxKm.toFixed(0)} km FOV Edge`, x: maxX, y: maxY, line: { color: '#CBD5E1', width: 1.4, dash: 'dot' } },
      { type: 'scatter', mode: 'lines', name: 'AC1 Planned Path', x: d.planned_paths[0].x_km, y: d.planned_paths[0].y_km, line: { color: '#1E4D8C', width: 1.5, dash: 'dash' } },
      { type: 'scatter', mode: 'lines', name: 'AC2 Planned Path', x: d.planned_paths[1].x_km, y: d.planned_paths[1].y_km, line: { color: '#7A4B94', width: 1.5, dash: 'dash' } },
      { type: 'scatter', mode: 'lines', name: 'AC1 Recent Truth', x: d.hist_truth[0].map(p => p.x_km), y: d.hist_truth[0].map(p => p.y_km), line: { color: '#1E4D8C', width: 3.0 } },
      { type: 'scatter', mode: 'lines', name: 'AC2 Recent Truth', x: d.hist_truth[1].map(p => p.x_km), y: d.hist_truth[1].map(p => p.y_km), line: { color: '#7A4B94', width: 3.0 } },
      { type: 'scatter', mode: 'markers', name: 'R5F Track Trail (Matched)', x: trkHistM_x, y: trkHistM_y, marker: { size: 5, color: 'rgba(21,127,91,0.65)' } },
      {
        type: 'scatter', mode: 'markers+text', name: 'Aircraft Now (Truth)',
        x: d.truth_now.map(a => a.x_km), y: d.truth_now.map(a => a.y_km),
        text: d.truth_now.map(a => a.name.split(' ')[0]), textposition: 'top left',
        marker: { symbol: 'triangle-up', size: 13, color: '#1E4D8C', line: { width: 1.5, color: '#FFFFFF' } }
      },
      {
        type: 'scatter', mode: 'markers', name: 'R5F Track Estimate Now',
        x: trkMatched.map(t => t.x_km), y: trkMatched.map(t => t.y_km),
        marker: { symbol: 'diamond', size: 11, color: '#157F5B', line: { width: 1.5, color: '#FFFFFF' } }
      },
      ...(ly.mofn && d.mofn && d.mofn.active && d.mofn.resolved && d.mofn.resolved.length ? [{
        type: 'scatter', mode: 'markers+text', name: `M-of-N Disambiguated (${d.mofn.m_required}/${d.mofn.n_schedule})`,
        x: d.mofn.resolved.map(m => m.x_km), y: d.mofn.resolved.map(m => m.y_km),
        text: d.mofn.resolved.map(m => `M${m.id}`), textposition: 'bottom right',
        marker: { symbol: 'star', size: 13, color: '#F59E0B', line: { width: 1.2, color: '#161B22' } }
      }] : []),
      {
        type: 'scatter', mode: 'markers', name: 'Radar Site (0,0)',
        x: [0], y: [0], marker: { symbol: 'star', size: 12, color: '#C84B28' }
      }
    ];
    Plotly.react('plotTraj2D', traj2dTraces, {
      title: { text: `2D Ground-Plane Trajectory (0–${survMaxKm.toFixed(0)} km)`, font: { size: 13, color: '#161B22' } },
      paper_bgcolor: '#FFFFFF', plot_bgcolor: '#FFFFFF', font: { color: '#161B22' },
      xaxis: { title: 'Crossrange (km)', range: [-xHalf, xHalf], gridcolor: '#E8E5DD', zerolinecolor: '#CBD5E1' },
      yaxis: { title: 'Downrange (km)', range: [0, survMaxKm], gridcolor: '#E8E5DD' },
      margin: { l: 55, r: 12, t: 38, b: 46 },
      legend: { font: { size: 10 }, x: 0.01, y: 0.99, bgcolor: 'rgba(255,255,255,0.85)' }
    }, PLOT_CFG);
  }

  // 3. Upper-Right Companion: Target Az/El Skyplot (Above Horizon from Radar Mechanical Boresight)
  const mechTilt = Number((d.cfg && d.cfg.mech_tilt_deg != null) ? d.cfg.mech_tilt_deg : 0.2);
  const beamEl = Number((d.cfg && d.cfg.el_deg != null) ? d.cfg.el_deg : 2.0);
  const bwAz = Number((geo && geo.az_beamwidth_deg) || 4.6);
  const bwEl = 4.6;
  const azElTraces = [];

  // Real-DEM 360-deg terrain skyline (horizon masking profile)
  if (geo && Array.isArray(geo.horizon_az_deg) && geo.horizon_az_deg.length) {
    const hAz = geo.horizon_az_deg;
    const hEl = geo.horizon_el_deg || hAz.map(() => 0.0);
    const polyAz = [hAz[0], ...hAz, hAz[hAz.length - 1]];
    const polyEl = [-3.0, ...hEl, -3.0];
    azElTraces.push({
      type: 'scatter', mode: 'lines', name: 'DEM Terrain Skyline',
      x: polyAz, y: polyEl, fill: 'toself', fillcolor: 'rgba(100,116,139,0.20)',
      line: { color: '#64748B', width: 1.6 },
      hovertemplate: 'DEM Horizon<br>ΔAz: %{x:.0f}°<br>El: %{y:.2f}°<extra></extra>'
    });
  }

  // Electronic scan 3-dB beam footprint centered at (ΔAz = 0°, El = beamEl)
  const beamPts = 48;
  const beamX = [], beamY = [];
  for (let k = 0; k <= beamPts; k++) {
    const th = (2 * Math.PI * k) / beamPts;
    beamX.push(Number((0.5 * bwAz * Math.cos(th)).toFixed(2)));
    beamY.push(Number((beamEl + 0.5 * bwEl * Math.sin(th)).toFixed(2)));
  }
  azElTraces.push({
    type: 'scatter', mode: 'lines', name: `E-Scan Beam (${beamEl.toFixed(1)}° El, ${bwAz.toFixed(1)}° BW)`,
    x: beamX, y: beamY, fill: 'toself', fillcolor: 'rgba(30,77,140,0.09)',
    line: { color: '#1E4D8C', width: 1.3, dash: 'dot' },
    hoverinfo: 'name'
  });

  // Planned Az/El trajectories & recent trails + monopulse angle measurements
  const acColors = ['#1E4D8C', '#7A4B94'];
  const acMeasColors = ['rgba(30,77,140,0.45)', 'rgba(122,75,148,0.45)'];
  for (let i = 0; i < 2; i++) {
    const pp = d.planned_paths && d.planned_paths[i];
    if (ly.truth && pp && pp.az_deg && pp.el_hor_deg) {
      azElTraces.push({
        type: 'scatter', mode: 'lines', name: `AC${i + 1} Planned Az/El`,
        x: pp.az_deg, y: pp.el_hor_deg,
        line: { color: acColors[i], width: 1.4, dash: 'dash' },
        hoverinfo: 'skip'
      });
    }
    const ht = (d.hist_truth && d.hist_truth[i]) || [];
    if (ly.truth && ht.length) {
      azElTraces.push({
        type: 'scatter', mode: 'lines', name: `AC${i + 1} Trail`,
        x: ht.map(p => p.az_deg), y: ht.map(p => p.el_hor_deg),
        line: { color: acColors[i], width: 2.8 },
        hovertemplate: `AC${i + 1} Truth<br>ΔAz: %{x:.2f}°<br>El (hor): %{y:.2f}°<extra></extra>`
      });
    }
    const hm = (d.hist_meas && d.hist_meas[i]) || [];
    if (ly.cfar && hm.length) {
      azElTraces.push({
        type: 'scatter', mode: 'markers', name: `AC${i + 1} Monopulse Meas`,
        x: hm.map(p => p.az_deg), y: hm.map(p => p.el_hor_deg),
        marker: { size: 4.5, color: acMeasColors[i] },
        hovertemplate: `AC${i + 1} Monopulse<br>ΔAz: %{x:.2f}°<br>El (hor): %{y:.2f}°<extra></extra>`
      });
    }
  }

  if (ly.truth && d.truth_now && d.truth_now.length) {
    azElTraces.push({
      type: 'scatter', mode: 'markers+text', name: 'Aircraft Now (Truth)',
      x: d.truth_now.map(a => a.az_deg),
      y: d.truth_now.map(a => a.el_hor_deg),
      text: d.truth_now.map(a => `${a.name.split(' ')[0]} (${a.el_hor_deg.toFixed(1)}°)`),
      hovertext: d.truth_now.map(a =>
        `${a.name}<br>ΔAz (from mech boresight): ${a.az_deg >= 0 ? '+' : ''}${a.az_deg.toFixed(2)}°` +
        `<br>El above horizon: ${a.el_hor_deg >= 0 ? '+' : ''}${a.el_hor_deg.toFixed(2)}°` +
        `<br>ΔEl vs ${mechTilt >= 0 ? '+' : ''}${mechTilt.toFixed(1)}° array boresight: ${a.el_bore_deg >= 0 ? '+' : ''}${a.el_bore_deg.toFixed(2)}°` +
        `<br>Scan Angle θ: ${Number(a.scan_angle_deg || 0).toFixed(1)}° · 2-Way cos^1.3(θ) Loss: ${Number(a.scan_loss_db || 0).toFixed(2)} dB` +
        `<br>Slant Range: ${a.r_km.toFixed(1)} km · Alt: ${a.alt_km.toFixed(2)} km MSL · SNR: ${a.snr_db.toFixed(1)} dB`
      ),
      hoverinfo: 'text',
      textposition: d.truth_now.map((_, idx) => (idx === 0 ? 'top left' : 'bottom right')),
      textfont: { size: 10.5, color: '#161B22' },
      marker: { symbol: 'triangle-up', size: 12, color: acColors.slice(0, d.truth_now.length), line: { width: 1.5, color: '#FFFFFF' } }
    });
  }

  // R5F Monopulse-tracked Az/El estimates
  if (ly.trk && trkMatched.length) {
    azElTraces.push({
      type: 'scatter', mode: 'markers', name: 'R5F Monopulse Track Est',
      x: trkMatched.map(t => t.az_est_deg),
      y: trkMatched.map(t => t.el_est_deg),
      hovertext: trkMatched.map(t =>
        `T${t.id} (${t.matched})<br>Est Az: ${Number(t.az_est_deg).toFixed(2)}° · Est El: ${Number(t.el_est_deg).toFixed(2)}°` +
        `<br>3D Pos Err: ${t.err_3d_m != null ? t.err_3d_m.toFixed(1) + ' m' : '--'} · 3D RMSE: ${t.rmse_3d_m != null ? t.rmse_3d_m.toFixed(1) + ' m' : '--'}`
      ),
      hoverinfo: 'text',
      marker: { symbol: 'diamond', size: 10, color: '#157F5B', line: { width: 1.4, color: '#FFFFFF' } }
    });
  }

  // Phased-array mechanical boresight marker at (ΔAz = 0.0°, El = +0.2°)
  azElTraces.push({
    type: 'scatter', mode: 'markers', name: `Array Mech Boresight (0°, ${mechTilt >= 0 ? '+' : ''}${mechTilt.toFixed(1)}°)`,
    x: [0.0], y: [mechTilt],
    marker: { symbol: 'cross-thin', size: 14, color: '#C84B28', line: { width: 2.2, color: '#C84B28' } },
    hovertemplate: `Phased Array Mechanical Boresight<br>ΔAz: 0.0° (True Az ${geo ? geo.look_az_deg.toFixed(0) : 0}°)<br>Mech Tilt: ${mechTilt >= 0 ? '+' : ''}${mechTilt.toFixed(2)}° above horizon<extra></extra>`
  });

  let maxElSeen = Math.max(beamEl + 4.0, mechTilt + 6.0, 10.0);
  (d.truth_now || []).forEach(a => { if (a.el_hor_deg != null) maxElSeen = Math.max(maxElSeen, a.el_hor_deg + 2.5); });
  if (geo && Array.isArray(geo.horizon_el_deg)) {
    geo.horizon_el_deg.forEach(e => { maxElSeen = Math.max(maxElSeen, e + 3.0); });
  }
  const elYMax = Math.ceil(Math.min(Math.max(maxElSeen, 10.0), 45.0));

  if (isChartVis('plotAzEl')) Plotly.react('plotAzEl', azElTraces, {
    title: {
      text: `Az/El Skyplot (Az ${geo ? geo.look_az_deg.toFixed(0) : 0}° · Tilt ${mechTilt >= 0 ? '+' : ''}${mechTilt.toFixed(1)}°)`,
      x: 0.01, xanchor: 'left',
      font: { size: 12.2, color: '#161B22' }
    },
    paper_bgcolor: '#FFFFFF', plot_bgcolor: '#FFFFFF', font: { color: '#161B22' },
    xaxis: { title: 'Azimuth from Mech Boresight ΔAz (deg)', range: [-35, 35], gridcolor: '#E8E5DD', zeroline: false },
    yaxis: { title: 'Elevation Above Horizon (deg)', range: [-2.5, elYMax], gridcolor: '#E8E5DD', zeroline: false },
    shapes: [
      { type: 'line', xref: 'paper', yref: 'y', x0: 0, x1: 1, y0: 0.0, y1: 0.0, line: { color: '#475569', width: 1.3, dash: 'dot' } },
      { type: 'line', xref: 'paper', yref: 'y', x0: 0, x1: 1, y0: mechTilt, y1: mechTilt, line: { color: '#C84B28', width: 1.5, dash: 'dash' } },
      { type: 'line', xref: 'x', yref: 'paper', x0: 0.0, x1: 0.0, y0: 0, y1: 1, line: { color: '#94A3B8', width: 1.1, dash: 'dot' } }
    ],
    annotations: [
      { xref: 'paper', yref: 'y', x: 0.99, y: mechTilt, xanchor: 'right', yanchor: 'bottom', text: `Array Mech Boresight (${mechTilt >= 0 ? '+' : ''}${mechTilt.toFixed(1)}°)`, showarrow: false, font: { size: 9.8, color: '#C84B28' }, bgcolor: 'rgba(255,255,255,0.82)' },
      { xref: 'paper', yref: 'y', x: 0.01, y: 0.0, xanchor: 'left', yanchor: 'top', text: 'Local Horizon (0.0°)', showarrow: false, font: { size: 9.5, color: '#475569' }, bgcolor: 'rgba(255,255,255,0.78)' }
    ],
    margin: { l: 54, r: 14, t: 40, b: 44 },
    legend: { orientation: 'h', y: -0.22, x: 0, font: { size: 9.6 } }
  }, PLOT_CFG);

  // Update 5D Measurables badge
  const measBadge = document.getElementById('meas5dBadge');
  if (measBadge) {
    const dElSteer = beamEl - mechTilt;
    const altStr = (geo && geo.radar_alt_msl_m != null) ? ` · Site Alt: ${Number(geo.radar_alt_msl_m).toFixed(0)} m MSL` : '';
    measBadge.textContent = `Array Mech Tilt: ${mechTilt >= 0 ? '+' : ''}${mechTilt.toFixed(1)}° · E-Scan: ${beamEl.toFixed(1)}° (ΔEl ${dElSteer >= 0 ? '+' : ''}${dElSteer.toFixed(1)}°)${altStr}`;
  }

  // 4. All 5D Radar Measurables vs. Time (Range, Velocity, Azimuth, Elevation, SNR)
  const cfar_t = [], cfar_r = [], tbd_t = [], tbd_r = [];
  d.hist_cfar_r.forEach(h => h.r_km.forEach(r => { cfar_t.push(h.t); cfar_r.push(r); }));
  (d.hist_tbd_r || []).forEach(h => h.r_km.forEach(r => { tbd_t.push(h.t); tbd_r.push(r); }));
  const rtM_t = [], rtM_r = [], rtM_vt = [], rtM_v = [], rtM_at = [], rtM_az = [], rtM_el = [], rtImm_t = [], rtImm_r = [], rtImm_vt = [], rtImm_v = [], rtC_t = [], rtC_r = [];
  d.hist_tracks.forEach(h => h.tracks.forEach(tr => {
    if (tr.matched) {
      rtM_t.push(h.t); rtM_r.push(tr.r_km);
      if (tr.v_mps != null) { rtM_vt.push(h.t); rtM_v.push(tr.v_mps); }
      if (tr.az_est_deg != null && tr.el_est_deg != null) {
        rtM_at.push(h.t); rtM_az.push(tr.az_est_deg); rtM_el.push(tr.el_est_deg);
      }
      if (tr.imm_r_km !== null) {
        rtImm_t.push(h.t); rtImm_r.push(tr.imm_r_km);
        if (tr.imm_v_mps != null) { rtImm_vt.push(h.t); rtImm_v.push(tr.imm_v_mps); }
      }
    } else {
      rtC_t.push(h.t); rtC_r.push(tr.r_km);
    }
  }));

  const mn_t = [], mn_r = [], mn_vt = [], mn_v = [], mn_gt = [], mn_gr = [];
  if (ly.mofn && d.hist_mofn && d.hist_mofn.length) {
    d.hist_mofn.forEach(h => (h.targets || []).forEach(m => {
      if (m.matched) {
        mn_t.push(h.t); mn_r.push(m.r_km);
        if (m.v_mps != null) { mn_vt.push(h.t); mn_v.push(m.v_mps); }
      }
      else { mn_gt.push(h.t); mn_gr.push(m.r_km); }
    }));
  }
  const utr_t = [], utr_r = [], utr_v = [];
  if (ly.mofn && d.hist_mofn_tracks && d.hist_mofn_tracks.length) {
    d.hist_mofn_tracks.forEach(h => (h.tracks || []).forEach(u => {
      if (u.confirmed || u.matched) {
        utr_t.push(h.t); utr_r.push(u.r_km); utr_v.push(u.v_mps);
      }
    }));
  }

  // 4.1 Slant Range R(t) (km)
  const trajRtTraces = [
    { type: 'scatter', mode: 'lines', name: 'AC1 True R', x: d.hist_truth[0].map(p => p.t), y: d.hist_truth[0].map(p => p.r_km), line: { color: '#1E4D8C', width: 2.4, dash: 'dash' } },
    { type: 'scatter', mode: 'lines', name: 'AC2 True R', x: d.hist_truth[1].map(p => p.t), y: d.hist_truth[1].map(p => p.r_km), line: { color: '#7A4B94', width: 2.4, dash: 'dash' } },
    { type: 'scatter', mode: 'markers', name: 'R5F Split-KNet', x: rtM_t, y: rtM_r, marker: { symbol: 'diamond', size: 6.5, color: '#157F5B' } },
    { type: 'scatter', mode: 'markers', name: 'R5F IMM', x: rtImm_t, y: rtImm_r, marker: { symbol: 'square-open', size: 8, color: '#C48A14', line: { width: 1.5 } } },
  ];
  if (isEcho || rEndKm >= 50.0) {
    trajRtTraces.unshift({ type: 'scatter', mode: 'markers', name: `${d.cfar_name} Hits`, x: cfar_t, y: cfar_r, marker: { size: 3.8, color: 'rgba(148,163,184,0.55)' } });
  }
  if (rtC_t.length) {
    trajRtTraces.push({ type: 'scatter', mode: 'markers', name: 'Clutter Trks', x: rtC_t, y: rtC_r, marker: { symbol: 'x', size: 5.5, color: '#C84B28' } });
  }
  if (tbd_t.length) {
    trajRtTraces.push({ type: 'scatter', mode: 'markers', name: 'TBD Peaks', x: tbd_t, y: tbd_r, marker: { symbol: 'star', size: 7.5, color: '#F6C437', line: { width: 0.8, color: '#161B22' } } });
  }
  if (utr_t.length) {
    trajRtTraces.push({ type: 'scatter', mode: 'markers', name: 'Unwrapped M-of-N Trk', x: utr_t, y: utr_r, marker: { symbol: 'circle', size: 6.5, color: '#0EA5E9', line: { width: 0.8, color: '#161B22' } } });
  }
  if (mn_t.length) {
    trajRtTraces.push({ type: 'scatter', mode: 'markers', name: 'M-of-N Disamb.', x: mn_t, y: mn_r, marker: { symbol: 'star', size: 8.5, color: '#F59E0B', line: { width: 0.9, color: '#161B22' } } });
  }
  if (mn_gt.length) {
    trajRtTraces.push({ type: 'scatter', mode: 'markers', name: 'M-of-N Ghost', x: mn_gt, y: mn_gr, marker: { symbol: 'x', size: 6.5, color: '#DC2626' } });
  }
  if (isChartVis('plotTrajRT')) Plotly.react('plotTrajRT', trajRtTraces, {
    title: { text: `1) Slant Range R(t) (0–${survMaxKm.toFixed(0)} km)`, font: { size: 12, color: '#161B22' } },
    paper_bgcolor: '#FFFFFF', plot_bgcolor: '#FFFFFF', font: { color: '#161B22' },
    xaxis: { title: 'Time (s)', gridcolor: '#E8E5DD' },
    yaxis: { title: 'Slant Range (km)', range: isEcho ? [d.rdm.r_start_km, d.rdm.r_end_km] : [0, 200], gridcolor: '#E8E5DD' },
    margin: { l: 52, r: 10, t: 32, b: 38 },
    legend: { orientation: 'h', y: -0.32, x: 0, font: { size: 9.5 } }
  }, PLOT_CFG);

  // 4.2 Radial Velocity / Range-Rate v_r(t) (m/s)
  const velTraces = [
    { type: 'scatter', mode: 'lines', name: 'AC1 True v_r', x: d.hist_truth[0].map(p => p.t), y: d.hist_truth[0].map(p => p.v_mps), line: { color: '#1E4D8C', width: 2.4, dash: 'dash' } },
    { type: 'scatter', mode: 'lines', name: 'AC2 True v_r', x: d.hist_truth[1].map(p => p.t), y: d.hist_truth[1].map(p => p.v_mps), line: { color: '#7A4B94', width: 2.4, dash: 'dash' } },
  ];
  if (rtM_v.length) {
    velTraces.push({ type: 'scatter', mode: 'markers', name: 'R5F Split-KNet', x: rtM_vt, y: rtM_v, marker: { symbol: 'diamond', size: 6.5, color: '#157F5B' } });
  }
  if (rtImm_v.length) {
    velTraces.push({ type: 'scatter', mode: 'markers', name: 'R5F IMM', x: rtImm_vt, y: rtImm_v, marker: { symbol: 'square-open', size: 8, color: '#C48A14', line: { width: 1.5 } } });
  }
  if (utr_t.length) {
    velTraces.push({ type: 'scatter', mode: 'markers', name: 'Unwrapped M-of-N Trk', x: utr_t, y: utr_v, marker: { symbol: 'circle', size: 6.5, color: '#0EA5E9', line: { width: 0.8, color: '#161B22' } } });
  }
  if (mn_v.length) {
    velTraces.push({ type: 'scatter', mode: 'markers', name: 'M-of-N Vel', x: mn_vt, y: mn_v, marker: { symbol: 'star', size: 8.5, color: '#F59E0B', line: { width: 0.9, color: '#161B22' } } });
  }
  const dwObj = d.dwell || {};
  const zHalfMps = (ly.zoner && dwObj.zoner_mode && dwObj.zoner_mode !== 'off') ? Number(dwObj.zoner_half_mps || 0) : 0;
  const velShapes = zHalfMps > 0 ? [{
    type: 'rect', xref: 'paper', yref: 'y', x0: 0, x1: 1, y0: -zHalfMps, y1: zHalfMps,
    fillcolor: 'rgba(200,75,40,0.11)', line: { color: '#F97316', width: 1.0, dash: 'dot' }
  }] : [];
  if (isChartVis('plotMeasVel')) Plotly.react('plotMeasVel', velTraces, {
    title: { text: '2) Radial Velocity / Range-Rate v_r(t) (m/s)', font: { size: 12, color: '#161B22' } },
    paper_bgcolor: '#FFFFFF', plot_bgcolor: '#FFFFFF', font: { color: '#161B22' },
    xaxis: { title: 'Time (s)', gridcolor: '#E8E5DD' },
    yaxis: { title: 'Radial Vel (m/s)', gridcolor: '#E8E5DD', zerolinecolor: '#CBD5E1' },
    shapes: velShapes,
    margin: { l: 54, r: 10, t: 32, b: 38 },
    legend: { orientation: 'h', y: -0.32, x: 0, font: { size: 9.5 } }
  }, PLOT_CFG);

  // 4.3 Azimuth ΔAz(t) (deg from Mechanical Boresight)
  const hm0 = (d.hist_meas && d.hist_meas[0]) || [];
  const hm1 = (d.hist_meas && d.hist_meas[1]) || [];
  const azTraces = [
    { type: 'scatter', mode: 'lines', name: 'AC1 True ΔAz', x: d.hist_truth[0].map(p => p.t), y: d.hist_truth[0].map(p => p.az_deg), line: { color: '#1E4D8C', width: 2.4 } },
    { type: 'scatter', mode: 'lines', name: 'AC2 True ΔAz', x: d.hist_truth[1].map(p => p.t), y: d.hist_truth[1].map(p => p.az_deg), line: { color: '#7A4B94', width: 2.4 } },
  ];
  if (hm0.length) azTraces.push({ type: 'scatter', mode: 'markers', name: 'AC1 Monopulse', x: hm0.map(p => p.t), y: hm0.map(p => p.az_deg), marker: { size: 4.5, color: 'rgba(30,77,140,0.45)' } });
  if (hm1.length) azTraces.push({ type: 'scatter', mode: 'markers', name: 'AC2 Monopulse', x: hm1.map(p => p.t), y: hm1.map(p => p.az_deg), marker: { size: 4.5, color: 'rgba(122,75,148,0.45)' } });
  if (rtM_az.length) azTraces.push({ type: 'scatter', mode: 'markers', name: 'R5F Tracked Az', x: rtM_at, y: rtM_az, marker: { symbol: 'diamond', size: 5.5, color: '#157F5B' } });
  if (isChartVis('plotMeasAz')) Plotly.react('plotMeasAz', azTraces, {
    title: { text: `3) Azimuth ΔAz(t) from Mech Boresight (${geo ? geo.look_az_deg.toFixed(0) : 0}°)`, font: { size: 12, color: '#161B22' } },
    paper_bgcolor: '#FFFFFF', plot_bgcolor: '#FFFFFF', font: { color: '#161B22' },
    xaxis: { title: 'Time (s)', gridcolor: '#E8E5DD' },
    yaxis: { title: 'ΔAz (deg)', gridcolor: '#E8E5DD', zeroline: false },
    shapes: [{ type: 'line', xref: 'paper', yref: 'y', x0: 0, x1: 1, y0: 0, y1: 0, line: { color: '#C84B28', width: 1.2, dash: 'dash' } }],
    margin: { l: 52, r: 10, t: 32, b: 38 },
    legend: { orientation: 'h', y: -0.32, x: 0, font: { size: 9.5 } }
  }, PLOT_CFG);

  // 4.4 Elevation El(t) (deg Above Horizon + 0.2° Phased-Array Mechanical Boresight)
  const elTraces = [
    {
      type: 'scatter', mode: 'lines', name: 'AC1 True El (Hor)',
      x: d.hist_truth[0].map(p => p.t), y: d.hist_truth[0].map(p => p.el_hor_deg),
      customdata: d.hist_truth[0].map(p => p.el_bore_deg),
      line: { color: '#1E4D8C', width: 2.4 },
      hovertemplate: 'AC1 t=%{x:.1f}s<br>El above hor: %{y:.2f}°<br>ΔEl vs mech boresight: %{customdata:+.2f}°<extra></extra>'
    },
    {
      type: 'scatter', mode: 'lines', name: 'AC2 True El (Hor)',
      x: d.hist_truth[1].map(p => p.t), y: d.hist_truth[1].map(p => p.el_hor_deg),
      customdata: d.hist_truth[1].map(p => p.el_bore_deg),
      line: { color: '#7A4B94', width: 2.4 },
      hovertemplate: 'AC2 t=%{x:.1f}s<br>El above hor: %{y:.2f}°<br>ΔEl vs mech boresight: %{customdata:+.2f}°<extra></extra>'
    },
  ];
  if (hm0.length) elTraces.push({ type: 'scatter', mode: 'markers', name: 'AC1 Monopulse', x: hm0.map(p => p.t), y: hm0.map(p => p.el_hor_deg), marker: { size: 4.5, color: 'rgba(30,77,140,0.45)' } });
  if (hm1.length) elTraces.push({ type: 'scatter', mode: 'markers', name: 'AC2 Monopulse', x: hm1.map(p => p.t), y: hm1.map(p => p.el_hor_deg), marker: { size: 4.5, color: 'rgba(122,75,148,0.45)' } });
  if (rtM_el.length) elTraces.push({ type: 'scatter', mode: 'markers', name: 'R5F Tracked El', x: rtM_at, y: rtM_el, marker: { symbol: 'diamond', size: 5.5, color: '#157F5B' } });
  if (isChartVis('plotMeasEl')) Plotly.react('plotMeasEl', elTraces, {
    title: { text: `4) Elevation El(t) Above Horizon (Array Tilt ${mechTilt >= 0 ? '+' : ''}${mechTilt.toFixed(1)}°)`, font: { size: 12, color: '#161B22' } },
    paper_bgcolor: '#FFFFFF', plot_bgcolor: '#FFFFFF', font: { color: '#161B22' },
    xaxis: { title: 'Time (s)', gridcolor: '#E8E5DD' },
    yaxis: { title: 'El Above Horizon (deg)', gridcolor: '#E8E5DD', zeroline: false },
    shapes: [
      { type: 'line', xref: 'paper', yref: 'y', x0: 0, x1: 1, y0: 0.0, y1: 0.0, line: { color: '#475569', width: 1.2, dash: 'dot' } },
      { type: 'line', xref: 'paper', yref: 'y', x0: 0, x1: 1, y0: mechTilt, y1: mechTilt, line: { color: '#C84B28', width: 1.4, dash: 'dash' } }
    ],
    annotations: [
      { xref: 'paper', yref: 'y', x: 0.99, y: mechTilt, xanchor: 'right', yanchor: 'bottom', text: `Mech ${mechTilt >= 0 ? '+' : ''}${mechTilt.toFixed(1)}°`, showarrow: false, font: { size: 9.2, color: '#C84B28' }, bgcolor: 'rgba(255,255,255,0.82)' }
    ],
    margin: { l: 54, r: 10, t: 32, b: 38 },
    legend: { orientation: 'h', y: -0.32, x: 0, font: { size: 9.5 } }
  }, PLOT_CFG);

  // 4.5 Integrated Target SNR(t) (dB · incl. cos^1.3(theta) Array Scan-Loss Roll-Off)
  const snrTraces = [
    {
      type: 'scatter', mode: 'lines', name: 'AC1 SNR (w/ cos^1.3 θ)',
      x: d.hist_truth[0].map(p => p.t), y: d.hist_truth[0].map(p => p.snr_db),
      customdata: d.hist_truth[0].map(p => [p.snr_bore_db != null ? p.snr_bore_db : p.snr_db, p.scan_angle_deg || 0, p.scan_loss_db || 0]),
      line: { color: '#1E4D8C', width: 2.5 },
      hovertemplate: 'AC1 t=%{x:.1f}s<br>Live SNR: %{y:.2f} dB<br>Boresight SNR (0°): %{customdata[0]:.2f} dB<br>Scan θ: %{customdata[1]:.1f}° · 2-Way Loss: %{customdata[2]:.2f} dB<extra></extra>'
    },
    {
      type: 'scatter', mode: 'lines', name: 'AC1 Boresight Ref (0°)',
      x: d.hist_truth[0].map(p => p.t), y: d.hist_truth[0].map(p => p.snr_bore_db != null ? p.snr_bore_db : p.snr_db),
      line: { color: 'rgba(30,77,140,0.42)', width: 1.4, dash: 'dot' }, hoverinfo: 'skip'
    },
    {
      type: 'scatter', mode: 'lines', name: 'AC2 SNR (w/ cos^1.3 θ)',
      x: d.hist_truth[1].map(p => p.t), y: d.hist_truth[1].map(p => p.snr_db),
      customdata: d.hist_truth[1].map(p => [p.snr_bore_db != null ? p.snr_bore_db : p.snr_db, p.scan_angle_deg || 0, p.scan_loss_db || 0]),
      line: { color: '#7A4B94', width: 2.5 },
      hovertemplate: 'AC2 t=%{x:.1f}s<br>Live SNR: %{y:.2f} dB<br>Boresight SNR (0°): %{customdata[0]:.2f} dB<br>Scan θ: %{customdata[1]:.1f}° · 2-Way Loss: %{customdata[2]:.2f} dB<extra></extra>'
    },
    {
      type: 'scatter', mode: 'lines', name: 'AC2 Boresight Ref (0°)',
      x: d.hist_truth[1].map(p => p.t), y: d.hist_truth[1].map(p => p.snr_bore_db != null ? p.snr_bore_db : p.snr_db),
      line: { color: 'rgba(122,75,148,0.42)', width: 1.4, dash: 'dot' }, hoverinfo: 'skip'
    },
  ];
  if (hm0.length) snrTraces.push({ type: 'scatter', mode: 'markers', name: 'AC1 Meas SNR', x: hm0.map(p => p.t), y: hm0.map(p => p.snr_db), marker: { size: 4.5, color: 'rgba(30,77,140,0.48)' } });
  if (hm1.length) snrTraces.push({ type: 'scatter', mode: 'markers', name: 'AC2 Meas SNR', x: hm1.map(p => p.t), y: hm1.map(p => p.snr_db), marker: { size: 4.5, color: 'rgba(122,75,148,0.48)' } });
  if (isChartVis('plotMeasSnr')) Plotly.react('plotMeasSnr', snrTraces, {
    title: { text: `5) Integrated Target SNR(t) (dB · Link Budget w/ 2-Way cos^1.3 θ Scan Loss from ${mechTilt >= 0 ? '+' : ''}${mechTilt.toFixed(1)}° Boresight)`, font: { size: 12, color: '#161B22' } },
    paper_bgcolor: '#FFFFFF', plot_bgcolor: '#FFFFFF', font: { color: '#161B22' },
    xaxis: { title: 'Time (s)', gridcolor: '#E8E5DD' },
    yaxis: { title: 'Integrated SNR (dB)', gridcolor: '#E8E5DD' },
    shapes: [
      { type: 'line', xref: 'paper', yref: 'y', x0: 0, x1: 1, y0: 13.0, y1: 13.0, line: { color: '#C84B28', width: 1.4, dash: 'dash' } }
    ],
    annotations: [
      { xref: 'paper', yref: 'y', x: 0.99, y: 13.0, xanchor: 'right', yanchor: 'bottom', text: 'CFAR Det Threshold (13 dB)', showarrow: false, font: { size: 9.2, color: '#C84B28' }, bgcolor: 'rgba(255,255,255,0.82)' }
    ],
    margin: { l: 54, r: 10, t: 32, b: 38 },
    legend: { orientation: 'h', y: -0.32, x: 0, font: { size: 9.5 } }
  }, PLOT_CFG);

  // 5. Track Table with Monopulse Az/El & 3D Position Error RMSE (skip DOM mutation when unchanged)
  const tb = document.getElementById('trkBody');
  const rmseVals = d.tracks.filter(t => t.rmse_3d_m != null).map(t => Number(t.rmse_3d_m));
  const rmseBadge = document.getElementById('trkRmseBadge');
  if (rmseBadge) {
    if (rmseVals.length) {
      const meanRmse = rmseVals.reduce((a, b) => a + b, 0) / rmseVals.length;
      rmseBadge.textContent = `Active Matched 3D RMSE: ${meanRmse.toFixed(1)} m (${rmseVals.length} track${rmseVals.length > 1 ? 's' : ''})`;
    } else {
      rmseBadge.textContent = '3D Position RMSE: awaiting matched track';
    }
  }
  let trkHtml;
  if (!d.tracks.length) {
    trkHtml = '<tr><td colspan="13" style="color:#5C6778;text-align:center;">No active tracks yet — awaiting M-of-N initiation</td></tr>';
  } else {
    trkHtml = d.tracks.slice(0, 8).map(t => {
      const ok = t.matched !== 'Clutter/Confuser';
      const stCol = ok ? '#157F5B' : '#C84B28';
      const trueR = t.true_range_km != null ? t.true_range_km : t.range_km;
      const azStr = t.az_est_deg != null ? `${t.az_est_deg >= 0 ? '+' : ''}${Number(t.az_est_deg).toFixed(2)}` : '--';
      const elStr = t.el_est_deg != null ? `${t.el_est_deg >= 0 ? '+' : ''}${Number(t.el_est_deg).toFixed(2)}` : '--';
      const e3Str = t.err_3d_m != null ? `${Number(t.err_3d_m).toFixed(1)}` : '--';
      const r3Str = t.rmse_3d_m != null ? `<strong>${Number(t.rmse_3d_m).toFixed(1)}</strong>` : '--';
      return `<tr>
        <td><strong>T${t.id}</strong></td>
        <td style="color:${stCol};font-weight:700;">${t.status}</td>
        <td>${t.matched}</td>
        <td class="num">${t.rcs_dbsm != null ? t.rcs_dbsm.toFixed(1) : '--'}</td>
        <td class="num">${trueR.toFixed(3)}</td>
        <td class="num">#${t.trip_num || 1}</td>
        <td class="num">${t.vel_mps >= 0 ? '+' : ''}${t.vel_mps.toFixed(1)}</td>
        <td class="num">${azStr}</td>
        <td class="num">${elStr}</td>
        <td class="num">${t.imm_p_ca !== null ? t.imm_p_ca.toFixed(2) : '--'}</td>
        <td class="num">${t.r_err_m !== null ? (t.r_err_m >= 0 ? '+' : '') + t.r_err_m.toFixed(1) : '--'}</td>
        <td class="num">${e3Str}</td>
        <td class="num">${r3Str}</td>
      </tr>`;
    }).join('');
  }
  if (trkHtml !== lastTrkHtml) {
    tb.innerHTML = trkHtml;
    lastTrkHtml = trkHtml;
  }
}

function scheduleRender(d) {
  pendingFrame = d;
  if (!rafScheduled) {
    rafScheduled = true;
    requestAnimationFrame(() => {
      rafScheduled = false;
      const frame = pendingFrame;
      pendingFrame = null;
      if (frame) {
        try { renderFrame(frame); } catch (e) { console.error('[renderFrame]', e); }
      }
    });
  }
}

async function pollLoop() {
  if (!document.hidden && !inFlight) {
    inFlight = true;
    try {
      const r = await fetchWithTimeout(`/api/frame?since=${lastSeq}`, {}, 4500);
      const d = await r.json();
      consecPollErrs = 0;
      updateHwBanner(d && d.hw_error ? d.hw_error : null);
      if (d && d.hw_version && !d.seq && !d.unchanged) {
        document.getElementById('badgeMode').textContent = `ZUBoard (${d.hw_version})`;
      }
      if (d && !d.unchanged && d.seq && d.seq !== lastSeq) {
        lastSeq = d.seq;
        scheduleRender(d);
      }
    } catch (e) {
      consecPollErrs += 1;
      if (consecPollErrs >= 3) {
        updateHwBanner('Connection to local radar server interrupted — reconnecting automatically...');
      }
    }
    finally { inFlight = false; }
  }
  setTimeout(pollLoop, document.hidden ? 600 : 140);
}
document.addEventListener('visibilitychange', () => {
  if (!document.hidden && !inFlight) pollLoop();
});
pollLoop();
</script>
</body>
</html>
"""


def _bind_http_server(
    host: str,
    preferred_port: int,
    handler_cls: type[BaseHTTPRequestHandler],
    max_attempts: int = 32,
) -> tuple[ThreadingHTTPServer, int]:
    candidates = [preferred_port + offset for offset in range(max_attempts)] + [0]
    last_err: OSError | None = None
    for port in candidates:
        try:
            server = ThreadingHTTPServer((host, port), handler_cls)
            bound_port = int(server.server_address[1])
            return server, bound_port
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
            last_err = exc
    raise last_err if last_err is not None else OSError(errno.EADDRINUSE, "No free local HTTP port available")


def serve_live_web_gui(args: argparse.Namespace) -> None:
    session = LiveRadarSession(args)
    requested_port = int(getattr(args, "web_port", 8765))
    index_html_bytes = INDEX_HTML.encode("utf-8")
    index_html_gzip = gzip.compress(index_html_bytes, compresslevel=6)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *a: Any) -> None:  # noqa: A002
            return

        def _safe_send(
            self,
            status: int,
            content_type: str | None = None,
            body: bytes = b"",
            no_store: bool = False,
            is_gzip: bool = False,
        ) -> None:
            try:
                self.send_response(status)
                if content_type is not None:
                    self.send_header("Content-Type", content_type)
                if no_store:
                    self.send_header("Cache-Control", "no-store")
                if is_gzip:
                    self.send_header("Content-Encoding", "gzip")
                    self.send_header("Vary", "Accept-Encoding")
                if body:
                    self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if body:
                    self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                return

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            accept_gz = "gzip" in (self.headers.get("Accept-Encoding") or "").lower()
            if parsed.path in ("/", "/index.html"):
                if accept_gz:
                    self._safe_send(200, "text/html; charset=utf-8", index_html_gzip, is_gzip=True)
                else:
                    self._safe_send(200, "text/html; charset=utf-8", index_html_bytes)
            elif parsed.path == "/api/frame":
                qs = parse_qs(parsed.query)
                since_seq = -1
                if "since" in qs and qs["since"]:
                    try:
                        since_seq = int(qs["since"][0])
                    except ValueError:
                        since_seq = -1
                body, is_gz = session.get_latest_frame_response(since_seq=since_seq, accept_gzip=accept_gz)
                self._safe_send(200, "application/json", body, no_store=True, is_gzip=is_gz)
            else:
                self._safe_send(404)

        def do_POST(self) -> None:  # noqa: N802
            if self.path == "/api/config":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(length) if length > 0 else b"{}"
                    updates = json.loads(raw.decode("utf-8"))
                    if not isinstance(updates, dict):
                        self._safe_send(400)
                        return
                except (BrokenPipeError, ConnectionResetError, TimeoutError, json.JSONDecodeError, ValueError):
                    self._safe_send(400)
                    return
                st = session.update_config(updates)
                self._safe_send(200, "application/json", json.dumps(st).encode("utf-8"), no_store=True)
            else:
                self._safe_send(404)

    server: ThreadingHTTPServer | None = None
    try:
        server, http_port = _bind_http_server("127.0.0.1", requested_port, Handler)
        if http_port != requested_port:
            print(f"[WEB-GUI] Port {requested_port} already in use; fell back to port {http_port}")
        url = f"http://127.0.0.1:{http_port}"
        print(f"[WEB-GUI] Serving live zero-freeze Plotly Radar GUI at {url} (Ctrl+C to stop)")
        if not getattr(args, "no_browser", False):
            threading.Timer(0.6, lambda: webbrowser.open(url)).start()
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[WEB-GUI] Shutting down cleanly...")
    finally:
        if server is not None:
            server.server_close()
        session.close()


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="ZUBoard 1CG Live Zero-Freeze Plotly Radar Web GUI")
    ap.add_argument("--host", default="192.168.1.10", help="ZUBoard 1CG IPv4 address")
    ap.add_argument("--port", type=int, default=5000, help="ZUBoard 1CG UDP port")
    ap.add_argument("--mock", action="store_true", help="Run offline with bit-exact PL model + C99 R5F tracker")
    ap.add_argument("--source", choices=("real-dem", "echo-gen"), default="real-dem")
    ap.add_argument("--site",
        choices=("point_mugu_hilltop", "malibu_hilltop", "point_mugu_beach", "torrance_rooftop", "columbus_afb_tripod", "rural"),
        default="point_mugu_hilltop",
    )
    ap.add_argument(
        "--platform",
        choices=("stationary", "truck_mounted", "fighter_lookdown", "leo_satellite", "rocket_boost"),
        default="stationary",
        help="Moving-platform radar regime (Stationary, Truck LRR, Fighter Look-Down, LEO Satellite, Rocket Boost)",
    )
    ap.add_argument(
        "--imu-grade",
        choices=("tactical_fog", "industrial_mems", "consumer_mems"),
        default="industrial_mems",
        help="Coupled IMU SensorCard grade for TACCAR motion compensation",
    )
    ap.add_argument(
        "--mocomp-mode",
        choices=("off", "taccar", "dpca", "stap"),
        default="off",
        help="Moving-platform compensation mode (off, taccar, 4-ch dpca, 4-ch smi-stap)",
    )
    ap.add_argument("--imu-mocomp", action="store_true", help="Enable coherent IMU-aided TACCAR motion compensation")
    ap.add_argument("--el", type=float, default=2.0, help="Initial antenna elevation (deg, default 2.0)")
    ap.add_argument("--prf-khz", type=float, default=30.0, help="Initial radar PRF in kHz (0.75-40 kHz, default 30.0)")
    ap.add_argument("--prf-cycle", choices=("off", "mprf_3of5", "mprf_3of8", "hprf_2of4"), default="off", help="Multi-PRF cycling schedule for M-of-N disambiguation")
    ap.add_argument("--mofn-m", type=int, default=3, help="Required M-of-N dwell coincidences for PRF disambiguation")
    ap.add_argument("--tau-tx-us", type=float, default=10.0, help="Transmit pulse duration in us (default 10.0)")
    ap.add_argument("--lfm-bw-mhz", type=float, default=10.0, help="LFM chirp bandwidth in MHz (default 10.0)")
    ap.add_argument("--fs-mhz", type=float, default=67.5, help="Fast-time ADC sample rate in MHz (default 67.5)")
    ap.add_argument("--guard-us", type=float, default=0.93, help="T/R idle switching time in us (default 0.93)")
    ap.add_argument("--doppler-win", choices=("taylor", "blackman_harris", "rect"), default="taylor")
    ap.add_argument("--fc-ghz", type=float, default=16.5, help="Carrier frequency in GHz (default 16.5)")
    ap.add_argument("--zoner-mode", choices=("off", "gate", "blank"), default="gate", help="DC-centered zoner mode")
    ap.add_argument("--zoner-width-khz", type=float, default=2.0, help="DC-centered zoner full width in kHz (default 2.0)")
    ap.add_argument("--m-pulses", type=int, choices=(64, 512, 1024, 2048), default=2048, help="Slow-time pulses M (default 2048)")
    ap.add_argument("--lb-preset", choices=("long_range_180km", "tactical_80km", "bench_tripod_15km"), default="long_range_180km")
    ap.add_argument("--rain-mode", choices=("off", "light", "heavy_squall"), default="off")
    ap.add_argument("--road-traffic", action="store_true", help="Enable moving highway vehicle confusers")
    ap.add_argument("--pl-mti", choices=("auto", "on", "off"), default="off")
    ap.add_argument("--cfar-mode", choices=("auto", "ca", "go", "so", "os-med", "clutter-map"), default="ca")
    ap.add_argument("--overlay", choices=("none", "tbd_2p1d", "clutter_map"), default="none")
    ap.add_argument("--scenario", choices=("nominal", "dim_subcfar", "slow_hover", "high_g", "crossing"), default="nominal")
    ap.add_argument(
        "--map-style",
        choices=("satellite", "street", "open-street-map", "carto-positron", "none"),
        default="satellite",
        help="Initial 2D trajectory basemap (satellite, street/open-street-map, carto-positron, or none)",
    )
    ap.add_argument("--stc", action="store_true")
    ap.add_argument("--mti-notch-mps", type=float, default=0.0, help="R5F post-CFAR software notch (m/s, 0=off)")
    ap.add_argument("--dt-s", type=float, default=0.25, help="Simulated aircraft time step per CPI (s)")
    ap.add_argument("--interval-ms", type=int, default=180, help="Target frame cadence (ms)")
    ap.add_argument("--web-port", type=int, default=8765, help="Local HTTP port (default 8765)")
    ap.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    serve_live_web_gui(args)


if __name__ == "__main__":
    main()
