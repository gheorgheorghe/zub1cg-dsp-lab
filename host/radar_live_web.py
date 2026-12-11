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
from model.radar_clutter_mitigation import (
    build_dc_zone_mask,
    ca_cfar_2d_mask_aware,
    get_doppler_window,
    go_cfar_2d_mask_aware,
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
        init_clutter_mode = str(getattr(args, "clutter_mode", "standard"))
        if init_clutter_mode not in ("standard", "mti_3pulse", "nomti_high_dr"):
            init_clutter_mode = "standard"
        init_doppler_win = str(getattr(args, "doppler_win", "taylor"))
        init_mask_aware = bool(getattr(args, "mask_aware_cfar", False))
        init_pm_notch = bool(getattr(args, "pm_spur_notch", False))
        if init_clutter_mode == "nomti_high_dr":
            init_mti = False
            init_doppler_win = "blackman_harris"
            init_mask_aware = True
        elif init_clutter_mode == "mti_3pulse":
            init_mti = True
            init_mask_aware = False

        init_map = str(getattr(args, "map_style", "satellite"))
        if init_map == "street":
            init_map = "open-street-map"
        elif init_map == "grid":
            init_map = "none"
        init_fc_ghz = float(getattr(args, "fc_ghz", 16.5))
        init_lam = 299_792_458.0 / (init_fc_ghz * 1e9)
        init_zoner_khz = float(getattr(args, "zoner_width_khz", 2.0))
        init_zoner_mode = str(getattr(args, "zoner_mode", "gate"))
        if init_clutter_mode == "nomti_high_dr" and init_zoner_mode == "off":
            init_zoner_mode = "gate"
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
            "clutter_mode": init_clutter_mode,
            "mask_aware_cfar": bool(init_mask_aware),
            "pm_spur_notch": bool(init_pm_notch),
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
            "doppler_win": init_doppler_win,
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

            # Handle high-level Clutter Mitigation mode preset expansion before individual overrides
            if "clutter_mode" in updates:
                cm_val = str(updates["clutter_mode"]).lower().strip()
                if cm_val in ("standard", "mti_3pulse", "nomti_high_dr"):
                    if self.cfg_state.get("clutter_mode") != cm_val:
                        self.cfg_state["clutter_mode"] = cm_val
                        changed_any = True
                        changed_hw = True
                        self._reset_aux_req = True
                    if cm_val == "nomti_high_dr":
                        self.cfg_state["pl_mti"] = False
                        self.cfg_state["doppler_win"] = "blackman_harris"
                        self.cfg_state["mask_aware_cfar"] = True
                        if self.cfg_state.get("zoner_mode") == "off":
                            self.cfg_state["zoner_mode"] = "gate"
                        if "zoner_width_khz" not in updates and abs(float(self.cfg_state.get("zoner_width_khz", 2.0)) - 2.0) < 1e-6:
                            self.cfg_state["zoner_width_khz"] = 1.2
                        changed_hw = True
                        changed_any = True
                        self._reset_aux_req = True
                    elif cm_val == "mti_3pulse":
                        self.cfg_state["pl_mti"] = True
                        self.cfg_state["doppler_win"] = "taylor"
                        self.cfg_state["mask_aware_cfar"] = False
                        changed_hw = True
                        changed_any = True
                        self._reset_aux_req = True

            for k in (
                "site", "mask_aware_cfar", "pm_spur_notch", "platform_mode", "imu_grade", "mocomp_mode", "imu_mocomp_en",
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
                        "pl_mti", "mask_aware_cfar", "pm_spur_notch", "imu_mocomp_en", "cfar_nms_en", "stc_agc",
                        "enable_road_traffic", "enable_second_trip", "enable_wind_turbine", "mod_spur_enable", "paused",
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
                        "site", "mask_aware_cfar", "pm_spur_notch", "platform_mode", "imu_grade", "mocomp_mode", "imu_mocomp_en",
                        "el_deg", "prf_khz", "prf_cycle_mode", "tau_tx_us", "lfm_bw_mhz",
                        "guard_us", "doppler_win", "fc_ghz", "pl_mti", "stc_mode", "stc_agc",
                        "rolloff_depth_db", "rolloff_edge_pct",
                        "rain_mode", "enable_road_traffic", "enable_second_trip",
                        "enable_wind_turbine", "wind_mps", "mast_sway_mps",
                        "lo_pn_dbc_hz", "mod_spur_enable", "k_dist_nu",
                        "scenario", "zoner_mode", "zoner_width_khz", "cmap_beta",
                    ):
                        self._reset_aux_req = True
                    if k == "pl_mti" and "clutter_mode" not in updates:
                        if val and self.cfg_state.get("clutter_mode") == "nomti_high_dr":
                            self.cfg_state["clutter_mode"] = "mti_3pulse"
                            self.cfg_state["mask_aware_cfar"] = False
                        elif (not val) and self.cfg_state.get("clutter_mode") == "mti_3pulse":
                            self.cfg_state["clutter_mode"] = "standard"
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
            if "zoner_mode" in updates or "zoner_width_khz" in updates or "fc_ghz" in updates or "clutter_mode" in updates:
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
        clutter_mode = str(st.get("clutter_mode", "standard"))
        mask_aware_cfar = bool(st.get("mask_aware_cfar", False)) or (clutter_mode == "nomti_high_dr")
        pm_spur_notch_en = bool(st.get("pm_spur_notch", False))
        pm_notch_diag: dict[str, Any] | None = None
        mask_aware_active = False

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
                enable_pm_spur_notch=pm_spur_notch_en,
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
            pm_notch_diag = diag.get("pm_spur_notch")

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
                    enable_pm_spur_notch=pm_spur_notch_en,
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

            # Apply DC-Centered Zoner gating OR Mask-Aware High-DR DC-Zoner CFAR
            v_ua_disp = float(cfg_hi.v_ua_mps)
            ma_det_v: list[float] | None = None
            ma_det_r_km: list[float] | None = None
            ma_det_pow: list[float] | None = None
            if mask_aware_cfar and (not use_clutter_map_cfar):
                mask_aware_active = True
                # Run Mask-Aware DC-Zoner 2D CFAR on FP32 high-DR RDM (excludes DC-zone bins from training!)
                rdm_hi_lin = np.power(10.0, sim_hi.rdm_power_db_rel_noise / 10.0)
                dc_mask_hi = build_dc_zone_mask(sim_hi.vel_axis_mps, zoner_half_mps)
                g_d_hi = 3 if m_hi >= 512 else 2
                t_d_hi = 8 if m_hi >= 512 else 4
                cfar_ma_fn = go_cfar_2d_mask_aware if hw_cfar_mode == 1 else ca_cfar_2d_mask_aware
                ma_res = cfar_ma_fn(
                    rdm_hi_lin,
                    dc_zone_mask=dc_mask_hi,
                    alpha=cfar_alpha,
                    g_r=1,
                    g_d=g_d_hi,
                    t_r=3,
                    t_d=t_d_hi,
                    min_power=4.0,
                    nms_en=nms_en,
                    mask_aware=True,
                )
                zoner_suppressed = int(ma_res.n_suppressed_in_dc_zone)
                ma_det_v = [float(sim_hi.vel_axis_mps[d["doppler_bin"]]) for d in ma_res.detections]
                ma_det_r_km = [float(sim_hi.range_axis_m[d["range_bin"]]) / 1000.0 for d in ma_res.detections]
                ma_det_pow = [float(d["cut_power"]) for d in ma_res.detections]
                # Map high-DR mask-aware detections cleanly into 64-bin PL format for R5F tracker continuity
                dv_pl = 2.0 * v_ua_disp / 64.0
                pl_dets = [
                    {
                        "range_bin": int(d["range_bin"]),
                        "doppler_bin": int(round(-float(sim_hi.vel_axis_mps[d["doppler_bin"]]) / max(dv_pl, 1e-6))) % 64,
                        "cut_power": max(min_pow, int(round(min(float(d["cut_power"]) * 100.0, 2_000_000_000.0)))),
                        "noise_est": max(1, int(round(min(float(d["noise_est"]) * 100.0, 1_000_000_000.0)))),
                    }
                    for d in ma_res.detections
                ]
            elif zoner_half_mps > 0.0:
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

            if ma_det_v is not None and ma_det_r_km is not None and ma_det_pow is not None:
                det_v = ma_det_v
                det_r_km = ma_det_r_km
                det_pow_list = ma_det_pow
            else:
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
        # Live MDV (m/s) & Clutter Mitigation Mode telemetry
        win_spec_live = get_doppler_window(int(coherent_m), doppler_win)
        v_ua_live = float(dwell_cfg_ref.v_ua_mps)
        mti_v_loss_3db = float((2.0 * v_ua_live / math.pi) * math.asin((3.0 / 16.0) ** 0.25))
        mti_v_loss_10db = float((2.0 * v_ua_live / math.pi) * math.asin((3.0 / 80.0) ** 0.25))
        # Realistic nominal +22 dB target MDV_50 under 3-pulse MTI (-18 dB notch threshold -> ~25 m/s @ 30 kHz)
        mti_nominal_mdv_mps = float((2.0 * v_ua_live / math.pi) * math.asin((3.0 / (8.0 * (10.0 ** 1.8))) ** 0.25))
        nomti_edge_mdv_mps = float(zoner_half_mps) + 0.5 * float(dv_mps)
        if bool(st["pl_mti"]):
            live_mdv_mps = max(nomti_edge_mdv_mps, mti_nominal_mdv_mps)
            mode_badge = f"3P-MTI ({win_spec_live.name}, {win_spec_live.peak_sidelobe_db:.0f} dB SL)"
        elif mask_aware_active:
            live_mdv_mps = nomti_edge_mdv_mps
            mode_badge = (
                f"No-MTI High-DR ({win_spec_live.peak_sidelobe_db:.0f} dB BH · Mask-Aware"
                f"{' · Branch A' if pm_spur_notch_en else ''})"
            )
        else:
            # Naive non-mask-aware DC zoner incurs DC-edge training leakage penalty
            g_d_est = 3 if int(coherent_m) >= 512 else 1
            t_d_est = 8 if int(coherent_m) >= 512 else 2
            live_mdv_mps = nomti_edge_mdv_mps + (g_d_est + t_d_est) * float(dv_mps) if zoner_half_mps > 0.0 else 0.0
            mode_badge = f"No-MTI ({win_spec_live.name}, {win_spec_live.peak_sidelobe_db:.0f} dB SL)"

        pm_notch_engaged = bool(pm_notch_diag and pm_notch_diag.get("engaged"))
        pm_spur_supp_db = float(pm_notch_diag.get("spur_suppression_db", 0.0)) if pm_notch_diag else 0.0
        pm_detected_spurs = list(pm_notch_diag.get("detected_spurs", [])) if pm_notch_diag else []
        clutter_mit_info = {
            "clutter_mode": clutter_mode,
            "mode_badge": mode_badge,
            "window_name": win_spec_live.name,
            "window_psl_db": float(win_spec_live.peak_sidelobe_db),
            "window_enbw_bins": float(win_spec_live.enbw_bins),
            "mask_aware_cfar": bool(mask_aware_active),
            "pm_spur_notch": bool(pm_spur_notch_en),
            "pm_notch_engaged": pm_notch_engaged,
            "n_spurs_notched": len(pm_detected_spurs),
            "spurs_notched_hz": [round(float(s.get("freq_hz", 0.0)), 1) for s in pm_detected_spurs],
            "spur_suppression_db": round(pm_spur_supp_db, 2),
            "mdv_mps": round(live_mdv_mps, 2),
            "mti_v_loss_3db_mps": round(mti_v_loss_3db, 2),
            "mti_v_loss_10db_mps": round(mti_v_loss_10db, 2),
            "nomti_edge_mdv_mps": round(nomti_edge_mdv_mps, 2),
        }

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
            "clutter_mode": clutter_mode,
            "mask_aware_cfar": bool(mask_aware_active),
            "pm_spur_notch": bool(pm_spur_notch_en),
            "pm_spur_suppression_db": round(pm_spur_supp_db, 2),
            "mdv_mps": round(live_mdv_mps, 2),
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
            "clutter_mitigation": clutter_mit_info,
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
        cm_lbl = " · MaskAware" if st.get("mask_aware_cfar") else ""
        pm_lbl = " · BrA-PM" if st.get("pm_spur_notch") else ""
        dut_label = (
            f"MTI:{'ON' if st['pl_mti'] else 'OFF'} · {cfar_lbl}(α={st['cfar_alpha']},NMS:{'ON' if st['cfar_nms_en'] else 'OFF'}) · "
            f"{st['doppler_win']}{cm_lbl}{pm_lbl} · STC:{'ON' if st['stc_agc'] else 'OFF'}{cyc_lbl}"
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


INDEX_HTML = (Path(__file__).resolve().parent / "web" / "radar_live.html").read_text(encoding="utf-8")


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
    ap.add_argument(
        "--clutter-mode",
        choices=("standard", "mti_3pulse", "nomti_high_dr"),
        default="standard",
        help="Clutter mitigation mode preset (standard, mti_3pulse, or nomti_high_dr)",
    )
    ap.add_argument("--mask-aware-cfar", action="store_true", help="Exclude DC-zone bins from CFAR training cells")
    ap.add_argument("--pm-spur-notch", action="store_true", help="Enable Branch A conjugate-phase PM-spur notch")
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
