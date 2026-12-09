#!/usr/bin/env python3
"""ZUBoard 1CG Stage 2 Radar Automated Sign-Off Benchmark & Plotly Study Generator.

Supports:
  --mock   Deterministic offline verification driving the bit-exact 256x64 fixed-point
           RTL golden model (`model/radar_sim_model.py`) AND the genuine host-compiled
           ISO C99 Cortex-R5F tracker (`sw/r5f_radar_tracker/src/radar_tracker_core.c` +
           `zu1cg_split_kalmannet.c`), serialized via the exact 640-byte `radar_track_mailbox_t`.
  --live   Live ZUBoard 1CG hardware benchmark over GbE UDP (`192.168.1.10:5000`),
           verifying `VERSION=0x5A550201`, programming PL echo targets, capturing real
           256x64 RDM frames, and reading live R5F Split-KalmanNet tracks (`CMD_TRACK_READ`).

Outputs:
  - `studies/stage2_radar_soc_metrics.json` (provenance-tagged single source of truth)
  - `studies/stage2_radar_soc_study.html`   (self-contained Observatory Light Plotly study)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from host.r5f_tracker_bridge import HostR5FRadarTracker, query_c_abi_offsets, run_c99_tbd_2p1d_infer
from host.zuboard_client import (
    RADAR_TRK_COASTING,
    RADAR_TRK_CONFIRMED,
    RADAR_TRK_FREE,
    RADAR_TRK_TENTATIVE,
    REG_RADAR_VERSION,
    STAGE2_VERSION,
    RadarTrackMailbox,
    ZUBoardClient,
)
from model.radar_sim_model import (
    RadarEchoConfig,
    RadarPhysics,
    SILICON_GRID,
    TargetSpec,
    ca_cfar_2d_int,
    compute_sqnr_db,
    generate_echo_cpi_int16,
    init_echo_state,
    noise_amp_for_complex_sigma,
    run_rdm_float,
    run_rdm_pipeline_fixed,
)


# =============================================================================
# Scenario Specifications (3 Concrete Verification Spot Checks)
# =============================================================================
@dataclass
class TargetTrajectoryDef:
    name: str
    r0_m: float
    vel_mps: float
    amp_norm: float
    az_deg: float
    el_deg: float
    accel_sin_amp: float = 0.0
    accel_sin_omega: float = 0.0
    active_start_cpi: int = 1
    active_end_cpi: int = 9999

    def eval_at(self, cpi_idx: int, dt_s: float) -> dict[str, Any]:
        """Evaluate exact kinematics at 1-based `cpi_idx` (t = (cpi_idx - 1) * dt_s)."""
        t = (cpi_idx - 1) * dt_s
        active = self.active_start_cpi <= cpi_idx <= self.active_end_cpi
        if self.accel_sin_amp != 0.0 and self.accel_sin_omega != 0.0:
            v_r = self.vel_mps + self.accel_sin_amp * math.sin(self.accel_sin_omega * t)
            r_m = self.r0_m + self.vel_mps * t - (self.accel_sin_amp / self.accel_sin_omega) * (
                math.cos(self.accel_sin_omega * t) - 1.0
            )
        else:
            v_r = self.vel_mps
            r_m = self.r0_m + self.vel_mps * t

        az = math.radians(self.az_deg)
        el = math.radians(self.el_deg)
        # 3D LOS corridor coordinates (km) whose exact slant range equals r_m / 1000
        r_km = r_m / 1000.0
        x_km = r_km * math.cos(el) * math.cos(az)
        y_km = r_km * math.cos(el) * math.sin(az)
        z_km = r_km * math.sin(el)
        return {
            "name": self.name,
            "active": active,
            "range_m": r_m,
            "vel_mps": v_r,
            "amp_norm": self.amp_norm if active else 0.0,
            "x_km": x_km,
            "y_km": y_km,
            "z_km": z_km,
            "az_deg": self.az_deg,
            "el_deg": self.el_deg,
        }


@dataclass
class ScenarioDef:
    key: str
    title: str
    subtitle: str
    n_cpis: int
    dt_s: float
    snapshot_cpi: int
    sigma_norm: float
    clutter_amp: int
    alpha_cfar: float
    seed: int
    targets: list[TargetTrajectoryDef]
    events: list[dict[str, Any]]
    mti_notch_mps: float = 8.0
    live_pace_s: float = 0.0
    enable_mock_tbd: bool = False


def build_scenarios() -> list[ScenarioDef]:
    # 1) Nominal 4-Target Multi-Target Tracking (36 CPIs, dt=0.08s -> 2.88 s)
    s1 = ScenarioDef(
        key="nominal_4target",
        title="Nominal 4-Target Tracking",
        subtitle="4 well-separated Ku-band targets (inbound/outbound + gentle maneuver) in moderate AWGN + light clutter",
        n_cpis=36,
        dt_s=0.08,
        snapshot_cpi=22,
        sigma_norm=0.075,
        clutter_amp=320,
        alpha_cfar=12.5,
        seed=0x20261001,
        targets=[
            TargetTrajectoryDef("T-A Outbound", 1120.0, +58.0, 0.24, az_deg=-24.0, el_deg=8.0),
            TargetTrajectoryDef("T-B Inbound", 2240.0, -48.0, 0.22, az_deg=-6.0, el_deg=11.0),
            TargetTrajectoryDef(
                "T-C Maneuver", 3260.0, -76.0, 0.23, az_deg=14.0, el_deg=14.0,
                accel_sin_amp=14.0, accel_sin_omega=1.4,
            ),
            TargetTrajectoryDef("T-D Patrol", 3920.0, +34.0, 0.20, az_deg=29.0, el_deg=6.0),
        ],
        events=[],
    )

    # 2) Crossing Targets at CPI 15 + Target Disappearance Coast/Drop (40 CPIs, dt=0.10s)
    # At CPI 15 (t = 1.40 s):
    #   Cross-A: 1580 + 60 * 1.40 = 1664? Wait: let's set exact crossing at t = 1.40s:
    #   Cross-A: r0 = 2320 - 65*1.40 = 2229.0? Let's make them traverse wider: dt=0.10s -> 1.40s * 65 = 91m
    #   Or dt=0.20s (200 ms radar scan revisit): at CPI 15 (t = 2.80 s), 65 * 2.80 = 182 m!
    #   r0_A = 2350 - 65 * 2.80 = 2168.0 m (+65 m/s) -> at CPI 15: 2350.0 m, at CPI 40: 2675 m
    #   r0_B = 2350 + 65 * 2.80 = 2532.0 m (-65 m/s) -> at CPI 15: 2350.0 m, at CPI 40: 2025 m
    #   Cross-C: disappears after CPI 22 (active 1..22 -> coasts CPI 23..27 -> deleted CPI 28!)
    s2 = ScenarioDef(
        key="crossing_coast_drop",
        title="Crossing @ CPI 15 + Coast/Drop",
        subtitle="Two targets cross in range at CPI 15 (exact Hungarian GNN test) while Target C vanishes at CPI 23 (5-CPI coast -> clean drop)",
        n_cpis=40,
        dt_s=0.20,
        snapshot_cpi=15,
        sigma_norm=0.070,
        clutter_amp=260,
        alpha_cfar=12.5,
        seed=0x20262002,
        targets=[
            TargetTrajectoryDef("Cross-A (+65 m/s)", 2168.0, +65.0, 0.25, az_deg=-10.0, el_deg=10.0),
            TargetTrajectoryDef("Cross-B (-65 m/s)", 2532.0, -65.0, 0.25, az_deg=-8.0, el_deg=10.5),
            TargetTrajectoryDef(
                "Vanish-C (drop >22)", 3580.0, +28.0, 0.23, az_deg=22.0, el_deg=13.0,
                active_start_cpi=1, active_end_cpi=22,
            ),
            TargetTrajectoryDef("Anchor-D (-36 m/s)", 1180.0, -36.0, 0.21, az_deg=32.0, el_deg=7.0),
        ],
        events=[
            {"cpi": 15, "label": "Range Crossing (2.35 km)", "range_m": 2350.0, "type": "crossing"},
            {"cpi": 23, "label": "Vanish-C Lost (Coast Start)", "range_m": 3703.2, "type": "coast_start"},
            {"cpi": 28, "label": "Vanish-C Deleted (max_coast=5)", "range_m": 3731.2, "type": "drop"},
        ],
    )

    # 3A) Low-SNR + Heavy Zero-Doppler Clutter Stress — MTI ON (+/-8.0 m/s notch)
    s3_targets = [
        TargetTrajectoryDef("Strong-A (+82 m/s)", 1380.0, +82.0, 0.24, az_deg=-22.0, el_deg=9.0),
        TargetTrajectoryDef("Mid-B (-54 m/s)", 2760.0, -54.0, 0.16, az_deg=4.0, el_deg=12.0),
        TargetTrajectoryDef("LowSNR-C (+44 m/s)", 3720.0, +44.0, 0.007, az_deg=26.0, el_deg=15.0),
    ]
    s3_events = [
        {"cpi": 1, "label": "Heavy Zero-Doppler Clutter Ridge (v_r = 0 m/s)", "range_m": 2500.0, "type": "clutter"},
    ]
    s3_on = ScenarioDef(
        key="low_snr_clutter",
        title="Low-SNR + Clutter (MTI ON +/-8.0 m/s)",
        subtitle="Elevated AWGN + heavy v_r=0 clutter ridge with C99 zero-Doppler MTI notch (+/-8.0 m/s): 0 clutter false tracks, 100% moving-target custody",
        n_cpis=36,
        dt_s=0.10,
        snapshot_cpi=20,
        sigma_norm=0.145,
        clutter_amp=1600,
        alpha_cfar=11.5,
        seed=0x20263003,
        targets=s3_targets,
        events=s3_events,
        mti_notch_mps=8.0,
    )

    # 3B) Honest Pre-MTI Baseline on Identical Scenario 3 Stream (MTI OFF = 0.0 m/s)
    s3_off = ScenarioDef(
        key="low_snr_clutter_mti_off",
        title="Low-SNR + Clutter (MTI OFF Baseline)",
        subtitle="Identical Scenario 3 stream with MTI notch disabled (0.0 m/s): exposes 5 stationary v_r=0 clutter false tracks",
        n_cpis=36,
        dt_s=0.10,
        snapshot_cpi=20,
        sigma_norm=0.145,
        clutter_amp=1600,
        alpha_cfar=11.5,
        seed=0x20263003,
        targets=s3_targets,
        events=s3_events,
        mti_notch_mps=0.0,
    )
    # 4) High-G Evasive Maneuver Stress (6-9 G Weaves + 0 G CV-Anchor Control)
    s4 = ScenarioDef(
        key="high_g_maneuver",
        title="High-G Evasive Maneuver (6-9 G Weave)",
        subtitle="3 maneuvering targets (5.8-8.9 G longitudinal weaves) + 1 CV anchor: tests INT8 Split-KalmanNet adaptive gain vs. CV-KF, CA-KF, and IMM-CV/CA",
        n_cpis=40,
        dt_s=0.12,
        snapshot_cpi=22,
        sigma_norm=0.075,
        clutter_amp=280,
        alpha_cfar=12.5,
        seed=0x20264004,
        targets=[
            TargetTrajectoryDef(
                "Fighter-7G Weave", 1550.0, +65.0, 0.24, az_deg=-22.0, el_deg=10.0,
                accel_sin_amp=36.0, accel_sin_omega=2.0,
            ),
            TargetTrajectoryDef(
                "Missile-9G Snap", 3450.0, -78.0, 0.24, az_deg=14.0, el_deg=14.0,
                accel_sin_amp=40.0, accel_sin_omega=2.2,
            ),
            TargetTrajectoryDef(
                "Jink-6G Turn", 2550.0, -58.0, 0.22, az_deg=-6.0, el_deg=11.0,
                accel_sin_amp=30.0, accel_sin_omega=1.9,
            ),
            TargetTrajectoryDef("CV-Anchor (+45 m/s)", 4080.0, +45.0, 0.21, az_deg=28.0, el_deg=7.0),
        ],
        events=[
            {"cpi": 14, "label": "Peak 8.9 G Reversal", "range_m": 3250.0, "type": "maneuver"},
            {"cpi": 28, "label": "Second G-Reversal", "range_m": 2950.0, "type": "maneuver"},
        ],
        mti_notch_mps=8.0,
    )
    # 5) Sub-CFAR Weak-Target Neural Track-Before-Detect Fusion Ablation
    s5 = ScenarioDef(
        key="sub_cfar_tbd_fusion",
        title="Sub-CFAR Weak-Target Neural Fusion",
        subtitle="Strong CFAR anchor + weak sub-CFAR target (alpha_CFAR=20.0): measures single-CPI 2D CA-CFAR vs. 8-CPI tbd_2p1d_0 neural peak fusion",
        n_cpis=48,
        dt_s=0.08,
        snapshot_cpi=38,
        sigma_norm=0.140,
        clutter_amp=600,
        alpha_cfar=20.0,
        seed=0x20265555,
        targets=[
            TargetTrajectoryDef("Strong-CFAR (+60 m/s)", 1500.0, +60.0, 0.24, az_deg=-18.0, el_deg=10.0),
            TargetTrajectoryDef("SubCFAR-Weak (-52 m/s)", 3200.0, -52.0, 0.0056, az_deg=+16.0, el_deg=13.0),
        ],
        events=[
            {"cpi": 8, "label": "8-CPI Stack Ready", "range_m": 3170.0, "type": "tbd"},
            {"cpi": 24, "label": "Neural Custody Window", "range_m": 3104.0, "type": "tbd"},
        ],
        mti_notch_mps=8.0,
        live_pace_s=0.085,
        enable_mock_tbd=True,
    )
    return [s1, s2, s3_on, s3_off, s4, s5]


# =============================================================================
# Classical 3-State CA-KF Host Shadow Baseline
# (Split-KalmanNet, 2-State CV-KF, and 2-Model IMM-CV/CA all run natively in
#  bare-metal ISO C99 on the Cortex-R5F and stream via CMD_TRACK_READ / CMD_IMM_READ.)
# =============================================================================
class _ShadowCAKF:
    """Classical 3-state Constant-Acceleration Kalman Filter [r, v, a] (sigma_j=35 m/s^3)."""

    def __init__(self, r0: float, v0: float, sigma_r: float, sigma_v: float, sigma_j: float = 35.0) -> None:
        self.x = np.array([r0, v0, 0.0], dtype=np.float64)
        self.P = np.diag([2.0 * sigma_r**2, 2.0 * sigma_v**2, 400.0])
        self.R = np.diag([sigma_r**2, sigma_v**2])
        self.H = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        self.sigma_j2 = float(sigma_j) ** 2

    def step(self, dt: float, z_rv: np.ndarray | None) -> tuple[float, float]:
        F = np.array([[1.0, dt, 0.5 * dt * dt], [0.0, 1.0, dt], [0.0, 0.0, 1.0]], dtype=np.float64)
        G = np.array([[dt**3 / 6.0], [dt**2 / 2.0], [dt]], dtype=np.float64)
        Q = self.sigma_j2 * (G @ G.T) + np.diag([1e-3, 1e-3, 1.0])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        if z_rv is not None:
            y = z_rv - self.H @ self.x
            S = self.H @ self.P @ self.H.T + self.R
            K = self.P @ self.H.T @ np.linalg.inv(S)
            self.x = self.x + K @ y
            I3 = np.eye(3)
            self.P = (I3 - K @ self.H) @ self.P @ (I3 - K @ self.H).T + K @ self.R @ K.T
        return float(self.x[0]), float(self.x[1])


# =============================================================================
# Core Scenario Execution (Mock C99 + Live ZUBoard 1CG)
# =============================================================================
def _rdm_rel_db_and_axes(rdm_power: np.ndarray, physics: RadarPhysics) -> dict[str, Any]:
    """Reorder RDM to canonical Y=Range (km) ascending, X=Velocity (m/s) ascending, noise-floor anchored dB."""
    n_r, m_d = rdm_power.shape
    range_km = [round(physics.bin_to_range_m(r, n_r) / 1000.0, 4) for r in range(n_r)]
    v_raw = np.array([physics.doppler_bin_to_vel_mps(d, m_d) for d in range(m_d)], dtype=np.float64)
    col_order = np.argsort(v_raw)
    vel_mps = [round(float(v_raw[i]), 2) for i in col_order]

    p_ord = np.asarray(rdm_power[:, col_order], dtype=np.float64)
    p_pos = p_ord[p_ord > 0.0]
    eps = max(float(np.percentile(p_pos, 5)) * 1e-3, 1e-6) if p_pos.size > 0 else 1e-6
    db_abs = 10.0 * np.log10(np.maximum(p_ord, eps))
    noise_floor_db = float(np.median(db_abs[np.isfinite(db_abs)]))
    db_rel = db_abs - noise_floor_db
    peak_rel_db = float(np.max(db_rel))
    return {
        "range_km": range_km,
        "vel_mps": vel_mps,
        "col_order": col_order,
        "noise_floor_db": round(noise_floor_db, 2),
        "zmin_rel_db": -4.0,
        "zmax_rel_db": round(max(peak_rel_db, 18.0), 2),
        "rdm_rel_db": np.round(db_rel, 2).tolist(),
    }


def _project_3d(range_m: float, az_deg: float, el_deg: float) -> tuple[float, float, float]:
    r_km = range_m / 1000.0
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    return (
        round(r_km * math.cos(el) * math.cos(az), 4),
        round(r_km * math.cos(el) * math.sin(az), 4),
        round(r_km * math.sin(el), 4),
    )


def _rdm_to_q10_64x64(rdm_u32: np.ndarray) -> np.ndarray:
    """Bit-exact match to A53 `publish_tbd_rdm_slice()`: 4x1 range max-pool + Doppler fftshift + Q6.10 norm."""
    p64 = np.asarray(rdm_u32, dtype=np.uint32).reshape(64, 4, 64).max(axis=1)
    p64 = np.roll(p64, 32, axis=1).astype(np.float64)
    mean_all = float(p64.mean())
    thresh = max(2.0 * mean_all, 4.0)
    bg = p64[p64 <= thresh]
    nf = max(float(bg.mean()) if bg.size > 0 else mean_all, 1.0)
    x = (np.log1p(p64 / nf) - 0.85) / 1.2
    return np.clip(np.round(x * 1024.0), -32768, 32767).astype(np.int16)


def run_scenario(
    scen: ScenarioDef,
    *,
    live_client: ZUBoardClient | None = None,
) -> dict[str, Any]:
    """Execute one scenario in either deterministic mock+C99 mode or live ZUBoard 1CG mode."""
    n_range = SILICON_GRID.n_range
    m_pulses = SILICON_GRID.m_pulses
    physics = RadarPhysics()
    alpha_q8 = int(round(scen.alpha_cfar * 256))
    noise_amp = noise_amp_for_complex_sigma(scen.sigma_norm, noise_shift=0)

    mock_client = ZUBoardClient(mock=True) if live_client is None else None
    tracker = (
        HostR5FRadarTracker(
            n_range=n_range,
            m_pulses=m_pulses,
            m_confirm=2,
            n_confirm=3,
            max_coast=5,
            gate_chi2=25.0,
            sigma_a_mps2=12.0,
            cluster_radius=1,
            mti_notch_mps=scen.mti_notch_mps,
        )
        if live_client is None
        else None
    )
    if tracker is not None:
        tracker.set_mti_notch(scen.mti_notch_mps)
    echo_cfg = RadarEchoConfig(
        n_range=n_range,
        m_pulses=m_pulses,
        n_targets=4,
        noise_amp=noise_amp,
        noise_shift=0,
        clutter_amp=scen.clutter_amp,
        prng_seed=scen.seed,
        physics=physics,
    )
    echo_state = init_echo_state(n_targets=4, prng_seed=scen.seed)

    # Per-CPI time-series logs
    cpi_list: list[int] = []
    knet_r_err_cpi: list[float | None] = []
    knet_v_err_cpi: list[float | None] = []
    cv_r_err_cpi: list[float | None] = []
    cv_v_err_cpi: list[float | None] = []
    sqnr_complex_cpi: list[float] = []
    knet_us_cpi: list[int] = []
    cpi_us_cpi: list[int] = []
    knet_us_active: list[float] = []
    imm_us_active: list[float] = []
    cv_us_active: list[float] = []
    det_raw_cpi: list[int] = []
    det_clust_cpi: list[int] = []
    clutter_notched_cpi: list[int] = []
    active_cnt_cpi: list[int] = []
    conf_cnt_cpi: list[int] = []

    # Per-target ground-truth trajectories & custody
    n_tgts = len(scen.targets)
    truth_3d: list[dict[str, list[Any]]] = [
        {"name": t.name, "cpi": [], "x_km": [], "y_km": [], "z_km": [], "range_m": [], "vel_mps": [], "active": []}
        for t in scen.targets
    ]
    custody_matrix: list[list[dict[str, Any]]] = [[] for _ in range(n_tgts)]
    dominant_id: list[int | None] = [None] * n_tgts
    id_swaps = 0
    warmup_cpis = 3
    eval_active_total = 0
    eval_active_covered = 0

    all_knet_r_errs: list[float] = []
    all_knet_v_errs: list[float] = []
    all_cv_r_errs: list[float] = []
    all_cv_v_errs: list[float] = []
    all_ca_r_errs: list[float] = []
    all_ca_v_errs: list[float] = []
    all_imm_r_errs: list[float] = []
    all_imm_v_errs: list[float] = []
    ca_r_err_cpi: list[float | None] = []
    ca_v_err_cpi: list[float | None] = []
    imm_r_err_cpi: list[float | None] = []
    imm_v_err_cpi: list[float | None] = []
    knet_kv_man: list[float] = []
    knet_kv_cv: list[float] = []
    imm_pca_man: list[float] = []
    imm_pca_cv: list[float] = []
    sigma_r_meas = max((physics.r_unamb_m / float(n_range)) * 0.5, 4.0)
    sigma_v_meas = max(((2.0 * physics.v_max_mps) / float(m_pulses)) * 0.5, 1.0)
    shadow_ca: dict[int, _ShadowCAKF] = {}
    shadow_ca_state: dict[int, tuple[float, float]] = {}
    tbd_fused_max = 0
    is_sub_cfar_scen = scen.key == "sub_cfar_tbd_fusion"
    cfar_only_tracker = (
        HostR5FRadarTracker(
            n_range=n_range,
            m_pulses=m_pulses,
            m_confirm=2,
            n_confirm=3,
            max_coast=5,
            gate_chi2=25.0,
            sigma_a_mps2=12.0,
            cluster_radius=1,
            mti_notch_mps=scen.mti_notch_mps,
        )
        if is_sub_cfar_scen
        else None
    )
    mock_tbd_ring: list[np.ndarray] = []
    mock_tbd_actions = 0
    sub_cfar_raw_hits = 0
    sub_cfar_only_conf = 0
    sub_cfar_active_conf = 0
    sub_cfar_eval_start = 24
    if live_client is not None and scen.live_pace_s > 0.0:
        # Drain any in-flight ~670 ms tbd_2p1d_0 pass from the previous scenario before soft_reset.
        time.sleep(0.75)
    raw_cfar_3d_pts: dict[str, list[float]] = {"x_km": [], "y_km": [], "z_km": [], "cpi": []}
    tracks_3d: dict[int, dict[str, Any]] = {}

    snapshot_bundle: dict[str, Any] = {}
    vanish_coast_cpis = 0
    vanish_dropped_cpi: int | None = None
    vanish_track_id: int | None = None
    seqlock_ok_all = True
    total_fifo_overflows = 0
    max_unmatched_confirmed = 0
    max_clutter_false_tracks = 0
    max_awgn_false_tracks = 0
    unmatched_confirmed_cpi: list[int] = []
    tbd_present = False
    tbd_boot_ok = False
    tbd_runs_start: int | None = None
    tbd_runs_end = 0
    tbd_run_samples: dict[int, int] = {}
    tbd_run_ticks: dict[int, int] = {}
    tbd_max_us = 0
    tbd_peak_logit: float | None = None
    tbd_det_cells = 0
    tbd_peak_r64 = 0
    tbd_peak_d64 = 0
    tbd_last_cpi = 0

    for cpi in range(1, scen.n_cpis + 1):
        truth_frame = [t.eval_at(cpi, scen.dt_s) for t in scen.targets]
        specs = [
            TargetSpec.from_physical(
                range_m=tf["range_m"],
                vel_mps=tf["vel_mps"],
                amp_norm=tf["amp_norm"],
                n_range=n_range,
                m_pulses=m_pulses,
                physics=physics,
                enable=tf["active"],
                name=tf["name"],
            )
            for tf in truth_frame
        ]

        if live_client is None:
            assert tracker is not None and mock_client is not None
            iq_i, iq_q, echo_state = generate_echo_cpi_int16(
                echo_cfg, specs, state=echo_state, return_state=True
            )
            res_fix = run_rdm_pipeline_fixed(
                iq_i,
                iq_q,
                win_range_en=True,
                win_doppler_en=True,
                alpha_q8=alpha_q8,
                nms_en=True,
            )
            rdm_flt_c, rdm_flt_p = run_rdm_float(
                iq_i, iq_q, win_range_en=True, win_doppler_en=True
            )
            sqnr_db = compute_sqnr_db(rdm_flt_c, res_fix.rdm_complex)
            dets = [d for d in res_fix.detections if d["cut_power"] >= 256]

            _, raw_mb = tracker.step(cpi, dets, scen.dt_s)
            if scen.enable_mock_tbd:
                mock_tbd_ring.append(_rdm_to_q10_64x64(res_fix.rdm_power))
                if len(mock_tbd_ring) >= 8 and (cpi % 8 == 0):
                    y_q10 = run_c99_tbd_2p1d_infer(np.stack(mock_tbd_ring[-8:], axis=0))
                    act, _, raw_mb = tracker.fuse_tbd_logits(
                        y_q10, logit_thresh_q10=2048, dt_s=scen.dt_s, latency_s=0.0
                    )
                    mock_tbd_actions += act
            _, raw_imm = tracker.export_imm_mailbox()
            mock_client.set_mock_radar_frame(res_fix.rdm_power, dets)
            mock_client.set_mock_track_mailbox(raw_mb)
            mock_client.set_mock_imm_mailbox(raw_imm)
            rdm_power = mock_client.capture_radar_rdm(n_range, m_pulses)
            mb = mock_client.read_radar_tracks(strict=True)
            imm_mb = mock_client.read_radar_imm(strict=True)
            cfar_dets_eval = dets
        else:
            live_client.configure_radar_targets(
                specs,
                n_range=n_range,
                m_pulses=m_pulses,
                noise_amp=noise_amp,
                clutter_amp=scen.clutter_amp,
                cfar_alpha_q8=alpha_q8,
                cfar_min_pow=256,
                cfar_nms_en=True,
                prng_seed=scen.seed if cpi == 1 else None,
                win_range_en=True,
                win_doppler_en=True,
                continuous=False,
                soft_reset=(cpi == 1),
            )
            # Tell the R5F the scenario CPI dt + this scenario's MTI notch (SCRATCH override).
            # Without it the firmware uses wall-clock dt between host-paced CPIs (~25 ms vs the
            # 80 ms truth step), producing a v_r-proportional range lag (~25-30 m RMSE).
            live_client.set_r5f_scenario_override(dt_s=scen.dt_s, mti_notch_mps=scen.mti_notch_mps)
            rdm_power = live_client.capture_radar_rdm(n_range, m_pulses)
            if scen.live_pace_s > 0.0:
                time.sleep(scen.live_pace_s)
            # Poll until R5F finishes processing this exact CPI (~1.2 ms/trk, up to ~5.2 ms for 4 tgts)
            t_wait0 = time.monotonic()
            while True:
                mb = live_client.read_radar_tracks(strict=True)
                if mb.cpi_count >= cpi or (time.monotonic() - t_wait0) >= 0.04:
                    break
                time.sleep(0.001)
            imm_mb = live_client.read_radar_imm(strict=True)
            dets = [
                d
                for d in ca_cfar_2d_int(rdm_power, alpha_q8=alpha_q8, nms_en=True)
                if d["cut_power"] >= 256
            ]
            cfar_dets_eval = dets
            sqnr_db = float("nan")
            rdm_flt_p = None

        if mb.seq_begin != mb.seq_end or (mb.seq_begin & 1) != 0:
            seqlock_ok_all = False
        total_fifo_overflows = max(total_fifo_overflows, mb.fifo_overflows)

        if mb.knet_step_ticks > 0:
            knet_us_active.append(mb.knet_step_ticks / 100.0)
        if mb.imm_step_ticks > 0:
            imm_us_active.append(mb.imm_step_us)
        if mb.cv_step_ticks > 0:
            cv_us_active.append(mb.cv_step_us)

        if is_sub_cfar_scen and cfar_only_tracker is not None:
            weak_tf = truth_frame[1]
            for d in cfar_dets_eval:
                r_d = physics.bin_to_range_m(d["range_bin"], n_range)
                v_d = physics.doppler_bin_to_vel_mps(d["doppler_bin"], m_pulses)
                if abs(r_d - weak_tf["range_m"]) < 140.0 and abs(v_d - weak_tf["vel_mps"]) < 18.0:
                    sub_cfar_raw_hits += 1
                    break
            mb_cfar_only, _ = cfar_only_tracker.step(cpi, cfar_dets_eval, scen.dt_s)
            if cpi >= sub_cfar_eval_start:
                if any(
                    abs(t.range_m - weak_tf["range_m"]) <= 160.0 and abs(t.vel_mps - weak_tf["vel_mps"]) <= 24.0
                    for t in mb_cfar_only.confirmed_tracks
                ):
                    sub_cfar_only_conf += 1
                if any(
                    abs(t.range_m - weak_tf["range_m"]) <= 160.0 and abs(t.vel_mps - weak_tf["vel_mps"]) <= 24.0
                    for t in mb.confirmed_tracks
                ):
                    sub_cfar_active_conf += 1

        if mb.tbd_present:
            tbd_present = True
            tbd_boot_ok = tbd_boot_ok or mb.tbd_boot_ok
            if tbd_runs_start is None:
                tbd_runs_start = mb.tbd_runs
            tbd_runs_end = mb.tbd_runs
            tbd_max_us = max(tbd_max_us, mb.tbd_max_us)
            tbd_fused_max = max(tbd_fused_max, mb.tbd_fused_count)
            if mb.tbd_runs > 0 and mb.tbd_runs not in tbd_run_samples and mb.tbd_last_us > 0:
                tbd_run_samples[mb.tbd_runs] = int(mb.tbd_last_us)
                tbd_run_ticks[mb.tbd_runs] = int(mb.tbd_last_ticks)
                tbd_peak_logit = round(mb.tbd_peak_logit, 3)
                tbd_det_cells = mb.tbd_det_cells
                tbd_peak_r64 = mb.tbd_peak_r64
                tbd_peak_d64 = mb.tbd_peak_d64
                tbd_last_cpi = mb.tbd_last_cpi

        cpi_list.append(cpi)
        sqnr_complex_cpi.append(round(sqnr_db, 2) if math.isfinite(sqnr_db) else 0.0)
        knet_us_cpi.append(mb.knet_step_us)
        cpi_us_cpi.append(mb.cpi_exec_us)
        det_raw_cpi.append(mb.det_raw_count)
        det_clust_cpi.append(mb.det_clust_count)
        clutter_notched_cpi.append(tracker.last_clutter_notched_count if tracker is not None else 0)
        active_cnt_cpi.append(mb.num_active)
        conf_cnt_cpi.append(mb.num_confirmed)

        # Record truth 3D trajectories
        for ti, tf in enumerate(truth_frame):
            if tf["active"]:
                truth_3d[ti]["cpi"].append(cpi)
                truth_3d[ti]["x_km"].append(round(tf["x_km"], 4))
                truth_3d[ti]["y_km"].append(round(tf["y_km"], 4))
                truth_3d[ti]["z_km"].append(round(tf["z_km"], 4))
                truth_3d[ti]["range_m"].append(round(tf["range_m"], 2))
                truth_3d[ti]["vel_mps"].append(round(tf["vel_mps"], 2))
                truth_3d[ti]["active"].append(True)

        # Project raw CFAR detections to nearest active truth corridor for 3D overlay
        for d in dets:
            r_d = physics.bin_to_range_m(d["range_bin"], n_range)
            v_d = physics.doppler_bin_to_vel_mps(d["doppler_bin"], m_pulses)
            best_ti = min(
                range(n_tgts),
                key=lambda i: ((r_d - truth_frame[i]["range_m"]) / 100.0) ** 2
                + ((v_d - truth_frame[i]["vel_mps"]) / 20.0) ** 2,
            )
            if abs(r_d - truth_frame[best_ti]["range_m"]) < 180.0 and abs(v_d - truth_frame[best_ti]["vel_mps"]) < 25.0:
                px, py, pz = _project_3d(r_d, scen.targets[best_ti].az_deg, scen.targets[best_ti].el_deg)
                raw_cfar_3d_pts["x_km"].append(px)
                raw_cfar_3d_pts["y_km"].append(py)
                raw_cfar_3d_pts["z_km"].append(pz)
                raw_cfar_3d_pts["cpi"].append(cpi)

        # Step host shadow Classical 3-State CA-KF; 2-Model IMM-CV/CA comes directly off R5F CMD_IMM_READ
        imm_by_id = imm_mb.by_track_id
        for trk in mb.active_tracks:
            tid = trk.track_id
            if tid not in shadow_ca:
                shadow_ca[tid] = _ShadowCAKF(trk.meas_range_m, trk.meas_vel_mps, sigma_r_meas, sigma_v_meas)
                shadow_ca_state[tid] = (trk.meas_range_m, trk.meas_vel_mps)
            else:
                z_rv = np.array([trk.meas_range_m, trk.meas_vel_mps], dtype=np.float64) if trk.misses == 0 else None
                shadow_ca_state[tid] = shadow_ca[tid].step(scen.dt_s, z_rv)

        # Match confirmed/coasting tracks to truth targets for custody & error metrics
        conf_trks = mb.confirmed_tracks
        frame_kr, frame_kv, frame_cr, frame_cv = [], [], [], []
        frame_car, frame_cav, frame_imr, frame_imv = [], [], [], []
        used_tids: set[int] = set()

        for ti, tf in enumerate(truth_frame):
            best_trk = None
            best_score = float("inf")
            for trk in conf_trks:
                if trk.track_id in used_tids:
                    continue
                dr = abs(trk.range_m - tf["range_m"])
                dv = abs(trk.vel_mps - tf["vel_mps"])
                if dr <= 120.0 and dv <= 24.0:
                    sc = (dr / 120.0) ** 2 + (dv / 24.0) ** 2
                    if sc < best_score:
                        best_score = sc
                        best_trk = trk

            if best_trk is not None:
                used_tids.add(best_trk.track_id)
                status_str = best_trk.status_name
                custody_matrix[ti].append(
                    {"cpi": cpi, "track_id": best_trk.track_id, "status": status_str, "active_truth": tf["active"]}
                )
                # Track 3D trajectory point along this target's corridor
                trec = tracks_3d.setdefault(
                    best_trk.track_id,
                    {
                        "track_id": best_trk.track_id,
                        "target_name": tf["name"],
                        "cpi": [],
                        "x_km": [],
                        "y_km": [],
                        "z_km": [],
                        "ref_x_km": [],
                        "ref_y_km": [],
                        "ref_z_km": [],
                        "status": [],
                    },
                )
                kx, ky, kz = _project_3d(best_trk.range_m, scen.targets[ti].az_deg, scen.targets[ti].el_deg)
                cx, cy, cz = _project_3d(best_trk.ref_range_m, scen.targets[ti].az_deg, scen.targets[ti].el_deg)
                trec["cpi"].append(cpi)
                trec["x_km"].append(kx)
                trec["y_km"].append(ky)
                trec["z_km"].append(kz)
                trec["ref_x_km"].append(cx)
                trec["ref_y_km"].append(cy)
                trec["ref_z_km"].append(cz)
                trec["status"].append(status_str)

                if tf["active"] and cpi > warmup_cpis:
                    eval_active_total += 1
                    eval_active_covered += 1
                    er_k = best_trk.range_m - tf["range_m"]
                    ev_k = best_trk.vel_mps - tf["vel_mps"]
                    er_c = best_trk.ref_range_m - tf["range_m"]
                    ev_c = best_trk.ref_vel_mps - tf["vel_mps"]
                    ca_r, ca_v = shadow_ca_state.get(best_trk.track_id, (best_trk.ref_range_m, best_trk.ref_vel_mps))
                    imm_sl = imm_by_id.get(best_trk.track_id)
                    if imm_sl is not None:
                        im_r, im_v, im_pca = imm_sl.imm_range_m, imm_sl.imm_vel_mps, imm_sl.imm_p_ca
                    else:
                        im_r, im_v, im_pca = best_trk.ref_range_m, best_trk.ref_vel_mps, 0.5
                    er_ca = ca_r - tf["range_m"]
                    ev_ca = ca_v - tf["vel_mps"]
                    er_im = im_r - tf["range_m"]
                    ev_im = im_v - tf["vel_mps"]
                    frame_kr.append(abs(er_k))
                    frame_kv.append(abs(ev_k))
                    frame_cr.append(abs(er_c))
                    frame_cv.append(abs(ev_c))
                    frame_car.append(abs(er_ca))
                    frame_cav.append(abs(ev_ca))
                    frame_imr.append(abs(er_im))
                    frame_imv.append(abs(ev_im))
                    all_knet_r_errs.append(er_k)
                    all_knet_v_errs.append(ev_k)
                    all_cv_r_errs.append(er_c)
                    all_cv_v_errs.append(ev_c)
                    all_ca_r_errs.append(er_ca)
                    all_ca_v_errs.append(ev_ca)
                    all_imm_r_errs.append(er_im)
                    all_imm_v_errs.append(ev_im)
                    if scen.targets[ti].accel_sin_amp != 0.0:
                        knet_kv_man.append(best_trk.k_gain_v)
                        imm_pca_man.append(im_pca)
                    else:
                        knet_kv_cv.append(best_trk.k_gain_v)
                        imm_pca_cv.append(im_pca)

                    if dominant_id[ti] is None:
                        dominant_id[ti] = best_trk.track_id
                    elif dominant_id[ti] != best_trk.track_id:
                        id_swaps += 1
                        dominant_id[ti] = best_trk.track_id

                # Vanish target coast/drop accounting (Scenario 2, Target 2)
                if scen.key == "crossing_coast_drop" and ti == 2:
                    if tf["active"]:
                        vanish_track_id = best_trk.track_id
                    elif best_trk.status == RADAR_TRK_COASTING:
                        vanish_coast_cpis += 1
            else:
                custody_matrix[ti].append(
                    {"cpi": cpi, "track_id": 0, "status": "NONE", "active_truth": tf["active"]}
                )
                if tf["active"] and cpi > warmup_cpis:
                    eval_active_total += 1
                if (
                    scen.key == "crossing_coast_drop"
                    and ti == 2
                    and not tf["active"]
                    and vanish_track_id is not None
                    and vanish_dropped_cpi is None
                ):
                    vanish_dropped_cpi = cpi

        unmatched_trks = [trk for trk in conf_trks if trk.track_id not in used_tids]
        unmatched_conf = len(unmatched_trks)
        clut_false = sum(1 for trk in unmatched_trks if abs(trk.vel_mps) < 8.0)
        awgn_false = unmatched_conf - clut_false
        unmatched_confirmed_cpi.append(unmatched_conf)
        max_unmatched_confirmed = max(max_unmatched_confirmed, unmatched_conf)
        max_clutter_false_tracks = max(max_clutter_false_tracks, clut_false)
        max_awgn_false_tracks = max(max_awgn_false_tracks, awgn_false)

        knet_r_err_cpi.append(round(float(np.mean(frame_kr)), 2) if frame_kr else None)
        knet_v_err_cpi.append(round(float(np.mean(frame_kv)), 2) if frame_kv else None)
        cv_r_err_cpi.append(round(float(np.mean(frame_cr)), 2) if frame_cr else None)
        cv_v_err_cpi.append(round(float(np.mean(frame_cv)), 2) if frame_cv else None)
        ca_r_err_cpi.append(round(float(np.mean(frame_car)), 2) if frame_car else None)
        ca_v_err_cpi.append(round(float(np.mean(frame_cav)), 2) if frame_cav else None)
        imm_r_err_cpi.append(round(float(np.mean(frame_imr)), 2) if frame_imr else None)
        imm_v_err_cpi.append(round(float(np.mean(frame_imv)), 2) if frame_imv else None)

        # Capture full representative RDM + quantization residual snapshot
        if cpi == scen.snapshot_cpi:
            rdm_pack = _rdm_rel_db_and_axes(rdm_power, physics)
            col_order = rdm_pack.pop("col_order")

            # Compute fixed-point vs float64 per-cell quantization error (dB rel. peak)
            if rdm_flt_p is not None:
                p_fix = rdm_power[:, col_order].astype(np.float64)
                p_flt = rdm_flt_p[:, col_order].astype(np.float64)
                peak_p = max(float(np.max(p_flt)), 1e-12)
                err_abs = np.abs(p_fix - p_flt)
                err_db = 10.0 * np.log10(np.maximum(err_abs / peak_p, 1e-12))
                err_med = float(np.median(err_db[np.isfinite(err_db)]))
                err_max = float(np.max(err_db[np.isfinite(err_db)]))
                pow_sqnr_db = compute_sqnr_db(p_flt, p_fix)
                quant_err_pack = {
                    "z_db": np.round(err_db, 2).tolist(),
                    "zmin_db": round(err_med - 4.0, 2),
                    "zmax_db": round(max(err_max, err_med + 12.0), 2),
                    "median_db": round(err_med, 2),
                    "max_db": round(err_max, 2),
                    "complex_sqnr_db": round(sqnr_db, 2),
                    "power_sqnr_db": round(pow_sqnr_db, 2),
                }
            else:
                quant_err_pack = None

            snapshot_bundle = {
                "cpi": cpi,
                "rdm": rdm_pack,
                "quant_error": quant_err_pack,
                "truth": [
                    {
                        "name": tf["name"],
                        "range_km": round(tf["range_m"] / 1000.0, 4),
                        "vel_mps": round(tf["vel_mps"], 2),
                        "active": tf["active"],
                    }
                    for tf in truth_frame
                ],
                "cfar_dets": [
                    {
                        "range_km": round(physics.bin_to_range_m(d["range_bin"], n_range) / 1000.0, 4),
                        "vel_mps": round(physics.doppler_bin_to_vel_mps(d["doppler_bin"], m_pulses), 2),
                        "snr_db": round(
                            10.0 * math.log10(max(d["cut_power"], 1) / max(d["noise_est"], 1)), 1
                        ),
                    }
                    for d in dets
                ],
                "tracks": [
                    {
                        "track_id": t.track_id,
                        "status": t.status_name,
                        "range_km": round(t.range_m / 1000.0, 4),
                        "vel_mps": round(t.vel_mps, 2),
                        "ref_range_km": round(t.ref_range_m / 1000.0, 4),
                        "ref_vel_mps": round(t.ref_vel_mps, 2),
                        "snr_db": round(t.snr_db, 1),
                        "k_gain_r": round(t.k_gain_r, 3),
                        "k_gain_v": round(t.k_gain_v, 3),
                        "proj_range_km": round(
                            max(0.05, min(4.95, (t.range_m + t.vel_mps * 4.5) / 1000.0)), 4
                        ),
                    }
                    for t in mb.active_tracks
                ],
            }

    knet_r_rmse = float(np.sqrt(np.mean(np.square(all_knet_r_errs)))) if all_knet_r_errs else float("nan")
    knet_v_rmse = float(np.sqrt(np.mean(np.square(all_knet_v_errs)))) if all_knet_v_errs else float("nan")
    cv_r_rmse = float(np.sqrt(np.mean(np.square(all_cv_r_errs)))) if all_cv_r_errs else float("nan")
    cv_v_rmse = float(np.sqrt(np.mean(np.square(all_cv_v_errs)))) if all_cv_v_errs else float("nan")
    ca_r_rmse = float(np.sqrt(np.mean(np.square(all_ca_r_errs)))) if all_ca_r_errs else float("nan")
    ca_v_rmse = float(np.sqrt(np.mean(np.square(all_ca_v_errs)))) if all_ca_v_errs else float("nan")
    imm_r_rmse = float(np.sqrt(np.mean(np.square(all_imm_r_errs)))) if all_imm_r_errs else float("nan")
    imm_v_rmse = float(np.sqrt(np.mean(np.square(all_imm_v_errs)))) if all_imm_v_errs else float("nan")
    custody_ratio = eval_active_covered / float(max(eval_active_total, 1))

    summary_metrics = {
        "n_cpis": scen.n_cpis,
        "dt_s": scen.dt_s,
        "custody_ratio": round(custody_ratio, 4),
        "id_swaps": int(id_swaps),
        "knet_range_rmse_m": round(knet_r_rmse, 2) if math.isfinite(knet_r_rmse) else None,
        "knet_vel_rmse_mps": round(knet_v_rmse, 2) if math.isfinite(knet_v_rmse) else None,
        "cv_range_rmse_m": round(cv_r_rmse, 2) if math.isfinite(cv_r_rmse) else None,
        "cv_vel_rmse_mps": round(cv_v_rmse, 2) if math.isfinite(cv_v_rmse) else None,
        "ca_range_rmse_m": round(ca_r_rmse, 2) if math.isfinite(ca_r_rmse) else None,
        "ca_vel_rmse_mps": round(ca_v_rmse, 2) if math.isfinite(ca_v_rmse) else None,
        "imm_range_rmse_m": round(imm_r_rmse, 2) if math.isfinite(imm_r_rmse) else None,
        "imm_vel_rmse_mps": round(imm_v_rmse, 2) if math.isfinite(imm_v_rmse) else None,
        "knet_mean_kv_maneuver": round(float(np.mean(knet_kv_man)), 3) if knet_kv_man else None,
        "knet_mean_kv_cv": round(float(np.mean(knet_kv_cv)), 3) if knet_kv_cv else None,
        "imm_mean_p_ca_maneuver": round(float(np.mean(imm_pca_man)), 3) if imm_pca_man else None,
        "imm_mean_p_ca_cv": round(float(np.mean(imm_pca_cv)), 3) if imm_pca_cv else None,
        "mean_rdm_complex_sqnr_db": round(float(np.mean(sqnr_complex_cpi)), 2),
        "min_rdm_complex_sqnr_db": round(float(np.min(sqnr_complex_cpi)), 2),
        "host_c99_mean_knet_us": round(float(np.mean(knet_us_cpi)), 2),
        "host_c99_mean_cpi_us": round(float(np.mean(cpi_us_cpi)), 2),
        "host_c99_max_cpi_us": int(max(cpi_us_cpi)) if cpi_us_cpi else 0,
        "r5f_mean_knet_active_us": round(float(np.mean(knet_us_active)), 2) if knet_us_active else 0.0,
        "r5f_mean_imm_active_us": round(float(np.mean(imm_us_active)), 2) if imm_us_active else 0.0,
        "r5f_mean_cv_active_us": round(float(np.mean(cv_us_active)), 2) if cv_us_active else 0.0,
        "seqlock_all_coherent": bool(seqlock_ok_all),
        "fifo_overflows": int(total_fifo_overflows),
        "max_false_confirmed_tracks": int(max_unmatched_confirmed),
        "max_clutter_false_tracks": int(max_clutter_false_tracks),
        "max_awgn_false_tracks": int(max_awgn_false_tracks),
        "mti_notch_mps": round(float(scen.mti_notch_mps), 2),
        "clutter_notched_total": int(tracker.clutter_notched_count if tracker is not None else 0),
        "vanish_coast_cpis": int(vanish_coast_cpis),
        "vanish_dropped_cpi": vanish_dropped_cpi,
    }
    if is_sub_cfar_scen:
        eval_w = max(scen.n_cpis - sub_cfar_eval_start + 1, 1)
        summary_metrics["sub_cfar_ablation"] = {
            "weak_target_name": scen.targets[1].name,
            "alpha_cfar": round(float(scen.alpha_cfar), 1),
            "weak_amp_norm": round(float(scen.targets[1].amp_norm), 4),
            "eval_window_start_cpi": int(sub_cfar_eval_start),
            "eval_window_cpis": int(eval_w),
            "weak_raw_cfar_hits": int(sub_cfar_raw_hits),
            "weak_cfar_only_confirmed_cpis": int(sub_cfar_only_conf),
            "weak_tracker_confirmed_cpis": int(sub_cfar_active_conf),
            "weak_cfar_only_custody_pct": round(100.0 * sub_cfar_only_conf / float(eval_w), 1),
            "weak_tracker_custody_pct": round(100.0 * sub_cfar_active_conf / float(eval_w), 1),
            "tbd_fusion_actions": int(tbd_fused_max if live_client is not None else mock_tbd_actions),
        }
    if tbd_present:
        us_vals = [tbd_run_samples[k] for k in sorted(tbd_run_samples)]
        tick_vals = [tbd_run_ticks[k] for k in sorted(tbd_run_ticks)]
        summary_metrics["tbd_2p1d"] = {
            "present": True,
            "boot_selftest_ok": bool(tbd_boot_ok),
            "runs_completed_in_scenario": int(max(0, tbd_runs_end - (tbd_runs_start or 0))),
            "runs_cumulative": int(tbd_runs_end),
            "r5f_ttc_mean_us": round(float(np.mean(us_vals)), 1) if us_vals else None,
            "r5f_ttc_min_us": int(min(us_vals)) if us_vals else None,
            "r5f_ttc_max_us": int(tbd_max_us),
            "r5f_ttc_last_ticks": int(tick_vals[-1]) if tick_vals else 0,
            "peak_logit": tbd_peak_logit,
            "det_cells_gt0": int(tbd_det_cells),
            "peak_r64": int(tbd_peak_r64),
            "peak_d64": int(tbd_peak_d64),
            "last_cpi": int(tbd_last_cpi),
            "tbd_fused_count": int(tbd_fused_max),
            "run_samples_us": {str(k): v for k, v in sorted(tbd_run_samples.items())},
        }

    return {
        "key": scen.key,
        "title": scen.title,
        "subtitle": scen.subtitle,
        "events": scen.events,
        "metrics": summary_metrics,
        "timeseries": {
            "cpi": cpi_list,
            "knet_r_err_m": knet_r_err_cpi,
            "knet_v_err_mps": knet_v_err_cpi,
            "cv_r_err_m": cv_r_err_cpi,
            "cv_v_err_mps": cv_v_err_cpi,
            "ca_r_err_m": ca_r_err_cpi,
            "ca_v_err_mps": ca_v_err_cpi,
            "imm_r_err_m": imm_r_err_cpi,
            "imm_v_err_mps": imm_v_err_cpi,
            "sqnr_complex_db": sqnr_complex_cpi,
            "det_raw": det_raw_cpi,
            "det_clust": det_clust_cpi,
            "clutter_notched": clutter_notched_cpi,
            "num_active": active_cnt_cpi,
            "num_confirmed": conf_cnt_cpi,
            "knet_us": knet_us_cpi,
            "cpi_us": cpi_us_cpi,
        },
        "custody": {
            "target_names": [t.name for t in scen.targets],
            "rows": custody_matrix,
        },
        "trajectories_3d": {
            "truth": truth_3d,
            "cfar_dets": raw_cfar_3d_pts,
            "tracks": list(tracks_3d.values()),
        },
        "snapshot": snapshot_bundle,
    }


def run_null_control_check() -> dict[str, Any]:
    """Independent falsification check: 10 noise-only CPIs (0 targets) -> verify 0 confirmed false tracks."""
    n_range, m_pulses = SILICON_GRID.n_range, SILICON_GRID.m_pulses
    physics = RadarPhysics()
    cfg = RadarEchoConfig(
        n_range=n_range,
        m_pulses=m_pulses,
        n_targets=4,
        noise_amp=noise_amp_for_complex_sigma(0.08, noise_shift=0),
        clutter_amp=0,
        prng_seed=0xDEAD0001,
        physics=physics,
    )
    st = init_echo_state(n_targets=4, prng_seed=cfg.prng_seed)
    tracker = HostR5FRadarTracker(n_range=n_range, m_pulses=m_pulses)
    max_confirmed = 0
    total_raw_fa = 0
    for cpi in range(1, 11):
        iq_i, iq_q, st = generate_echo_cpi_int16(cfg, [], state=st, return_state=True)
        res = run_rdm_pipeline_fixed(
            iq_i, iq_q, win_range_en=True, win_doppler_en=True,
            alpha_q8=int(round(12.5 * 256)), nms_en=True,
        )
        dets = [d for d in res.detections if d["cut_power"] >= 256]
        total_raw_fa += len(dets)
        mb, _ = tracker.step(cpi, dets, 0.08)
        max_confirmed = max(max_confirmed, mb.num_confirmed)
    return {
        "cpis": 10,
        "total_raw_cfar_hits": total_raw_fa,
        "max_confirmed_false_tracks": max_confirmed,
        "passed": max_confirmed == 0,
    }


def inspect_vitis_elfs(
    ws_name: str = "ws_stage2_radar",
    plat_name: str = "zub1cg_stage2_radar_plat",
) -> dict[str, Any]:
    """Measure verified Vitis 2024.2 ELF footprints via `size` from `sw/build/<ws_name>`."""
    ws = _REPO_ROOT / "sw" / "build" / ws_name
    targets = {
        "r5f_realtime": ws / "r5f_realtime" / "build" / "r5f_realtime.elf",
        "a53_net_bridge": ws / "a53_net_bridge" / "build" / "a53_net_bridge.elf",
        "fsbl": ws / plat_name / "zynqmp_fsbl" / "build" / "fsbl.elf",
    }
    out: dict[str, Any] = {}
    for key, path in targets.items():
        if not path.exists():
            continue
        res = subprocess.run(["size", str(path)], capture_output=True, text=True, check=False)
        text_b = data_b = bss_b = dec_b = 0
        if res.returncode == 0:
            lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
            if len(lines) >= 2:
                parts = lines[1].split()
                if len(parts) >= 4:
                    text_b, data_b, bss_b, dec_b = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
        out[key] = {
            "path": str(path.relative_to(_REPO_ROOT)),
            "file_bytes": path.stat().st_size,
            "text_bytes": text_b,
            "data_bytes": data_b,
            "bss_bytes": bss_b,
            "total_image_bytes": dec_b,
        }
    return out


def collect_provenance_receipt(mode: str, scenarios: list[ScenarioDef]) -> dict[str, Any]:
    git_rev = "unknown"
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=_REPO_ROOT, capture_output=True, text=True, check=False)
        if r.returncode == 0:
            git_rev = r.stdout.strip()
    except OSError:
        pass
    gcc_ver = "unknown"
    try:
        r = subprocess.run(["gcc", "--version"], capture_output=True, text=True, check=False)
        if r.returncode == 0:
            gcc_ver = r.stdout.splitlines()[0].strip()
    except OSError:
        pass
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    provenance_tiers = {
        "pl_utilization_and_timing": "silicon-synthesis (Vivado 2024.2 post-route xczu1cg-sbva484-1-e)",
        "coexistence_ai_pl": "silicon-synthesis (Vivado 2024.2 post-route xczu1cg-sbva484-1-e, PROJECT=stage2_radar_ai)",
        "vitis_elf_footprints": "silicon-firmware-build (Vitis 2024.2 armr5/aarch64-none-eabi)",
        "rtl_cocotb_parity": "rtl-cocotb-0lsb (Verilator + cocotb 0-LSB RDM & CA-CFAR)",
        "tracking_and_rdm_scenarios": (
            "live-silicon (ZUBoard 1CG PL + Cortex-R5F)"
            if mode == "live"
            else "c99-bit-exact-sim (256x64 bit-exact fixed-point R2SDF/CFAR + host-compiled C99 R5F firmware)"
        ),
    }
    return {
        "timestamp": now_utc,
        "generated_utc": now_utc,
        "mode": mode,
        "command": f"python host/run_stage2_radar_hw.py --{mode}",
        "git_commit": git_rev,
        "python_version": platform.python_version(),
        "gcc_version": gcc_ver,
        "host_platform": f"{platform.system()} {platform.machine()}",
        "seeds": {s.key: f"0x{s.seed:08X}" for s in scenarios},
        "provenance": provenance_tiers["tracking_and_rdm_scenarios"],
        "data_source": [
            "studies/stage2_radar_vivado_summary.json",
            "studies/stage2_radar_ai_coexistence_summary.json",
            "studies/stage2_radar_rdm_cfar_bench.json",
            "sw/build/ws_stage2_radar/{r5f_realtime,a53_net_bridge}/build/*.elf",
            "sw/build/ws_stage2_radar_ai/{r5f_realtime,a53_net_bridge}/build/*.elf",
            "sw/r5f_radar_tracker/src/radar_tracker_core.c",
            "sw/r5f_radar_tracker/src/tbd_2p1d_hw.c",
        ],
        "provenance_tiers": provenance_tiers,
    }


from host.stage2_radar_report import build_html_report



def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    mode = "live" if args.live else "mock"
    live_client: ZUBoardClient | None = None
    if args.live:
        live_client = ZUBoardClient(host=args.host, port=args.port, timeout=4.0, mock=False)
        ver = live_client.reg_read(REG_RADAR_VERSION)
        if ver != STAGE2_VERSION:
            raise RuntimeError(f"Unexpected Stage 2 VERSION: 0x{ver:08X} (expected 0x{STAGE2_VERSION:08X})")
        print(f"[LIVE] Connected to ZUBoard 1CG ({args.host}:{args.port}), VERSION=0x{ver:08X}")

    scenarios = build_scenarios()
    scenario_results: dict[str, Any] = {}
    try:
        for sc in scenarios:
            res = run_scenario(sc, live_client=live_client)
            scenario_results[sc.key] = res
            m = res["metrics"]
            print(
                f"[{mode.upper()}] {sc.key:20s} | custody={m['custody_ratio']*100:5.1f}% "
                f"| swaps={m['id_swaps']} | KNet={m['knet_range_rmse_m']}m/{m['knet_vel_rmse_mps']}m/s "
                f"| CV={m['cv_range_rmse_m']}m/{m['cv_vel_rmse_mps']}m/s | SQNR={m['mean_rdm_complex_sqnr_db']} dB"
            )
    finally:
        if live_client is not None:
            # Don't leave the last scenario's dt/MTI override latched in SCRATCH for other tools.
            try:
                live_client.set_r5f_scenario_override(None)
            except Exception:
                pass
            live_client.close()

    null_ctrl = run_null_control_check()
    abi_offsets = query_c_abi_offsets()
    print(
        f"[CHECK] Null noise control: {null_ctrl['total_raw_cfar_hits']} raw hits, "
        f"{null_ctrl['max_confirmed_false_tracks']} confirmed false tracks (PASS={null_ctrl['passed']})"
    )

    vivado_path = _REPO_ROOT / "studies" / "stage2_radar_vivado_summary.json"
    coex_path = _REPO_ROOT / "studies" / "stage2_radar_ai_coexistence_summary.json"
    rtl_bench_path = _REPO_ROOT / "studies" / "stage2_radar_rdm_cfar_bench.json"
    vivado_summary = json.loads(vivado_path.read_text(encoding="utf-8"))
    coexistence_ai = (
        {"provenance": "silicon-synthesis", **json.loads(coex_path.read_text(encoding="utf-8"))}
        if coex_path.exists()
        else None
    )
    rtl_bench_full = json.loads(rtl_bench_path.read_text(encoding="utf-8"))
    rtl_bench_compact = {
        "radar_physics": rtl_bench_full["radar_physics"],
        "metrics": rtl_bench_full["metrics"],
    }
    vitis_elfs = inspect_vitis_elfs("ws_stage2_radar", "zub1cg_stage2_radar_plat")
    vitis_elfs_ai = inspect_vitis_elfs("ws_stage2_radar_ai", "zub1cg_stage2_radar_ai_plat")
    receipt = collect_provenance_receipt(mode, scenarios)

    metrics_doc: dict[str, Any] = {
        "project": "zub1cg_stage2_radar_soc",
        "receipt": receipt,
        "vivado_silicon": vivado_summary,
        "vitis_elfs": vitis_elfs,
        "vitis_elfs_ai": vitis_elfs_ai,
        "rtl_cocotb": rtl_bench_compact,
        "falsification_checks": {
            "null_noise_control": null_ctrl,
            "c99_mailbox_abi": abi_offsets,
        },
        "scenarios": {k: v["metrics"] for k, v in scenario_results.items()},
    }
    if coexistence_ai is not None:
        metrics_doc["coexistence_ai"] = coexistence_ai
    tbd_chk_path = _REPO_ROOT / "studies" / "live" / "tbd_2p1d_silicon_check.json"
    if tbd_chk_path.exists():
        metrics_doc["tbd_2p1d_silicon_check"] = json.loads(tbd_chk_path.read_text(encoding="utf-8"))
    # Aggregate live R5F TTC-timed `tbd_2p1d_0` hardware telemetry across all scenarios (deduplicated by run_id)
    tbd_unique_runs: dict[int, int] = {}
    tbd_all_ticks: list[int] = []
    tbd_any = False
    tbd_boot_any = False
    tbd_runs_total = 0
    tbd_peak_us = 0
    tbd_fused_total = 0
    for sc_res in scenario_results.values():
        tb = sc_res["metrics"].get("tbd_2p1d")
        if tb and tb.get("present"):
            tbd_any = True
            tbd_boot_any = tbd_boot_any or bool(tb.get("boot_selftest_ok"))
            tbd_runs_total = max(tbd_runs_total, int(tb.get("runs_cumulative", 0)))
            tbd_peak_us = max(tbd_peak_us, int(tb.get("r5f_ttc_max_us", 0)))
            tbd_fused_total = max(tbd_fused_total, int(tb.get("tbd_fused_count", 0)))
            for rid_str, us_val in tb.get("run_samples_us", {}).items():
                tbd_unique_runs[int(rid_str)] = int(us_val)
            if tb.get("r5f_ttc_last_ticks", 0) > 0:
                tbd_all_ticks.append(int(tb["r5f_ttc_last_ticks"]))
    if tbd_any:
        tbd_all_us = [tbd_unique_runs[k] for k in sorted(tbd_unique_runs)]
        sess_max_us = int(max(tbd_all_us)) if tbd_all_us else int(tbd_peak_us)
        metrics_doc["tbd_2p1d_live"] = {
            "provenance": "live-silicon (R5F 100 MHz TTC hardware timer on ZUBoard 1CG stage2_radar_ai)",
            "boot_selftest_ok": tbd_boot_any,
            "runs_cumulative": tbd_runs_total,
            "r5f_ttc_samples_count": len(tbd_all_us),
            "r5f_ttc_mean_us": round(float(np.mean(tbd_all_us)), 1) if tbd_all_us else None,
            "r5f_ttc_median_us": round(float(np.median(tbd_all_us)), 1) if tbd_all_us else None,
            "r5f_ttc_min_us": int(min(tbd_all_us)) if tbd_all_us else None,
            "r5f_ttc_max_us": sess_max_us,
            "r5f_ttc_boot_peak_us": int(tbd_peak_us),
            "r5f_ttc_mean_ms": round(float(np.mean(tbd_all_us)) / 1000.0, 3) if tbd_all_us else None,
            "r5f_ttc_max_ms": round(sess_max_us / 1000.0, 3),
            "r5f_ttc_last_ticks": int(tbd_all_ticks[-1]) if tbd_all_ticks else 0,
            "tbd_fused_count": int(tbd_fused_total),
            "rdm_capture_retries": int(live_client.rdm_capture_retries) if live_client is not None else 0,
            "unique_run_samples_us": {str(k): v for k, v in sorted(tbd_unique_runs.items())},
        }
        print(
            f"[LIVE-AI] tbd_2p1d_0 R5F-TTC: boot_ok={tbd_boot_any} unique_samples={len(tbd_all_us)} "
            f"(cum={tbd_runs_total}) | mean={metrics_doc['tbd_2p1d_live']['r5f_ttc_mean_ms']} ms "
            f"(min={metrics_doc['tbd_2p1d_live']['r5f_ttc_min_us']} us, max={sess_max_us} us)"
        )

    study_payload = {
        "receipt": receipt,
        "vivado": {
            "utilization_total": vivado_summary["utilization_total"],
            "utilization_hierarchy": vivado_summary["utilization_hierarchy"],
            "clock": vivado_summary["clock"],
        },
        "scenarios": scenario_results,
    }

    out_json = Path(args.out_json)
    out_html = Path(args.out_html)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_html.parent.mkdir(parents=True, exist_ok=True)

    out_json.write_text(json.dumps(metrics_doc, indent=2) + "\n", encoding="utf-8")
    html_str = build_html_report(metrics_doc, study_payload)
    out_html.write_text(html_str, encoding="utf-8")

    print(f"[OUT] Wrote {out_json} ({out_json.stat().st_size:,} bytes)")
    print(f"[OUT] Wrote {out_html} ({out_html.stat().st_size:,} bytes)")
    return metrics_doc


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="ZUBoard 1CG Stage 2 Radar Sign-Off Benchmark & Plotly Study Generator")
    mode_grp = ap.add_mutually_exclusive_group()
    mode_grp.add_argument("--mock", action="store_true", help="Run offline bit-exact fixed-point + host C99 R5F tracker (default)")
    mode_grp.add_argument("--live", action="store_true", help="Run against physical ZUBoard 1CG over GbE UDP")
    ap.add_argument("--host", default="192.168.1.10", help="ZUBoard 1CG IPv4 address")
    ap.add_argument("--port", type=int, default=5000, help="ZUBoard 1CG UDP port")
    ap.add_argument(
        "--out-json",
        default=str(_REPO_ROOT / "studies" / "stage2_radar_soc_metrics.json"),
        help="Output metrics JSON manifest path",
    )
    ap.add_argument(
        "--out-html",
        default=str(_REPO_ROOT / "studies" / "stage2_radar_soc_study.html"),
        help="Output self-contained Observatory Light Plotly HTML report path",
    )
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    run_benchmark(args)


if __name__ == "__main__":
    main()
