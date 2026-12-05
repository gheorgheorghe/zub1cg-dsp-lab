#!/usr/bin/env python3
"""ZUBoard 1CG Stage 2 Pulse-Doppler Radar Live & Offline (--mock) RDM / Track GUI.

Supports:
  - Live hardware over GbE UDP (`--host 192.168.1.10 --port 5000`):
      Reads full 256x64 RDM frames (`CMD_DMA_CAP`), AXI-Lite CFAR status, and
      Cortex-R5F INT8 Split-KalmanNet 640-byte Track Mailbox (`CMD_TRACK_READ 0x06`).
  - Offline `--mock` mode:
      Drives the real bit-exact fixed-point `model/radar_sim_model.py` (256x64 R2SDF
      Range/Doppler FFT + 2D CA-CFAR) and host-compiled C99 `radar_tracker_core.c`
      + `zu1cg_split_kalmannet.c`, serialized through the exact 640-byte
      `RadarTrackMailbox` binary ABI (`parse_track_mailbox`).
  - Headless verification (`--headless-snapshot <out.png>`):
      Renders the Observatory Light dashboard with Matplotlib Agg backend (no display
      server required) after stepping `--frames` CPIs and writes `<out.png>`.
"""

from __future__ import annotations

import argparse
from collections import deque
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from host.r5f_tracker_bridge import HostR5FRadarTracker
from host.zuboard_client import (
    RADAR_CFAR_MODE_NAMES,
    RADAR_CTRL_DET_FIFO_CLR,
    RADAR_CTRL_MTI_EN,
    RADAR_CTRL_SOFT_RESET,
    RADAR_CTRL_SRC_SEL,
    RADAR_CTRL_WIN_DOPPLER,
    RADAR_TRK_COASTING,
    RADAR_TRK_CONFIRMED,
    RADAR_TRK_FREE,
    RADAR_TRK_TENTATIVE,
    REG_RADAR_CFAR_CFG,
    REG_RADAR_CFAR_MIN_POW,
    REG_RADAR_CPI_COUNT,
    REG_RADAR_CTRL,
    REG_RADAR_GRID_INFO,
    REG_RADAR_VERSION,
    STAGE2_VERSION,
    RadarImmMailbox,
    RadarTrackMailbox,
    ZUBoardClient,
)
from model.realistic_clutter import (
    MonostaticRadarConfig,
    MovingTarget,
    simulate_tower_clutter_cpi,
)
from model.radar_sim_model import (
    RadarEchoConfig,
    RadarPhysics,
    SILICON_GRID,
    TargetSpec,
    ca_cfar_2d_int,
    generate_echo_cpi_int16,
    init_echo_state,
    noise_amp_for_complex_sigma,
    run_rdm_pipeline_fixed,
)

# Observatory Light Palette
OBS_BG = "#FAF9F6"
OBS_SURFACE = "#FFFFFF"
OBS_INK = "#161B22"
OBS_MUTED = "#5C6778"
OBS_GRID = "#E8E5DD"
OBS_SERIES = ["#1E4D8C", "#C84B28", "#157F5B", "#C48A14", "#7A4B94", "#5C6778"]

# Exact 16-stop MATLAB Parula colormap LUT
PARULA_STOPS = [
    (0.0000, "#352A87"),
    (0.0667, "#2E3DA4"),
    (0.1333, "#1D56C1"),
    (0.2000, "#0F6CD6"),
    (0.2667, "#0B7FD2"),
    (0.3333, "#1090C3"),
    (0.4000, "#1AA0B2"),
    (0.4667, "#29AD9F"),
    (0.5333, "#46B78B"),
    (0.6000, "#6EBE74"),
    (0.6667, "#96C25E"),
    (0.7333, "#BFC34B"),
    (0.8000, "#E0C03D"),
    (0.8667, "#F6C437"),
    (0.9333, "#FCD733"),
    (1.0000, "#F9FB0E"),
]


def make_parula_cmap():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("matlab_parula", PARULA_STOPS, N=256)


def rdm_to_velocity_axis_db(
    rdm_power: np.ndarray,
    physics: RadarPhysics,
    range_axis_km: np.ndarray | None = None,
    vel_axis_override_mps: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Reorder RDM power `(N_RANGE, M_PULSES)` so Y=Range (km) ascending and X=Velocity (m/s) ascending.

    Returns:
        `(rdm_db, range_km, vel_mps, noise_floor_db, vmin_db, vmax_db)`
        where `vmin_db = noise_floor_db - 4.0` ensures the noise floor is always clearly visible.
    """
    n_r, m_d = rdm_power.shape
    if range_axis_km is not None and len(range_axis_km) == n_r:
        range_km = np.asarray(range_axis_km, dtype=np.float64)
    else:
        range_km = np.arange(n_r, dtype=np.float64) * (physics.range_bin_m(n_r) / 1000.0)
    if vel_axis_override_mps is not None and len(vel_axis_override_mps) == m_d:
        p_ordered = np.fft.fftshift(np.asarray(rdm_power, dtype=np.float64), axes=1)[:, ::-1]
        vel_mps = np.asarray(vel_axis_override_mps, dtype=np.float64)
    else:
        v_raw = np.array([physics.doppler_bin_to_vel_mps(d, m_d) for d in range(m_d)], dtype=np.float64)
        col_order = np.argsort(v_raw)
        vel_mps = v_raw[col_order]
        p_ordered = np.asarray(rdm_power[:, col_order], dtype=np.float64)
    p_pos = p_ordered[p_ordered > 0.0]
    eps = max(float(np.percentile(p_pos, 5)) * 1e-3, 1e-6) if p_pos.size > 0 else 1e-6
    rdm_db = 10.0 * np.log10(np.maximum(p_ordered, eps))

    finite_db = rdm_db[np.isfinite(rdm_db)]
    if finite_db.size == 0:
        return rdm_db, range_km, vel_mps, 0.0, -4.0, 20.0

    # Robust noise-floor estimate via median of positive (non-zero) dB cells so
    # exact-zero bins inside the 3-pulse MTI notch never drag vmin down to eps.
    pos_db = 10.0 * np.log10(p_pos) if p_pos.size > 0 else finite_db
    noise_floor_db = float(np.median(pos_db))
    peak_db = float(np.max(finite_db))
    vmin_db = noise_floor_db - 4.0
    vmax_db = max(peak_db, noise_floor_db + 18.0)
    return rdm_db, range_km, vel_mps, noise_floor_db, vmin_db, vmax_db


class MockRadarEngine:
    """Offline Stage 2 fixed-point echo + RDM + CA-CFAR + C99 R5F tracker simulator."""

    def __init__(
        self,
        n_range: int = SILICON_GRID.n_range,
        m_pulses: int = SILICON_GRID.m_pulses,
        dt_s: float = 0.05,
        seed: int = 0x20260201,
    ) -> None:
        self.n_range = int(n_range)
        self.m_pulses = int(m_pulses)
        self.dt_s = float(dt_s)
        self.mti_en = False
        self.cfar_mode = 0
        self.physics = RadarPhysics()
        self.alpha_q8 = int(round(12.5 * 256))
        self.noise_amp = noise_amp_for_complex_sigma(0.08, noise_shift=0)
        self.clutter_amp = 480
        self.cfg = RadarEchoConfig(
            n_range=self.n_range,
            m_pulses=self.m_pulses,
            n_targets=4,
            noise_amp=self.noise_amp,
            noise_shift=0,
            clutter_amp=self.clutter_amp,
            prng_seed=seed,
            physics=self.physics,
        )
        self.echo_state = init_echo_state(n_targets=4, prng_seed=seed)
        self.tracker = HostR5FRadarTracker(
            n_range=self.n_range,
            m_pulses=self.m_pulses,
            m_confirm=2,
            n_confirm=3,
            max_coast=5,
            gate_chi2=25.0,
            sigma_a_mps2=12.0,
            cluster_radius=1,
        )
        self.cpi_idx = 0
        # 4 distinct Ku-band targets (initial range_m, radial vel_mps, amp_norm, name)
        self._truth_init = [
            (1180.0, 58.0, 0.24, "T0 Outbound"),
            (2140.0, -46.0, 0.21, "T1 Inbound"),
            (3180.0, -78.0, 0.23, "T2 Fast-In"),
            (3950.0, 34.0, 0.19, "T3 Patrol"),
        ]

    def step(
        self, client: ZUBoardClient
    ) -> tuple[np.ndarray, list[dict[str, int]], RadarTrackMailbox, RadarImmMailbox, list[dict[str, float]]]:
        t = self.cpi_idx * self.dt_s
        self.cpi_idx += 1

        truth: list[dict[str, float]] = []
        specs: list[TargetSpec] = []
        r_unamb = self.physics.r_unamb_m
        for idx, (r0, v0, amp_n, name) in enumerate(self._truth_init):
            # 5.5 G longitudinal weave on target 2 so R5F IMM-CV/CA P(CA) visibly separates from CV targets
            v_cur = v0 + (28.0 * math.sin(1.9 * t) if idx == 2 else 0.0)
            r_cur = r0 + v0 * t + (-(28.0 / 1.9) * (math.cos(1.9 * t) - 1.0) if idx == 2 else 0.0)
            # Keep inside valid CA-CFAR range bounds [250 m, r_unamb - 250 m]
            r_cur = max(300.0, min(r_unamb - 300.0, r_cur))
            spec = TargetSpec.from_physical(
                range_m=r_cur,
                vel_mps=v_cur,
                amp_norm=amp_n,
                n_range=self.n_range,
                m_pulses=self.m_pulses,
                physics=self.physics,
                enable=True,
                name=name,
            )
            specs.append(spec)
            truth.append({"idx": idx, "name": name, "range_m": r_cur, "vel_mps": v_cur})

        iq_i, iq_q, self.echo_state = generate_echo_cpi_int16(
            self.cfg, specs, state=self.echo_state, return_state=True
        )
        res = run_rdm_pipeline_fixed(
            iq_i,
            iq_q,
            win_range_en=True,
            win_doppler_en=True,
            alpha_q8=self.alpha_q8,
            nms_en=True,
            mti_en=self.mti_en,
            cfar_mode=self.cfar_mode,
        )
        dets = [d for d in res.detections if d["cut_power"] >= 256]

        # Run genuine C99 Cortex-R5F tracker & push exact 640 B track + 192 B IMM mailboxes
        _, raw_mb = self.tracker.step(self.cpi_idx, dets, self.dt_s)
        _, raw_imm = self.tracker.export_imm_mailbox()
        client.set_mock_radar_frame(res.rdm_power, dets)
        client.set_mock_track_mailbox(raw_mb)
        client.set_mock_imm_mailbox(raw_imm)

        rdm_cap = client.capture_radar_rdm(self.n_range, self.m_pulses)
        mb = client.read_radar_tracks(strict=True)
        imm_mb = client.read_radar_imm(strict=True)
        return rdm_cap, dets, mb, imm_mb, truth


class RealDemStreamEngine:
    """Real-DEM monostatic Ku-band clutter streamer for live AXI-DMA MM2S or --mock GUI."""

    def __init__(
        self,
        site_key: str = "torrance_rooftop",
        el_deg: float = 12.0,
        n_range: int = SILICON_GRID.n_range,
        m_pulses: int = SILICON_GRID.m_pulses,
        dt_s: float = 0.10,
        enable_stc_agc: bool = False,
        seed: int = 20261203,
    ) -> None:
        self.site_key = str(site_key)
        self.el_deg = float(el_deg)
        self.n_range = int(n_range)
        self.m_pulses = int(m_pulses)
        self.dt_s = float(dt_s)
        self.seed = int(seed)
        self.cpi_idx = 0
        self.alpha_q8 = int(round(12.5 * 256))
        self.min_pow = 32
        self.cfg = MonostaticRadarConfig(
            n_range=self.n_range,
            m_pulses=self.m_pulses,
            prf_hz=30_000.0,
            tau_tx_us=10.0,
            enable_icm_sway=True,
            enable_k_dist=True,
            enable_confusers=True,
            enable_pre_fft_mti=False,
            enable_stc_agc=bool(enable_stc_agc),
        )
        self.range_axis_m = self.cfg.range_axis_m
        self.vel_axis_mps = self.cfg.velocity_mps_axis
        self.tracker = HostR5FRadarTracker(
            n_range=self.n_range,
            m_pulses=self.m_pulses,
            m_confirm=2,
            n_confirm=3,
            max_coast=5,
            gate_chi2=25.0,
            sigma_a_mps2=12.0,
            cluster_radius=1,
        )
        self._truth_init = [
            ("Inbound-UAS", 2680.0, -58.0, 26.0),
            ("Outbound-Jet", 3420.0, +82.0, 28.0),
        ]

    def next_cpi(self) -> tuple[Any, list[dict[str, float]]]:
        t_cur = self.cpi_idx * self.dt_s
        self.cpi_idx += 1
        r_lo = float(self.range_axis_m[12])
        r_hi = float(self.range_axis_m[-12])
        span = max(r_hi - r_lo, 500.0)
        targets: list[MovingTarget] = []
        truth: list[dict[str, float]] = []
        for idx, (name, r0, v0, snr_db) in enumerate(self._truth_init):
            # Wrap smoothly inside the active monostatic RX window (1.574-4.922 km)
            r_cur = r_lo + ((r0 + v0 * t_cur - r_lo) % span)
            targets.append(MovingTarget(name=name, range_m=r_cur, vel_mps=v0, snr_db=snr_db))
            truth.append({"idx": idx, "name": name, "range_m": r_cur, "vel_mps": v0})
        sim = simulate_tower_clutter_cpi(
            self.site_key,
            el_deg=self.el_deg,
            cfg=self.cfg,
            targets=targets,
            seed=self.seed + self.cpi_idx * 17,
        )
        return sim, truth


def compute_frame_errors(
    mb: RadarTrackMailbox,
    truth: list[dict[str, float]],
    imm_mb: RadarImmMailbox | None = None,
) -> tuple[float, float, float, float, float, float]:
    """Compute matched per-frame mean abs range/vel error for Split-KNet, CV-KF, and R5F IMM-CV/CA."""
    active = mb.confirmed_tracks or mb.active_tracks
    if not active or not truth:
        return (float("nan"),) * 6
    imm_map = imm_mb.by_track_id if imm_mb is not None else {}
    k_r, k_v, c_r, c_v, i_r, i_v = [], [], [], [], [], []
    for trk in active:
        best = min(
            truth,
            key=lambda g: ((trk.range_m - g["range_m"]) / 50.0) ** 2 + ((trk.vel_mps - g["vel_mps"]) / 10.0) ** 2,
        )
        if abs(trk.range_m - best["range_m"]) < 120.0 and abs(trk.vel_mps - best["vel_mps"]) < 25.0:
            k_r.append(abs(trk.range_m - best["range_m"]))
            k_v.append(abs(trk.vel_mps - best["vel_mps"]))
            c_r.append(abs(trk.ref_range_m - best["range_m"]))
            c_v.append(abs(trk.ref_vel_mps - best["vel_mps"]))
            isl = imm_map.get(trk.track_id)
            if isl is not None:
                i_r.append(abs(isl.imm_range_m - best["range_m"]))
                i_v.append(abs(isl.imm_vel_mps - best["vel_mps"]))
    if not k_r:
        return (float("nan"),) * 6
    return (
        float(np.mean(k_r)),
        float(np.mean(k_v)),
        float(np.mean(c_r)),
        float(np.mean(c_v)),
        float(np.mean(i_r)) if i_r else float("nan"),
        float(np.mean(i_v)) if i_v else float("nan"),
    )


def render_dashboard_figure(
    fig,
    axes_bundle: dict[str, Any],
    rdm_power: np.ndarray,
    dets: list[dict[str, int]],
    mb: RadarTrackMailbox,
    physics: RadarPhysics,
    history: dict[str, deque],
    mode_label: str,
    truth: list[dict[str, float]] | None = None,
    imm_mb: RadarImmMailbox | None = None,
    pl_mti_en: bool = False,
    cfar_mode: int = 0,
    real_dem_engine: RealDemStreamEngine | None = None,
) -> None:
    """Update the Observatory Light RDM + Error Strip + R5F HUD Matplotlib figure."""
    ax_rdm = axes_bundle["ax_rdm"]
    ax_err_r = axes_bundle["ax_err_r"]
    ax_err_v = axes_bundle["ax_err_v"]
    ax_hud = axes_bundle["ax_hud"]
    cmap = axes_bundle["cmap"]

    range_override_km = (real_dem_engine.range_axis_m / 1000.0) if real_dem_engine is not None else None
    vel_override_mps = real_dem_engine.vel_axis_mps if real_dem_engine is not None else None
    rdm_db, range_km, vel_mps, noise_db, vmin_db, vmax_db = rdm_to_velocity_axis_db(
        rdm_power, physics, range_axis_km=range_override_km, vel_axis_override_mps=vel_override_mps
    )
    rdm_rel_db = rdm_db - noise_db
    vmin_rel = vmin_db - noise_db  # -4.0 dB rel. noise floor
    vmax_rel = vmax_db - noise_db

    extent = [float(vel_mps[0]), float(vel_mps[-1]), float(range_km[0]), float(range_km[-1])]
    if axes_bundle["im"] is None:
        im = ax_rdm.imshow(
            rdm_rel_db,
            origin="lower",
            aspect="auto",
            extent=extent,
            cmap=cmap,
            vmin=vmin_rel,
            vmax=vmax_rel,
            interpolation="nearest",
        )
        cbar = fig.colorbar(im, ax=ax_rdm, pad=0.02, fraction=0.046)
        cbar.set_label("Power (dB rel. noise floor)", color=OBS_INK, fontsize=9.5)
        cbar.ax.tick_params(colors=OBS_MUTED, labelsize=8.5)
        axes_bundle["im"] = im
        axes_bundle["cbar"] = cbar
    else:
        im = axes_bundle["im"]
        im.set_data(rdm_rel_db)
        im.set_extent(extent)
        im.set_clim(vmin=vmin_rel, vmax=vmax_rel)

    # Clear dynamic overlays on RDM axis
    for artist in axes_bundle["overlays"]:
        artist.remove()
    axes_bundle["overlays"].clear()

    n_r, m_d = rdm_power.shape
    # Ground truth markers (mock mode)
    if truth:
        gx = [g["vel_mps"] for g in truth]
        gy = [g["range_m"] / 1000.0 for g in truth]
        sc_gt = ax_rdm.scatter(
            gx, gy, s=110, facecolors="none", edgecolors="#FFFFFF", linewidths=1.6,
            marker="o", zorder=4, label="Ground Truth",
        )
        axes_bundle["overlays"].append(sc_gt)

    # 2D CFAR detections
    if dets:
        if real_dem_engine is not None:
            v_ua_rd = real_dem_engine.cfg.v_ua_mps
            dx = [
                -(d["doppler_bin"] if d["doppler_bin"] < (m_d // 2) else d["doppler_bin"] - m_d)
                * (2.0 * v_ua_rd / m_d)
                for d in dets
            ]
            dy = [float(real_dem_engine.range_axis_m[d["range_bin"]]) / 1000.0 for d in dets]
        else:
            dx = [physics.doppler_bin_to_vel_mps(d["doppler_bin"], m_d) for d in dets]
            dy = [physics.bin_to_range_m(d["range_bin"], n_r) / 1000.0 for d in dets]
        cfar_lbl = f"2D {RADAR_CFAR_MODE_NAMES.get(cfar_mode, 'CA')}-CFAR"
        sc_det = ax_rdm.scatter(
            dx, dy, s=52, c="#FFFFFF", edgecolors=OBS_INK, linewidths=0.9,
            marker="^", zorder=5, label=cfar_lbl,
        )
        axes_bundle["overlays"].append(sc_det)

    # Helper to map R5F linear range/vel onto real-DEM monostatic window when active
    def _map_trk_rv(r_m: float, v_mps: float) -> tuple[float, float]:
        if real_dem_engine is None:
            return r_m / 1000.0, v_mps
        frac_r = r_m / max(physics.r_unamb_m, 1.0)
        r_km_m = float(range_km[0] + frac_r * (range_km[-1] - range_km[0]))
        v_ua_r5f = max(abs(physics.doppler_bin_to_vel_mps(m_d // 2, m_d)), 1.0)
        v_scale = real_dem_engine.cfg.v_ua_mps / v_ua_r5f
        return r_km_m, v_mps * v_scale

    # Active Split-KNet + live R5F IMM-CV/CA tracks + velocity projection arrows
    imm_map = imm_mb.by_track_id if imm_mb is not None else {}
    knet_labeled = False
    imm_labeled = False
    for trk in mb.active_tracks:
        isl = imm_map.get(trk.track_id)
        is_man = (isl is not None) and (isl.imm_p_ca >= 0.55)
        col = OBS_SERIES[1] if trk.status == RADAR_TRK_COASTING else (
            OBS_SERIES[4] if is_man else (
                OBS_SERIES[2] if trk.status == RADAR_TRK_CONFIRMED else OBS_SERIES[3]
            )
        )
        rx_km, vx_mps = _map_trk_rv(trk.range_m, trk.vel_mps)
        sc_t = ax_rdm.scatter(
            [vx_mps], [rx_km], s=68, c=col, edgecolors="#FFFFFF", linewidths=1.2,
            marker="D", zorder=6, label=(None if knet_labeled else "R5F Split-KNet"),
        )
        knet_labeled = True
        axes_bundle["overlays"].append(sc_t)
        if isl is not None:
            imm_r_km, imm_v_mps = _map_trk_rv(isl.imm_range_m, isl.imm_vel_mps)
            sc_imm = ax_rdm.scatter(
                [imm_v_mps], [imm_r_km], s=130,
                facecolors="none", edgecolors="#F9FB0E" if is_man else "#38BDF8",
                linewidths=1.8, marker="s", zorder=6,
                label=(None if imm_labeled else "R5F IMM-CV/CA"),
            )
            imm_labeled = True
            axes_bundle["overlays"].append(sc_imm)
        # 5-second projected range displacement vector
        dr_proj_km = (vx_mps * 5.0) / 1000.0
        arr = ax_rdm.annotate(
            "",
            xy=(vx_mps, max(float(range_km[0]) + 0.05, min(float(range_km[-1]) - 0.05, rx_km + dr_proj_km))),
            xytext=(vx_mps, rx_km),
            arrowprops=dict(arrowstyle="->", color="#FFFFFF", lw=1.6),
            zorder=6,
        )
        axes_bundle["overlays"].append(arr)
        lbl = f"T{trk.track_id} ({trk.status_name[0]})"
        if isl is not None:
            lbl += f" P_CA={isl.imm_p_ca:.2f}"
        align_right = vx_mps > 70.0
        txt = ax_rdm.text(
            vx_mps - 4.5 if align_right else vx_mps + 4.5,
            rx_km + 0.06,
            lbl,
            color="#FFFFFF",
            fontsize=7.8,
            fontweight="bold",
            ha="right" if align_right else "left",
            bbox=dict(boxstyle="round,pad=0.18", facecolor=col, edgecolor="#FFFFFF", alpha=0.88, lw=0.7),
            zorder=7,
        )
        axes_bundle["overlays"].append(txt)

    if axes_bundle["overlays"]:
        leg = ax_rdm.legend(
            loc="upper right", fontsize=7.6, frameon=True,
            facecolor="#161B22", edgecolor="#FFFFFF", framealpha=0.78, labelcolor="#FFFFFF",
        )
        axes_bundle["overlays"].append(leg)

    mti_tag = "PL-MTI: ON" if pl_mti_en else "PL-MTI: OFF"
    cfar_tag = f"CFAR: {RADAR_CFAR_MODE_NAMES.get(cfar_mode, 'CA')}"
    src_tag = (
        f"Real-DEM {real_dem_engine.site_key} @ {real_dem_engine.el_deg:.1f}°"
        if real_dem_engine is not None
        else f"RDM ({n_r}×{m_d}, Parula)"
    )
    ax_rdm.set_title(
        f"{src_tag} — CPI #{mb.cpi_count} | {mti_tag} | {cfar_tag}\n"
        f"Noise Floor {noise_db:.1f} dB, Peak +{vmax_rel:.1f} dB",
        color=OBS_INK, fontsize=10.0, fontweight="bold", pad=8,
    )
    ax_rdm.set_xlabel("Radial Velocity v_r (m/s)  [Inbound < 0 | Outbound > 0]", color=OBS_INK, fontsize=9.5)
    ax_rdm.set_ylabel(
        "Range (km) [Monostatic RX 1.57–4.92 km]" if real_dem_engine is not None else "Range (km)",
        color=OBS_INK, fontsize=9.5,
    )
    ax_rdm.tick_params(colors=OBS_MUTED, labelsize=8.5)

    # Error / Telemetry strip vs CPI
    cpis = list(history["cpi"])
    ax_err_r.cla()
    ax_err_v.cla()
    for ax in (ax_err_r, ax_err_v):
        ax.set_facecolor(OBS_SURFACE)
        ax.grid(True, color=OBS_GRID, linewidth=0.8)
        ax.tick_params(colors=OBS_MUTED, labelsize=8.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#C9C4B8")

    if truth is not None:
        ax_err_r.plot(cpis, list(history["knet_r_err"]), color=OBS_SERIES[0], lw=1.8, label="INT8 Split-KNet")
        ax_err_r.plot(cpis, list(history["cv_r_err"]), color=OBS_SERIES[1], lw=1.4, ls="--", label="CV-KF")
        ax_err_r.plot(cpis, list(history["imm_r_err"]), color=OBS_SERIES[2], lw=1.8, label="R5F IMM-CV/CA")
        ax_err_r.set_ylabel("Range Err (m)", color=OBS_INK, fontsize=9.0)
        ax_err_r.set_title("Mean Track Estimation Error vs. CPI (3 On-R5F Filters)", color=OBS_INK, fontsize=9.8, fontweight="bold")
        ax_err_r.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor=OBS_SURFACE, edgecolor=OBS_GRID, ncol=3)

        ax_err_v.plot(cpis, list(history["knet_v_err"]), color=OBS_SERIES[0], lw=1.8, label="INT8 Split-KNet")
        ax_err_v.plot(cpis, list(history["cv_v_err"]), color=OBS_SERIES[1], lw=1.4, ls="--", label="CV-KF")
        ax_err_v.plot(cpis, list(history["imm_v_err"]), color=OBS_SERIES[2], lw=1.8, label="R5F IMM-CV/CA")
        ax_err_v.set_ylabel("Vel Err (m/s)", color=OBS_INK, fontsize=9.0)
        ax_err_v.set_xlabel("CPI Index", color=OBS_INK, fontsize=9.0)
    else:
        ax_err_r.plot(cpis, list(history["n_conf"]), color=OBS_SERIES[2], lw=1.8, label="Confirmed Tracks")
        ax_err_r.plot(cpis, list(history["n_det"]), color=OBS_SERIES[0], lw=1.4, ls="--", label="Clustered CFAR")
        from matplotlib.ticker import MaxNLocator
        ax_err_r.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax_err_r.set_ylim(bottom=0, top=max(6, max(history["n_conf"], default=4) + 1))
        ax_err_r.set_ylabel("Count", color=OBS_INK, fontsize=9.0)
        ax_err_r.set_title("Live Track, CFAR Count & R5F IMM Maneuver Mode P(CA)", color=OBS_INK, fontsize=9.6, fontweight="bold")
        ax_err_r.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor=OBS_SURFACE, edgecolor=OBS_GRID)

        ax_err_v.plot(cpis, list(history["max_p_ca"]), color=OBS_SERIES[4], lw=1.9, label="Max P(CA) Maneuver Prob")
        ax_err_v.plot(cpis, list(history["mean_p_ca"]), color=OBS_SERIES[2], lw=1.4, ls="--", label="Mean P(CA)")
        ax_err_v.axhline(0.55, color=OBS_SERIES[1], lw=0.9, ls=":")
        ax_err_v.set_ylim(-0.02, 1.05)
        ax_err_v.set_ylabel("IMM P(CA)", color=OBS_INK, fontsize=9.0)
        ax_err_v.set_xlabel("CPI Index", color=OBS_INK, fontsize=9.0)
        ax_err_v.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor=OBS_SURFACE, edgecolor=OBS_GRID)

    # R5F Split-KalmanNet + IMM-CV/CA Latency & Track HUD
    ax_hud.cla()
    ax_hud.set_facecolor(OBS_SURFACE)
    ax_hud.set_xticks([])
    ax_hud.set_yticks([])
    for sp in ax_hud.spines.values():
        sp.set_color("#C9C4B8")
        sp.set_linewidth(1.0)

    knet_us_disp = (mb.knet_step_ticks / 100.0) if mb.knet_step_ticks > 0 else float(mb.knet_step_us)
    pl_mti_str = "ON" if pl_mti_en else "OFF"
    cfar_str = RADAR_CFAR_MODE_NAMES.get(cfar_mode, "CA")
    lines = [
        f"ZUBoard 1CG Radar HUD [{mode_label}] | MTI:{pl_mti_str} | CFAR:{cfar_str}",
        f"PL VER: 0x{STAGE2_VERSION:08X} | Grid: {mb.n_range}x{mb.m_pulses} | Seq: {mb.seq_begin}/{mb.seq_end} | CFAR: {mb.det_raw_count}/{mb.det_clust_count}",
        f"R5F TTC: KNet {knet_us_disp:.1f}us | IMM {mb.imm_step_us:.2f}us | CV {mb.cv_step_us:.2f}us | CPI {mb.cpi_exec_us}us",
        "-" * 66,
        f"{'ID':<3} {'ST':<4} {'KNetR':>7} {'KNetV':>7} {'ImmR':>7} {'ImmV':>7} {'Acc':>6} {'P(CA)':>5} {'Kv':>4}",
    ]
    for trk in mb.active_tracks[:6]:
        isl = imm_map.get(trk.track_id)
        if isl is not None:
            tag = "*" if isl.imm_p_ca >= 0.55 else " "
            lines.append(
                f"T{trk.track_id:<2d} {trk.status_name[:4]:<4} {trk.range_m:7.1f} {trk.vel_mps:+7.1f} "
                f"{isl.imm_range_m:7.1f} {isl.imm_vel_mps:+7.1f} {isl.imm_accel_mps2:+6.1f} {isl.imm_p_ca:4.2f}{tag} {trk.k_gain_v:4.2f}"
            )
        else:
            lines.append(
                f"T{trk.track_id:<2d} {trk.status_name[:4]:<4} {trk.range_m:7.1f} {trk.vel_mps:+7.1f} "
                f"{'--':>7} {'--':>7} {'--':>6} {'--':>5} {trk.k_gain_v:4.2f}"
            )
    if not mb.active_tracks:
        lines.append("  (No active tracks yet — awaiting M-of-N initiation)")

    ax_hud.text(
        0.02,
        0.95,
        "\n".join(lines),
        transform=ax_hud.transAxes,
        va="top",
        ha="left",
        family="monospace",
        fontsize=7.3,
        color=OBS_INK,
    )


def _style_mti_button(btn, ax_btn, enabled: bool) -> None:
    """Update the live CTRL[8] In-PL 3P-MTI button appearance in Observatory Light."""
    if enabled:
        bg, hover, edge, fg = "#E6F4EE", "#D2ECE1", "#157F5B", "#0F5E43"
        lbl = "CTRL[8] In-PL 3P-MTI: ON  (Active — Click to Toggle)"
    else:
        bg, hover, edge, fg = "#F5EFE6", "#EDE3D4", "#C84B28", "#8F3116"
        lbl = "CTRL[8] In-PL 3P-MTI: OFF  (Bypass — Click to Enable)"
    btn.label.set_text(lbl)
    btn.label.set_color(fg)
    btn.label.set_fontsize(8.3)
    btn.label.set_fontweight("bold")
    btn.color = bg
    btn.hovercolor = hover
    ax_btn.set_facecolor(bg)
    for sp in ax_btn.spines.values():
        sp.set_color(edge)
        sp.set_linewidth(1.4)


def _style_cfar_button(btn, ax_btn, cfar_mode: int) -> None:
    """Update the live CFAR_CFG[18:17] 2D CFAR mode button in Observatory Light."""
    palette = {
        0: ("#EDF3FA", "#DCE7F5", "#1E4D8C", "#163A6B", "CA (Cell-Avg)"),
        1: ("#E6F4EE", "#D2ECE1", "#157F5B", "#0F5E43", "GO (Greatest-Of)"),
        2: ("#FBF3E0", "#F5E6C4", "#C48A14", "#8A5F0A", "SO (Smallest-Of)"),
        3: ("#F3ECF8", "#E7DAF2", "#7A4B94", "#553268", "OS-MED (3-Sector)"),
    }
    bg, hover, edge, fg, desc = palette.get(int(cfar_mode) & 0x3, palette[0])
    btn.label.set_text(f"CFAR_CFG[18:17] Mode: {desc} — Click to Cycle")
    btn.label.set_color(fg)
    btn.label.set_fontsize(8.3)
    btn.label.set_fontweight("bold")
    btn.color = bg
    btn.hovercolor = hover
    ax_btn.set_facecolor(bg)
    for sp in ax_btn.spines.values():
        sp.set_color(edge)
        sp.set_linewidth(1.4)


def create_gui_figure():
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    from matplotlib.widgets import Button

    fig = plt.figure(figsize=(14.0, 8.8), facecolor=OBS_BG)
    gs = GridSpec(
        3, 2, figure=fig,
        width_ratios=[1.35, 1.0], height_ratios=[1.0, 1.0, 1.25],
        top=0.865, bottom=0.07, left=0.06, right=0.97, wspace=0.22, hspace=0.40,
    )
    ax_rdm = fig.add_subplot(gs[:, 0])
    ax_err_r = fig.add_subplot(gs[0, 1])
    ax_err_v = fig.add_subplot(gs[1, 1])
    ax_hud = fig.add_subplot(gs[2, 1])

    ax_btn_mti = fig.add_axes([0.06, 0.942, 0.45, 0.042])
    btn_mti = Button(ax_btn_mti, "CTRL[8] In-PL 3P-MTI: OFF", color="#F5EFE6", hovercolor="#EDE3D4")
    _style_mti_button(btn_mti, ax_btn_mti, enabled=False)

    ax_btn_cfar = fig.add_axes([0.54, 0.942, 0.43, 0.042])
    btn_cfar = Button(ax_btn_cfar, "CFAR_CFG[18:17] Mode: CA", color="#EDF3FA", hovercolor="#DCE7F5")
    _style_cfar_button(btn_cfar, ax_btn_cfar, cfar_mode=0)

    ax_rdm.set_facecolor(OBS_SURFACE)
    return fig, {
        "ax_rdm": ax_rdm,
        "ax_err_r": ax_err_r,
        "ax_err_v": ax_err_v,
        "ax_hud": ax_hud,
        "ax_btn_mti": ax_btn_mti,
        "btn_mti": btn_mti,
        "ax_btn_cfar": ax_btn_cfar,
        "btn_cfar": btn_cfar,
        "im": None,
        "cbar": None,
        "overlays": [],
        "cmap": make_parula_cmap(),
    }


def run_gui(args: argparse.Namespace) -> dict[str, Any]:
    if not args.headless_snapshot and not getattr(args, "matplotlib", False):
        from host.radar_live_web import serve_live_web_gui
        serve_live_web_gui(args)
        return {"mode": "plotly_web"}

    import ctypes.util
    import os
    import matplotlib

    if args.headless_snapshot:
        matplotlib.use("Agg", force=True)
    elif getattr(args, "web", False):
        matplotlib.use("WebAgg", force=True)
    elif "MPLBACKEND" not in os.environ:
        be = matplotlib.get_backend().lower()
        # On minimal Ubuntu 24.04 X11 installs without libxcb-xinerama0 / libxcb-cursor0,
        # Qt xcb aborts; fall back cleanly to interactive WebAgg (browser) when tornado is present.
        if "qt" in be and not (ctypes.util.find_library("xcb-xinerama") or ctypes.util.find_library("xcb-cursor")):
            try:
                import tornado  # noqa: F401
                matplotlib.use("WebAgg", force=True)
                print("[GUI] Qt xcb runtime lib missing; using interactive Matplotlib WebAgg (opens in browser at http://127.0.0.1:8988)")
            except ImportError:
                pass
    import matplotlib.pyplot as plt

    client = ZUBoardClient(host=args.host, port=args.port, timeout=3.0, mock=args.mock)
    physics = RadarPhysics()
    source_mode = getattr(args, "source", "echo-gen")
    real_dem_engine = (
        RealDemStreamEngine(
            site_key=getattr(args, "site", "torrance_rooftop"),
            el_deg=float(getattr(args, "el", 12.0)),
            dt_s=args.dt_s,
            enable_stc_agc=bool(getattr(args, "stc", False)),
        )
        if source_mode == "real-dem"
        else None
    )
    mock_engine = MockRadarEngine(dt_s=args.dt_s) if (args.mock and real_dem_engine is None) else None

    pl_mti_mode = getattr(args, "pl_mti", "auto")
    cfar_mode_arg = getattr(args, "cfar_mode", "auto")
    cfar_name_to_id = {"ca": 0, "go": 1, "so": 2, "os-med": 3}
    pl_mti_en = False
    cfar_mode = 0

    def apply_pl_mti_state(enabled: bool) -> None:
        nonlocal pl_mti_en
        pl_mti_en = bool(enabled)
        if args.mock:
            if mock_engine is not None:
                mock_engine.mti_en = pl_mti_en
        else:
            cur_ctrl = client.reg_read(REG_RADAR_CTRL)
            # Clear W1P bits [2],[4],[5] while toggling persistent bit [8]
            new_ctrl = cur_ctrl & ~((1 << 2) | (1 << 4) | (1 << 5) | RADAR_CTRL_MTI_EN)
            if pl_mti_en:
                new_ctrl |= RADAR_CTRL_MTI_EN
            client.reg_write(REG_RADAR_CTRL, new_ctrl)
            print(f"[GUI] Live CTRL[8] In-PL 3P-MTI -> {'ON' if pl_mti_en else 'OFF'} (REG_RADAR_CTRL=0x{new_ctrl:08X})")

    def apply_cfar_mode(mode_id: int) -> None:
        nonlocal cfar_mode
        cfar_mode = int(mode_id) & 0x3
        if args.mock:
            if mock_engine is not None:
                mock_engine.cfar_mode = cfar_mode
        else:
            cur_cfg = client.reg_read(REG_RADAR_CFAR_CFG)
            new_cfg = (cur_cfg & ~(0x3 << 17)) | (cfar_mode << 17)
            client.reg_write(REG_RADAR_CFAR_CFG, new_cfg)
            print(
                f"[GUI] Live CFAR_CFG[18:17] -> {RADAR_CFAR_MODE_NAMES[cfar_mode]} "
                f"(REG_RADAR_CFAR_CFG=0x{new_cfg:08X})"
            )

    if not args.mock:
        ver = client.reg_read(REG_RADAR_VERSION)
        n_r, m_p = client.read_stage2_grid_info()
        if real_dem_engine is not None:
            # Configure AXI-DMA MM2S input path (src_sel=1) + Doppler Hann + min_pow=32
            init_mti = (pl_mti_mode == "on")
            init_cfar = cfar_name_to_id.get(cfar_mode_arg, 0)
            ctrl_base = RADAR_CTRL_SRC_SEL | RADAR_CTRL_WIN_DOPPLER | (RADAR_CTRL_MTI_EN if init_mti else 0)
            client.reg_write(REG_RADAR_CTRL, ctrl_base | RADAR_CTRL_SOFT_RESET | RADAR_CTRL_DET_FIFO_CLR)
            time.sleep(0.01)
            client.reg_write(REG_RADAR_CTRL, ctrl_base)
            client.reg_write(REG_RADAR_CFAR_CFG, (real_dem_engine.alpha_q8 & 0xFFFF) | (init_cfar << 17))
            client.reg_write(REG_RADAR_CFAR_MIN_POW, real_dem_engine.min_pow)
            pl_mti_en = init_mti
            cfar_mode = init_cfar
            client.set_r5f_scenario_override(dt_s=args.dt_s, mti_notch_mps=args.mti_notch_mps)
            # Flush stale tracks on R5F with quiet CPIs before starting real-DEM burst
            quiet = np.zeros(n_r * m_p, dtype=np.uint32)
            for _ in range(7):
                _ = client.dma_stream(quiet, n_r * m_p)
                time.sleep(0.01)
        else:
            cur_ctrl = client.reg_read(REG_RADAR_CTRL)
            cur_cfg = client.reg_read(REG_RADAR_CFAR_CFG)
            if pl_mti_mode == "on":
                apply_pl_mti_state(True)
            elif pl_mti_mode == "off":
                apply_pl_mti_state(False)
            else:
                pl_mti_en = bool(cur_ctrl & RADAR_CTRL_MTI_EN)
            if cfar_mode_arg in cfar_name_to_id:
                apply_cfar_mode(cfar_name_to_id[cfar_mode_arg])
            else:
                cfar_mode = (cur_cfg >> 17) & 0x3
            client.set_r5f_scenario_override(dt_s=0.0, mti_notch_mps=args.mti_notch_mps)
        print(
            f"Connected to ZUBoard 1CG ({args.host}:{args.port}): VERSION=0x{ver:08X} "
            f"GRID={n_r}x{m_p} SRC={source_mode} PL_MTI={'ON' if pl_mti_en else 'OFF'} "
            f"CFAR={RADAR_CFAR_MODE_NAMES[cfar_mode]}"
        )
    else:
        if pl_mti_mode == "on":
            apply_pl_mti_state(True)
        if cfar_mode_arg in cfar_name_to_id:
            apply_cfar_mode(cfar_name_to_id[cfar_mode_arg])
        if real_dem_engine is not None:
            real_dem_engine.tracker.set_mti_notch(args.mti_notch_mps)
        print(
            f"Running Stage 2 Radar GUI in --mock mode (SRC={source_mode}, "
            f"PL_MTI={'ON' if pl_mti_en else 'OFF'}, CFAR={RADAR_CFAR_MODE_NAMES[cfar_mode]})"
        )

    fig, axes_bundle = create_gui_figure()
    _style_mti_button(axes_bundle["btn_mti"], axes_bundle["ax_btn_mti"], pl_mti_en)
    _style_cfar_button(axes_bundle["btn_cfar"], axes_bundle["ax_btn_cfar"], cfar_mode)

    def _on_toggle_mti(_event) -> None:
        apply_pl_mti_state(not pl_mti_en)
        _style_mti_button(axes_bundle["btn_mti"], axes_bundle["ax_btn_mti"], pl_mti_en)
        fig.canvas.draw_idle()

    def _on_cycle_cfar(_event) -> None:
        apply_cfar_mode((cfar_mode + 1) & 0x3)
        _style_cfar_button(axes_bundle["btn_cfar"], axes_bundle["ax_btn_cfar"], cfar_mode)
        fig.canvas.draw_idle()

    axes_bundle["btn_mti"].on_clicked(_on_toggle_mti)
    axes_bundle["btn_cfar"].on_clicked(_on_cycle_cfar)
    history: dict[str, deque] = {
        "cpi": deque(maxlen=120),
        "knet_r_err": deque(maxlen=120),
        "knet_v_err": deque(maxlen=120),
        "cv_r_err": deque(maxlen=120),
        "cv_v_err": deque(maxlen=120),
        "imm_r_err": deque(maxlen=120),
        "imm_v_err": deque(maxlen=120),
        "n_conf": deque(maxlen=120),
        "n_det": deque(maxlen=120),
        "cpi_us": deque(maxlen=120),
        "max_p_ca": deque(maxlen=120),
        "mean_p_ca": deque(maxlen=120),
    }

    mode_label = (
        f"MOCK DEM {real_dem_engine.site_key} {real_dem_engine.el_deg:.0f}°"
        if (args.mock and real_dem_engine is not None)
        else (
            f"LIVE MM2S {real_dem_engine.site_key} {real_dem_engine.el_deg:.0f}°"
            if real_dem_engine is not None
            else ("MOCK 256x64 + C99 R5F" if args.mock else f"LIVE {args.host}:{args.port}")
        )
    )
    last_mb: RadarTrackMailbox | None = None
    last_imm_mb: RadarImmMailbox | None = None
    last_rdm: np.ndarray | None = None
    last_dets: list[dict[str, int]] = []
    last_truth: list[dict[str, float]] | None = None

    def step_once() -> None:
        nonlocal last_mb, last_imm_mb, last_rdm, last_dets, last_truth
        if real_dem_engine is not None:
            sim, truth = real_dem_engine.next_cpi()
            if args.mock:
                res = run_rdm_pipeline_fixed(
                    sim.iq_i_pulse_major,
                    sim.iq_q_pulse_major,
                    win_range_en=False,
                    win_doppler_en=True,
                    alpha_q8=real_dem_engine.alpha_q8,
                    nms_en=True,
                    mti_en=pl_mti_en,
                    cfar_mode=cfar_mode,
                )
                rdm = res.rdm_power.astype(np.uint32)
                dets = [d for d in res.detections if d["cut_power"] >= real_dem_engine.min_pow]
                _, raw_mb = real_dem_engine.tracker.step(real_dem_engine.cpi_idx, dets, real_dem_engine.dt_s)
                _, raw_imm = real_dem_engine.tracker.export_imm_mailbox()
                client.set_mock_radar_frame(rdm, dets)
                client.set_mock_track_mailbox(raw_mb)
                client.set_mock_imm_mailbox(raw_imm)
                mb = client.read_radar_tracks(strict=True)
                imm_mb = client.read_radar_imm(strict=True)
            else:
                mb_prev = client.read_radar_tracks(strict=True)
                rx = client.dma_stream(
                    sim.iq_packed_u32_pulse_major,
                    real_dem_engine.n_range * real_dem_engine.m_pulses,
                )
                rdm = np.asarray(rx, dtype=np.uint32).reshape(
                    (real_dem_engine.n_range, real_dem_engine.m_pulses)
                )
                mb = mb_prev
                for _ in range(40):
                    time.sleep(0.004)
                    mb = client.read_radar_tracks(strict=True)
                    if mb.cpi_count != mb_prev.cpi_count:
                        break
                try:
                    imm_mb = client.read_radar_imm(strict=True)
                except Exception:
                    imm_mb = None
                dets = [
                    d
                    for d in ca_cfar_2d_int(
                        rdm, alpha_q8=real_dem_engine.alpha_q8, nms_en=True, cfar_mode=cfar_mode
                    )
                    if d["cut_power"] >= real_dem_engine.min_pow
                ]
            p_cas = [s.imm_p_ca for s in imm_mb.by_track_id.values()] if imm_mb is not None else []
            history["cpi"].append(mb.cpi_count)
            history["n_conf"].append(mb.num_confirmed)
            history["n_det"].append(mb.det_clust_count)
            history["cpi_us"].append(mb.cpi_exec_us)
            history["max_p_ca"].append(max(p_cas) if p_cas else 0.0)
            history["mean_p_ca"].append(float(np.mean(p_cas)) if p_cas else 0.0)
            last_truth = None
        elif args.mock:
            assert mock_engine is not None
            rdm, dets, mb, imm_mb, truth = mock_engine.step(client)
            kr, kv, cr, cv, ir, iv = compute_frame_errors(mb, truth, imm_mb=imm_mb)
            history["cpi"].append(mb.cpi_count)
            history["knet_r_err"].append(kr)
            history["knet_v_err"].append(kv)
            history["cv_r_err"].append(cr)
            history["cv_v_err"].append(cv)
            history["imm_r_err"].append(ir)
            history["imm_v_err"].append(iv)
            last_truth = truth
        else:
            rdm = client.capture_radar_rdm()
            mb = client.read_radar_tracks(strict=True)
            try:
                imm_mb = client.read_radar_imm(strict=True)
            except Exception:
                imm_mb = None
            hw_min_pow = client.reg_read(REG_RADAR_CFAR_MIN_POW)
            dets = [
                d
                for d in ca_cfar_2d_int(
                    rdm, alpha_q8=int(round(12.5 * 256)), nms_en=True, cfar_mode=cfar_mode
                )
                if d["cut_power"] >= hw_min_pow
            ]
            p_cas = [s.imm_p_ca for s in imm_mb.by_track_id.values()] if imm_mb is not None else []
            history["cpi"].append(mb.cpi_count)
            history["n_conf"].append(mb.num_confirmed)
            history["n_det"].append(mb.det_clust_count)
            history["cpi_us"].append(mb.cpi_exec_us)
            history["max_p_ca"].append(max(p_cas) if p_cas else 0.0)
            history["mean_p_ca"].append(float(np.mean(p_cas)) if p_cas else 0.0)
            last_truth = None
        last_rdm = rdm
        last_dets = dets
        last_mb = mb
        last_imm_mb = imm_mb

    if args.headless_snapshot:
        for _ in range(max(1, args.frames)):
            step_once()
        assert last_rdm is not None and last_mb is not None
        render_dashboard_figure(
            fig, axes_bundle, last_rdm, last_dets, last_mb, physics, history, mode_label,
            truth=last_truth, imm_mb=last_imm_mb, pl_mti_en=pl_mti_en, cfar_mode=cfar_mode,
            real_dem_engine=real_dem_engine,
        )
        out_path = Path(args.headless_snapshot)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, facecolor=OBS_BG, bbox_inches="tight")
        plt.close(fig)
        client.close()
        p_cas = [s.imm_p_ca for s in last_imm_mb.by_track_id.values()] if last_imm_mb is not None else []
        summary = {
            "snapshot": str(out_path),
            "frames": args.frames,
            "cpi_count": last_mb.cpi_count,
            "num_active": last_mb.num_active,
            "num_confirmed": last_mb.num_confirmed,
            "knet_calls": last_mb.knet_calls,
            "imm_calls": last_mb.imm_calls,
            "pl_mti_en": pl_mti_en,
            "max_p_ca": round(max(p_cas), 3) if p_cas else 0.0,
            "file_bytes": out_path.stat().st_size,
        }
        print(
            f"[HEADLESS SNAPSHOT] Saved {out_path} ({summary['file_bytes']} bytes) | "
            f"CPI={summary['cpi_count']} active={summary['num_active']} confirmed={summary['num_confirmed']} "
            f"knet_calls={summary['knet_calls']} imm_calls={summary['imm_calls']} max_p_ca={summary['max_p_ca']}"
        )
        return summary

    # Interactive live / mock loop
    from matplotlib.animation import FuncAnimation

    def _animate(_frame_idx: int):
        step_once()
        assert last_rdm is not None and last_mb is not None
        render_dashboard_figure(
            fig, axes_bundle, last_rdm, last_dets, last_mb, physics, history, mode_label,
            truth=last_truth, imm_mb=last_imm_mb, pl_mti_en=pl_mti_en, cfar_mode=cfar_mode,
            real_dem_engine=real_dem_engine,
        )
        return []

    _anim = FuncAnimation(fig, _animate, interval=max(50, int(args.interval_ms)), blit=False, cache_frame_data=False)
    try:
        plt.show()
    finally:
        client.close()
    return {"cpi_count": last_mb.cpi_count if last_mb else 0}


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="ZUBoard 1CG Stage 2 Radar Live & Offline (--mock) RDM/Track GUI")
    ap.add_argument("--host", default="192.168.1.10", help="ZUBoard 1CG IPv4 address")
    ap.add_argument("--port", type=int, default=5000, help="ZUBoard 1CG UDP port")
    ap.add_argument("--mock", action="store_true", help="Run offline with fixed-point model + C99 R5F tracker")
    ap.add_argument("--frames", type=int, default=20, help="Number of CPIs to simulate for --headless-snapshot")
    ap.add_argument("--dt-s", type=float, default=0.05, help="Mock CPI step interval in seconds")
    ap.add_argument("--interval-ms", type=int, default=150, help="Interactive animation refresh interval (ms)")
    ap.add_argument("--mti-notch-mps", type=float, default=8.0, help="Live R5F zero-Doppler MTI notch half-width (m/s, 0=off)")
    ap.add_argument(
        "--pl-mti",
        choices=("auto", "on", "off"),
        default="auto",
        help="Initial hardware CTRL[8] In-PL 3-Pulse Binomial MTI state (auto reads board CTRL[8])",
    )
    ap.add_argument(
        "--cfar-mode",
        choices=("auto", "ca", "go", "so", "os-med", "clutter-map"),
        default="auto",
        help="Initial 2D CFAR mode (CA/GO/SO/OS-MED hardware or Adaptive Clutter-Map)",
    )
    ap.add_argument(
        "--overlay",
        choices=("none", "tbd_2p1d", "clutter_map"),
        default="none",
        help="Optional side-by-side heatmap overlay in Plotly web UI (tbd_2p1d or clutter_map)",
    )
    ap.add_argument(
        "--scenario",
        choices=("nominal", "dim_subcfar", "slow_hover", "high_g", "crossing"),
        default="nominal",
        help="Simulated aircraft target scenario in Plotly web UI",
    )
    ap.add_argument(
        "--map-style",
        choices=("satellite", "street", "open-street-map", "carto-positron", "none"),
        default="satellite",
        help="2D trajectory map overlay (satellite, street/open-street-map, carto-positron, or none)",
    )
    ap.add_argument(
        "--source",
        choices=("echo-gen", "real-dem"),
        default="echo-gen",
        help="Input stream: internal PL echo-gen (src_sel=0) or real-DEM tower clutter MM2S (src_sel=1)",
    )
    ap.add_argument(
        "--site",
        choices=("point_mugu_hilltop", "malibu_hilltop", "point_mugu_beach", "torrance_rooftop", "columbus_afb_tripod", "rural"),
        default="point_mugu_hilltop",
        help="Real-DEM deployment site when --source real-dem is active",
    )
    ap.add_argument("--el", type=float, default=2.0, help="Antenna elevation angle (deg) for --source real-dem")
    ap.add_argument("--prf-khz", type=float, default=30.0, help="Initial radar PRF in kHz (0.75-40 kHz, default 30.0)")
    ap.add_argument("--prf-cycle", choices=("off", "mprf_3of5", "mprf_3of8", "hprf_2of4"), default="off", help="Multi-PRF cycling schedule for M-of-N disambiguation")
    ap.add_argument("--mofn-m", type=int, default=3, help="Required M-of-N dwell coincidences for PRF disambiguation")
    ap.add_argument("--stc", action="store_true", help="Enable front-end STC/AGC for extreme grazing --source real-dem")
    ap.add_argument("--m-pulses", type=int, choices=(64, 512, 1024, 2048), default=2048, help="Slow-time pulses M for live Plotly web UI (default 2048)")
    ap.add_argument("--tau-tx-us", type=float, default=10.0, help="Transmit pulse duration in us (default 10.0)")
    ap.add_argument("--lfm-bw-mhz", type=float, default=10.0, help="LFM chirp bandwidth in MHz (default 10.0)")
    ap.add_argument("--fs-mhz", type=float, default=67.5, help="Fast-time sample rate in MHz (default 67.5)")
    ap.add_argument("--guard-us", type=float, default=0.93, help="T/R idle switching time in us (default 0.93)")
    ap.add_argument("--doppler-win", choices=("taylor", "blackman_harris", "rect"), default="taylor")
    ap.add_argument("--fc-ghz", type=float, default=16.5, help="Carrier frequency in GHz (default 16.5)")
    ap.add_argument("--zoner-mode", choices=("off", "gate", "blank"), default="gate", help="DC-centered zoner mode")
    ap.add_argument("--zoner-width-khz", type=float, default=2.0, help="DC-centered zoner full width in kHz (default 2.0)")
    ap.add_argument("--lb-preset", choices=("long_range_180km", "tactical_80km", "bench_tripod_15km"), default="long_range_180km")
    ap.add_argument("--rain-mode", choices=("off", "light", "heavy_squall"), default="off")
    ap.add_argument("--road-traffic", action="store_true", help="Enable moving highway vehicle confusers")
    ap.add_argument("--web-port", type=int, default=8765, help="Local HTTP port for live Plotly web UI (default 8765)")
    ap.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab for live Plotly web UI")
    ap.add_argument("--matplotlib", action="store_true", help="Use legacy Matplotlib interactive backend instead of Plotly web UI")
    ap.add_argument("--web", action="store_true", help="Force interactive Matplotlib WebAgg browser backend (with --matplotlib)")
    ap.add_argument(
        "--headless-snapshot",
        default="",
        help="Render offline snapshot PNG to this path using Agg backend (no X11 display needed)",
    )
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    run_gui(args)


if __name__ == "__main__":
    main()
