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
    RADAR_CTRL_MTI_EN,
    RADAR_TRK_COASTING,
    RADAR_TRK_CONFIRMED,
    RADAR_TRK_FREE,
    RADAR_TRK_TENTATIVE,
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Reorder RDM power `(N_RANGE, M_PULSES)` so Y=Range (km) ascending and X=Velocity (m/s) ascending.

    Returns:
        `(rdm_db, range_km, vel_mps, noise_floor_db, vmin_db, vmax_db)`
        where `vmin_db = noise_floor_db - 4.0` ensures the noise floor is always clearly visible.
    """
    n_r, m_d = rdm_power.shape
    range_km = np.arange(n_r, dtype=np.float64) * (physics.range_bin_m(n_r) / 1000.0)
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
) -> None:
    """Update the Observatory Light RDM + Error Strip + R5F HUD Matplotlib figure."""
    ax_rdm = axes_bundle["ax_rdm"]
    ax_err_r = axes_bundle["ax_err_r"]
    ax_err_v = axes_bundle["ax_err_v"]
    ax_hud = axes_bundle["ax_hud"]
    cmap = axes_bundle["cmap"]

    rdm_db, range_km, vel_mps, noise_db, vmin_db, vmax_db = rdm_to_velocity_axis_db(rdm_power, physics)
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

    # 2D CA-CFAR detections
    if dets:
        dx = [physics.doppler_bin_to_vel_mps(d["doppler_bin"], m_d) for d in dets]
        dy = [physics.bin_to_range_m(d["range_bin"], n_r) / 1000.0 for d in dets]
        sc_det = ax_rdm.scatter(
            dx, dy, s=52, c="#FFFFFF", edgecolors=OBS_INK, linewidths=0.9,
            marker="^", zorder=5, label="2D CA-CFAR",
        )
        axes_bundle["overlays"].append(sc_det)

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
        rx_km = trk.range_m / 1000.0
        sc_t = ax_rdm.scatter(
            [trk.vel_mps], [rx_km], s=68, c=col, edgecolors="#FFFFFF", linewidths=1.2,
            marker="D", zorder=6, label=(None if knet_labeled else "R5F Split-KNet"),
        )
        knet_labeled = True
        axes_bundle["overlays"].append(sc_t)
        if isl is not None:
            sc_imm = ax_rdm.scatter(
                [isl.imm_vel_mps], [isl.imm_range_m / 1000.0], s=130,
                facecolors="none", edgecolors="#F9FB0E" if is_man else "#38BDF8",
                linewidths=1.8, marker="s", zorder=6,
                label=(None if imm_labeled else "R5F IMM-CV/CA"),
            )
            imm_labeled = True
            axes_bundle["overlays"].append(sc_imm)
        # 5-second projected range displacement vector
        dr_proj_km = (trk.vel_mps * 5.0) / 1000.0
        arr = ax_rdm.annotate(
            "",
            xy=(trk.vel_mps, max(0.05, min(range_km[-1] - 0.05, rx_km + dr_proj_km))),
            xytext=(trk.vel_mps, rx_km),
            arrowprops=dict(arrowstyle="->", color="#FFFFFF", lw=1.6),
            zorder=6,
        )
        axes_bundle["overlays"].append(arr)
        lbl = f"T{trk.track_id} ({trk.status_name[0]})"
        if isl is not None:
            lbl += f" P_CA={isl.imm_p_ca:.2f}"
        align_right = trk.vel_mps > 70.0
        txt = ax_rdm.text(
            trk.vel_mps - 4.5 if align_right else trk.vel_mps + 4.5,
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

    mti_tag = "In-PL 3P-MTI: ON" if pl_mti_en else "In-PL 3P-MTI: OFF"
    ax_rdm.set_title(
        f"Range-Doppler Map ({n_r}×{m_d}, Parula) — CPI #{mb.cpi_count} | {mti_tag}\n"
        f"Noise Floor {noise_db:.1f} dB, Peak +{vmax_rel:.1f} dB",
        color=OBS_INK, fontsize=10.2, fontweight="bold", pad=8,
    )
    ax_rdm.set_xlabel("Radial Velocity v_r (m/s)  [Inbound < 0 | Outbound > 0]", color=OBS_INK, fontsize=9.5)
    ax_rdm.set_ylabel("Range (km)", color=OBS_INK, fontsize=9.5)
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
    pl_mti_str = "ON (CTRL[8]=1)" if pl_mti_en else "OFF (CTRL[8]=0)"
    lines = [
        f"ZUBoard 1CG Stage 2 Radar HUD  [{mode_label}]  |  PL-MTI: {pl_mti_str}",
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
        lbl = "CTRL[8] In-PL 3P-MTI: ON  (3-Pulse Binomial Active — Click to Disable)"
    else:
        bg, hover, edge, fg = "#F5EFE6", "#EDE3D4", "#C84B28", "#8F3116"
        lbl = "CTRL[8] In-PL 3P-MTI: OFF  (Bypass — Click to Enable)"
    btn.label.set_text(lbl)
    btn.label.set_color(fg)
    btn.label.set_fontsize(8.4)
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

    fig = plt.figure(figsize=(14.0, 8.6), facecolor=OBS_BG)
    gs = GridSpec(
        3, 2, figure=fig,
        width_ratios=[1.35, 1.0], height_ratios=[1.0, 1.0, 1.25],
        top=0.89, bottom=0.07, left=0.06, right=0.97, wspace=0.22, hspace=0.40,
    )
    ax_rdm = fig.add_subplot(gs[:, 0])
    ax_err_r = fig.add_subplot(gs[0, 1])
    ax_err_v = fig.add_subplot(gs[1, 1])
    ax_hud = fig.add_subplot(gs[2, 1])

    ax_btn_mti = fig.add_axes([0.555, 0.935, 0.415, 0.044])
    btn_mti = Button(ax_btn_mti, "CTRL[8] In-PL 3P-MTI: OFF", color="#F5EFE6", hovercolor="#EDE3D4")
    _style_mti_button(btn_mti, ax_btn_mti, enabled=False)

    ax_rdm.set_facecolor(OBS_SURFACE)
    return fig, {
        "ax_rdm": ax_rdm,
        "ax_err_r": ax_err_r,
        "ax_err_v": ax_err_v,
        "ax_hud": ax_hud,
        "ax_btn_mti": ax_btn_mti,
        "btn_mti": btn_mti,
        "im": None,
        "cbar": None,
        "overlays": [],
        "cmap": make_parula_cmap(),
    }


def run_gui(args: argparse.Namespace) -> dict[str, Any]:
    import matplotlib

    if args.headless_snapshot:
        matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    client = ZUBoardClient(host=args.host, port=args.port, timeout=3.0, mock=args.mock)
    physics = RadarPhysics()
    mock_engine = MockRadarEngine(dt_s=args.dt_s) if args.mock else None

    pl_mti_mode = getattr(args, "pl_mti", "auto")
    pl_mti_en = False

    def apply_pl_mti_state(enabled: bool) -> None:
        nonlocal pl_mti_en
        pl_mti_en = bool(enabled)
        if args.mock:
            assert mock_engine is not None
            mock_engine.mti_en = pl_mti_en
        else:
            cur_ctrl = client.reg_read(REG_RADAR_CTRL)
            # Clear W1P bits [2],[4],[5] while toggling persistent bit [8]
            new_ctrl = (cur_ctrl & ~((1 << 2) | (1 << 4) | (1 << 5) | RADAR_CTRL_MTI_EN))
            if pl_mti_en:
                new_ctrl |= RADAR_CTRL_MTI_EN
            client.reg_write(REG_RADAR_CTRL, new_ctrl)
            print(f"[GUI] Live CTRL[8] In-PL 3P-MTI -> {'ON' if pl_mti_en else 'OFF'} (REG_RADAR_CTRL=0x{new_ctrl:08X})")

    if not args.mock:
        ver = client.reg_read(REG_RADAR_VERSION)
        n_r, m_p = client.read_stage2_grid_info()
        cur_ctrl = client.reg_read(REG_RADAR_CTRL)
        if pl_mti_mode == "on":
            apply_pl_mti_state(True)
        elif pl_mti_mode == "off":
            apply_pl_mti_state(False)
        else:
            pl_mti_en = bool(cur_ctrl & RADAR_CTRL_MTI_EN)
        print(
            f"Connected to ZUBoard 1CG ({args.host}:{args.port}): VERSION=0x{ver:08X} "
            f"GRID={n_r}x{m_p} PL_MTI={'ON' if pl_mti_en else 'OFF'}"
        )
        # Free-running GUI: keep R5F wall-clock dt, but force a known MTI notch (overrides any
        # stale scenario override left in SCRATCH by run_stage2_radar_hw.py).
        client.set_r5f_scenario_override(dt_s=0.0, mti_notch_mps=args.mti_notch_mps)
    else:
        if pl_mti_mode == "on":
            apply_pl_mti_state(True)
        print(
            f"Running Stage 2 Radar GUI in --mock mode (256x64 fixed-point + C99 R5F tracker, "
            f"PL_MTI={'ON' if pl_mti_en else 'OFF'})"
        )

    fig, axes_bundle = create_gui_figure()
    _style_mti_button(axes_bundle["btn_mti"], axes_bundle["ax_btn_mti"], pl_mti_en)

    def _on_toggle_mti(_event) -> None:
        apply_pl_mti_state(not pl_mti_en)
        _style_mti_button(axes_bundle["btn_mti"], axes_bundle["ax_btn_mti"], pl_mti_en)
        fig.canvas.draw_idle()

    axes_bundle["btn_mti"].on_clicked(_on_toggle_mti)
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

    mode_label = "MOCK 256x64 + C99 R5F" if args.mock else f"LIVE {args.host}:{args.port}"
    last_mb: RadarTrackMailbox | None = None
    last_imm_mb: RadarImmMailbox | None = None
    last_rdm: np.ndarray | None = None
    last_dets: list[dict[str, int]] = []
    last_truth: list[dict[str, float]] | None = None

    def step_once() -> None:
        nonlocal last_mb, last_imm_mb, last_rdm, last_dets, last_truth
        if args.mock:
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
                d for d in ca_cfar_2d_int(rdm, alpha_q8=int(round(12.5 * 256)), nms_en=True)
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
            truth=last_truth, imm_mb=last_imm_mb, pl_mti_en=pl_mti_en,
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
            truth=last_truth, imm_mb=last_imm_mb, pl_mti_en=pl_mti_en,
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
