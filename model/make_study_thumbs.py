#!/usr/bin/env python3
"""Generate crisp 280x180 light-mode figure thumbnails for all 15 study cards.

- For the 10 studies with existing Matplotlib / live silicon figures, crops the
  most iconic plot panel directly from the real PNG at high resolution.
- For the 5 pure interactive HTML studies, renders a faithful light-mode mini-figure
  matching the exact centerpiece visual inside each study page.
- Also writes /tmp/thumbs_contact_sheet.png for visual verification.
"""

from __future__ import annotations
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


STUDIES_DIR = Path(__file__).resolve().parent.parent / "studies"
THUMBS_DIR = STUDIES_DIR / "thumbs"
THUMBS_DIR.mkdir(parents=True, exist_ok=True)
TW, TH = 280, 180


def crop_panel(src_name: str, box_frac: tuple[float, float, float, float], dst_name: str) -> None:
    """Crop normalized (x0, y0, x1, y1) region from an existing study PNG and resize to TWxTH."""
    im = Image.open(STUDIES_DIR / src_name).convert("RGB")
    w, h = im.size
    x0, y0, x1, y1 = box_frac
    cropped = im.crop((int(w * x0), int(h * y0), int(w * x1), int(h * y1)))
    thumb = ImageOps.fit(cropped, (TW, TH), method=Image.Resampling.LANCZOS)
    thumb.save(THUMBS_DIR / dst_name, optimize=True)


def init_fig() -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(2.8, 1.8), dpi=100)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FAF9F6")
    for sp in ax.spines.values():
        sp.set_color("#C9C4B8")
    ax.tick_params(colors="#5C6778", labelsize=6, length=2)
    return fig, ax


def make_summary_thumb() -> None:
    """Clean light-mode ZUBoard 1CG Master Summary figure (SoC + Live Step + KPIs)."""
    fig, ax = init_fig()
    # Clean 100 deg/s closed-loop FTR + Feedforward step curve + KPI banner
    t = np.linspace(0, 400, 260)
    u = np.where(t >= 180, 100.0, 0.0)
    dt_step = np.maximum(t - 180.0, 0.0)
    ftr = np.where(t >= 180, 100.0 * (1.0 - np.exp(-dt_step / 14.0) * (np.cos(dt_step / 14.0) - 0.6 * np.sin(dt_step / 14.0))), 0.0)
    ff = np.where(t >= 180, 100.0 * (1.0 + 0.06 * np.exp(-dt_step / 10.0)), 0.0)

    ax.fill_between(t, 0, ff, color="#157F5B", alpha=0.11)
    ax.plot(t, u, ":", color="#5C6778", lw=1.2)
    ax.plot(t, ftr, color="#1E4D8C", lw=1.9, label="FTR")
    ax.plot(t, ff, color="#157F5B", lw=2.3, label="FF")

    # Sleek header pills inside thumbnail (well clear of the step curve!)
    ax.text(14, 134, "ZUBoard 1CG · Stage 1 v3", color="#157F5B", fontsize=7.3, fontweight="bold")
    ax.text(14, 46, "0.027 °/hr\nQ = 100,003\n0.006 °C", color="#364152", fontsize=6.4, fontweight="bold")
    ax.text(290, 30, "+100 °/s\nLive Step", color="#1E4D8C", fontsize=6.8, fontweight="bold", ha="center")

    ax.set_xlim(0, 400); ax.set_ylim(-8, 154)
    ax.grid(True, color="#E8E5DD", ls="--", lw=0.6)
    ax.set_xticks([]); ax.set_yticks([])
    plt.subplots_adjust(0.04, 0.06, 0.96, 0.94)
    fig.savefig(THUMBS_DIR / "summary.png", dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)


def make_cvg_crash_thumb() -> None:
    """n=2 wineglass breathing + Coriolis mode mini-figure."""
    fig, ax = init_fig()
    th = np.linspace(0, 2 * math.pi, 240)
    r0 = np.ones_like(th)
    r_drv = 1.0 + 0.24 * np.cos(2 * th)
    r_sns = 1.0 + 0.24 * np.sin(2 * th)
    ax.plot(r0 * np.cos(th), r0 * np.sin(th), ":", color="#94A3B8", lw=1.1)
    ax.fill(r_drv * np.cos(th), r_drv * np.sin(th), color="#1E4D8C", alpha=0.16)
    ax.plot(r_drv * np.cos(th), r_drv * np.sin(th), color="#1E4D8C", lw=2.2)
    ax.plot(r_sns * np.cos(th), r_sns * np.sin(th), "--", color="#B45309", lw=1.7)
    ax.scatter([1.24, -1.24, 0, 0], [0, 0, 0.76, -0.76], s=18, color="#1E4D8C", zorder=5)
    ax.text(-1.55, 1.08, "n=2 Wineglass", color="#161B22", fontsize=7.5, fontweight="bold")
    ax.text(0.45, -1.28, "DX / SX / SY", color="#B45309", fontsize=7.0, fontweight="bold")
    ax.set_aspect("equal")
    ax.set_xlim(-1.65, 1.65); ax.set_ylim(-1.40, 1.35)
    ax.axis("off")
    plt.subplots_adjust(0.02, 0.02, 0.98, 0.98)
    fig.savefig(THUMBS_DIR / "cvg_crash.png", dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)


def make_pi_vs_pid_thumb() -> None:
    """PI (smooth green) vs PID (noisy red derivative blowup) mini-figure."""
    fig, ax = init_fig()
    rng = np.random.default_rng(7)
    t = np.linspace(0, 1.0, 200)
    step = 1.0 - np.exp(-t / 0.14)
    pi_sig = step + rng.normal(0, 0.015, len(t))
    pid_sig = step + 0.12 * np.sin(28 * t) * np.exp(-t * 3) + rng.normal(0, 0.11, len(t))
    ax.axhline(1.0, color="#94A3B8", ls=":", lw=1.0)
    ax.plot(t, pid_sig, color="#C84B28", lw=1.2, alpha=0.88, label="PID (D noise!)")
    ax.plot(t, pi_sig, color="#157F5B", lw=2.2, label="PI (Clean)")
    ax.set_xlim(0, 1.0); ax.set_ylim(-0.15, 1.48)
    ax.grid(True, color="#E8E5DD", ls="--", lw=0.6)
    ax.legend(loc="lower right", fontsize=6.5, framealpha=0.90, facecolor="#FFFFFF", edgecolor="#C9C4B8", labelcolor="#161B22")
    ax.set_xticks([]); ax.set_yticks([])
    plt.subplots_adjust(0.05, 0.07, 0.96, 0.93)
    fig.savefig(THUMBS_DIR / "pi_vs_pid.png", dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)


def make_quad_vacuum_thumb() -> None:
    """LCC Gold Getter Vacuum Q(P) S-curve mini-figure."""
    fig, ax = init_fig()
    p_torr = np.logspace(-7, -1, 200)
    q_ted = 1.2e5
    q_gas = 4.0e2 / p_torr
    q_tot = 1.0 / (1.0 / q_ted + 1.0 / q_gas)
    ax.loglog(p_torr, q_tot, color="#B45309", lw=2.4)
    ax.axvspan(1e-7, 1e-5, color="#157F5B", alpha=0.16)
    ax.axhline(q_ted, color="#1E4D8C", ls="--", lw=1.1)
    ax.text(2e-7, 1.5e5, "Q_TED Plateau", color="#1E4D8C", fontsize=6.8, fontweight="bold")
    ax.text(1.5e-7, 8e3, "NEG Getter\n<1 µTorr", color="#0F5132", fontsize=6.5, fontweight="bold")
    ax.set_xlim(1e-7, 1e-1); ax.set_ylim(3e3, 3e5)
    ax.grid(True, which="both", color="#E8E5DD", ls="--", lw=0.5)
    ax.set_xticks([]); ax.set_yticks([])
    plt.subplots_adjust(0.06, 0.08, 0.96, 0.93)
    fig.savefig(THUMBS_DIR / "quad_vacuum.png", dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)


def make_bug02_rgmii_thumb() -> None:
    """RGMII TXC 2ns DLL Eye Diagram mini-figure."""
    fig, ax = init_fig()
    t = np.linspace(0, 2 * math.pi, 200)
    eye_hi = np.tanh(3.5 * np.sin(t))
    ax.fill_between(t, -eye_hi, eye_hi, color="#157F5B", alpha=0.14)
    ax.plot(t, eye_hi, color="#157F5B", lw=2.0)
    ax.plot(t, -eye_hi, color="#157F5B", lw=2.0)
    # Bad edge-aligned TXC (red) vs fixed 2ns shifted TXC (cyan)
    ax.axvline(math.pi, color="#C84B28", ls="--", lw=1.8)
    ax.axvline(math.pi * 0.5, color="#1E4D8C", ls="-", lw=2.2)
    ax.text(0.45, 0.72, "2ns DLL\n0x06D1", color="#1E4D8C", fontsize=6.7, fontweight="bold")
    ax.text(3.35, -0.82, "0x16D1\nFAIL", color="#991B1B", fontsize=6.7, fontweight="bold")
    ax.set_xlim(0, 2 * math.pi); ax.set_ylim(-1.25, 1.25)
    ax.set_xticks([]); ax.set_yticks([])
    plt.subplots_adjust(0.05, 0.07, 0.96, 0.93)
    fig.savefig(THUMBS_DIR / "bug02_rgmii.png", dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)


def make_bug01_ddr_thumb() -> None:
    """A53 / R5F LPDDR4 Memory Collision -> Partitioned Map mini-figure."""
    fig, ax = init_fig()
    # Left bar: Collision; Right bar: Fixed partition
    ax.barh([1.15], [0.75], left=0.05, height=0.38, color="#1E4D8C", edgecolor="#FFFFFF")
    ax.barh([1.15], [0.25], left=0.05, height=0.38, color="#C84B28", hatch="///", edgecolor="#161B22")
    ax.text(0.55, 1.15, "COLLISION @ 0x100000!", color="#FFFFFF", fontsize=6.6, fontweight="bold", ha="center", va="center")

    ax.barh([0.45], [0.60], left=0.05, height=0.38, color="#157F5B", edgecolor="#FFFFFF")
    ax.barh([0.45], [0.26], left=0.68, height=0.38, color="#7A4B94", edgecolor="#FFFFFF")
    ax.text(0.35, 0.45, "A53 (0x0..768M)", color="#FFFFFF", fontsize=6.6, fontweight="bold", ha="center", va="center")
    ax.text(0.81, 0.45, "R5F\n0x30M", color="#FFFFFF", fontsize=6.3, fontweight="bold", ha="center", va="center")

    ax.set_xlim(0, 1.0); ax.set_ylim(0.05, 1.60)
    ax.axis("off")
    plt.subplots_adjust(0.03, 0.05, 0.97, 0.95)
    fig.savefig(THUMBS_DIR / "bug01_ddr.png", dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)


def make_bug03_split_reg_tear_thumb() -> None:
    """36-bit split-register tear (0x94/0x98) spike vs clean atomic wave mini-figure."""
    fig, ax = init_fig()
    t = np.linspace(0, 2.0, 260)
    clean = 0.28 * np.sin(2.0 * math.pi * 0.75 * t + 0.15) + 0.12 * np.sin(2.0 * math.pi * 1.5 * t)
    torn = clean.copy()
    # Inject sharp tear spikes right at true zero-crossings of the bipolar waveform
    zcs = [i for i in range(10, len(t) - 14) if clean[i - 1] * clean[i] <= 0]
    for idx in zcs:
        # + -> - tears to +2^32; - -> + tears to -2^32
        sgn = 1.0 if clean[idx - 1] > 0 else -1.0
        torn[idx:idx + 4] = sgn * 1.08
        torn[idx + 4:idx + 14] += sgn * 0.42 * np.exp(-np.arange(10) / 3.0)

    ax.axhline(0.0, color="#C9C4B8", ls=":", lw=0.9)
    ax.plot(t, torn, color="#C84B28", lw=1.4, alpha=0.92)
    ax.plot(t, clean, color="#157F5B", lw=2.1)
    bbox_red = dict(boxstyle="round,pad=0.22", facecolor="#FEF2F2", edgecolor="#C84B28", lw=0.8, alpha=0.92)
    bbox_grn = dict(boxstyle="round,pad=0.22", facecolor="#ECFDF5", edgecolor="#157F5B", lw=0.8, alpha=0.92)
    ax.text(0.06, 1.13, "0x94/0x98 TEAR: 49,037 dps", color="#991B1B", fontsize=6.4, fontweight="bold", bbox=bbox_red)
    ax.text(0.06, -1.21, "Atomic CTRL[0]: 0.229 dps", color="#0F5132", fontsize=6.4, fontweight="bold", bbox=bbox_grn)
    ax.set_xlim(0.0, 2.0); ax.set_ylim(-1.38, 1.38)
    ax.grid(True, color="#E8E5DD", ls="--", lw=0.5)
    ax.set_xticks([]); ax.set_yticks([])
    plt.subplots_adjust(0.05, 0.07, 0.96, 0.93)
    fig.savefig(THUMBS_DIR / "bug03_split_reg_tear.png", dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)


def make_r5f_selfcal_gn_thumb() -> None:
    """Autonomous Cortex-R5F GN + SelfCal 2-panel light-mode thumbnail."""
    import json

    bench_path = STUDIES_DIR / "r5f_selfcal_gn_bench.json"
    if not bench_path.is_file():
        return
    data = json.loads(bench_path.read_text())
    s1 = data["scenario1_gn"]
    s5 = data["scenario5_adev"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(2.8, 1.8), dpi=100, facecolor="#FFFFFF")
    fig.suptitle("R5F Autonomous GN + SelfCal", color="#157F5B", fontsize=8.0, fontweight="bold", y=0.95)
    for ax in (ax1, ax2):
        ax.set_facecolor("#FAF9F6")
        for sp in ax.spines.values():
            sp.set_color("#C9C4B8")
        ax.grid(True, color="#E8E5DD", ls="--", lw=0.5)

    ks = np.arange(len(s1["cmp_gn"]))
    ax1.semilogy(ks, s1["cmp_chord"], "--", color="#B45309", lw=1.3)
    ax1.semilogy(ks, s1["cmp_gn"], "o-", color="#157F5B", lw=1.9, ms=2.6)
    ax1.set_title("GN |Δf|→1 mHz", color="#364152", fontsize=7.0, pad=3)
    ax1.set_ylim(1e-4, 30)

    taus = np.array(s5["taus_s"])
    ax2.loglog(taus, s5["adev_before_dph"], color="#C84B28", lw=1.6)
    ax2.loglog(taus, s5["adev_after_dph"], color="#1E4D8C", lw=2.0)
    ax2.set_title("ADEV 8× Drop", color="#364152", fontsize=7.0, pad=3)

    for ax in (ax1, ax2):
        ax.set_xticks([])
        ax.set_yticks([])
        ax.minorticks_off()
    fig.subplots_adjust(left=0.05, right=0.96, top=0.79, bottom=0.08, wspace=0.14)
    fig.savefig(THUMBS_DIR / "r5f_selfcal_gn.png", dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)


def make_hil_imu_benchmark_thumb() -> None:
    """2-panel light-mode thumbnail: Multi-Floor Walk + Auto route (left) & MCI Star-Field (right)."""
    import json
    from matplotlib.colors import LinearSegmentedColormap

    data_path = STUDIES_DIR / "hil_imu_missions_data.json"
    if not data_path.is_file():
        return
    data = json.loads(data_path.read_text())

    star_rgb = [
        (62/255, 38/255, 168/255), (72/255, 72/255, 218/255), (49/255, 121/255, 240/255),
        (26/255, 160/255, 211/255), (25/255, 186/255, 165/255), (91/255, 196/255, 114/255),
        (180/255, 193/255, 75/255), (244/255, 187/255, 58/255), (249/255, 251/255, 21/255),
    ]
    star_cmap = LinearSegmentedColormap.from_list("starfield", star_rgb, N=256)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(2.8, 1.8), dpi=100, facecolor="#FFFFFF")
    ax1.set_facecolor("#FAF9F6")
    for sp in ax1.spines.values():
        sp.set_color("#C9C4B8")
    ax1.grid(True, color="#E8E5DD", ls="--", lw=0.5)

    tr = np.array(data["walk"]["truth_pos"])
    sc = np.array(data["walk"]["tiers"]["stage1_v4_selfcal"]["zupt_pos"])
    cm = np.array(data["walk"]["tiers"]["consumer_mems"]["zupt_pos"])
    ax1.plot(tr[:, 0], tr[:, 1], "--", color="#161B22", lw=1.1)
    ax1.plot(cm[:, 0], cm[:, 1], color="#C84B28", lw=1.1, alpha=0.8)
    ax1.plot(sc[:, 0], sc[:, 1], color="#157F5B", lw=1.7)
    ax1.set_title("5-Mission INS", color="#161B22", fontsize=6.8, fontweight="bold", pad=3)
    ax1.set_aspect("equal", adjustable="datalim")
    ax1.set_xticks([]); ax1.set_yticks([])

    img = np.array(data["startracker"]["modes"]["vib"]["tiers"]["stage1_v4_selfcal"]["img"])
    bg_med = float(np.median(img[:16, :16]))
    bg_std = max(float(np.std(img[:16, :16])), 1.0)
    soft = max(2.5 * bg_std, 3.5)
    img_s = np.arcsinh((img - bg_med) / soft)
    ax2.imshow(img_s, origin="lower", cmap=star_cmap, vmin=np.arcsinh(-3.5 * bg_std / soft), vmax=float(np.max(img_s)), interpolation="nearest")
    ax2.set_title("MCI Star-Field (6.95×)", color="#161B22", fontsize=6.8, fontweight="bold", pad=3)
    ax2.set_xticks([]); ax2.set_yticks([])
    for sp in ax2.spines.values():
        sp.set_color("#C9C4B8")

    fig.subplots_adjust(left=0.04, right=0.97, top=0.84, bottom=0.06, wspace=0.10)
    fig.savefig(THUMBS_DIR / "hil_imu_benchmark.png", dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)


def make_radar_link_budget_thumb() -> None:
    """Observatory Light radar link-budget waterfall + DSP SNR lift mini-figure."""
    fig, ax = init_fig()
    labels = ["EIRP", "TxL", "Path", "RCS", "RxP", "Pr", "N", "+DSP"]
    # Normalized visual waterfall bars matching X-Band AESA cascade
    bottoms = [0, 71.4, -39.0, -39.0, -150.6, -150.6, -150.6, -150.6]
    heights = [72.5, 1.1, 110.4, 7.0, 118.6, 20.2, 20.2, 38.6]
    colors = ["#1E4D8C", "#C84B28", "#C84B28", "#7A4B94", "#C84B28", "#1E4D8C", "#B91C1C", "#157F5B"]

    xs = np.arange(len(labels))
    ax.axhline(-130.4, color="#B91C1C", ls="--", lw=1.1, alpha=0.85)
    ax.axhline(-117.4, color="#157F5B", ls=":", lw=1.1, alpha=0.9)
    for x, b, h, c in zip(xs, bottoms, heights, colors):
        ax.bar(x, h, bottom=b, width=0.62, color=c, alpha=0.84, edgecolor=c, lw=0.7)

    ax.text(0.05, 86, "13-Stage Radar Link Budget", color="#161B22", fontsize=7.2, fontweight="bold")
    ax.text(7.2, -104, "+18.4 dB\nSNR", color="#157F5B", fontsize=6.5, fontweight="bold", ha="right")
    ax.text(0.05, -124, "Noise N", color="#B91C1C", fontsize=6.0, fontweight="bold")
    ax.set_xlim(-0.6, 7.6)
    ax.set_ylim(-165, 108)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=5.6, color="#364152")
    ax.set_yticks([])
    ax.grid(True, axis="y", color="#E8E5DD", ls="--", lw=0.5)
    plt.subplots_adjust(0.04, 0.14, 0.97, 0.94)
    fig.savefig(THUMBS_DIR / "radar_link_budget.png", dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)


def make_rcs_modeling_estimation_thumb() -> None:
    """Observatory Light polar T-38 RCS + survivorship-bias mini-figure."""
    fig = plt.figure(figsize=(TW / 100.0, TH / 100.0), dpi=100, facecolor="#FFFFFF")
    ax_p = fig.add_axes([0.03, 0.10, 0.50, 0.80], projection="polar", facecolor="#FFFFFF")
    ax_b = fig.add_axes([0.60, 0.22, 0.36, 0.62], facecolor="#FFFFFF")

    # T-38 polar P50 pattern (0 deg = nose at top, clockwise)
    degs = np.linspace(0, 360, 361)
    a = np.where(degs > 180, 360 - degs, degs)
    rad = np.deg2rad(a)
    p50 = (
        -1.5 + 2.5 * np.sin(rad) ** 2 - 0.5 * np.cos(rad)
        + 9.5 * np.exp(-((a - 58.0) / 5.5) ** 2)
        + 10.5 * np.exp(-((a - 90.0) / 2.4) ** 2)
        + 7.5 * np.exp(-((a - 122.0) / 5.8) ** 2)
        - 9.5 * np.exp(-((a - 38.0) / 7.5) ** 2)
        - 9.5 * np.exp(-((a - 142.0) / 7.5) ** 2)
    )
    naive = p50 + 3.2 * np.exp(-((a) / 55.0) ** 2) + 2.4 * np.exp(-((a - 180.0) / 55.0) ** 2) + 1.2
    th = np.deg2rad(degs)

    ax_p.set_theta_zero_location("N")
    ax_p.set_theta_direction(-1)
    ax_p.plot(th, naive, color="#C84B28", lw=1.2, ls="--", alpha=0.9)
    ax_p.plot(th, p50, color="#7A4B94", lw=1.6)
    ax_p.fill(th, p50, color="#7A4B94", alpha=0.14)
    ax_p.set_ylim(-16, 16)
    ax_p.set_xticks(np.deg2rad([0, 90, 180, 270]))
    ax_p.set_xticklabels(["", "", "", ""])
    ax_p.set_yticklabels([])
    ax_p.grid(True, color="#E8E5DD", lw=0.5)
    ax_p.spines["polar"].set_color("#C9C4B8")
    ax_p.spines["polar"].set_linewidth(0.7)
    ax_p.text(0.5, 1.04, "0° Nose", transform=ax_p.transAxes, ha="center", va="bottom", fontsize=5.3, fontweight="bold", color="#5C6778")

    # Right mini panel: Survivorship bias collapsing vs geometry SNR margin
    m = np.linspace(-2, 18, 80)
    bias = 5.4 * np.exp(-np.maximum(0, m + 2) / 4.2)
    ax_b.plot(m, bias, color="#157F5B", lw=1.7)
    ax_b.fill_between(m, 0, bias, color="#157F5B", alpha=0.12)
    ax_b.axvline(12, color="#7A4B94", ls="--", lw=1.0)
    ax_b.axhline(0, color="#C9C4B8", lw=0.6)
    ax_b.set_title("T-38 RCS & Bias", fontsize=6.4, fontweight="bold", color="#161B22", pad=3)
    ax_b.text(12.4, 3.8, "+12 dB\n0 bias", fontsize=5.1, fontweight="bold", color="#157F5B")
    ax_b.set_xlim(-2, 18)
    ax_b.set_ylim(-0.4, 6.2)
    ax_b.set_xticks([0, 12])
    ax_b.set_xticklabels(["0", "+12"], fontsize=5.2, color="#5C6778")
    ax_b.set_yticks([])
    ax_b.grid(True, color="#E8E5DD", ls="--", lw=0.45)
    for sp in ("top", "right"):
        ax_b.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_b.spines[sp].set_color("#C9C4B8")
        ax_b.spines[sp].set_linewidth(0.7)

    fig.savefig(THUMBS_DIR / "rcs_modeling_estimation.png", dpi=100, facecolor="#FFFFFF")
    plt.close(fig)


def make_radar_resolution_thumb() -> None:
    """Observatory Light 1D Matched Filter + Zero-Padded Doppler Resolution mini-figure."""
    fig = plt.figure(figsize=(TW / 100.0, TH / 100.0), dpi=100, facecolor="#FFFFFF")
    ax1 = fig.add_axes([0.07, 0.22, 0.41, 0.62], facecolor="#FFFFFF")
    ax2 = fig.add_axes([0.55, 0.22, 0.41, 0.62], facecolor="#FFFFFF")

    # Left: 2-target matched filter sinc resolution
    r = np.linspace(-14, 14, 240)
    y = 20 * np.log10(np.maximum(1e-3, np.abs(np.sinc((r + 3.8) / 3.4) + np.sinc((r - 3.8) / 3.4)) / 1.05))
    ax1.plot(r, y, color="#C84B28", lw=1.6)
    ax1.fill_between(r, -32, y, color="#C84B28", alpha=0.11)
    ax1.axvline(-3.8, color="#5C6778", ls=":", lw=0.7)
    ax1.axvline(3.8, color="#5C6778", ls=":", lw=0.7)
    ax1.set_title("Range ΔR=c/2B", fontsize=6.1, fontweight="bold", color="#161B22", pad=3)
    ax1.set_xlim(-14, 14)
    ax1.set_ylim(-32, 3)
    ax1.set_xticks([-8, 0, 8])
    ax1.set_xticklabels(["-8", "0", "+8"], fontsize=5.0, color="#5C6778")
    ax1.set_yticks([])
    ax1.grid(True, color="#E8E5DD", ls="--", lw=0.45)

    # Right: Slow-time Doppler raw bins vs 4x zero-padded curve
    f_zp = np.linspace(-4, 4, 240)
    z_zp = 20 * np.log10(np.maximum(1e-3, np.abs(np.sinc(f_zp - 0.5))))
    f_raw = np.arange(-4, 5, 1.0)
    z_raw = 20 * np.log10(np.maximum(1e-3, np.abs(np.sinc(f_raw - 0.5))))
    ax2.plot(f_zp, z_zp, color="#157F5B", lw=1.6)
    ax2.plot(f_raw, z_raw, "o:", color="#1E4D8C", lw=0.9, ms=2.6)
    ax2.set_title("Doppler & ZP", fontsize=6.1, fontweight="bold", color="#161B22", pad=3)
    ax2.set_xlim(-3.5, 3.5)
    ax2.set_ylim(-32, 3)
    ax2.set_xticks([-2, 0, 2])
    ax2.set_xticklabels(["-2", "0", "+2"], fontsize=5.0, color="#5C6778")
    ax2.set_yticks([])
    ax2.grid(True, color="#E8E5DD", ls="--", lw=0.45)

    for ax in (ax1, ax2):
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#C9C4B8")
            ax.spines[sp].set_linewidth(0.7)

    fig.savefig(THUMBS_DIR / "radar_range_doppler_resolution.png", dpi=100, facecolor="#FFFFFF")
    plt.close(fig)


def make_stage2_mti_vs_nomti_mdv_thumb() -> None:
    """Observatory Light 2-panel thumbnail for 3-Pulse MTI vs No-MTI High-DR MDV study."""
    import json

    metrics_path = STUDIES_DIR / "stage2_mti_vs_nomti_mdv_metrics.json"
    if not metrics_path.is_file():
        return
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    v = np.array(data["vel_grid_mps"], dtype=float)
    pd_mti = np.array(data["modes"]["mti_taylor_ca"]["pd_curve"], dtype=float) * 100.0
    pd_nomti = np.array(data["modes"]["nomti_bh92_maskaware_branch_a"]["pd_curve"], dtype=float) * 100.0

    zc = data["zoom_cut"]
    vz = np.array(zc["v_mps"], dtype=float)
    z_taylor = np.array(zc["nomti_taylor_naive"]["rdm_db"], dtype=float)
    z_nomti = np.array(zc["nomti_bh92_maskaware_branch_a"]["rdm_db"], dtype=float)
    t_nomti = np.array(zc["nomti_bh92_maskaware_branch_a"]["thr_db"], dtype=float)

    fig = plt.figure(figsize=(TW / 100.0, TH / 100.0), dpi=200, facecolor="#FFFFFF")
    fig.suptitle("3P-MTI vs. No-MTI High-DR (4.5× MDV)", color="#1E4D8C", fontsize=7.6, fontweight="bold", y=0.955)

    ax1 = fig.add_axes([0.07, 0.19, 0.41, 0.61], facecolor="#FAF9F6")
    ax2 = fig.add_axes([0.55, 0.19, 0.41, 0.61], facecolor="#FAF9F6")

    # Left: Pd vs Radial Velocity (0..40 m/s)
    ax1.axvspan(5.54, 25.0, color="#157F5B", alpha=0.11)
    ax1.plot(v, pd_mti, color="#C84B28", lw=1.45, label="3P-MTI")
    ax1.plot(v, pd_nomti, color="#157F5B", lw=1.75, label="No-MTI")
    ax1.axhline(50.0, color="#94A3B8", ls=":", lw=0.7)
    ax1.axvline(25.0, color="#C84B28", ls="--", lw=0.8, alpha=0.8)
    ax1.axvline(5.54, color="#157F5B", ls="--", lw=0.8, alpha=0.8)
    ax1.annotate(
        "", xy=(6.2, 56), xytext=(24.3, 56),
        arrowprops=dict(arrowstyle="->", color="#157F5B", lw=1.15),
    )
    ax1.text(15.2, 65, "25 to 5.5", color="#0F5132", fontsize=5.4, fontweight="bold", ha="center")
    ax1.set_title("Pd vs |v| (m/s)", fontsize=6.2, fontweight="bold", color="#161B22", pad=2.5)
    ax1.set_xlim(0, 40)
    ax1.set_ylim(-5, 108)
    ax1.set_xticks([0, 10, 20, 30, 40])
    ax1.set_xticklabels(["0", "10", "20", "30", "40"], fontsize=4.8, color="#5C6778")
    ax1.set_yticks([])

    # Right: Zoom Doppler cut comparing Taylor -35 dB leakage vs BH -92 dB + Mask-Aware CFAR
    ax2.axvspan(-5.5, 5.5, color="#C84B28", alpha=0.10)
    ax2.plot(vz, z_taylor, color="#C48A14", lw=1.0, alpha=0.85)
    ax2.plot(vz, z_nomti, color="#1E4D8C", lw=1.35)
    ax2.plot(vz, t_nomti, color="#157F5B", lw=0.95, ls="--")
    ax2.set_title("BH -92 vs Taylor Cut", fontsize=6.2, fontweight="bold", color="#161B22", pad=2.5)
    ax2.set_xlim(-17.8, 17.8)
    y_lo = max(-25.0, float(np.nanpercentile(z_nomti, 5)) - 5.0)
    y_hi = min(85.0, float(np.nanmax(z_nomti)) + 6.0)
    ax2.set_ylim(y_lo, y_hi)
    ax2.set_xticks([-15, 0, 15])
    ax2.set_xticklabels(["-15", "0", "+15"], fontsize=4.8, color="#5C6778")
    ax2.set_yticks([])

    for ax in (ax1, ax2):
        ax.grid(True, color="#E8E5DD", ls="--", lw=0.45)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#C9C4B8")
            ax.spines[sp].set_linewidth(0.7)

    fig.savefig(THUMBS_DIR / "stage2_mti_vs_nomti_mdv.png", dpi=200, facecolor="#FFFFFF")
    plt.close(fig)


def make_stage2_branch_a_torrance_thumb() -> None:
    """Observatory Light side-by-side live ZUBoard Parula RDM thumbnail for Branch A Torrance study."""
    import json
    import re
    from matplotlib.colors import LinearSegmentedColormap

    html_path = STUDIES_DIR / "live" / "stage2_branch_a_torrance_mitigation.html"
    if not html_path.is_file():
        return
    html = html_path.read_text(encoding="utf-8")
    m = re.search(r"const DATA = (\{.*?\});", html)
    if not m:
        return
    data = json.loads(m.group(1))
    pa = data["plots"]["stage_a"]
    pc = data["plots"]["stage_c"]

    parula_rgb = [
        "#352A87", "#1453C6", "#0F85D3", "#1AA0B2", "#6EBE74", "#F6C437", "#F9FB0E"
    ]
    parula = LinearSegmentedColormap.from_list("parula_live", parula_rgb, N=256)

    za = np.array(pa["rdm_mti_off_db"], dtype=float)
    zc = np.array(pc["rdm_mti_off_db"], dtype=float)
    dop = np.array(pa["doppler_khz"], dtype=float)
    rng = np.array(pa["range_km"], dtype=float)
    extent = [float(dop[0]), float(dop[-1]), float(rng[0]), float(rng[-1])]

    # Dynamic range anchored to noise floor so ±2.81 kHz PM spurs & targets pop cleanly
    va_min = max(-4.0, float(np.percentile(za, 15)) - 3.0)
    va_max = float(np.percentile(za, 99.3))
    vc_min = max(-4.0, float(np.percentile(zc, 15)) - 3.0)
    vc_max = float(np.percentile(zc, 99.3))

    fig = plt.figure(figsize=(TW / 100.0, TH / 100.0), dpi=200, facecolor="#FFFFFF")
    fig.suptitle("Torrance 8° · Live ZUBoard Branch A", color="#1E4D8C", fontsize=7.6, fontweight="bold", y=0.955)

    ax1 = fig.add_axes([0.04, 0.06, 0.44, 0.74], facecolor="#352A87")
    ax2 = fig.add_axes([0.52, 0.06, 0.44, 0.74], facecolor="#352A87")

    ax1.imshow(za, origin="lower", aspect="auto", cmap=parula, vmin=va_min, vmax=va_max, extent=extent, interpolation="nearest")
    ax1.axvline(2.812, color="#FFFFFF", ls=":", lw=0.65, alpha=0.8)
    ax1.axvline(-2.812, color="#FFFFFF", ls=":", lw=0.65, alpha=0.8)
    ax1.set_title("Stage A (44 Spur FA)", fontsize=6.3, fontweight="bold", color="#C84B28", pad=2.5)

    ax2.imshow(zc, origin="lower", aspect="auto", cmap=parula, vmin=vc_min, vmax=vc_max, extent=extent, interpolation="nearest")
    for tp in pc.get("target_truth_pts", []):
        ax2.scatter([tp["d_khz"]], [tp["r_km"]], s=30, facecolors="none", edgecolors="#FFFFFF", linewidths=1.15, zorder=5)
    ax2.set_title("Branch A (0 FA · 0 LSB)", fontsize=6.3, fontweight="bold", color="#157F5B", pad=2.5)

    for ax in (ax1, ax2):
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#C9C4B8")
            sp.set_linewidth(0.8)

    fig.savefig(THUMBS_DIR / "stage2_branch_a_torrance.png", dpi=200, facecolor="#FFFFFF")
    plt.close(fig)


def make_ve2302_aieml_cint32_fft_thumb() -> None:
    """Observatory Light 2-panel 560x360 thumbnail for XCVE2302 AIE-ML cint32 2D FFT study."""
    import json

    metrics_path = STUDIES_DIR / "ve2302_aieml_cint32_fft_metrics.json"
    if not metrics_path.is_file():
        return
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    tv = data["torrance_verification"]
    mem_limit_mb = float(data["devices"]["xcve2302"]["mem_tile_total_mb"])

    rec_by_grid = {row["grid_label"]: row for row in data["ve2302_recommended_grid_table"]}
    grid_keys = ["256x64", "1024x512", "2048x1024"]
    grid_labels = ["256×64", "1024×512", "2048×1024"]
    mem_pp_mb = [float(rec_by_grid[g]["cube_mb_pingpong"]) for g in grid_keys]
    rt_margins = [float(rec_by_grid[g]["timing_1lp_1ghz"]["rt_margin_x"]) for g in grid_keys]
    fits_pp = [bool(rec_by_grid[g]["fits_onchip_pingpong"]) for g in grid_keys]

    hl = data.get("headline", {})
    x86_sqnr = float(hl.get("x86sim_1024x512_power_sqnr_db") or tv["cint32_cint16_power_sqnr_db"])
    x86_err = float(hl.get("x86sim_max_target_err_db") or tv["max_target_err_vs_fp32_db"])
    sqnr_vals = [
        float(tv["fixed18_power_sqnr_db"]),
        x86_sqnr,
        float(tv["cint32_cint16_power_sqnr_db"]),
    ]
    sqnr_labels = ["fix18", "x86sim", "c32×16"]
    sqnr_colors = ["#C84B28", "#157F5B", "#1E4D8C"]

    fig = plt.figure(figsize=(TW / 100.0, TH / 100.0), dpi=200, facecolor="#FFFFFF")
    fig.suptitle("XCVE2302 AIE-ML · Vitis 2024.2 x86sim", color="#1E4D8C", fontsize=7.3, fontweight="bold", y=0.955)

    ax1 = fig.add_axes([0.06, 0.20, 0.40, 0.60], facecolor="#FAF9F6")
    ax2 = fig.add_axes([0.53, 0.20, 0.43, 0.60], facecolor="#FAF9F6")

    # Left: Power SQNR (dB) comparing fixed18 PL vs real Vitis 2024.2 x86sim vs C++17 emu
    x1 = np.arange(len(sqnr_vals))
    bars1 = ax1.bar(x1, sqnr_vals, width=0.58, color=sqnr_colors, alpha=0.92, edgecolor=sqnr_colors, lw=0.6, zorder=2)
    for bar, val, col in zip(bars1, sqnr_vals, sqnr_colors):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 3.5,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=5.1,
            fontweight="bold",
            color=col,
        )
    ax1.text(
        -0.46,
        132.0,
        f"ΔFP32 ≤ {x86_err:.4f} dB",
        fontsize=4.2,
        fontweight="bold",
        color="#0F5132",
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#ECFDF5", edgecolor="#157F5B", lw=0.55),
    )
    ax1.set_title("Power SQNR (dB)", fontsize=6.1, fontweight="bold", color="#161B22", pad=2.5)
    ax1.set_xlim(-0.55, 2.55)
    ax1.set_ylim(0, 150)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(sqnr_labels, fontsize=4.8, color="#364152")
    ax1.set_yticks([0, 50, 100, 150])
    ax1.set_yticklabels(["", "", "", ""])

    # Right: XCVE2302 8.5 MB MemTile ping-pong ceiling & RT margin (log scale)
    x2 = np.arange(len(grid_keys))
    bar_colors2 = ["#157F5B" if (f and m < 4.0) else ("#1E4D8C" if f else "#C84B28") for f, m in zip(fits_pp, mem_pp_mb)]
    ax2.axhspan(mem_limit_mb, 220.0, color="#C84B28", alpha=0.07, zorder=0)
    ax2.axhline(mem_limit_mb, color="#C84B28", ls="--", lw=0.95, zorder=3)
    bars2 = ax2.bar(x2, mem_pp_mb, width=0.52, color=bar_colors2, alpha=0.92, edgecolor=bar_colors2, lw=0.6, zorder=2)
    ax2.set_yscale("log")
    for bar, mb, rt, col in zip(bars2, mem_pp_mb, rt_margins, bar_colors2):
        mb_str = f"{mb:.2f}M" if mb < 1.0 else (f"{mb:.1f}M" if mb < 10.0 else f"{mb:.0f}M")
        y_mult = 1.42 if abs(mb - 8.0) < 1.0 else 1.24
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            mb * y_mult,
            f"{mb_str}\n{rt:.1f}×",
            ha="center",
            va="bottom",
            fontsize=4.7,
            fontweight="bold",
            color=col,
            linespacing=1.05,
        )
    ax2.text(
        -0.46,
        mem_limit_mb * 0.58,
        f"{mem_limit_mb:.1f} MB",
        fontsize=4.7,
        fontweight="bold",
        color="#991B1B",
        ha="left",
        va="center",
    )
    ax2.set_title("MemTile 8.5 MB & RT", fontsize=6.1, fontweight="bold", color="#161B22", pad=2.5)
    ax2.set_xlim(-0.55, 2.55)
    ax2.set_ylim(0.10, 210.0)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(grid_labels, fontsize=4.3, color="#364152")
    ax2.set_yticks([0.1, 1.0, 10.0, 100.0])
    ax2.set_yticklabels(["", "", "", ""])
    ax2.minorticks_off()

    for ax in (ax1, ax2):
        ax.set_axisbelow(True)
        ax.grid(True, axis="y", color="#E8E5DD", ls="--", lw=0.45, zorder=0)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", length=2, color="#C9C4B8", pad=2)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#C9C4B8")
            ax.spines[sp].set_linewidth(0.7)

    fig.savefig(THUMBS_DIR / "ve2302_aieml_cint32_fft.png", dpi=200, facecolor="#FFFFFF")
    plt.close(fig)


def main() -> None:
    # 1. Crop flagship panels from the 9 existing high-res PNGs + dedicated Master Summary thumb
    make_summary_thumb()
    crop_panel("cloverleaf_64probe_pinning.png", (0.04, 0.08, 0.48, 0.54), "cloverleaf64.png")
    crop_panel("ringdown_qfit_and_tuning.png", (0.50, 0.08, 0.99, 0.53), "ringdown.png")
    crop_panel("nav_grade_drg_hurdles_adev.png", (0.01, 0.08, 0.65, 0.96), "nav_hurdles.png")
    crop_panel("silicon_drg_paths.png",        (0.01, 0.08, 0.50, 0.53), "silicon_paths.png")
    crop_panel("electrode_allocation_trades.png", (0.01, 0.08, 0.50, 0.53), "electrode_pins.png")
    crop_panel("differential_electrode_pairs.png", (0.50, 0.08, 0.99, 0.53), "diff_pairs.png")
    crop_panel("adev_presets_comparison.png",  (0.02, 0.04, 0.98, 0.96), "adev_compare.png")
    crop_panel("hw_adev_30s_v2.png",           (0.02, 0.04, 0.98, 0.96), "fpga_v2.png")
    crop_panel("advanced_softening_duffing.png", (0.01, 0.49, 0.50, 0.97), "advanced_phys.png")
    crop_panel("zub1cg_board_annotated.png",   (0.14, 0.14, 0.86, 0.88), "fpga_run_flash.png")
    crop_panel("fpga_vivado_utilization_timing.png", (0.01, 0.10, 0.52, 0.98), "fpga_build_guide.png")

    # 2. Render crisp matching light-mode figures for the 5 pure interactive HTML studies
    make_cvg_crash_thumb()
    make_pi_vs_pid_thumb()
    make_quad_vacuum_thumb()
    make_bug02_rgmii_thumb()
    make_bug01_ddr_thumb()
    make_bug03_split_reg_tear_thumb()
    make_r5f_selfcal_gn_thumb()
    make_hil_imu_benchmark_thumb()
    make_radar_link_budget_thumb()
    make_rcs_modeling_estimation_thumb()
    make_radar_resolution_thumb()
    make_stage2_mti_vs_nomti_mdv_thumb()
    make_stage2_branch_a_torrance_thumb()
    make_ve2302_aieml_cint32_fft_thumb()

    # 3. Build a 5x3 contact sheet in /tmp to visually inspect all 15 thumbnails in one read!
    names = [
        "summary.png", "cvg_crash.png", "cloverleaf64.png", "ringdown.png", "pi_vs_pid.png",
        "quad_vacuum.png", "nav_hurdles.png", "silicon_paths.png", "electrode_pins.png", "diff_pairs.png",
        "adev_compare.png", "fpga_v2.png", "advanced_phys.png", "bug02_rgmii.png", "bug01_ddr.png",
    ]
    sheet = Image.new("RGB", (5 * TW + 6 * 8, 3 * TH + 4 * 8), (250, 249, 246))
    for i, nm in enumerate(names):
        im = Image.open(THUMBS_DIR / nm)
        r, c = divmod(i, 5)
        sheet.paste(im, (8 + c * (TW + 8), 8 + r * (TH + 8)))
    sheet.save("/tmp/thumbs_contact_sheet.png")
    print(f"Generated {len(names)} thumbnails in {THUMBS_DIR} + /tmp/thumbs_contact_sheet.png")


if __name__ == "__main__":
    main()
