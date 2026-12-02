#!/usr/bin/env python3
"""Generate high-clarity Observatory Light comparison plots and 280x180 study thumbnail
from the Cortex-R5F C HIL benchmark (`studies/r5f_selfcal_gn_bench.json`).

Outputs:
  - studies/r5f_selfcal_gn_comparison.png (6-panel full verification figure)
  - studies/thumbs/r5f_selfcal_gn.png     (280x180 light-mode study card thumb)
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
STUDIES_DIR = REPO_ROOT / "studies"
BENCH_JSON = STUDIES_DIR / "r5f_selfcal_gn_bench.json"
OUT_PNG = STUDIES_DIR / "r5f_selfcal_gn_comparison.png"
OUT_THUMB = STUDIES_DIR / "thumbs" / "r5f_selfcal_gn.png"

BG = "#FFFFFF"
CARD = "#FAF9F6"
GRID = "#E8E5DD"
BORDER = "#C9C4B8"
INK = "#161B22"
INK_SEC = "#364152"
MUTED = "#5C6778"
BLUE = "#1E4D8C"
VERMILION = "#C84B28"
GREEN = "#157F5B"
OCHRE = "#B45309"
PLUM = "#7A4B94"
RED = "#B91C1C"


def style_ax(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(CARD)
    ax.set_title(title, color=INK, fontsize=10.5, fontweight="bold", pad=7)
    ax.set_xlabel(xlabel, color=INK_SEC, fontsize=8.8)
    ax.set_ylabel(ylabel, color=INK_SEC, fontsize=8.8)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, ls="--", lw=0.7)
    for sp in ax.spines.values():
        sp.set_color(BORDER)


def make_full_figure(data: dict) -> None:
    s1 = data["scenario1_gn"]
    s2 = data["scenario2_thermal"]
    s3 = data["scenario3_tob"]
    s4 = data["scenario4_dynamics"]
    s5 = data["scenario5_adev"]

    fig, axes = plt.subplots(2, 3, figsize=(16.2, 9.2), dpi=150, facecolor=BG)
    fig.subplots_adjust(left=0.055, right=0.98, top=0.90, bottom=0.075, wspace=0.34, hspace=0.32)
    fig.suptitle(
        "Cortex-R5F Autonomous DRG Self-Calibration & Gauss-Newton Mode-Matching (C HIL Verification)",
        color=INK,
        fontsize=14,
        fontweight="bold",
        y=0.965,
    )

    # Panel A: Nonlinear GN vs LM vs Fixed-J Chord Convergence
    ax = axes[0, 0]
    style_ax(ax, "A. 4-Electrode GN Mode-Match (16-bit DAC)", "Iteration k", "Mode Split |f₁ − f₂| (Hz, Log)")
    ks = np.arange(len(s1["cmp_gn"]))
    ax.semilogy(ks, s1["cmp_gn"], "o-", color=GREEN, lw=2.3, ms=5, label="R5F Re-Probed GN (Hadamard Null)")
    ax.semilogy(ks, s1["cmp_lm"], "s-", color=BLUE, lw=1.9, ms=4.5, label="Damped LM (λ=0.15)")
    ax.semilogy(ks, s1["cmp_chord"], "^--", color=OCHRE, lw=1.8, ms=4.5, label="Fixed-J Chord (V² lag)")
    ax.axhline(0.002, color=MUTED, ls=":", lw=1.1, label="2 mHz Lock Target")
    ax.set_ylim(1e-4, 30)
    ax.legend(loc="upper right", fontsize=7.5, facecolor=BG, edgecolor=BORDER, labelcolor=INK)
    ax.text(
        0.03,
        0.07,
        f"Converged: {s1['n_iters']} iters ({s1['ticks_to_converge']} ms)\n"
        f"|Δf|: {s1['init_split_hz']:.2f} → {s1['final_split_hz']*1e3:.2f} mHz\n"
        f"κ(J) = {s1['cond_est']:.2f}",
        transform=ax.transAxes,
        fontsize=7.8,
        color="#0F5132",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ECFDF5", edgecolor=GREEN, alpha=0.95),
    )

    # Panel B: 290-320 K Thermal Ramp Bias & Autonomous GN Re-Trim
    ax = axes[0, 1]
    style_ax(ax, "B. 290↔320 K Ramp: Fix 2A/2B Tempco + GN", "Time (s)", "Thermal Bias Drift (°/hr)")
    t_s = np.array(s2["t_s"])
    ax.plot(t_s, s2["bias_uncomp_dph"], color=VERMILION, lw=1.9, label=f"Uncomp ({s2['dbdt_uncomp_dph_k']:.3f} dph/K)")
    ax.plot(t_s, s2["bias_comp_dph"], color=GREEN, lw=2.3, label=f"R5F Fix 2A+2B ({s2['dbdt_comp_dph_k']:.4f} dph/K)")
    ax.legend(loc="lower right", fontsize=7.6, facecolor=BG, edgecolor=BORDER, labelcolor=INK)
    ax2 = ax.twinx()
    ax2.plot(t_s, s2["temp_k"], color=BLUE, ls=":", lw=1.4, alpha=0.8)
    ax2.set_ylabel("Temp (K)", color=BLUE, fontsize=8.2)
    ax2.tick_params(axis="y", colors=BLUE, labelsize=7.5)
    ax2.set_ylim(285, 326)
    ax.text(
        0.03,
        0.80,
        f"300 K BT-Sweep k_F err: {s2['k_f_err_pct']:.2f}%\n"
        f"GN re-trims: {s2['gn_retrim_count']} (max |Δf|={s2['max_split_gn_hz']*1e3:.1f} mHz)",
        transform=ax.transAxes,
        fontsize=7.6,
        color=BLUE,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#EFF6FF", edgecolor=BLUE, alpha=0.95),
    )

    # Panel C: 5-Cycle Turn-On Bias (TOB) Repeatability (Fix 1A..1C)
    ax = axes[0, 2]
    style_ax(ax, "C. 5-Cycle Turn-On Bias (Fix 1A–1C)", "Configuration", "TOB 1σ STDEV (°/hr)")
    labels = ["Baseline\n(128.2°)", "Fix 1A\nCLQAdv", "Fix 1B\n131.1°", "Fix 1C\nAuto-Track"]
    vals = [s3["stdev_baseline_dph"], s3["stdev_fix1a_dph"], s3["stdev_fix1b_dph"], s3["stdev_fix1c_dph"]]
    colors = [VERMILION, OCHRE, BLUE, GREEN]
    bars = ax.bar(labels, vals, color=colors, edgecolor=BG, width=0.58)
    ax.axhline(0.16, color=GREEN, ls="--", lw=1.4, label="Target ≤ 0.16 dph")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.3f}", ha="center", va="bottom", color=INK, fontsize=8.2, fontweight="bold")
    ax.set_ylim(0, max(vals) * 1.22)
    ax.legend(loc="upper right", fontsize=7.8, facecolor=BG, edgecolor=BORDER, labelcolor=INK)

    # Panel D: 1000 deg/s^2 High-Dynamics Rate & Undershoot Fix
    ax = axes[1, 0]
    style_ax(ax, "D. 1000 °/s² Rate Ramp (Fix 3A+3B FFWD)", "Time (s)", "Angular Rate (°/s)")
    tr = np.array(s4["t_s"])
    ax.plot(tr, s4["om_true"], ":", color=MUTED, lw=1.5, label="True Rate (15→0 dps)")
    ax.plot(tr, s4["rate_base"], color=VERMILION, lw=1.8, label=f"Baseline (under={s4['base_undershoot_dps']:.2f} dps)")
    ax.plot(tr, s4["rate_fixed"], color=GREEN, lw=2.2, label=f"R5F Fix 3A–3C (under={s4['fixed_undershoot_dps']:.2f} dps)")
    ax.set_xlim(0.14, 0.34)
    ax.legend(loc="upper right", fontsize=7.4, facecolor=BG, edgecolor=BORDER, labelcolor=INK)

    # Panel E: 1000 deg/s^2 CLQCORR Spike & SelfCal-ON Bias Leak
    ax = axes[1, 1]
    style_ax(ax, "E. 1000 °/s² CLQCORR & SelfCal-ON Bias Leak", "Time (s)", "CLQCORR Transient")
    ax.plot(tr, s4["clq_base"], color=VERMILION, lw=1.8, label=f"Base CLQ (pk={s4['base_clq_peak']:.4f})")
    ax.plot(tr, s4["clq_fixed"], color=GREEN, lw=2.2, label=f"Frozen CLQ (pk={s4['fixed_clq_peak']:.4f})")
    ax.set_xlim(0.14, 0.34)
    ax.legend(loc="lower right", fontsize=7.4, facecolor=BG, edgecolor=BORDER, labelcolor=INK)
    ax2 = ax.twinx()
    ax2.plot(tr, s4["sc_bias_base"], color=OCHRE, ls="--", lw=1.6, label="Base SC Bias (dph)")
    ax2.plot(tr, s4["sc_bias_fixed"], color=PLUM, ls="-.", lw=1.8, label="Blanked SC Bias (dph)")
    ax2.set_ylabel("SelfCal Bias Est (dph)", color=OCHRE, fontsize=8.2)
    ax2.tick_params(axis="y", colors=OCHRE, labelsize=7.5)
    ax.text(
        0.03,
        0.81,
        f"CLQ spike: {s4['base_clq_peak']/max(s4['fixed_clq_peak'],1e-9):.1f}× smaller\n"
        f"SC bias leak: {s4['base_sc_bias_peak_dph']:.2f} → {s4['fixed_sc_bias_peak_dph']:.3f} dph",
        transform=ax.transAxes,
        fontsize=7.6,
        color="#92400E",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FEF3C7", edgecolor=OCHRE, alpha=0.95),
    )

    # Panel F: 120 s Before vs. After Overlapping ADEV Bathtub
    ax = axes[1, 2]
    style_ax(ax, "F. 120 s Simulated Before vs. After ADEV", "Averaging Time τ (s, Log)", "ADEV σ(τ) (°/hr, Log)")
    taus = np.array(s5["taus_s"])
    ax.loglog(taus, s5["adev_before_dph"], "o-", color=VERMILION, lw=2.0, ms=3.5, label=f"Before (BI={s5['bi_before_dph']:.3f} dph)")
    ax.loglog(taus, s5["adev_after_dph"], "s-", color=GREEN, lw=2.3, ms=3.5, label=f"R5F GN+SelfCal (BI={s5['bi_after_dph']:.3f} dph)")
    ax.legend(loc="lower left", fontsize=7.6, facecolor=BG, edgecolor=BORDER, labelcolor=INK)
    ax.text(
        0.46,
        0.74,
        f"τ=30 s: {s5['end_before_dph']:.3f} → {s5['end_after_dph']:.3f} dph\n"
        f"120 s drift: {s5['drift_p2p_before_dph']:.2f} → {s5['drift_p2p_after_dph']:.2f} dph",
        transform=ax.transAxes,
        fontsize=7.5,
        color="#0F5132",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#ECFDF5", edgecolor=GREEN, alpha=0.95),
    )

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved comparison figure -> {OUT_PNG}")


def make_thumbnail(data: dict) -> None:
    s1 = data["scenario1_gn"]
    s5 = data["scenario5_adev"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(2.8, 1.8), dpi=100, facecolor=BG)
    fig.subplots_adjust(left=0.10, right=0.97, top=0.81, bottom=0.14, wspace=0.26)
    fig.suptitle("R5F Autonomous GN + SelfCal", color=GREEN, fontsize=8.0, fontweight="bold", y=0.95)

    for ax in (ax1, ax2):
        ax.set_facecolor(CARD)
        for sp in ax.spines.values():
            sp.set_color(BORDER)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(True, color=GRID, ls="--", lw=0.5)

    ks = np.arange(len(s1["cmp_gn"]))
    ax1.semilogy(ks, s1["cmp_chord"], "--", color=OCHRE, lw=1.3)
    ax1.semilogy(ks, s1["cmp_gn"], "o-", color=GREEN, lw=1.9, ms=2.6)
    ax1.set_title("GN |Δf|→1 mHz", color=INK_SEC, fontsize=7.0, pad=3)
    ax1.set_ylim(1e-4, 30)

    taus = np.array(s5["taus_s"])
    ax2.loglog(taus, s5["adev_before_dph"], color=VERMILION, lw=1.6)
    ax2.loglog(taus, s5["adev_after_dph"], color=BLUE, lw=2.0)
    ax2.set_title("ADEV 8× Drop", color=INK_SEC, fontsize=7.0, pad=3)

    for ax in (ax1, ax2):
        ax.set_xticks([])
        ax.set_yticks([])
        ax.minorticks_off()

    fig.subplots_adjust(left=0.05, right=0.96, top=0.79, bottom=0.08, wspace=0.14)

    OUT_THUMB.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_THUMB, dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved 280x180 thumbnail -> {OUT_THUMB}")


def main() -> None:
    data = json.loads(BENCH_JSON.read_text())
    make_full_figure(data)
    make_thumbnail(data)


if __name__ == "__main__":
    main()
