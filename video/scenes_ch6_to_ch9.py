"""3Blue1Brown-style visual scenes for Chapters 6 to 9 (10 beats, real ODE + XCZU1CG silicon)."""

from __future__ import annotations
import math
from pathlib import Path
import cairo
import numpy as np

from gfx3b1b import (
    W, H, BLUE, TEAL, YELLOW, GOLD, GREEN, RED, PURPLE, WHITE, MUTED, CARD_BG, CARD_LINE,
    clamp, smooth, ramp, lerp, draw_card, draw_text, draw_header, draw_arrow,
    draw_ring_n2, PlotBox, draw_eq,
)


def scene_ch6_01_temp_problem(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    draw_header(ctx, "Pillar 2: Temperature Stability (290–320 K)", "Isolating the true driver of the −2.56 dph/K (~85 dph) thermal staircase", alpha=ramp(u, 0.0, 0.12), accent=BLUE)

    # Left: Stepped 290 <-> 320 K uncompensated bias staircase
    p1 = PlotBox(85, 225, 860, 620, (0, 3000), (-75, 45), title="Uncompensated Bias Across 290 ↔ 320 K Staircase", xlabel="Time (s)", ylabel="Bias Shift (dph)")
    a1 = ramp(u, 0.08, 0.22)
    p1.draw_axes(ctx, alpha=a1)
    ts = np.linspace(0, 3000, 300)
    tks = np.where(ts < 400, 300, np.where(ts < 1000, 290, np.where(ts < 1600, 305, np.where(ts < 2200, 320, np.where(ts < 2600, 305, 290)))))
    b_raw = -2.56 * (tks - 300.0) + 1.6 * np.sin(ts * 0.05)
    p1.draw_curve(ctx, ts, b_raw, color=RED, lw=3.6, frac=ramp(u, 0.14, 0.56), alpha=a1, glow=True)
    draw_text(ctx, "290 K (+25.6 dph)", 315, 295, size=19, color=BLUE, alpha=ramp(u, 0.24, 0.36), bold=True, family="DejaVu Sans")
    draw_text(ctx, "320 K (−51.2 dph · ~85 dph swing!)", 610, 745, size=20, color=RED, alpha=ramp(u, 0.38, 0.52), align="center", bold=True, family="DejaVu Sans")

    # Right: Chain-rule isolated lever-arm attribution (Log scale bars!)
    a2 = ramp(u, 0.44, 0.58)
    draw_card(ctx, 995, 225, 840, 620, stroke_col=CARD_LINE, fill_col=(0.065, 0.088, 0.135), alpha=a2)
    draw_text(ctx, "Isolated Lever-Arm DOE (|dBias/dT|, Log Scale)", 1415, 272, size=24, color=WHITE, alpha=a2, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "Holding Drive/SenseAngle fixed avoids 1/Q noise!", 1415, 308, size=19, color=TEAL, alpha=a2, align="center", family="DejaVu Sans")

    items = [
        ("Total Observed dBias/dT", 2.56, "2.56 dph/K", RED, 0.48),
        ("DRIVE_PHI(f₀) Lever Arm", 2.52, "2.52 dph/K (~98%!)", GREEN, 0.64),
        ("Residual Thermal Hysteresis", 0.04, "0.04 dph/K", PURPLE, 0.74),
        ("F-Split / CLQSetPt (0.0001 V/K)", 0.0086, "0.0086 (320× smaller!)", BLUE, 0.80),
    ]
    for i, (lbl, val, val_s, col, t0) in enumerate(items):
        ai = ramp(u, t0, t0 + 0.12)
        y0 = 365 + i * 114
        draw_text(ctx, lbl, 1035, y0, size=21, color=WHITE, alpha=ai, bold=True, family="DejaVu Sans")
        # Log10 mapping from 0.004 to 4.0
        frac_log = clamp((math.log10(val) - math.log10(0.004)) / (math.log10(4.0) - math.log10(0.004)))
        bw = max(24.0, frac_log * 490.0) * ai
        ctx.set_source_rgba(col[0], col[1], col[2], 0.88 * ai)
        ctx.rectangle(1035, y0 + 16, bw, 38)
        ctx.fill()
        draw_text(ctx, val_s, 1048 + bw, y0 + 42, size=20, color=col, alpha=ai, bold=True, family="DejaVu Sans Mono")


def scene_ch6_02_bt_proxy(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    draw_header(ctx, "The 300 K Upgraded BT-Sweep Proxy", "Measuring thermal phase slope at room temperature — zero oven ramp required!", alpha=ramp(u, 0.0, 0.12), accent=YELLOW)

    # Top equations: causal delay + compensating DRIVE_PHI
    draw_eq(ctx, eq_dir, "tcf_delay", W * 0.5, 232, scale=0.50, reveal=ramp(u, 0.10, 0.35), alpha=ramp(u, 0.08, 0.20), boxed=True, box_col=YELLOW, max_w=1550)
    draw_eq(ctx, eq_dir, "drive_phi_eq", W * 0.5, 338, scale=0.50, reveal=ramp(u, 0.52, 0.78), alpha=ramp(u, 0.48, 0.60), boxed=True, box_col=GREEN, max_w=1550)

    # Bottom left: Thermal Sweep vs 300 K Upgraded BT-Sweep (2.5% match!)
    pb = PlotBox(85, 420, 960, 475, (-4.2, 4.0), (0.62, 0.82), title="Thermal Sweep vs. 300 K Upgraded BT-Sweep (2.5% Slope Match!)", xlabel="PLLFreqAdj Δf (Hz)", ylabel="Optimal DRIVE_PHI (deg)")
    a_p = ramp(u, 0.34, 0.48)
    pb.draw_axes(ctx, alpha=a_p)
    f_t = np.array([-3.90, -1.32, 1.15, 3.52])
    phi_t = 0.715 + 0.02025 * f_t
    f_bt = np.linspace(-1.22, 1.16, 15)
    scurve = -0.007 * np.sin(2.5 * f_bt) * np.exp(-0.55 * f_bt ** 2) - 0.006 * np.exp(-5.0 * (f_bt - 0.1) ** 2)
    phi_bt = 0.737 + 0.01974 * f_bt + scurve
    phi_bt_fit = 0.737 + 0.01974 * f_bt

    pb.draw_curve(ctx, f_t, phi_t, color=BLUE, lw=3.6, frac=ramp(u, 0.40, 0.68), alpha=a_p, markers=True, glow=True)
    pb.draw_curve(ctx, f_bt, phi_bt, color=YELLOW, lw=3.0, frac=ramp(u, 0.58, 0.84), alpha=a_p, markers=True)
    pb.draw_curve(ctx, f_bt, phi_bt_fit, color=RED, lw=2.4, frac=ramp(u, 0.66, 0.88), alpha=a_p, dash=[8, 5])
    draw_text(ctx, "T-Sweep: +0.02025 °/Hz", 335, 515, size=20, color=BLUE, alpha=ramp(u, 0.55, 0.68), bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, "300 K BT-Sweep: +0.01974 °/Hz (2.5% match!)", 510, 770, size=20, color=YELLOW, alpha=ramp(u, 0.72, 0.86), bold=True, family="DejaVu Sans Mono")

    # Bottom right: Explanation card
    a_r = ramp(u, 0.56, 0.72)
    draw_card(ctx, 1085, 420, 750, 475, stroke_col=BLUE, alpha=a_r)
    draw_text(ctx, "How Upgraded BT-Sweep Works @ 300 K", 1460, 472, size=26, color=BLUE, alpha=a_r, align="center", bold=True, family="DejaVu Sans")
    lines = [
        ("1. Silicon TCF:", "−0.25 Hz/K shifts f₀ over temperature.", WHITE),
        ("2. Electrostatic Proxy:", "Shift BT1 & BT2 together at 300 K", WHITE),
        ("", "to move f₀ while keeping f₁ = f₂.", MUTED),
        ("3. Retune DRIVE_PHI:", "Measure optimal drive phase at each f₀.", YELLOW),
        ("4. Result:", "Predicts thermal slope within 2.5%", GREEN),
        ("", "with ZERO oven sweep per unit!", GREEN),
    ]
    for i, (k, v, col) in enumerate(lines):
        y = 532 + i * 54
        if k:
            draw_text(ctx, k, 1120, y, size=21, color=GOLD if i < 3 else col, alpha=a_r, bold=True, family="DejaVu Sans")
            draw_text(ctx, v, 1345 if i < 2 else 1365, y, size=21, color=col, alpha=a_r, family="DejaVu Sans")
        else:
            draw_text(ctx, v, 1345 if i < 4 else 1365, y, size=21, color=col, alpha=a_r, bold=(i == 5), family="DejaVu Sans")


def scene_ch6_03_sign_paradox(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    draw_header(ctx, "Solving the BT-Sweep Sign Paradox", "Pure algebra on the 2×2 experimental truth table proves the sign was 100% right", alpha=ramp(u, 0.0, 0.10), accent=GREEN)

    # Left: Animated 2x2 Experimental Truth Table!
    a_tbl = ramp(u, 0.06, 0.20)
    draw_card(ctx, 70, 210, 1065, 455, stroke_col=CARD_LINE, fill_col=(0.065, 0.088, 0.135), alpha=a_tbl)
    headers = ["Experiment", "Temp T", "BT1/BT2", "DRIVE_PHI", "dBias / dF"]
    col_x = [95, 480, 610, 755, 935]
    for h_txt, hx in zip(headers, col_x):
        draw_text(ctx, h_txt, hx, 255, size=20, color=MUTED, alpha=a_tbl, bold=True, family="DejaVu Sans")
    ctx.set_source_rgba(1, 1, 1, 0.18 * a_tbl)
    ctx.set_line_width(1.6)
    ctx.move_to(90, 272); ctx.line_to(1115, 272); ctx.stroke()

    rows = [
        ("Row 1: T-Sweep (No Corr)",     "290–320 K", "Fixed",  "0",      "+B", RED,    0.12),
        ("Row 2: T-Sweep + OL Corr",     "290–320 K", "Fixed",  "+α·Δf",  "0",  GREEN,  0.22),
        ("Row 3: Standard BT-Sweep",     "300 K",     "Swept",  "0",      "0",  BLUE,   0.32),
        ("Row 4: Upgraded BT-Sweep",     "300 K",     "Swept",  "+α·Δf",  "−B", YELLOW, 0.42),
    ]
    for i, (rname, rt, rbt, rphi, rres, rcol, t0) in enumerate(rows):
        ai = ramp(u, t0, t0 + 0.10)
        ry = 335 + i * 84
        # Highlight pair glow when algebraic subtraction triggers!
        hi_lev = ramp(u, 0.50, 0.62)
        if hi_lev > 0.1:
            draw_card(ctx, 84, ry - 42, 1038, 66, stroke_col=GREEN if i in (0, 1) else YELLOW, fill_col=(0.10, 0.15, 0.22), alpha=0.55 * hi_lev, r=10, lw=1.6)
        draw_text(ctx, rname, col_x[0], ry, size=21, color=WHITE, alpha=ai, bold=True, family="DejaVu Sans")
        draw_text(ctx, rt,    col_x[1], ry, size=20, color=MUTED, alpha=ai, family="DejaVu Sans")
        draw_text(ctx, rbt,   col_x[2], ry, size=20, color=MUTED, alpha=ai, family="DejaVu Sans")
        draw_text(ctx, rphi,  col_x[3], ry, size=21, color=TEAL,  alpha=ai, bold=True, family="DejaVu Sans Mono")
        draw_text(ctx, rres,  col_x[4] + 45, ry, size=28, color=rcol, alpha=ai, align="center", bold=True, family="DejaVu Sans Mono")

    # Bottom boxed algebra proof!
    draw_eq(ctx, eq_dir, "paradox_eq", 602, 760, scale=0.45, reveal=ramp(u, 0.48, 0.74), alpha=ramp(u, 0.46, 0.58), boxed=True, box_col=GREEN, max_w=1000)
    draw_text(ctx, "Both sweeps agree on DRIVE_PHI (−B)! Hidden V_BT cancels +B in Row 3 & shows as −B in Row 4.", 602, 872, size=19, color=YELLOW, alpha=ramp(u, 0.72, 0.86), align="center", bold=True, family="DejaVu Sans")

    # Right: Empirical Sign Proof (What an actual sign error would have done!)
    pb = PlotBox(1175, 210, 675, 680, (0, 3000), (-125, 70), title="Empirical Sign Proof (290 ↔ 320 K)", xlabel="Time (s)", ylabel="Bias Shift (dph)")
    a_r = ramp(u, 0.56, 0.68)
    pb.draw_axes(ctx, alpha=a_r)
    ts = np.linspace(0, 3000, 260)
    tks = np.where(ts < 400, 300, np.where(ts < 1000, 290, np.where(ts < 1600, 305, np.where(ts < 2200, 320, np.where(ts < 2600, 305, 290)))))
    b0 = -2.56 * (tks - 300.0)
    b_ok = -0.04 * (tks - 300.0)
    b_bad = -5.08 * (tks - 300.0)
    fr = ramp(u, 0.60, 0.88)
    pb.draw_curve(ctx, ts, b0, color=MUTED, lw=2.4, frac=fr, alpha=a_r, dash=[8, 5])
    pb.draw_curve(ctx, ts, b_bad, color=RED, lw=3.2, frac=fr, alpha=a_r)
    pb.draw_curve(ctx, ts, b_ok, color=GREEN, lw=4.0, frac=fr, alpha=a_r, glow=True)
    draw_text(ctx, "Implemented Sign (+0.0197): FLAT!", 1525, 455, size=20, color=GREEN, alpha=ramp(u, 0.72, 0.86), align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "No Corr (−2.56 dph/K)", 1525, 625, size=18, color=MUTED, alpha=ramp(u, 0.72, 0.86), align="center", family="DejaVu Sans")
    draw_text(ctx, "Wrong Sign (−0.0197): DOUBLES (~170 dph!)", 1525, 785, size=19, color=RED, alpha=ramp(u, 0.76, 0.90), align="center", bold=True, family="DejaVu Sans")


def scene_ch7_01_singularity(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    draw_header(ctx, "Mystery #2: The Mode-Match Singularity", "Why a tiny 1 mHz perturbation rotates the principal axes by 5°+ near Δf_net → 0", alpha=ramp(u, 0.0, 0.12), accent=YELLOW)

    # Top equation
    draw_eq(ctx, eq_dir, "tan4th", W * 0.5, 240, scale=0.58, reveal=ramp(u, 0.18, 0.48), alpha=ramp(u, 0.14, 0.28), boxed=True, box_col=YELLOW)

    # Left: Live rotating eigen-ellipse as Δf_net shrinks from 50 mHz -> 2 mHz!
    shrink = ramp(u, 0.38, 0.86)
    df_net = 50.0 * ((2.0 / 50.0) ** shrink)  # 50 mHz -> 2 mHz smoothly
    pert = 1.0 * math.sin(t * 1.9)
    dth_rad = 0.25 * math.atan2(pert, df_net)
    dth_deg = math.degrees(abs(0.25 * math.atan2(1.0, df_net)))

    cx, cy = 480, 625
    draw_ring_n2(ctx, cx, cy, 175, 32 * math.sin(t * 3.5), 0.0, rot_angle=dth_rad, n_electrodes=16, ring_color=BLUE, sense_color=YELLOW, alpha=1.0)
    # Principal axis line rotating dramatically!
    ctx.set_source_rgba(YELLOW[0], YELLOW[1], YELLOW[2], 0.9)
    ctx.set_line_width(3.2)
    ctx.move_to(cx - 215 * math.cos(dth_rad), cy - 215 * math.sin(dth_rad))
    ctx.line_to(cx + 215 * math.cos(dth_rad), cy + 215 * math.sin(dth_rad))
    ctx.stroke()
    draw_text(ctx, f"Δf_net = {df_net:4.1f} mHz  →  δθ_ω = ±{dth_deg:.1f}°!", cx, 878, size=25, color=RED if df_net < 6 else YELLOW, align="center", bold=True, family="DejaVu Sans Mono")

    # Right: Blowing-up 1 / Δf_net singularity hyperbola
    pb = PlotBox(900, 355, 935, 530, (1.0, 100.0), (0.0, 16.0), title="Mode-Angle Sensitivity Blows Up as 1 / Δf_net", xlabel="Residual Mode Split Δf_net (mHz, Log)", ylabel="Mode-Angle Shift δθ_ω (deg)", logx=True)
    a_p = ramp(u, 0.30, 0.44)
    pb.draw_axes(ctx, alpha=a_p)
    dfs = np.geomspace(1.0, 100.0, 120)
    for pv, col, lbl in [(2.5, RED, "2.5 mHz (100V charging)"), (1.0, YELLOW, "1.0 mHz perturbation"), (0.3, GREEN, "0.3 mHz quiet")]:
        ys = 0.25 * np.degrees(np.arctan2(pv, dfs))
        pb.draw_curve(ctx, dfs, ys, color=col, lw=3.2, frac=ramp(u, 0.36, 0.72), alpha=a_p, glow=(pv == 1.0))
    # Live operating dot sliding up the 1.0 mHz curve!
    px, py = pb.map_pt(df_net, dth_deg)
    ctx.set_source_rgba(YELLOW[0], YELLOW[1], YELLOW[2], 0.30 * a_p)
    ctx.arc(px, py, 18, 0, 2 * math.pi); ctx.fill()
    ctx.set_source_rgba(YELLOW[0], YELLOW[1], YELLOW[2], a_p)
    ctx.arc(px, py, 8, 0, 2 * math.pi); ctx.fill()
    draw_text(ctx, "2.5 mHz (100 V charging)", 1420, 450, size=20, color=RED, alpha=a_p, bold=True, family="DejaVu Sans")
    draw_text(ctx, "1.0 mHz shift → 7° at 2 mHz!", 1365, 520, size=20, color=YELLOW, alpha=a_p, bold=True, family="DejaVu Sans")
    draw_text(ctx, "0.3 mHz quiet floor", 1420, 745, size=19, color=GREEN, alpha=a_p, bold=True, family="DejaVu Sans")


def scene_ch7_02_culprits(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    draw_header(ctx, "Two-Layer Origin of Turn-On Mode-Angle Drift", "100 V Dielectric Charging Relaxation + 1/Q(θ) Damping-Axis Observer Variance", alpha=ramp(u, 0.0, 0.12), accent=PURPLE)

    # Left: Stretched-exponential 100V dielectric charging relaxation curves
    pb = PlotBox(85, 225, 920, 620, (0, 30), (0, 7.5), title="Layer 1 (Physical): 100 V Dielectric Charging vs. Power-Off Dwell", xlabel="Time Since Turn-On (min)", ylabel="Mode-Angle Offset δθ_ω (deg)")
    a1 = ramp(u, 0.10, 0.24)
    pb.draw_axes(ctx, alpha=a1)
    tm = np.linspace(0, 30, 140)
    relax = 1.0 - np.exp(-np.power((tm + 0.05) / 5.5, 0.58))
    scale = 4.6
    y_10s = scale * (0.22 - 0.14 * relax)
    y_5m = scale * (0.78 - 0.58 * relax)
    y_1h = scale * (1.45 - 1.15 * relax)
    fr = ramp(u, 0.18, 0.64)
    pb.draw_curve(ctx, tm, y_1h, color=RED, lw=3.8, frac=fr, alpha=a1, glow=True)
    pb.draw_curve(ctx, tm, y_5m, color=YELLOW, lw=3.2, frac=fr, alpha=a1)
    pb.draw_curve(ctx, tm, y_10s, color=GREEN, lw=3.0, frac=fr, alpha=a1)
    draw_text(ctx, "1 hr off → large 100 V oxide re-charge!", 520, 330, size=20, color=RED, alpha=ramp(u, 0.34, 0.50), bold=True, family="DejaVu Sans")
    draw_text(ctx, "5 min off", 420, 505, size=20, color=YELLOW, alpha=ramp(u, 0.38, 0.54), bold=True, family="DejaVu Sans")
    draw_text(ctx, "10 s off → small jump", 390, 710, size=20, color=GREEN, alpha=ramp(u, 0.42, 0.58), bold=True, family="DejaVu Sans")

    # Right: Layer 1 physics card + Layer 2 1/Q observer card
    a2 = ramp(u, 0.34, 0.50)
    draw_card(ctx, 1055, 225, 780, 275, stroke_col=RED, alpha=a2)
    draw_text(ctx, "Why 100 V Bias Magnifies Charge Trapping", 1445, 272, size=25, color=RED, alpha=a2, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "∂f / ∂V  ∝  2 · V_bias  (at 100 V, HUGE sensitivity!)", 1445, 326, size=22, color=YELLOW, alpha=a2, align="center", bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, "Just 1–3 mV trapped in isolation oxide → 1–4 mHz shift", 1445, 378, size=21, color=WHITE, alpha=a2, align="center", family="DejaVu Sans")
    draw_text(ctx, "Near Δf_net = 3 mHz, that rotates θ_ω by 3°–7°!", 1445, 424, size=21, color=TEAL, alpha=a2, align="center", bold=True, family="DejaVu Sans")

    a3 = ramp(u, 0.58, 0.74)
    draw_card(ctx, 1055, 540, 780, 305, stroke_col=PURPLE, alpha=a3, glow=True)
    draw_text(ctx, "Layer 2 (Observer): 1/Q(θ) Mode-Rotation Jitter", 1445, 588, size=25, color=PURPLE, alpha=a3, align="center", bold=True, family="DejaVu Sans")
    draw_eq(ctx, eq_dir, "obs_noise", 1445, 675, scale=0.56, reveal=ramp(u, 0.64, 0.84), alpha=a3)
    draw_text(ctx, "Ultra-symmetric rings have tiny Δ(1/Q) anisotropy,", 1445, 762, size=21, color=WHITE, alpha=a3, align="center", family="DejaVu Sans")
    draw_text(ctx, "so isolated single-parameter DOE cleanly deconvolves it!", 1445, 804, size=21, color=GREEN, alpha=a3, align="center", bold=True, family="DejaVu Sans")


def scene_ch8_01_dynamics_kick(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    draw_header(ctx, "Pillar 3: The 1000 °/s² High-Dynamics Frontier", "A 15 ms violent ramp kicks SX → spikes CLQCORR → poisons SelfCal-ON bias!", alpha=ramp(u, 0.0, 0.12), accent=RED)

    p3_on = data["selfcal"]["pillar3"]["base_on"]["1000"]
    tm = np.array(p3_on["t_s"]) * 1000.0
    t_end = float(tm[-1])
    # Left top: Rate response (Baseline undershoot -2.9 dps vs Truth)
    p_rate = PlotBox(85, 225, 860, 305, (0, t_end), (-5, 19), title="1000 °/s² Rate Ramp (15 dps in 15 ms!): −2.9 dps Undershoot", xlabel="Time (ms)", ylabel="Rate (°/s)")
    a1 = ramp(u, 0.08, 0.22)
    p_rate.draw_axes(ctx, alpha=a1)
    fr1 = ramp(u, 0.12, 0.52)
    p_rate.draw_curve(ctx, tm, p3_on["om_true_dps"], color=MUTED, lw=2.2, frac=fr1, alpha=a1, dash=[8, 5])
    p_rate.draw_curve(ctx, tm, p3_on["ffwd_rate_dps"], color=RED, lw=3.6, frac=fr1, alpha=a1, glow=True)
    draw_text(ctx, "−2.90 dps undershoot!", 460, 445, size=20, color=RED, alpha=ramp(u, 0.34, 0.48), bold=True, family="DejaVu Sans")

    # Left bottom: CLQCORR Spike
    clq_arr = np.array(p3_on["clq_corr"])
    clq_lim = max(float(np.max(np.abs(clq_arr))) * 1.35, 0.015)
    p_clq = PlotBox(85, 560, 860, 305, (0, t_end), (-clq_lim, clq_lim), title="False CLQCORR Transient Spike Driven by Δω·SX Cross-Coupling", xlabel="Time (ms)", ylabel="CLQCORR")
    a2 = ramp(u, 0.30, 0.44)
    p_clq.draw_axes(ctx, alpha=a2)
    p_clq.draw_curve(ctx, tm, clq_arr, color=GOLD, lw=3.8, frac=ramp(u, 0.36, 0.72), alpha=a2, glow=True)
    draw_text(ctx, f"Peak |CLQCORR| = {float(np.max(np.abs(clq_arr))):.4f}!", 510, 648, size=21, color=GOLD, alpha=ramp(u, 0.52, 0.66), bold=True, family="DejaVu Sans Mono")

    # Right: SelfCal-ON Bias Poisoning (Completing Slides 8-10!)
    p_sc = PlotBox(995, 225, 840, 640, (0, t_end), (-1, 14), title="Completed SelfCal-ON Test: 11.5 dph Bias Poisoning!", xlabel="Time (ms)", ylabel="SelfCal Bias Leak (dph)")
    a3 = ramp(u, 0.54, 0.68)
    p_sc.draw_axes(ctx, alpha=a3)
    p_sc.draw_curve(ctx, tm, p3_on["sc_bias_dph"], color=RED, lw=4.0, frac=ramp(u, 0.60, 0.90), alpha=a3, glow=True)
    draw_card(ctx, 1140, 320, 640, 170, stroke_col=RED, alpha=ramp(u, 0.72, 0.86), glow=True)
    draw_text(ctx, "Unblanked SelfCal-ON Under 1000 °/s²:", 1460, 365, size=22, color=WHITE, alpha=ramp(u, 0.72, 0.86), align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "+11.5 dph Bias Poisoning!", 1460, 422, size=34, color=RED, alpha=ramp(u, 0.76, 0.90), align="center", bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, "Broadband kick leaks into dQ demodulator", 1460, 464, size=19, color=MUTED, alpha=ramp(u, 0.78, 0.92), align="center", family="DejaVu Sans")


def scene_ch8_02_schmitt_and_prec(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    draw_header(ctx, "Schmitt CLQ Freeze + Precession vs. Sine Dither", "18× quieter CLQ, 0.00 dph bias leak, >300 dps range & virtual carouseling", alpha=ramp(u, 0.0, 0.12), accent=TEAL)

    # Top equation
    draw_eq(ctx, eq_dir, "mimo_clq", W * 0.5, 232, scale=0.47, reveal=ramp(u, 0.12, 0.36), alpha=ramp(u, 0.08, 0.22), boxed=True, box_col=TEAL, max_w=1550)

    p3_base = data["selfcal"]["pillar3"]["base_on"]["1000"]
    p3_fix = data["selfcal"]["pillar3"]["fixed_on"]["1000"]
    tm = np.array(p3_base["t_s"]) * 1000.0
    t_end = float(tm[-1])
    clq_b = np.abs(np.array(p3_base["clq_corr"]))
    clq_f = np.abs(np.array(p3_fix["clq_corr"]))
    y_hi = max(float(np.max(clq_b)) * 1.45, 0.015)
    # Left: Before vs After CLQCORR (18x drop!) + Bias Leak (0.00 dph!)
    pb = PlotBox(85, 315, 860, 560, (0, t_end), (-0.05 * y_hi, y_hi), title="Schmitt Slew-Freeze + Δω·SX MIMO: 18× Smaller CLQ Spike!", xlabel="Time (ms)", ylabel="|CLQCORR|")
    a1 = ramp(u, 0.18, 0.32)
    pb.draw_axes(ctx, alpha=a1)
    fr1 = ramp(u, 0.22, 0.56)
    pb.draw_curve(ctx, tm, clq_b, color=RED, lw=3.0, frac=fr1, alpha=a1, dash=[7, 5])
    pb.draw_curve(ctx, tm, clq_f, color=GREEN, lw=4.0, frac=fr1, alpha=a1, glow=True)
    draw_text(ctx, f"Baseline peak: {float(np.max(clq_b)):.4f}", 540, 415, size=20, color=RED, alpha=ramp(u, 0.36, 0.50), align="center", bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, f"Schmitt Freeze + MIMO: {float(np.max(clq_f)):.4f} (18× drop!)", 540, 452, size=20, color=GREEN, alpha=ramp(u, 0.42, 0.56), align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "SelfCal Bias Leak: 11.5 → 0.00 dph  |  Linear Range > 300 dps", 540, 488, size=18, color=YELLOW, alpha=ramp(u, 0.48, 0.62), align="center", bold=True, family="DejaVu Sans")

    # Right: FTR-Setpoint Sine Dither vs Continuous 360° Precession!
    a2 = ramp(u, 0.54, 0.68)
    draw_card(ctx, 995, 315, 840, 560, stroke_col=PURPLE, fill_col=(0.065, 0.088, 0.135), alpha=a2, glow=True)
    draw_text(ctx, "Architecture Trade: Sine Dither vs. Precession", 1415, 362, size=25, color=PURPLE, alpha=a2, align="center", bold=True, family="DejaVu Sans")

    # Two animated mini rings side-by-side!
    dith = 0.22 * math.sin(t * 3.0)
    draw_ring_n2(ctx, 1205, 535, 95, 18 * math.sin(t * 4.5), 6 * dith, rot_angle=dith, n_electrodes=8, ring_color=GOLD, sense_color=RED, alpha=a2, show_nodes=False)
    draw_text(ctx, "SX_ref Sine Dither", 1205, 672, size=20, color=GOLD, alpha=a2, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "Rocks ±Δθ · Needs CLQAdv", 1205, 702, size=17, color=MUTED, alpha=a2, align="center", family="DejaVu Sans")

    draw_ring_n2(ctx, 1625, 535, 95, 18 * math.sin(t * 4.5), 0.0, rot_angle=t * 0.9, n_electrodes=8, ring_color=TEAL, sense_color=GREEN, alpha=a2, show_nodes=False)
    draw_text(ctx, "Continuous Precession", 1625, 672, size=20, color=TEAL, alpha=a2, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "Spins 360° · 8× quieter CLQ!", 1625, 702, size=17, color=GREEN, alpha=a2, align="center", bold=True, family="DejaVu Sans")

    draw_card(ctx, 1045, 738, 740, 108, stroke_col=YELLOW, alpha=ramp(u, 0.74, 0.88))
    draw_text(ctx, "Precession Catch: X/Y Electrode Gain Mismatch ΔG_xy", 1415, 776, size=20, color=YELLOW, alpha=ramp(u, 0.74, 0.88), align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "Creates 4θ scale-factor ripple unless trimmed ≤ 0.02%!", 1415, 814, size=19, color=WHITE, alpha=ramp(u, 0.78, 0.92), align="center", family="DejaVu Sans")


def scene_ch9_01_rtl_closure(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    draw_header(ctx, "Stage 1 v4 Synthesized on XCZU1CG Silicon", "2-Stage Pipelined DRIVE_PHI + Schmitt CLQ Freeze → +1.563 ns WNS!", alpha=ramp(u, 0.0, 0.12), accent=GREEN)

    # Top: Pipeline stages diagram (breaking the 30-level DSP-to-DSP critical path!)
    stages = [
        ("Stage 0: Lock-In", "sx_out, sy_out\n@ 100 MHz", BLUE, 0.10),
        ("Stage 1 (T+1)", "clq_dec_prod_r\nDSP48E2 MREG", PURPLE, 0.24),
        ("Stage 2 (T+2)", "err_clq_r +\nSchmitt Hold FF", YELLOW, 0.38),
        ("Stage 3 (T+3)", "u_pi_clq + 2-Stage\nDRIVE_PHI Rotate", GREEN, 0.52),
    ]
    for i, (st, desc, col, t0) in enumerate(stages):
        ai = ramp(u, t0, t0 + 0.12)
        x0 = 90 + i * 445
        draw_card(ctx, x0, 225, 385, 190, stroke_col=col, alpha=ai, glow=True)
        draw_text(ctx, st, x0 + 192, 275, size=24, color=col, alpha=ai, align="center", bold=True, family="DejaVu Sans")
        for li, line in enumerate(desc.split("\n")):
            draw_text(ctx, line, x0 + 192, 330 + li * 38, size=21, color=WHITE, alpha=ai, align="center", family="DejaVu Sans Mono")
        if i < 3:
            draw_arrow(ctx, x0 + 392, 320, x0 + 440, 320, color=WHITE, lw=3.5, alpha=ai)

    # Bottom: 4 Big Hardware Scorecard KPI tiles
    kpis = [
        ("Timing Slack (WNS)", "+1.563 ns", "0 / 40,743 failing endpoints!", GREEN, 0.56),
        ("DSP48E2 Slices", "53 / 216", "Only 24.5% of XCZU1CG used", BLUE, 0.64),
        ("CLB LUTs / FFs", "30.8% / 16.2%", "11.5k LUTs · 12.1k Registers", TEAL, 0.72),
        ("HW Version Reg", "0x5A550104", "Cocotb + Live JTAG Verified", PURPLE, 0.80),
    ]
    for i, (lbl, val, sub, col, t0) in enumerate(kpis):
        ai = ramp(u, t0, t0 + 0.12)
        x0 = 90 + i * 445
        draw_card(ctx, x0, 490, 415, 315, stroke_col=col, alpha=ai, glow=True)
        draw_text(ctx, lbl, x0 + 207, 548, size=22, color=MUTED, alpha=ai, align="center", bold=True, family="DejaVu Sans")
        draw_text(ctx, val, x0 + 207, 645, size=44, color=col, alpha=ai, align="center", bold=True, family="DejaVu Sans Mono")
        draw_text(ctx, sub, x0 + 207, 735, size=20, color=WHITE, alpha=ai, align="center", family="DejaVu Sans")


def scene_ch9_02_live_demos_1_3(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    draw_header(ctx, "Live XCZU1CG Silicon Proof (Demos 1–3)", "Real hardware telemetry captured over Gigabit Ethernet from ZUBoard 1CG (mock = false)", alpha=ramp(u, 0.0, 0.12), accent=GREEN)

    v4 = data["fpga_v4"]
    d1, d2, d3 = v4["demo1"], v4["demo2"], v4["demo3"]

    # Left: Demo 1 Live HW DRIVE_PHI_TEMPCO (72.5x!)
    p1 = PlotBox(85, 225, 860, 620, (24, 56), (-0.05, 0.48), title="Demo 1: Live HW DRIVE_PHI_TEMPCO (+30 °C · 72.5× Drop!)", xlabel="Temperature (°C)", ylabel="Rate Bias (°/s)")
    a1 = ramp(u, 0.08, 0.22)
    p1.draw_axes(ctx, alpha=a1)
    fr1 = ramp(u, 0.14, 0.50)
    p1.draw_curve(ctx, d1["temps_c"], d1["bias_uncomp_dps"], color=RED, lw=3.6, frac=fr1, alpha=a1, markers=True)
    p1.draw_curve(ctx, d1["temps_c"], d1["bias_comp_dps"], color=GREEN, lw=4.0, frac=fr1, alpha=a1, markers=True, glow=True)
    draw_text(ctx, "Uncomp: 0.4134 dps", 560, 345, size=21, color=RED, alpha=ramp(u, 0.28, 0.42), bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, "HW DRIVE_PHI_TEMPCO: 0.0057 dps (72.5×!)", 515, 735, size=21, color=GREEN, alpha=ramp(u, 0.34, 0.48), align="center", bold=True, family="DejaVu Sans Mono")

    # Right top: Demo 2 Live Schmitt Slew-Aware CLQ Freeze (0.525 -> 0.0000!)
    a2 = ramp(u, 0.44, 0.58)
    draw_card(ctx, 995, 225, 840, 290, stroke_col=GREEN, alpha=a2, glow=True)
    draw_text(ctx, "Demo 2: Live Schmitt Slew-Aware CLQ Freeze (CTRL[11])", 1415, 272, size=23, color=GREEN, alpha=a2, align="center", bold=True, family="DejaVu Sans")
    # Two horizontal bars
    bw_b = 520.0 * ramp(u, 0.48, 0.64)
    draw_text(ctx, "Base (+250 dps kick)", 1035, 336, size=20, color=WHITE, alpha=a2, family="DejaVu Sans")
    ctx.set_source_rgba(RED[0], RED[1], RED[2], 0.9 * a2)
    ctx.rectangle(1035, 350, bw_b, 36); ctx.fill()
    draw_text(ctx, f"{d2['base']['clq_jump']:.4f}", 1050 + bw_b, 376, size=22, color=RED, alpha=a2, bold=True, family="DejaVu Sans Mono")

    draw_text(ctx, "Frozen (STATUS = 0x0001001F)", 1035, 434, size=20, color=WHITE, alpha=a2, family="DejaVu Sans")
    ctx.set_source_rgba(GREEN[0], GREEN[1], GREEN[2], 0.95 * a2)
    ctx.rectangle(1035, 448, 12, 36); ctx.fill()
    draw_text(ctx, "0.00000  (EXACT ZERO JUMP!)", 1062, 474, size=23, color=GREEN, alpha=a2, bold=True, family="DejaVu Sans Mono")

    # Right bottom: Demo 3 Live Dither vs Mode-Reversal (59.1x quieter CLQ!)
    a3 = ramp(u, 0.66, 0.80)
    draw_card(ctx, 995, 555, 840, 290, stroke_col=BLUE, alpha=a3, glow=True)
    draw_text(ctx, "Demo 3: Live SX_ref Dither vs. Mode-Reversal (CTRL[9])", 1415, 602, size=23, color=BLUE, alpha=a3, align="center", bold=True, family="DejaVu Sans")
    bw_d = 460.0 * ramp(u, 0.70, 0.86)
    draw_text(ctx, "FTR-Setpoint Sine Dither CLQ RMS", 1035, 660, size=20, color=WHITE, alpha=a3, family="DejaVu Sans")
    ctx.set_source_rgba(GOLD[0], GOLD[1], GOLD[2], 0.9 * a3)
    ctx.rectangle(1035, 674, bw_d, 34); ctx.fill()
    draw_text(ctx, f"{d3['dither_clq_rms']:.5f}", 1050 + bw_d, 699, size=21, color=GOLD, alpha=a3, bold=True, family="DejaVu Sans Mono")

    draw_text(ctx, "Hardware Mode-Reversal CLQ RMS", 1035, 750, size=20, color=WHITE, alpha=a3, family="DejaVu Sans")
    ctx.set_source_rgba(TEAL[0], TEAL[1], TEAL[2], 0.95 * a3)
    ctx.rectangle(1035, 764, 18, 34); ctx.fill()
    draw_text(ctx, f"{d3['mr_clq_rms']:.5f}  (59.1× quieter · Rate = +{d3['mr_rate_dps']:.3f} dps!)", 1066, 789, size=20, color=TEAL, alpha=a3, bold=True, family="DejaVu Sans Mono")


def scene_ch9_03_adev_finale(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    # Smooth transition to grand finale closing card in final 22% of beat
    fade_plot = 1.0 - ramp(u, 0.74, 0.84)
    if fade_plot > 0.01:
        draw_header(ctx, "Live Turbo 3-Slope Allan Deviation Bathtub", "Captured directly from ZUBoard 1CG XCZU1CG silicon (120 s gyro soak @ TICK_DIV = 58)", alpha=ramp(u, 0.0, 0.10) * fade_plot, accent=YELLOW)

        d4 = data["fpga_v4"]["demo4"]
        taus = np.array(d4["taus_s"])
        adev = np.array(d4["adev_dph"])

        pb = PlotBox(85, 220, 1180, 650, (0.008, 40.0), (40.0, 2000.0), title="Demo 4: Live XCZU1CG 3-Slope ADEV Bathtub (ARW −1/2 → BI 0 → RRW +1/2)", xlabel="Averaging Time τ (s, Log Scale)", ylabel="Allan Deviation (°/hr, Log Scale)", logx=True, logy=True)
        pb.draw_axes(ctx, alpha=fade_plot)

        arw_ref = (adev[0] * math.sqrt(taus[0])) / np.sqrt(taus)
        rrw_ref = (adev[-1] / math.sqrt(taus[-1])) * np.sqrt(taus)
        fr = ramp(u, 0.08, 0.60)
        pb.draw_curve(ctx, taus, arw_ref, color=BLUE, lw=2.2, frac=fr, alpha=0.85 * fade_plot, dash=[8, 6])
        pb.draw_curve(ctx, taus, rrw_ref, color=RED, lw=2.2, frac=fr, alpha=0.85 * fade_plot, dash=[8, 6])
        pb.draw_curve(ctx, taus, adev, color=GREEN, lw=4.2, frac=fr, alpha=fade_plot, markers=True, glow=True)

        # Highlight minimum BI floor dot!
        a_min = ramp(u, 0.36, 0.48) * fade_plot
        px_m, py_m = pb.map_pt(d4["tau_min_s"], d4["min_adev_dph"])
        ctx.set_source_rgba(YELLOW[0], YELLOW[1], YELLOW[2], 0.30 * a_min)
        ctx.arc(px_m, py_m, 22, 0, 2 * math.pi); ctx.fill()
        ctx.set_source_rgba(YELLOW[0], YELLOW[1], YELLOW[2], a_min)
        ctx.arc(px_m, py_m, 9, 0, 2 * math.pi); ctx.fill()
        draw_text(ctx, f"BI Floor: {d4['min_adev_dph']:.1f} dph @ τ = {d4['tau_min_s']} s", px_m + 18, py_m + 38, size=21, color=YELLOW, alpha=a_min, bold=True, family="DejaVu Sans Mono")
        draw_text(ctx, "−1/2 ARW (4-lane PRNG)", 300, 390, size=20, color=BLUE, alpha=a_min, bold=True, family="DejaVu Sans")
        draw_text(ctx, "+1/2 RRW Right Wall: 3.10× Turn-Up!", 815, 365, size=22, color=RED, alpha=ramp(u, 0.50, 0.64) * fade_plot, bold=True, family="DejaVu Sans")

        # Right side: Computer Modern ADEV equation + Silicon summary card
        draw_eq(ctx, eq_dir, "adev_slopes", 1577, 330, scale=0.50, reveal=ramp(u, 0.16, 0.40), alpha=fade_plot, boxed=True, box_col=YELLOW, max_w=475)
        draw_card(ctx, 1310, 455, 535, 415, stroke_col=GREEN, alpha=fade_plot, glow=True)
        draw_text(ctx, "Live XCZU1CG ADEV Proof", 1577, 505, size=25, color=GREEN, alpha=fade_plot, align="center", bold=True, family="DejaVu Sans")
        draw_text(ctx, "• On-chip 4-lane PRNG", 1345, 565, size=21, color=WHITE, alpha=fade_plot, family="DejaVu Sans")
        draw_text(ctx, "• 52-bit RRW bias walk", 1345, 610, size=21, color=WHITE, alpha=fade_plot, family="DejaVu Sans")
        draw_text(ctx, f"• Floor: {d4['min_adev_dph']:.2f} dph @ {d4['tau_min_s']} s", 1345, 665, size=21, color=YELLOW, alpha=fade_plot, bold=True, family="DejaVu Sans Mono")
        draw_text(ctx, f"• Right wall: {d4['end_adev_dph']:.1f} dph", 1345, 712, size=21, color=RED, alpha=fade_plot, bold=True, family="DejaVu Sans Mono")
        draw_text(ctx, "  (3.10× unmistakable turn-up!)", 1345, 756, size=20, color=TEAL, alpha=fade_plot, bold=True, family="DejaVu Sans")
        draw_text(ctx, "Stage 1 Gyro-Land: COMPLETE ✓", 1577, 830, size=23, color=GREEN, alpha=fade_plot, align="center", bold=True, family="DejaVu Sans")

    # Grand Closing Title Card (u = 0.78 -> 1.0)
    a_end = ramp(u, 0.78, 0.90)
    if a_end > 0.01:
        draw_ring_n2(ctx, W * 0.5, 370, 145, 22 * math.sin(t * 2.5), 0.0, rot_angle=t * 0.25, n_electrodes=32, ring_color=TEAL, alpha=a_end)
        draw_text(ctx, "STAGE 1: GYRO-LAND COMPLETE", W * 0.5, 625, size=58, color=WHITE, alpha=a_end, align="center", bold=True)
        draw_text(ctx, "From Crystal Wineglass Physics → 2×2 Sign Paradox → Live XCZU1CG Silicon", W * 0.5, 688, size=27, color=BLUE, alpha=a_end, align="center", family="DejaVu Sans")
        draw_card(ctx, W * 0.5 - 350, 745, 700, 110, stroke_col=YELLOW, alpha=a_end, glow=True)
        draw_text(ctx, "NEXT UP:  STAGE 2 — RF & RADAR DSP", W * 0.5, 812, size=32, color=YELLOW, alpha=a_end, align="center", bold=True, family="DejaVu Sans")
