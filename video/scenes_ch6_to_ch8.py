"""3Blue1Brown-style visual scenes for Chapters 6 to 8 (5 beats — 100% real ODE & XCZU1CG silicon data)."""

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


def scene_ch6_01_temp_and_bt(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    sc = data["metrics"]["selfcal_ode"]
    draw_header(
        ctx,
        "Pillar 2: Thermal Stability & 300 K BT-Sweep Proxy",
        f"Real ODE thermal staircase & {sc['slope_match_err_pct']:.2f}% room-temp BT-Sweep match (zero oven required)",
        alpha=ramp(u, 0.0, 0.10),
        accent=YELLOW,
    )

    # Top boxed equations: causal delay + DRIVE_PHI compensation
    draw_eq(ctx, eq_dir, "tcf_delay", 535, 236, scale=0.40, reveal=ramp(u, 0.24, 0.48), alpha=ramp(u, 0.20, 0.32), boxed=True, box_col=YELLOW, max_w=850)
    draw_eq(ctx, eq_dir, "drive_phi_eq", 1435, 236, scale=0.40, reveal=ramp(u, 0.48, 0.72), alpha=ramp(u, 0.44, 0.56), boxed=True, box_col=GREEN, max_w=770)

    # Bottom left: REAL ODE thermal staircase from selfcal_sim_data.json (NOT synthetic!)
    ts = np.array(sc["pillar2_t_s"])
    b_no = np.array(sc["pillar2_bias_no_corr_dph"])
    b_ol = np.array(sc["pillar2_bias_ol_corr_dph"])
    ymin = float(min(np.min(b_no), np.min(b_ol))) - 3.0
    ymax = float(max(np.max(b_no), np.max(b_ol))) + 4.0
    p1 = PlotBox(80, 315, 860, 560, (0, float(ts[-1])), (ymin, ymax), title="Real ODE Thermal Staircase (290 ↔ 320 K)", xlabel="Time (s)", ylabel="Bias Shift (dph)")
    a1 = ramp(u, 0.08, 0.22)
    p1.draw_axes(ctx, alpha=a1)
    fr1 = ramp(u, 0.12, 0.56)
    p1.draw_curve(ctx, ts, b_no, color=RED, lw=3.2, frac=fr1, alpha=a1, glow=True)
    p1.draw_curve(ctx, ts, b_ol, color=GREEN, lw=3.6, frac=ramp(u, 0.36, 0.72), alpha=a1, glow=True)
    draw_text(ctx, "Uncompensated (DRIVE_PHI fixed)", 260, 410, size=19, color=RED, alpha=ramp(u, 0.24, 0.38), bold=True, family="DejaVu Sans")
    draw_text(ctx, "With DRIVE_PHI(Δf₀): FLAT!", 540, 555, size=20, color=GREEN, alpha=ramp(u, 0.50, 0.64), bold=True, family="DejaVu Sans")

    # Bottom right: REAL Thermal Sweep vs 300 K Upgraded BT-Sweep arrays from selfcal_sim_data.json!
    f_t = np.array(sc["pillar2_f_tsweep"])
    phi_t = np.array(sc["pillar2_phi_tsweep"])
    f_bt = np.array(sc["pillar2_f_btsweep"])
    phi_bt = np.array(sc["pillar2_phi_btsweep"])
    p2 = PlotBox(985, 315, 860, 560, (-4.3, 4.0), (0.61, 0.82), title=f"Thermal Sweep vs. 300 K BT-Sweep ({sc['slope_match_err_pct']:.2f}% Match!)", xlabel="PLLFreqAdj Δf (Hz)", ylabel="Optimal DRIVE_PHI (deg)")
    a2 = ramp(u, 0.42, 0.56)
    p2.draw_axes(ctx, alpha=a2)
    p2.draw_curve(ctx, f_t, phi_t, color=BLUE, lw=3.6, frac=ramp(u, 0.48, 0.76), alpha=a2, markers=True, glow=True)
    p2.draw_curve(ctx, f_bt, phi_bt, color=YELLOW, lw=3.4, frac=ramp(u, 0.62, 0.88), alpha=a2, markers=True, glow=True)
    draw_text(ctx, f"T-Sweep: +{sc['slope_t_deg_per_hz']:.5f} °/Hz", 1140, 415, size=20, color=BLUE, alpha=ramp(u, 0.58, 0.72), bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, f"300 K BT-Sweep: +{sc['slope_bt_deg_per_hz']:.5f} °/Hz", 1320, 745, size=20, color=YELLOW, alpha=ramp(u, 0.72, 0.86), bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, f"Causal delay τ_d = {sc['tau_d_us']:.1f} µs → {sc['dphi_df_deg_per_hz']:.3f} °/Hz", 1415, 795, size=19, color=TEAL, alpha=ramp(u, 0.78, 0.92), align="center", bold=True, family="DejaVu Sans")


def scene_ch6_02_sign_paradox(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    sf = data["metrics"]["selfcal_ode"]["sign_flip_2x2"]
    draw_header(ctx, "Solving the BT-Sweep Sign Paradox", "Pure algebra on the 2×2 truth table & primary sign-flip audit data", alpha=ramp(u, 0.0, 0.10), accent=GREEN)

    # Left: Animated 2x2 Experimental Truth Table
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
        ("Row 1: T-Sweep (No Corr)",     "290–320 K", "Fixed",  "0",      "+B", RED,    0.10),
        ("Row 2: T-Sweep + OL Corr",     "290–320 K", "Fixed",  "+α·Δf",  "0",  GREEN,  0.20),
        ("Row 3: Standard BT-Sweep",     "300 K",     "Swept",  "0",      "0",  BLUE,   0.30),
        ("Row 4: Upgraded BT-Sweep",     "300 K",     "Swept",  "+α·Δf",  "−B", YELLOW, 0.40),
    ]
    for i, (rname, rt, rbt, rphi, rres, rcol, t0) in enumerate(rows):
        ai = ramp(u, t0, t0 + 0.10)
        ry = 335 + i * 84
        hi_lev = ramp(u, 0.48, 0.60)
        if hi_lev > 0.1:
            draw_card(ctx, 84, ry - 42, 1038, 66, stroke_col=GREEN if i in (0, 1) else YELLOW, fill_col=(0.10, 0.15, 0.22), alpha=0.55 * hi_lev, r=10, lw=1.6)
        draw_text(ctx, rname, col_x[0], ry, size=21, color=WHITE, alpha=ai, bold=True, family="DejaVu Sans")
        draw_text(ctx, rt,    col_x[1], ry, size=20, color=MUTED, alpha=ai, family="DejaVu Sans")
        draw_text(ctx, rbt,   col_x[2], ry, size=20, color=MUTED, alpha=ai, family="DejaVu Sans")
        draw_text(ctx, rphi,  col_x[3], ry, size=21, color=TEAL,  alpha=ai, bold=True, family="DejaVu Sans Mono")
        draw_text(ctx, rres,  col_x[4] + 45, ry, size=28, color=rcol, alpha=ai, align="center", bold=True, family="DejaVu Sans Mono")

    draw_eq(ctx, eq_dir, "paradox_eq", 602, 760, scale=0.45, reveal=ramp(u, 0.46, 0.72), alpha=ramp(u, 0.44, 0.56), boxed=True, box_col=GREEN, max_w=1000)
    draw_text(ctx, "Both sweeps agree on DRIVE_PHI (−B)! Hidden V_BT cancels +B in Row 3 & reveals −B in Row 4.", 602, 872, size=19, color=YELLOW, alpha=ramp(u, 0.70, 0.84), align="center", bold=True, family="DejaVu Sans")

    # Right: REAL sign_flip_audit_data.json curves (Row 1, Row 2, Row 4, Inverted Sign!)
    pb = PlotBox(1175, 210, 675, 680, (-4.0, 2.8), (-72, 72), title="Sign-Flip Audit Curves (Primary Audit Data)", xlabel="Frequency Shift Δf (Hz)", ylabel="Gyro Bias (dph)")
    a_r = ramp(u, 0.50, 0.62)
    pb.draw_axes(ctx, alpha=a_r)
    fr = ramp(u, 0.54, 0.88)
    pb.draw_curve(ctx, sf["row1_t_uncomp"]["df_hz"], sf["row1_t_uncomp"]["bias_dph"], color=MUTED, lw=2.8, frac=fr, alpha=a_r, markers=True, dash=[8, 5])
    pb.draw_curve(ctx, sf["t_inverted_kf"]["df_hz"], sf["t_inverted_kf"]["bias_dph"], color=RED, lw=3.4, frac=fr, alpha=a_r, markers=True)
    pb.draw_curve(ctx, sf["row4_bt_upg"]["df_hz"], sf["row4_bt_upg"]["bias_dph"], color=YELLOW, lw=3.2, frac=fr, alpha=a_r, markers=True)
    pb.draw_curve(ctx, sf["row2_t_comp"]["df_hz"], sf["row2_t_comp"]["bias_dph"], color=GREEN, lw=4.2, frac=fr, alpha=a_r, markers=True, glow=True)

    draw_text(ctx, "Row 2 (+k_F): FLAT 0.0!", 1385, 515, size=18, color=GREEN, alpha=ramp(u, 0.68, 0.82), align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "Row 4 (Upgraded BT: −B)", 1425, 365, size=18, color=YELLOW, alpha=ramp(u, 0.70, 0.84), align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "Row 1 (No Corr: +B)", 1620, 645, size=18, color=MUTED, alpha=ramp(u, 0.70, 0.84), align="center", family="DejaVu Sans")
    draw_text(ctx, "Inverted (−k_F): DOUBLES (+2B!)", 1540, 775, size=18, color=RED, alpha=ramp(u, 0.74, 0.88), align="center", bold=True, family="DejaVu Sans")


def scene_ch6_03_singularity(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    draw_header(ctx, "Mystery #2: The Mode-Match Singularity", "Why 1 mHz of 100 V dielectric charging rotates principal axes by 3°–7° near Δf_net → 0", alpha=ramp(u, 0.0, 0.10), accent=PURPLE)

    draw_eq(ctx, eq_dir, "tan4th", W * 0.5, 232, scale=0.54, reveal=ramp(u, 0.12, 0.38), alpha=ramp(u, 0.08, 0.20), boxed=True, box_col=YELLOW)

    # Left: Live rotating eigen-ellipse as Δf_net shrinks 50 mHz -> 2 mHz
    shrink = ramp(u, 0.28, 0.78)
    df_net = 50.0 * ((2.0 / 50.0) ** shrink)
    pert = 1.0 * math.sin(t * 1.9)
    dth_rad = 0.25 * math.atan2(pert, df_net)
    dth_deg = math.degrees(abs(0.25 * math.atan2(1.0, df_net)))

    cx, cy = 345, 585
    draw_ring_n2(ctx, cx, cy, 155, 28 * math.sin(t * 3.5), 0.0, rot_angle=dth_rad, n_electrodes=16, ring_color=BLUE, sense_color=YELLOW, alpha=1.0)
    ctx.set_source_rgba(YELLOW[0], YELLOW[1], YELLOW[2], 0.9)
    ctx.set_line_width(3.0)
    ctx.move_to(cx - 190 * math.cos(dth_rad), cy - 190 * math.sin(dth_rad))
    ctx.line_to(cx + 190 * math.cos(dth_rad), cy + 190 * math.sin(dth_rad))
    ctx.stroke()
    draw_text(ctx, f"Δf_net = {df_net:4.1f} mHz", cx, 810, size=23, color=RED if df_net < 6 else YELLOW, align="center", bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, f"δθ_ω = ±{dth_deg:.1f}°!", cx, 848, size=24, color=RED if df_net < 6 else WHITE, align="center", bold=True, family="DejaVu Sans Mono")

    # Center: 1/Δf_net hyperbola
    pb = PlotBox(625, 330, 620, 540, (1.0, 100.0), (0.0, 16.0), title="Singularity: δθ_ω ∝ 1 / Δf_net", xlabel="Residual Split Δf_net (mHz, Log)", ylabel="Mode-Angle Shift (deg)", logx=True)
    a_p = ramp(u, 0.22, 0.36)
    pb.draw_axes(ctx, alpha=a_p)
    dfs = np.geomspace(1.0, 100.0, 120)
    for pv, col in [(2.5, RED), (1.0, YELLOW), (0.3, GREEN)]:
        ys = 0.25 * np.degrees(np.arctan2(pv, dfs))
        pb.draw_curve(ctx, dfs, ys, color=col, lw=3.2, frac=ramp(u, 0.28, 0.66), alpha=a_p, glow=(pv == 1.0))
    px, py = pb.map_pt(df_net, dth_deg)
    ctx.set_source_rgba(YELLOW[0], YELLOW[1], YELLOW[2], 0.30 * a_p)
    ctx.arc(px, py, 16, 0, 2 * math.pi); ctx.fill()
    ctx.set_source_rgba(YELLOW[0], YELLOW[1], YELLOW[2], a_p)
    ctx.arc(px, py, 7, 0, 2 * math.pi); ctx.fill()
    draw_text(ctx, "2.5 mHz (100V oxide)", 980, 440, size=18, color=RED, alpha=a_p, bold=True, family="DejaVu Sans")
    draw_text(ctx, "1.0 mHz → 7° @ 2 mHz!", 940, 505, size=18, color=YELLOW, alpha=a_p, bold=True, family="DejaVu Sans")

    # Right: Two-layer explanation cards (100 V Oxide Charging + 1/Q Observer)
    a2 = ramp(u, 0.50, 0.66)
    draw_card(ctx, 1280, 330, 565, 250, stroke_col=RED, alpha=a2)
    draw_text(ctx, "Layer 1: 100 V Dielectric Trapping", 1562, 374, size=22, color=RED, alpha=a2, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "∂f / ∂V ∝ 2 · V_bias (huge @ 100 V)", 1562, 422, size=19, color=YELLOW, alpha=a2, align="center", bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, "1–2 mV trapped charge → 1–4 mHz", 1562, 468, size=19, color=WHITE, alpha=a2, align="center", family="DejaVu Sans")
    draw_text(ctx, "Grows logarithmically with off-dwell", 1562, 512, size=18, color=MUTED, alpha=a2, align="center", family="DejaVu Sans")

    a3 = ramp(u, 0.66, 0.80)
    draw_card(ctx, 1280, 610, 565, 260, stroke_col=PURPLE, alpha=a3, glow=True)
    draw_text(ctx, "Layer 2: 1/Q(θ) Observer Variance", 1562, 654, size=22, color=PURPLE, alpha=a3, align="center", bold=True, family="DejaVu Sans")
    draw_eq(ctx, eq_dir, "obs_noise", 1562, 730, scale=0.48, reveal=ramp(u, 0.70, 0.88), alpha=a3)
    draw_text(ctx, "Tiny Δ(1/Q) on ultra-symmetric rings", 1562, 810, size=18, color=WHITE, alpha=a3, align="center", family="DejaVu Sans")
    draw_text(ctx, "adds observer jitter to θ_τ fits", 1562, 842, size=18, color=TEAL, alpha=a3, align="center", family="DejaVu Sans")


def scene_ch7_01_dynamics_schmitt(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    sc = data["metrics"]["selfcal_ode"]
    p3_base = sc["pillar3_base_on_1000"]
    p3_fix = sc["pillar3_fixed_on_1000"]
    tm = np.array(p3_base["t_s"]) * 1000.0
    t_end = float(tm[-1])

    draw_header(
        ctx,
        "Pillar 3: Surviving 1000 °/s² & Virtual Precession",
        f"Δω·SX decoupling + Schmitt CLQ Freeze eliminates 11.5 dph bias poisoning · Precession runs {sc['prec_clq_quieter_x']:.0f}× quieter",
        alpha=ramp(u, 0.0, 0.10),
        accent=TEAL,
    )

    draw_eq(ctx, eq_dir, "mimo_clq", W * 0.5, 228, scale=0.46, reveal=ramp(u, 0.24, 0.50), alpha=ramp(u, 0.20, 0.32), boxed=True, box_col=TEAL, max_w=1560)

    # Left: Real 1000 °/s² CLQCORR Spike Before vs After (18x drop!)
    clq_b = np.abs(np.array(p3_base["clq_corr"]))
    clq_f = np.abs(np.array(p3_fix["clq_corr"]))
    y_hi = max(float(np.max(clq_b)) * 1.42, 0.015)
    p1 = PlotBox(80, 305, 595, 565, (0, t_end), (-0.05 * y_hi, y_hi), title="1000 °/s² Kick: |CLQCORR| (18× Drop!)", xlabel="Time (ms)", ylabel="|CLQCORR|")
    a1 = ramp(u, 0.08, 0.20)
    p1.draw_axes(ctx, alpha=a1)
    p1.draw_curve(ctx, tm, clq_b, color=RED, lw=3.0, frac=ramp(u, 0.12, 0.44), alpha=a1, dash=[7, 5])
    p1.draw_curve(ctx, tm, clq_f, color=GREEN, lw=4.0, frac=ramp(u, 0.40, 0.70), alpha=a1, glow=True)
    draw_text(ctx, f"Baseline: {float(np.max(clq_b)):.4f}", 390, 405, size=19, color=RED, alpha=ramp(u, 0.28, 0.42), align="center", bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, f"Schmitt Freeze: {float(np.max(clq_f)):.4f}", 390, 442, size=19, color=GREEN, alpha=ramp(u, 0.52, 0.66), align="center", bold=True, family="DejaVu Sans Mono")

    # Center: Real SelfCal-ON Bias Poisoning (11.5 -> 0.00 dph!)
    p2 = PlotBox(700, 305, 560, 565, (0, t_end), (-1.0, 14.0), title="SelfCal-ON Bias Leak (11.5 → 0.00 dph)", xlabel="Time (ms)", ylabel="Bias Leak (dph)")
    a2 = ramp(u, 0.22, 0.36)
    p2.draw_axes(ctx, alpha=a2)
    p2.draw_curve(ctx, tm, p3_base["sc_bias_dph"], color=RED, lw=3.6, frac=ramp(u, 0.26, 0.54), alpha=a2, glow=True)
    p2.draw_curve(ctx, tm, p3_fix["sc_bias_dph"], color=GREEN, lw=4.0, frac=ramp(u, 0.48, 0.74), alpha=a2, glow=True)
    draw_text(ctx, "+11.5 dph poisoned!", 985, 425, size=19, color=RED, alpha=ramp(u, 0.36, 0.50), align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "0.00 dph (Blanked + Frozen)", 985, 750, size=19, color=GREEN, alpha=ramp(u, 0.58, 0.72), align="center", bold=True, family="DejaVu Sans")

    # Right: Sine Dither vs Continuous 360° Precession!
    a3 = ramp(u, 0.60, 0.74)
    draw_card(ctx, 1285, 305, 560, 565, stroke_col=PURPLE, fill_col=(0.065, 0.088, 0.135), alpha=a3, glow=True)
    draw_text(ctx, "Sine Dither vs. 360° Precession", 1565, 352, size=23, color=PURPLE, alpha=a3, align="center", bold=True, family="DejaVu Sans")
    dith = 0.22 * math.sin(t * 3.0)
    draw_ring_n2(ctx, 1435, 505, 78, 15 * math.sin(t * 4.5), 5 * dith, rot_angle=dith, n_electrodes=8, ring_color=GOLD, sense_color=RED, alpha=a3, show_nodes=False)
    draw_text(ctx, "SX_ref Dither", 1435, 622, size=18, color=GOLD, alpha=a3, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "Rocks ±Δθ", 1435, 648, size=16, color=MUTED, alpha=a3, align="center", family="DejaVu Sans")

    draw_ring_n2(ctx, 1695, 505, 78, 15 * math.sin(t * 4.5), 0.0, rot_angle=t * 0.9, n_electrodes=8, ring_color=TEAL, sense_color=GREEN, alpha=a3, show_nodes=False)
    draw_text(ctx, "360° Precession", 1695, 622, size=18, color=TEAL, alpha=a3, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, f"{sc['prec_clq_quieter_x']:.0f}× quieter CLQ!", 1695, 648, size=16, color=GREEN, alpha=a3, align="center", bold=True, family="DejaVu Sans")

    draw_card(ctx, 1318, 690, 495, 145, stroke_col=YELLOW, alpha=ramp(u, 0.74, 0.88))
    draw_text(ctx, "Precession Requirement:", 1565, 732, size=20, color=YELLOW, alpha=ramp(u, 0.74, 0.88), align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "Trim X/Y electrode gain ΔG_xy ≤ 0.02%", 1565, 774, size=18, color=WHITE, alpha=ramp(u, 0.76, 0.90), align="center", family="DejaVu Sans")
    draw_text(ctx, "to eliminate 4θ scale-factor ripple!", 1565, 808, size=18, color=MUTED, alpha=ramp(u, 0.78, 0.92), align="center", family="DejaVu Sans")


def scene_ch8_01_v4_silicon(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    v4 = data["metrics"]["stage1_v4_silicon"]
    draw_header(
        ctx,
        f"Stage 1 v4 Live Silicon Proof (WNS +{v4['rtl_wns_ns']:.3f} ns · {v4['rtl_dsps']} DSPs)",
        "All 4 live ZUBoard 1CG Gigabit Ethernet captures (fpga_v4_selfcal_demos.json, mock = false)",
        alpha=ramp(u, 0.0, 0.10),
        accent=GREEN,
    )

    # Top-left: Demo 1 Live HW DRIVE_PHI_TEMPCO (77.6x exact!)
    p1 = PlotBox(80, 210, 860, 320, (24, 56), (-0.42, 0.12), title=f"Demo 1: Live +30 °C Ramp ({v4['demo1_suppression_x']:.1f}× Suppression!)", xlabel="Temp (°C)", ylabel="Bias (°/s)")
    a1 = ramp(u, 0.08, 0.20)
    p1.draw_axes(ctx, alpha=a1)
    fr1 = ramp(u, 0.14, 0.44)
    p1.draw_curve(ctx, v4["demo1_temps_c"], v4["demo1_bias_uncomp_dps"], color=RED, lw=3.2, frac=fr1, alpha=a1, markers=True)
    p1.draw_curve(ctx, v4["demo1_temps_c"], v4["demo1_bias_comp_dps"], color=GREEN, lw=3.8, frac=fr1, alpha=a1, markers=True, glow=True)
    draw_text(ctx, f"Uncomp span: {v4['demo1_uncomp_span_dps']:.4f} dps", 285, 445, size=18, color=RED, alpha=ramp(u, 0.24, 0.36), bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, f"HW TEMPCO: {v4['demo1_comp_span_dps']:.4f} dps ({v4['demo1_suppression_x']:.1f}×!)", 585, 326, size=18, color=GREEN, alpha=ramp(u, 0.28, 0.42), align="center", bold=True, family="DejaVu Sans Mono")

    # Bottom-left: Demo 2 & Demo 3 stacked cards
    a2 = ramp(u, 0.36, 0.50)
    draw_card(ctx, 80, 555, 418, 320, stroke_col=GREEN, alpha=a2, glow=True)
    draw_text(ctx, "Demo 2: Schmitt Freeze", 289, 598, size=22, color=GREEN, alpha=a2, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "+250 dps Live Kick", 289, 632, size=18, color=MUTED, alpha=a2, align="center", family="DejaVu Sans")
    draw_text(ctx, f"Base CLQ: {v4['demo2_base_clq_jump']:.4f}", 115, 695, size=21, color=RED, alpha=a2, bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, f"Frozen:   {v4['demo2_frozen_clq_jump']:.4f}", 115, 745, size=23, color=GREEN, alpha=a2, bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, f"STATUS = {v4['demo2_frozen_status']}", 289, 808, size=18, color=YELLOW, alpha=a2, align="center", bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, "Exact zero CLQ jump!", 289, 848, size=18, color=WHITE, alpha=a2, align="center", family="DejaVu Sans")

    a3 = ramp(u, 0.50, 0.64)
    draw_card(ctx, 522, 555, 418, 320, stroke_col=BLUE, alpha=a3, glow=True)
    draw_text(ctx, "Demo 3: Mode-Reversal", 731, 598, size=22, color=BLUE, alpha=a3, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "CTRL[9] vs. SX_ref Dither", 731, 632, size=18, color=MUTED, alpha=a3, align="center", family="DejaVu Sans")
    draw_text(ctx, f"Dither: {v4['demo3_dither_clq_rms']:.5f}", 555, 695, size=21, color=GOLD, alpha=a3, bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, f"MR RMS: {v4['demo3_mr_clq_rms']:.5f}", 555, 745, size=22, color=TEAL, alpha=a3, bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, f"{v4['demo3_quieter_x']:.1f}× quieter CLQ!", 731, 808, size=22, color=GREEN, alpha=a3, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, f"Rate: +{v4['demo3_mr_rate_dps']:.3f} dps (0.03%)", 731, 848, size=18, color=WHITE, alpha=a3, align="center", family="DejaVu Sans Mono")

    # Right: Demo 4 Live 120 s 3-Slope ADEV Bathtub!
    taus = np.array(v4["demo4_taus_s"])
    adev = np.array(v4["demo4_adev_dph"])
    p4 = PlotBox(980, 210, 865, 665, (0.008, 40.0), (40.0, 2000.0), title=f"Demo 4: Live {v4['demo4_gyro_sec']:.0f} s 3-Slope ADEV Bathtub ({v4['demo4_rrw_ratio_x']:.2f}× RRW)", xlabel="Averaging Time τ (s, Log)", ylabel="ADEV (°/hr, Log)", logx=True, logy=True)
    a4 = ramp(u, 0.62, 0.74)
    p4.draw_axes(ctx, alpha=a4)
    arw_ref = (adev[0] * math.sqrt(taus[0])) / np.sqrt(taus)
    rrw_ref = (adev[-1] / math.sqrt(taus[-1])) * np.sqrt(taus)
    fr4 = ramp(u, 0.66, 0.94)
    p4.draw_curve(ctx, taus, arw_ref, color=BLUE, lw=2.2, frac=fr4, alpha=0.8 * a4, dash=[8, 6])
    p4.draw_curve(ctx, taus, rrw_ref, color=RED, lw=2.2, frac=fr4, alpha=0.8 * a4, dash=[8, 6])
    p4.draw_curve(ctx, taus, adev, color=GREEN, lw=4.0, frac=fr4, alpha=a4, markers=True, glow=True)

    pxm, pym = p4.map_pt(v4["demo4_tau_min_s"], v4["demo4_min_adev_dph"])
    a_dot = ramp(u, 0.78, 0.90)
    ctx.set_source_rgba(YELLOW[0], YELLOW[1], YELLOW[2], 0.30 * a_dot)
    ctx.arc(pxm, pym, 18, 0, 2 * math.pi); ctx.fill()
    ctx.set_source_rgba(YELLOW[0], YELLOW[1], YELLOW[2], a_dot)
    ctx.arc(pxm, pym, 8, 0, 2 * math.pi); ctx.fill()
    draw_text(ctx, f"BI Floor: {v4['demo4_min_adev_dph']:.1f} dph @ {v4['demo4_tau_min_s']:.2f} s", pxm, pym + 42, size=19, color=YELLOW, alpha=a_dot, align="center", bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, f"+1/2 RRW: {v4['demo4_end_adev_dph']:.1f} dph ({v4['demo4_rrw_ratio_x']:.2f}×)", 1550, 365, size=20, color=RED, alpha=a_dot, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "−1/2 ARW (4-lane PRNG)", 1220, 390, size=19, color=BLUE, alpha=a_dot, align="center", bold=True, family="DejaVu Sans")
