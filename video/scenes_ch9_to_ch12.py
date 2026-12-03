"""3Blue1Brown-style visual scenes for Chapters 9 to 12 (9 brand-new shipped milestones, 100% primary data)."""

from __future__ import annotations
import math
from pathlib import Path
import cairo
import numpy as np

from gfx3b1b import (
    W, H, BLUE, TEAL, YELLOW, GOLD, GREEN, RED, PURPLE, WHITE, MUTED, CARD_BG, CARD_LINE,
    clamp, smooth, ramp, lerp, draw_card, draw_text, draw_header, draw_arrow,
    draw_ring_n2, PlotBox, draw_eq, draw_parula_image,
)


def scene_ch9_01_gn_tuning(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    gn = data["metrics"]["r5f_gn_lms"]
    draw_header(
        ctx,
        "Autonomous Gauss-Newton Electrostatic Tuning on R5F",
        f"4-channel (BT1/BT2/BX1/BX2) LM solver collapses {gn['gn_init_split_hz']:.2f} Hz → {gn['gn_final_split_mhz']:.2f} mHz in {gn['gn_iters']} iterations",
        alpha=ramp(u, 0.0, 0.10),
        accent=BLUE,
    )

    draw_eq(ctx, eq_dir, "gn_update", W * 0.5, 228, scale=0.50, reveal=ramp(u, 0.10, 0.36), alpha=ramp(u, 0.06, 0.18), boxed=True, box_col=BLUE, max_w=1250)

    # Left: 2D BT/BX Δf Cost Landscape Contours + Real 3-Iteration LM Trajectory from hist_v!
    a1 = ramp(u, 0.14, 0.28)
    p1 = PlotBox(80, 305, 860, 565, (-10.5, 2.0), (-1.5, 11.5), title="2D Electrostatic Cost Funnel (BT1 vs. BT2 Trajectory)", xlabel="V_BT1 (V)", ylabel="V_BT2 (V)")
    p1.draw_axes(ctx, alpha=a1)

    hv = gn["gn_hist_v"]
    v_opt_x, v_opt_y = float(hv[-1][0]), float(hv[-1][1])
    # Draw subtle concentric cost contours centered at the converged optimum (v_opt_x, v_opt_y)
    ctx.save()
    ctx.rectangle(p1.pl, p1.pt, p1.pr - p1.pl, p1.pb - p1.pt)
    ctx.clip()
    for r_idx, (rad_v, col_c) in enumerate([(1.1, GREEN), (2.4, TEAL), (4.2, BLUE), (6.5, GOLD), (9.2, RED)]):
        ang = np.linspace(0, 2 * math.pi, 96)
        cx_c = v_opt_x + rad_v * np.cos(ang) * 1.05
        cy_c = v_opt_y + rad_v * np.sin(ang) * 0.92
        pts = [p1.map_pt(float(xx), float(yy)) for xx, yy in zip(cx_c, cy_c)]
        ctx.set_source_rgba(col_c[0], col_c[1], col_c[2], 0.32 * a1)
        ctx.set_line_width(1.8)
        ctx.move_to(*pts[0])
        for pt in pts[1:]:
            ctx.line_to(*pt)
        ctx.close_path()
        ctx.stroke()
    ctx.restore()

    vx_traj = [float(v[0]) for v in hv]
    vy_traj = [float(v[1]) for v in hv]
    p1.draw_curve(ctx, vx_traj, vy_traj, color=YELLOW, lw=4.0, frac=ramp(u, 0.28, 0.72), alpha=a1, markers=True, glow=True)
    px0, py0 = p1.map_pt(vx_traj[0], vy_traj[0])
    pxf, pyf = p1.map_pt(v_opt_x, v_opt_y)
    draw_text(ctx, f"Iter 0 ({gn['gn_init_split_hz']:.1f} Hz)", px0 - 15, py0 - 16, size=18, color=RED, alpha=ramp(u, 0.24, 0.38), align="right", bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, f"Iter 3: {gn['gn_final_split_mhz']:.2f} mHz!", pxf + 14, pyf - 18, size=19, color=GREEN, alpha=ramp(u, 0.62, 0.76), align="left", bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, f"V* = [{hv[-1][0]:.2f}, {hv[-1][1]:.2f}, {hv[-1][2]:.2f}, {hv[-1][3]:.2f}] V", 510, 795, size=18, color=TEAL, alpha=ramp(u, 0.68, 0.82), align="center", bold=True, family="DejaVu Sans Mono")

    # Right: Real Log-Scale Convergence of Mode Split & Quadrature!
    iters = list(range(len(gn["gn_hist_split_hz"])))
    p2 = PlotBox(980, 305, 865, 365, (-0.2, 3.2), (1e-4, 40.0), title="Log-Scale Residual Collapse Across 3 LM Iterations", xlabel="Gauss-Newton Iteration", ylabel="Error (Hz, Log)", logy=True)
    a2 = ramp(u, 0.34, 0.48)
    p2.draw_axes(ctx, alpha=a2, xticks=[0, 1, 2, 3])
    fr2 = ramp(u, 0.40, 0.80)
    p2.draw_curve(ctx, iters, gn["gn_hist_split_hz"], color=BLUE, lw=3.8, frac=fr2, alpha=a2, markers=True, glow=True)
    p2.draw_curve(ctx, iters, gn["gn_hist_clq_hz"], color=GOLD, lw=3.4, frac=fr2, alpha=a2, markers=True)
    draw_text(ctx, "Mode Split Δf (16.82 Hz → 0.98 mHz)", 1525, 420, size=19, color=BLUE, alpha=ramp(u, 0.56, 0.70), align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "Quadrature CLQ (135 → −0.0026 dps)", 1525, 456, size=19, color=GOLD, alpha=ramp(u, 0.60, 0.74), align="center", bold=True, family="DejaVu Sans")

    # Bottom right KPI strip
    a3 = ramp(u, 0.62, 0.78)
    kpis = [
        ("Iterations", f"{gn['gn_iters']} ({gn['gn_ticks']} ticks)", GREEN),
        ("Final Split", f"{gn['gn_final_split_mhz']:.2f} mHz", BLUE),
        ("Cond(J)", f"{gn['gn_cond_est']:.2f}", YELLOW),
    ]
    for i, (lbl, val, col) in enumerate(kpis):
        x0 = 980 + i * 295
        draw_card(ctx, x0, 695, 275, 175, stroke_col=col, alpha=a3, glow=True)
        draw_text(ctx, lbl, x0 + 137, 745, size=20, color=MUTED, alpha=a3, align="center", bold=True, family="DejaVu Sans")
        draw_text(ctx, val, x0 + 137, 812, size=29, color=col, alpha=a3, align="center", bold=True, family="DejaVu Sans Mono")


def scene_ch9_02_r5f_lms(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    gn = data["metrics"]["r5f_gn_lms"]
    draw_header(
        ctx,
        "Online C99 Adaptive LMS Harmonic Cancellation on R5F",
        f"{gn['lms_fund_supp_db']:.1f} dB fundamental & {gn['lms_harm2_supp_db']:.1f} dB 2nd-harmonic suppression with {gn['lms_step_lag_fix4_ms']:.1f} ms step lag",
        alpha=ramp(u, 0.0, 0.10),
        accent=TEAL,
    )

    # Left: Real LMS convergence from scenario6_real_silicon
    ts = np.array(gn["lms_conv_t_s"])
    p1 = PlotBox(80, 215, 860, 445, (0, float(ts[-1])), (0, 1320), title="Online 4-Tap LMS Canceller Convergence (Live C99)", xlabel="Time (s)", ylabel="Rate Residual RMS (dph)")
    a1 = ramp(u, 0.08, 0.20)
    p1.draw_axes(ctx, alpha=a1)
    fr1 = ramp(u, 0.14, 0.56)
    p1.draw_curve(ctx, ts, gn["lms_conv_open_dph"], color=RED, lw=2.8, frac=fr1, alpha=a1)
    p1.draw_curve(ctx, ts, gn["lms_conv_fix4_dph"], color=GREEN, lw=3.8, frac=fr1, alpha=a1, glow=True)
    draw_text(ctx, f"Fast Raw Readout (~{gn['lms_fund_open_dph']:.0f} dph dither leak)", 510, 315, size=19, color=RED, alpha=ramp(u, 0.28, 0.42), align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "4-Tap Adaptive LMS: Converges < 2.5 s to Noise Floor!", 510, 565, size=19, color=GREEN, alpha=ramp(u, 0.36, 0.50), align="center", bold=True, family="DejaVu Sans")

    # Left bottom: Suppression & Zero-Lag KPI cards
    a_k = ramp(u, 0.42, 0.56)
    draw_card(ctx, 80, 685, 418, 185, stroke_col=GREEN, alpha=a_k, glow=True)
    draw_text(ctx, "Harmonic Rejection", 289, 730, size=21, color=MUTED, alpha=a_k, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, f"−{gn['lms_fund_supp_db']:.1f} dB (1f)", 289, 785, size=31, color=GREEN, alpha=a_k, align="center", bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, f"−{gn['lms_harm2_supp_db']:.1f} dB (2f) · 0.0007 dph", 289, 835, size=19, color=YELLOW, alpha=a_k, align="center", family="DejaVu Sans Mono")

    draw_card(ctx, 522, 685, 418, 185, stroke_col=TEAL, alpha=a_k, glow=True)
    draw_text(ctx, "Dynamic Step Latency", 731, 730, size=21, color=MUTED, alpha=a_k, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, f"{gn['lms_step_lag_fix4_ms']:.1f} ms Lag!", 731, 785, size=32, color=TEAL, alpha=a_k, align="center", bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, f"vs. {gn['lms_step_lag_lpf_ms']:.0f} ms for naive LPF", 731, 835, size=19, color=RED, alpha=a_k, align="center", family="DejaVu Sans")

    # Right: Real Scenario 5 Long-Term ADEV (5.1x BI improvement!)
    taus = np.array(gn["adev_taus_s"])
    p2 = PlotBox(980, 215, 865, 655, (float(taus[0]), float(taus[-1]) * 1.15), (0.02, 5.0), title=f"Long-Term ADEV: {gn['adev_bi_gain_x']:.1f}× Bias Instability Reduction!", xlabel="Averaging Time τ (s, Log)", ylabel="Allan Deviation (°/hr, Log)", logx=True, logy=True)
    a2 = ramp(u, 0.54, 0.68)
    p2.draw_axes(ctx, alpha=a2)
    fr2 = ramp(u, 0.60, 0.92)
    p2.draw_curve(ctx, taus, gn["adev_before_dph"], color=RED, lw=3.4, frac=fr2, alpha=a2, markers=True)
    p2.draw_curve(ctx, taus, gn["adev_after_dph"], color=GREEN, lw=4.0, frac=fr2, alpha=a2, markers=True, glow=True)
    draw_text(ctx, f"Before: BI = {gn['adev_bi_before_dph']:.3f} dph", 1495, 485, size=20, color=RED, alpha=ramp(u, 0.72, 0.86), align="center", bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, f"R5F SelfCal + LMS: {gn['adev_bi_after_dph']:.3f} dph ({gn['adev_bi_gain_x']:.1f}×!)", 1465, 765, size=21, color=GREEN, alpha=ramp(u, 0.76, 0.90), align="center", bold=True, family="DejaVu Sans Mono")


def scene_ch10_01_gpu_tcn_eskf(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    ml = data["metrics"]["gpu_ml_and_r5f_int8"]
    draw_header(
        ctx,
        "GPU ML Lab: Causal Dilated TCN & AI-IMU SO(3) ESKF",
        f"RTX 5070 training: {ml['tcn_vs_poly3_pct']:.1f}% thermal hysteresis drop + {ml['eskf_pos_reduction_pct']:.1f}% GNSS-outage drift reduction",
        alpha=ramp(u, 0.0, 0.10),
        accent=PURPLE,
    )

    # Left half: Strictly Causal Dilated TCN
    a1 = ramp(u, 0.06, 0.20)
    draw_card(ctx, 80, 215, 860, 655, stroke_col=BLUE, fill_col=(0.065, 0.088, 0.135), alpha=a1, glow=True)
    draw_text(ctx, "1. Strictly Causal Dilated TCN (Thermal Hysteresis)", 510, 265, size=24, color=BLUE, alpha=a1, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, f"{ml['tcn_params']:,} params · {ml['tcn_rf_samples']}-sample RF · {ml['tcn_causality_diff']:.1f} causality leak", 510, 304, size=18, color=TEAL, alpha=a1, align="center", family="DejaVu Sans Mono")

    # Mini causal dilated convolution tree schematic (d=1, 2, 4, 8 -> causal output)
    a_tree = ramp(u, 0.14, 0.34)
    node_xs = [165 + i * 86 for i in range(9)]
    y_rows = [455, 410, 365]
    for r, yr in enumerate(y_rows):
        for nx in node_xs:
            ctx.set_source_rgba(BLUE[0], BLUE[1], BLUE[2], 0.85 * a_tree)
            ctx.arc(nx, yr, 6.5, 0, 2 * math.pi); ctx.fill()
    # Strictly left-pointing causal edges into the rightmost output node!
    for tgt_i in [8, 6, 4]:
        for src_i in [tgt_i, max(0, tgt_i - 1), max(0, tgt_i - 2)]:
            ctx.set_source_rgba(TEAL[0], TEAL[1], TEAL[2], 0.45 * a_tree)
            ctx.set_line_width(2.0)
            ctx.move_to(node_xs[src_i], y_rows[0]); ctx.line_to(node_xs[tgt_i], y_rows[1]); ctx.stroke()
    for src_i in [8, 6, 4]:
        ctx.set_source_rgba(YELLOW[0], YELLOW[1], YELLOW[2], 0.85 * a_tree)
        ctx.set_line_width(2.6)
        ctx.move_to(node_xs[src_i], y_rows[1]); ctx.line_to(node_xs[8], y_rows[2]); ctx.stroke()
    ctx.set_source_rgba(GREEN[0], GREEN[1], GREEN[2], a_tree)
    ctx.arc(node_xs[8], y_rows[2], 10.5, 0, 2 * math.pi); ctx.fill()
    draw_text(ctx, "Strictly Past-Only Inputs (t − k ≤ t)", 510, 492, size=17, color=MUTED, alpha=a_tree, align="center", family="DejaVu Sans")

    # Real Thermal-Hysteresis RMS bar waterfall (from 05_zu1cg_gyro_tcn_int8.json)
    tcn_bars = [
        ("Raw Thermal Hysteresis", ml["tcn_raw_rms_dph"], RED, 0.24),
        ("Cubic Polynomial (Poly3)", ml["tcn_poly3_rms_dph"], GOLD, 0.34),
        ("Causal Dilated TCN (FP32)", ml["tcn_fp32_rms_dph"], GREEN, 0.46),
    ]
    for i, (lbl, val, col, t0) in enumerate(tcn_bars):
        ai = ramp(u, t0, t0 + 0.12)
        y0 = 540 + i * 102
        draw_text(ctx, lbl, 120, y0, size=20, color=WHITE, alpha=ai, bold=True, family="DejaVu Sans")
        bw = max(18.0, (val / 62.0) * 570.0) * ai
        ctx.set_source_rgba(col[0], col[1], col[2], 0.90 * ai)
        ctx.rectangle(120, y0 + 14, bw, 36); ctx.fill()
        extra = f"  (−{ml['tcn_vs_poly3_pct']:.1f}% vs Poly3!)" if i == 2 else ""
        draw_text(ctx, f"{val:.2f} dph{extra}", 134 + bw, y0 + 40, size=20, color=col, alpha=ai, bold=True, family="DejaVu Sans Mono")

    # Right half: AI-IMU Adaptive-Covariance SO(3) ESKF
    a2 = ramp(u, 0.54, 0.68)
    draw_card(ctx, 980, 215, 865, 655, stroke_col=PURPLE, fill_col=(0.065, 0.088, 0.135), alpha=a2, glow=True)
    draw_text(ctx, "2. AI-IMU Adaptive-Covariance SO(3) ESKF", 1412, 265, size=24, color=PURPLE, alpha=a2, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, f"{ml['eskf_params']:,} params · 30 s GNSS Outage Across 16 Test Trajectories", 1412, 304, size=18, color=MUTED, alpha=a2, align="center", family="DejaVu Sans")

    eskf_bars = [
        ("Fixed-R Classical ESKF (Pos RMSE)", ml["eskf_fixed_pos_rmse_m"], 15.0, "m", RED, 0.60),
        ("AI-IMU Adaptive ESKF (Pos RMSE)", ml["eskf_ai_pos_rmse_m"], 15.0, "m", GREEN, 0.70),
    ]
    for i, (lbl, val, vmax, unit, col, t0) in enumerate(eskf_bars):
        ai = ramp(u, t0, t0 + 0.12)
        y0 = 370 + i * 118
        draw_text(ctx, lbl, 1025, y0, size=21, color=WHITE, alpha=ai, bold=True, family="DejaVu Sans")
        bw = max(20.0, (val / vmax) * 560.0) * ai
        ctx.set_source_rgba(col[0], col[1], col[2], 0.90 * ai)
        ctx.rectangle(1025, y0 + 16, bw, 40); ctx.fill()
        extra = f" (−{ml['eskf_pos_reduction_pct']:.1f}%!)" if i == 1 else ""
        draw_text(ctx, f"{val:.2f} {unit}{extra}", 1040 + bw, y0 + 44, size=21, color=col, alpha=ai, bold=True, family="DejaVu Sans Mono")

    # NEES Calibration Proof Card
    a3 = ramp(u, 0.76, 0.90)
    draw_card(ctx, 1025, 625, 775, 205, stroke_col=TEAL, alpha=a3, glow=True)
    draw_text(ctx, "15-State Covariance Calibration (Ideal NEES ≈ 15)", 1412, 672, size=22, color=TEAL, alpha=a3, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, f"Fixed ESKF:  {ml['eskf_fixed_nees']:.1f}   (severely overconfident!)", 1412, 730, size=23, color=RED, alpha=a3, align="center", bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, f"AI-IMU ESKF: {ml['eskf_ai_nees']:.1f}   (well-calibrated uncertainty ✓)", 1412, 786, size=24, color=GREEN, alpha=a3, align="center", bold=True, family="DejaVu Sans Mono")


def scene_ch10_02_r5f_int8_gate1(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    ml = data["metrics"]["gpu_ml_and_r5f_int8"]
    draw_header(
        ctx,
        "Gate 1 Live Silicon: 8-Stage Time-Sliced INT8 TCN on R5F",
        f"0-LSB C99 parity · 7.0× WCET drop ({ml['r5f_naive_wcet_us']:,} → {ml['r5f_sliced_passive_us_lo']}–{ml['r5f_sliced_auto_us_hi']} µs inside 1 ms deadline)",
        alpha=ramp(u, 0.0, 0.10),
        accent=GREEN,
    )

    draw_eq(ctx, eq_dir, "tcn_quant", W * 0.5, 244, scale=0.42, reveal=ramp(u, 0.08, 0.34), alpha=ramp(u, 0.06, 0.18), boxed=True, box_col=GREEN, max_w=1280)

    # Left: WCET Deadline Bar Comparison (Naive 2,520 us BLOWS 1,000 us vs 8-Stage Sliced 346-385 us!)
    a1 = ramp(u, 0.24, 0.38)
    draw_card(ctx, 80, 326, 960, 546, stroke_col=CARD_LINE, fill_col=(0.065, 0.088, 0.135), alpha=a1)
    draw_text(ctx, "500 MHz Bare-Metal Cortex-R5F 1 kHz Real-Time Budget", 560, 368, size=23, color=WHITE, alpha=a1, align="center", bold=True, family="DejaVu Sans")

    # Scale: 0 to 2800 us mapped across x = 125 .. 980
    x_lo, x_hi = 125.0, 965.0
    def us_to_x(us_v: float) -> float:
        return x_lo + (us_v / 2800.0) * (x_hi - x_lo)

    # Red vertical 1,000 us deadline line
    x_dl = us_to_x(1000.0)
    ctx.save()
    ctx.set_dash([8, 6])
    ctx.set_source_rgba(RED[0], RED[1], RED[2], 0.92 * a1)
    ctx.set_line_width(3.0)
    ctx.move_to(x_dl, 385); ctx.line_to(x_dl, 765); ctx.stroke()
    ctx.restore()
    draw_text(ctx, "1,000 µs Hard 1 kHz Deadline", x_dl + 12, 405, size=18, color=RED, alpha=a1, bold=True, family="DejaVu Sans")

    # Bar 1: Naive Synchronous (2,520 us — MISS!)
    b1 = ramp(u, 0.32, 0.48)
    draw_text(ctx, "Naive Sync (all 8 blocks in 1 tick)", 125, 458, size=20, color=WHITE, alpha=b1, bold=True, family="DejaVu Sans")
    w1 = (us_to_x(ml["r5f_naive_wcet_us"]) - x_lo) * b1
    ctx.set_source_rgba(RED[0], RED[1], RED[2], 0.88 * b1)
    ctx.rectangle(x_lo, 472, w1, 44); ctx.fill()
    draw_text(ctx, f"{ml['r5f_naive_wcet_us']:,} µs  (2.5× OVERRUN!)", x_lo + 16, 502, size=21, color=WHITE, alpha=b1, bold=True, family="DejaVu Sans Mono")

    # Bar 2: 8-Stage Time-Sliced Passive (346-348 us)
    b2 = ramp(u, 0.48, 0.64)
    draw_text(ctx, "8-Stage Sliced TCN (1 block / ms)", 125, 578, size=20, color=WHITE, alpha=b2, bold=True, family="DejaVu Sans")
    w2 = (us_to_x(ml["r5f_sliced_passive_us_hi"]) - x_lo) * b2
    ctx.set_source_rgba(GREEN[0], GREEN[1], GREEN[2], 0.92 * b2)
    ctx.rectangle(x_lo, 592, w2, 44); ctx.fill()
    draw_text(ctx, f"{ml['r5f_sliced_passive_us_lo']}–{ml['r5f_sliced_passive_us_hi']} µs  (7.0× faster · PASS!)", x_lo + w2 + 16, 622, size=21, color=GREEN, alpha=b2, bold=True, family="DejaVu Sans Mono")

    # Bar 3: Autonomous SelfCal + GN + Sliced TCN (356-385 us)
    b3 = ramp(u, 0.58, 0.74)
    draw_text(ctx, "Full Autonomous SelfCal + GN + TCN", 125, 692, size=20, color=WHITE, alpha=b3, bold=True, family="DejaVu Sans")
    w3 = (us_to_x(ml["r5f_sliced_auto_us_hi"]) - x_lo) * b3
    ctx.set_source_rgba(TEAL[0], TEAL[1], TEAL[2], 0.92 * b3)
    ctx.rectangle(x_lo, 706, w3, 44); ctx.fill()
    draw_text(ctx, f"{ml['r5f_sliced_auto_us_lo']}–{ml['r5f_sliced_auto_us_hi']} µs  (>61% headroom!)", x_lo + w3 + 16, 736, size=21, color=TEAL, alpha=b3, bold=True, family="DejaVu Sans Mono")

    # 8-stage slice boxes along bottom of card
    a_sl = ramp(u, 0.52, 0.68)
    for k in range(8):
        sx = 125 + k * 106
        active_k = (int(t * 4.0) % 8) == k
        draw_card(ctx, sx, 792, 96, 54, stroke_col=YELLOW if active_k else BLUE, fill_col=(0.14, 0.24, 0.34) if active_k else CARD_BG, alpha=a_sl, r=8, lw=2.0, glow=active_k)
        draw_text(ctx, f"Blk {k}", sx + 48, 826, size=17, color=YELLOW if active_k else WHITE, alpha=a_sl, align="center", bold=True, family="DejaVu Sans Mono")

    # Right: Gate 1 Quantization Parity & Silicon Bring-Up Fixes
    a2 = ramp(u, 0.66, 0.80)
    draw_card(ctx, 1080, 326, 765, 546, stroke_col=GREEN, alpha=a2, glow=True)
    draw_text(ctx, "Gate 1 Live Silicon Sign-Off", 1462, 370, size=25, color=GREEN, alpha=a2, align="center", bold=True, family="DejaVu Sans")
    items = [
        ("Quantization Parity:", f"INT8 = {ml['tcn_int8_rms_dph']:.2f} vs FP32 = {ml['tcn_fp32_rms_dph']:.2f} dph", WHITE),
        ("ADEV BI Loss:", f"{ml['int8_bi_degradation_dph']:.3f} dph · {ml['int8_c99_max_lsb_err']}-LSB C99 ({ml['int8_c99_steps']} steps)", YELLOW),
        ("Zero Heap / libm:", "Static 152 KB text + 122 KB BSS in R5F DDR", WHITE),
        ("Vitis Trap Fixed:", "Overrode hidden -O0 default → -O2", GOLD),
        ("TTC3 Wrap Fixed:", f"32-bit rollover @ {ml['r5f_ttc3_wrap_s']:.2f} s → modular diff", GOLD),
        ("Cold Bring-Up:", f"{ml['r5f_bringup_ms']} ms IDLE → FTR_ACTIVE autonomous lock", TEAL),
        ("Live Endurance:", f"> {ml['r5f_endurance_s']} s (~4 wraps), 0 hangs, 0 faults (PASS)", GREEN),
    ]
    for i, (k, v, col) in enumerate(items):
        ai = ramp(u, 0.68 + i * 0.03, 0.78 + i * 0.03)
        y0 = 428 + i * 60
        draw_text(ctx, k, 1115, y0, size=19, color=BLUE, alpha=ai, bold=True, family="DejaVu Sans")
        draw_text(ctx, v, 1345, y0, size=19, color=col, alpha=ai, bold=(i in (1, 5, 6)), family="DejaVu Sans")


def scene_ch11_01_triad_200mhz(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    tr = data["metrics"]["triad_200mhz"]
    tm = tr["timing"]
    ut = tr["util"]
    v4 = data["metrics"]["stage1_v4_silicon"]

    draw_header(
        ctx,
        f"{tm['clk_max_mhz']:.0f} MHz Lockstep 3-Axis DRG Triad Silicon",
        f"AXI-DMA MM2S/S2MM streaming · {tr['rt_speedup_x']:.2f}× real-time (99.7% HW ceiling) · {tm['tns_failing']}/{tm['tns_total']:,} failing endpoints",
        alpha=ramp(u, 0.0, 0.10),
        accent=BLUE,
    )

    # Left: Lockstep 3-Axis Triad + MM2S / S2MM DMA Architecture
    a1 = ramp(u, 0.06, 0.20)
    draw_card(ctx, 80, 215, 920, 655, stroke_col=BLUE, fill_col=(0.065, 0.095, 0.145), alpha=a1, lw=2.4)
    draw_text(ctx, f"XCZU1CG PL @ {tm['clk_max_mhz']:.0f} MHz (MMCM clk_wiz · 5.0 ns Period)", 540, 260, size=23, color=BLUE, alpha=a1, align="center", bold=True, family="DejaVu Sans")

    # MM2S input box
    draw_card(ctx, 115, 295, 225, 430, stroke_col=GOLD, alpha=a1, glow=True)
    draw_text(ctx, "AXI-DMA", 227, 365, size=24, color=GOLD, alpha=a1, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "MM2S", 227, 405, size=28, color=YELLOW, alpha=a1, align="center", bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, "3-Axis Rate", 227, 470, size=19, color=WHITE, alpha=a1, align="center", family="DejaVu Sans")
    draw_text(ctx, "Commands", 227, 500, size=19, color=WHITE, alpha=a1, align="center", family="DejaVu Sans")
    draw_text(ctx, "(ωx, ωy, ωz)", 227, 548, size=19, color=TEAL, alpha=a1, align="center", bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, "Lockstep", 227, 620, size=19, color=GREEN, alpha=a1, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "Zero-Tear!", 227, 652, size=19, color=GREEN, alpha=a1, align="center", bold=True, family="DejaVu Sans")

    # 3 Parallel DRG Axes
    axes = [("Axis X (Roll)", BLUE, 295), ("Axis Y (Pitch)", TEAL, 448), ("Axis Z (Yaw)", GREEN, 601)]
    for i, (name, col, ay) in enumerate(axes):
        ai = ramp(u, 0.14 + i * 0.08, 0.28 + i * 0.08)
        draw_arrow(ctx, 345, ay + 62, 410, ay + 62, color=GOLD, lw=3.2, alpha=ai)
        draw_card(ctx, 418, ay, 310, 124, stroke_col=col, alpha=ai, glow=True)
        draw_text(ctx, name, 573, ay + 46, size=23, color=col, alpha=ai, align="center", bold=True, family="DejaVu Sans")
        draw_text(ctx, "Plant + 4-Loop + SelfCal", 573, ay + 82, size=17, color=WHITE, alpha=ai, align="center", family="DejaVu Sans")
        draw_text(ctx, "PRNG + 52b RRW", 573, ay + 108, size=16, color=MUTED, alpha=ai, align="center", family="DejaVu Sans Mono")
        draw_arrow(ctx, 734, ay + 62, 796, ay + 62, color=col, lw=3.2, alpha=ai)

    # S2MM output box
    draw_card(ctx, 804, 295, 165, 430, stroke_col=PURPLE, alpha=a1, glow=True)
    draw_text(ctx, "S2MM", 886, 425, size=26, color=PURPLE, alpha=a1, align="center", bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, "Burst", 886, 470, size=22, color=WHITE, alpha=a1, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "DDR4 →", 886, 520, size=20, color=TEAL, alpha=a1, align="center", family="DejaVu Sans Mono")
    draw_text(ctx, "GbE UDP", 886, 558, size=20, color=BLUE, alpha=a1, align="center", bold=True, family="DejaVu Sans")

    draw_card(ctx, 115, 755, 854, 86, stroke_col=GREEN, alpha=ramp(u, 0.62, 0.78), glow=True)
    draw_text(
        ctx,
        f"15-Min 3-Axis Drive Captured in {tr['auto_wall_s']:.1f} s Wall Time = {tr['rt_speedup_x']:.2f}× Real-Time!",
        542, 807, size=22, color=YELLOW, alpha=ramp(u, 0.62, 0.78), align="center", bold=True, family="DejaVu Sans",
    )

    # Right: Vivado 2024.2 Post-Route Utilization & Timing Scorecard (Directly from .rpt!)
    a2 = ramp(u, 0.36, 0.50)
    draw_card(ctx, 1040, 215, 805, 655, stroke_col=GREEN, fill_col=(0.065, 0.088, 0.135), alpha=a2, glow=True)
    draw_text(ctx, "Vivado 2024.2 Post-Route Sign-Off (XCZU1CG)", 1442, 265, size=24, color=GREEN, alpha=a2, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, f"Scaled 1-Axis 100 MHz ({v4['rtl_dsps']} DSPs) → 3-Axis 200 MHz ({ut['dsps']} DSPs)", 1442, 304, size=19, color=MUTED, alpha=a2, align="center", family="DejaVu Sans")

    bars = [
        ("CLB LUTs", ut["luts"], ut["luts_avail"], ut["luts_pct"], BLUE, 0.42),
        ("CLB Registers (FF)", ut["ffs"], ut["ffs_avail"], ut["ffs_pct"], TEAL, 0.50),
        ("DSP48E2 Slices", ut["dsps"], ut["dsps_avail"], ut["dsps_pct"], GOLD, 0.58),
        ("Block RAM Tiles", ut["bram36"], ut["bram36_avail"], ut["bram36_pct"], PURPLE, 0.66),
    ]
    for i, (lbl, used, avail, pct, col, t0) in enumerate(bars):
        ai = ramp(u, t0, t0 + 0.12)
        y0 = 360 + i * 86
        draw_text(ctx, f"{lbl}:  {used:,} / {avail:,}  ({pct:.1f}%)", 1085, y0, size=20, color=WHITE, alpha=ai, bold=True, family="DejaVu Sans Mono")
        ctx.set_source_rgba(1, 1, 1, 0.10 * ai)
        ctx.rectangle(1085, y0 + 14, 710, 26); ctx.fill()
        ctx.set_source_rgba(col[0], col[1], col[2], 0.90 * ai)
        ctx.rectangle(1085, y0 + 14, 710.0 * (pct / 100.0) * ai, 26); ctx.fill()

    # Timing closure badge
    a_t = ramp(u, 0.72, 0.86)
    draw_card(ctx, 1085, 715, 710, 125, stroke_col=YELLOW, alpha=a_t, glow=True)
    draw_text(ctx, f"200 MHz Timing Closed: WNS = +{tm['wns_ns']:.3f} ns  |  WHS = +{tm['whs_ns']:.3f} ns", 1440, 764, size=22, color=YELLOW, alpha=a_t, align="center", bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, f"{tm['tns_failing']} / {tm['tns_total']:,} failing endpoints · All user constraints met ✓", 1440, 810, size=20, color=GREEN, alpha=a_t, align="center", bold=True, family="DejaVu Sans")


def scene_ch11_02_adev_7decade(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    ad = data["metrics"]["triad_200mhz"]["adev_7dec"]
    cons = ad["consumer_mems"]
    tact = ad["tactical_uncal_130"]
    selfc = ad["stage1_v4_selfcal"]

    draw_header(
        ctx,
        "Live 10-Min Silicon Soak & 7-Decade IEEE Std 952 ADEV",
        f"1 ms → 2.5 hr across all 3 tiers on XCZU1CG Triad · SelfCal hits {selfc['live_soak_min_dph']:.3f} dph live ({selfc['bi_emp_dph']:.3f} dph 10-hr BI)",
        alpha=ramp(u, 0.0, 0.10),
        accent=YELLOW,
    )

    # Left: Massive 7-decade log-log ADEV chart (real live_1khz + live_soak + fit curves!)
    pb = PlotBox(80, 215, 1185, 660, (1e-3, 1e4), (0.1, 1.5e4), title="7-Decade IEEE Std 952 Allan Deviation (Live 1 kHz + 10-Min Silicon Soak + 10-Hr Model)", xlabel="Averaging Time τ (s, 7 Decades: 1 ms → 2.5 hr)", ylabel="Allan Deviation (°/hr, Log)", logx=True, logy=True)
    a1 = ramp(u, 0.06, 0.18)
    pb.draw_axes(ctx, alpha=a1, xticks=[1e-3, 1e-2, 1e-1, 1, 10, 100, 1000, 1e4], yticks=[0.1, 1, 10, 100, 1000, 1e4])

    fr1 = ramp(u, 0.14, 0.50)
    fr2 = ramp(u, 0.28, 0.66)
    fr3 = ramp(u, 0.44, 0.86)

    # Dashed 7-decade IEEE fit curves
    pb.draw_curve(ctx, cons["fit_taus"], cons["fit_dph"], color=RED, lw=2.2, frac=fr1, alpha=0.55 * a1, dash=[7, 5])
    pb.draw_curve(ctx, tact["fit_taus"], tact["fit_dph"], color=GOLD, lw=2.2, frac=fr2, alpha=0.55 * a1, dash=[7, 5])
    pb.draw_curve(ctx, selfc["fit_taus"], selfc["fit_dph"], color=GREEN, lw=2.6, frac=fr3, alpha=0.65 * a1, dash=[7, 5])

    # Solid LIVE SILICON 1 kHz + 10-min soak curves!
    pb.draw_curve(ctx, cons["live_1khz_taus"], cons["live_1khz_dph"], color=RED, lw=3.2, frac=fr1, alpha=a1)
    pb.draw_curve(ctx, cons["live_soak_taus"], cons["live_soak_dph"], color=RED, lw=3.6, frac=fr1, alpha=a1, markers=True)

    pb.draw_curve(ctx, tact["live_1khz_taus"], tact["live_1khz_dph"], color=GOLD, lw=3.2, frac=fr2, alpha=a1)
    pb.draw_curve(ctx, tact["live_soak_taus"], tact["live_soak_dph"], color=GOLD, lw=3.6, frac=fr2, alpha=a1, markers=True)

    pb.draw_curve(ctx, selfc["live_1khz_taus"], selfc["live_1khz_dph"], color=GREEN, lw=3.6, frac=fr3, alpha=a1, glow=True)
    pb.draw_curve(ctx, selfc["live_soak_taus"], selfc["live_soak_dph"], color=GREEN, lw=4.2, frac=fr3, alpha=a1, markers=True, glow=True)

    # Highlight SelfCal live soak minimum dot!
    pxm, pym = pb.map_pt(selfc["live_soak_tau_min_s"], selfc["live_soak_min_dph"])
    a_d = ramp(u, 0.68, 0.82)
    ctx.set_source_rgba(YELLOW[0], YELLOW[1], YELLOW[2], 0.30 * a_d)
    ctx.arc(pxm, pym, 18, 0, 2 * math.pi); ctx.fill()
    ctx.set_source_rgba(YELLOW[0], YELLOW[1], YELLOW[2], a_d)
    ctx.arc(pxm, pym, 8, 0, 2 * math.pi); ctx.fill()
    draw_text(ctx, f"Live 10-min Soak Min: {selfc['live_soak_min_dph']:.3f} dph @ {selfc['live_soak_tau_min_s']:.1f} s", pxm - 30, pym + 44, size=18, color=YELLOW, alpha=a_d, align="center", bold=True, family="DejaVu Sans Mono")

    draw_text(ctx, f"Consumer MEMS ({cons['bi_emp_dph']:.1f} dph BI)", 915, 395, size=19, color=RED, alpha=ramp(u, 0.30, 0.44), bold=True, family="DejaVu Sans")
    draw_text(ctx, f"Uncal Tactical ({tact['bi_emp_dph']:.1f} dph BI)", 915, 520, size=19, color=GOLD, alpha=ramp(u, 0.44, 0.58), bold=True, family="DejaVu Sans")
    draw_text(ctx, f"Stage 1 v4 SelfCal ({selfc['bi_emp_dph']:.3f} dph BI!)", 845, 675, size=20, color=GREEN, alpha=ramp(u, 0.64, 0.78), bold=True, family="DejaVu Sans")

    # Right: 3-Tier Live Silicon Specs Table
    a2 = ramp(u, 0.34, 0.50)
    tiers = [
        ("Consumer MEMS", RED, f"ARW: {cons['arw_live']:.2f} °/√hr", f"Live min: {cons['live_soak_min_dph']:.1f} dph", f"10-hr BI: {cons['bi_emp_dph']:.1f} dph", 0.34),
        ("Uncal Tactical 130", GOLD, f"ARW: {tact['arw_live']:.3f} °/√hr", f"Live min: {tact['live_soak_min_dph']:.2f} dph", f"10-hr BI: {tact['bi_emp_dph']:.1f} dph", 0.48),
        ("Stage 1 v4 SelfCal", GREEN, f"ARW: {selfc['arw_live']:.4f} °/√hr", f"Live min: {selfc['live_soak_min_dph']:.3f} dph", f"10-hr BI: {selfc['bi_emp_dph']:.3f} dph", 0.62),
    ]
    for i, (name, col, l1, l2, l3, t0) in enumerate(tiers):
        ai = ramp(u, t0, t0 + 0.14)
        y0 = 215 + i * 228
        draw_card(ctx, 1300, y0, 545, 204, stroke_col=col, alpha=ai, glow=(i == 2))
        draw_text(ctx, name, 1572, y0 + 44, size=24, color=col, alpha=ai, align="center", bold=True, family="DejaVu Sans")
        draw_text(ctx, l1, 1340, y0 + 96, size=20, color=WHITE, alpha=ai, family="DejaVu Sans Mono")
        draw_text(ctx, l2, 1340, y0 + 134, size=20, color=YELLOW if i == 2 else MUTED, alpha=ai, bold=(i == 2), family="DejaVu Sans Mono")
        draw_text(ctx, l3, 1340, y0 + 172, size=21, color=col, alpha=ai, bold=True, family="DejaVu Sans Mono")


def scene_ch12_01_ins_missions(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    hm = data["metrics"]["hil_missions"]
    o2 = hm["oracles"]["oracle2_schuler"]
    sc = hm["schuler_curve"]
    auto = hm["auto"]
    walk = hm["walk"]
    f737 = hm["flight737"]
    bqm = hm["bqm"]

    draw_header(
        ctx,
        "Oracles 1–6 PASS: Kinematics, Schuler & Live-Silicon INS",
        "From 84.45-min spherical Schuler & 5.2 cm ZUPT walk to Malibu Canyon, 737-800 & 7g BQM-167A missile",
        alpha=ramp(u, 0.0, 0.10),
        accent=GREEN,
    )

    # Top-left: Real 84.45-min WGS-84 Schuler Curve!
    p1 = PlotBox(80, 210, 860, 315, (0, float(sc["t_min"][-1])), (-5, float(max(sc["err_exact_km"])) * 1.15), title=f"Oracle 2: 3D Spherical Schuler ({o2['period_min']:.2f} min · {o2['rel_rms_err_pct']:.4f}% RMS)", xlabel="Time (min)", ylabel="Pos Err (km)")
    a1 = ramp(u, 0.08, 0.20)
    p1.draw_axes(ctx, alpha=a1)
    fr1 = ramp(u, 0.12, 0.44)
    p1.draw_curve(ctx, sc["t_min"], sc["err_exact_km"], color=YELLOW, lw=3.8, frac=fr1, alpha=a1, dash=[8, 5])
    p1.draw_curve(ctx, sc["t_min"], sc["err_num_km"], color=BLUE, lw=3.2, frac=fr1, alpha=a1, glow=True)
    draw_eq(ctx, eq_dir, "schuler_eq", 335, 315, scale=0.38, reveal=ramp(u, 0.16, 0.36), alpha=a1, boxed=True, box_col=YELLOW, max_w=380)

    # Bottom-left: Real Live-Silicon Malibu Canyon -> Lost Hills 17.28 km Auto Drive Trajectory!
    tp = np.array(auto["truth_pos"]) / 1000.0
    cp = np.array(auto["consumer_pos"]) / 1000.0
    sp = np.array(auto["selfcal_pos"]) / 1000.0
    xmin = float(min(np.min(tp[:, 0]), np.min(cp[:, 0]), np.min(sp[:, 0]))) - 0.6
    xmax = float(max(np.max(tp[:, 0]), np.max(cp[:, 0]), np.max(sp[:, 0]))) + 0.6
    ymin = float(min(np.min(tp[:, 1]), np.min(cp[:, 1]), np.min(sp[:, 1]))) - 0.6
    ymax = float(max(np.max(tp[:, 1]), np.max(cp[:, 1]), np.max(sp[:, 1]))) + 0.6
    p2 = PlotBox(80, 550, 860, 325, (xmin, xmax), (ymin, ymax), title=f"Mission B (Live Silicon): Malibu Canyon {auto['dist_km']:.2f} km ({auto['gain_x']:.1f}× Gain!)", xlabel="East (km)", ylabel="North (km)")
    a2 = ramp(u, 0.44, 0.56)
    p2.draw_axes(ctx, alpha=a2)
    fr2 = ramp(u, 0.48, 0.84)
    p2.draw_curve(ctx, tp[:, 0], tp[:, 1], color=WHITE, lw=2.2, frac=fr2, alpha=0.8 * a2, dash=[7, 5])
    p2.draw_curve(ctx, cp[:, 0], cp[:, 1], color=RED, lw=2.8, frac=fr2, alpha=a2)
    p2.draw_curve(ctx, sp[:, 0], sp[:, 1], color=GREEN, lw=3.8, frac=fr2, alpha=a2, glow=True)
    draw_text(ctx, f"Consumer: {auto['consumer_ekf_m']:,.0f} m err", 330, 642, size=18, color=RED, alpha=ramp(u, 0.60, 0.74), align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, f"SelfCal: {auto['selfcal_ekf_m']:.1f} m ({auto['selfcal_drift_pct']:.2f}%)", 330, 674, size=19, color=GREEN, alpha=ramp(u, 0.64, 0.78), align="center", bold=True, family="DejaVu Sans")

    # Right: 6-Oracle Verification Scorecard Table
    a3 = ramp(u, 0.16, 0.30)
    draw_card(ctx, 980, 210, 865, 665, stroke_col=GREEN, fill_col=(0.065, 0.088, 0.135), alpha=a3, glow=True)
    draw_text(ctx, "Independent Navigation Oracles (6 / 6 PASS)", 1412, 258, size=25, color=GREEN, alpha=a3, align="center", bold=True, family="DejaVu Sans")

    rows = [
        ("Oracle 1 · SO(3)×ℝ³", "6.55e-11 m · 3.49e-12° closure", "EXACT", BLUE, 0.14),
        ("Oracle 2 · Schuler", f"T = {o2['period_min']:.2f} min ({o2['rel_rms_err_pct']:.4f}% RMS)", "PASS", YELLOW, 0.24),
        ("Oracle 3 · Live Walk", f"{walk['consumer_ol_m']:.0f} → {walk['selfcal_ol_m']:.2f} m OL · {walk['selfcal_zupt_cm']:.1f} cm ZUPT", f"{walk['gain_x']:.1f}×", GREEN, 0.38),
        ("Oracle 4 · Live Auto", f"{auto['dist_km']:.1f} km Malibu → {auto['selfcal_ekf_m']:.1f} m ({auto['selfcal_drift_pct']:.2f}%)", f"{auto['gain_x']:.1f}×", TEAL, 0.52),
        ("Oracle 5 · 737-800", f"{f737['dist_km']:.0f} km flight → {f737['selfcal_ins_end_km']:.1f} km pure INS", f"{f737['gain_x']:.0f}×", BLUE, 0.68),
        ("Oracle 6 · BQM-167A", f"{bqm['max_load_g']:.0f}g {bqm['dist_km']:.0f} km missile → {bqm['selfcal_ins_end_m']:.1f} m ({bqm['selfcal_drift_pct']:.2f}%)", f"{bqm['gain_x']:,.0f}×", PURPLE, 0.78),
    ]
    for i, (title, detail, badge, col, t0) in enumerate(rows):
        ai = ramp(u, t0, t0 + 0.12)
        y0 = 292 + i * 94
        draw_card(ctx, 1012, y0, 800, 78, stroke_col=col, alpha=ai)
        draw_text(ctx, title, 1035, y0 + 32, size=20, color=col, alpha=ai, bold=True, family="DejaVu Sans")
        draw_text(ctx, detail, 1035, y0 + 62, size=18, color=WHITE, alpha=ai, family="DejaVu Sans Mono")
        draw_text(ctx, badge, 1790, y0 + 50, size=24, color=YELLOW if i >= 2 else GREEN, alpha=ai, align="right", bold=True, family="DejaVu Sans Mono")


def scene_ch12_02_pleiades_mci(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    st = data["metrics"]["hil_missions"]["startracker"]
    o7 = data["metrics"]["hil_missions"]["oracles"]["oracle7_mci_psf"]

    draw_header(
        ctx,
        "Oracle 7: Live Silicon Pleiades (M45) Star-Tracker MCI",
        f"Real J2000 Hipparcos stars · SO(3) LM q_I→C ({st['cal_init_err_deg']:.2f}° → {st['cal_final_err_deg']:.3f}°) · 64-frame live Triad captures",
        alpha=ramp(u, 0.0, 0.10),
        accent=TEAL,
    )

    draw_eq(ctx, eq_dir, "mci_eq", W * 0.5, 240, scale=0.41, reveal=ramp(u, 0.06, 0.28), alpha=ramp(u, 0.04, 0.16), boxed=True, box_col=TEAL, max_w=1320)

    # 2x2 Grid of REAL 96x96 Parula PSF comparisons across ALL 4 live-silicon vibration regimes!
    panels = [
        (
            "quiet",
            "1. Quiet Hold (0 dps)",
            "tactical_img",
            "Uncal 130 dph",
            f"FWHM {st['modes']['quiet']['tactical_metrics']['fwhm_major_px']:.2f} px",
            f"SelfCal: {st['modes']['quiet']['selfcal_metrics']['fwhm_major_px']:.2f} px · SNR {st['modes']['quiet']['selfcal_metrics']['peak_snr']:,.0f}",
            BLUE,
            0.22,
        ),
        (
            "vib",
            f"2. Tripod Vib ({o7['vib_snr_gain']:.2f}× SNR)",
            "consumer_img",
            "Consumer MEMS",
            f"FWHM {st['modes']['vib']['consumer_metrics']['fwhm_major_px']:.1f} px",
            f"SelfCal: {st['modes']['vib']['selfcal_metrics']['fwhm_major_px']:.2f} px · {st['modes']['vib']['selfcal_metrics']['centroid_err_px']:.3f} px err",
            GREEN,
            0.38,
        ),
        (
            "airplane",
            f"3. Airplane 7.2 dps ({o7['airplane_snr_gain']:.2f}× SNR)",
            "consumer_img",
            "Consumer MEMS",
            f"FWHM {st['modes']['airplane']['consumer_metrics']['fwhm_major_px']:.2f} px",
            f"SelfCal: {st['modes']['airplane']['selfcal_metrics']['fwhm_major_px']:.2f} px · SNR {st['modes']['airplane']['selfcal_metrics']['peak_snr']:.0f}",
            YELLOW,
            0.56,
        ),
        (
            "heli",
            f"4. Helicopter 18.3 dps ({o7['heli_snr_gain']:.2f}× SNR)",
            "consumer_img",
            "Consumer MEMS",
            f"FWHM {st['modes']['heli']['consumer_metrics']['fwhm_major_px']:.1f} px!",
            f"SelfCal: {st['modes']['heli']['selfcal_metrics']['fwhm_major_px']:.2f} px · SNR {st['modes']['heli']['selfcal_metrics']['peak_snr']:.0f}",
            PURPLE,
            0.72,
        ),
    ]

    for idx, (mkey, title, bad_img_k, bad_lbl, bad_stat, good_stat, col, t0) in enumerate(panels):
        ai = ramp(u, t0, t0 + 0.14)
        gx = 80 + (idx % 2) * 900
        gy = 314 + (idx // 2) * 290
        draw_card(ctx, gx, gy, 860, 272, stroke_col=col, fill_col=(0.065, 0.088, 0.135), alpha=ai, glow=(idx >= 2))
        draw_text(ctx, title, gx + 430, gy + 34, size=22, color=col, alpha=ai, align="center", bold=True, family="DejaVu Sans")

        mv = st["modes"][mkey]
        # Zoom 56x56 crop centered on brightest Pleiades star (row ~41, col ~40) so PSF vs smear shines vividly!
        bad_crop = np.asarray(mv[bad_img_k])[13:69, 12:68]
        good_crop = np.asarray(mv["selfcal_img"])[13:69, 12:68]
        draw_parula_image(ctx, f"st_{mkey}_bad_z", bad_crop, gx + 42, gy + 48, 176, 176, alpha=ai, border_col=RED, log_stretch=28.0)
        draw_text(ctx, bad_lbl, gx + 130, gy + 248, size=16, color=RED, alpha=ai, align="center", bold=True, family="DejaVu Sans")
        draw_text(ctx, bad_stat, gx + 248, gy + 114, size=18, color=RED, alpha=ai, bold=True, family="DejaVu Sans Mono")

        draw_arrow(ctx, gx + 242, gy + 144, gx + 394, gy + 144, color=TEAL, lw=3.2, alpha=ai)
        draw_text(ctx, "Stage 1 v4", gx + 318, gy + 182, size=17, color=GREEN, alpha=ai, align="center", bold=True, family="DejaVu Sans")
        draw_text(ctx, "Triad MCI", gx + 318, gy + 206, size=16, color=TEAL, alpha=ai, align="center", family="DejaVu Sans")

        draw_parula_image(ctx, f"st_{mkey}_good_z", good_crop, gx + 416, gy + 48, 176, 176, alpha=ai, border_col=GREEN, log_stretch=28.0)
        draw_text(ctx, "Stage 1 v4 SelfCal", gx + 504, gy + 248, size=16, color=GREEN, alpha=ai, align="center", bold=True, family="DejaVu Sans")

        draw_text(ctx, "Live XCZU1CG:", gx + 616, gy + 104, size=16, color=MUTED, alpha=ai, family="DejaVu Sans")
        for li, part in enumerate(good_stat.replace("SelfCal: ", "").split(" · ")):
            draw_text(ctx, part, gx + 616, gy + 138 + li * 34, size=19, color=YELLOW if li == 1 else GREEN, alpha=ai, bold=True, family="DejaVu Sans Mono")


def scene_ch12_03_shipped_finale(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    v4 = data["metrics"]["stage1_v4_silicon"]
    gn = data["metrics"]["r5f_gn_lms"]
    ml = data["metrics"]["gpu_ml_and_r5f_int8"]
    tr = data["metrics"]["triad_200mhz"]

    fade_grid = 1.0 - ramp(u, 0.68, 0.78)
    if fade_grid > 0.01:
        draw_header(
            ctx,
            "Stage 1: Gyro-Land — Complete Shipped Scorecard",
            "Every milestone verified on live Avnet ZUBoard 1CG (XCZU1CG) silicon",
            alpha=ramp(u, 0.0, 0.10) * fade_grid,
            accent=GREEN,
        )
        tiles = [
            ("1. Physics & SelfCal", "n=2 Wineglass · PI (no D)", "39× TOB · 2×2 Sign Proof", BLUE, 0.04),
            ("2. Stage 1 v4 Single-Axis", f"{v4['demo1_suppression_x']:.1f}× HW TEMPCO", f"0.0000 Freeze · {v4['demo3_quieter_x']:.0f}× MR", TEAL, 0.14),
            ("3. R5F GN + LMS", f"GN: {gn['gn_init_split_hz']:.1f} Hz → {gn['gn_final_split_mhz']:.2f} mHz", f"−{gn['lms_fund_supp_db']:.1f} dB LMS · 0.0 ms lag", YELLOW, 0.24),
            ("4. Gate 1 INT8 TCN", f"0-LSB C99 · {ml['r5f_sliced_passive_us_lo']}–{ml['r5f_sliced_auto_us_hi']} µs", f"7.0× WCET · {ml['r5f_bringup_ms']} ms lock", PURPLE, 0.34),
            ("5. 200 MHz 3-Axis Triad", f"+{tr['timing']['wns_ns']:.3f} ns WNS · 174 DSPs", f"{tr['rt_speedup_x']:.2f}× RT · 7-Dec ADEV", GOLD, 0.44),
            ("6. 7 / 7 HIL Oracles", "Walk 5.2 cm · Auto 82.7 m", "Pleiades M45 Air & Heli ✓", GREEN, 0.54),
        ]
        for i, (title, l1, l2, col, t0) in enumerate(tiles):
            ai = ramp(u, t0, t0 + 0.10) * fade_grid
            tx = 85 + (i % 3) * 600
            ty = 230 + (i // 3) * 320
            draw_card(ctx, tx, ty, 560, 275, stroke_col=col, alpha=ai, glow=True)
            draw_text(ctx, title, tx + 280, ty + 62, size=26, color=col, alpha=ai, align="center", bold=True, family="DejaVu Sans")
            draw_text(ctx, l1, tx + 280, ty + 145, size=27, color=WHITE, alpha=ai, align="center", bold=True, family="DejaVu Sans Mono")
            draw_text(ctx, l2, tx + 280, ty + 208, size=22, color=YELLOW if i == 5 else MUTED, alpha=ai, align="center", bold=(i == 5), family="DejaVu Sans")

    a_end = ramp(u, 0.74, 0.86)
    if a_end > 0.01:
        draw_ring_n2(ctx, W * 0.5, 355, 145, 22 * math.sin(t * 2.5), 0.0, rot_angle=t * 0.25, n_electrodes=32, ring_color=TEAL, alpha=a_end)
        draw_text(ctx, "STAGE 1: GYRO-LAND — SHIPPED", W * 0.5, 610, size=58, color=GREEN, alpha=a_end, align="center", bold=True)
        draw_text(
            ctx,
            "Wineglass Physics → Autonomous R5F INT8 TCN → 200 MHz 3-Axis Silicon → 7/7 Oracles PASS",
            W * 0.5, 675, size=25, color=BLUE, alpha=a_end, align="center", family="DejaVu Sans",
        )
        draw_card(ctx, W * 0.5 - 370, 738, 740, 114, stroke_col=YELLOW, alpha=a_end, glow=True)
        draw_text(ctx, "NEXT FRONTIER:  STAGE 2 — RF & RADAR DSP", W * 0.5, 807, size=31, color=YELLOW, alpha=a_end, align="center", bold=True, family="DejaVu Sans")
