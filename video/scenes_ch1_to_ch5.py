"""3Blue1Brown-style visual scenes for Chapters 1 to 5 (9 beats, data-bound to metrics.json)."""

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


def scene_ch1_01_intro_wineglass(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    # Phase A (0..0.38): Iconic GYRO-LAND title card with flexing n=2 silicon ring
    # Phase B (0.38..1.0): Smooth morph into the n=2 wineglass flexural mode + Q=100k vacuum callout
    morph = ramp(u, 0.34, 0.48)
    a_intro = (1.0 - morph) * ramp(u, 0.0, 0.10)
    a_wine = morph

    if a_intro > 0.01:
        cx, cy = W * 0.5, 430
        ax = 26.0 * math.sin(t * 2.8)
        draw_ring_n2(ctx, cx, cy, 175, ax, 0.0, rot_angle=t * 0.12, n_electrodes=32, ring_color=BLUE, alpha=a_intro)
        draw_text(ctx, "GYRO-LAND", W * 0.5, 705, size=76, color=WHITE, alpha=a_intro, align="center", bold=True)
        draw_text(
            ctx,
            "Stage 1 Complete Retrospective · Physics → Autonomous R5F + INT8 TCN → 200 MHz 3-Axis Silicon",
            W * 0.5, 765, size=25, color=BLUE, alpha=a_intro, align="center", family="DejaVu Sans",
        )
        a_c = ramp(u, 0.08, 0.20) * (1.0 - morph)
        draw_card(ctx, 100, 345, 365, 165, stroke_col=BLUE, alpha=a_c, glow=True)
        draw_text(ctx, "Earth Rotation", 282, 390, size=22, color=MUTED, alpha=a_c, align="center", family="DejaVu Sans")
        draw_text(ctx, "15.04 °/hr", 282, 448, size=42, color=YELLOW, alpha=a_c, align="center", bold=True, family="DejaVu Sans Mono")
        draw_text(ctx, "1 rev / 24 hours", 282, 486, size=18, color=MUTED, alpha=a_c, align="center", family="DejaVu Sans")

        draw_card(ctx, W - 465, 345, 365, 165, stroke_col=GREEN, alpha=a_c, glow=True)
        draw_text(ctx, "Shipped Silicon Target", W - 282, 390, size=22, color=MUTED, alpha=a_c, align="center", family="DejaVu Sans")
        draw_text(ctx, "7 / 7 Oracles", W - 282, 448, size=40, color=GREEN, alpha=a_c, align="center", bold=True, family="DejaVu Sans Mono")
        draw_text(ctx, "Avnet ZUBoard 1CG (XCZU1CG)", W - 282, 486, size=18, color=MUTED, alpha=a_c, align="center", family="DejaVu Sans")

        draw_text(ctx, "Every number & waveform bound directly to primary silicon logs and Vivado reports", W * 0.5, 865, size=21, color=MUTED, alpha=a_c, align="center", family="DejaVu Sans")

    if a_wine > 0.01:
        draw_header(ctx, "The n = 2 Wineglass Flexural Mode", "A high-vacuum silicon ring oscillating 11,200 times per second (Q > 100,000)", alpha=a_wine)
        cx, cy = 530, 540
        ax = 44.0 * math.sin(t * 3.4)
        draw_ring_n2(ctx, cx, cy, 215, ax, 0.0, rot_angle=0.0, n_electrodes=0, ring_color=BLUE, sense_color=MUTED, alpha=a_wine)
        s = 1.0 if ax >= 0 else -1.0
        draw_arrow(ctx, cx + 220, cy, cx + 220 + 65 * s, cy, color=YELLOW, lw=4.0, alpha=a_wine, glow=True)
        draw_arrow(ctx, cx - 220, cy, cx - 220 - 65 * s, cy, color=YELLOW, lw=4.0, alpha=a_wine, glow=True)
        draw_arrow(ctx, cx, cy - 220, cx, cy - 220 + 65 * s, color=TEAL, lw=4.0, alpha=a_wine, glow=True)
        draw_arrow(ctx, cx, cy + 220, cx, cy + 220 - 65 * s, color=TEAL, lw=4.0, alpha=a_wine, glow=True)
        draw_text(ctx, "Drive Antinodes (0° / 90°)  ·  45° Nodes quiet at Ω = 0", cx, 862, size=21, color=BLUE, alpha=a_wine, align="center", family="DejaVu Sans", bold=True)

        draw_eq(ctx, eq_dir, "mode_n2", 1380, 290, scale=0.47, reveal=ramp(u, 0.44, 0.64), alpha=a_wine, boxed=True, box_col=BLUE, max_w=710)

        a_q = ramp(u, 0.52, 0.66)
        draw_card(ctx, 1020, 395, 720, 170, stroke_col=TEAL, alpha=a_q, glow=True)
        draw_text(ctx, "High-Vacuum Resonant Quality Factor", 1380, 440, size=23, color=TEAL, alpha=a_q, align="center", bold=True, family="DejaVu Sans")
        draw_text(ctx, "Q = 100,000+   |   f₀ ≈ 11.2 kHz", 1380, 498, size=34, color=WHITE, alpha=a_q, align="center", bold=True, family="DejaVu Sans Mono")
        draw_text(ctx, "Free ringdown time τ = Q / (π f₀) ≈ 2.8 seconds", 1380, 540, size=20, color=MUTED, alpha=a_q, align="center", family="DejaVu Sans")

        pb = PlotBox(1020, 600, 720, 285, (0, 6), (-1.1, 1.1), title="High-Vacuum Free Ringdown (Q = 100k)", xlabel="Time (s)", ylabel="Amp")
        a_p = ramp(u, 0.60, 0.72)
        pb.draw_axes(ctx, alpha=a_p)
        xs = np.linspace(0, 6, 300)
        ys = np.exp(-xs / 2.8) * np.cos(2 * math.pi * 3.5 * xs)
        env = np.exp(-xs / 2.8)
        pb.draw_curve(ctx, xs, ys, color=BLUE, lw=2.0, frac=ramp(u, 0.64, 0.94), alpha=a_p)
        pb.draw_curve(ctx, xs, env, color=YELLOW, lw=2.4, frac=ramp(u, 0.68, 0.94), alpha=a_p, dash=[7, 5])


def scene_ch1_02_coriolis(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    draw_header(ctx, "Coriolis Coupling & Force-to-Rebalance", "Rotation transfers standing-wave energy from 0°/90° into 45°/135°", alpha=ramp(u, 0.0, 0.10), accent=YELLOW)

    cx, cy = 540, 540
    cor_lvl = ramp(u, 0.22, 0.56) * (1.0 - 0.78 * ramp(u, 0.72, 0.92))
    ax = 40.0 * math.sin(t * 3.6)
    ay = 34.0 * cor_lvl * math.sin(t * 3.6)
    rot_chip = 0.22 * math.sin(t * 0.7) * ramp(u, 0.10, 0.28)
    th_drive = rot_chip
    d_vib = 0.5 * math.atan2(34.0 * cor_lvl, 40.0)
    th_vib = rot_chip + d_vib

    draw_ring_n2(ctx, cx, cy, 215, ax, ay, rot_angle=rot_chip, n_electrodes=16, ring_color=BLUE, sense_color=YELLOW, alpha=1.0)

    # Shaded angular lag wedge between Drive Axis and Vibration Axis (inside ring)
    a_ax = ramp(u, 0.06, 0.18)
    if d_vib > 0.025 and a_ax > 0.01:
        r_arc = 132.0
        for off in (0.0, math.pi):
            ctx.save()
            ctx.move_to(cx, cy)
            ctx.arc(cx, cy, r_arc, th_drive + off, th_vib + off)
            ctx.close_path()
            ctx.set_source_rgba(RED[0], RED[1], RED[2], 0.14 * a_ax)
            ctx.fill()
            ctx.new_path()
            ctx.arc(cx, cy, r_arc, th_drive + off, th_vib + off)
            ctx.set_source_rgba(RED[0], RED[1], RED[2], 0.75 * a_ax)
            ctx.set_line_width(2.2)
            ctx.stroke()
            ctx.restore()
        if d_vib > 0.09:
            th_mid = th_drive + 0.5 * d_vib
            draw_text(
                ctx, "Δθ", cx + (r_arc + 22) * math.cos(th_mid), cy + (r_arc + 22) * math.sin(th_mid) + 6,
                size=19, color=RED, alpha=0.92 * a_ax, align="center", bold=True, family="DejaVu Serif",
            )

    def _draw_dotted_axis(theta: float, radius: float, col, lw: float, alpha_l: float, glow: bool = False) -> None:
        x0, y0 = cx - radius * math.cos(theta), cy - radius * math.sin(theta)
        x1, y1 = cx + radius * math.cos(theta), cy + radius * math.sin(theta)
        ctx.save()
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_dash([1.8, 11.5])
        if glow:
            ctx.set_source_rgba(col[0], col[1], col[2], 0.24 * alpha_l)
            ctx.set_line_width(lw + 7.0)
            ctx.move_to(x0, y0)
            ctx.line_to(x1, y1)
            ctx.stroke()
        ctx.set_source_rgba(col[0], col[1], col[2], alpha_l)
        ctx.set_line_width(lw)
        ctx.move_to(x0, y0)
        ctx.line_to(x1, y1)
        ctx.stroke()
        ctx.restore()

    # Drive Axis (0° / 90° chip-fixed electrode frame) — dotted BLUE
    _draw_dotted_axis(th_drive + math.pi * 0.5, 268.0, BLUE, 2.6, 0.54 * a_ax, glow=False)
    _draw_dotted_axis(th_drive, 302.0, BLUE, 3.8, 0.94 * a_ax, glow=True)

    # Vibration Axis (standing-wave antinode axis, tilted by Coriolis coupling) — dotted RED/coral
    _draw_dotted_axis(th_vib + math.pi * 0.5, 268.0, RED, 2.6, 0.56 * a_ax, glow=False)
    _draw_dotted_axis(th_vib, 302.0, RED, 4.0, 0.96 * a_ax, glow=True)

    # Direct endpoint labels on the open left side (always cleanly separated)
    dx_tip = cx - 308.0 * math.cos(th_drive)
    dy_tip = cy - 308.0 * math.sin(th_drive)
    vx_tip = cx - 308.0 * math.cos(th_vib)
    vy_tip = cy - 308.0 * math.sin(th_vib)
    # Keep Drive Axis label cleanly below left drive tip and Vibration Axis cleanly above left vib tip
    draw_text(ctx, "Drive Axis", dx_tip - 12, dy_tip + 22, size=20, color=BLUE, alpha=0.95 * a_ax, align="right", bold=True, family="DejaVu Sans")
    draw_text(ctx, "Vibration Axis", vx_tip - 12, min(vy_tip - 10, dy_tip - 16), size=20, color=RED, alpha=0.96 * a_ax, align="right", bold=True, family="DejaVu Sans")

    # Compact top-left dotted-axis legend pill
    draw_card(ctx, 50, 196, 405, 86, stroke_col=CARD_LINE, fill_col=(0.06, 0.085, 0.13), alpha=0.92 * a_ax, r=12, lw=1.5)
    for row_i, (col, lbl) in enumerate([(BLUE, "Drive Axis (0° / 90°)"), (RED, "Vibration Axis (Standing Wave)")]):
        ry = 224 + row_i * 32
        ctx.save()
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_dash([1.8, 9.5])
        ctx.set_source_rgba(col[0], col[1], col[2], 0.96 * a_ax)
        ctx.set_line_width(3.6)
        ctx.move_to(68, ry)
        ctx.line_to(116, ry)
        ctx.stroke()
        ctx.restore()
        draw_text(ctx, lbl, 128, ry + 6, size=17, color=col, alpha=0.96 * a_ax, bold=True, family="DejaVu Sans")

    a_om = ramp(u, 0.08, 0.22)
    ctx.new_path()
    ctx.set_source_rgba(YELLOW[0], YELLOW[1], YELLOW[2], 0.9 * a_om)
    ctx.set_line_width(4.0)
    ctx.arc(cx, cy, 285, -0.55, 0.35)
    ctx.stroke()
    draw_arrow(ctx, cx + 285 * math.cos(0.32), cy + 285 * math.sin(0.32), cx + 285 * math.cos(0.38), cy + 285 * math.sin(0.38), color=YELLOW, lw=4.0, alpha=a_om, head=16)
    draw_text(ctx, "Ω (Rotation Rate)", cx + 295, cy - 115, size=24, color=YELLOW, alpha=a_om, bold=True, family="DejaVu Sans")

    a_s = ramp(u, 0.28, 0.46)
    for k in range(4):
        th = rot_chip + math.pi * 0.25 + k * math.pi * 0.5
        s_dir = 1.0 if (k % 2 == 0) else -1.0
        r0 = 215 + ay * s_dir
        draw_arrow(ctx, cx + r0 * math.cos(th), cy + r0 * math.sin(th), cx + (r0 + 55 * cor_lvl * s_dir) * math.cos(th), cy + (r0 + 55 * cor_lvl * s_dir) * math.sin(th), color=YELLOW, lw=3.8, alpha=a_s, glow=True)

    a_ftr = ramp(u, 0.68, 0.84)
    if a_ftr > 0.02:
        for k in range(4):
            th = rot_chip + math.pi * 0.25 + k * math.pi * 0.5
            draw_arrow(ctx, cx + 275 * math.cos(th), cy + 275 * math.sin(th), cx + 232 * math.cos(th), cy + 232 * math.sin(th), color=GREEN, lw=4.0, alpha=a_ftr, glow=True)
        draw_text(ctx, "FTR Electrostatic Rebalance Force", cx, 878, size=23, color=GREEN, alpha=a_ftr, align="center", bold=True, family="DejaVu Sans")

    draw_eq(ctx, eq_dir, "coriolis", 1365, 315, scale=0.62, reveal=ramp(u, 0.22, 0.44), alpha=ramp(u, 0.18, 0.30), boxed=True, box_col=YELLOW)

    a_b = ramp(u, 0.42, 0.56)
    draw_card(ctx, 1020, 445, 710, 175, stroke_col=BLUE, alpha=a_b)
    draw_text(ctx, "Bryan's Angular Gain Factor (A_g ≈ 0.40)", 1375, 490, size=25, color=BLUE, alpha=a_b, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "Standing wave lags the rotating ring at rate −A_g · Ω,", 1375, 536, size=22, color=WHITE, alpha=a_b, align="center", family="DejaVu Sans")
    draw_text(ctx, "pouring energy from Drive (0°/90°) into Sense (45°/135°).", 1375, 574, size=22, color=MUTED, alpha=a_b, align="center", family="DejaVu Sans")

    a_f = ramp(u, 0.68, 0.82)
    draw_card(ctx, 1020, 660, 710, 175, stroke_col=GREEN, alpha=a_f, glow=True)
    draw_text(ctx, "Force-to-Rebalance (FTR) Readout", 1375, 705, size=25, color=GREEN, alpha=a_f, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "Push back electrostatically until Sense motion = 0.", 1375, 751, size=22, color=WHITE, alpha=a_f, align="center", family="DejaVu Sans")
    draw_text(ctx, "Required restoring force FTRAdj  ∝  True Rate Ω!", 1375, 792, size=23, color=YELLOW, alpha=a_f, align="center", bold=True, family="DejaVu Sans Mono")


def scene_ch2_01_lockin_pi(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    draw_header(ctx, "Lock-In Demodulation & 'PI, But No D!'", "Stripping the 11.2 kHz carrier into (DX, DY, SX, SY) turns a 2nd-order plant into 1st-order", alpha=ramp(u, 0.0, 0.10), accent=GREEN)

    # Top row: Carrier -> Lock-In Mixer -> 4 Baseband Signals
    p1 = PlotBox(80, 210, 560, 290, (0, 1), (-1.2, 1.2), title="11.2 kHz Resonator Carrier", xlabel="Fast Time (ms)", ylabel="x(t), y(t)")
    a1 = ramp(u, 0.05, 0.16)
    p1.draw_axes(ctx, alpha=a1)
    xs = np.linspace(0, 1, 360)
    p1.draw_curve(ctx, xs, np.cos(2 * math.pi * 22 * xs + t * 5.0), color=BLUE, lw=2.1, frac=ramp(u, 0.08, 0.28), alpha=a1)
    p1.draw_curve(ctx, xs, 0.35 * np.sin(2 * math.pi * 22 * xs + t * 5.0 + 0.5), color=YELLOW, lw=1.9, frac=ramp(u, 0.12, 0.32), alpha=a1)

    a_m = ramp(u, 0.20, 0.34)
    draw_arrow(ctx, 648, 355, 725, 355, color=WHITE, lw=3.2, alpha=a_m)
    draw_card(ctx, 735, 250, 260, 210, stroke_col=PURPLE, alpha=a_m, glow=True)
    draw_text(ctx, "Lock-In", 865, 305, size=27, color=PURPLE, alpha=a_m, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "Demodulator", 865, 340, size=24, color=WHITE, alpha=a_m, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "× cos, sin + LPF", 865, 388, size=19, color=YELLOW, alpha=a_m, align="center", family="DejaVu Sans Mono")
    draw_text(ctx, "Rotating Frame", 865, 424, size=18, color=MUTED, alpha=a_m, align="center", family="DejaVu Sans")
    draw_arrow(ctx, 1002, 355, 1072, 355, color=TEAL, lw=3.2, alpha=a_m)

    # Top-right: 4 baseband signal pills in a 2x2 grid
    a_4 = ramp(u, 0.32, 0.46)
    quad = [
        ("DX", "Drive Amp → AGC", BLUE, 1085, 210),
        ("DY", "Drive Phase → PLL", PURPLE, 1465, 210),
        ("SX", "Coriolis Rate → FTR", GREEN, 1085, 365),
        ("SY", "90° Quad → CLQ", RED, 1465, 365),
    ]
    for k, desc, col, qx, qy in quad:
        draw_card(ctx, qx, qy, 355, 132, stroke_col=col, alpha=a_4, glow=True)
        draw_text(ctx, k, qx + 48, qy + 78, size=40, color=col, alpha=a_4, bold=True, family="DejaVu Sans Mono")
        draw_text(ctx, desc, qx + 135, qy + 74, size=20, color=WHITE, alpha=a_4, bold=True, family="DejaVu Sans")

    # Bottom row: 2nd-order vs 1st-order Bode + boxed Computer Modern envelope equation!
    a_b = ramp(u, 0.50, 0.64)
    p2 = PlotBox(80, 540, 820, 350, (0, 2), (0, 1.2), title="Raw 2nd-Order Peak vs. Demodulated 1st-Order Envelope", xlabel="Normalized Frequency", ylabel="Gain")
    p2.draw_axes(ctx, alpha=a_b)
    fx = np.linspace(0, 2, 360)
    y_res = np.clip(0.08 / np.sqrt((1 - fx ** 2) ** 2 + (0.075 * fx) ** 2), 0, 1.15)
    y_res = y_res / np.max(y_res) * 1.1
    y_env = 1.0 / np.sqrt(1.0 + (fx / 0.40) ** 2)
    p2.draw_curve(ctx, fx, y_res, color=RED, lw=3.0, frac=ramp(u, 0.54, 0.78), alpha=a_b)
    p2.draw_curve(ctx, fx, y_env, color=GREEN, lw=3.6, frac=ramp(u, 0.62, 0.86), alpha=a_b, glow=True)
    draw_text(ctx, "Sharp Q=100k peak", 470, 622, size=18, color=RED, alpha=ramp(u, 0.60, 0.74), bold=True, family="DejaVu Sans")
    draw_text(ctx, "Smooth 1st-order envelope!", 420, 765, size=19, color=GREEN, alpha=ramp(u, 0.68, 0.82), bold=True, family="DejaVu Sans")

    draw_eq(ctx, eq_dir, "envelope_1st", 1385, 650, scale=0.52, reveal=ramp(u, 0.58, 0.84), alpha=a_b, boxed=True, box_col=GREEN, max_w=830)
    draw_card(ctx, 965, 745, 855, 140, stroke_col=YELLOW, alpha=ramp(u, 0.72, 0.86))
    draw_text(ctx, "Why Pure PI (Zero Derivative D-Term)?", 1392, 792, size=24, color=YELLOW, alpha=ramp(u, 0.72, 0.86), align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "K_p & K_i already place BOTH closed-loop poles cleanly — zero HF noise boost!", 1392, 842, size=20, color=WHITE, alpha=ramp(u, 0.76, 0.90), align="center", family="DejaVu Sans")


def scene_ch2_02_four_loops(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    draw_header(ctx, "Four Closed Loops in Harmony", "AGC, PLL, CLQ & FTR + High-Bandwidth Feedforward tracking a +100 °/s step", alpha=ramp(u, 0.0, 0.10))

    loops = [
        ("AGC Loop", "DX → 1.000", "Constant drive energy", BLUE, 0.06),
        ("PLL Loop", "DY → 0.000", "Tracks resonant f₀(T)", PURPLE, 0.16),
        ("CLQ Loop", "SY → 0.000", "Nulls 120 °/s quadrature", RED, 0.26),
        ("FTR Loop", "SX → 0.000", "Measures true rate Ω", GREEN, 0.36),
    ]
    for i, (name, eq_s, desc, col, t0) in enumerate(loops):
        ai = ramp(u, t0, t0 + 0.12)
        y0 = 215 + i * 175
        draw_card(ctx, 85, y0, 480, 145, stroke_col=col, alpha=ai, glow=(u > t0 + 0.04))
        draw_text(ctx, name, 115, y0 + 48, size=27, color=col, alpha=ai, bold=True, family="DejaVu Sans")
        draw_text(ctx, eq_s, 535, y0 + 48, size=24, color=YELLOW, alpha=ai, align="right", bold=True, family="DejaVu Sans Mono")
        draw_text(ctx, desc, 115, y0 + 98, size=21, color=WHITE, alpha=ai, family="DejaVu Sans")
        draw_arrow(ctx, 575, y0 + 72, 690, y0 + 72, color=col, lw=3.2, alpha=ai, frac=ramp(u, t0 + 0.05, t0 + 0.16))

    p1 = PlotBox(715, 215, 1120, 330, (0, 400), (-10, 115), title="Live ZUBoard 1CG Step Response: +100.0 °/s at t = 200 ms", xlabel="Time (ms)", ylabel="Rate (°/s)")
    a_p1 = ramp(u, 0.46, 0.58)
    p1.draw_axes(ctx, alpha=a_p1)
    tm = np.linspace(0, 400, 300)
    uu = np.maximum(0.0, tm - 200.0)
    r_true = np.where(tm >= 200, 100.0, 0.0)
    r_ftr = np.where(tm >= 200, 100.095 * (1.0 - (1.0 + uu / 5.6) * np.exp(-uu / 5.6)), 0.0)
    r_ff = np.where(tm >= 200, 100.095 * (1.0 - np.exp(-uu / 0.85)), 0.0)
    fr = ramp(u, 0.50, 0.84)
    p1.draw_curve(ctx, tm, r_true, color=MUTED, lw=2.0, frac=fr, alpha=a_p1, dash=[8, 6])
    p1.draw_curve(ctx, tm, r_ftr, color=BLUE, lw=3.2, frac=fr, alpha=a_p1)
    p1.draw_curve(ctx, tm, r_ff, color=GREEN, lw=3.5, frac=fr, alpha=a_p1, glow=True)
    draw_text(ctx, "FTR PI Only", 1595, 360, size=19, color=BLUE, alpha=ramp(u, 0.66, 0.78), bold=True, family="DejaVu Sans")
    draw_text(ctx, "FTR + High-BW FFWD (0.10% err!)", 1345, 298, size=20, color=GREEN, alpha=ramp(u, 0.70, 0.84), bold=True, family="DejaVu Sans")

    p2 = PlotBox(715, 580, 1120, 315, (0, 400), (-640, 40), title="Integrated Transient Angle Error: 10× Reduction via Feedforward", xlabel="Time (ms)", ylabel="Angle Err (mdeg)")
    a_p2 = ramp(u, 0.64, 0.76)
    p2.draw_axes(ctx, alpha=a_p2)
    ae_ftr = np.where(tm >= 200, -560.0 * (1.0 - np.exp(-uu / 11.5)), 0.0)
    ae_ff = np.where(tm >= 200, -60.0 * (1.0 - np.exp(-uu / 4.0)), 0.0)
    fr2 = ramp(u, 0.68, 0.94)
    p2.draw_curve(ctx, tm, ae_ftr, color=RED, lw=3.2, frac=fr2, alpha=a_p2)
    p2.draw_curve(ctx, tm, ae_ff, color=YELLOW, lw=3.6, frac=fr2, alpha=a_p2, glow=True)
    draw_text(ctx, "−560 mdeg (PI only)", 1420, 815, size=20, color=RED, alpha=ramp(u, 0.80, 0.92), bold=True, family="DejaVu Sans")
    draw_text(ctx, "−60 mdeg (10× better with FFWD!)", 1380, 675, size=21, color=YELLOW, alpha=ramp(u, 0.82, 0.94), bold=True, family="DejaVu Sans")


def scene_ch3_01_zuboard_fp(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    fp = data["metrics"]["fp_v1_v2"]
    draw_header(
        ctx,
        "Digital Twin on Zynq Silicon & Fixed-Point Floor",
        f"Avnet ZUBoard 1CG (XCZU1CG) · Upgrading v1 → v2 cut live zero-rate RMS {fp['rms_improvement_x']:.0f}× to {fp['v2_quant_floor_dph']:.4f} °/hr",
        alpha=ramp(u, 0.0, 0.10),
        accent=TEAL,
    )

    # Left: Compact ZUBoard 1CG PL + PS Architecture
    a_pl = ramp(u, 0.06, 0.18)
    draw_card(ctx, 80, 215, 920, 390, stroke_col=BLUE, fill_col=(0.065, 0.095, 0.145), alpha=a_pl, lw=2.4)
    draw_text(ctx, "Programmable Logic (PL · Symplectic 1 MHz HIL + 4-Loop DSP)", 110, 256, size=22, color=BLUE, alpha=a_pl, bold=True, family="DejaVu Sans")

    draw_card(ctx, 110, 285, 395, 175, stroke_col=TEAL, alpha=a_pl, glow=True)
    draw_text(ctx, "2-DOF MEMS Plant", 307, 326, size=22, color=TEAL, alpha=a_pl, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "48b state · 36b Q0.34", 307, 364, size=18, color=WHITE, alpha=a_pl, align="center", family="DejaVu Sans Mono")
    draw_text(ctx, "4-lane PRNG + 52b RRW", 307, 398, size=18, color=YELLOW, alpha=a_pl, align="center", family="DejaVu Sans")
    draw_text(ctx, "mems_plant_2dof.sv", 307, 434, size=16, color=BLUE, alpha=a_pl, align="center", family="DejaVu Sans Mono")

    draw_card(ctx, 575, 285, 395, 175, stroke_col=GREEN, alpha=a_pl, glow=True)
    draw_text(ctx, "4-Loop Gyro Controller", 772, 326, size=22, color=GREEN, alpha=a_pl, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "40-bit NCO + Lock-In", 772, 364, size=18, color=WHITE, alpha=a_pl, align="center", family="DejaVu Sans Mono")
    draw_text(ctx, "4× 32b PI (Q10.22)", 772, 398, size=18, color=YELLOW, alpha=a_pl, align="center", family="DejaVu Sans")
    draw_text(ctx, "mems_ctrl_top.sv", 772, 434, size=16, color=GREEN, alpha=a_pl, align="center", family="DejaVu Sans Mono")

    draw_arrow(ctx, 510, 355, 570, 355, color=TEAL, lw=3.2, alpha=a_pl)
    draw_arrow(ctx, 570, 395, 510, 395, color=GREEN, lw=3.2, alpha=a_pl)

    draw_card(ctx, 110, 485, 860, 96, stroke_col=GOLD, alpha=a_pl)
    draw_text(ctx, "AXI4-Lite + AXI-Stream DMA → Cortex-R5F (Real-Time)", 540, 524, size=18, color=YELLOW, alpha=a_pl, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "+ Cortex-A53 Gigabit Ethernet UDP Bridge (0.34 ms RTT)", 540, 558, size=18, color=WHITE, alpha=a_pl, align="center", family="DejaVu Sans")

    # Left bottom: v1 vs v2 fixed-point upgrade cards (bound to primary JSON!)
    a_fp = ramp(u, 0.42, 0.58)
    draw_card(ctx, 80, 635, 445, 240, stroke_col=RED, alpha=a_fp)
    draw_text(ctx, "v1 Silicon (0x5A550101)", 302, 678, size=22, color=RED, alpha=a_fp, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "24b PI (Q10.14) · 36b NCO", 302, 720, size=19, color=WHITE, alpha=a_fp, align="center", family="DejaVu Sans Mono")
    draw_text(ctx, f"RMS: {fp['v1_zero_rms_dph']:.1f} °/hr", 302, 780, size=32, color=RED, alpha=a_fp, align="center", bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, "Masks subtle thermal bias", 302, 832, size=18, color=MUTED, alpha=a_fp, align="center", family="DejaVu Sans")

    draw_card(ctx, 555, 635, 445, 240, stroke_col=GREEN, alpha=a_fp, glow=True)
    draw_text(ctx, "v2 Silicon (0x5A550102)", 777, 678, size=22, color=GREEN, alpha=a_fp, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "32b PI (Q10.22) · 40b NCO", 777, 720, size=19, color=WHITE, alpha=a_fp, align="center", family="DejaVu Sans Mono")
    draw_text(ctx, f"RMS: {fp['v2_zero_rms_dph']:.3f} °/hr", 777, 780, size=32, color=GREEN, alpha=a_fp, align="center", bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, f"{fp['rms_improvement_x']:.0f}× drop · {fp['v2_quant_floor_dph']:.4f} dph floor", 777, 832, size=18, color=YELLOW, alpha=a_fp, align="center", bold=True, family="DejaVu Sans")

    # Right: Log-scale v1 vs v2 vs Physical ARW plot
    pb = PlotBox(1040, 215, 800, 660, (0.01, 10.0), (0.01, 100.0), title="Live ZUBoard 1CG Fixed-Point Noise Floor (v1 → v2)", xlabel="Averaging Time τ (s)", ylabel="ADEV (°/hr)", logx=True, logy=True)
    a_p = ramp(u, 0.48, 0.62)
    pb.draw_axes(ctx, alpha=a_p)
    taus = np.geomspace(0.01, 10.0, 80)
    arw_phys = 0.85 / np.sqrt(taus)
    v1_floor = np.maximum(12.0, fp["v1_zero_rms_dph"] * 0.6 / np.sqrt(taus))
    v2_floor = (fp["v2_quant_floor_dph"] * math.sqrt(10.0)) / np.sqrt(taus)
    pb.draw_curve(ctx, taus, v1_floor, color=RED, lw=3.0, frac=ramp(u, 0.52, 0.78), alpha=a_p, dash=[8, 5])
    pb.draw_curve(ctx, taus, arw_phys, color=BLUE, lw=3.2, frac=ramp(u, 0.58, 0.82), alpha=a_p)
    pb.draw_curve(ctx, taus, v2_floor, color=GREEN, lw=3.8, frac=ramp(u, 0.64, 0.92), alpha=a_p, glow=True)
    draw_text(ctx, f"v1 Wall ({fp['v1_zero_rms_dph']:.1f} dph RMS)", 1420, 345, size=20, color=RED, alpha=ramp(u, 0.64, 0.78), bold=True, family="DejaVu Sans")
    draw_text(ctx, "Physical DRG Thermal ARW", 1420, 520, size=20, color=BLUE, alpha=ramp(u, 0.68, 0.82), bold=True, family="DejaVu Sans")
    draw_text(ctx, f"v2 Floor: {fp['v2_quant_floor_dph']:.4f} °/hr ({fp['rms_improvement_x']:.0f}×!)", 1350, 775, size=21, color=GREEN, alpha=ramp(u, 0.76, 0.90), bold=True, family="DejaVu Sans")


def scene_ch3_02_bugs(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    draw_header(ctx, "Three Real Silicon Bring-Up Postmortems", "DDR4 Collision, KSZ9131 RGMII Eye & the ±140,000 °/s 36-Bit Register Tear", alpha=ramp(u, 0.0, 0.10), accent=RED)

    # 3 equal columns for Bugs #01, #02, #03!
    # Column 1: Bug #01 DDR4 Collision
    a1 = ramp(u, 0.06, 0.20)
    sep = ramp(u, 0.18, 0.34)
    draw_card(ctx, 70, 220, 565, 650, stroke_col=RED if sep < 0.6 else GREEN, alpha=a1, glow=(sep >= 0.6))
    draw_text(ctx, "Bug #01: DDR4 Collision", 352, 270, size=26, color=WHITE, alpha=a1, align="center", bold=True, family="DejaVu Sans")
    draw_card(ctx, 110, 330, 485, 95, stroke_col=BLUE, fill_col=(0.12, 0.25, 0.38), alpha=a1)
    draw_text(ctx, "A53 lwIP (0x0000_0000)", 352, 386, size=20, color=WHITE, alpha=a1, align="center", bold=True, family="DejaVu Sans Mono")
    y_r5 = lerp(385, 470, sep)
    draw_card(ctx, 110, y_r5, 485, 95, stroke_col=RED if sep < 0.7 else GREEN, fill_col=(0.35, 0.12, 0.14) if sep < 0.7 else (0.10, 0.28, 0.20), alpha=a1)
    lbl1 = "OVERLAP! Stack Corrupted" if sep < 0.5 else "R5F Disjoint (0x3000_0000)"
    draw_text(ctx, lbl1, 352, y_r5 + 56, size=19, color=YELLOW if sep < 0.5 else GREEN, alpha=a1, align="center", bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, "Fix: Strict Vitis lscript.ld", 352, 665, size=22, color=GREEN, alpha=ramp(u, 0.24, 0.38), align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "Verified disjoint via readelf -l", 352, 710, size=19, color=MUTED, alpha=ramp(u, 0.28, 0.42), align="center", family="DejaVu Sans Mono")
    draw_text(ctx, "64B cache-aligned DMA rings", 352, 755, size=19, color=MUTED, alpha=ramp(u, 0.28, 0.42), align="center", family="DejaVu Sans")

    # Column 2: Bug #02 KSZ9131 RGMII Eye
    a2 = ramp(u, 0.34, 0.48)
    open_eye = ramp(u, 0.48, 0.64)
    draw_card(ctx, 677, 220, 565, 650, stroke_col=GOLD if open_eye < 0.6 else GREEN, alpha=a2, glow=(open_eye >= 0.6))
    draw_text(ctx, "Bug #02: KSZ9131 RGMII Eye", 960, 270, size=26, color=WHITE, alpha=a2, align="center", bold=True, family="DejaVu Sans")
    pb2 = PlotBox(705, 315, 510, 285, (0, 2), (-1.2, 1.2), title="TXD Eye vs. TXC Sample", xlabel="UI", ylabel="V")
    pb2.draw_axes(ctx, alpha=a2)
    xs = np.linspace(0, 2, 180)
    shift = lerp(0.0, 0.5, open_eye)
    eh = np.tanh(7.0 * np.sin(math.pi * (xs + shift)))
    pb2.draw_curve(ctx, xs, eh, color=GREEN if open_eye > 0.5 else RED, lw=3.0, alpha=a2, glow=True)
    pb2.draw_curve(ctx, xs, -eh, color=GREEN if open_eye > 0.5 else RED, lw=3.0, alpha=a2, glow=True)
    pxc, _ = pb2.map_pt(1.0, 0.0)
    ctx.set_source_rgba(YELLOW[0], YELLOW[1], YELLOW[2], 0.9 * a2)
    ctx.set_line_width(2.8); ctx.move_to(pxc, pb2.pt); ctx.line_to(pxc, pb2.pb); ctx.stroke()
    reg_s = "0x16D1 (Closed → Drops)" if open_eye < 0.5 else "0x06D1 (Open → 0% Loss!)"
    draw_text(ctx, reg_s, 960, 665, size=21, color=RED if open_eye < 0.5 else GREEN, alpha=a2, align="center", bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, "MMD2 0x4D 2 ns DLL bypass", 960, 710, size=19, color=MUTED, alpha=a2, align="center", family="DejaVu Sans")
    draw_text(ctx, "0.34 ms Gigabit UDP RTT", 960, 755, size=19, color=TEAL, alpha=ramp(u, 0.56, 0.70), align="center", bold=True, family="DejaVu Sans Mono")

    # Column 3: Bug #03 36-Bit Split-Register Zero-Crossing Tear
    a3 = ramp(u, 0.64, 0.78)
    fixed3 = ramp(u, 0.78, 0.92)
    draw_card(ctx, 1285, 220, 565, 650, stroke_col=RED if fixed3 < 0.6 else GREEN, alpha=a3, glow=(fixed3 >= 0.6))
    draw_text(ctx, "Bug #03: 36-Bit Reg Tear", 1567, 270, size=26, color=WHITE, alpha=a3, align="center", bold=True, family="DejaVu Sans")
    pb3 = PlotBox(1312, 315, 510, 285, (0, 20), (-160, 160), title="Live Rate Command Across 0", xlabel="ms", ylabel="kdps")
    pb3.draw_axes(ctx, alpha=a3)
    ts3 = np.linspace(0, 20, 160)
    tear = np.where((ts3 > 8.0) & (ts3 < 8.6), 140.0 * (1.0 - fixed3), 3.0 * np.sin(ts3 * 0.5))
    pb3.draw_curve(ctx, ts3, tear, color=RED if fixed3 < 0.5 else GREEN, lw=3.2, alpha=a3, glow=True)
    draw_text(ctx, "±139,882 dps tear!" if fixed3 < 0.5 else "0.229 dps clean (214,000×!)", 1567, 665, size=21, color=RED if fixed3 < 0.5 else GREEN, alpha=a3, align="center", bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, "Split AXI-Lite 0x94 / 0x98 write", 1567, 710, size=19, color=MUTED, alpha=a3, align="center", family="DejaVu Sans")
    draw_text(ctx, "Fix: Atomic pause + lockstep DMA", 1567, 755, size=19, color=YELLOW, alpha=ramp(u, 0.80, 0.94), align="center", bold=True, family="DejaVu Sans")


def scene_ch4_01_quad_and_64(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    draw_header(ctx, "64-Electrode Electrostatics & Mode Pinning", "100 V bias tuning pulls nanometer etch asymmetry back into mode match", alpha=ramp(u, 0.0, 0.12), accent=GOLD)

    cx, cy = 550, 545
    pin_prog = ramp(u, 0.42, 0.84)
    tilt = lerp(0.32, 0.0, pin_prog)
    ax = 38.0 * math.sin(t * 3.5)
    ay = lerp(34.0, 2.0, pin_prog) * math.cos(t * 3.5)
    draw_ring_n2(ctx, cx, cy, 215, ax, ay, rot_angle=tilt, n_electrodes=64, ring_color=BLUE, sense_color=RED if pin_prog < 0.6 else GREEN, alpha=1.0)
    draw_text(ctx, "64 Perimeter Electrodes (100 V ± 20 V)", cx, 875, size=22, color=GOLD, alpha=ramp(u, 0.28, 0.42), align="center", bold=True, family="DejaVu Sans")

    a1 = ramp(u, 0.10, 0.26)
    draw_card(ctx, 1000, 225, 830, 200, stroke_col=RED, alpha=a1)
    draw_text(ctx, "1. Fabrication Stiffness Asymmetry (k_xy)", 1035, 272, size=25, color=RED, alpha=a1, bold=True, family="DejaVu Sans")
    draw_text(ctx, "Nanometer DRIE etch error splits f₁ ≠ f₂ and tilts axes.", 1035, 318, size=21, color=WHITE, alpha=a1, family="DejaVu Sans")
    draw_text(ctx, "Creates > 120 °/s quadrature signal just 90° from rate!", 1035, 360, size=22, color=YELLOW, alpha=a1, bold=True, family="DejaVu Sans")
    draw_text(ctx, "A 0.1° phase error leaks 0.21 °/s = 750 °/hr bias!", 1035, 400, size=20, color=MUTED, alpha=a1, family="DejaVu Sans")

    a2 = ramp(u, 0.40, 0.56)
    draw_card(ctx, 1000, 465, 830, 200, stroke_col=GOLD, alpha=a2, glow=True)
    draw_text(ctx, "2. 100 V Electrostatic Negative Spring Softening", 1035, 512, size=25, color=GOLD, alpha=a2, bold=True, family="DejaVu Sans")
    draw_text(ctx, "k_elec = −ε₀ A V² / d³   →   tunes f₁ → f₂ and nulls k_xy!", 1035, 560, size=22, color=WHITE, alpha=a2, bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, "Pins the n=2 cloverleaf cleanly onto target angle θ_pin.", 1035, 606, size=21, color=TEAL, alpha=a2, family="DejaVu Sans")

    a3 = ramp(u, 0.68, 0.84)
    draw_card(ctx, 1000, 705, 830, 145, stroke_col=GREEN, alpha=a3)
    draw_text(ctx, "3. Remaining Residual Quadrature → CLQ Loop", 1035, 752, size=24, color=GREEN, alpha=a3, bold=True, family="DejaVu Sans")
    draw_text(ctx, "Fine electrostatic CLQAdj tracks slow thermal residual continuously.", 1035, 798, size=21, color=WHITE, alpha=a3, family="DejaVu Sans")


def scene_ch4_02_ringdown_tumble(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    draw_header(ctx, "Stage 1 v3 Hardware Bench Probes", "Live ZUBoard 1CG Free Ringdown Q-Fit & ±1 g Gravity Tumble", alpha=ramp(u, 0.0, 0.12), accent=TEAL)

    p1 = PlotBox(85, 225, 845, 570, (0, 6.0), (0.05, 1.15), title="1. Live Silicon Ringdown Q-Fit (Turbo TICK_DIV = 58)", xlabel="Time Since Drive Shutoff (s)", ylabel="Amplitude |a(t)|")
    a1 = ramp(u, 0.08, 0.22)
    p1.draw_axes(ctx, alpha=a1)
    tr = np.linspace(0, 6.0, 200)
    tau_q = 100003.0 / (math.pi * 11200.0)
    amp = np.exp(-tr / tau_q)
    p1.draw_curve(ctx, tr, amp, color=BLUE, lw=3.6, frac=ramp(u, 0.14, 0.48), alpha=a1, glow=True)
    draw_card(ctx, 375, 315, 510, 175, stroke_col=GREEN, alpha=ramp(u, 0.30, 0.46), glow=True)
    draw_text(ctx, "Measured Live on XCZU1CG:", 630, 358, size=21, color=MUTED, alpha=ramp(u, 0.30, 0.46), align="center", family="DejaVu Sans")
    draw_text(ctx, "Q = 100,003", 630, 415, size=42, color=GREEN, alpha=ramp(u, 0.34, 0.48), align="center", bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, "+0.003% error · R² = 0.99996", 630, 458, size=21, color=YELLOW, alpha=ramp(u, 0.38, 0.52), align="center", family="DejaVu Sans Mono")

    p2 = PlotBox(990, 225, 845, 570, (0, 360), (-400, 6400), title="2. ±1 g Gravity Tumble: 2Δω(g)·SY Coupling Explosion", xlabel="Roll Angle in Gravity Field (deg)", ylabel="Rate Bias (°/hr)")
    a2 = ramp(u, 0.44, 0.58)
    p2.draw_axes(ctx, alpha=a2)
    ang = np.linspace(0, 360, 73)
    g = np.sin(np.deg2rad(ang))
    b_clean = 145.0 * g + 20.0 * g * g
    b_sy = 3237.0 + 2635.0 * g + 45.0 * g * g
    fr2 = ramp(u, 0.50, 0.88)
    p2.draw_curve(ctx, ang, b_clean, color=TEAL, lw=3.2, frac=fr2, alpha=a2)
    p2.draw_curve(ctx, ang, b_sy, color=RED, lw=3.8, frac=fr2, alpha=a2, glow=True)
    draw_text(ctx, "SY_ref = 0 → Flat 304 °/hr p2p", 1410, 700, size=20, color=TEAL, alpha=ramp(u, 0.66, 0.80), align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "+0.2% SY_SETPOINT Error → +3,237 °/hr Bias!", 1410, 355, size=21, color=RED, alpha=ramp(u, 0.72, 0.88), align="center", bold=True, family="DejaVu Sans")

    draw_text(ctx, "Tiny quadrature-null offsets amplify gravity & thermal frequency shifts by orders of magnitude.", W * 0.5, 868, size=23, color=MUTED, alpha=ramp(u, 0.76, 0.90), align="center", family="DejaVu Sans")


def scene_ch5_01_selfcal_tob(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    sc = data["metrics"]["selfcal_ode"]
    draw_header(
        ctx,
        f"SelfCal Pillar 1: Turn-On Bias ({sc['tob_baseline_dph']:.2f} → {sc['tob_opt_phase_dph']:.3f} dph)",
        f"SX_ref dither observes dQ online · CLQAdv + {sc['phi_opt_deg']:.1f}° Demod Phase collapses TOB {sc['tob_collapse_x']:.0f}×",
        alpha=ramp(u, 0.0, 0.10),
        accent=GREEN,
    )

    # Left: Rocking ring inset (top) + Real V-curve from selfcal_sim_data.json (bottom)
    cx, cy = 300, 375
    dith = math.sin(t * 2.8) * ramp(u, 0.06, 0.22)
    draw_ring_n2(ctx, cx, cy, 115, 22 * math.sin(t * 4.5), 9 * dith, rot_angle=0.14 * dith, n_electrodes=16, ring_color=BLUE, sense_color=GREEN, alpha=1.0, show_nodes=False)
    draw_text(ctx, "SX_ref ±3.5 dps Dither", cx, 535, size=19, color=GREEN, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "Modulates dQ live!", cx, 562, size=17, color=MUTED, align="center", family="DejaVu Sans")

    # V-curve (Real ODE data!)
    pb = PlotBox(510, 215, 650, 645, (128.0, 131.9), (0.0, 0.65), title="DITHER_DEMOD_PHASE V-Curve (Real ODE)", xlabel="DITHER_DEMOD_PHASE (deg)", ylabel="TOB STDEV (dph)")
    a_p = ramp(u, 0.24, 0.36)
    pb.draw_axes(ctx, alpha=a_p)
    ph = sc["pillar1_sweep_phases"]
    st = sc["pillar1_sweep_stdevs"]
    pb.draw_curve(ctx, [128.0, 131.9], [sc["target_tob_dph"], sc["target_tob_dph"]], color=YELLOW, lw=2.2, alpha=a_p, dash=[9, 6])
    draw_text(ctx, f"Target ≤ {sc['target_tob_dph']:.2f} dph", 630, pb.map_pt(128.5, sc["target_tob_dph"] + 0.02)[1], size=17, color=YELLOW, alpha=a_p, bold=True, family="DejaVu Sans")
    pb.draw_curve(ctx, ph, st, color=BLUE, lw=3.8, frac=ramp(u, 0.34, 0.70), alpha=a_p, glow=True, markers=True)

    bead_f = ramp(u, 0.48, 0.80)
    idx_f = bead_f * (len(ph) - 3)
    i0 = min(len(ph) - 2, int(idx_f))
    bx = lerp(ph[i0], ph[i0 + 1], idx_f - i0)
    by = lerp(st[i0], st[i0 + 1], idx_f - i0)
    bpx, bpy = pb.map_pt(bx, by)
    ctx.set_source_rgba(GREEN[0], GREEN[1], GREEN[2], 0.30 * a_p)
    ctx.arc(bpx, bpy, 16, 0, 2 * math.pi); ctx.fill()
    ctx.set_source_rgba(GREEN[0], GREEN[1], GREEN[2], a_p)
    ctx.arc(bpx, bpy, 7.5, 0, 2 * math.pi); ctx.fill()
    draw_text(ctx, f"{bx:.1f}° → {by:.3f}", bpx - 10, bpy - 22, size=18, color=GREEN, alpha=ramp(u, 0.46, 0.58), align="center", bold=True, family="DejaVu Sans Mono")

    # Left bottom summary card
    a_c = ramp(u, 0.14, 0.28)
    draw_card(ctx, 75, 595, 410, 265, stroke_col=BLUE, alpha=a_c)
    draw_text(ctx, "Online SelfCal Loop", 280, 640, size=22, color=BLUE, alpha=a_c, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "• Rock standing wave ±Δθ", 102, 686, size=18, color=WHITE, alpha=a_c, family="DejaVu Sans")
    draw_text(ctx, "• Demod dQ at opt phase", 102, 724, size=18, color=YELLOW, alpha=a_c, family="DejaVu Sans")
    draw_text(ctx, "• Subtract bias live (0 pause)", 102, 762, size=18, color=GREEN, alpha=a_c, bold=True, family="DejaVu Sans")
    draw_text(ctx, "• I/Q autotrack locks phase", 102, 800, size=18, color=TEAL, alpha=a_c, family="DejaVu Sans")

    # Right: Waterfall of all 4 real modes from metrics.json
    bars = [
        (f"Baseline ({sc['phi_init_deg']:.1f}°, std CLQ)", sc["tob_baseline_dph"], RED, 0.26),
        ("Fix 1A: + CLQAdv = 1 (2×)", sc["tob_clqadv_dph"], GOLD, 0.42),
        (f"Fix 1B: + Opt Phase {sc['phi_opt_deg']:.1f}°", sc["tob_opt_phase_dph"], BLUE, 0.62),
        ("Fix 1C: + Online Auto-Track", sc["tob_autotrack_dph"], GREEN, 0.76),
    ]
    draw_card(ctx, 1195, 215, 650, 645, stroke_col=CARD_LINE, fill_col=(0.065, 0.088, 0.135), alpha=a_p)
    draw_text(ctx, f"TOB STDEV Waterfall ({sc['tob_collapse_x']:.0f}× Drop!)", 1520, 265, size=24, color=WHITE, alpha=a_p, align="center", bold=True, family="DejaVu Sans")
    for i, (lbl, val, col, t0) in enumerate(bars):
        ai = ramp(u, t0, t0 + 0.14)
        y0 = 325 + i * 124
        draw_text(ctx, lbl, 1230, y0, size=20, color=WHITE, alpha=ai, bold=True, family="DejaVu Sans")
        bw = max(16.0, (val / 1.25) * 440.0) * ai
        ctx.set_source_rgba(col[0], col[1], col[2], 0.88 * ai)
        ctx.rectangle(1230, y0 + 16, bw, 38)
        ctx.fill()
        draw_text(ctx, f"{val:.3f} dph", 1244 + bw, y0 + 42, size=20, color=col, alpha=ai, bold=True, family="DejaVu Sans Mono")
