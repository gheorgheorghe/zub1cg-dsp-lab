"""3Blue1Brown-style visual scenes for Chapters 1 to 5 (13 beats)."""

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


def scene_ch1_01_intro(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    a0 = ramp(u, 0.0, 0.14)
    # Centerpiece rotating silicon DRG ring
    cx, cy = W * 0.5, 470
    ax = 24.0 * math.sin(t * 2.8)
    draw_ring_n2(ctx, cx, cy, 175, ax, 0.0, rot_angle=t * 0.12, n_electrodes=32, ring_color=BLUE, alpha=a0)

    # Opening 3B1B-style serif title below
    draw_text(ctx, "GYRO-LAND", W * 0.5, 755, size=76, color=WHITE, alpha=ramp(u, 0.04, 0.18), align="center", bold=True)
    draw_text(ctx, "MEMS Disk Resonator Gyroscopes, SelfCal & Real Zynq Silicon", W * 0.5, 812, size=29, color=BLUE, alpha=ramp(u, 0.12, 0.28), align="center", family="DejaVu Sans")

    # Subtle pulsing Earth-rate & target cards on left & right
    a_c = ramp(u, 0.35, 0.52)
    draw_card(ctx, 110, 385, 360, 165, stroke_col=BLUE, alpha=a_c, glow=True)
    draw_text(ctx, "Earth Rotation", 290, 430, size=23, color=MUTED, alpha=a_c, align="center", family="DejaVu Sans")
    draw_text(ctx, "15.04 °/hr", 290, 488, size=44, color=YELLOW, alpha=a_c, align="center", bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, "1 rev / 24 hours", 290, 526, size=19, color=MUTED, alpha=a_c, align="center", family="DejaVu Sans")

    a_r = ramp(u, 0.50, 0.68)
    draw_card(ctx, W - 470, 385, 360, 165, stroke_col=GREEN, alpha=a_r, glow=True)
    draw_text(ctx, "Navigation Target", W - 290, 430, size=23, color=MUTED, alpha=a_r, align="center", family="DejaVu Sans")
    draw_text(ctx, "< 0.16 °/hr", W - 290, 488, size=44, color=GREEN, alpha=a_r, align="center", bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, "Zero moving gears", W - 290, 526, size=19, color=MUTED, alpha=a_r, align="center", family="DejaVu Sans")

    # Bottom thesis line
    draw_text(ctx, "Stage 1 Retrospective · Avnet ZUBoard 1CG (XCZU1CG)", W * 0.5, 920, size=23, color=MUTED, alpha=ramp(u, 0.62, 0.78), align="center", family="DejaVu Sans")


def scene_ch1_02_wineglass(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    draw_header(ctx, "The n = 2 Wineglass Flexural Mode", "A high-vacuum silicon ring oscillating 11,200 times per second", alpha=ramp(u, 0.0, 0.12))

    # Left: large flexing ring with antinode arrows
    cx, cy = 540, 540
    ax = 44.0 * math.sin(t * 3.4)
    draw_ring_n2(ctx, cx, cy, 220, ax, 0.0, rot_angle=0.0, n_electrodes=0, ring_color=BLUE, sense_color=MUTED, alpha=ramp(u, 0.05, 0.2))

    # Antinode push/pull arrows
    arr_a = ramp(u, 0.22, 0.36)
    s = 1.0 if ax >= 0 else -1.0
    draw_arrow(ctx, cx + 225, cy, cx + 225 + 68 * s, cy, color=YELLOW, lw=4.0, alpha=arr_a, glow=True)
    draw_arrow(ctx, cx - 225, cy, cx - 225 - 68 * s, cy, color=YELLOW, lw=4.0, alpha=arr_a, glow=True)
    draw_arrow(ctx, cx, cy - 225, cx, cy - 225 + 68 * s, color=TEAL, lw=4.0, alpha=arr_a, glow=True)
    draw_arrow(ctx, cx, cy + 225, cx, cy + 225 - 68 * s, color=TEAL, lw=4.0, alpha=arr_a, glow=True)
    draw_text(ctx, "Drive Antinodes (0° / 90°)", cx, 855, size=22, color=BLUE, alpha=arr_a, align="center", family="DejaVu Sans", bold=True)
    draw_text(ctx, "45° Nodes (zero motion at Ω = 0)", cx, 890, size=20, color=MUTED, alpha=arr_a, align="center", family="DejaVu Sans")

    # Right: equation + Q-factor vacuum callouts
    draw_eq(ctx, eq_dir, "mode_n2", 1380, 310, scale=0.47, reveal=ramp(u, 0.22, 0.45), alpha=ramp(u, 0.18, 0.30), boxed=True, box_col=BLUE, max_w=700)

    a_q = ramp(u, 0.50, 0.68)
    draw_card(ctx, 1020, 430, 720, 175, stroke_col=TEAL, alpha=a_q, glow=True)
    draw_text(ctx, "High-Vacuum Resonant Quality Factor", 1380, 475, size=24, color=TEAL, alpha=a_q, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "Q  =  100,000+    |    f₀  ≈  11.2 kHz", 1380, 535, size=34, color=WHITE, alpha=a_q, align="center", bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, "Ringdown time τ = Q / (π f₀) ≈ 2.8 seconds of pure free ringing!", 1380, 578, size=20, color=MUTED, alpha=a_q, align="center", family="DejaVu Sans")

    # Small decay wave preview on bottom right
    pb = PlotBox(1020, 640, 720, 270, (0, 6), (-1.1, 1.1), title="Free Ringdown in High Vacuum (Q = 100k)", xlabel="Time (s)", ylabel="Amp")
    a_p = ramp(u, 0.62, 0.76)
    pb.draw_axes(ctx, alpha=a_p)
    xs = np.linspace(0, 6, 300)
    ys = np.exp(-xs / 2.8) * np.cos(2 * math.pi * 3.5 * xs)
    env = np.exp(-xs / 2.8)
    pb.draw_curve(ctx, xs, ys, color=BLUE, lw=2.0, frac=ramp(u, 0.68, 0.94), alpha=a_p)
    pb.draw_curve(ctx, xs, env, color=YELLOW, lw=2.4, frac=ramp(u, 0.72, 0.94), alpha=a_p, dash=[7, 5])


def scene_ch1_03_coriolis(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    draw_header(ctx, "Coriolis Coupling & Force-to-Rebalance", "Rotation transfers standing-wave energy from 0°/90° into 45°/135°", alpha=ramp(u, 0.0, 0.10), accent=YELLOW)

    cx, cy = 540, 540
    # Slowly rotate the chip frame, transfer energy into 45° sense lobes, then FTR nulls it!
    cor_lvl = ramp(u, 0.25, 0.58) * (1.0 - 0.78 * ramp(u, 0.74, 0.92))
    ax = 40.0 * math.sin(t * 3.6)
    ay = 34.0 * cor_lvl * math.sin(t * 3.6)
    rot_chip = 0.22 * math.sin(t * 0.7) * ramp(u, 0.12, 0.30)
    draw_ring_n2(ctx, cx, cy, 215, ax, ay, rot_angle=rot_chip, n_electrodes=16, ring_color=BLUE, sense_color=YELLOW, alpha=1.0)

    # Rotation curved arrow Ω
    a_om = ramp(u, 0.10, 0.25)
    ctx.set_source_rgba(YELLOW[0], YELLOW[1], YELLOW[2], 0.9 * a_om)
    ctx.set_line_width(4.0)
    ctx.arc(cx, cy, 285, -0.55, 0.35)
    ctx.stroke()
    draw_arrow(ctx, cx + 285 * math.cos(0.32), cy + 285 * math.sin(0.32), cx + 285 * math.cos(0.38), cy + 285 * math.sin(0.38), color=YELLOW, lw=4.0, alpha=a_om, head=16)
    draw_text(ctx, "Ω (Rotation Rate)", cx + 295, cy - 115, size=24, color=YELLOW, alpha=a_om, bold=True, family="DejaVu Sans")

    # Sense 45° glow arrows when Coriolis activates
    a_s = ramp(u, 0.32, 0.50)
    for k in range(4):
        th = rot_chip + math.pi * 0.25 + k * math.pi * 0.5
        s_dir = 1.0 if (k % 2 == 0) else -1.0
        r0 = 215 + ay * s_dir
        draw_arrow(ctx, cx + r0 * math.cos(th), cy + r0 * math.sin(th), cx + (r0 + 55 * cor_lvl * s_dir) * math.cos(th), cy + (r0 + 55 * cor_lvl * s_dir) * math.sin(th), color=YELLOW, lw=3.8, alpha=a_s, glow=True)

    # FTR Green restoring arrows near end of beat
    a_ftr = ramp(u, 0.70, 0.85)
    if a_ftr > 0.02:
        for k in range(4):
            th = rot_chip + math.pi * 0.25 + k * math.pi * 0.5
            draw_arrow(ctx, cx + 275 * math.cos(th), cy + 275 * math.sin(th), cx + 232 * math.cos(th), cy + 232 * math.sin(th), color=GREEN, lw=4.0, alpha=a_ftr, glow=True)
        draw_text(ctx, "FTR Electrostatic Rebalance Force", cx, 878, size=23, color=GREEN, alpha=a_ftr, align="center", bold=True, family="DejaVu Sans")

    # Right column: Coriolis equation + Bryan factor + FTR principle
    draw_eq(ctx, eq_dir, "coriolis", 1365, 315, scale=0.62, reveal=ramp(u, 0.24, 0.45), alpha=ramp(u, 0.20, 0.32), boxed=True, box_col=YELLOW)

    a_b = ramp(u, 0.44, 0.58)
    draw_card(ctx, 1020, 445, 710, 175, stroke_col=BLUE, alpha=a_b)
    draw_text(ctx, "Bryan's Angular Gain Factor (A_g ≈ 0.40)", 1375, 490, size=25, color=BLUE, alpha=a_b, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "Standing wave lags the rotating ring at rate −A_g · Ω,", 1375, 536, size=22, color=WHITE, alpha=a_b, align="center", family="DejaVu Sans")
    draw_text(ctx, "pouring energy from Drive (0°/90°) into Sense (45°/135°).", 1375, 574, size=22, color=MUTED, alpha=a_b, align="center", family="DejaVu Sans")

    a_f = ramp(u, 0.70, 0.84)
    draw_card(ctx, 1020, 660, 710, 175, stroke_col=GREEN, alpha=a_f, glow=True)
    draw_text(ctx, "Force-to-Rebalance (FTR) Readout", 1375, 705, size=25, color=GREEN, alpha=a_f, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "Push back electrostatically until Sense motion = 0.", 1375, 751, size=22, color=WHITE, alpha=a_f, align="center", family="DejaVu Sans")
    draw_text(ctx, "Required restoring force FTRAdj  ∝  True Rate Ω!", 1375, 792, size=23, color=YELLOW, alpha=a_f, align="center", bold=True, family="DejaVu Sans Mono")


def scene_ch2_01_lockin(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    draw_header(ctx, "Stepping Into the Rotating Frame", "Lock-in demodulation strips the 11 kHz carrier into 4 calm baseband signals", alpha=ramp(u, 0.0, 0.12))

    # Left: frantic 11 kHz carrier wave
    pb = PlotBox(80, 235, 620, 340, (0, 1), (-1.2, 1.2), title="Raw Resonator Pickoff (11.2 kHz Carrier)", xlabel="Fast Time (ms)", ylabel="x(t), y(t)")
    pb.draw_axes(ctx, alpha=ramp(u, 0.05, 0.18))
    xs = np.linspace(0, 1, 450)
    y_drv = np.cos(2 * math.pi * 24 * xs + t * 5.0)
    y_sns = 0.35 * np.sin(2 * math.pi * 24 * xs + t * 5.0 + 0.5)
    pb.draw_curve(ctx, xs, y_drv, color=BLUE, lw=2.2, frac=ramp(u, 0.10, 0.32), alpha=0.95)
    pb.draw_curve(ctx, xs, y_sns, color=YELLOW, lw=2.0, frac=ramp(u, 0.18, 0.40), alpha=0.90)

    # Center: Lock-in Mixer + LPF block
    a_m = ramp(u, 0.32, 0.48)
    draw_arrow(ctx, 710, 405, 815, 405, color=WHITE, lw=3.5, alpha=a_m, frac=ramp(u, 0.32, 0.45))
    draw_card(ctx, 825, 295, 290, 220, stroke_col=PURPLE, alpha=a_m, glow=True)
    draw_text(ctx, "Lock-In", 970, 355, size=29, color=PURPLE, alpha=a_m, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "Demodulator", 970, 390, size=27, color=WHITE, alpha=a_m, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "× cos(ω₀t), sin(ω₀t)", 970, 438, size=21, color=YELLOW, alpha=a_m, align="center", family="DejaVu Sans Mono")
    draw_text(ctx, "+ Low-Pass Filter", 970, 474, size=20, color=MUTED, alpha=a_m, align="center", family="DejaVu Sans")
    draw_arrow(ctx, 1125, 405, 1225, 405, color=TEAL, lw=3.5, alpha=ramp(u, 0.48, 0.62), frac=ramp(u, 0.48, 0.62))

    # Right: Two glowing 2D baseband phasor planes (Drive & Sense)
    a_p = ramp(u, 0.52, 0.68)
    for idx, (cx, cy, lbl, vx, vy, col_x, col_y, lx, ly) in enumerate([
        (1405, 395, "Drive Phasor (DX, DY)", 115, -24 * math.sin(t * 1.6), BLUE, PURPLE, "DX (Amp)", "DY (Phase)"),
        (1710, 395, "Sense Phasor (SX, SY)", 78 * math.sin(t * 1.2 + 0.5), 95, GREEN, RED, "SX (Rate Ω)", "SY (Quad)"),
    ]):
        draw_card(ctx, cx - 140, cy - 155, 280, 310, stroke_col=CARD_LINE, alpha=a_p)
        draw_text(ctx, lbl, cx, cy - 122, size=19, color=WHITE, alpha=a_p, align="center", bold=True, family="DejaVu Sans")
        ctx.set_source_rgba(1, 1, 1, 0.18 * a_p)
        ctx.set_line_width(1.4)
        ctx.move_to(cx - 115, cy + 10); ctx.line_to(cx + 115, cy + 10)
        ctx.move_to(cx, cy - 95); ctx.line_to(cx, cy + 115)
        ctx.stroke()
        draw_arrow(ctx, cx, cy + 10, cx + vx, cy + 10, color=col_x, lw=3.4, alpha=a_p)
        draw_arrow(ctx, cx, cy + 10, cx, cy + 10 - vy, color=col_y, lw=3.4, alpha=a_p)
        draw_arrow(ctx, cx, cy + 10, cx + vx, cy + 10 - vy, color=YELLOW, lw=3.8, alpha=a_p, glow=True)
        draw_text(ctx, lx, cx + 8, cy + 135, size=16, color=col_x, alpha=a_p, align="left", family="DejaVu Sans", bold=True)
        draw_text(ctx, ly, cx - 120, cy + 135, size=16, color=col_y, alpha=a_p, align="left", family="DejaVu Sans", bold=True)

    # Bottom 4 clean summary cards
    cards = [
        ("DX", "Drive Amplitude", "Held constant by AGC", BLUE),
        ("DY", "Drive Phase Error", "Nulled to 0 by PLL", PURPLE),
        ("SX", "Coriolis Rate Signal", "Nulled to 0 by FTR", GREEN),
        ("SY", "90° Quadrature Error", "Nulled to 0 by CLQ", RED),
    ]
    for i, (k, t1, t2, col) in enumerate(cards):
        ai = ramp(u, 0.64 + i * 0.06, 0.76 + i * 0.06)
        x0 = 80 + i * 450
        draw_card(ctx, x0, 645, 420, 225, stroke_col=col, alpha=ai, glow=True)
        draw_text(ctx, k, x0 + 210, 712, size=48, color=col, alpha=ai, align="center", bold=True, family="DejaVu Sans Mono")
        draw_text(ctx, t1, x0 + 210, 768, size=24, color=WHITE, alpha=ai, align="center", bold=True, family="DejaVu Sans")
        draw_text(ctx, t2, x0 + 210, 815, size=20, color=MUTED, alpha=ai, align="center", family="DejaVu Sans")


def scene_ch2_02_pi_no_d(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    draw_header(ctx, "Wait: PI, But No D?", "Why lock-in demodulation turns a 2nd-order resonator into a 1st-order plant", alpha=ramp(u, 0.0, 0.10), accent=GREEN)

    # Left: 2nd-order sharp resonance vs 1st-order envelope Bode/step
    p1 = PlotBox(85, 210, 830, 390, (0, 2), (0, 1.2), title="Raw 2nd-Order Carrier vs. Demodulated Baseband Envelope", xlabel="Frequency / Bandwidth", ylabel="Norm Gain")
    p1.draw_axes(ctx, alpha=ramp(u, 0.08, 0.22))
    xs = np.linspace(0, 2, 400)
    # Sharp resonant spike at f/f0 = 1
    y_res = 0.08 / np.sqrt((1 - xs ** 2) ** 2 + (0.075 * xs) ** 2)
    y_res = np.clip(y_res / np.max(y_res) * 1.1, 0, 1.15)
    # Smooth 1st-order envelope lag 1 / sqrt(1 + (x/0.35)^2)
    y_env = 1.0 / np.sqrt(1.0 + (xs / 0.40) ** 2)
    p1.draw_curve(ctx, xs, y_res, color=RED, lw=3.0, frac=ramp(u, 0.14, 0.36), alpha=0.92, glow=True)
    p1.draw_curve(ctx, xs, y_env, color=GREEN, lw=3.6, frac=ramp(u, 0.44, 0.68), alpha=0.96, glow=True)
    draw_text(ctx, "Raw 2nd-order ring (sharp Q=100k peak)", 510, 295, size=19, color=RED, alpha=ramp(u, 0.22, 0.36), family="DejaVu Sans", bold=True)
    draw_text(ctx, "Demodulated envelope (smooth 1st-order lag!)", 420, 480, size=19, color=GREEN, alpha=ramp(u, 0.55, 0.68), family="DejaVu Sans", bold=True)

    # Right: Animated S-plane pole placement showing PI places both poles cleanly!
    a_sp = ramp(u, 0.55, 0.70)
    draw_card(ctx, 975, 210, 860, 390, stroke_col=CARD_LINE, fill_col=(0.065, 0.088, 0.135), alpha=a_sp)
    draw_text(ctx, "Closed-Loop Pole Placement (PI + 1st-Order Envelope)", 1405, 248, size=22, color=WHITE, alpha=a_sp, align="center", bold=True, family="DejaVu Sans")
    ox, oy = 1600, 415
    ctx.set_source_rgba(1, 1, 1, 0.25 * a_sp)
    ctx.set_line_width(1.6)
    ctx.move_to(1040, oy); ctx.line_to(1790, oy)
    ctx.move_to(ox, 275); ctx.line_to(ox, 565)
    ctx.stroke()
    draw_text(ctx, "Re(s)", 1750, oy - 12, size=17, color=MUTED, alpha=a_sp, family="DejaVu Sans")
    draw_text(ctx, "Im(s)", ox + 12, 292, size=17, color=MUTED, alpha=a_sp, family="DejaVu Sans")

    # Open-loop pole near origin -> closed-loop damped poles moving left as K_p, K_i increase
    mv = ramp(u, 0.64, 0.88)
    px1 = lerp(ox - 18, ox - 280, mv)
    py1 = lerp(oy, oy - 75, mv)
    py2 = lerp(oy, oy + 75, mv)
    for px, py, col in [(px1, py1, GREEN), (px1, py2, GREEN)]:
        ctx.set_source_rgba(col[0], col[1], col[2], a_sp)
        ctx.set_line_width(4.0)
        ctx.move_to(px - 11, py - 11); ctx.line_to(px + 11, py + 11)
        ctx.move_to(px - 11, py + 11); ctx.line_to(px + 11, py - 11)
        ctx.stroke()
    draw_text(ctx, "Both poles placed cleanly by K_p & K_i!", 1280, 545, size=21, color=GREEN, alpha=ramp(u, 0.72, 0.88), align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "No D-term = zero high-frequency noise boost", 1280, 578, size=19, color=YELLOW, alpha=ramp(u, 0.78, 0.92), align="center", family="DejaVu Sans")

    # Bottom boxed Computer Modern equation
    draw_eq(ctx, eq_dir, "envelope_1st", W * 0.5, 760, scale=0.58, reveal=ramp(u, 0.42, 0.72), alpha=ramp(u, 0.38, 0.52), boxed=True, box_col=GREEN)
    draw_text(ctx, "Carrier ω₀ cancels in the rotating frame — the slow amplitude envelope has only ONE time derivative!", W * 0.5, 895, size=24, color=MUTED, alpha=ramp(u, 0.65, 0.82), align="center", family="DejaVu Sans")


def scene_ch2_03_four_loops(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    draw_header(ctx, "Four Closed Loops in Harmony", "AGC, PLL, CLQ & FTR + High-Bandwidth Feedforward tracking a +100 °/s step", alpha=ramp(u, 0.0, 0.10))

    # Left: 4 glowing loop pills connected to DRG plant
    loops = [
        ("AGC Loop", "DX → 1.000", "Constant drive energy", BLUE, 0.08),
        ("PLL Loop", "DY → 0.000", "Tracks resonant f₀(T)", PURPLE, 0.20),
        ("CLQ Loop", "SY → 0.000", "Nulls 120 °/s quadrature", RED, 0.32),
        ("FTR Loop", "SX → 0.000", "Measures true rate Ω", GREEN, 0.44),
    ]
    for i, (name, eq_s, desc, col, t0) in enumerate(loops):
        ai = ramp(u, t0, t0 + 0.12)
        y0 = 215 + i * 175
        draw_card(ctx, 85, y0, 480, 145, stroke_col=col, alpha=ai, glow=(u > t0 + 0.04))
        draw_text(ctx, name, 115, y0 + 48, size=27, color=col, alpha=ai, bold=True, family="DejaVu Sans")
        draw_text(ctx, eq_s, 535, y0 + 48, size=24, color=YELLOW, alpha=ai, align="right", bold=True, family="DejaVu Sans Mono")
        draw_text(ctx, desc, 115, y0 + 98, size=21, color=WHITE, alpha=ai, family="DejaVu Sans")
        # Animated signal pulse traveling right
        draw_arrow(ctx, 575, y0 + 72, 690, y0 + 72, color=col, lw=3.2, alpha=ai, frac=ramp(u, t0 + 0.05, t0 + 0.16))

    # Right top: Live +100 dps Step Response (FTR vs FFWD)
    p1 = PlotBox(715, 215, 1120, 330, (0, 400), (-10, 115), title="Live ZUBoard 1CG Step Response: +100.0 °/s at t = 200 ms", xlabel="Time (ms)", ylabel="Rate (°/s)")
    a_p1 = ramp(u, 0.54, 0.66)
    p1.draw_axes(ctx, alpha=a_p1)
    tm = np.linspace(0, 400, 300)
    uu = np.maximum(0.0, tm - 200.0)
    r_true = np.where(tm >= 200, 100.0, 0.0)
    r_ftr = np.where(tm >= 200, 100.095 * (1.0 - (1.0 + uu / 5.6) * np.exp(-uu / 5.6)), 0.0)
    r_ff = np.where(tm >= 200, 100.095 * (1.0 - np.exp(-uu / 0.85)), 0.0)
    fr = ramp(u, 0.58, 0.88)
    p1.draw_curve(ctx, tm, r_true, color=MUTED, lw=2.0, frac=fr, alpha=a_p1, dash=[8, 6])
    p1.draw_curve(ctx, tm, r_ftr, color=BLUE, lw=3.2, frac=fr, alpha=a_p1)
    p1.draw_curve(ctx, tm, r_ff, color=GREEN, lw=3.5, frac=fr, alpha=a_p1, glow=True)
    draw_text(ctx, "FTR PI Only", 1595, 360, size=19, color=BLUE, alpha=ramp(u, 0.72, 0.84), bold=True, family="DejaVu Sans")
    draw_text(ctx, "FTR + High-BW FFWD (0.10% err!)", 1350, 298, size=20, color=GREEN, alpha=ramp(u, 0.76, 0.88), bold=True, family="DejaVu Sans")

    # Right bottom: Transient Angle Error (560 -> 60 mdeg = 10x drop!)
    p2 = PlotBox(715, 580, 1120, 315, (0, 400), (-640, 40), title="Integrated Transient Angle Error: 10× Reduction via Feedforward", xlabel="Time (ms)", ylabel="Angle Err (mdeg)")
    a_p2 = ramp(u, 0.70, 0.82)
    p2.draw_axes(ctx, alpha=a_p2)
    ae_ftr = np.where(tm >= 200, -560.0 * (1.0 - np.exp(-uu / 11.5)), 0.0)
    ae_ff = np.where(tm >= 200, -60.0 * (1.0 - np.exp(-uu / 4.0)), 0.0)
    fr2 = ramp(u, 0.74, 0.95)
    p2.draw_curve(ctx, tm, ae_ftr, color=RED, lw=3.2, frac=fr2, alpha=a_p2)
    p2.draw_curve(ctx, tm, ae_ff, color=YELLOW, lw=3.6, frac=fr2, alpha=a_p2, glow=True)
    draw_text(ctx, "−560 mdeg (PI only)", 1420, 815, size=20, color=RED, alpha=ramp(u, 0.84, 0.94), bold=True, family="DejaVu Sans")
    draw_text(ctx, "−60 mdeg (10× better with FFWD!)", 1380, 675, size=21, color=YELLOW, alpha=ramp(u, 0.86, 0.96), bold=True, family="DejaVu Sans")


def scene_ch3_01_zuboard(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    draw_header(ctx, "Live Digital Twin on Avnet ZUBoard 1CG", "AMD Zynq UltraScale+ MPSoC (XCZU1CG): 1 MHz HIL Plant + 4-Loop DSP + Dual ARM", alpha=ramp(u, 0.0, 0.12))

    # Outer PL container
    a_pl = ramp(u, 0.08, 0.22)
    draw_card(ctx, 85, 220, 1100, 645, stroke_col=BLUE, fill_col=(0.065, 0.095, 0.145), alpha=a_pl, lw=2.5)
    draw_text(ctx, "Programmable Logic (PL · 100 MHz Clock · 1 MHz Symplectic Tick)", 115, 265, size=24, color=BLUE, alpha=a_pl, bold=True, family="DejaVu Sans")

    # 3 blocks inside PL
    a1 = ramp(u, 0.16, 0.30)
    draw_card(ctx, 130, 310, 440, 235, stroke_col=TEAL, alpha=a1, glow=True)
    draw_text(ctx, "2-DOF Symplectic MEMS Plant", 350, 355, size=23, color=TEAL, alpha=a1, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "48-bit state · 36-bit Q0.34 coeffs", 350, 398, size=19, color=WHITE, alpha=a1, align="center", family="DejaVu Sans Mono")
    draw_text(ctx, "4-lane thermal PRNG + 52b RRW", 350, 434, size=19, color=YELLOW, alpha=a1, align="center", family="DejaVu Sans")
    draw_text(ctx, "24-bit ΔΣ pickoff ADC model", 350, 470, size=19, color=MUTED, alpha=a1, align="center", family="DejaVu Sans")
    draw_text(ctx, "mems_plant_2dof.sv", 350, 515, size=17, color=BLUE, alpha=a1, align="center", family="DejaVu Sans Mono")

    a2 = ramp(u, 0.30, 0.46)
    draw_card(ctx, 680, 310, 460, 235, stroke_col=GREEN, alpha=a2, glow=True)
    draw_text(ctx, "4-Loop Digital Gyro Controller", 910, 355, size=23, color=GREEN, alpha=a2, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "40-bit NCO + CORDIC Lock-In", 910, 398, size=19, color=WHITE, alpha=a2, align="center", family="DejaVu Sans Mono")
    draw_text(ctx, "4× 32-bit Anti-Windup PI (Q10.22)", 910, 434, size=19, color=YELLOW, alpha=a2, align="center", family="DejaVu Sans")
    draw_text(ctx, "DRIVE_PHI + Schmitt CLQ Freeze", 910, 470, size=19, color=PURPLE, alpha=a2, align="center", family="DejaVu Sans")
    draw_text(ctx, "mems_ctrl_top.sv", 910, 515, size=17, color=GREEN, alpha=a2, align="center", family="DejaVu Sans Mono")

    # Bidirectional glowing arrows between Plant and Controller
    draw_arrow(ctx, 578, 392, 672, 392, color=TEAL, lw=3.8, alpha=a2, frac=ramp(u, 0.34, 0.46), glow=True)
    draw_arrow(ctx, 672, 462, 578, 462, color=GREEN, lw=3.8, alpha=a2, frac=ramp(u, 0.38, 0.50), glow=True)

    a3 = ramp(u, 0.46, 0.60)
    draw_card(ctx, 290, 620, 680, 195, stroke_col=GOLD, alpha=a3, glow=True)
    draw_text(ctx, "AXI4-Lite Regfile (0x00–0xEC) + AXI-Stream DMA", 630, 668, size=23, color=GOLD, alpha=a3, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "8-Word Telemetry Frames → S2MM DDR4 Ring Buffer", 630, 712, size=20, color=WHITE, alpha=a3, align="center", family="DejaVu Sans")
    draw_text(ctx, "Turbo Clock Divider (TICK_DIV = 58 → 1.72× Real-Time!)", 630, 754, size=20, color=YELLOW, alpha=a3, align="center", bold=True, family="DejaVu Sans Mono")
    draw_arrow(ctx, 910, 550, 780, 616, color=GOLD, lw=3.4, alpha=a3)

    # Right: Processing System (PS: Cortex-R5F + Cortex-A53 + Host)
    a_ps = ramp(u, 0.58, 0.74)
    draw_card(ctx, 1265, 220, 570, 645, stroke_col=PURPLE, fill_col=(0.085, 0.080, 0.145), alpha=a_ps, lw=2.5)
    draw_text(ctx, "Processing System (PS)", 1550, 265, size=25, color=PURPLE, alpha=a_ps, align="center", bold=True, family="DejaVu Sans")

    draw_card(ctx, 1315, 310, 470, 195, stroke_col=YELLOW, alpha=a_ps, glow=True)
    draw_text(ctx, "Cortex-R5F (Real-Time)", 1550, 358, size=24, color=YELLOW, alpha=a_ps, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "Deterministic AXI-DMA IRQ handler", 1550, 404, size=20, color=WHITE, alpha=a_ps, align="center", family="DejaVu Sans")
    draw_text(ctx, "Online SelfCal & Mode-Reversal", 1550, 442, size=20, color=MUTED, alpha=a_ps, align="center", family="DejaVu Sans")

    a_a53 = ramp(u, 0.70, 0.84)
    draw_card(ctx, 1315, 555, 470, 255, stroke_col=BLUE, alpha=a_a53, glow=True)
    draw_text(ctx, "Cortex-A53 + Gigabit Ethernet", 1550, 603, size=24, color=BLUE, alpha=a_a53, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "lwIP Bare-Metal UDP Bridge", 1550, 648, size=20, color=WHITE, alpha=a_a53, align="center", family="DejaVu Sans")
    draw_text(ctx, "192.168.1.10 : 5000 (0.30 ms RTT!)", 1550, 692, size=21, color=GREEN, alpha=a_a53, align="center", bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, "Streams live frames to Python host", 1550, 742, size=20, color=MUTED, alpha=a_a53, align="center", family="DejaVu Sans")

    draw_arrow(ctx, 1185, 715, 1310, 715, color=BLUE, lw=4.0, alpha=a_a53, glow=True)
    # Animated glowing packet dot
    if a_a53 > 0.3:
        px = lerp(1190, 1305, (t * 1.1) % 1.0)
        ctx.set_source_rgba(YELLOW[0], YELLOW[1], YELLOW[2], a_a53)
        ctx.arc(px, 715, 7.0, 0, 2 * math.pi)
        ctx.fill()


def scene_ch3_02_fixed_point(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    draw_header(ctx, "Fixed-Point Precision: Stage 1 v1 → v2", "Why upgrading 24-bit PI → 32-bit PI & 36-bit → 40-bit NCO unlocked nav-grade floors", alpha=ramp(u, 0.0, 0.12), accent=TEAL)

    # Left: Bit-width comparison cards
    a1 = ramp(u, 0.10, 0.28)
    draw_card(ctx, 90, 225, 760, 285, stroke_col=RED, alpha=a1)
    draw_text(ctx, "Stage 1 v1 (Initial Silicon)", 125, 275, size=27, color=RED, alpha=a1, bold=True, family="DejaVu Sans")
    draw_text(ctx, "• 24-bit PI outputs (Q10.14)", 125, 330, size=23, color=WHITE, alpha=a1, family="DejaVu Sans Mono")
    draw_text(ctx, "• 36-bit NCO frequency word", 125, 372, size=23, color=WHITE, alpha=a1, family="DejaVu Sans Mono")
    draw_text(ctx, "→ Quantization step ≈ 15 °/hr!", 125, 435, size=29, color=RED, alpha=a1, bold=True, family="DejaVu Sans")
    draw_text(ctx, "Masking subtle thermal & bias physics", 125, 476, size=20, color=MUTED, alpha=a1, family="DejaVu Sans")

    a2 = ramp(u, 0.36, 0.54)
    draw_card(ctx, 90, 555, 760, 315, stroke_col=GREEN, alpha=a2, glow=True)
    draw_text(ctx, "Stage 1 v2 (Nav-Grade Fixed Point)", 125, 605, size=27, color=GREEN, alpha=a2, bold=True, family="DejaVu Sans")
    draw_text(ctx, "• 32-bit PI outputs (Q10.22 · 256× finer!)", 125, 660, size=23, color=WHITE, alpha=a2, family="DejaVu Sans Mono")
    draw_text(ctx, "• 40-bit NCO (0.9 µHz/LSB · 16× finer!)", 125, 702, size=23, color=WHITE, alpha=a2, family="DejaVu Sans Mono")
    draw_text(ctx, "→ 0.0274 °/hr Live Floor (215× cleaner!)", 125, 768, size=28, color=YELLOW, alpha=a2, bold=True, family="DejaVu Sans")
    draw_text(ctx, "10× quieter than physical DRG thermal ARW!", 125, 815, size=21, color=TEAL, alpha=a2, bold=True, family="DejaVu Sans")

    # Right: Log-log ADEV comparison plot (v1 floor vs thermal ARW vs v2 floor)
    pb = PlotBox(915, 225, 920, 645, (0.01, 10.0), (0.01, 100.0), title="Live ZUBoard 1CG 30 s Allan Deviation Floor", xlabel="Averaging Time τ (s)", ylabel="ADEV (°/hr)", logx=True, logy=True)
    a_p = ramp(u, 0.42, 0.56)
    pb.draw_axes(ctx, alpha=a_p)
    taus = np.geomspace(0.01, 10.0, 80)
    arw_phys = 0.85 / np.sqrt(taus)
    v1_floor = np.maximum(12.0, 25.0 / np.sqrt(taus))
    v2_floor = 0.086 / np.sqrt(taus)
    pb.draw_curve(ctx, taus, v1_floor, color=RED, lw=3.0, frac=ramp(u, 0.46, 0.72), alpha=a_p, dash=[8, 5])
    pb.draw_curve(ctx, taus, arw_phys, color=BLUE, lw=3.2, frac=ramp(u, 0.52, 0.78), alpha=a_p)
    pb.draw_curve(ctx, taus, v2_floor, color=GREEN, lw=3.8, frac=ramp(u, 0.60, 0.90), alpha=a_p, glow=True)

    draw_text(ctx, "v1 Quantization Wall (~15 °/hr)", 1350, 355, size=21, color=RED, alpha=ramp(u, 0.64, 0.78), bold=True, family="DejaVu Sans")
    draw_text(ctx, "Physical DRG Thermal ARW", 1365, 530, size=21, color=BLUE, alpha=ramp(u, 0.68, 0.82), bold=True, family="DejaVu Sans")
    draw_text(ctx, "v2 Live Fixed-Point Floor: 0.0274 °/hr!", 1255, 765, size=22, color=GREEN, alpha=ramp(u, 0.76, 0.92), bold=True, family="DejaVu Sans")


def scene_ch3_03_bugs(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    draw_header(ctx, "Real Silicon Bring-Up War Stories", "Two subtle hardware bugs crushed on the way to rock-solid Gigabit telemetry", alpha=ramp(u, 0.0, 0.12), accent=RED)

    # Left: Bug #01 — A53 / R5F DDR4 Collision
    a1 = ramp(u, 0.08, 0.22)
    draw_card(ctx, 85, 225, 845, 650, stroke_col=RED if u < 0.42 else GREEN, alpha=a1, glow=(u >= 0.42))
    draw_text(ctx, "Bug #01: A53 / R5F DDR4 Collision", 507, 275, size=28, color=WHITE, alpha=a1, align="center", bold=True, family="DejaVu Sans")
    sep = ramp(u, 0.30, 0.48)
    # DDR4 memory bar
    draw_card(ctx, 165, 355, 685, 110, stroke_col=BLUE, fill_col=(0.12, 0.25, 0.38), alpha=a1)
    draw_text(ctx, "Cortex-A53 lwIP Heap  (0x0000_0000 – 0x0FFF_FFFF)", 507, 420, size=21, color=WHITE, alpha=a1, align="center", bold=True, family="DejaVu Sans Mono")
    # R5F bar overlapping initially, then sliding cleanly down to 0x1000_0000!
    y_r5 = lerp(415, 515, sep)
    draw_card(ctx, 165, y_r5, 685, 110, stroke_col=RED if sep < 0.7 else GREEN, fill_col=(0.35, 0.12, 0.14) if sep < 0.7 else (0.10, 0.28, 0.20), alpha=a1)
    lbl_r5 = "COLLISION! R5F Linker Overlaps A53!" if sep < 0.5 else "R5F Partitioned Cleanly (0x1000_0000 – 0x1FFF_FFFF)"
    draw_text(ctx, lbl_r5, 507, y_r5 + 64, size=20, color=YELLOW if sep < 0.5 else GREEN, alpha=a1, align="center", bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, "Fix: Strict Vitis lscript.ld memory partition", 507, 705, size=23, color=GREEN, alpha=ramp(u, 0.38, 0.52), align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "Zero silent stack corruption across 24/7 DMA bursts", 507, 748, size=20, color=MUTED, alpha=ramp(u, 0.42, 0.56), align="center", family="DejaVu Sans")

    # Right: Bug #02 — KSZ9131 RGMII TXC DLL Eye Diagram
    a2 = ramp(u, 0.48, 0.62)
    open_eye = ramp(u, 0.68, 0.86)
    draw_card(ctx, 990, 225, 845, 650, stroke_col=GOLD if open_eye < 0.6 else GREEN, alpha=a2, glow=(open_eye >= 0.6))
    draw_text(ctx, "Bug #02: KSZ9131 RGMII TXC DLL", 1412, 275, size=28, color=WHITE, alpha=a2, align="center", bold=True, family="DejaVu Sans")

    pb = PlotBox(1045, 325, 735, 310, (0, 2), (-1.2, 1.2), title="RGMII Transmit Data Eye vs. TXC Edge", xlabel="UI (Clock Phase)", ylabel="V_TXD")
    pb.draw_axes(ctx, alpha=a2)
    xs = np.linspace(0, 2, 220)
    shift = lerp(0.0, 0.5, open_eye)
    eye_hi = np.tanh(7.0 * np.sin(math.pi * (xs + shift)))
    eye_lo = -eye_hi
    pb.draw_curve(ctx, xs, eye_hi, color=GREEN if open_eye > 0.5 else RED, lw=3.2, alpha=a2, glow=True)
    pb.draw_curve(ctx, xs, eye_lo, color=GREEN if open_eye > 0.5 else RED, lw=3.2, alpha=a2, glow=True)
    # Sampling clock vertical line at x = 1.0
    px_clk, _ = pb.map_pt(1.0, 0.0)
    ctx.set_source_rgba(YELLOW[0], YELLOW[1], YELLOW[2], 0.9 * a2)
    ctx.set_line_width(3.0)
    ctx.move_to(px_clk, pb.pt); ctx.line_to(px_clk, pb.pb)
    ctx.stroke()
    draw_text(ctx, "TXC Sample", px_clk + 12, pb.pt + 28, size=18, color=YELLOW, alpha=a2, bold=True, family="DejaVu Sans")

    reg_txt = "MMD2 0x4D = 0x16D1 (Eye Closed → Drops)" if open_eye < 0.5 else "MMD2 0x4D = 0x06D1 (Eye Wide Open → 0% Loss!)"
    draw_text(ctx, reg_txt, 1412, 705, size=22, color=RED if open_eye < 0.5 else GREEN, alpha=a2, align="center", bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, "0.30 ms Gigabit UDP ping & zero dropped frames", 1412, 750, size=20, color=MUTED, alpha=ramp(u, 0.78, 0.92), align="center", family="DejaVu Sans")


def scene_ch4_01_quad_and_64(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    draw_header(ctx, "64-Electrode Electrostatics & Mode Pinning", "100 V bias tuning pulls nanometer etch asymmetry back into mode match", alpha=ramp(u, 0.0, 0.12), accent=GOLD)

    cx, cy = 550, 545
    # Start tilted/split with large quadrature error, then 64 electrodes pull it cleanly into mode match!
    pin_prog = ramp(u, 0.45, 0.85)
    tilt = lerp(0.32, 0.0, pin_prog)
    ax = 38.0 * math.sin(t * 3.5)
    ay = lerp(34.0, 2.0, pin_prog) * math.cos(t * 3.5)  # 90-deg out of phase = quadrature!
    draw_ring_n2(ctx, cx, cy, 215, ax, ay, rot_angle=tilt, n_electrodes=64, ring_color=BLUE, sense_color=RED if pin_prog < 0.6 else GREEN, alpha=1.0)
    draw_text(ctx, "64 Perimeter Electrodes (100 V ± 20 V)", cx, 875, size=22, color=GOLD, alpha=ramp(u, 0.30, 0.45), align="center", bold=True, family="DejaVu Sans")

    # Right: Stiffness asymmetry vs 100V electrostatic softening cards
    a1 = ramp(u, 0.12, 0.28)
    draw_card(ctx, 1000, 225, 830, 200, stroke_col=RED, alpha=a1)
    draw_text(ctx, "1. Fabrication Stiffness Asymmetry (k_xy)", 1035, 272, size=25, color=RED, alpha=a1, bold=True, family="DejaVu Sans")
    draw_text(ctx, "Nanometer DRIE etch error splits f₁ ≠ f₂ and tilts axes.", 1035, 318, size=21, color=WHITE, alpha=a1, family="DejaVu Sans")
    draw_text(ctx, "Creates > 120 °/s quadrature signal just 90° from rate!", 1035, 360, size=22, color=YELLOW, alpha=a1, bold=True, family="DejaVu Sans")
    draw_text(ctx, "A 0.1° phase error leaks 0.21 °/s = 750 °/hr bias!", 1035, 400, size=20, color=MUTED, alpha=a1, family="DejaVu Sans")

    a2 = ramp(u, 0.42, 0.58)
    draw_card(ctx, 1000, 465, 830, 200, stroke_col=GOLD, alpha=a2, glow=True)
    draw_text(ctx, "2. 100 V Electrostatic Negative Spring Softening", 1035, 512, size=25, color=GOLD, alpha=a2, bold=True, family="DejaVu Sans")
    draw_text(ctx, "k_elec = −ε₀ A V² / d³   →   tunes f₁ → f₂ and nulls k_xy!", 1035, 560, size=22, color=WHITE, alpha=a2, bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, "Pins the n=2 cloverleaf cleanly onto target angle θ_pin.", 1035, 606, size=21, color=TEAL, alpha=a2, family="DejaVu Sans")

    a3 = ramp(u, 0.70, 0.86)
    draw_card(ctx, 1000, 705, 830, 145, stroke_col=GREEN, alpha=a3)
    draw_text(ctx, "3. Remaining Residual Quadrature → CLQ Loop", 1035, 752, size=24, color=GREEN, alpha=a3, bold=True, family="DejaVu Sans")
    draw_text(ctx, "Fine electrostatic CLQAdj tracks slow thermal residual continuously.", 1035, 798, size=21, color=WHITE, alpha=a3, family="DejaVu Sans")


def scene_ch4_02_ringdown_tumble(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    draw_header(ctx, "Stage 1 v3 Hardware Bench Probes", "Live ZUBoard 1CG Free Ringdown Q-Fit & ±1 g Gravity Tumble", alpha=ramp(u, 0.0, 0.12), accent=TEAL)

    # Left: Free Ringdown Q-Fit (Q = 100,003, R² = 0.99996!)
    p1 = PlotBox(85, 225, 845, 570, (0, 6.0), (0.05, 1.15), title="1. Live Silicon Ringdown Q-Fit (Turbo TICK_DIV = 58)", xlabel="Time Since Drive Shutoff (s)", ylabel="Amplitude |a(t)|")
    a1 = ramp(u, 0.08, 0.22)
    p1.draw_axes(ctx, alpha=a1)
    tr = np.linspace(0, 6.0, 200)
    tau_q = 100003.0 / (math.pi * 11200.0)
    amp = np.exp(-tr / tau_q)
    p1.draw_curve(ctx, tr, amp, color=BLUE, lw=3.6, frac=ramp(u, 0.14, 0.48), alpha=a1, glow=True)
    draw_card(ctx, 375, 315, 510, 175, stroke_col=GREEN, alpha=ramp(u, 0.32, 0.48), glow=True)
    draw_text(ctx, "Measured Live on XCZU1CG:", 630, 358, size=21, color=MUTED, alpha=ramp(u, 0.32, 0.48), align="center", family="DejaVu Sans")
    draw_text(ctx, "Q = 100,003", 630, 415, size=42, color=GREEN, alpha=ramp(u, 0.36, 0.50), align="center", bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, "+0.003% error · R² = 0.99996", 630, 458, size=21, color=YELLOW, alpha=ramp(u, 0.40, 0.54), align="center", family="DejaVu Sans Mono")

    # Right: ±1g Gravity Tumble & SY_SETPOINT Coupling
    p2 = PlotBox(990, 225, 845, 570, (0, 360), (-400, 6400), title="2. ±1 g Gravity Tumble: 2Δω(g)·SY Coupling Explosion", xlabel="Roll Angle in Gravity Field (deg)", ylabel="Rate Bias (°/hr)")
    a2 = ramp(u, 0.46, 0.60)
    p2.draw_axes(ctx, alpha=a2)
    ang = np.linspace(0, 360, 73)
    g = np.sin(np.deg2rad(ang))
    b_clean = 145.0 * g + 20.0 * g * g
    b_sy = 3237.0 + 2635.0 * g + 45.0 * g * g
    fr2 = ramp(u, 0.52, 0.88)
    p2.draw_curve(ctx, ang, b_clean, color=TEAL, lw=3.2, frac=fr2, alpha=a2)
    p2.draw_curve(ctx, ang, b_sy, color=RED, lw=3.8, frac=fr2, alpha=a2, glow=True)
    draw_text(ctx, "SY_ref = 0 → Flat 304 °/hr p2p", 1410, 700, size=20, color=TEAL, alpha=ramp(u, 0.68, 0.82), align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "+0.2% SY_SETPOINT Error → +3,237 °/hr Bias!", 1410, 355, size=21, color=RED, alpha=ramp(u, 0.74, 0.90), align="center", bold=True, family="DejaVu Sans")

    draw_text(ctx, "Tiny quadrature-null offsets amplify gravity & thermal frequency shifts by orders of magnitude.", W * 0.5, 868, size=23, color=MUTED, alpha=ramp(u, 0.78, 0.92), align="center", family="DejaVu Sans")


def scene_ch5_01_selfcal_idea(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    draw_header(ctx, "SelfCal: Observing dQ Without Stopping the Gyro", "Injecting a ±3.5 dps sinewave on top of the FTR setpoint SX_ref", alpha=ramp(u, 0.0, 0.12), accent=GREEN)

    # Left: Ring rocking slightly back and forth by ±Δθ under SX_ref sine dither!
    cx, cy = 485, 540
    dith = math.sin(t * 2.6) * ramp(u, 0.22, 0.40)
    ax = 38.0 * math.sin(t * 4.5)
    ay = 14.0 * dith * math.sin(t * 4.5)
    draw_ring_n2(ctx, cx, cy, 200, ax, ay, rot_angle=0.14 * dith, n_electrodes=16, ring_color=BLUE, sense_color=GREEN, alpha=1.0)
    # Damping asymmetry ellipse dashed hint (dQ axis)
    ctx.save()
    ctx.translate(cx, cy)
    ctx.rotate(0.45)
    ctx.set_dash([8, 6])
    ctx.set_source_rgba(RED[0], RED[1], RED[2], 0.7 * ramp(u, 0.10, 0.25))
    ctx.set_line_width(2.5)
    ctx.move_to(-255, 0); ctx.line_to(255, 0)
    ctx.stroke()
    ctx.restore()
    draw_text(ctx, "Anisodamping Axis (dQ)", cx + 125, cy + 225, size=20, color=RED, alpha=ramp(u, 0.12, 0.28), bold=True, family="DejaVu Sans")
    draw_text(ctx, "Standing wave rocks ±Δθ", cx, cy + 275, size=22, color=GREEN, alpha=ramp(u, 0.32, 0.48), align="center", bold=True, family="DejaVu Sans")

    # Right: Signal flow of FTR-setpoint dither -> SelfCal lock-in -> online bias cancel
    p1 = PlotBox(920, 225, 900, 290, (0, 6), (-4.5, 4.5), title="FTR-Setpoint Sine Dither: SX_ref(t) = A_d sin(ω_d t)", xlabel="Time (s)", ylabel="Rate Eq (°/s)")
    a_p = ramp(u, 0.30, 0.44)
    p1.draw_axes(ctx, alpha=a_p)
    xs = np.linspace(0, 6, 260)
    ys = 3.5 * np.sin(2 * math.pi * 0.7 * xs)
    p1.draw_curve(ctx, xs, ys, color=GREEN, lw=3.4, frac=ramp(u, 0.35, 0.72), alpha=a_p, glow=True)

    a_c = ramp(u, 0.56, 0.72)
    draw_card(ctx, 920, 560, 900, 300, stroke_col=BLUE, alpha=a_c, glow=True)
    draw_text(ctx, "How Online SelfCal Extracts & Subtracts Drift", 1370, 610, size=26, color=BLUE, alpha=a_c, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "1. Add ±3.5 dps sinewave onto SX_ref (FTR setpoint).", 960, 665, size=22, color=WHITE, alpha=a_c, family="DejaVu Sans")
    draw_text(ctx, "2. Rocking the wave modulates dQ into a known dither tone.", 960, 712, size=22, color=WHITE, alpha=a_c, family="DejaVu Sans")
    draw_text(ctx, "3. Lock-in demod at DITHER_DEMOD_PHASE estimates dQ live.", 960, 759, size=22, color=YELLOW, alpha=a_c, bold=True, family="DejaVu Sans")
    draw_text(ctx, "4. Subtract estimated dQ bias continuously — zero downtime!", 960, 806, size=22, color=GREEN, alpha=a_c, bold=True, family="DejaVu Sans")


def scene_ch5_02_tob_fixes(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict) -> None:
    draw_header(ctx, "Pillar 1: Turn-On Bias (1.12 → 0.028 dph)", "CLQAdv (2×) + Optimal DITHER_DEMOD_PHASE 131.1° (20×) + Auto-Track (39×)", alpha=ramp(u, 0.0, 0.12), accent=GREEN)

    p1d = data["selfcal"]["pillar1"]
    # Left: Real V-curve from selfcal_sim_data.json!
    pb = PlotBox(85, 225, 955, 620, (128.0, 131.9), (0.0, 0.65), title="DITHER_DEMOD_PHASE Sweep V-Curve (Real ODE Model)", xlabel="DITHER_DEMOD_PHASE (deg)", ylabel="Turn-On Bias STDEV (dph)")
    a_p = ramp(u, 0.10, 0.22)
    pb.draw_axes(ctx, alpha=a_p)
    ph = p1d["sweep_phases_deg"]
    st = p1d["sweep_stdevs_dph"]
    # Target line 0.16 dph
    pb.draw_curve(ctx, [128.0, 131.9], [0.16, 0.16], color=YELLOW, lw=2.2, alpha=a_p, dash=[9, 6])
    draw_text(ctx, "Target ≤ 0.16 dph", 265, pb.map_pt(128.5, 0.175)[1], size=18, color=YELLOW, alpha=a_p, bold=True, family="DejaVu Sans")
    pb.draw_curve(ctx, ph, st, color=BLUE, lw=3.8, frac=ramp(u, 0.26, 0.68), alpha=a_p, glow=True, markers=True)

    # Moving glowing bead sliding from 128.2° down into the 131.1° null!
    bead_f = ramp(u, 0.45, 0.78)
    idx_f = bead_f * (len(ph) - 3)
    i0 = min(len(ph) - 2, int(idx_f))
    bx = lerp(ph[i0], ph[i0 + 1], idx_f - i0)
    by = lerp(st[i0], st[i0 + 1], idx_f - i0)
    bpx, bpy = pb.map_pt(bx, by)
    ctx.set_source_rgba(GREEN[0], GREEN[1], GREEN[2], 0.30 * a_p)
    ctx.arc(bpx, bpy, 18, 0, 2 * math.pi); ctx.fill()
    ctx.set_source_rgba(GREEN[0], GREEN[1], GREEN[2], a_p)
    ctx.arc(bpx, bpy, 8.5, 0, 2 * math.pi); ctx.fill()
    draw_text(ctx, f"{bx:.1f}° → {by:.3f} dph", bpx - 10, bpy - 24, size=19, color=GREEN, alpha=ramp(u, 0.42, 0.55), align="center", bold=True, family="DejaVu Sans Mono")

    # Right: Waterfall of all 4 modes
    bars = [
        ("Baseline (128.2°, std CLQ)", 1.12, RED, 0.14),
        ("Fix 1A: + CLQAdv = 1 (2×)", 0.56, GOLD, 0.32),
        ("Fix 1B: + Opt Phase 131.1°", 0.041, BLUE, 0.56),
        ("Fix 1C: + Online Auto-Track", 0.028, GREEN, 0.74),
    ]
    draw_card(ctx, 1085, 225, 750, 620, stroke_col=CARD_LINE, fill_col=(0.065, 0.088, 0.135), alpha=a_p)
    draw_text(ctx, "Turn-On Bias STDEV Waterfall (39× Drop!)", 1460, 272, size=24, color=WHITE, alpha=a_p, align="center", bold=True, family="DejaVu Sans")
    for i, (lbl, val, col, t0) in enumerate(bars):
        ai = ramp(u, t0, t0 + 0.14)
        y0 = 330 + i * 122
        draw_text(ctx, lbl, 1125, y0, size=21, color=WHITE, alpha=ai, bold=True, family="DejaVu Sans")
        bw = max(18.0, (val / 1.2) * 560.0) * ai
        ctx.set_source_rgba(col[0], col[1], col[2], 0.88 * ai)
        ctx.rectangle(1125, y0 + 16, bw, 40)
        ctx.fill()
        draw_text(ctx, f"{val:.3f} dph", 1140 + bw, y0 + 44, size=21, color=col, alpha=ai, bold=True, family="DejaVu Sans Mono")
