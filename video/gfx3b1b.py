"""3Blue1Brown-style PyCairo + Computer Modern MathTex visual primitives (1920x1080)."""

from __future__ import annotations
import math
from pathlib import Path
import sys

if "/usr/lib/python3/dist-packages" not in sys.path:
    sys.path.append("/usr/lib/python3/dist-packages")

import cairo
import numpy as np

W, H = 1920, 1080

# Signature 3Blue1Brown palette (RGB 0..1)
BG_CENTER = (0.075, 0.102, 0.155)
BG_EDGE   = (0.035, 0.047, 0.075)
CARD_BG   = (0.095, 0.130, 0.195)
CARD_LINE = (0.200, 0.275, 0.390)

BLUE   = (0.345, 0.769, 0.867)  # #58C4DD (iconic 3B1B blue)
TEAL   = (0.361, 0.816, 0.702)  # #5CD0B3
YELLOW = (0.988, 0.855, 0.349)  # #FCDA59
GOLD   = (0.941, 0.675, 0.373)  # #F0AC5F
GREEN  = (0.514, 0.757, 0.404)  # #83C167
RED    = (0.988, 0.384, 0.333)  # #FC6255
PURPLE = (0.690, 0.518, 0.875)  # #B084DF
WHITE  = (0.930, 0.945, 0.970)  # #EDF1F7
MUTED  = (0.560, 0.630, 0.745)


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else (hi if x > hi else x)


def smooth(t: float) -> float:
    """Classic 3B1B quintic smoothstep easing."""
    x = clamp(t)
    return x * x * x * (x * (6.0 * x - 15.0) + 10.0)


def ramp(u: float, t0: float, t1: float) -> float:
    if t1 <= t0:
        return 1.0 if u >= t0 else 0.0
    return smooth((u - t0) / (t1 - t0))


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def draw_background(ctx: cairo.Context, grid_alpha: float = 0.055) -> None:
    pat = cairo.RadialGradient(W * 0.5, H * 0.46, 60, W * 0.5, H * 0.5, W * 0.72)
    pat.add_color_stop_rgb(0.0, *BG_CENTER)
    pat.add_color_stop_rgb(1.0, *BG_EDGE)
    ctx.set_source(pat)
    ctx.rectangle(0, 0, W, H)
    ctx.fill()

    if grid_alpha > 0:
        ctx.set_source_rgba(BLUE[0], BLUE[1], BLUE[2], grid_alpha)
        ctx.set_line_width(1.0)
        step = 64
        for x in range(0, W, step):
            ctx.move_to(x + 0.5, 0)
            ctx.line_to(x + 0.5, H)
        for y in range(0, H, step):
            ctx.move_to(0, y + 0.5)
            ctx.line_to(W, y + 0.5)
        ctx.stroke()


def rounded_rect(ctx: cairo.Context, x: float, y: float, w: float, h: float, r: float = 16.0) -> None:
    r = min(r, w * 0.5, h * 0.5)
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()


def draw_card(
    ctx: cairo.Context,
    x: float,
    y: float,
    w: float,
    h: float,
    stroke_col=CARD_LINE,
    fill_col=CARD_BG,
    alpha: float = 1.0,
    r: float = 16.0,
    lw: float = 2.0,
    glow: bool = False,
) -> None:
    if alpha <= 0.005:
        return
    if glow:
        for k in (10, 5):
            rounded_rect(ctx, x - k * 0.4, y - k * 0.4, w + k * 0.8, h + k * 0.8, r + k * 0.3)
            ctx.set_source_rgba(stroke_col[0], stroke_col[1], stroke_col[2], 0.10 * alpha)
            ctx.set_line_width(k)
            ctx.stroke()
    rounded_rect(ctx, x, y, w, h, r)
    ctx.set_source_rgba(fill_col[0], fill_col[1], fill_col[2], 0.90 * alpha)
    ctx.fill_preserve()
    ctx.set_source_rgba(stroke_col[0], stroke_col[1], stroke_col[2], 0.92 * alpha)
    ctx.set_line_width(lw)
    ctx.stroke()


def draw_text(
    ctx: cairo.Context,
    text: str,
    x: float,
    y: float,
    size: float = 30.0,
    color=WHITE,
    alpha: float = 1.0,
    align: str = "left",
    bold: bool = False,
    family: str = "DejaVu Serif",
    italic: bool = False,
) -> None:
    if alpha <= 0.005 or not text:
        return
    slant = cairo.FONT_SLANT_ITALIC if italic else cairo.FONT_SLANT_NORMAL
    weight = cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL
    ctx.select_font_face(family, slant, weight)
    ctx.set_font_size(size)
    ext = ctx.text_extents(text)
    dx = 0.0
    if align == "center":
        dx = -(ext.width * 0.5 + ext.x_bearing)
    elif align == "right":
        dx = -(ext.width + ext.x_bearing)
    ctx.set_source_rgba(color[0], color[1], color[2], alpha)
    ctx.move_to(x + dx, y)
    ctx.show_text(text)


def draw_header(ctx: cairo.Context, title: str, subtitle: str = "", alpha: float = 1.0, accent=BLUE) -> None:
    draw_text(ctx, title, W * 0.5, 92, size=46, color=WHITE, alpha=alpha, align="center", bold=True)
    # Animated accent underline
    uw = 520 * smooth(alpha)
    ctx.set_source_rgba(accent[0], accent[1], accent[2], 0.85 * alpha)
    ctx.set_line_width(3.0)
    ctx.move_to(W * 0.5 - uw * 0.5, 110)
    ctx.line_to(W * 0.5 + uw * 0.5, 110)
    ctx.stroke()
    if subtitle:
        draw_text(ctx, subtitle, W * 0.5, 146, size=24, color=MUTED, alpha=0.95 * alpha, align="center", family="DejaVu Sans")


def draw_chrome(ctx: cairo.Context, chapter_title: str, global_frac: float) -> None:
    # Subtle bottom-left chapter breadcrumb pill (never touches top titles!)
    ctx.select_font_face("DejaVu Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    ctx.set_font_size(16)
    pill_w = max(220.0, ctx.text_extents(chapter_title).width + 38.0)
    rounded_rect(ctx, 28, H - 50, pill_w, 32, 16)
    ctx.set_source_rgba(0.06, 0.09, 0.15, 0.84)
    ctx.fill_preserve()
    ctx.set_source_rgba(BLUE[0], BLUE[1], BLUE[2], 0.35)
    ctx.set_line_width(1.2)
    ctx.stroke()
    draw_text(ctx, chapter_title, 47, H - 28, size=16, color=BLUE, alpha=0.92, family="DejaVu Sans", bold=True)

    # Subtle bottom progress hairline
    ctx.set_source_rgba(1, 1, 1, 0.10)
    ctx.rectangle(0, H - 5, W, 5)
    ctx.fill()
    ctx.set_source_rgba(BLUE[0], BLUE[1], BLUE[2], 0.85)
    ctx.rectangle(0, H - 5, W * clamp(global_frac), 5)
    ctx.fill()


def draw_arrow(
    ctx: cairo.Context,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color=YELLOW,
    lw: float = 3.5,
    alpha: float = 1.0,
    frac: float = 1.0,
    head: float = 15.0,
    glow: bool = False,
) -> None:
    frac = clamp(frac)
    if alpha <= 0.005 or frac <= 0.01:
        return
    xe = lerp(x0, x1, frac)
    ye = lerp(y0, y1, frac)
    ang = math.atan2(y1 - y0, x1 - x0)
    if glow:
        ctx.set_source_rgba(color[0], color[1], color[2], 0.22 * alpha)
        ctx.set_line_width(lw * 3.2)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.move_to(x0, y0)
        ctx.line_to(xe, ye)
        ctx.stroke()
    ctx.set_source_rgba(color[0], color[1], color[2], alpha)
    ctx.set_line_width(lw)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.move_to(x0, y0)
    ctx.line_to(xe, ye)
    ctx.stroke()
    # Arrowhead
    ctx.move_to(xe, ye)
    ctx.line_to(xe - head * math.cos(ang - 0.42), ye - head * math.sin(ang - 0.42))
    ctx.line_to(xe - head * math.cos(ang + 0.42), ye - head * math.sin(ang + 0.42))
    ctx.close_path()
    ctx.fill()


def draw_ring_n2(
    ctx: cairo.Context,
    cx: float,
    cy: float,
    R: float,
    amp_x: float,
    amp_y: float,
    rot_angle: float = 0.0,
    n_electrodes: int = 0,
    ring_color=BLUE,
    sense_color=YELLOW,
    alpha: float = 1.0,
    show_nodes: bool = True,
) -> None:
    """Draw a glowing n=2 flexing MEMS DRG wineglass ring with optional 64 electrodes."""
    if alpha <= 0.01:
        return
    # Optional outer electrodes (16 or 64)
    if n_electrodes > 0:
        r_e0 = R + 24
        r_e1 = R + 42
        for k in range(n_electrodes):
            th = (2.0 * math.pi * k) / n_electrodes + rot_angle
            col = BLUE if (k % 4 in (0, 2)) else GOLD
            ctx.set_source_rgba(col[0], col[1], col[2], 0.55 * alpha)
            ctx.set_line_width(max(2.0, 260.0 / n_electrodes))
            ctx.move_to(cx + r_e0 * math.cos(th), cy + r_e0 * math.sin(th))
            ctx.line_to(cx + r_e1 * math.cos(th), cy + r_e1 * math.sin(th))
            ctx.stroke()

    # Undistorted reference dashed circle
    ctx.save()
    ctx.set_dash([7.0, 7.0])
    ctx.set_source_rgba(MUTED[0], MUTED[1], MUTED[2], 0.35 * alpha)
    ctx.set_line_width(1.6)
    ctx.arc(cx, cy, R, 0, 2.0 * math.pi)
    ctx.stroke()
    ctx.restore()

    # Flexing n=2 contour (3 concentric silicon ring shells for authentic DRG look!)
    n_pts = 180
    for shell_scale, lw_s, a_s in [(1.0, 6.0, 0.95), (0.86, 2.6, 0.55), (0.72, 2.0, 0.35)]:
        pts = []
        for i in range(n_pts + 1):
            th = (2.0 * math.pi * i) / n_pts
            dr = amp_x * math.cos(2.0 * (th - rot_angle)) + amp_y * math.sin(2.0 * (th - rot_angle))
            rr = (R + dr) * shell_scale
            pts.append((cx + rr * math.cos(th), cy + rr * math.sin(th)))
        # Glow halo on outer shell
        if shell_scale == 1.0:
            ctx.set_source_rgba(ring_color[0], ring_color[1], ring_color[2], 0.18 * alpha)
            ctx.set_line_width(18.0)
            ctx.move_to(*pts[0])
            for p in pts[1:]:
                ctx.line_to(*p)
            ctx.close_path()
            ctx.stroke()
        ctx.set_source_rgba(ring_color[0], ring_color[1], ring_color[2], a_s * alpha)
        ctx.set_line_width(lw_s)
        ctx.move_to(*pts[0])
        for p in pts[1:]:
            ctx.line_to(*p)
        ctx.close_path()
        ctx.stroke()

    # Center silicon anchor hub
    ctx.set_source_rgba(MUTED[0], MUTED[1], MUTED[2], 0.35 * alpha)
    ctx.arc(cx, cy, R * 0.22, 0, 2.0 * math.pi)
    ctx.fill_preserve()
    ctx.set_source_rgba(WHITE[0], WHITE[1], WHITE[2], 0.55 * alpha)
    ctx.set_line_width(2.0)
    ctx.stroke()

    if show_nodes:
        # 4 Drive antinodes (0, 90, 180, 270) & 4 Sense antinodes (45, 135, 225, 315)
        for k in range(4):
            th_d = rot_angle + k * math.pi * 0.5
            rr_d = R + amp_x * math.cos(2.0 * (th_d - rot_angle))
            ctx.set_source_rgba(ring_color[0], ring_color[1], ring_color[2], 0.95 * alpha)
            ctx.arc(cx + rr_d * math.cos(th_d), cy + rr_d * math.sin(th_d), 6.5, 0, 2 * math.pi)
            ctx.fill()

            th_s = rot_angle + math.pi * 0.25 + k * math.pi * 0.5
            rr_s = R + amp_y * math.sin(2.0 * (th_s - rot_angle))
            ctx.set_source_rgba(sense_color[0], sense_color[1], sense_color[2], 0.92 * alpha)
            ctx.arc(cx + rr_s * math.cos(th_s), cy + rr_s * math.sin(th_s), 5.5, 0, 2 * math.pi)
            ctx.fill()


class PlotBox:
    """Crisp 3Blue1Brown-style animated vector plot box with linear or log axes."""

    def __init__(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        xlim: tuple[float, float],
        ylim: tuple[float, float],
        title: str = "",
        xlabel: str = "",
        ylabel: str = "",
        logx: bool = False,
        logy: bool = False,
    ) -> None:
        self.x, self.y, self.w, self.h = x, y, w, h
        self.xlim, self.ylim = xlim, ylim
        self.title, self.xlabel, self.ylabel = title, xlabel, ylabel
        self.logx, self.logy = logx, logy
        self.pl = x + 84
        self.pr = x + w - 28
        self.pt = y + 54
        self.pb = y + h - 58

    def map_pt(self, xv: float, yv: float) -> tuple[float, float]:
        if self.logx:
            fx = (math.log10(max(xv, 1e-12)) - math.log10(self.xlim[0])) / (math.log10(self.xlim[1]) - math.log10(self.xlim[0]))
        else:
            fx = (xv - self.xlim[0]) / max(self.xlim[1] - self.xlim[0], 1e-12)
        if self.logy:
            fy = (math.log10(max(yv, 1e-12)) - math.log10(self.ylim[0])) / (math.log10(self.ylim[1]) - math.log10(self.ylim[0]))
        else:
            fy = (yv - self.ylim[0]) / max(self.ylim[1] - self.ylim[0], 1e-12)
        px = self.pl + clamp(fx, -0.05, 1.05) * (self.pr - self.pl)
        py = self.pb - clamp(fy, -0.05, 1.05) * (self.pb - self.pt)
        return px, py

    def draw_axes(self, ctx: cairo.Context, alpha: float = 1.0, xticks=None, yticks=None) -> None:
        draw_card(ctx, self.x, self.y, self.w, self.h, stroke_col=CARD_LINE, fill_col=(0.065, 0.088, 0.135), alpha=alpha, r=14, lw=1.6)
        if self.title:
            draw_text(ctx, self.title, self.x + self.w * 0.5, self.y + 34, size=22, color=WHITE, alpha=alpha, align="center", bold=True, family="DejaVu Sans")

        # Grid & ticks
        if xticks is None:
            if self.logx:
                e0 = int(math.floor(math.log10(self.xlim[0])))
                e1 = int(math.ceil(math.log10(self.xlim[1])))
                xticks = [10 ** e for e in range(e0, e1 + 1) if self.xlim[0] <= 10 ** e <= self.xlim[1]]
            else:
                xticks = list(np.linspace(self.xlim[0], self.xlim[1], 5))
        if yticks is None:
            if self.logy:
                e0 = int(math.floor(math.log10(self.ylim[0])))
                e1 = int(math.ceil(math.log10(self.ylim[1])))
                yticks = [10 ** e for e in range(e0, e1 + 1) if self.ylim[0] <= 10 ** e <= self.ylim[1]]
            else:
                yticks = list(np.linspace(self.ylim[0], self.ylim[1], 5))

        for xv in xticks:
            px, _ = self.map_pt(xv, self.ylim[0])
            ctx.set_source_rgba(1, 1, 1, 0.08 * alpha)
            ctx.set_line_width(1.0)
            ctx.move_to(px, self.pt)
            ctx.line_to(px, self.pb)
            ctx.stroke()
            lbl = f"{xv:g}" if self.logx else (f"{xv:.0f}" if abs(self.xlim[1] - self.xlim[0]) >= 4 else f"{xv:.1f}")
            draw_text(ctx, lbl, px, self.pb + 22, size=15, color=MUTED, alpha=alpha, align="center", family="DejaVu Sans Mono")

        for yv in yticks:
            _, py = self.map_pt(self.xlim[0], yv)
            ctx.set_source_rgba(1, 1, 1, 0.08 * alpha)
            ctx.set_line_width(1.0)
            ctx.move_to(self.pl, py)
            ctx.line_to(self.pr, py)
            ctx.stroke()
            lbl = f"{yv:g}" if self.logy else (f"{yv:.0f}" if abs(self.ylim[1] - self.ylim[0]) >= 10 else f"{yv:.2f}")
            draw_text(ctx, lbl, self.pl - 10, py + 5, size=15, color=MUTED, alpha=alpha, align="right", family="DejaVu Sans Mono")

        # Main axes
        ctx.set_source_rgba(WHITE[0], WHITE[1], WHITE[2], 0.55 * alpha)
        ctx.set_line_width(1.8)
        ctx.move_to(self.pl, self.pt)
        ctx.line_to(self.pl, self.pb)
        ctx.line_to(self.pr, self.pb)
        ctx.stroke()

        if self.xlabel:
            draw_text(ctx, self.xlabel, (self.pl + self.pr) * 0.5, self.y + self.h - 12, size=17, color=MUTED, alpha=alpha, align="center", family="DejaVu Sans")
        if self.ylabel:
            ctx.save()
            ctx.translate(self.x + 24, (self.pt + self.pb) * 0.5)
            ctx.rotate(-math.pi / 2)
            draw_text(ctx, self.ylabel, 0, 0, size=17, color=MUTED, alpha=alpha, align="center", family="DejaVu Sans")
            ctx.restore()

    def draw_curve(
        self,
        ctx: cairo.Context,
        xs,
        ys,
        color=BLUE,
        lw: float = 3.2,
        frac: float = 1.0,
        alpha: float = 1.0,
        dash=None,
        markers: bool = False,
        glow: bool = False,
    ) -> None:
        frac = clamp(frac)
        n = len(xs)
        if n < 2 or frac <= 0.005 or alpha <= 0.005:
            return
        max_f = frac * (n - 1)
        idx_end = int(math.floor(max_f))
        pts = [self.map_pt(float(xs[i]), float(ys[i])) for i in range(idx_end + 1)]
        if idx_end < n - 1:
            rem = max_f - idx_end
            x_i = lerp(float(xs[idx_end]), float(xs[idx_end + 1]), rem)
            y_i = lerp(float(ys[idx_end]), float(ys[idx_end + 1]), rem)
            pts.append(self.map_pt(x_i, y_i))

        ctx.save()
        ctx.rectangle(self.pl - 2, self.pt - 2, (self.pr - self.pl) + 4, (self.pb - self.pt) + 4)
        ctx.clip()
        if dash:
            ctx.set_dash(dash)
        if glow:
            ctx.set_source_rgba(color[0], color[1], color[2], 0.22 * alpha)
            ctx.set_line_width(lw * 3.0)
            ctx.move_to(*pts[0])
            for p in pts[1:]:
                ctx.line_to(*p)
            ctx.stroke()
        ctx.set_source_rgba(color[0], color[1], color[2], alpha)
        ctx.set_line_width(lw)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.move_to(*pts[0])
        for p in pts[1:]:
            ctx.line_to(*p)
        ctx.stroke()
        if markers:
            for i in range(idx_end + 1):
                px, py = pts[i]
                ctx.set_source_rgba(color[0], color[1], color[2], alpha)
                ctx.arc(px, py, 5.2, 0, 2 * math.pi)
                ctx.fill()
        ctx.restore()


# ---------------- Computer Modern MathTex Pre-Renderer ----------------
EQUATIONS: dict[str, tuple[str, str, int]] = {
    "coriolis":     (r"$\mathbf{F}_{\mathrm{Cor}} = -2\,A_g\,\Omega \times \mathbf{v}$", "#FCDA59", 36),
    "mode_n2":      (r"$r(\theta,t) = R_0 + A_x\cos(2\theta)\cos\omega_0 t + A_y\sin(2\theta)\cos\omega_0 t$", "#58C4DD", 27),
    "envelope_1st": (r"$2\tau\,\dot{A}(t) + A(t) = K\,u(t)\;\;\Longrightarrow\;\;\mathrm{1st\text{-}order\;(PI,\;no\;D!)}$", "#83C167", 29),
    "tcf_delay":    (r"$\phi_{\mathrm{plant}}(f) = -360^\circ\,\tau_d\,f \;\;\;(\tau_d \approx 55.6\,\mu\mathrm{s} \Rightarrow -0.020^\circ/\mathrm{Hz})$", "#FCDA59", 27),
    "drive_phi_eq": (r"$\phi_{\mathrm{eff}} = \phi_{\mathrm{base}} + k_F \cdot \Delta f_0\;\;\;(k_F = +0.0197^\circ/\mathrm{Hz})$", "#83C167", 28),
    "paradox_eq":   (r"$(\mathrm{Row\;2}-\mathrm{Row\;1}) = (\mathrm{Row\;4}-\mathrm{Row\;3}) = -B \;\;\;\vert\;\;\; (\mathrm{Row\;1}-\mathrm{Row\;3}) = +B_{\,V_{BT}}$", "#58C4DD", 25),
    "tan4th":       (r"$\tan(4\theta_\omega) = \dfrac{f_{\mathrm{quad}}}{\Delta f_{\mathrm{diag}}}\;\;\Longrightarrow\;\;\delta\theta_\omega \approx \dfrac{1}{4}\dfrac{\delta f_\perp}{\Delta f_{\mathrm{net}}}$", "#FCDA59", 34),
    "obs_noise":    (r"$\sigma(\hat{\theta}_\tau) \propto \dfrac{\sigma(1/Q)}{\Delta(1/Q)}$", "#B084DF", 30),
    "mimo_clq":     (r"$e_{\mathrm{CLQ}} = S_Y - S_{Y,\mathrm{ref}} - k_{\Delta\omega}\,S_X \;\;\;\vert\;\;\; |S_X - S_{X,\mathrm{ref}}| > T_{\mathrm{hi}} \Rightarrow \mathrm{FREEZE}$", "#5CD0B3", 25),
    "adev_slopes":  (r"$\sigma_y(\tau) = \sqrt{\dfrac{N^2}{\tau}\;+\;B^2\;+\;\dfrac{K^2\tau}{3}}$", "#FCDA59", 33),
    "gn_update":    (r"$\mathbf{v}_{k+1} = \mathbf{v}_k - (J^\top J + \lambda I)^{-1} J^\top \mathbf{r}(\mathbf{v}_k)$", "#58C4DD", 31),
    "tcn_quant":    (r"$y_{q10} = \mathrm{round}\!\left(\dfrac{M_c \sum w_{i8}\,x_{q10}}{2^{22}}\right)\;\;\;(\mathrm{0\text{-}LSB\;C99\;parity})$", "#83C167", 27),
    "schuler_eq":   (r"$T_S = 2\pi\sqrt{\dfrac{R_E}{g_0}} \approx 84.45\;\mathrm{min}$", "#FCDA59", 32),
    "mci_eq":       (r"$I_{\mathrm{MCI}}(\mathbf{p}) = \dfrac{1}{64}\sum_{k=1}^{64} I_k\!\left(\mathcal{W}(\mathbf{p};\,q_{I\to C}\,\Delta q_k\,q_{I\to C}^{-1})\right)$", "#5CD0B3", 25),
}


_PARULA_STOPS = np.array([
    [0.2422, 0.1504, 0.6603],
    [0.2504, 0.3280, 0.9035],
    [0.1490, 0.5081, 0.9290],
    [0.0882, 0.6540, 0.8080],
    [0.2196, 0.7490, 0.5920],
    [0.5255, 0.7882, 0.3686],
    [0.8588, 0.7529, 0.2118],
    [0.9922, 0.8588, 0.2431],
    [0.9769, 0.9839, 0.0805],
], dtype=np.float32)

_IMG_SURF_CACHE: dict[str, cairo.ImageSurface] = {}


def draw_parula_image(
    ctx: cairo.Context,
    cache_key: str,
    img_2d,
    x: float,
    y: float,
    w: float,
    h: float,
    alpha: float = 1.0,
    border_col=BLUE,
    log_stretch: float = 18.0,
) -> None:
    """Render a real 2D star-field / PSF array with MATLAB Parula colormap & log stretch."""
    if alpha <= 0.005:
        return
    if cache_key not in _IMG_SURF_CACHE:
        arr = np.asarray(img_2d, dtype=np.float32)
        p_lo = float(np.percentile(arr, 12.0))
        p_hi = max(float(np.max(arr)), p_lo + 1e-6)
        norm = np.clip((arr - p_lo) / (p_hi - p_lo), 0.0, 1.0)
        norm = np.log1p(log_stretch * norm) / math.log1p(log_stretch)
        pos = norm * (len(_PARULA_STOPS) - 1)
        idx = np.clip(pos.astype(np.int32), 0, len(_PARULA_STOPS) - 2)
        frac = (pos - idx)[..., None]
        rgb = (_PARULA_STOPS[idx] * (1.0 - frac) + _PARULA_STOPS[idx + 1] * frac)
        rgb8 = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
        hh, ww = arr.shape
        bgra = np.empty((hh, ww, 4), dtype=np.uint8)
        bgra[:, :, 0] = rgb8[:, :, 2]
        bgra[:, :, 1] = rgb8[:, :, 1]
        bgra[:, :, 2] = rgb8[:, :, 0]
        bgra[:, :, 3] = 255
        surf = cairo.ImageSurface.create_for_data(memoryview(bgra), cairo.FORMAT_ARGB32, ww, hh, ww * 4)
        # Keep backing numpy buffer alive on the surface cache tuple
        _IMG_SURF_CACHE[cache_key] = (surf, bgra)

    surf, _buf = _IMG_SURF_CACHE[cache_key]
    ctx.save()
    rounded_rect(ctx, x, y, w, h, 10.0)
    ctx.clip()
    ctx.translate(x, y)
    ctx.scale(w / float(surf.get_width()), h / float(surf.get_height()))
    ctx.set_source_surface(surf, 0, 0)
    ctx.get_source().set_filter(cairo.FILTER_BILINEAR)
    ctx.paint_with_alpha(alpha)
    ctx.restore()

    rounded_rect(ctx, x, y, w, h, 10.0)
    ctx.set_source_rgba(border_col[0], border_col[1], border_col[2], 0.88 * alpha)
    ctx.set_line_width(2.2)
    ctx.stroke()


def pre_render_equations(cache_dir: Path) -> None:
    """Render all Computer Modern LaTeX equations once at 300 DPI to transparent PNGs."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["mathtext.fontset"] = "cm"

    for key, (tex, color_hex, pt_size) in EQUATIONS.items():
        out_png = cache_dir / f"eq_{key}.png"
        if out_png.exists():
            continue
        fig = plt.figure(figsize=(12, 1.5), dpi=240)
        fig.patch.set_alpha(0.0)
        fig.text(0.5, 0.5, tex, color=color_hex, fontsize=pt_size, ha="center", va="center")
        fig.savefig(str(out_png), dpi=240, transparent=True, bbox_inches="tight", pad_inches=0.10)
        plt.close(fig)


_EQ_SURF_CACHE: dict[str, cairo.ImageSurface] = {}


def draw_eq(
    ctx: cairo.Context,
    cache_dir: Path,
    key: str,
    cx: float,
    cy: float,
    scale: float = 0.56,
    reveal: float = 1.0,
    alpha: float = 1.0,
    boxed: bool = False,
    box_col=BLUE,
    max_w: float = 0.0,
) -> None:
    """Draw a pre-rendered Computer Modern equation with smooth left-to-right write-on reveal."""
    if alpha <= 0.005 or reveal <= 0.005:
        return
    if key not in _EQ_SURF_CACHE:
        _EQ_SURF_CACHE[key] = cairo.ImageSurface.create_from_png(str(cache_dir / f"eq_{key}.png"))
    surf = _EQ_SURF_CACHE[key]
    if max_w > 0.0 and surf.get_width() * scale > max_w:
        scale = max_w / float(surf.get_width())
    sw = surf.get_width() * scale
    sh = surf.get_height() * scale
    x0 = cx - sw * 0.5
    y0 = cy - sh * 0.5
    if boxed:
        draw_card(ctx, x0 - 22, y0 - 12, sw + 44, sh + 24, stroke_col=box_col, fill_col=(0.06, 0.085, 0.13), alpha=alpha, r=14, lw=2.0, glow=True)
    ctx.save()
    ctx.rectangle(x0 - 2, y0 - 2, sw * clamp(reveal) + 4, sh + 4)
    ctx.clip()
    ctx.translate(x0, y0)
    ctx.scale(scale, scale)
    ctx.set_source_surface(surf, 0, 0)
    ctx.paint_with_alpha(alpha)
    ctx.restore()
