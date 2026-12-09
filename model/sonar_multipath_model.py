#!/usr/bin/env python3
"""
Stage 4 Golden Model: kHz-Band Underwater Sonar & Multipath Mitigation
======================================================================

Physics-grounded Python golden model for Avnet ZUBoard 1CG Stage 4:
  1. Depth-dependent Sound Speed Profile (SSP) c(z) & Snell's-law RK4 ray tracer
  2. Eigenray multipath solver (direct, surface, bottom, multi-bounce) with
     Thorp frequency-dependent absorption, geometric spreading, pressure-release
     surface phase inversion (R_s < 0), and grazing-angle seabed loss
  3. Time-varying Channel Impulse Response (CIR) waterfall & Delay-Doppler
     scattering function with wideband Doppler time-scaling s((1 + alpha) t - tau)
  4. Active sonar HFM vs. LFM wideband matched-filter ambiguity / multipath
     ghost comparison
  5. Underwater acoustic QPSK comms over severe 40-50 ms multipath:
     Unequalized vs. Linear FFE vs. Sparse IPNLMS Decision-Feedback Equalizer
     (DFE) + embedded 2nd-order PLL (float64 & Q1.15/Q1.31 fixed-point)

Usage:
  .venv/bin/python model/sonar_multipath_model.py --report studies/stage4_sonar_multipath_study.html
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal


# ---------------------------------------------------------------------------
# 1. Underwater Acoustics Physics & Environments
# ---------------------------------------------------------------------------

def thorp_absorption_db_per_km(freq_khz: float) -> float:
    """Thorp empirical acoustic absorption formula in seawater (dB/km)."""
    f2 = freq_khz * freq_khz
    return (
        0.11 * f2 / (1.0 + f2)
        + 44.0 * f2 / (4100.0 + f2)
        + 2.75e-4 * f2
        + 0.003
    )


@dataclasses.dataclass
class SonarEnvironment:
    name: str
    label: str
    water_depth_m: float
    tx_depth_m: float
    rx_depth_m: float
    range_m: float
    ssp_z_m: np.ndarray
    ssp_c_mps: np.ndarray
    surface_refl: float         # negative for pressure-release air-water boundary
    bottom_refl: float          # positive lossy seabed reflection magnitude
    surface_rms_m: float        # RMS sea-surface wave height (drives surface Doppler spread)
    surface_wave_hz: float      # dominant swell frequency (Hz)
    rel_speed_mps: float        # bulk TX-RX radial closing speed (m/s)
    fc_hz: float = 10_000.0     # acoustic carrier (10 kHz)
    fs_hz: float = 64_000.0     # acoustic sample rate (64 kHz)

    def sound_speed(self, z: float) -> float:
        return float(np.interp(z, self.ssp_z_m, self.ssp_c_mps))

    def sound_speed_grad(self, z: float, dz: float = 0.25) -> float:
        z0 = max(0.0, z - dz)
        z1 = min(self.water_depth_m, z + dz)
        if z1 <= z0:
            return 0.0
        return (self.sound_speed(z1) - self.sound_speed(z0)) / (z1 - z0)


def make_environments() -> Dict[str, SonarEnvironment]:
    """Three canonical kHz underwater environments."""
    return {
        "shallow_littoral": SonarEnvironment(
            name="shallow_littoral",
            label="Shallow Littoral (60 m, Mild Negative Gradient)",
            water_depth_m=60.0,
            tx_depth_m=18.0,
            rx_depth_m=24.0,
            range_m=550.0,
            ssp_z_m=np.array([0.0, 15.0, 35.0, 60.0]),
            ssp_c_mps=np.array([1522.0, 1518.0, 1510.0, 1506.0]),
            surface_refl=-0.92,
            bottom_refl=0.52,
            surface_rms_m=0.12,
            surface_wave_hz=0.45,
            rel_speed_mps=1.8,
        ),
        "thermocline_duct": SonarEnvironment(
            name="thermocline_duct",
            label="Seasonal Thermocline (180 m, Downward Refracting)",
            water_depth_m=180.0,
            tx_depth_m=28.0,
            rx_depth_m=95.0,
            range_m=1100.0,
            ssp_z_m=np.array([0.0, 20.0, 50.0, 90.0, 180.0]),
            ssp_c_mps=np.array([1528.0, 1525.0, 1502.0, 1486.0, 1491.0]),
            surface_refl=-0.94,
            bottom_refl=0.38,
            surface_rms_m=0.18,
            surface_wave_hz=0.35,
            rel_speed_mps=2.5,
        ),
        "harbor_severe": SonarEnvironment(
            name="harbor_severe",
            label="Very Shallow Harbor (28 m, Rocky Bottom)",
            water_depth_m=28.0,
            tx_depth_m=8.0,
            rx_depth_m=12.0,
            range_m=320.0,
            ssp_z_m=np.array([0.0, 28.0]),
            ssp_c_mps=np.array([1508.0, 1505.0]),
            surface_refl=-0.95,
            bottom_refl=0.68,
            surface_rms_m=0.08,
            surface_wave_hz=0.65,
            rel_speed_mps=1.2,
        ),
        "surface_to_sub": SonarEnvironment(
            name="surface_to_sub",
            label="Surface Ship to Submarine (350 m Shelf, 2.5 km, 6 kHz)",
            water_depth_m=350.0,
            tx_depth_m=8.0,
            rx_depth_m=150.0,
            range_m=2500.0,
            # Mixed surface layer (0-35 m), sharp seasonal thermocline (35-110 m), deep pressure gradient (110-350 m)
            ssp_z_m=np.array([0.0, 35.0, 65.0, 110.0, 200.0, 350.0]),
            ssp_c_mps=np.array([1524.0, 1524.6, 1504.0, 1486.0, 1488.5, 1492.0]),
            surface_refl=-0.91,      # Sea-state 3 rough air-water surface
            bottom_refl=0.45,        # Continental shelf sand-silt seabed
            surface_rms_m=0.42,      # Sea-state 3 (~1.2 m significant wave height)
            surface_wave_hz=0.18,    # ~5.5 s ocean swell period
            rel_speed_mps=3.1,       # ~6 knot submarine closing speed
            fc_hz=6_000.0,           # 6 kHz tactical acoustic comms band
            fs_hz=48_000.0,          # 48 kHz sample rate
        ),
    }


# ---------------------------------------------------------------------------
# 2. Snell's-Law RK4 Ray Tracer & Eigenray Solver
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class Eigenray:
    label: str
    n_surface: int
    n_bottom: int
    path_length_m: float
    delay_s: float
    excess_delay_ms: float
    gain_linear: float          # signed (includes surface (-1)^n_surface flip)
    gain_db_rel_direct: float
    launch_deg: float
    arrival_deg: float
    doppler_scale: float        # alpha_k = v_k / c_0
    r_trace: np.ndarray
    z_trace: np.ndarray


def trace_ray_rk4(
    env: SonarEnvironment,
    launch_deg: float,
    ds: float = 2.0,
    max_range_m: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, float, int, int, float]:
    """
    Trace a single acoustic ray in 2D (range r, depth z) using Snell's law:
      dr/ds = cos(theta)
      dz/ds = sin(theta)     (z increases downward; theta > 0 points downward)
      dtheta/ds = -(dc/dz) / c(z) * cos(theta)
    Returns (r_arr, z_arr, path_len, n_surf, n_bot, arrival_deg).
    """
    r_max = env.range_m if max_range_m is None else max_range_m
    r = 0.0
    z = env.tx_depth_m
    theta = math.radians(launch_deg)
    H = env.water_depth_m

    r_pts = [r]
    z_pts = [z]
    path_len = 0.0
    n_surf = 0
    n_bot = 0

    def deriv(z_val: float, th: float) -> Tuple[float, float, float]:
        c = env.sound_speed(z_val)
        dcdz = env.sound_speed_grad(z_val)
        dr = math.cos(th)
        dz = math.sin(th)
        dth = -(dcdz / c) * dr
        return dr, dz, dth

    max_steps = int(r_max / max(ds * 0.25, 0.5)) + 500
    for _ in range(max_steps):
        if r >= r_max:
            break
        dr1, dz1, dth1 = deriv(z, theta)
        dr2, dz2, dth2 = deriv(z + 0.5 * ds * dz1, theta + 0.5 * ds * dth1)
        dr3, dz3, dth3 = deriv(z + 0.5 * ds * dz2, theta + 0.5 * ds * dth2)
        dr4, dz4, dth4 = deriv(z + ds * dz3, theta + ds * dth3)

        dr_step = (ds / 6.0) * (dr1 + 2.0 * dr2 + 2.0 * dr3 + dr4)
        dz_step = (ds / 6.0) * (dz1 + 2.0 * dz2 + 2.0 * dz3 + dz4)
        dth_step = (ds / 6.0) * (dth1 + 2.0 * dth2 + 2.0 * dth3 + dth4)

        # Clip last step cleanly onto r = r_max
        if r + dr_step >= r_max and dr_step > 1e-9:
            frac = (r_max - r) / dr_step
            r = r_max
            z_next = z + frac * dz_step
            theta_next = theta + frac * dth_step
            path_len += frac * ds
            if z_next < 0.0:
                z_next = -z_next
                theta_next = -theta_next
                n_surf += 1
            elif z_next > H:
                z_next = 2.0 * H - z_next
                theta_next = -theta_next
                n_bot += 1
            z = z_next
            theta = theta_next
            r_pts.append(r)
            z_pts.append(z)
            break

        r += dr_step
        z += dz_step
        theta += dth_step
        path_len += ds

        # Specular boundary reflections
        if z < 0.0:
            z = -z
            theta = -theta
            n_surf += 1
        elif z > H:
            z = 2.0 * H - z
            theta = -theta
            n_bot += 1

        r_pts.append(r)
        z_pts.append(z)

    return (
        np.asarray(r_pts, dtype=np.float64),
        np.asarray(z_pts, dtype=np.float64),
        path_len,
        n_surf,
        n_bot,
        math.degrees(theta),
    )


def solve_eigenrays(
    env: SonarEnvironment,
    max_bounces: int = 5,
    max_angle_deg: float = 42.0,
    n_fan: int = 360,
    ds: float = 3.0,
) -> Tuple[List[Eigenray], List[Tuple[np.ndarray, np.ndarray, float]]]:
    """
    Shoot a fan of launch angles, bracket sign changes of (z(R) - rx_depth_m),
    and bisect each bracket to find physical eigenrays connecting TX to RX.
    Returns (eigenrays_sorted_by_delay, fan_rays_for_plotting).
    """
    angles = np.linspace(-max_angle_deg, max_angle_deg, n_fan)
    end_z = np.empty(n_fan, dtype=np.float64)
    bounce_sigs = []

    fan_for_plot: List[Tuple[np.ndarray, np.ndarray, float]] = []
    plot_stride = max(1, n_fan // 28)

    for i, ang in enumerate(angles):
        r_arr, z_arr, _, ns, nb, _ = trace_ray_rk4(env, float(ang), ds=ds)
        end_z[i] = z_arr[-1] - env.rx_depth_m
        bounce_sigs.append((ns, nb))
        if i % plot_stride == 0:
            fan_for_plot.append((r_arr, z_arr, float(ang)))

    # Bracket eigenrays where end_z crosses zero with consistent bounce count
    raw_rays = []
    seen_sigs = set()
    c0 = env.sound_speed(0.5 * (env.tx_depth_m + env.rx_depth_m))
    alpha_db_km = thorp_absorption_db_per_km(env.fc_hz / 1000.0)

    for i in range(n_fan - 1):
        ns0, nb0 = bounce_sigs[i]
        ns1, nb1 = bounce_sigs[i + 1]
        if (ns0 + nb0) > max_bounces and (ns1 + nb1) > max_bounces:
            continue
        if end_z[i] * end_z[i + 1] > 0.0:
            continue

        # Bisection to hit rx_depth_m within ~0.05 m
        lo, hi = float(angles[i]), float(angles[i + 1])
        zlo = float(end_z[i])
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            _, z_m, _, _, _, _ = trace_ray_rk4(env, mid, ds=ds)
            zmid = float(z_m[-1] - env.rx_depth_m)
            if zlo * zmid <= 0.0:
                hi = mid
            else:
                lo = mid
                zlo = zmid

        ang_star = 0.5 * (lo + hi)
        r_arr, z_arr, plen, ns, nb, arr_deg = trace_ray_rk4(env, ang_star, ds=1.5)
        if abs(z_arr[-1] - env.rx_depth_m) > 1.5 or (ns + nb) > max_bounces:
            continue

        # Deduplicate rays with same (n_surf, n_bot, sign of launch)
        sig = (ns, nb, 1 if ang_star >= 0 else -1)
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)

        # Compute exact travel time along ray path using local c(z)
        dr = np.diff(r_arr)
        dz = np.diff(z_arr)
        seg_len = np.hypot(dr, dz)
        z_mid = 0.5 * (z_arr[:-1] + z_arr[1:])
        c_mid = np.interp(z_mid, env.ssp_z_m, env.ssp_c_mps)
        delay_s = float(np.sum(seg_len / c_mid))

        # Amplitude: spherical spreading (1/L) * Thorp absorption * boundary reflections
        abs_lin = 10.0 ** (-(alpha_db_km * (plen / 1000.0)) / 20.0)
        # Grazing-angle dependence on bottom reflection (steeper angles lose more energy)
        grazing_factor = max(0.35, math.cos(math.radians(abs(ang_star))) ** 0.7)
        refl_gain = (env.surface_refl ** ns) * ((env.bottom_refl * grazing_factor) ** nb)
        gain_lin = (1.0 / max(plen, 1.0)) * abs_lin * refl_gain

        # Label path concisely
        if ns == 0 and nb == 0:
            label = "Direct (D)"
        elif ns == 1 and nb == 0:
            label = "Surface (S)"
        elif ns == 0 and nb == 1:
            label = "Bottom (B)"
        else:
            first = "B" if ang_star > 0 else "S"
            label = f"{ns}S-{nb}B ({first}-first)"

        # Wideband Doppler scale along arrival angle
        v_eff = env.rel_speed_mps * math.cos(math.radians(arr_deg))
        doppler_scale = v_eff / c0

        raw_rays.append(
            dict(
                label=label,
                n_surface=ns,
                n_bottom=nb,
                path_length_m=plen,
                delay_s=delay_s,
                gain_linear=gain_lin,
                launch_deg=ang_star,
                arrival_deg=arr_deg,
                doppler_scale=doppler_scale,
                r_trace=r_arr,
                z_trace=z_arr,
            )
        )

    raw_rays.sort(key=lambda x: x["delay_s"])
    if not raw_rays:
        raise RuntimeError(f"No eigenrays found for environment {env.name}")

    t0 = raw_rays[0]["delay_s"]
    g0 = abs(raw_rays[0]["gain_linear"])

    eigenrays: List[Eigenray] = []
    for item in raw_rays:
        norm_gain = item["gain_linear"] / g0
        gain_db = 20.0 * math.log10(max(abs(norm_gain), 1e-12))
        eigenrays.append(
            Eigenray(
                label=item["label"],
                n_surface=item["n_surface"],
                n_bottom=item["n_bottom"],
                path_length_m=item["path_length_m"],
                delay_s=item["delay_s"],
                excess_delay_ms=(item["delay_s"] - t0) * 1000.0,
                gain_linear=norm_gain,
                gain_db_rel_direct=gain_db,
                launch_deg=item["launch_deg"],
                arrival_deg=item["arrival_deg"],
                doppler_scale=item["doppler_scale"],
                r_trace=item["r_trace"],
                z_trace=item["z_trace"],
            )
        )
    return eigenrays, fan_for_plot


# ---------------------------------------------------------------------------
# 3. Time-Varying CIR Waterfall & Delay-Doppler Scattering Function
# ---------------------------------------------------------------------------

def simulate_cir_and_scattering(
    env: SonarEnvironment,
    eigenrays: List[Eigenray],
    duration_s: float = 2.5,
    n_slow: int = 128,
    delay_max_ms: float = 60.0,
    n_delay: int = 240,
    bandwidth_hz: float = 4000.0,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """
    Generate time-varying complex baseband Channel Impulse Response h(t_slow, tau)
    and its Delay-Doppler scattering function S(tau, f_d).
    Surface-interacting rays acquire wave-driven delay/phase modulation and
    Doppler broadening; direct and pure-bottom rays remain coherent.
    """
    rng = np.random.default_rng(seed)
    t_slow = np.linspace(0.0, duration_s, n_slow, endpoint=False)
    dt_slow = duration_s / n_slow
    tau_ms = np.linspace(-2.0, delay_max_ms, n_delay)
    tau_s = tau_ms * 1e-3

    c0 = env.sound_speed(0.5 * (env.tx_depth_m + env.rx_depth_m))
    cir = np.zeros((n_slow, n_delay), dtype=np.complex128)

    # Pre-build correlated sea-surface roughness processes (narrowband swell + capillary)
    n_modes = 5
    for idx, ray in enumerate(eigenrays):
        if ray.excess_delay_ms > delay_max_ms - 1.0:
            continue

        # Base delay drift from bulk relative motion: tau_k(t) = tau_k0 - alpha_k * t
        # (relative to direct path, differential delay drift is small, carrier phase shift is large)
        bulk_fd = ray.doppler_scale * env.fc_hz
        phase_t = 2.0 * np.pi * bulk_fd * t_slow + rng.uniform(0.0, 2.0 * np.pi)
        amp_mod = np.ones(n_slow, dtype=np.float64)
        tau_jitter_s = np.zeros(n_slow, dtype=np.float64)

        if ray.n_surface > 0:
            # Surface wave vertical displacement eta(t) modulates path length by 2*eta*sin(theta)
            sin_graz = max(0.12, abs(math.sin(math.radians(ray.launch_deg))))
            freqs = env.surface_wave_hz * np.linspace(0.7, 2.6, n_modes) + rng.uniform(-0.08, 0.08, n_modes)
            amps = (env.surface_rms_m / math.sqrt(n_modes)) * np.exp(-0.25 * np.arange(n_modes))
            phases = rng.uniform(0.0, 2.0 * np.pi, n_modes)
            eta_t = np.zeros(n_slow, dtype=np.float64)
            for fm, am, pm in zip(freqs, amps, phases):
                eta_t += am * np.cos(2.0 * np.pi * fm * t_slow + pm)
            # Scale by sqrt(n_surface) for multiple independent bounces
            d_path = 2.0 * math.sqrt(ray.n_surface) * eta_t * sin_graz
            tau_jitter_s = d_path / c0
            phase_t += -2.0 * np.pi * env.fc_hz * tau_jitter_s
            # Mild Rayleigh/Rician amplitude scintillation from surface focusing
            amp_mod = np.clip(1.0 + 0.18 * math.sqrt(ray.n_surface) * (eta_t / max(env.surface_rms_m, 1e-3)), 0.35, 1.65)

        tau_k_t = ray.excess_delay_ms * 1e-3 + tau_jitter_s
        # Band-limited sinc pulse for finite bandwidth B
        dtau = tau_s[None, :] - tau_k_t[:, None]
        pulse = np.sinc(bandwidth_hz * dtau)
        coeff = (ray.gain_linear * amp_mod) * np.exp(1j * phase_t)
        cir += coeff[:, None] * pulse

    # Add realistic thermal/Wenz noise floor (~-36 dB rel direct)
    noise_sigma = 10.0 ** (-36.0 / 20.0) / math.sqrt(2.0)
    cir += noise_sigma * (rng.standard_normal(cir.shape) + 1j * rng.standard_normal(cir.shape))

    cir_db = 20.0 * np.log10(np.maximum(np.abs(cir), 1e-6))

    # Delay-Doppler scattering function via windowed slow-time FFT
    win = np.hanning(n_slow)[:, None]
    dd_spec = np.fft.fftshift(np.fft.fft(cir * win, axis=0), axes=0) / np.sum(win)
    dd_db = 20.0 * np.log10(np.maximum(np.abs(dd_spec), 1e-6))
    # Transpose to (n_delay, n_slow) so Y = Excess Delay (ms) and X = Doppler (Hz)
    dd_db_yd = dd_db.T
    doppler_hz = np.fft.fftshift(np.fft.fftfreq(n_slow, d=dt_slow))

    return {
        "t_slow_s": t_slow,
        "tau_ms": tau_ms,
        "cir_complex": cir,
        "cir_db": cir_db,
        "doppler_hz": doppler_hz,
        "dd_db": dd_db_yd,
    }


# ---------------------------------------------------------------------------
# 4. Active Sonar: Wideband HFM vs. LFM under Multipath + Doppler
# ---------------------------------------------------------------------------

def generate_hfm_chirp(f0: float, f1: float, duration_s: float, fs_hz: float) -> np.ndarray:
    """
    Hyperbolic Frequency Modulated (HFM) analytic baseband/passband pulse.
    Instantaneous period varies linearly: 1/f(t) = 1/f0 + k*t, making HFM
    inherently invariant to wideband time-scaling Doppler (delay shifts cleanly
    without severe correlation loss).
    """
    n = int(round(duration_s * fs_hz))
    t = np.arange(n, dtype=np.float64) / fs_hz
    k = (1.0 / f1 - 1.0 / f0) / duration_s
    phase = (2.0 * np.pi / k) * np.log(1.0 + k * f0 * t)
    win = signal.windows.tukey(n, alpha=0.08)
    return win * np.exp(1j * phase)


def generate_lfm_chirp(f0: float, f1: float, duration_s: float, fs_hz: float) -> np.ndarray:
    """Linear Frequency Modulated (LFM) analytic pulse."""
    n = int(round(duration_s * fs_hz))
    t = np.arange(n, dtype=np.float64) / fs_hz
    mu = (f1 - f0) / duration_s
    phase = 2.0 * np.pi * (f0 * t + 0.5 * mu * t * t)
    win = signal.windows.tukey(n, alpha=0.08)
    return win * np.exp(1j * phase)


def apply_wideband_multipath(
    tx: np.ndarray,
    fs_hz: float,
    eigenrays: List[Eigenray],
    speed_override_mps: Optional[float] = None,
    c0: float = 1515.0,
    snr_db: float = 18.0,
    seed: int = 7,
) -> np.ndarray:
    """
    Pass an analytic passband waveform through the eigenray channel with true
    wideband time-scaling s((1 + alpha_k) t - tau_k) via cubic interpolation.
    """
    rng = np.random.default_rng(seed)
    max_excess_s = max(r.excess_delay_ms for r in eigenrays) * 1e-3
    n_out = len(tx) + int(math.ceil((max_excess_s + 0.015) * fs_hz))
    t_out = np.arange(n_out, dtype=np.float64) / fs_hz
    t_tx = np.arange(len(tx), dtype=np.float64) / fs_hz

    rx = np.zeros(n_out, dtype=np.complex128)
    for ray in eigenrays:
        tau_s = ray.excess_delay_ms * 1e-3
        if speed_override_mps is not None:
            alpha = (speed_override_mps * math.cos(math.radians(ray.arrival_deg))) / c0
        else:
            alpha = ray.doppler_scale
        # True wideband time-scaled sample times
        t_src = (1.0 + alpha) * (t_out - tau_s)
        valid = (t_src >= 0.0) & (t_src <= t_tx[-1])
        if not np.any(valid):
            continue
        re_interp = np.interp(t_src[valid], t_tx, tx.real)
        im_interp = np.interp(t_src[valid], t_tx, tx.imag)
        rx[valid] += ray.gain_linear * (re_interp + 1j * im_interp)

    sig_pow = float(np.mean(np.abs(rx[: len(tx)]) ** 2))
    noise_pow = sig_pow / (10.0 ** (snr_db / 10.0))
    rx += math.sqrt(noise_pow / 2.0) * (rng.standard_normal(n_out) + 1j * rng.standard_normal(n_out))
    return rx


def run_active_sonar_comparison(
    env: SonarEnvironment,
    eigenrays: List[Eigenray],
    target_speed_mps: float = 8.0,
) -> Dict[str, np.ndarray]:
    """
    Compare HFM vs. LFM matched-filter responses under severe multipath +
    8.0 m/s (~15.5 knot) wideband Doppler time-scaling with a 150 ms ping (BT=600).
    """
    fs = env.fs_hz
    f0, f1, dur = 8000.0, 12000.0, 0.150
    tx_hfm = generate_hfm_chirp(f0, f1, dur, fs)
    tx_lfm = generate_lfm_chirp(f0, f1, dur, fs)

    rx_hfm = apply_wideband_multipath(tx_hfm, fs, eigenrays, speed_override_mps=target_speed_mps, snr_db=16.0, seed=11)
    rx_lfm = apply_wideband_multipath(tx_lfm, fs, eigenrays, speed_override_mps=target_speed_mps, snr_db=16.0, seed=11)

    mf_hfm = signal.correlate(rx_hfm, tx_hfm, mode="full") / np.sum(np.abs(tx_hfm) ** 2)
    mf_lfm = signal.correlate(rx_lfm, tx_lfm, mode="full") / np.sum(np.abs(tx_lfm) ** 2)

    lags = signal.correlation_lags(len(rx_hfm), len(tx_hfm), mode="full")
    delay_ms = (lags / fs) * 1000.0
    mask = (delay_ms >= -5.0) & (delay_ms <= 65.0)

    hfm_db = 20.0 * np.log10(np.maximum(np.abs(mf_hfm[mask]), 1e-6))
    lfm_db = 20.0 * np.log10(np.maximum(np.abs(mf_lfm[mask]), 1e-6))
    peak_ref = max(float(np.max(hfm_db)), float(np.max(lfm_db)))

    # Isolated direct-path Doppler loss comparison (free of random bounce phasing)
    rx_hfm_d = apply_wideband_multipath(tx_hfm, fs, eigenrays[:1], speed_override_mps=target_speed_mps, snr_db=25.0, seed=11)
    rx_lfm_d = apply_wideband_multipath(tx_lfm, fs, eigenrays[:1], speed_override_mps=target_speed_mps, snr_db=25.0, seed=11)
    pk_hfm_d = float(np.max(np.abs(signal.correlate(rx_hfm_d, tx_hfm, mode="full"))))
    pk_lfm_d = float(np.max(np.abs(signal.correlate(rx_lfm_d, tx_lfm, mode="full"))))
    direct_adv_db = 20.0 * math.log10(max(pk_hfm_d, 1e-9) / max(pk_lfm_d, 1e-9))

    return {
        "delay_ms": delay_ms[mask],
        "hfm_db": hfm_db - peak_ref,
        "lfm_db": lfm_db - peak_ref,
        "hfm_peak_db": float(np.max(hfm_db) - peak_ref),
        "lfm_peak_db": float(np.max(lfm_db) - peak_ref),
        "doppler_loss_advantage_db": direct_adv_db,
    }


# ---------------------------------------------------------------------------
# 5. Underwater Acoustic Comms: Sparse IPNLMS-DFE + Embedded 2nd-Order PLL
# ---------------------------------------------------------------------------

def qpsk_slice(z: complex) -> complex:
    return complex(1.0 if z.real >= 0.0 else -1.0, 1.0 if z.imag >= 0.0 else -1.0) / math.sqrt(2.0)


def qpsk_bits(syms: np.ndarray) -> np.ndarray:
    b0 = (syms.real < 0.0).astype(np.int8)
    b1 = (syms.imag < 0.0).astype(np.int8)
    return np.column_stack([b0, b1]).ravel()


def quantize_q15(val: np.ndarray) -> np.ndarray:
    """Symmetric Q1.15 saturation + rounding (matches 16-bit signed PL DSP48E2 path)."""
    scale = 32768.0
    re = np.clip(np.round(val.real * scale), -32768, 32767) / scale
    im = np.clip(np.round(val.imag * scale), -32768, 32767) / scale
    return re + 1j * im


def build_symbol_channel_taps(
    eigenrays: List[Eigenray],
    symbol_rate_hz: float = 2000.0,
    max_taps: int = 110,
) -> np.ndarray:
    """Map continuous eigenray delays onto a symbol-spaced complex baseband channel h[n]."""
    h = np.zeros(max_taps, dtype=np.complex128)
    n_grid = np.arange(max_taps, dtype=np.float64)
    for ray in eigenrays:
        d_sym = (ray.excess_delay_ms * 1e-3) * symbol_rate_hz
        if d_sym >= max_taps - 2:
            continue
        # Fractional-delay raised-cosine/sinc kernel
        kernel = np.sinc(n_grid - d_sym) * np.hanning(max_taps)
        # Keep causal main lobe around d_sym
        win_mask = np.abs(n_grid - d_sym) <= 4.0
        local_k = np.where(win_mask, np.sinc(n_grid - d_sym), 0.0)
        # Random carrier phase per bounce path (deterministic from delay)
        phi = -2.0 * np.pi * 10_000.0 * ray.delay_s
        h += ray.gain_linear * np.exp(1j * phi) * local_k

    # Normalize so total channel energy = 1
    norm = math.sqrt(float(np.sum(np.abs(h) ** 2)))
    if norm > 0:
        h /= norm
    return h


def run_comms_equalization(
    eigenrays: List[Eigenray],
    symbol_rate_hz: float = 2000.0,
    n_train: int = 500,
    n_payload: int = 2500,
    eb_n0_db: float = 15.0,
    residual_cfo_hz: float = 1.4,
    n_ff: int = 15,
    n_fb: int = 96,
    fixed_point: bool = False,
    seed: int = 123,
) -> Dict[str, object]:
    """
    Simulate QPSK transmission over the eigenray multipath channel with residual
    Doppler carrier offset (CFO), comparing:
      - Unequalized receiver (phase-aligned to direct path only)
      - Linear FFE-only (NLMS)
      - Sparse Adaptive DFE (IPNLMS) + embedded 2nd-order PLL
    """
    rng = np.random.default_rng(seed)
    n_total = n_train + n_payload
    bits_tx = rng.integers(0, 2, size=(n_total, 2))
    syms_tx = ((1 - 2 * bits_tx[:, 0]) + 1j * (1 - 2 * bits_tx[:, 1])) / math.sqrt(2.0)

    h_chan = build_symbol_channel_taps(eigenrays, symbol_rate_hz=symbol_rate_hz, max_taps=n_fb + 12)
    rx_clean = np.convolve(syms_tx, h_chan)[:n_total]

    # Residual Doppler phase rotation + slow sea-surface phase wander
    n_idx = np.arange(n_total, dtype=np.float64)
    t_sym = n_idx / symbol_rate_hz
    phase_rot = (
        2.0 * np.pi * residual_cfo_hz * t_sym
        + 0.12 * np.sin(2.0 * np.pi * 0.45 * t_sym)
    )
    rx_rot = rx_clean * np.exp(1j * phase_rot)

    # AWGN for QPSK (2 bits/sym -> Es/N0 = Eb/N0 + 3.01 dB)
    es_n0_lin = 2.0 * (10.0 ** (eb_n0_db / 10.0))
    noise_std = math.sqrt(1.0 / (2.0 * es_n0_lin))
    rx = rx_rot + noise_std * (rng.standard_normal(n_total) + 1j * rng.standard_normal(n_total))

    # --- 1. Unequalized baseline (only removes bulk direct-path phase) ---
    direct_phase = np.angle(h_chan[0]) if abs(h_chan[0]) > 1e-6 else 0.0
    rx_uneq = rx * np.exp(-1j * (direct_phase + 2.0 * np.pi * residual_cfo_hz * t_sym))
    # Normalize RMS for fair constellation comparison
    rx_uneq = rx_uneq / max(float(np.sqrt(np.mean(np.abs(rx_uneq) ** 2))), 1e-6)
    uneq_dec = np.array([qpsk_slice(z) for z in rx_uneq[n_train:]])
    ber_uneq = float(np.mean(qpsk_bits(uneq_dec) != qpsk_bits(syms_tx[n_train:])))

    # --- 2. Linear FFE-only (NLMS + PLL) ---
    cursor = n_ff // 2
    w_lin = np.zeros(n_ff, dtype=np.complex128)
    w_lin[cursor] = 1.0
    theta_lin = 0.0
    freq_lin = 0.0
    y_lin = np.zeros(n_total, dtype=np.complex128)
    for k in range(cursor, n_total - cursor):
        u_ff = rx[k - cursor : k - cursor + n_ff][::-1]
        z_out = np.vdot(w_lin, u_ff) * np.exp(-1j * theta_lin)
        y_lin[k] = z_out
        d_ref = syms_tx[k] if k < n_train else qpsk_slice(z_out)
        err = d_ref - z_out
        # Phase detector & 2nd-order PLL
        ph_err = float(np.imag(z_out * np.conj(d_ref)))
        freq_lin += 0.0006 * ph_err
        theta_lin += 0.025 * ph_err + freq_lin
        # NLMS update (de-rotated error)
        norm_u = float(np.real(np.vdot(u_ff, u_ff))) + 1e-4
        w_lin += (0.18 / norm_u) * u_ff * np.conj(err * np.exp(1j * theta_lin))

    lin_slice_end = n_total - cursor
    lin_dec = np.array([qpsk_slice(z) for z in y_lin[n_train:lin_slice_end]])
    ber_lin = float(np.mean(qpsk_bits(lin_dec) != qpsk_bits(syms_tx[n_train:lin_slice_end])))

    # --- 3. Sparse IPNLMS-DFE + Embedded 2nd-Order PLL ---
    w_ff = np.zeros(n_ff, dtype=np.complex128)
    w_ff[cursor] = 1.0
    w_fb = np.zeros(n_fb, dtype=np.complex128)
    d_hist = np.zeros(n_fb, dtype=np.complex128)

    theta_pll = 0.0
    freq_pll = 0.0
    alpha_ip = 0.0  # IPNLMS proportionate factor (-1 = NLMS, 0..0.5 = sparse proportionate)
    kp_pll = 0.045
    ki_pll = 0.0012
    mu_ff = 0.28
    mu_fb = 0.35
    eps = 1e-4

    y_dfe = np.zeros(n_total, dtype=np.complex128)
    err_sq = np.zeros(n_total, dtype=np.float64)
    pll_track_hz = np.zeros(n_total, dtype=np.float64)

    for k in range(cursor, n_total - cursor):
        u_ff = rx[k - cursor : k - cursor + n_ff][::-1]
        if fixed_point:
            u_ff_q = quantize_q15(u_ff * 0.25) * 4.0
            w_ff_q = quantize_q15(w_ff * 0.25) * 4.0
            w_fb_q = quantize_q15(w_fb * 0.25) * 4.0
            z_ff = np.vdot(w_ff_q, u_ff_q) * np.exp(-1j * theta_pll)
            z_fb = np.vdot(w_fb_q, d_hist)
        else:
            z_ff = np.vdot(w_ff, u_ff) * np.exp(-1j * theta_pll)
            z_fb = np.vdot(w_fb, d_hist)

        z_out = z_ff - z_fb
        y_dfe[k] = z_out

        d_ref = syms_tx[k] if k < n_train else qpsk_slice(z_out)
        err = d_ref - z_out
        err_sq[k] = float(abs(err) ** 2)

        # Embedded 2nd-order PLL updates on FFE phase
        ph_err = float(np.imag(z_ff * np.conj(d_ref + z_fb)))
        freq_pll += ki_pll * ph_err
        theta_pll += kp_pll * ph_err + freq_pll
        pll_track_hz[k] = (freq_pll / (2.0 * np.pi)) * symbol_rate_hz

        # Gear-shift step size slightly after training for lower steady-state floor
        gain_sched = 1.0 if k < n_train else 0.45

        # FFE NLMS update
        norm_ff = float(np.real(np.vdot(u_ff, u_ff))) + eps
        w_ff += (mu_ff * gain_sched / norm_ff) * u_ff * np.conj(err * np.exp(1j * theta_pll))

        # FBF IPNLMS (Improved Proportionate NLMS) exploits sparse eigenray structure!
        l1_fb = float(np.sum(np.abs(w_fb))) + 1e-6
        g_prop = ((1.0 - alpha_ip) / (2.0 * n_fb)) + ((1.0 + alpha_ip) * np.abs(w_fb) / (2.0 * l1_fb))
        denom_fb = float(np.sum(g_prop * (np.abs(d_hist) ** 2))) + eps
        w_fb -= (mu_fb * gain_sched / denom_fb) * (g_prop * d_hist) * np.conj(err)

        # Shift decision register
        d_hist[1:] = d_hist[:-1]
        d_hist[0] = d_ref

    dfe_payload = y_dfe[n_train:lin_slice_end]
    dfe_dec = np.array([qpsk_slice(z) for z in dfe_payload])
    ber_dfe = float(np.mean(qpsk_bits(dfe_dec) != qpsk_bits(syms_tx[n_train:lin_slice_end])))
    evm_dfe_pct = 100.0 * math.sqrt(float(np.mean(np.abs(dfe_payload - syms_tx[n_train:lin_slice_end]) ** 2)))
    evm_uneq_pct = 100.0 * math.sqrt(float(np.mean(np.abs(rx_uneq[n_train:lin_slice_end] - syms_tx[n_train:lin_slice_end]) ** 2)))
    snr_out_db = -20.0 * math.log10(max(evm_dfe_pct / 100.0, 1e-6))

    # Smooth MSE learning curve
    kernel_ma = np.ones(25) / 25.0
    mse_db = 10.0 * np.log10(np.maximum(np.convolve(err_sq[cursor:lin_slice_end], kernel_ma, mode="same"), 1e-6))

    return {
        "h_chan": h_chan,
        "rx_uneq_payload": rx_uneq[n_train:lin_slice_end],
        "y_lin_payload": y_lin[n_train:lin_slice_end],
        "y_dfe_payload": dfe_payload,
        "w_fb": w_fb,
        "mse_db": mse_db,
        "pll_track_hz": pll_track_hz[cursor:lin_slice_end],
        "ber_uneq": ber_uneq,
        "ber_lin": ber_lin,
        "ber_dfe": ber_dfe,
        "evm_uneq_pct": evm_uneq_pct,
        "evm_dfe_pct": evm_dfe_pct,
        "snr_out_db": snr_out_db,
        "n_train": n_train,
        "n_payload": lin_slice_end - n_train,
        "symbol_rate_hz": symbol_rate_hz,
    }


def run_snr_ber_sweep(
    eigenrays: List[Eigenray],
    snr_grid_db: Optional[List[float]] = None,
) -> Dict[str, List[float]]:
    """Sweep Eb/N0 to compare Unequalized vs. Linear FFE vs. Float64 DFE vs. Q1.15 Fixed-Point DFE."""
    if snr_grid_db is None:
        snr_grid_db = [6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0]
    out = {
        "eb_n0_db": list(snr_grid_db),
        "ber_uneq": [],
        "ber_lin": [],
        "ber_dfe_f64": [],
        "ber_dfe_q15": [],
    }
    for idx, snr in enumerate(snr_grid_db):
        res_f64 = run_comms_equalization(eigenrays, eb_n0_db=snr, n_payload=2200, fixed_point=False, seed=200 + idx)
        res_q15 = run_comms_equalization(eigenrays, eb_n0_db=snr, n_payload=2200, fixed_point=True, seed=200 + idx)
        out["ber_uneq"].append(max(float(res_f64["ber_uneq"]), 1e-5))
        out["ber_lin"].append(max(float(res_f64["ber_lin"]), 1e-5))
        out["ber_dfe_f64"].append(max(float(res_f64["ber_dfe"]), 1e-5))
        out["ber_dfe_q15"].append(max(float(res_q15["ber_dfe"]), 1e-5))
    return out


# ---------------------------------------------------------------------------
# 5b. 4-Element Vertical Hydrophone ULA Elevation Beamformer (DAS vs. MVDR)
# ---------------------------------------------------------------------------

def _ula_steering(theta_deg: np.ndarray, n_elem: int = 4, d_over_lambda: float = 0.5) -> np.ndarray:
    """Return steering matrix A of shape (n_elem, len(theta_deg)) for elevation angles."""
    m = np.arange(n_elem, dtype=np.float64)[:, None]
    sin_th = np.sin(np.radians(np.atleast_1d(theta_deg)))[None, :]
    return np.exp(1j * 2.0 * np.pi * d_over_lambda * m * sin_th)


def run_ula_elevation_beamformer(
    eigenrays: List[Eigenray],
    n_elem: int = 4,
    d_over_lambda: float = 0.5,
    n_snapshots: int = 512,
    snr_db: float = 16.0,
    diag_load: float = 1e-2,
    seed: int = 77,
) -> Dict[str, object]:
    """
    Simulate a 4-element vertical hydrophone ULA (lambda/2 spacing) receiving
    the resolved eigenrays at their Snell-law arrival elevation angles.
    Because eigenrays arrive with distinct propagation delays > 1/B, their
    baseband envelopes are temporally decorrelated across snapshots, allowing
    MVDR/Capon to place spatial nulls directly on surface/bottom bounce angles
    while preserving unity gain on the direct path.
    """
    rng = np.random.default_rng(seed)
    # Focus on the strongest resolved rays (direct + primary surface/bottom bounces)
    active_rays = eigenrays[: min(6, len(eigenrays))]
    direct_deg = float(active_rays[0].arrival_deg)

    # Synthesize M x N array snapshot matrix
    X = np.zeros((n_elem, n_snapshots), dtype=np.complex128)
    for ray in active_rays:
        a_k = _ula_steering(np.array([ray.arrival_deg]), n_elem=n_elem, d_over_lambda=d_over_lambda)
        s_k = (rng.standard_normal((1, n_snapshots)) + 1j * rng.standard_normal((1, n_snapshots))) / math.sqrt(2.0)
        X += ray.gain_linear * (a_k @ s_k)

    noise_var = 10.0 ** (-snr_db / 10.0)
    X += math.sqrt(noise_var / 2.0) * (
        rng.standard_normal((n_elem, n_snapshots)) + 1j * rng.standard_normal((n_elem, n_snapshots))
    )

    R_hat = (X @ X.conj().T) / n_snapshots
    # Diagonal loading proportional to trace for robust MVDR inversion
    dl = diag_load * float(np.real(np.trace(R_hat))) / n_elem
    R_load = R_hat + dl * np.eye(n_elem, dtype=np.complex128)
    R_inv = np.linalg.inv(R_load)

    theta_grid = np.linspace(-45.0, 45.0, 361)
    A_grid = _ula_steering(theta_grid, n_elem=n_elem, d_over_lambda=d_over_lambda)

    # Spatial spectra P_DAS(theta) and P_MVDR(theta)
    p_das = np.real(np.sum(A_grid.conj() * (R_hat @ A_grid), axis=0)) / (n_elem ** 2)
    p_mvdr = 1.0 / np.maximum(np.real(np.sum(A_grid.conj() * (R_inv @ A_grid), axis=0)), 1e-12)
    p_das_db = 10.0 * np.log10(np.maximum(p_das, 1e-12))
    p_mvdr_db = 10.0 * np.log10(np.maximum(p_mvdr, 1e-12))
    p_das_db -= float(np.max(p_das_db))
    p_mvdr_db -= float(np.max(p_mvdr_db))

    # Steered beamformers pointed at direct arrival angle
    a_dir = _ula_steering(np.array([direct_deg]), n_elem=n_elem, d_over_lambda=d_over_lambda)[:, 0]
    w_das = a_dir / n_elem
    w_mvdr = (R_inv @ a_dir) / np.vdot(a_dir, R_inv @ a_dir)

    resp_das_db = 20.0 * np.log10(np.maximum(np.abs(w_das.conj() @ A_grid), 1e-6))
    resp_mvdr_db = 20.0 * np.log10(np.maximum(np.abs(w_mvdr.conj() @ A_grid), 1e-6))

    # Compute Direct-to-Multipath Ratio (DMR, dB) for Single, DAS, and MVDR
    def _dmr_db(weights: Optional[np.ndarray]) -> float:
        p_sig = 0.0
        p_mp = 0.0
        for idx, ray in enumerate(active_rays):
            a_k = _ula_steering(np.array([ray.arrival_deg]), n_elem=n_elem, d_over_lambda=d_over_lambda)[:, 0]
            gain = 1.0 if weights is None else abs(complex(np.vdot(weights, a_k)))
            pwr = (abs(ray.gain_linear) * gain) ** 2
            if idx == 0:
                p_sig += pwr
            else:
                p_mp += pwr
        return 10.0 * math.log10(max(p_sig, 1e-12) / max(p_mp, 1e-12))

    dmr_single = _dmr_db(None)
    dmr_das = _dmr_db(w_das)
    dmr_mvdr = _dmr_db(w_mvdr)

    return {
        "n_elem": n_elem,
        "theta_deg": theta_grid,
        "p_das_db": p_das_db,
        "p_mvdr_db": p_mvdr_db,
        "resp_das_db": resp_das_db,
        "resp_mvdr_db": resp_mvdr_db,
        "direct_deg": direct_deg,
        "ray_markers": [
            {
                "label": r.label,
                "arrival_deg": round(float(r.arrival_deg), 2),
                "gain_db": round(float(r.gain_db_rel_direct), 2),
            }
            for r in active_rays
        ],
        "dmr_single_db": round(dmr_single, 2),
        "dmr_das_db": round(dmr_das, 2),
        "dmr_mvdr_db": round(dmr_mvdr, 2),
        "mvdr_gain_over_single_db": round(dmr_mvdr - dmr_single, 2),
        "mvdr_gain_over_das_db": round(dmr_mvdr - dmr_das, 2),
    }


# ---------------------------------------------------------------------------
# 5c. Surface-to-Submarine Depth x Range Shadow-Zone & Link-Margin Sweep
# ---------------------------------------------------------------------------

def run_sub_depth_range_sweep(
    base_env: SonarEnvironment,
    depths_m: Optional[List[float]] = None,
    ranges_km: Optional[List[float]] = None,
    sl_db_re_1upa: float = 195.0,
    nl_db_hz: float = 62.0,
    bw_hz: float = 2000.0,
    req_snr_db: float = 10.0,
) -> Dict[str, object]:
    """
    Sweep submarine depth (50 m thermocline, 150 m below layer, 280 m near seabed)
    across 1-6 km horizontal range to map:
      - Total Transmission Loss TL (dB) and Direct-Path Shadow-Zone drop
      - Received Link Margin (dB) = SL - TL - (NL + 10*log10(BW)) - SNR_req
      - RMS Multipath Delay Spread (ms)
      - 2D Acoustic Intensity / Shadow-Zone Field across Depth x Range
    """
    if depths_m is None:
        depths_m = [50.0, 150.0, 280.0]
    if ranges_km is None:
        ranges_km = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0]

    alpha_db_km = thorp_absorption_db_per_km(base_env.fc_hz / 1000.0)
    noise_band_db = nl_db_hz + 10.0 * math.log10(bw_hz)

    curves = {}
    for z_sub in depths_m:
        margins_db = []
        direct_present = []
        rms_delays_ms = []
        tl_list_db = []
        for r_km in ranges_km:
            env_i = dataclasses.replace(base_env, rx_depth_m=z_sub, range_m=r_km * 1000.0)
            try:
                rays_i, _ = solve_eigenrays(env_i, max_bounces=8, max_angle_deg=42.0, n_fan=320, ds=14.0)
            except RuntimeError:
                rays_i = []
            if not rays_i:
                tl_list_db.append(120.0)
                margins_db.append(round(sl_db_re_1upa - 120.0 - noise_band_db - req_snr_db, 2))
                direct_present.append(False)
                rms_delays_ms.append(0.0)
                continue
            has_direct = any(r.n_surface == 0 and r.n_bottom == 0 for r in rays_i)
            # Incoherent total received intensity across resolved eigenrays (absolute TL in dB)
            p_abs = 0.0
            for r in rays_i:
                abs_lin = 10.0 ** (-(alpha_db_km * (r.path_length_m / 1000.0)) / 20.0)
                graz = max(0.35, math.cos(math.radians(abs(r.launch_deg))) ** 0.7)
                refl = (abs(env_i.surface_refl) ** r.n_surface) * ((env_i.bottom_refl * graz) ** r.n_bottom)
                amp = (1.0 / max(r.path_length_m, 1.0)) * abs_lin * refl
                p_abs += amp * amp
            tl_db = -10.0 * math.log10(max(p_abs, 1e-18))
            margin_db = sl_db_re_1upa - tl_db - noise_band_db - req_snr_db

            p_rel = np.array([abs(r.gain_linear) ** 2 for r in rays_i])
            t_rel = np.array([r.excess_delay_ms for r in rays_i])
            t_mean = float(np.sum(p_rel * t_rel) / np.sum(p_rel))
            t_rms = float(math.sqrt(np.sum(p_rel * (t_rel - t_mean) ** 2) / np.sum(p_rel)))

            tl_list_db.append(round(tl_db, 2))
            margins_db.append(round(margin_db, 2))
            direct_present.append(has_direct)
            rms_delays_ms.append(round(t_rms, 2))

        curves[f"{int(z_sub)}m"] = {
            "depth_m": z_sub,
            "tl_db": tl_list_db,
            "margin_db": margins_db,
            "direct_present": direct_present,
            "rms_delay_ms": rms_delays_ms,
        }

    # Build a 2D ray-density acoustic field (Depth x Range) showing the thermocline shadow zone
    r_bins = np.linspace(0.0, 6.0, 120)       # km
    z_bins = np.linspace(0.0, base_env.water_depth_m, 70)
    field_pow = np.zeros((len(z_bins), len(r_bins)), dtype=np.float64)
    fan_angles = np.linspace(-26.0, 26.0, 160)
    for ang in fan_angles:
        r_arr, z_arr, _, ns, nb, _ = trace_ray_rk4(base_env, float(ang), ds=20.0, max_range_m=6000.0)
        # Approximate energy weight along ray (spreading + absorption + rough bounce attenuation)
        r_km_arr = r_arr / 1000.0
        # Track cumulative bounces roughly via slope reversals
        dz_sign = np.sign(np.diff(z_arr))
        bounces = np.concatenate([[0], np.cumsum(np.abs(np.diff(dz_sign)) > 0)])
        bounces = np.pad(bounces, (0, max(0, len(r_arr) - len(bounces))), mode="edge")[: len(r_arr)]
        w_ray = (1.0 / np.maximum(r_arr, 50.0)) * (10.0 ** (-(alpha_db_km * r_km_arr) / 20.0)) * (0.62 ** bounces)
        ri = np.clip(np.searchsorted(r_bins, r_km_arr) - 1, 0, len(r_bins) - 1)
        zi = np.clip(np.searchsorted(z_bins, z_arr) - 1, 0, len(z_bins) - 1)
        np.add.at(field_pow, (zi, ri), w_ray * w_ray)

    # Smooth slightly for clean ray-tube visualization and convert to relative dB
    field_smooth = signal.convolve2d(field_pow, np.ones((3, 3)) / 9.0, mode="same")
    field_db = 10.0 * np.log10(np.maximum(field_smooth, 1e-12))
    field_db -= float(np.percentile(field_db, 99.5))

    return {
        "ranges_km": ranges_km,
        "depths_m": depths_m,
        "curves": curves,
        "field_r_km": [round(float(x), 3) for x in r_bins],
        "field_z_m": [round(float(x), 1) for x in z_bins],
        "field_db": [[round(float(v), 2) for v in row] for row in field_db],
    }


# ---------------------------------------------------------------------------
# 6. Interactive Plotly.js HTML Visual Verification Report (Observatory Light)
# ---------------------------------------------------------------------------

PARULA_COLORSCALE = [
    [0.00, "#352A87"],
    [0.20, "#0F6CD6"],
    [0.42, "#1AA0B2"],
    [0.65, "#6EBE74"],
    [0.85, "#F6C437"],
    [1.00, "#F9FB0E"],
]


def _robust_db_bounds(z: np.ndarray, floor_margin_db: float = 4.0) -> Tuple[float, float]:
    finite = z[np.isfinite(z)]
    noise_floor = float(np.percentile(finite, 20.0))
    peak = float(np.percentile(finite, 99.95))
    zmin = round(noise_floor - floor_margin_db, 1)
    zmax = round(max(peak, zmin + 15.0), 1)
    return zmin, zmax


def build_plotly_report(
    out_html: Path,
    metrics_json: Optional[Path] = None,
    env_name: str = "shallow_littoral",
) -> Dict[str, object]:
    """Run all environments + DFE/active sonar/ULA benchmarks and write Observatory Light HTML report."""
    envs = make_environments()
    primary_env = envs[env_name]
    ds_step = 8.0 if primary_env.range_m >= 1500.0 else 3.0
    eigenrays, fan_rays = solve_eigenrays(primary_env, max_bounces=4, ds=ds_step)

    # Also solve all environments for multi-scenario spot-check comparison
    env_summaries = {}
    for key, env_obj in envs.items():
        ds_k = 8.0 if env_obj.range_m >= 1500.0 else 3.0
        rays_k, _ = solve_eigenrays(env_obj, max_bounces=4, ds=ds_k)
        delay_spread_ms = max(r.excess_delay_ms for r in rays_k)
        # RMS delay spread
        p = np.array([abs(r.gain_linear) ** 2 for r in rays_k])
        t = np.array([r.excess_delay_ms for r in rays_k])
        t_mean = float(np.sum(p * t) / np.sum(p))
        t_rms = float(math.sqrt(np.sum(p * (t - t_mean) ** 2) / np.sum(p)))
        sym_rate_k = 1000.0 if env_obj.fc_hz <= 7000.0 else 2000.0
        comms_k = run_comms_equalization(rays_k, symbol_rate_hz=sym_rate_k, eb_n0_db=15.0, n_payload=2400, seed=123)
        env_summaries[key] = {
            "label": env_obj.label,
            "depth_m": env_obj.water_depth_m,
            "range_m": env_obj.range_m,
            "n_eigenrays": len(rays_k),
            "max_delay_ms": round(delay_spread_ms, 2),
            "rms_delay_ms": round(t_rms, 2),
            "ber_uneq": round(float(comms_k["ber_uneq"]), 5),
            "ber_dfe": round(float(comms_k["ber_dfe"]), 5),
            "evm_dfe_pct": round(float(comms_k["evm_dfe_pct"]), 2),
        }

    max_ray_ms = max(r.excess_delay_ms for r in eigenrays)
    cir_delay_max = max(60.0, min(160.0, max_ray_ms + 18.0))
    bw_hz = 2000.0 if primary_env.fc_hz <= 7000.0 else 4000.0
    sym_rate = 1000.0 if primary_env.fc_hz <= 7000.0 else 2000.0
    n_fb_taps = 128 if sym_rate == 1000.0 else 96

    cir_data = simulate_cir_and_scattering(
        primary_env, eigenrays, delay_max_ms=cir_delay_max, bandwidth_hz=bw_hz
    )
    active_data = run_active_sonar_comparison(primary_env, eigenrays, target_speed_mps=8.0)
    ula_data = run_ula_elevation_beamformer(eigenrays, n_elem=4)
    comms_f64 = run_comms_equalization(
        eigenrays, symbol_rate_hz=sym_rate, eb_n0_db=15.0, n_payload=2500, n_fb=n_fb_taps, fixed_point=False, seed=123
    )
    comms_q15 = run_comms_equalization(
        eigenrays, symbol_rate_hz=sym_rate, eb_n0_db=15.0, n_payload=2500, n_fb=n_fb_taps, fixed_point=True, seed=123
    )
    sweep_data = run_snr_ber_sweep(eigenrays)
    sub_sweep = run_sub_depth_range_sweep(primary_env) if env_name == "surface_to_sub" else None

    cir_zmin, cir_zmax = _robust_db_bounds(cir_data["cir_db"])
    dd_zmin, dd_zmax = _robust_db_bounds(cir_data["dd_db"])

    # Downsample ray traces slightly for fast browser rendering
    def _decim(arr: np.ndarray, step: int = 3) -> List[float]:
        pts = arr[::step]
        if pts[-1] != arr[-1]:
            pts = np.append(pts, arr[-1])
        return [round(float(x), 2) for x in pts]

    payload = {
        "parula": PARULA_COLORSCALE,
        "env": {
            "label": primary_env.label,
            "depth_m": primary_env.water_depth_m,
            "range_m": primary_env.range_m,
            "tx_depth_m": primary_env.tx_depth_m,
            "rx_depth_m": primary_env.rx_depth_m,
            "ssp_z": primary_env.ssp_z_m.tolist(),
            "ssp_c": primary_env.ssp_c_mps.tolist(),
        },
        "fan_rays": [
            {"r": _decim(r, 4), "z": _decim(z, 4)}
            for (r, z, _) in fan_rays
        ],
        "eigenrays": [
            {
                "label": r.label,
                "n_surface": r.n_surface,
                "n_bottom": r.n_bottom,
                "excess_delay_ms": round(r.excess_delay_ms, 2),
                "gain_db": round(r.gain_db_rel_direct, 2),
                "gain_sign": "+" if r.gain_linear >= 0 else "-",
                "arrival_deg": round(r.arrival_deg, 2),
                "r": _decim(r.r_trace, 3),
                "z": _decim(r.z_trace, 3),
            }
            for r in eigenrays
        ],
        "cir": {
            "t_slow_s": [round(float(x), 3) for x in cir_data["t_slow_s"]],
            "tau_ms": [round(float(x), 2) for x in cir_data["tau_ms"]],
            "z_db": [[round(float(v), 2) for v in row] for row in cir_data["cir_db"].T],
            "zmin": cir_zmin,
            "zmax": cir_zmax,
        },
        "dd": {
            "doppler_hz": [round(float(x), 2) for x in cir_data["doppler_hz"]],
            "tau_ms": [round(float(x), 2) for x in cir_data["tau_ms"]],
            "z_db": [[round(float(v), 2) for v in row] for row in cir_data["dd_db"]],
            "zmin": dd_zmin,
            "zmax": dd_zmax,
        },
        "active": {
            "delay_ms": [round(float(x), 3) for x in active_data["delay_ms"][::2]],
            "hfm_db": [round(float(x), 2) for x in active_data["hfm_db"][::2]],
            "lfm_db": [round(float(x), 2) for x in active_data["lfm_db"][::2]],
            "advantage_db": round(float(active_data["doppler_loss_advantage_db"]), 2),
        },
        "ula": {
            "theta_deg": [round(float(x), 2) for x in ula_data["theta_deg"]],
            "p_das_db": [round(float(x), 2) for x in ula_data["p_das_db"]],
            "p_mvdr_db": [round(float(x), 2) for x in ula_data["p_mvdr_db"]],
            "resp_das_db": [round(float(x), 2) for x in ula_data["resp_das_db"]],
            "resp_mvdr_db": [round(float(x), 2) for x in ula_data["resp_mvdr_db"]],
            "direct_deg": round(float(ula_data["direct_deg"]), 2),
            "ray_markers": ula_data["ray_markers"],
            "dmr_single_db": ula_data["dmr_single_db"],
            "dmr_das_db": ula_data["dmr_das_db"],
            "dmr_mvdr_db": ula_data["dmr_mvdr_db"],
        },
        "sub_sweep": sub_sweep,
        "comms": {
            "uneq_i": [round(float(z.real), 4) for z in comms_f64["rx_uneq_payload"][:900]],
            "uneq_q": [round(float(z.imag), 4) for z in comms_f64["rx_uneq_payload"][:900]],
            "dfe_i": [round(float(z.real), 4) for z in comms_f64["y_dfe_payload"][:900]],
            "dfe_q": [round(float(z.imag), 4) for z in comms_f64["y_dfe_payload"][:900]],
            "q15_i": [round(float(z.real), 4) for z in comms_q15["y_dfe_payload"][:900]],
            "q15_q": [round(float(z.imag), 4) for z in comms_q15["y_dfe_payload"][:900]],
            "mse_sym": list(range(0, len(comms_f64["mse_db"]), 4)),
            "mse_db": [round(float(v), 2) for v in comms_f64["mse_db"][::4]],
            "fbf_delay_ms": [round((i + 1) * 1000.0 / comms_f64["symbol_rate_hz"], 2) for i in range(len(comms_f64["w_fb"]))],
            "fbf_mag_db": [round(float(20.0 * math.log10(max(abs(v), 1e-4))), 2) for v in comms_f64["w_fb"]],
            "sweep": sweep_data,
        },
    }

    summary_metrics = {
        "primary_environment": primary_env.name,
        "carrier_khz": primary_env.fc_hz / 1000.0,
        "sample_rate_khz": primary_env.fs_hz / 1000.0,
        "n_eigenrays": len(eigenrays),
        "max_excess_delay_ms": round(max(r.excess_delay_ms for r in eigenrays), 2),
        "hfm_vs_lfm_doppler_gain_db": round(float(active_data["doppler_loss_advantage_db"]), 2),
        "comms_eb_n0_db": 15.0,
        "ber_unequalized": round(float(comms_f64["ber_uneq"]), 5),
        "ber_linear_ffe": round(float(comms_f64["ber_lin"]), 5),
        "ber_dfe_float64": round(float(comms_f64["ber_dfe"]), 5),
        "ber_dfe_q15": round(float(comms_q15["ber_dfe"]), 5),
        "evm_unequalized_pct": round(float(comms_f64["evm_uneq_pct"]), 2),
        "evm_dfe_float64_pct": round(float(comms_f64["evm_dfe_pct"]), 2),
        "evm_dfe_q15_pct": round(float(comms_q15["evm_dfe_pct"]), 2),
        "snr_out_dfe_db": round(float(comms_f64["snr_out_db"]), 2),
        "ula_dmr_single_db": ula_data["dmr_single_db"],
        "ula_dmr_das_db": ula_data["dmr_das_db"],
        "ula_dmr_mvdr_db": ula_data["dmr_mvdr_db"],
        "ula_mvdr_gain_over_single_db": ula_data["mvdr_gain_over_single_db"],
        "sub_depth_range_sweep": (
            {
                "ranges_km": sub_sweep["ranges_km"],
                "curves": sub_sweep["curves"],
            }
            if sub_sweep is not None
            else None
        ),
        "environments": env_summaries,
    }

    if metrics_json is not None:
        metrics_json.parent.mkdir(parents=True, exist_ok=True)
        metrics_json.write_text(json.dumps(summary_metrics, indent=2) + "\n", encoding="utf-8")

    # Build eigenray table rows
    ray_rows = []
    for r in eigenrays:
        sign_badge = "Invert (-1)" if r.gain_linear < 0 else "In-Phase (+1)"
        ray_rows.append(
            f"<tr><td><strong>{r.label}</strong></td>"
            f"<td>{r.excess_delay_ms:.2f} ms</td>"
            f"<td>{r.gain_db_rel_direct:+.2f} dB</td>"
            f"<td>{sign_badge}</td>"
            f"<td>{r.arrival_deg:+.1f}&deg;</td></tr>"
        )
    ray_table_html = "\n".join(ray_rows)

    env_rows = []
    for k, s in env_summaries.items():
        env_rows.append(
            f"<tr><td><strong>{s['label']}</strong></td>"
            f"<td>{s['depth_m']:.0f} m / {s['range_m']:.0f} m</td>"
            f"<td>{s['n_eigenrays']}</td>"
            f"<td>{s['max_delay_ms']:.1f} ms (RMS {s['rms_delay_ms']:.1f} ms)</td>"
            f"<td>{s['ber_uneq']:.4f}</td>"
            f"<td><strong>{s['ber_dfe']:.5f}</strong></td>"
            f"<td>{s['evm_dfe_pct']:.1f}%</td></tr>"
        )
    env_table_html = "\n".join(env_rows)

    sub_sweep_html = ""
    if sub_sweep is not None:
        sub_sweep_html = """
  <h2>5. Submarine Depth &times; Range Shadow Zone &amp; Link-Margin Cliff</h2>
  <p>
    Steep downward refraction through the seasonal thermocline bends shallow rays away from the upper water column and creates a pronounced acoustic shadow zone.
    Sweeping submarine depth across fifty, one hundred fifty, and two hundred eighty meters shows where the direct path drops out and bottom-bounce paths must carry the link.
  </p>
  <div class="two-col">
    <div class="card"><div id="plot-sub-field" class="plot-tall"></div></div>
    <div class="card"><div id="plot-sub-margin" class="plot-tall"></div></div>
  </div>
"""

    html = f"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Stage 4: kHz Underwater Sonar &amp; Multipath Mitigation — ZUBoard 1CG Lab</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {{
      --bg: #FAF9F6;
      --surface: #FFFFFF;
      --surface-alt: #F2F0EA;
      --border: #E2DFD7;
      --border-strong: #C9C4B8;
      --ink: #161B22;
      --ink-secondary: #364152;
      --ink-muted: #5C6778;
      --accent: #1E4D8C;
      --accent-2: #C84B28;
      --ok: #157F5B;
      --warn: #B45309;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      background: var(--bg);
      color: var(--ink);
      line-height: 1.6;
    }}
    .wrap {{
      max-width: 1180px;
      margin: 0 auto;
      padding: 28px 20px 64px;
    }}
    header {{
      border-bottom: 2px solid var(--border);
      padding-bottom: 18px;
      margin-bottom: 26px;
    }}
    .kicker {{
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--accent);
      font-weight: 700;
      margin-bottom: 6px;
    }}
    h1 {{
      margin: 0 0 8px;
      font-size: 1.9rem;
      line-height: 1.22;
    }}
    h2 {{
      margin: 34px 0 10px;
      font-size: 1.32rem;
      border-left: 4px solid var(--accent);
      padding-left: 10px;
    }}
    p {{
      color: var(--ink-secondary);
      max-width: 82ch;
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 14px;
      margin: 22px 0 28px;
    }}
    .kpi {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 16px;
      box-shadow: 0 1px 2px rgba(22, 27, 34, 0.04);
    }}
    .kpi .label {{
      font-size: 0.78rem;
      color: var(--ink-muted);
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }}
    .kpi .val {{
      font-size: 1.55rem;
      font-weight: 700;
      color: var(--ink);
      margin-top: 4px;
    }}
    .kpi .sub {{
      font-size: 0.84rem;
      color: var(--ink-muted);
      margin-top: 2px;
    }}
    .kpi.ok .val {{ color: var(--ok); }}
    .kpi.accent .val {{ color: var(--accent); }}
    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px;
      margin-bottom: 20px;
    }}
    .two-col {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
      gap: 18px;
    }}
    .plot-box {{
      width: 100%;
      height: 410px;
    }}
    .plot-tall {{
      width: 100%;
      height: 440px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      overflow: hidden;
      font-size: 0.92rem;
    }}
    th, td {{
      padding: 9px 12px;
      border-bottom: 1px solid var(--border);
      text-align: left;
    }}
    th {{
      background: var(--surface-alt);
      color: var(--ink);
      font-weight: 600;
    }}
    .callout {{
      background: var(--surface-alt);
      border-left: 4px solid var(--ok);
      padding: 12px 16px;
      border-radius: 6px;
      margin: 14px 0 20px;
      font-size: 0.94rem;
      color: var(--ink-secondary);
    }}
    footer {{
      margin-top: 40px;
      padding-top: 16px;
      border-top: 1px solid var(--border);
      font-size: 0.85rem;
      color: var(--ink-muted);
    }}
  </style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="kicker">ZUBoard 1CG DSP Lab &middot; Stage 4 Golden Model Verification</div>
    <h1>kHz Underwater Sonar &amp; Multipath Mitigation</h1>
    <p>
      Underwater acoustic links at ten kilohertz face long surface-bottom bounce delays and severe wideband Doppler scaling.
      This golden model verifies our ray-traced channel physics, active chirp ambiguity, and sparse adaptive decision-feedback equalizer before RTL synthesis on the ZUBoard.
    </p>
  </header>

  <div class="kpi-grid">
    <div class="kpi accent">
      <div class="label">Multipath Delay Spread</div>
      <div class="val">{summary_metrics['max_excess_delay_ms']:.1f} ms</div>
      <div class="sub">{summary_metrics['n_eigenrays']} resolved eigenrays at {summary_metrics['carrier_khz']:.0f} kHz</div>
    </div>
    <div class="kpi ok">
      <div class="label">DFE Payload BER (15 dB)</div>
      <div class="val">{summary_metrics['ber_dfe_float64']:.5f}</div>
      <div class="sub">vs. {summary_metrics['ber_unequalized']:.3f} unequalized</div>
    </div>
    <div class="kpi ok">
      <div class="label">Fixed-Point Q1.15 EVM</div>
      <div class="val">{summary_metrics['evm_dfe_q15_pct']:.1f}%</div>
      <div class="sub">Float64 reference: {summary_metrics['evm_dfe_float64_pct']:.1f}%</div>
    </div>
    <div class="kpi accent">
      <div class="label">HFM vs. LFM Doppler Margin</div>
      <div class="val">+{summary_metrics['hfm_vs_lfm_doppler_gain_db']:.1f} dB</div>
      <div class="sub">Peak gain at 8.0 m/s (150 ms ping)</div>
    </div>
  </div>

  <h2>1. Sound Speed Profile &amp; Eigenray Geometry</h2>
  <p>
    Acoustic waves bend toward slower water according to Snell's law.
    In this shallow littoral channel, surface and seabed reflections arrive tens of milliseconds after the direct path, creating overlapping echoes and inverted surface phases.
  </p>
  <div class="two-col">
    <div class="card"><div id="plot-ssp" class="plot-box"></div></div>
    <div class="card"><div id="plot-rays" class="plot-box"></div></div>
  </div>

  <div class="card">
    <table>
      <thead>
        <tr><th>Eigenray Path</th><th>Excess Delay</th><th>Rel. Amplitude</th><th>Surface Phase</th><th>Arrival Elevation</th></tr>
      </thead>
      <tbody>
        {ray_table_html}
      </tbody>
    </table>
  </div>

  <h2>2. Time-Varying CIR Waterfall &amp; Delay-Doppler Scattering</h2>
  <p>
    Moving sea waves modulate the length of every surface-bounced ray while leaving the direct and bottom paths steady.
    In the Delay-Doppler map, surface echoes broaden along the Doppler axis, whereas pure bottom paths remain sharp.
  </p>
  <div class="two-col">
    <div class="card"><div id="plot-cir" class="plot-tall"></div></div>
    <div class="card"><div id="plot-dd" class="plot-tall"></div></div>
  </div>

  <h2>3. Adaptive Sparse DFE + PLL vs. Unequalized Constellation</h2>
  <p>
    A ninety-six-tap proportionate decision-feedback equalizer cancels the sparse multipath echoes while an embedded phase loop tracks residual Doppler drift.
    The fixed-point Q1.15 path closely tracks double-precision performance, confirming clean headroom for a time-multiplexed DSP48E2 engine on the ZUBoard.
  </p>
  <div class="two-col">
    <div class="card"><div id="plot-const" class="plot-box"></div></div>
    <div class="card"><div id="plot-ber" class="plot-box"></div></div>
  </div>
  <div class="two-col">
    <div class="card"><div id="plot-fbf" class="plot-box"></div></div>
    <div class="card"><div id="plot-active" class="plot-box"></div></div>
  </div>

  <div class="callout">
    <strong>Visual verification signature:</strong> The feedback tap peaks in the lower-left plot align directly with the ray-traced bounce delays in Section 1, confirming that the sparse equalizer learned the true physical waveguide impulse response rather than overfitting noise.
  </div>

  <h2>4. Four-Element Hydrophone ULA Elevation Beamforming (DAS vs. MVDR)</h2>
  <p>
    A compact four-element vertical hydrophone array separates arriving echoes by elevation angle before equalization.
    Adaptive minimum-variance beamforming steers unity gain toward the direct arrival while placing deep spatial nulls onto the surface and bottom bounce directions.
  </p>
  <div class="two-col">
    <div class="card"><div id="plot-ula-spec" class="plot-box"></div></div>
    <div class="card"><div id="plot-ula-beam" class="plot-box"></div></div>
  </div>
  <div class="callout">
    <strong>Direct-to-Multipath Ratio (DMR):</strong> Single hydrophone = <strong>{ula_data['dmr_single_db']:+.2f} dB</strong> &rarr; 4-element Delay-and-Sum = <strong>{ula_data['dmr_das_db']:+.2f} dB</strong> &rarr; 4-element MVDR = <strong>{ula_data['dmr_mvdr_db']:+.2f} dB</strong> (<strong>{ula_data['mvdr_gain_over_single_db']:+.2f} dB</strong> spatial multipath rejection over a single sensor).
  </div>

  {sub_sweep_html}
  <h2>{"6" if sub_sweep is not None else "5"}. Multi-Environment Spot-Check Summary</h2>
  <p>
    We tested the same sparse equalizer across three distinct acoustic waveguides at identical transmit power.
    In every regime, the unequalized link fails completely while the adaptive equalizer recovers clean data.
  </p>
  <div class="card">
    <table>
      <thead>
        <tr><th>Acoustic Environment</th><th>Depth / Range</th><th>Eigenrays</th><th>Delay Spread</th><th>Unequalized BER</th><th>DFE BER</th><th>DFE EVM</th></tr>
      </thead>
      <tbody>
        {env_table_html}
      </tbody>
    </table>
  </div>

  <footer>
    Generated by <code>model/sonar_multipath_model.py</code> &middot; Observatory Light theme &middot; Parula 2D dynamic range anchored below noise floor.
  </footer>
</div>

<script>
const D = {json.dumps(payload)};
const LIGHT_LAYOUT = {{
  paper_bgcolor: '#FFFFFF',
  plot_bgcolor: '#FFFFFF',
  font: {{ color: '#161B22', family: 'Inter, Segoe UI, sans-serif', size: 12 }},
  margin: {{ l: 62, r: 24, t: 42, b: 50 }},
  hoverlabel: {{ bgcolor: '#FFFFFF', bordercolor: '#C9C4B8', font: {{ color: '#161B22' }} }}
}};
const CFG = {{ responsive: true, displaylogo: false }};

// 1a. Sound Speed Profile
Plotly.react('plot-ssp', [{{
  x: D.env.ssp_c,
  y: D.env.ssp_z,
  mode: 'lines+markers',
  line: {{ color: '#1E4D8C', width: 3 }},
  marker: {{ size: 7 }},
  name: 'c(z)'
}}], {{
  ...LIGHT_LAYOUT,
  title: 'Sound Speed Profile c(z)',
  xaxis: {{ title: 'Sound Speed (m/s)', gridcolor: '#E8E5DD', zerolinecolor: '#C9C4B8' }},
  yaxis: {{ title: 'Depth (m)', autorange: 'reversed', gridcolor: '#E8E5DD', zerolinecolor: '#C9C4B8' }}
}}, CFG);

// 1b. Ray Fan + Eigenrays
const rayTraces = [];
D.fan_rays.forEach((fr, idx) => {{
  rayTraces.push({{
    x: fr.r, y: fr.z, mode: 'lines',
    line: {{ color: 'rgba(92,103,120,0.16)', width: 1 }},
    showlegend: idx === 0,
    name: 'Launch Fan',
    hoverinfo: 'skip'
  }});
}});
const rayPalette = ['#1E4D8C', '#C84B28', '#157F5B', '#C48A14', '#7A4B94', '#5C6778'];
D.eigenrays.forEach((er, idx) => {{
  rayTraces.push({{
    x: er.r, y: er.z, mode: 'lines',
    line: {{ color: rayPalette[idx % rayPalette.length], width: idx === 0 ? 3.2 : 2.2 }},
    name: `${{er.label}} (+${{er.excess_delay_ms}} ms)`
  }});
}});
rayTraces.push({{
  x: [0, D.env.range_m], y: [D.env.tx_depth_m, D.env.rx_depth_m],
  mode: 'markers+text', text: ['TX', 'RX'], textposition: 'top center',
  marker: {{ size: 10, color: ['#1E4D8C', '#C84B28'], symbol: ['circle', 'diamond'] }},
  name: 'TX / RX'
}});
Plotly.react('plot-rays', rayTraces, {{
  ...LIGHT_LAYOUT,
  title: `Snell-Law Eigenrays (${{D.env.label}})`,
  xaxis: {{ title: 'Horizontal Range (m)', gridcolor: '#E8E5DD' }},
  yaxis: {{ title: 'Depth (m)', range: [D.env.depth_m, 0], gridcolor: '#E8E5DD' }},
  legend: {{ orientation: 'h', y: -0.22, font: {{ size: 10 }} }},
  margin: {{ l: 58, r: 18, t: 42, b: 86 }}
}}, CFG);

// 2a. CIR Waterfall (Y = Excess Delay ascending, X = Slow Time)
Plotly.react('plot-cir', [{{
  type: 'heatmap',
  x: D.cir.t_slow_s,
  y: D.cir.tau_ms,
  z: D.cir.z_db,
  colorscale: D.parula,
  zmin: D.cir.zmin,
  zmax: D.cir.zmax,
  colorbar: {{ title: 'dB rel. Direct' }}
}}], {{
  ...LIGHT_LAYOUT,
  title: 'Time-Varying Channel Impulse Response |h(t, tau)|',
  xaxis: {{ title: 'Slow Time (s)', gridcolor: '#E8E5DD' }},
  yaxis: {{ title: 'Excess Delay (ms)', gridcolor: '#E8E5DD' }}
}}, CFG);

// 2b. Delay-Doppler Scattering Function (Y = Excess Delay ascending, X = Doppler Hz)
Plotly.react('plot-dd', [{{
  type: 'heatmap',
  x: D.dd.doppler_hz,
  y: D.dd.tau_ms,
  z: D.dd.z_db,
  colorscale: D.parula,
  zmin: D.dd.zmin,
  zmax: D.dd.zmax,
  colorbar: {{ title: 'dB' }}
}}], {{
  ...LIGHT_LAYOUT,
  title: 'Delay-Doppler Scattering Function S(tau, f_d)',
  xaxis: {{ title: 'Doppler Frequency (Hz)', gridcolor: '#E8E5DD' }},
  yaxis: {{ title: 'Excess Delay (ms)', gridcolor: '#E8E5DD' }}
}}, CFG);

// 3a. Constellation: Unequalized vs Float64 DFE vs Q1.15 DFE
Plotly.react('plot-const', [
  {{
    x: D.comms.uneq_i, y: D.comms.uneq_q, mode: 'markers',
    marker: {{ color: 'rgba(200,75,40,0.32)', size: 5 }},
    name: 'Unequalized (Multipath ISI)'
  }},
  {{
    x: D.comms.dfe_i, y: D.comms.dfe_q, mode: 'markers',
    marker: {{ color: 'rgba(30,77,140,0.55)', size: 5 }},
    name: 'Sparse IPNLMS-DFE (Float64)'
  }},
  {{
    x: D.comms.q15_i, y: D.comms.q15_q, mode: 'markers',
    marker: {{ color: 'rgba(21,127,91,0.55)', size: 4, symbol: 'cross' }},
    name: 'Sparse IPNLMS-DFE (Q1.15)'
  }}
], {{
  ...LIGHT_LAYOUT,
  title: 'QPSK Payload Constellation (Eb/N0 = 15 dB)',
  xaxis: {{ title: 'In-Phase (I)', range: [-2.0, 2.0], gridcolor: '#E8E5DD', zerolinecolor: '#C9C4B8' }},
  yaxis: {{ title: 'Quadrature (Q)', range: [-2.0, 2.0], scaleanchor: 'x', gridcolor: '#E8E5DD', zerolinecolor: '#C9C4B8' }},
  legend: {{ orientation: 'h', y: -0.22 }}
}}, CFG);

// 3b. BER vs Eb/N0 Curve
Plotly.react('plot-ber', [
  {{ x: D.comms.sweep.eb_n0_db, y: D.comms.sweep.ber_uneq, mode: 'lines+markers', line: {{ color: '#C84B28', width: 2.5, dash: 'dot' }}, name: 'Unequalized' }},
  {{ x: D.comms.sweep.eb_n0_db, y: D.comms.sweep.ber_lin, mode: 'lines+markers', line: {{ color: '#C48A14', width: 2.2, dash: 'dash' }}, name: 'Linear FFE Only' }},
  {{ x: D.comms.sweep.eb_n0_db, y: D.comms.sweep.ber_dfe_f64, mode: 'lines+markers', line: {{ color: '#1E4D8C', width: 3 }}, name: 'Sparse DFE + PLL (Float64)' }},
  {{ x: D.comms.sweep.eb_n0_db, y: D.comms.sweep.ber_dfe_q15, mode: 'lines+markers', line: {{ color: '#157F5B', width: 2.2 }}, marker: {{ symbol: 'square' }}, name: 'Sparse DFE + PLL (Q1.15)' }}
], {{
  ...LIGHT_LAYOUT,
  title: 'BER vs. Eb/N0 Over 40+ ms Shallow-Water Multipath',
  xaxis: {{ title: 'Eb/N0 (dB)', gridcolor: '#E8E5DD' }},
  yaxis: {{ title: 'Bit Error Rate (BER)', type: 'log', range: [-5.2, -0.2], gridcolor: '#E8E5DD' }},
  legend: {{ orientation: 'h', y: -0.24 }}
}}, CFG);

// 3c. Learned Sparse DFE Feedback Taps vs True Eigenray Delays
const fbfTraces = [{{
  x: D.comms.fbf_delay_ms,
  y: D.comms.fbf_mag_db,
  mode: 'lines',
  line: {{ color: '#1E4D8C', width: 2 }},
  fill: 'tozeroy',
  fillcolor: 'rgba(30,77,140,0.12)',
  name: 'Learned |w_fb(tau)|'
}}];
const maxFbfMs = D.comms.fbf_delay_ms[D.comms.fbf_delay_ms.length - 1];
const bounceRays = D.eigenrays.filter(r => r.excess_delay_ms > 0.2 && r.excess_delay_ms <= maxFbfMs);
fbfTraces.push({{
  x: bounceRays.map(r => r.excess_delay_ms),
  y: bounceRays.map(r => r.gain_db),
  mode: 'markers',
  marker: {{ color: '#C84B28', size: 9, symbol: 'diamond' }},
  text: bounceRays.map(r => r.label),
  name: 'True Eigenray Bounces'
}});
Plotly.react('plot-fbf', fbfTraces, {{
  ...LIGHT_LAYOUT,
  title: 'Learned DFE Feedback Taps vs. True Eigenray Delays',
  xaxis: {{ title: 'Post-Cursor Excess Delay (ms)', gridcolor: '#E8E5DD' }},
  yaxis: {{ title: 'Magnitude (dB)', range: [-42, 2], gridcolor: '#E8E5DD' }},
  legend: {{ orientation: 'h', y: -0.22 }}
}}, CFG);

// 3d. Active Sonar: HFM vs LFM Matched-Filter Response under 8.0 m/s Wideband Doppler
Plotly.react('plot-active', [
  {{ x: D.active.delay_ms, y: D.active.hfm_db, mode: 'lines', line: {{ color: '#1E4D8C', width: 2.2 }}, name: 'HFM Chirp (Doppler-Tolerant)' }},
  {{ x: D.active.delay_ms, y: D.active.lfm_db, mode: 'lines', line: {{ color: '#C84B28', width: 1.8, dash: 'dash' }}, name: 'LFM Chirp (Wideband Mismatch)' }}
], {{
  ...LIGHT_LAYOUT,
  title: 'Active Sonar Matched Filter (8.0 m/s Wideband Doppler + Multipath)',
  xaxis: {{ title: 'Excess Delay (ms)', gridcolor: '#E8E5DD' }},
  yaxis: {{ title: 'Matched-Filter Output (dB)', range: [-40, 2], gridcolor: '#E8E5DD' }},
  legend: {{ orientation: 'h', y: -0.22 }}
}}, CFG);

// 4a. 4-Element ULA Spatial Spectrum (DAS vs MVDR)
const ulaAngleShapes = D.ula.ray_markers.map((rm, idx) => ({{
  type: 'line',
  x0: rm.arrival_deg, x1: rm.arrival_deg, y0: -32, y1: 2,
  line: {{ color: idx === 0 ? '#157F5B' : 'rgba(200,75,40,0.45)', width: idx === 0 ? 2 : 1.2, dash: idx === 0 ? 'solid' : 'dot' }}
}}));
Plotly.react('plot-ula-spec', [
  {{ x: D.ula.theta_deg, y: D.ula.p_das_db, mode: 'lines', line: {{ color: '#C48A14', width: 2.2, dash: 'dash' }}, name: 'Delay-and-Sum (4-elem)' }},
  {{ x: D.ula.theta_deg, y: D.ula.p_mvdr_db, mode: 'lines', line: {{ color: '#1E4D8C', width: 2.8 }}, name: 'MVDR / Capon (4-elem)' }},
  {{
    x: D.ula.ray_markers.map(r => r.arrival_deg),
    y: D.ula.ray_markers.map((r, i) => i === 0 ? 0.5 : -2.0),
    mode: 'markers',
    marker: {{ color: D.ula.ray_markers.map((r, i) => i === 0 ? '#157F5B' : '#C84B28'), size: 8, symbol: 'triangle-down' }},
    text: D.ula.ray_markers.map(r => `${{r.label}} (${{r.arrival_deg}} deg)`),
    name: 'Eigenray Angles'
  }}
], {{
  ...LIGHT_LAYOUT,
  title: '4-Element Hydrophone ULA Elevation Spectrum',
  xaxis: {{ title: 'Arrival Elevation Angle (deg)', gridcolor: '#E8E5DD' }},
  yaxis: {{ title: 'Normalized Spatial Power (dB)', range: [-32, 2], gridcolor: '#E8E5DD' }},
  shapes: ulaAngleShapes,
  legend: {{ orientation: 'h', y: -0.22 }}
}}, CFG);

// 4b. Steered Beampattern (Direct Arrival Gain vs Bounce Nulls)
Plotly.react('plot-ula-beam', [
  {{ x: D.ula.theta_deg, y: D.ula.resp_das_db, mode: 'lines', line: {{ color: '#C48A14', width: 2.2, dash: 'dash' }}, name: 'DAS Steered to Direct' }},
  {{ x: D.ula.theta_deg, y: D.ula.resp_mvdr_db, mode: 'lines', line: {{ color: '#1E4D8C', width: 2.8 }}, name: 'MVDR Adaptive Nulling' }}
], {{
  ...LIGHT_LAYOUT,
  title: `Steered Beampattern (Direct = ${{D.ula.direct_deg}} deg, Nulls on Bounces)`,
  xaxis: {{ title: 'Elevation Angle (deg)', gridcolor: '#E8E5DD' }},
  yaxis: {{ title: 'Array Gain |w^H a(theta)| (dB)', range: [-35, 3], gridcolor: '#E8E5DD' }},
  shapes: ulaAngleShapes,
  legend: {{ orientation: 'h', y: -0.22 }}
}}, CFG);

// 5. Optional Surface-to-Submarine Depth x Range Shadow Zone & Link-Margin Cliff
if (D.sub_sweep) {{
  const S = D.sub_sweep;
  Plotly.react('plot-sub-field', [{{
    type: 'heatmap',
    x: S.field_r_km,
    y: S.field_z_m,
    z: S.field_db,
    colorscale: D.parula,
    zmin: -34,
    zmax: 0,
    colorbar: {{ title: 'Rel. Intensity (dB)' }}
  }}], {{
    ...LIGHT_LAYOUT,
    title: '2D Acoustic Field & Thermocline Shadow Zone (6 kHz)',
    xaxis: {{ title: 'Horizontal Range (km)', gridcolor: '#E8E5DD' }},
    yaxis: {{ title: 'Depth (m)', autorange: 'reversed', gridcolor: '#E8E5DD' }},
    shapes: [
      {{ type: 'line', x0: 0, x1: 6, y0: 50, y1: 50, line: {{ color: '#FFFFFF', width: 1.3, dash: 'dot' }} }},
      {{ type: 'line', x0: 0, x1: 6, y0: 150, y1: 150, line: {{ color: '#FFFFFF', width: 1.5, dash: 'dash' }} }},
      {{ type: 'line', x0: 0, x1: 6, y0: 280, y1: 280, line: {{ color: '#FFFFFF', width: 1.3, dash: 'dot' }} }}
    ]
  }}, CFG);

  const depthStyles = {{
    '50m':  {{ color: '#C84B28', dash: 'dot',  label: '50 m (In Thermocline)' }},
    '150m': {{ color: '#1E4D8C', dash: 'solid', label: '150 m (Below Layer Depth)' }},
    '280m': {{ color: '#157F5B', dash: 'dash', label: '280 m (Near Seabed)' }}
  }};
  const mTraces = Object.keys(S.curves).map(k => ({{
    x: S.ranges_km,
    y: S.curves[k].margin_db,
    mode: 'lines+markers',
    line: {{ color: depthStyles[k].color, width: 2.6, dash: depthStyles[k].dash }},
    marker: {{ size: 7 }},
    name: depthStyles[k].label
  }}));
  Plotly.react('plot-sub-margin', mTraces, {{
    ...LIGHT_LAYOUT,
    title: 'Surface-to-Sub Link Margin vs. Range (SL=195 dB, 6 kHz)',
    xaxis: {{ title: 'Horizontal Range (km)', gridcolor: '#E8E5DD' }},
    yaxis: {{ title: 'Link Margin Above 10 dB Req. SNR (dB)', gridcolor: '#E8E5DD', zerolinecolor: '#C84B28' }},
    shapes: [{{ type: 'line', x0: 1, x1: 6, y0: 0, y1: 0, line: {{ color: '#C84B28', width: 1.5, dash: 'dash' }} }}],
    legend: {{ orientation: 'h', y: -0.22 }}
  }}, CFG);
}}
</script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")
    return summary_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4 kHz Underwater Sonar & Multipath Golden Model")
    parser.add_argument(
        "--env",
        type=str,
        default="shallow_littoral",
        choices=list(make_environments().keys()),
        help="Primary underwater acoustic environment to plot in detail",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("studies/stage4_sonar_multipath_study.html"),
        help="Path to write interactive Plotly HTML verification report",
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path("studies/stage4_sonar_multipath_bench.json"),
        help="Path to write JSON verification summary",
    )
    args = parser.parse_args()
    summary = build_plotly_report(args.report, args.metrics, env_name=args.env)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
