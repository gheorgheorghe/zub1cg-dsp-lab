"""Fresnel-Whitened LFM Range Compression & Doerry SAND2018-3614 Q1.15 Fixtures.

Self-contained fixed-point comparison harness for Avnet ZUBoard 1CG (XCZU1CG)
Stage 2 Radar DSP verification, porting:
  1. Fresnel-whitened mismatched LFM range-compression filter (canceling rectangular
     chirp passband Fresnel ripple to suppress paired echoes by > 80 dB in float64)
     plus symmetric signed Q1.15 ADC/weight/R2SDF quantization comparison.
  2. Doerry SAND2018-3614 multi-zone PRF-folded LO phase-noise synthesis (5 presets,
     exact 4*sin^2(pi*tau*f) monostatic correlation vs 2x uncorrelated vs thermal-only)
     driving head-to-head Float64 Golden vs ZUBoard 1CG bit-exact Q1.15 PL Golden
     (`r2sdf_fft_fixed_1d` + `ca_cfar_2d_int` from ``model/radar_dsp_fixed.py``).

Canonical RDM axis convention throughout:
  - 2D arrays indexed as ``[range_idx, doppler_idx]`` (rows = Range ascending,
    cols = Doppler).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Literal, Sequence

import numpy as np
from scipy.signal import windows as sp_windows

from model.radar_dsp_fixed import (
    ca_cfar_2d_int,
    compute_sqnr_db,
    r2sdf_fft_fixed_1d,
)
from model.radar_physics import (
    CANONICAL_GRID,
    C_LIGHT_MPS,
    GridProfile,
    SILICON_GRID,
    XCZU1CG_BRAM36K_COUNT,
    XCZU1CG_DSP48E2_COUNT,
    grid_resource_budget,
)

# =============================================================================
# Physical Constants & Type Aliases
# =============================================================================
K_BOLTZMANN_J_K: float = 1.380649e-23
T0_REF_K: float = 290.0
_FLOOR_EPS: float = 1e-300
_DEFAULT_MAX_N_FOLD: int = 512

ArmMode = Literal[
    "correlated_monostatic",
    "uncorrelated_lo",
    "thermal_only",
    "small_angle_linearized",
]
RangeFilterMode = Literal["sinc2", "rect"]
WindowName = Literal["blackman_harris", "taylor_70", "blackman", "hann", "rect"]

# Verified Vivado 2024.2 post-route XCZU1CG Stage 2 PL signoff (256x64 @ 200 MHz)
XCZU1CG_VERIFIED_PL_SIGNOFF: dict[str, Any] = {
    "device": "xczu1cg-sbva484-1-e",
    "pl_clk_mhz": 200.0,
    "effective_fmax_mhz": 217.37,
    "cpi_streaming_latency_us": 81.92,
    "dsp48e2_used": 42,
    "dsp48e2_avail": XCZU1CG_DSP48E2_COUNT,
    "bram36k_used": 42.0,
    "bram36k_avail": XCZU1CG_BRAM36K_COUNT,
    "clb_luts_used": 14451,
    "clb_luts_avail": 37440,
}


# =============================================================================
# Schemas & Doerry SAND2018-3614 Phase-Noise Presets
# =============================================================================
@dataclass(frozen=True)
class VibrationSpec:
    """Doerry SAND2018-3614 Sec. 2.10 (Eqs. 85-89) vibration-induced phase noise."""

    enabled: bool = False
    g_sensitivity_per_g: float = 0.91e-9
    freqs_hz: tuple[float, ...] = (10.0, 20.0, 150.0, 600.0, 2000.0)
    accel_psd_g2_hz: tuple[float, ...] = (0.002, 0.005, 0.040, 0.040, 0.0035)
    axes_multiplier: float = 3.0
    isolator_fn_hz: float | None = None
    isolator_zeta: float = 0.25


@dataclass(frozen=True)
class PhaseNoiseMask:
    """Piecewise log-log oscillator phase-noise mask L(f) [dBc/Hz], S_phi(f) = L(|f|)."""

    name: str
    label: str
    offsets_hz: tuple[float, ...]
    l_dbc_hz: tuple[float, ...]
    f_ref_hz: float = 100.0e6
    defined_at_ref: bool = True
    f_min_hz: float = 1.0
    stalo_filter_bw_hz: float = 1.0e6
    stalo_filter_order: int = 2
    noncommon_tx_dbc_hz: float | None = None
    noncommon_lo_dbc_hz: float | None = None
    vibration: VibrationSpec = field(default_factory=VibrationSpec)

    def multiplication_factor(self, f_rf_hz: float) -> float:
        if self.defined_at_ref:
            return float(f_rf_hz) / float(self.f_ref_hz)
        return 1.0


@dataclass(frozen=True)
class MonostaticTarget:
    """Monostatic point scatterer specification."""

    name: str
    range_m: float
    radial_vel_mps: float
    rcs_dbsm: float
    role: Literal["bright", "multipath", "dim", "other"] = "other"

    @property
    def rcs_m2(self) -> float:
        return 10.0 ** (self.rcs_dbsm / 10.0)

    @property
    def delay_s(self) -> float:
        return 2.0 * self.range_m / C_LIGHT_MPS


@dataclass(frozen=True)
class MonostaticLFMConfig:
    """Calibrated monostatic pulsed LFM radar configuration."""

    f_rf_hz: float = 9.6e9
    prf_hz: float = 5_000.0
    pulse_width_s: float = 20.0e-6
    chirp_bw_hz: float = 10.0e6
    fs_hz: float = 20.0e6
    n_range: int = 2048
    m_pulses: int = 1024
    range_start_m: float = 15_000.0
    pt_w: float = 5_000.0
    g_tx_dbi: float = 34.0
    g_rx_dbi: float = 34.0
    nf_db: float = 3.5
    loss_sys_db: float = 4.0
    t_sys_k: float = T0_REF_K
    doppler_window: WindowName = "blackman_harris"
    range_window: WindowName = "blackman_harris"
    range_filter_mode: RangeFilterMode = "sinc2"

    @property
    def wavelength_m(self) -> float:
        return C_LIGHT_MPS / self.f_rf_hz

    @property
    def pri_s(self) -> float:
        return 1.0 / self.prf_hz

    @property
    def duty_factor(self) -> float:
        return self.prf_hz * self.pulse_width_s

    @property
    def cpi_s(self) -> float:
        return self.m_pulses / self.prf_hz

    @property
    def df_doppler_hz(self) -> float:
        return self.prf_hz / self.m_pulses

    @property
    def range_bin_m(self) -> float:
        return C_LIGHT_MPS / (2.0 * self.fs_hz)

    @property
    def range_axis_m(self) -> np.ndarray:
        return self.range_start_m + np.arange(self.n_range, dtype=np.float64) * self.range_bin_m

    @property
    def doppler_hz_axis(self) -> np.ndarray:
        return np.fft.fftshift(np.fft.fftfreq(self.m_pulses, d=self.pri_s))

    @property
    def ktb_n0_w_per_hz(self) -> float:
        nf_lin = 10.0 ** (self.nf_db / 10.0)
        return K_BOLTZMANN_J_K * self.t_sys_k * nf_lin

    def single_pulse_rx_power_w(self, range_m: float, rcs_m2: float) -> float:
        g_tx = 10.0 ** (self.g_tx_dbi / 10.0)
        g_rx = 10.0 ** (self.g_rx_dbi / 10.0)
        l_sys = 10.0 ** (self.loss_sys_db / 10.0)
        num = self.pt_w * g_tx * g_rx * (self.wavelength_m ** 2) * rcs_m2
        den = ((4.0 * math.pi) ** 3) * (range_m ** 4) * l_sys
        return float(num / den)


MASK_PRESETS: dict[str, PhaseNoiseMask] = {
    "uln_ocxo_100mhz": PhaseNoiseMask(
        name="uln_ocxo_100mhz",
        label="Ultra-Low-Noise OCXO (100 MHz ref)",
        offsets_hz=(1.0, 10.0, 100.0, 1_000.0, 10_000.0, 100_000.0, 1_000_000.0),
        l_dbc_hz=(-82.0, -112.0, -142.0, -162.0, -172.0, -176.0, -176.0),
        f_ref_hz=100.0e6,
        defined_at_ref=True,
        stalo_filter_bw_hz=1.0e6,
        stalo_filter_order=2,
    ),
    "tactical_synth_rf": PhaseNoiseMask(
        name="tactical_synth_rf",
        label="Tactical RF Synth (-95 dBc/Hz @ 10 kHz)",
        offsets_hz=(1.0, 10.0, 100.0, 1_000.0, 10_000.0, 100_000.0, 1_000_000.0),
        l_dbc_hz=(-25.0, -45.0, -68.0, -85.0, -95.0, -112.0, -128.0),
        f_ref_hz=100.0e6,
        defined_at_ref=False,
        stalo_filter_bw_hz=1.0e6,
        stalo_filter_order=2,
    ),
    "doerry_notional_100mhz": PhaseNoiseMask(
        name="doerry_notional_100mhz",
        label="Doerry Notional STALO (100 MHz ref)",
        offsets_hz=(1.0, 10.0, 100.0, 1_000.0, 10_000.0, 50_000.0, 1_000_000.0),
        l_dbc_hz=(-60.0, -80.0, -100.0, -120.0, -130.0, -140.0, -140.0),
        f_ref_hz=100.0e6,
        defined_at_ref=True,
        stalo_filter_bw_hz=1.0e6,
        stalo_filter_order=2,
    ),
    "doerry_vib_stressed": PhaseNoiseMask(
        name="doerry_vib_stressed",
        label="Doerry Vib-Stressed STALO (0.91 ppb/g)",
        offsets_hz=(1.0, 10.0, 100.0, 1_000.0, 10_000.0, 50_000.0, 1_000_000.0),
        l_dbc_hz=(-60.0, -80.0, -100.0, -120.0, -130.0, -140.0, -140.0),
        f_ref_hz=100.0e6,
        defined_at_ref=True,
        stalo_filter_bw_hz=1.0e6,
        stalo_filter_order=2,
        vibration=VibrationSpec(enabled=True, g_sensitivity_per_g=0.91e-9),
    ),
    "degraded_pll_rf": PhaseNoiseMask(
        name="degraded_pll_rf",
        label="Degraded PLL VCO (-78 dBc/Hz @ 10 kHz)",
        offsets_hz=(1.0, 10.0, 100.0, 1_000.0, 10_000.0, 100_000.0, 1_000_000.0),
        l_dbc_hz=(-12.0, -32.0, -52.0, -68.0, -78.0, -95.0, -112.0),
        f_ref_hz=100.0e6,
        defined_at_ref=False,
        stalo_filter_bw_hz=1.0e6,
        stalo_filter_order=2,
    ),
}

MASK_ORDER: tuple[str, ...] = (
    "uln_ocxo_100mhz",
    "tactical_synth_rf",
    "doerry_notional_100mhz",
    "doerry_vib_stressed",
    "degraded_pll_rf",
)


# =============================================================================
# Windows & Doerry SAND2018-3614 Folded Phase-Noise Engine
# =============================================================================
def make_window(n: int, name: WindowName) -> np.ndarray:
    """Return periodic (sym=False) float64 analysis window of length ``n``."""
    if n < 1:
        raise ValueError(f"Window length must be >= 1, got {n}")
    if n == 1 or name == "rect":
        return np.ones(n, dtype=np.float64)
    if name == "blackman_harris":
        return np.asarray(sp_windows.blackmanharris(n, sym=False), dtype=np.float64)
    if name == "taylor_70":
        return np.asarray(
            sp_windows.taylor(n, nbar=11, sll=70.0, norm=True, sym=False),
            dtype=np.float64,
        )
    if name == "blackman":
        return np.asarray(sp_windows.blackman(n, sym=False), dtype=np.float64)
    if name == "hann":
        return np.asarray(sp_windows.hann(n, sym=False), dtype=np.float64)
    raise ValueError(f"Unsupported window name: {name!r}")


def window_enbw_bins(win: np.ndarray) -> float:
    """Equivalent Noise Bandwidth (ENBW) of discrete window in FFT bins."""
    w = np.asarray(win, dtype=np.float64)
    s1 = float(np.sum(w))
    s2 = float(np.sum(w * w))
    if s1 == 0.0:
        raise ValueError("Window sum is zero; ENBW is undefined")
    return float(w.size * s2 / (s1 * s1))


def _piecewise_loglog_interp(
    abs_f: np.ndarray,
    knots_f: np.ndarray,
    knots_y: np.ndarray,
    *,
    clamp_below: bool,
    clamp_above: bool,
) -> np.ndarray:
    log_f_knots = np.log10(knots_f)
    log_y_knots = np.log10(knots_y)
    out = np.zeros_like(abs_f, dtype=np.float64)
    f_lo, f_hi = knots_f[0], knots_f[-1]
    in_band = (abs_f >= f_lo) & (abs_f <= f_hi)
    if np.any(in_band):
        out[in_band] = 10.0 ** np.interp(np.log10(abs_f[in_band]), log_f_knots, log_y_knots)
    if clamp_below:
        out = np.where(abs_f < f_lo, knots_y[0], out)
    if clamp_above:
        out = np.where(abs_f > f_hi, knots_y[-1], out)
    return out


def eval_vibration_psd_two_sided(
    freqs_hz: np.ndarray,
    mask: PhaseNoiseMask,
    f_rf_hz: float,
) -> np.ndarray:
    """Doerry SAND2018-3614 Sec. 2.10 (Eqs. 86 & 88) two-sided vibration phase-noise PSD."""
    f = np.asarray(freqs_hz, dtype=np.float64)
    vib = mask.vibration
    if not vib.enabled:
        return np.zeros_like(f, dtype=np.float64)
    knots_f = np.asarray(vib.freqs_hz, dtype=np.float64)
    knots_g = np.asarray(vib.accel_psd_g2_hz, dtype=np.float64)
    order = np.argsort(knots_f)
    knots_f, knots_g = knots_f[order], knots_g[order]
    abs_f = np.abs(f)
    g_vib = _piecewise_loglog_interp(abs_f, knots_f, knots_g, clamp_below=False, clamp_above=False)
    out = np.zeros_like(f, dtype=np.float64)
    active = (abs_f > 0.0) & (g_vib > 0.0)
    if not np.any(active):
        return out
    fa, ga = abs_f[active], g_vib[active]
    s_vib = vib.axes_multiplier * ((vib.g_sensitivity_per_g * float(f_rf_hz) / fa) ** 2) * (0.5 * ga)
    if vib.isolator_fn_hz is not None and vib.isolator_fn_hz > 0.0:
        u = fa / float(vib.isolator_fn_hz)
        num = 1.0 + (2.0 * vib.isolator_zeta * u) ** 2
        den = (1.0 - u * u) ** 2 + (2.0 * vib.isolator_zeta * u) ** 2
        s_vib = s_vib * (num / den)
    out[active] = s_vib
    return out


def eval_oscillator_psd_rf(
    freqs_hz: np.ndarray,
    mask: PhaseNoiseMask,
    f_rf_hz: float,
) -> np.ndarray:
    """Two-sided RF-referenced phase-noise PSD [rad^2/Hz] (IEEE Std 1139-1999)."""
    f = np.asarray(freqs_hz, dtype=np.float64)
    knots_f = np.asarray(mask.offsets_hz, dtype=np.float64)
    knots_dbc = np.asarray(mask.l_dbc_hz, dtype=np.float64)
    order = np.argsort(knots_f)
    knots_f = knots_f[order]
    knots_lin = 10.0 ** (knots_dbc[order] / 10.0)
    f_eff = np.maximum(np.abs(f), float(mask.f_min_hz))
    s_base = _piecewise_loglog_interp(f_eff, knots_f, knots_lin, clamp_below=True, clamp_above=True)
    mc = mask.multiplication_factor(f_rf_hz)
    s_rf = (mc * mc) * s_base
    if mask.vibration.enabled:
        s_rf = s_rf + eval_vibration_psd_two_sided(f, mask, f_rf_hz)
    return s_rf


def eval_stalo_filter_h2(freqs_hz: np.ndarray, bw_hz: float, order: int) -> np.ndarray:
    """Butterworth STALO output filter power response |H_c(f)|^2 (Doerry Sec. 2.8)."""
    f = np.asarray(freqs_hz, dtype=np.float64)
    if bw_hz <= 0.0 or order <= 0:
        return np.ones_like(f, dtype=np.float64)
    ratio = np.abs(f) / float(bw_hz)
    with np.errstate(over="ignore"):
        h2 = 1.0 / (1.0 + np.power(ratio, 2 * int(order)))
    return np.where(np.isfinite(h2), h2, 0.0)


def eval_range_matched_filter_w2(
    freqs_hz: np.ndarray,
    pulse_width_s: float,
    mode: RangeFilterMode = "sinc2",
) -> np.ndarray:
    """Range matched-filter frequency response |W_R(f)|^2 (Doerry Appendix A)."""
    f = np.asarray(freqs_hz, dtype=np.float64)
    t = float(pulse_width_s)
    if mode == "sinc2":
        return np.sinc(f * t) ** 2
    if mode == "rect":
        return (np.abs(f) <= (0.5 / t)).astype(np.float64)
    raise ValueError(f"Unsupported range filter mode: {mode!r}")


def _noncommon_psd_rf(mask: PhaseNoiseMask) -> float:
    s_nc = 0.0
    if mask.noncommon_tx_dbc_hz is not None:
        s_nc += 10.0 ** (float(mask.noncommon_tx_dbc_hz) / 10.0)
    if mask.noncommon_lo_dbc_hz is not None:
        s_nc += 10.0 ** (float(mask.noncommon_lo_dbc_hz) / 10.0)
    return float(s_nc)


def _choose_n_fold(
    cfg: MonostaticLFMConfig,
    mask: PhaseNoiseMask,
    max_n_fold: int = _DEFAULT_MAX_N_FOLD,
) -> int:
    d = max(cfg.duty_factor, 1e-6)
    if cfg.range_filter_mode == "rect":
        return max(1, int(math.ceil(0.5 / d)) + 1)
    n_by_duty = int(math.ceil(2.5 / d))
    n_by_bw = (
        int(math.ceil(2.5 * float(mask.stalo_filter_bw_hz) / cfg.prf_hz))
        if mask.stalo_filter_bw_hz > 0.0
        else 0
    )
    return max(16, min(max(n_by_duty, n_by_bw), max_n_fold))


def compute_folded_video_psd(
    freqs_hz: np.ndarray,
    delay_s: float,
    cfg: MonostaticLFMConfig,
    mask: PhaseNoiseMask,
    arm: ArmMode = "correlated_monostatic",
    include_dc: bool = False,
) -> np.ndarray:
    """Exact PRF-zone-folded two-sided video phase-noise PSD [rad^2/Hz] (Doerry Eq. 51/73)."""
    f_in = np.asarray(freqs_hz, dtype=np.float64)
    if arm == "thermal_only":
        return np.zeros_like(f_in, dtype=np.float64)
    if arm not in ("correlated_monostatic", "small_angle_linearized", "uncorrelated_lo"):
        raise ValueError(f"Unsupported arm mode: {arm!r}")

    f_flat = f_in.ravel()
    acc = np.zeros_like(f_flat, dtype=np.float64)
    n_fold = _choose_n_fold(cfg, mask)
    s_nc = _noncommon_psd_rf(mask)
    prf = float(cfg.prf_hz)
    tau = float(delay_s)
    correlated = arm in ("correlated_monostatic", "small_angle_linearized")

    zones = np.arange(-n_fold, n_fold + 1, dtype=np.float64)
    for i0 in range(0, zones.size, 64):
        z_chunk = zones[i0 : i0 + 64]
        fn = f_flat[None, :] + (z_chunk[:, None] * prf)
        w2 = eval_range_matched_filter_w2(fn, cfg.pulse_width_s, cfg.range_filter_mode)
        h2 = eval_stalo_filter_h2(fn, mask.stalo_filter_bw_hz, mask.stalo_filter_order)
        s_rf = eval_oscillator_psd_rf(fn, mask, cfg.f_rf_hz)
        if correlated:
            s_zone = (4.0 * (np.sin(np.pi * fn * tau) ** 2)) * s_rf + s_nc
        else:
            s_zone = 2.0 * s_rf + s_nc
        acc += np.sum(w2 * h2 * s_zone, axis=0)

    out = acc.reshape(f_in.shape)
    if not include_dc:
        out = np.where(f_in == 0.0, 0.0, out)
    return out


def synthesize_folded_phase_noise(
    m_pulses: int,
    prf_hz: float,
    delay_s: float,
    cfg: MonostaticLFMConfig,
    mask: PhaseNoiseMask,
    rng: np.random.Generator,
    arm: ArmMode = "correlated_monostatic",
) -> np.ndarray:
    """Synthesize real float64 slow-time phase noise ``delta_phi`` of shape ``(m_pulses,)``."""
    if arm == "thermal_only" or m_pulses <= 1:
        return np.zeros(m_pulses, dtype=np.float64)
    if arm not in ("correlated_monostatic", "small_angle_linearized", "uncorrelated_lo"):
        raise ValueError(f"Unsupported arm mode: {arm!r}")

    prf = float(prf_hz)
    df_d = prf / float(m_pulses)
    tau = float(delay_s)
    n_fold = _choose_n_fold(cfg, mask)
    s_nc = _noncommon_psd_rf(mask)
    correlated = arm in ("correlated_monostatic", "small_angle_linearized")
    inv_sqrt2 = 1.0 / math.sqrt(2.0)

    freqs = np.fft.fftfreq(m_pulses, d=1.0 / prf)
    n_pos = (m_pulses - 1) // 2
    pos_idx = np.arange(1, n_pos + 1, dtype=np.intp)
    f_pos = freqs[pos_idx]

    spec = np.zeros(m_pulses, dtype=np.complex128)
    zones = np.arange(-n_fold, n_fold + 1, dtype=np.float64)

    pos_acc = np.zeros(pos_idx.size, dtype=np.complex128)
    for i0 in range(0, zones.size, 64):
        z_chunk = zones[i0 : i0 + 64]
        fn = f_pos[None, :] + (z_chunk[:, None] * prf)
        w2 = eval_range_matched_filter_w2(fn, cfg.pulse_width_s, cfg.range_filter_mode)
        h2 = eval_stalo_filter_h2(fn, mask.stalo_filter_bw_hz, mask.stalo_filter_order)
        filt_amp = np.sqrt(w2 * h2)
        s_rf = eval_oscillator_psd_rf(fn, mask, cfg.f_rf_hz)
        amp_rf = filt_amp * np.sqrt(s_rf * df_d)

        if correlated:
            z_osc = (rng.standard_normal(fn.shape) + 1j * rng.standard_normal(fn.shape)) * inv_sqrt2
            delay_factor = 1.0 - np.exp(-1j * 2.0 * np.pi * fn * tau)
            pos_acc += np.sum(amp_rf * delay_factor * z_osc, axis=0)
        else:
            z_rx = (rng.standard_normal(fn.shape) + 1j * rng.standard_normal(fn.shape)) * inv_sqrt2
            z_tx = (rng.standard_normal(fn.shape) + 1j * rng.standard_normal(fn.shape)) * inv_sqrt2
            pos_acc += np.sum(amp_rf * (z_rx - z_tx), axis=0)

        if s_nc > 0.0:
            z_nc = (rng.standard_normal(fn.shape) + 1j * rng.standard_normal(fn.shape)) * inv_sqrt2
            pos_acc += np.sum(filt_amp * math.sqrt(s_nc * df_d) * z_nc, axis=0)

    spec[pos_idx] = pos_acc * float(m_pulses)
    spec[m_pulses - pos_idx] = np.conj(spec[pos_idx])

    if m_pulses % 2 == 0:
        nyq_idx = m_pulses // 2
        f_nyq = 0.5 * prf
        n_pos_zones = np.arange(0, n_fold, dtype=np.float64)
        nyq_acc = 0.0
        for i0 in range(0, n_pos_zones.size, 64):
            z_chunk = n_pos_zones[i0 : i0 + 64]
            fn = f_nyq + z_chunk * prf
            w2 = eval_range_matched_filter_w2(fn, cfg.pulse_width_s, cfg.range_filter_mode)
            h2 = eval_stalo_filter_h2(fn, mask.stalo_filter_bw_hz, mask.stalo_filter_order)
            filt_amp = np.sqrt(w2 * h2)
            s_rf = eval_oscillator_psd_rf(fn, mask, cfg.f_rf_hz)
            amp_rf = filt_amp * np.sqrt(s_rf * df_d)
            if correlated:
                z_osc = (rng.standard_normal(fn.shape) + 1j * rng.standard_normal(fn.shape)) * inv_sqrt2
                c = amp_rf * (1.0 - np.exp(-1j * 2.0 * np.pi * fn * tau)) * z_osc
            else:
                z_rx = (rng.standard_normal(fn.shape) + 1j * rng.standard_normal(fn.shape)) * inv_sqrt2
                z_tx = (rng.standard_normal(fn.shape) + 1j * rng.standard_normal(fn.shape)) * inv_sqrt2
                c = amp_rf * (z_rx - z_tx)
            if s_nc > 0.0:
                z_nc = (rng.standard_normal(fn.shape) + 1j * rng.standard_normal(fn.shape)) * inv_sqrt2
                c = c + filt_amp * math.sqrt(s_nc * df_d) * z_nc
            nyq_acc += float(np.sum(2.0 * np.real(c)))
        spec[nyq_idx] = complex(nyq_acc * float(m_pulses), 0.0)

    spec[0] = 0.0 + 0.0j
    return np.fft.ifft(spec).real.astype(np.float64, copy=False)


# =============================================================================
# 1. Fresnel-Whitened LFM Range-Compression & Symmetric Q1.15 Quantization
# =============================================================================
@dataclass(frozen=True)
class FresnelLFMFilter:
    """Unit-energy LFM chirp spectrum and matched / Fresnel-whitened range filter."""

    s_tx_fft: np.ndarray
    h_mf: np.ndarray
    n_pulse: int
    g_rw: float
    enbw_range_bins: float
    l_rw_db: float
    n_range: int
    fs_hz: float
    pulse_width_s: float
    chirp_bw_hz: float
    range_window: WindowName
    whitened: bool


@dataclass(frozen=True)
class Q15QuantizationResult:
    """Result of bit-exact symmetric signed Q1.15 quantization."""

    q_i: np.ndarray
    q_q: np.ndarray
    z_recon: np.ndarray
    full_scale_abs: float
    clip_count: int
    clip_complex_samples: int
    total_real_samples: int
    clip_frac: float
    sqnr_db: float


@dataclass(frozen=True)
class RangeCompressionComparison:
    """Float64 vs Q1.15 range compression diagnostics."""

    n_range: int
    n_pulse: int
    backoff_db: float
    peak_bin: int
    y_float: np.ndarray
    y_q15_adc_weights: np.ndarray
    y_q15_r2sdf: np.ndarray
    # Float64 PSF metrics
    psl_float_dbc: float
    far_out_sl_float_dbc: float
    paired_echo_float_dbc: float
    # Q1.15 ADC + ROM-weight metrics (full-precision FFT/IFFT)
    psl_q15_adc_weights_dbc: float
    far_out_sl_q15_adc_weights_dbc: float
    sqnr_adc_weights_db: float
    # Bit-exact Q1.15 R2SDF end-to-end metrics (forward R2SDF + Q1.15 mult + inverse R2SDF)
    psl_q15_dbc: float
    far_out_sl_q15_dbc: float
    paired_echo_q15_dbc: float
    quant_floor_dbfs: float
    quant_floor_dbc: float
    rmse_float_vs_q15: float
    rel_rmse_dbc: float
    sqnr_q15_db: float
    adc_clip_count: int
    weight_clip_count: int
    echo_sqnr_db: float
    weight_sqnr_db: float
    block_shift_x: int


def build_fresnel_whitened_lfm_filter(
    n_range: int,
    fs_hz: float,
    pulse_width_s: float,
    chirp_bw_hz: float,
    range_window: WindowName = "blackman_harris",
    whitened: bool = True,
) -> FresnelLFMFilter:
    """Build unit-energy LFM chirp spectrum ``S_tx`` and range compression filter ``H_mf``.

    When ``whitened=True`` (default), applies Fresnel whitening ``W_freq / max(|S_tx|^2, eps)``
    to cancel rectangular-pulse LFM passband amplitude ripple and eliminate the ~-40 dB
    paired echoes at +/- n_pulse/2 bins. Set ``whitened=False`` for the naive unwhitened
    spectral-window baseline.
    """
    n_r = int(n_range)
    fs = float(fs_hz)
    bw = float(chirp_bw_hz)
    n_pulse = max(1, min(n_r // 2, int(round(float(pulse_width_s) * fs))))

    t_p = (np.arange(n_pulse, dtype=np.float64) - 0.5 * (n_pulse - 1)) / fs
    chirp_rate = bw / (float(n_pulse) / fs)
    s_p = np.exp(1j * np.pi * chirp_rate * (t_p * t_p))
    s_p /= float(np.linalg.norm(s_p))

    s_tx = np.zeros(n_r, dtype=np.complex128)
    s_tx[:n_pulse] = s_p
    s_tx_fft = np.fft.fft(s_tx)

    if range_window == "rect":
        h_raw = np.conj(s_tx_fft)
        enbw_range_bins = 1.0
    else:
        freqs_r = np.fft.fftfreq(n_r, d=1.0 / fs)
        pass_idx = np.flatnonzero(np.abs(freqs_r) <= 0.5 * bw)
        if pass_idx.size < 2:
            h_raw = np.conj(s_tx_fft)
            enbw_range_bins = 1.0
        else:
            sorted_idx = pass_idx[np.argsort(freqs_r[pass_idx])]
            w_pb = make_window(sorted_idx.size, range_window)
            w_freq = np.zeros(n_r, dtype=np.float64)
            w_freq[sorted_idx] = w_pb
            enbw_range_bins = window_enbw_bins(w_pb)
            if whitened:
                s2 = (s_tx_fft.real * s_tx_fft.real) + (s_tx_fft.imag * s_tx_fft.imag)
                s2_floor = 1e-6 * float(np.max(s2))
                h_raw = np.conj(s_tx_fft) * w_freq / np.maximum(s2, s2_floor)
            else:
                h_raw = np.conj(s_tx_fft) * w_freq

    h_norm = float(np.sqrt(np.sum(np.abs(h_raw) ** 2) / float(n_r)))
    if h_norm == 0.0:
        raise ValueError("Matched filter norm is zero; check range_window and chirp_bw_hz")
    h_mf = h_raw / h_norm
    g_rw = float(np.abs(np.fft.ifft(s_tx_fft * h_mf)[0]))
    l_rw_db = float(-20.0 * math.log10(max(g_rw, _FLOOR_EPS)))

    return FresnelLFMFilter(
        s_tx_fft=s_tx_fft,
        h_mf=h_mf,
        n_pulse=n_pulse,
        g_rw=g_rw,
        enbw_range_bins=enbw_range_bins,
        l_rw_db=l_rw_db,
        n_range=n_r,
        fs_hz=fs,
        pulse_width_s=float(pulse_width_s),
        chirp_bw_hz=bw,
        range_window=range_window,
        whitened=bool(whitened),
    )


def quantize_complex_q15(z: np.ndarray, full_scale_abs: float) -> Q15QuantizationResult:
    """Bit-exact symmetric signed Q1.15 quantization.

    Computes ``round(clip(x / full_scale_abs, -1, 32767/32768) * 32768) -> int16``
    on both real and imaginary parts, returning int16 I/Q, saturation clip count,
    reconstructed float64 array, and SQNR (dB).
    """
    z_arr = np.asarray(z, dtype=np.complex128)
    fs = max(float(full_scale_abs), _FLOOR_EPS)
    max_norm = 32767.0 / 32768.0

    re_norm = z_arr.real / fs
    im_norm = z_arr.imag / fs
    clip_re = (re_norm < -1.0) | (re_norm > max_norm)
    clip_im = (im_norm < -1.0) | (im_norm > max_norm)
    clip_count = int(np.sum(clip_re) + np.sum(clip_im))
    clip_complex = int(np.sum(clip_re | clip_im))
    total_real = int(2 * z_arr.size)

    q_i = np.clip(
        np.rint(np.clip(re_norm, -1.0, max_norm) * 32768.0).astype(np.int64),
        -32768,
        32767,
    ).astype(np.int16)
    q_q = np.clip(
        np.rint(np.clip(im_norm, -1.0, max_norm) * 32768.0).astype(np.int64),
        -32768,
        32767,
    ).astype(np.int16)

    z_recon = (q_i.astype(np.float64) + 1j * q_q.astype(np.float64)) * (fs / 32768.0)
    sqnr = compute_sqnr_db(z_arr, z_recon)
    return Q15QuantizationResult(
        q_i=q_i,
        q_q=q_q,
        z_recon=z_recon,
        full_scale_abs=fs,
        clip_count=clip_count,
        clip_complex_samples=clip_complex,
        total_real_samples=total_real,
        clip_frac=float(clip_count / max(total_real, 1)),
        sqnr_db=float(sqnr),
    )


def r2sdf_fft_fixed_1d_any(
    iq_i: np.ndarray,
    iq_q: np.ndarray,
    win_en: bool = False,
    guard_w: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Run ``r2sdf_fft_fixed_1d`` directly for ``N <= 1024`` and extend identically to ``N == 2048``.

    For ``N <= 1024`` (including both ``SILICON_GRID`` M=64 and ``CANONICAL_GRID`` M=1024),
    this delegates directly to ``model.radar_dsp_fixed.r2sdf_fft_fixed_1d`` (0-LSB RTL twin).
    For ``N == 2048`` (canonical range compression), executes the exact same DIF radix-2
    architecture with ``guard_w=2``, Gauss 3-DSP Q1.15 twiddle multiply, and per-stage ``>>1``.
    """
    n_fft = int(iq_i.shape[-1])
    if n_fft <= 1024:
        return r2sdf_fft_fixed_1d(iq_i, iq_q, win_en=win_en, guard_w=guard_w)
    if (n_fft & (n_fft - 1)) != 0:
        raise ValueError(f"N_FFT ({n_fft}) must be a power of 2")

    xi = np.asarray(iq_i, dtype=np.int64)
    xq = np.asarray(iq_q, dtype=np.int64)
    log2_n = int(round(math.log2(n_fft)))
    int_w = 16 + guard_w
    int_max = (1 << (int_w - 1)) - 1
    int_min = -(1 << (int_w - 1))

    if win_en:
        n_idx = np.arange(n_fft, dtype=np.float64)
        hann_w = np.rint(32767.0 * 0.5 * (1.0 - np.cos(2.0 * np.pi * n_idx / float(n_fft)))).astype(np.int64)
        xi = (xi * hann_w + 16384) >> 15
        xq = (xq * hann_w + 16384) >> 15

    bi = xi << guard_w
    bq = xq << guard_w
    for s in range(log2_n):
        d = n_fft >> (s + 1)
        shape_orig = bi.shape
        bi_v = bi.reshape(*shape_orig[:-1], -1, 2, d)
        bq_v = bq.reshape(*shape_orig[:-1], -1, 2, d)
        a_i, b_i = bi_v[..., 0, :], bi_v[..., 1, :]
        a_q, b_q = bq_v[..., 0, :], bq_v[..., 1, :]

        sum_i = np.clip((a_i + b_i + 1) >> 1, int_min, int_max)
        sum_q = np.clip((a_q + b_q + 1) >> 1, int_min, int_max)
        diff_i = np.clip((a_i - b_i + 1) >> 1, int_min, int_max)
        diff_q = np.clip((a_q - b_q + 1) >> 1, int_min, int_max)

        if s == log2_n - 1:
            tw_i_out, tw_q_out = diff_i, diff_q
        elif s == log2_n - 2:
            tw_i_out = np.empty_like(diff_i)
            tw_q_out = np.empty_like(diff_q)
            tw_i_out[..., 0] = diff_i[..., 0]
            tw_q_out[..., 0] = diff_q[..., 0]
            tw_i_out[..., 1] = diff_q[..., 1]
            tw_q_out[..., 1] = np.clip(-diff_i[..., 1], int_min, int_max)
        else:
            k_sub = np.arange(d, dtype=np.float64)
            ang = 2.0 * np.pi * k_sub * float(1 << s) / float(n_fft)
            tw_r = np.rint(32767.0 * np.cos(ang)).astype(np.int64)
            tw_i = np.rint(-32767.0 * np.sin(ang)).astype(np.int64)
            p1 = (diff_i + diff_q) * tw_r
            p2 = diff_q * (tw_r + tw_i)
            p3 = diff_i * (tw_i - tw_r)
            tw_i_out = (p1 - p2 + 16384) >> 15
            tw_q_out = (p1 + p3 + 16384) >> 15

        bi = np.stack([sum_i, tw_i_out], axis=-2).reshape(shape_orig)
        bq = np.stack([sum_q, tw_q_out], axis=-2).reshape(shape_orig)

    idx = np.arange(n_fft, dtype=np.int64)
    rev = np.zeros_like(idx)
    for b in range(log2_n):
        rev = (rev << 1) | ((idx >> b) & 1)
    bi_ord = np.take(bi, rev, axis=-1)
    bq_ord = np.take(bq, rev, axis=-1)

    if guard_w > 0:
        half = 1 << (guard_w - 1)
        out_i = np.clip((bi_ord + half) >> guard_w, -32768, 32767).astype(np.int16)
        out_q = np.clip((bq_ord + half) >> guard_w, -32768, 32767).astype(np.int16)
    else:
        out_i = np.clip(bi_ord, -32768, 32767).astype(np.int16)
        out_q = np.clip(bq_ord, -32768, 32767).astype(np.int16)
    return out_i, out_q


def _estimate_pulse_len_from_s_tx(s_tx_fft: np.ndarray) -> int:
    s_time = np.abs(np.fft.ifft(s_tx_fft))
    peak = float(np.max(s_time))
    if peak <= 0.0:
        return max(1, s_tx_fft.size // 4)
    return int(np.sum(s_time > 0.1 * peak))


def range_compress_float_vs_q15(
    echo_iq: np.ndarray | None,
    s_tx_fft: np.ndarray,
    h_mf: np.ndarray,
    backoff_db: float = 6.0,
) -> RangeCompressionComparison:
    """Compare Float64 range compression against Q1.15 ADC + Q1.15 weights + R2SDF.

    If ``echo_iq`` is ``None``, synthesizes a centered unit-energy LFM echo from
    ``s_tx_fft`` shifted to ``n_range // 2`` with non-trivial carrier phase (0.41 rad).
    Measures PSL, far-out sidelobe level, paired-echo level at ``+/- n_pulse/2``,
    quantization floor (dBFS & dBc), and Float64-vs-Q1.15 RMSE / SQNR.
    """
    n_range = int(h_mf.size)
    n_pulse = _estimate_pulse_len_from_s_tx(s_tx_fft)

    if echo_iq is None:
        k_r = np.fft.fftfreq(n_range) * float(n_range)
        delay_bin = float(n_range // 2)
        echo = np.fft.ifft(s_tx_fft * np.exp(-1j * 2.0 * np.pi * k_r * delay_bin / float(n_range)))
        echo = echo * np.exp(1j * 0.41)
    else:
        echo = np.asarray(echo_iq, dtype=np.complex128).ravel()
        if echo.size != n_range:
            raise ValueError(f"echo_iq length {echo.size} != h_mf length {n_range}")

    # 1. Float64 reference compression
    y_float = np.fft.ifft(np.fft.fft(echo) * h_mf)
    peak_bin = int(np.argmax(np.abs(y_float)))
    peak_float = float(np.abs(y_float[peak_bin]))

    # Circular distance from mainlobe peak
    idx = np.arange(n_range, dtype=np.int64)
    dist = np.minimum(np.abs(idx - peak_bin), n_range - np.abs(idx - peak_bin))
    sl_mask = dist >= 10
    far_mask = dist >= 25
    echo_half = max(12, n_pulse // 2)
    paired_mask = np.abs(dist - echo_half) <= 15

    psl_float_dbc = float(20.0 * math.log10(max(float(np.max(np.abs(y_float[sl_mask]))) / max(peak_float, _FLOOR_EPS), 1e-12)))
    far_float_dbc = float(20.0 * math.log10(max(float(np.max(np.abs(y_float[far_mask]))) / max(peak_float, _FLOOR_EPS), 1e-12)))
    paired_float_dbc = float(20.0 * math.log10(max(float(np.max(np.abs(y_float[paired_mask]))) / max(peak_float, _FLOOR_EPS), 1e-12)))

    # 2. Symmetric signed Q1.15 quantization of ADC echo and matched-filter ROM weights
    peak_echo_ri = max(float(np.max(np.abs(echo.real))), float(np.max(np.abs(echo.imag))), _FLOOR_EPS)
    fs_in = peak_echo_ri * (10.0 ** (float(backoff_db) / 20.0))
    q_echo = quantize_complex_q15(echo, fs_in)

    peak_h_ri = max(float(np.max(np.abs(h_mf.real))), float(np.max(np.abs(h_mf.imag))), _FLOOR_EPS)
    fs_h = peak_h_ri * (32768.0 / 32767.0)
    q_h = quantize_complex_q15(h_mf, fs_h)

    # 3. ADC + ROM-weight Q1.15 path (full-precision FFT/IFFT)
    y_q15_aw = np.fft.ifft(np.fft.fft(q_echo.z_recon) * q_h.z_recon)
    peak_aw = max(float(np.abs(y_q15_aw[peak_bin])), _FLOOR_EPS)
    psl_aw_dbc = float(20.0 * math.log10(max(float(np.max(np.abs(y_q15_aw[sl_mask]))) / peak_aw, 1e-12)))
    far_aw_dbc = float(20.0 * math.log10(max(float(np.max(np.abs(y_q15_aw[far_mask]))) / peak_aw, 1e-12)))
    sqnr_aw_db = compute_sqnr_db(y_float, y_q15_aw)

    # 4. Bit-exact ZUBoard 1CG Q1.15 R2SDF end-to-end pulse compressor
    #    Forward R2SDF FFT -> block-floating alignment -> Q1.15 H_mf multiply -> Inverse R2SDF FFT
    xi, xq = r2sdf_fft_fixed_1d_any(q_echo.q_i, q_echo.q_q, win_en=False, guard_w=2)
    max_x = max(int(np.max(np.abs(xi))), int(np.max(np.abs(xq))), 1)
    block_shift_x = max(0, int(math.floor(math.log2(16384.0 / float(max_x)))))
    xi_s = np.clip(xi.astype(np.int64) << block_shift_x, -32768, 32767)
    xq_s = np.clip(xq.astype(np.int64) << block_shift_x, -32768, 32767)

    hi = q_h.q_i.astype(np.int64)
    hq = q_h.q_q.astype(np.int64)
    pi = np.clip(((xi_s * hi - xq_s * hq) + 16384) >> 15, -32768, 32767).astype(np.int16)
    pq = np.clip(((xi_s * hq + xq_s * hi) + 16384) >> 15, -32768, 32767).astype(np.int16)

    # Conjugate-trick IFFT using exact forward R2SDF engine (divides by N automatically)
    pq_conj = np.clip(-pq.astype(np.int64), -32768, 32767).astype(np.int16)
    yi, yq_neg = r2sdf_fft_fixed_1d_any(pi, pq_conj, win_en=False, guard_w=2)
    yq = np.clip(-yq_neg.astype(np.int64), -32768, 32767).astype(np.int16)

    scale_out = (fs_in / 32768.0) * fs_h * (float(n_range) / float(1 << block_shift_x))
    y_q15_r2sdf = (yi.astype(np.float64) + 1j * yq.astype(np.float64)) * scale_out

    peak_q15 = max(float(np.abs(y_q15_r2sdf[peak_bin])), _FLOOR_EPS)
    psl_q15_dbc = float(20.0 * math.log10(max(float(np.max(np.abs(y_q15_r2sdf[sl_mask]))) / peak_q15, 1e-12)))
    far_q15_dbc = float(20.0 * math.log10(max(float(np.max(np.abs(y_q15_r2sdf[far_mask]))) / peak_q15, 1e-12)))
    paired_q15_dbc = float(20.0 * math.log10(max(float(np.max(np.abs(y_q15_r2sdf[paired_mask]))) / peak_q15, 1e-12)))

    err = y_q15_r2sdf - y_float
    rmse = float(np.sqrt(np.mean(np.abs(err) ** 2)))
    rel_rmse_dbc = float(20.0 * math.log10(max(rmse / max(peak_float, _FLOOR_EPS), 1e-12)))
    # Quantization floor in dBFS relative to Q1.15 output full scale (32768 * scale_out)
    fs_out_equiv = 32768.0 * scale_out
    quant_floor_dbfs = float(20.0 * math.log10(max(rmse / max(fs_out_equiv, _FLOOR_EPS), 1e-12)))
    sqnr_q15 = compute_sqnr_db(y_float, y_q15_r2sdf)

    return RangeCompressionComparison(
        n_range=n_range,
        n_pulse=n_pulse,
        backoff_db=float(backoff_db),
        peak_bin=peak_bin,
        y_float=y_float,
        y_q15_adc_weights=y_q15_aw,
        y_q15_r2sdf=y_q15_r2sdf,
        psl_float_dbc=psl_float_dbc,
        far_out_sl_float_dbc=far_float_dbc,
        paired_echo_float_dbc=paired_float_dbc,
        psl_q15_adc_weights_dbc=psl_aw_dbc,
        far_out_sl_q15_adc_weights_dbc=far_aw_dbc,
        sqnr_adc_weights_db=float(sqnr_aw_db),
        psl_q15_dbc=psl_q15_dbc,
        far_out_sl_q15_dbc=far_q15_dbc,
        paired_echo_q15_dbc=paired_q15_dbc,
        quant_floor_dbfs=quant_floor_dbfs,
        quant_floor_dbc=rel_rmse_dbc,
        rmse_float_vs_q15=rmse,
        rel_rmse_dbc=rel_rmse_dbc,
        sqnr_q15_db=float(sqnr_q15),
        adc_clip_count=q_echo.clip_count,
        weight_clip_count=q_h.clip_count,
        echo_sqnr_db=q_echo.sqnr_db,
        weight_sqnr_db=q_h.sqnr_db,
        block_shift_x=block_shift_x,
    )


# =============================================================================
# 2. Float64 2D CA-CFAR Mirror & Head-to-Head Float64 vs ZUBoard 1CG Q1.15 RDM
# =============================================================================
def ca_cfar_2d_float(
    rdm_power: np.ndarray,
    alpha: float,
    g_r: int = 1,
    g_d: int = 1,
    t_r: int = 3,
    t_d: int = 2,
    nms_en: bool = True,
) -> list[dict[str, Any]]:
    """Float64 2D CA-CFAR + 3x3 NMS matching ``ca_cfar_2d_int`` geometry identically."""
    pow_arr = np.asarray(rdm_power, dtype=np.float64)
    n_range, m_pulses = pow_arr.shape
    h_r = g_r + t_r
    h_d = g_d + t_d
    win_r = 2 * h_r + 1
    win_d = 2 * h_d + 1
    n_ref = win_r * win_d - (2 * g_r + 1) * (2 * g_d + 1)

    pad_d = np.pad(pow_arr, ((0, 0), (h_d, h_d)), mode="wrap")
    cs = np.zeros((n_range + 1, m_pulses + 2 * h_d + 1), dtype=np.float64)
    cs[1:, 1:] = np.cumsum(np.cumsum(pad_d, axis=0), axis=1)

    r_idx = np.arange(h_r, n_range - h_r)
    d_idx = np.arange(m_pulses) + h_d

    def box_sum(hr: int, hd: int) -> np.ndarray:
        r0 = r_idx[:, None] - hr
        r1 = r_idx[:, None] + hr + 1
        d0 = d_idx[None, :] - hd
        d1 = d_idx[None, :] + hd + 1
        return cs[r1, d1] - cs[r0, d1] - cs[r1, d0] + cs[r0, d0]

    sum_train = box_sum(h_r, h_d) - box_sum(g_r, g_d)
    noise_est_grid = sum_train / float(n_ref)
    cut = pow_arr[h_r : n_range - h_r, :]
    cfar_hit = cut > (noise_est_grid * float(alpha))

    if nms_en:
        p_prev_d = np.roll(pow_arr, 1, axis=1)
        p_next_d = np.roll(pow_arr, -1, axis=1)
        rs = slice(h_r, n_range - h_r)
        rm = slice(h_r - 1, n_range - h_r - 1)
        rp = slice(h_r + 1, n_range - h_r + 1)
        is_max = (
            (cut > p_prev_d[rm, :])
            & (cut > pow_arr[rm, :])
            & (cut > p_next_d[rm, :])
            & (cut > p_prev_d[rs, :])
            & (cut >= p_next_d[rs, :])
            & (cut >= p_prev_d[rp, :])
            & (cut >= pow_arr[rp, :])
            & (cut >= p_next_d[rp, :])
        )
        mask = cfar_hit & is_max
    else:
        mask = cfar_hit

    dets: list[dict[str, Any]] = []
    hit_rows, hit_cols = np.nonzero(mask)
    for rr, dd in zip(hit_rows.tolist(), hit_cols.tolist()):
        r_abs = rr + h_r
        dets.append(
            {
                "range_bin": r_abs,
                "doppler_bin": dd,
                "cut_power": float(pow_arr[r_abs, dd]),
                "noise_est": float(noise_est_grid[rr, dd]),
            }
        )
    return dets


def make_default_grid_config(
    grid_profile: GridProfile,
    doppler_window: WindowName = "blackman_harris",
) -> MonostaticLFMConfig:
    """Build calibrated X-band pulsed LFM config adapted to ``SILICON_GRID`` or ``CANONICAL_GRID``."""
    n_r = int(grid_profile.n_range)
    m_p = int(grid_profile.m_pulses)
    # Keep n_pulse <= n_range // 2 (5 us -> 100 samples for N=256; 20 us -> 400 samples for N=2048)
    pw_s = 20.0e-6 if n_r >= 1024 else 5.0e-6
    return MonostaticLFMConfig(
        f_rf_hz=9.6e9,
        prf_hz=5_000.0,
        pulse_width_s=pw_s,
        chirp_bw_hz=10.0e6,
        fs_hz=20.0e6,
        n_range=n_r,
        m_pulses=m_p,
        range_start_m=15_000.0,
        pt_w=5_000.0,
        g_tx_dbi=34.0,
        g_rx_dbi=34.0,
        nf_db=3.5,
        loss_sys_db=4.0,
        doppler_window=doppler_window,
        range_window="blackman_harris",
        range_filter_mode="sinc2",
    )


def make_default_scenario_targets(cfg: MonostaticLFMConfig) -> tuple[MonostaticTarget, ...]:
    """Create canonical co-range bright-clutter + dim-mover stress scenario.

    Places:
      - ``bright_clutter`` at mid-range (row ``n_range // 2``), v = 0.0 m/s, RCS = 50 dBsm.
      - ``clutter_multipath`` on the same range cell at v = 0.8 m/s (inside guard cell),
        RCS = 42 dBsm, producing a realistic ~2.2 dB envelope crest factor so 0 dB AGC backoff
        clips realistically while >= 3 dB backoff runs clip-free.
      - ``dim_target`` on the same range cell at v = 24.4 m/s (fd ~ 1562 Hz), RCS = -6 dBsm
        (M=64) or -14 dBsm (M=1024), sitting cleanly above thermal noise (~23-26 dB SINR)
        yet vulnerable to elevated LO phase-noise skirts and Q1.15 quantization limits.
    """
    r_mid = float(cfg.range_start_m + (cfg.n_range // 2) * cfg.range_bin_m)
    dim_rcs = -14.0 if cfg.m_pulses >= 512 else -6.0
    return (
        MonostaticTarget(
            name="bright_clutter",
            range_m=r_mid,
            radial_vel_mps=0.0,
            rcs_dbsm=50.0,
            role="bright",
        ),
        MonostaticTarget(
            name="clutter_multipath",
            range_m=r_mid,
            radial_vel_mps=0.8,
            rcs_dbsm=42.0,
            role="multipath",
        ),
        MonostaticTarget(
            name="dim_target",
            range_m=r_mid,
            radial_vel_mps=24.4,
            rcs_dbsm=dim_rcs,
            role="dim",
        ),
    )


@dataclass
class FloatVsQ15RDMResult:
    """Head-to-head Float64 Golden vs ZUBoard 1CG Bit-Exact Q1.15 R2SDF + CA-CFAR result."""

    grid_name: str
    n_range: int
    m_pulses: int
    mask_name: str
    mask_label: str
    arm: ArmMode
    agc_backoff_db: float
    use_fresnel_whitening: bool
    doppler_window: WindowName
    seed: int
    # Noise floor & phase-noise metrics (all calibrated in dB rel. thermal or dBc)
    thermal_floor_w: float
    bright_row_idx: int
    bright_row_floor_f64_db_rel_th: float
    bright_row_floor_q15_db_rel_th: float
    bright_row_q15_err_floor_db_rel_th: float
    bright_row_floor_f64_dbc: float
    bright_row_floor_q15_dbc: float
    off_row_floor_f64_db_rel_th: float
    off_row_floor_q15_db_rel_th: float
    off_row_underflow_zero_frac: float
    lsb_floor_rel_thermal_db: float
    q15_floor_delta_db: float
    pn_above_q15_floor_db: float
    # Target SNR & dim-target SINR
    bright_peak_snr_f64_db: float
    bright_peak_snr_q15_db: float
    peak_snr_delta_db: float
    dim_sinr_f64_db: float
    dim_sinr_q15_db: float
    dim_sinr_delta_db: float
    # 2D CA-CFAR parity (Float64 vs bit-exact ca_cfar_2d_int)
    cfar_alpha: float
    cfar_alpha_q8: int
    cfar_f64_total: int
    cfar_q15_total: int
    cfar_f64_bright_detected: bool
    cfar_q15_bright_detected: bool
    cfar_f64_dim_detected: bool
    cfar_q15_dim_detected: bool
    cfar_f64_false_alarms: int
    cfar_q15_false_alarms: int
    cfar_target_parity: bool
    # Quantization & Parseval diagnostics
    clip_count: int
    clip_frac: float
    iq_sqnr_db: float
    rdm_sqnr_db: float
    parseval_rel_err: float
    phase_rms_mrad: float
    # Hardware budget summary
    hardware_budget: dict[str, Any]
    # Optional full maps & cuts for plotting
    rdm_f64_snr_db: np.ndarray | None = None
    rdm_q15_snr_db: np.ndarray | None = None
    rdm_residual_db: np.ndarray | None = None
    range_axis_m: np.ndarray | None = None
    doppler_hz_axis: np.ndarray | None = None
    bright_cut_f64_db: np.ndarray | None = None
    bright_cut_q15_db: np.ndarray | None = None
    cfar_f64_dets: list[dict[str, Any]] | None = None
    cfar_q15_dets: list[dict[str, int]] | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        """Return JSON-serializable scalar metrics dictionary."""
        return {
            "grid_name": self.grid_name,
            "n_range": self.n_range,
            "m_pulses": self.m_pulses,
            "mask_name": self.mask_name,
            "mask_label": self.mask_label,
            "arm": self.arm,
            "agc_backoff_db": self.agc_backoff_db,
            "use_fresnel_whitening": self.use_fresnel_whitening,
            "doppler_window": self.doppler_window,
            "seed": self.seed,
            "bright_row_idx": self.bright_row_idx,
            "bright_row_floor_f64_db_rel_th": self.bright_row_floor_f64_db_rel_th,
            "bright_row_floor_q15_db_rel_th": self.bright_row_floor_q15_db_rel_th,
            "bright_row_q15_err_floor_db_rel_th": self.bright_row_q15_err_floor_db_rel_th,
            "bright_row_floor_f64_dbc": self.bright_row_floor_f64_dbc,
            "bright_row_floor_q15_dbc": self.bright_row_floor_q15_dbc,
            "off_row_floor_f64_db_rel_th": self.off_row_floor_f64_db_rel_th,
            "off_row_floor_q15_db_rel_th": self.off_row_floor_q15_db_rel_th,
            "off_row_underflow_zero_frac": self.off_row_underflow_zero_frac,
            "lsb_floor_rel_thermal_db": self.lsb_floor_rel_thermal_db,
            "q15_floor_delta_db": self.q15_floor_delta_db,
            "pn_above_q15_floor_db": self.pn_above_q15_floor_db,
            "bright_peak_snr_f64_db": self.bright_peak_snr_f64_db,
            "bright_peak_snr_q15_db": self.bright_peak_snr_q15_db,
            "peak_snr_delta_db": self.peak_snr_delta_db,
            "dim_sinr_f64_db": self.dim_sinr_f64_db,
            "dim_sinr_q15_db": self.dim_sinr_q15_db,
            "dim_sinr_delta_db": self.dim_sinr_delta_db,
            "cfar_alpha": self.cfar_alpha,
            "cfar_alpha_q8": self.cfar_alpha_q8,
            "cfar_f64_total": self.cfar_f64_total,
            "cfar_q15_total": self.cfar_q15_total,
            "cfar_f64_bright_detected": self.cfar_f64_bright_detected,
            "cfar_q15_bright_detected": self.cfar_q15_bright_detected,
            "cfar_f64_dim_detected": self.cfar_f64_dim_detected,
            "cfar_q15_dim_detected": self.cfar_q15_dim_detected,
            "cfar_f64_false_alarms": self.cfar_f64_false_alarms,
            "cfar_q15_false_alarms": self.cfar_q15_false_alarms,
            "cfar_target_parity": self.cfar_target_parity,
            "clip_count": self.clip_count,
            "clip_frac": self.clip_frac,
            "iq_sqnr_db": self.iq_sqnr_db,
            "rdm_sqnr_db": self.rdm_sqnr_db,
            "parseval_rel_err": self.parseval_rel_err,
            "phase_rms_mrad": self.phase_rms_mrad,
        }


def _match_cfar_detections(
    dets: Sequence[dict[str, Any]],
    bright_rc: tuple[int, int],
    dim_rc: tuple[int, int] | None,
    m_pulses: int,
    tol_r: int = 2,
    tol_d: int = 2,
) -> tuple[bool, bool, int]:
    """Match unshifted CFAR detections against bright and dim target coordinates."""
    bright_hit = False
    dim_hit = False
    fa = 0
    for d in dets:
        rb = int(d["range_bin"])
        db = int(d["doppler_bin"])
        dr_b = abs(rb - bright_rc[0])
        dd_b = min(abs(db - bright_rc[1]), m_pulses - abs(db - bright_rc[1]))
        if dr_b <= tol_r and dd_b <= tol_d:
            bright_hit = True
            continue
        if dim_rc is not None:
            dr_d = abs(rb - dim_rc[0])
            dd_d = min(abs(db - dim_rc[1]), m_pulses - abs(db - dim_rc[1]))
            if dr_d <= tol_r and dd_d <= tol_d:
                dim_hit = True
                continue
        fa += 1
    return bright_hit, dim_hit, fa


def run_float64_vs_zub1cg_q15_rdm(
    grid_profile: GridProfile = SILICON_GRID,
    targets: Sequence[MonostaticTarget] | None = None,
    mask_name: str = "doerry_notional_100mhz",
    arm: ArmMode = "correlated_monostatic",
    agc_backoff_db: float = 6.0,
    seed: int = 0,
    use_fresnel_whitening: bool = True,
    doppler_window: WindowName = "blackman_harris",
    cfar_alpha: float = 12.0,
    return_maps: bool = False,
) -> FloatVsQ15RDMResult:
    """Run Float64 Golden vs ZUBoard 1CG Bit-Exact Q1.15 R2SDF + CA-CFAR on one CPI.

    Path A (Float64 Golden):
      Fresnel-whitened (or unwhitened) LFM range compression + nonlinear ``exp(j*delta_phi)``
      Doerry folded LO phase noise + receiver thermal noise -> unit-energy slow-time window +
      ``np.fft.fft`` Doppler FFT + calibrated float64 2D CA-CFAR.

    Path B (ZUBoard 1CG Bit-Exact Q1.15 PL Golden):
      Symmetric signed Q1.15 quantization at ``agc_backoff_db`` below bright-row RMS envelope ->
      exact Q1.15 slow-time windowing -> bit-exact ``r2sdf_fft_fixed_1d`` (0-LSB twin of
      ``sv_fft_radix2.sv``) along slow-time -> exact integer ``I^2 + Q^2`` -> bit-exact integer
      ``ca_cfar_2d_int`` (0-LSB twin of ``sv_ca_cfar_2d.sv``).
    """
    if mask_name not in MASK_PRESETS:
        raise KeyError(f"Unknown mask_name {mask_name!r}; valid: {sorted(MASK_PRESETS)}")
    mask = MASK_PRESETS[mask_name]
    cfg = make_default_grid_config(grid_profile, doppler_window=doppler_window)
    tgts = tuple(targets) if targets is not None else make_default_scenario_targets(cfg)

    n_range = cfg.n_range
    m_pulses = cfg.m_pulses
    fs = cfg.fs_hz
    t_pulse = cfg.pulse_width_s
    thermal_floor_w = float(cfg.ktb_n0_w_per_hz / t_pulse)
    scale_to_w_sqrt = 1.0 / math.sqrt(fs * t_pulse)

    # Deterministic paired seeds (stream 0 = thermal noise, shared across all arms/masks)
    ss = np.random.SeedSequence(int(seed))
    child_seeds = ss.spawn(1 + len(tgts))
    rng_thermal = np.random.default_rng(child_seeds[0])

    lfm = build_fresnel_whitened_lfm_filter(
        n_range=n_range,
        fs_hz=fs,
        pulse_width_s=t_pulse,
        chirp_bw_hz=cfg.chirp_bw_hz,
        range_window=cfg.range_window,
        whitened=use_fresnel_whitening,
    )

    k_r = np.fft.fftfreq(n_range) * float(n_range)
    slow_t = np.arange(m_pulses, dtype=np.float64) * cfg.pri_s
    iq_compressed = np.zeros((n_range, m_pulses), dtype=np.complex128)
    use_pn = arm != "thermal_only"
    pn_arm: ArmMode = "correlated_monostatic" if arm == "small_angle_linearized" else arm

    bright_tgt = next((t for t in tgts if t.role == "bright"), tgts[0])
    dim_tgt = next((t for t in tgts if t.role == "dim"), None)
    bright_phase_rms_rad = 0.0

    for idx, tgt in enumerate(tgts):
        p_r_w = cfg.single_pulse_rx_power_w(tgt.range_m, tgt.rcs_m2)
        amp_w_sqrt = math.sqrt(p_r_w)
        delay_bins = (tgt.range_m - cfg.range_start_m) / cfg.range_bin_m
        shift = np.exp(-1j * 2.0 * np.pi * k_r * delay_bins / float(n_range))
        range_profile = np.fft.ifft(lfm.s_tx_fft * shift * lfm.h_mf) * amp_w_sqrt

        f_d = 2.0 * tgt.radial_vel_mps / cfg.wavelength_m
        carrier = np.exp(1j * 2.0 * np.pi * f_d * slow_t)

        if use_pn:
            rng_tgt = np.random.default_rng(child_seeds[1 + idx])
            delta_phi = synthesize_folded_phase_noise(
                m_pulses=m_pulses,
                prf_hz=cfg.prf_hz,
                delay_s=tgt.delay_s,
                cfg=cfg,
                mask=mask,
                rng=rng_tgt,
                arm=pn_arm,
            )
            if tgt is bright_tgt:
                bright_phase_rms_rad = float(np.sqrt(np.mean(delta_phi * delta_phi)))
            pn_mod = (1.0 + 1j * delta_phi) if arm == "small_angle_linearized" else np.exp(1j * delta_phi)
        else:
            pn_mod = np.ones(m_pulses, dtype=np.complex128)

        iq_compressed += range_profile[:, None] * (carrier * pn_mod)[None, :]

    # Receiver AWGN filtered through the exact same LFM range matched filter
    sigma_in_per_ri = math.sqrt(0.5 * cfg.ktb_n0_w_per_hz * fs)
    n_in = (
        rng_thermal.standard_normal((n_range, m_pulses))
        + 1j * rng_thermal.standard_normal((n_range, m_pulses))
    ) * sigma_in_per_ri
    n_rc = np.fft.ifft(np.fft.fft(n_in, axis=0) * lfm.h_mf[:, None], axis=0)
    iq_compressed += n_rc * scale_to_w_sqrt

    # -------------------------------------------------------------------------
    # Path A: Float64 Golden (unit-energy slow-time window + np.fft.fft + CA-CFAR)
    # -------------------------------------------------------------------------
    w_d_raw = make_window(m_pulses, doppler_window)
    w_d_norm2 = float(np.sum(w_d_raw * w_d_raw))
    w_d = w_d_raw / math.sqrt(w_d_norm2)
    iq_win = iq_compressed * w_d[None, :]
    rdm_f64_unshifted = np.fft.fft(iq_win, axis=1)
    rdm_f64_power_unshifted = (
        rdm_f64_unshifted.real * rdm_f64_unshifted.real
        + rdm_f64_unshifted.imag * rdm_f64_unshifted.imag
    )
    energy_t = float(np.sum(iq_win.real * iq_win.real + iq_win.imag * iq_win.imag))
    energy_f = float(np.sum(rdm_f64_power_unshifted) / float(m_pulses))
    parseval_rel_err = float(abs(energy_f - energy_t) / max(energy_t, _FLOOR_EPS))

    rdm_f64_power_w = np.fft.fftshift(rdm_f64_power_unshifted, axes=1)
    dets_f64 = ca_cfar_2d_float(rdm_f64_power_unshifted, alpha=cfar_alpha)

    # -------------------------------------------------------------------------
    # Path B: ZUBoard 1CG Bit-Exact Q1.15 PL Golden (r2sdf_fft_fixed_1d + ca_cfar_2d_int)
    # -------------------------------------------------------------------------
    bright_row_idx = int(round((bright_tgt.range_m - cfg.range_start_m) / cfg.range_bin_m))
    bright_row_idx = max(0, min(n_range - 1, bright_row_idx))

    # Realistic RF/IF AGC reference: RMS amplitude of the strongest range cell
    rms_ref = float(np.sqrt(np.mean(np.abs(iq_compressed[bright_row_idx, :]) ** 2)))
    full_scale_abs = max(rms_ref, _FLOOR_EPS) * (10.0 ** (float(agc_backoff_db) / 20.0))
    q_iq = quantize_complex_q15(iq_compressed, full_scale_abs)

    if doppler_window == "hann":
        # Invoke sv_fft_radix2.sv's built-in periodic Hann window ROM directly
        dfft_i, dfft_q = r2sdf_fft_fixed_1d(q_iq.q_i, q_iq.q_q, win_en=True, guard_w=2)
    else:
        # Exact Q1.15 pre-FFT window multiplier (matching sv_fft_radix2.sv rounding)
        w_q15 = np.rint(w_d_raw * 32767.0).astype(np.int64)
        wi = ((q_iq.q_i.astype(np.int64) * w_q15[None, :] + 16384) >> 15).astype(np.int16)
        wq = ((q_iq.q_q.astype(np.int64) * w_q15[None, :] + 16384) >> 15).astype(np.int16)
        dfft_i, dfft_q = r2sdf_fft_fixed_1d(wi, wq, win_en=False, guard_w=2)

    p_int_unshifted = dfft_i.astype(np.int64) ** 2 + dfft_q.astype(np.int64) ** 2
    alpha_q8 = int(round(float(cfar_alpha) * 256.0))
    dets_q15 = ca_cfar_2d_int(p_int_unshifted, alpha_q8=alpha_q8)

    # Calibrated conversion from Q1.15 R2SDF integer output back to Watts matching Float64 Parseval:
    # r2sdf scales by 1/M; Float64 uses unit-energy w_d = w_raw / sqrt(sum(w_raw^2)).
    amp_scale_w_sqrt = (full_scale_abs / 32768.0) * (float(m_pulses) / math.sqrt(w_d_norm2))
    pow_scale_w = amp_scale_w_sqrt * amp_scale_w_sqrt

    rdm_q15_complex_unshifted = (
        dfft_i.astype(np.float64) + 1j * dfft_q.astype(np.float64)
    ) * amp_scale_w_sqrt
    rdm_sqnr_db = compute_sqnr_db(rdm_f64_unshifted, rdm_q15_complex_unshifted)

    rdm_q15_power_w = np.fft.fftshift(p_int_unshifted.astype(np.float64) * pow_scale_w, axes=1)
    rdm_err_power_w = np.fft.fftshift(
        np.abs(rdm_q15_complex_unshifted - rdm_f64_unshifted) ** 2,
        axes=1,
    )

    # -------------------------------------------------------------------------
    # Exact Quantitative Comparisons
    # -------------------------------------------------------------------------
    d_hz = cfg.doppler_hz_axis
    f_d_bright = 2.0 * bright_tgt.radial_vel_mps / cfg.wavelength_m
    k_b_shift = int(np.argmin(np.abs(d_hz - f_d_bright)))
    k_b_unshift = int(round((f_d_bright / cfg.df_doppler_hz) % m_pulses)) % m_pulses

    far_mask = np.abs(d_hz - f_d_bright) > 500.0
    dim_rc_unshift: tuple[int, int] | None = None
    k_d_shift: int | None = None
    if dim_tgt is not None:
        f_d_dim = 2.0 * dim_tgt.radial_vel_mps / cfg.wavelength_m
        k_d_shift = int(np.argmin(np.abs(d_hz - f_d_dim)))
        r_d_idx = max(0, min(n_range - 1, int(round((dim_tgt.range_m - cfg.range_start_m) / cfg.range_bin_m))))
        k_d_unshift = int(round((f_d_dim / cfg.df_doppler_hz) % m_pulses)) % m_pulses
        dim_rc_unshift = (r_d_idx, k_d_unshift)
        far_mask = far_mask & (np.abs(d_hz - f_d_dim) > 450.0)

    # Off-row region far from bright scatterer (at least 40 bins away)
    off_row_idx = (bright_row_idx + max(40, n_range // 4)) % n_range
    off_slice = slice(max(0, off_row_idx - 8), min(n_range, off_row_idx + 9))

    # Mean power on bright row far-out Doppler bins (handles sparse integer zeros honestly;
    # floored at 0.25 LSB^2 = (0.5 LSB)^2 quantization dead-zone if every cell is 0)
    lsb_floor_w = 1.0 * pow_scale_w
    deadzone_floor_w = 0.25 * pow_scale_w

    br_f64_mean_w = float(np.mean(rdm_f64_power_w[bright_row_idx, far_mask]))
    br_q15_mean_raw_w = float(np.mean(rdm_q15_power_w[bright_row_idx, far_mask]))
    br_q15_eff_w = max(br_q15_mean_raw_w, deadzone_floor_w)
    br_err_mean_w = float(np.mean(rdm_err_power_w[bright_row_idx, far_mask]))

    off_f64_mean_w = float(np.mean(rdm_f64_power_w[off_slice, :]))
    off_q15_mean_raw_w = float(np.mean(rdm_q15_power_w[off_slice, :]))
    off_q15_eff_w = max(off_q15_mean_raw_w, deadzone_floor_w)
    off_zero_frac = float(np.mean(p_int_unshifted[off_slice, :] == 0))

    bright_pk_f64_w = float(rdm_f64_power_w[bright_row_idx, k_b_shift])
    bright_pk_q15_w = max(float(rdm_q15_power_w[bright_row_idx, k_b_shift]), deadzone_floor_w)

    bright_row_f64_db = float(10.0 * math.log10(max(br_f64_mean_w, _FLOOR_EPS) / thermal_floor_w))
    bright_row_q15_db = float(10.0 * math.log10(br_q15_eff_w / thermal_floor_w))
    bright_row_err_db = float(10.0 * math.log10(max(br_err_mean_w, _FLOOR_EPS) / thermal_floor_w))
    bright_row_f64_dbc = float(10.0 * math.log10(max(br_f64_mean_w, _FLOOR_EPS) / max(bright_pk_f64_w, _FLOOR_EPS)))
    bright_row_q15_dbc = float(10.0 * math.log10(br_q15_eff_w / bright_pk_q15_w))

    off_row_f64_db = float(10.0 * math.log10(max(off_f64_mean_w, _FLOOR_EPS) / thermal_floor_w))
    off_row_q15_db = float(10.0 * math.log10(off_q15_eff_w / thermal_floor_w))
    lsb_floor_rel_th_db = float(10.0 * math.log10(lsb_floor_w / thermal_floor_w))

    # Effective Q1.15 total floor elevation on the bright row (including quantization error / 0.5-LSB floor)
    q15_total_floor_w = max(br_q15_mean_raw_w, lsb_floor_w / 3.0)
    q15_floor_delta_db = float(10.0 * math.log10(q15_total_floor_w / max(br_f64_mean_w, _FLOOR_EPS)))
    # How far the LO phase-noise skirt punches above the Q1.15 quantization floor (1/3 LSB^2 or off-row floor)
    q15_quant_ref_w = max(off_q15_eff_w, lsb_floor_w / 3.0)
    pn_above_q15_floor_db = float(10.0 * math.log10(max(br_f64_mean_w, _FLOOR_EPS) / q15_quant_ref_w))

    bright_pk_snr_f64_db = float(10.0 * math.log10(max(bright_pk_f64_w, _FLOOR_EPS) / thermal_floor_w))
    bright_pk_snr_q15_db = float(10.0 * math.log10(bright_pk_q15_w / thermal_floor_w))
    peak_snr_delta_db = bright_pk_snr_q15_db - bright_pk_snr_f64_db

    if dim_tgt is not None and k_d_shift is not None and dim_rc_unshift is not None:
        r_d = dim_rc_unshift[0]
        dim_pk_f64_w = float(rdm_f64_power_w[r_d, k_d_shift])
        dim_pk_q15_w = max(float(rdm_q15_power_w[r_d, k_d_shift]), deadzone_floor_w)
        dim_sinr_f64_db = float(10.0 * math.log10(max(dim_pk_f64_w, _FLOOR_EPS) / max(br_f64_mean_w, _FLOOR_EPS)))
        dim_sinr_q15_db = float(10.0 * math.log10(dim_pk_q15_w / q15_total_floor_w))
        dim_sinr_delta_db = dim_sinr_q15_db - dim_sinr_f64_db
    else:
        dim_sinr_f64_db = 0.0
        dim_sinr_q15_db = 0.0
        dim_sinr_delta_db = 0.0

    b_f64, d_f64, fa_f64 = _match_cfar_detections(
        dets_f64, (bright_row_idx, k_b_unshift), dim_rc_unshift, m_pulses
    )
    b_q15, d_q15, fa_q15 = _match_cfar_detections(
        dets_q15, (bright_row_idx, k_b_unshift), dim_rc_unshift, m_pulses
    )
    target_parity = (b_f64 == b_q15) and (d_f64 == d_q15)

    hw_budget = grid_resource_budget(n_range, m_pulses)
    hw_budget["xczu1cg_dsp48e2_capacity"] = XCZU1CG_DSP48E2_COUNT
    hw_budget["xczu1cg_verified_signoff"] = XCZU1CG_VERIFIED_PL_SIGNOFF

    rdm_f64_snr_db = None
    rdm_q15_snr_db = None
    rdm_residual_db = None
    bright_cut_f64_db = None
    bright_cut_q15_db = None
    if return_maps:
        rdm_f64_snr_db = 10.0 * np.log10(np.maximum(rdm_f64_power_w, _FLOOR_EPS) / thermal_floor_w)
        rdm_q15_snr_db = 10.0 * np.log10(np.maximum(rdm_q15_power_w, deadzone_floor_w) / thermal_floor_w)
        rdm_residual_db = 10.0 * np.log10(np.maximum(rdm_err_power_w, _FLOOR_EPS) / thermal_floor_w)
        bright_cut_f64_db = rdm_f64_snr_db[bright_row_idx, :].copy()
        bright_cut_q15_db = rdm_q15_snr_db[bright_row_idx, :].copy()

    return FloatVsQ15RDMResult(
        grid_name=grid_profile.name,
        n_range=n_range,
        m_pulses=m_pulses,
        mask_name=mask_name,
        mask_label=mask.label,
        arm=arm,
        agc_backoff_db=float(agc_backoff_db),
        use_fresnel_whitening=bool(use_fresnel_whitening),
        doppler_window=doppler_window,
        seed=int(seed),
        thermal_floor_w=thermal_floor_w,
        bright_row_idx=bright_row_idx,
        bright_row_floor_f64_db_rel_th=bright_row_f64_db,
        bright_row_floor_q15_db_rel_th=bright_row_q15_db,
        bright_row_q15_err_floor_db_rel_th=bright_row_err_db,
        bright_row_floor_f64_dbc=bright_row_f64_dbc,
        bright_row_floor_q15_dbc=bright_row_q15_dbc,
        off_row_floor_f64_db_rel_th=off_row_f64_db,
        off_row_floor_q15_db_rel_th=off_row_q15_db,
        off_row_underflow_zero_frac=off_zero_frac,
        lsb_floor_rel_thermal_db=lsb_floor_rel_th_db,
        q15_floor_delta_db=q15_floor_delta_db,
        pn_above_q15_floor_db=pn_above_q15_floor_db,
        bright_peak_snr_f64_db=bright_pk_snr_f64_db,
        bright_peak_snr_q15_db=bright_pk_snr_q15_db,
        peak_snr_delta_db=peak_snr_delta_db,
        dim_sinr_f64_db=dim_sinr_f64_db,
        dim_sinr_q15_db=dim_sinr_q15_db,
        dim_sinr_delta_db=dim_sinr_delta_db,
        cfar_alpha=float(cfar_alpha),
        cfar_alpha_q8=alpha_q8,
        cfar_f64_total=len(dets_f64),
        cfar_q15_total=len(dets_q15),
        cfar_f64_bright_detected=b_f64,
        cfar_q15_bright_detected=b_q15,
        cfar_f64_dim_detected=d_f64,
        cfar_q15_dim_detected=d_q15,
        cfar_f64_false_alarms=fa_f64,
        cfar_q15_false_alarms=fa_q15,
        cfar_target_parity=target_parity,
        clip_count=q_iq.clip_count,
        clip_frac=q_iq.clip_frac,
        iq_sqnr_db=q_iq.sqnr_db,
        rdm_sqnr_db=rdm_sqnr_db,
        parseval_rel_err=parseval_rel_err,
        phase_rms_mrad=bright_phase_rms_rad * 1e3,
        hardware_budget=hw_budget,
        rdm_f64_snr_db=rdm_f64_snr_db,
        rdm_q15_snr_db=rdm_q15_snr_db,
        rdm_residual_db=rdm_residual_db,
        range_axis_m=cfg.range_axis_m if return_maps else None,
        doppler_hz_axis=cfg.doppler_hz_axis if return_maps else None,
        bright_cut_f64_db=bright_cut_f64_db,
        bright_cut_q15_db=bright_cut_q15_db,
        cfar_f64_dets=dets_f64 if return_maps else None,
        cfar_q15_dets=dets_q15 if return_maps else None,
    )


__all__ = [
    "ArmMode",
    "CANONICAL_GRID",
    "FresnelLFMFilter",
    "FloatVsQ15RDMResult",
    "MASK_ORDER",
    "MASK_PRESETS",
    "MonostaticLFMConfig",
    "MonostaticTarget",
    "PhaseNoiseMask",
    "Q15QuantizationResult",
    "RangeCompressionComparison",
    "SILICON_GRID",
    "VibrationSpec",
    "XCZU1CG_VERIFIED_PL_SIGNOFF",
    "build_fresnel_whitened_lfm_filter",
    "ca_cfar_2d_float",
    "compute_folded_video_psd",
    "eval_oscillator_psd_rf",
    "eval_range_matched_filter_w2",
    "eval_stalo_filter_h2",
    "eval_vibration_psd_two_sided",
    "make_default_grid_config",
    "make_default_scenario_targets",
    "make_window",
    "quantize_complex_q15",
    "r2sdf_fft_fixed_1d_any",
    "range_compress_float_vs_q15",
    "run_float64_vs_zub1cg_q15_rdm",
    "synthesize_folded_phase_noise",
    "window_enbw_bins",
]
