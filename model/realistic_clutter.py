"""Realistic Monostatic Tower & Tripod Ku-Band Radar Clutter Engine (Phases 1-4).

Synthesizes first-principles L1 baseband I/Q frames for a monostatic pulsed
2x2-tile Ku-band phased-array radar (16.5 GHz, PRF 20-40 kHz, 10 us TX blanking)
anchored to real terrain-radar DEM/LOS profiles (`model/clutter_sites.py`).

Composable Physics Phases:
  - Phase 1 (MVP 1 — Monostatic Geometry, DEM & LO Phase Noise):
      * 10 us TX blind zone (R_blind = 1.50 km; active RX starts at 1.574 km)
        with bottom/top eclipsing & DDC roll-off bands (-15 dB).
      * Real DEM terrain elevation, 4/3-Earth LOS masking, grazing angle psi(r),
        2x2-tile two-way elevation gain, and discrete high-RCS reflectors.
      * Doerry SAND2018-3614 Fig. 10 / Fig. 12 (Eqs. 51, 73, 84) + Sec. 2.10 (Eqs. 86, 88)
        LO phase noise (-92 dBc/Hz @ 10 kHz default) with explicit STALO clock filter H_c(f),
        PRF-zone folding across matched-filter bandwidth 1/tau_tx, exact 4*sin^2(pi*tau*f)
        range correlation, optional non-common TX/LO paths, and g-sensitivity vibration PSD.
      * Symmetric center-stripe AM/PM modulation copies (+/- 2.8 kHz).
  - Phase 2 (Intrinsic Clutter Motion & Mast Sway):
      * Billingsley empirical exponential Doppler tails for wind-blown foliage
        on land sites; Morchin/Gaussian wave spread + Bragg shift on ocean site.
      * Coherent tripod/rooftop mast wind sway phase wobble across clutter wall.
  - Phase 3 (Heavy-Tailed Spatial Texture & CFAR Suite):
      * Compound-Gaussian K-distribution Gamma texture (site-specific shape nu:
        0.9 spiky sea, 1.6 urban, 3.2 airfield) stressing Gaussian CA-CFAR.
      * 2D OS-CFAR (75th-percentile order statistic) & 2D GO-CFAR (greatest-of
        4 quadrants) with 3x3 NMS for direct A/B comparison against PL CA-CFAR.
  - Phase 4 (Non-Stationary & Range-Folded Confusers):
      * 2nd-trip range-folded clutter from real DEM terrain beyond R_ua (5.0-7.45 km
        folding back into 1.574-2.45 km).
      * Moving road vehicles / coastal vessel outside the +/-8 m/s MTI notch.
      * Wind-turbine rotating blade-tip wide-Doppler flash signature.
      * Range-extended diffuse rain/weather cell shifted by radial wind (-15 m/s).
  - Front-End Mitigation (Ready for Live ZUBoard 1CG AXI-DMA MM2S):
      * RF/IF STC+AGC dynamic-range scaling (prevents Q1.15 / R2SDF clipping).
      * Pre-FFT 3-pulse binomial MTI canceller (y[m] = (x[m] - 2x[m-1] + x[m-2])/4).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Sequence

import numpy as np

from model.clutter_sites import R_EFF_M, SiteDemProfile, load_site_profile

C_MPS = 299_792_458.0
K_BOLTZMANN = 1.380649e-23


def make_slow_time_window(m: int, window_name: str = "taylor") -> np.ndarray:
    """Return length-M slow-time Doppler window.

    Supported primary windows:
      - 'taylor': Taylor window with SLL = -35 dB and nbar = 6 (default)
      - 'blackman_harris': 4-term super-strong Blackman-Harris (-92 dB sidelobes)
      - 'rect': Rectangular / uniform window (-13 dB sidelobes)
    Legacy aliases ('hann', 'hamming', 'blackman') remain supported for older scripts.
    """
    w = str(window_name).lower().strip()
    if w == "taylor":
        from scipy.signal.windows import taylor

        return taylor(int(m), nbar=6, sll=35.0, norm=False).astype(np.float64)
    if w in ("blackman_harris", "blackman-harris", "bh4"):
        from scipy.signal.windows import blackmanharris

        return blackmanharris(int(m), sym=True).astype(np.float64)
    if w in ("rect", "rectangular", "boxcar", "none"):
        return np.ones(int(m), dtype=np.float64)
    if w == "hann":
        return np.hanning(int(m)).astype(np.float64)
    if w == "hamming":
        return np.hamming(int(m)).astype(np.float64)
    if w == "blackman":
        return np.blackman(int(m)).astype(np.float64)
    from scipy.signal.windows import taylor

    return taylor(int(m), nbar=6, sll=35.0, norm=False).astype(np.float64)


@dataclass
class LinkBudgetConfig:
    """Overwriteable monostatic radar range-equation link budget parameters."""

    pt_w: float = 6_000.0  # Peak TX power (W) -> 37.8 dBW
    g_tx_dbi: float = 34.5  # TX antenna gain (dBi)
    g_rx_dbi: float = 34.5  # RX antenna gain (dBi)
    nf_db: float = 3.5  # Receiver noise figure (dB)
    loss_sys_db: float = 4.5  # RF/waveguide/beamshape/straddle system loss (dB)
    atm_loss_db_per_km: float = 0.016  # Two-way clear-air atmospheric attenuation (dB/km)
    t_sys_k: float = 290.0  # Standard reference noise temperature (K)


LINK_BUDGET_PRESETS: dict[str, dict[str, Any]] = {
    "long_range_180km": {
        "label": "Long-Range Surveillance (10 dBsm @ 180 km)",
        "pt_w": 6_000.0,
        "g_tx_dbi": 34.5,
        "g_rx_dbi": 34.5,
        "nf_db": 3.5,
        "loss_sys_db": 4.5,
        "atm_loss_db_per_km": 0.016,
        "t_sys_k": 290.0,
    },
    "tactical_80km": {
        "label": "Medium-Range Tactical AESA (~80 km)",
        "pt_w": 1_000.0,
        "g_tx_dbi": 32.0,
        "g_rx_dbi": 32.0,
        "nf_db": 4.0,
        "loss_sys_db": 5.0,
        "atm_loss_db_per_km": 0.020,
        "t_sys_k": 290.0,
    },
    "bench_tripod_15km": {
        "label": "Compact 2x2-Tile Bench Tripod (~15 km)",
        "pt_w": 25.0,
        "g_tx_dbi": 22.0,
        "g_rx_dbi": 22.0,
        "nf_db": 4.5,
        "loss_sys_db": 5.5,
        "atm_loss_db_per_km": 0.020,
        "t_sys_k": 290.0,
    },
}


def compute_link_budget_delta_db(
    lb: LinkBudgetConfig,
    fc_hz: float = 16.5e9,
    m_pulses: int = 2048,
    window_name: str = "taylor",
) -> float:
    """Link-budget CNR/SNR delta (dB) relative to the calibrated long_range_180km reference.

    Reference: Pt=6000 W, G_tx=34.5 dBi, G_rx=34.5 dBi, NF=3.5 dB, L_sys=4.5 dB,
    T_sys=290 K, fc=16.5 GHz, M=2048 Taylor(SLL=-35, nbar=6).
    """
    ref = LINK_BUDGET_PRESETS["long_range_180km"]
    lam_cur = C_MPS / max(float(fc_hz), 1e8)
    lam_ref = C_MPS / 16.5e9
    win_cur = make_slow_time_window(int(m_pulses), window_name)
    m_eff_cur = float((np.sum(win_cur) ** 2) / max(float(np.sum(win_cur ** 2)), 1e-12))
    win_ref = make_slow_time_window(2048, "taylor")
    m_eff_ref = float((np.sum(win_ref) ** 2) / max(float(np.sum(win_ref ** 2)), 1e-12))
    return float(
        10.0 * math.log10(max(float(lb.pt_w), 1e-3) / float(ref["pt_w"]))
        + (float(lb.g_tx_dbi) - float(ref["g_tx_dbi"]))
        + (float(lb.g_rx_dbi) - float(ref["g_rx_dbi"]))
        - (float(lb.nf_db) - float(ref["nf_db"]))
        - (float(lb.loss_sys_db) - float(ref["loss_sys_db"]))
        - 10.0 * math.log10(max(float(lb.t_sys_k), 50.0) / float(ref["t_sys_k"]))
        + 20.0 * math.log10(lam_cur / lam_ref)
        + 10.0 * math.log10(max(m_eff_cur, 1.0) / max(m_eff_ref, 1.0))
    )


def compute_target_snr_db(
    range_m: float,
    rcs_dbsm: float,
    cfg: "MonostaticRadarConfig",
    lb: LinkBudgetConfig,
    window_name: str = "taylor",
    rain_atten_db_per_km: float = 0.0,
) -> float:
    """Compute post-pulse-compression, post-Doppler-FFT integrated target SNR (dB).

    Uses the standard coherent pulse-Doppler radar range equation:
        SNR = (Pt * Gt * Gr * lam^2 * sigma * tau_tx * M_eff) /
              ((4*pi)^3 * R^4 * k_B * T0 * F * L_sys * L_atm(R))
    where M_eff = (sum(w)^2) / sum(w^2) captures the exact slow-time window processing loss.
    """
    r_m = max(float(range_m), 100.0)
    win = make_slow_time_window(cfg.m_pulses, window_name)
    m_eff = float((np.sum(win) ** 2) / max(float(np.sum(win ** 2)), 1e-12))

    pt_dbw = 10.0 * math.log10(max(float(lb.pt_w), 1e-3))
    lam_db = 20.0 * math.log10(cfg.wavelength_m)
    t_int_db = 10.0 * math.log10(max(cfg.tau_tx_us * 1e-6, 1e-9) * m_eff)
    four_pi3_db = 30.0 * math.log10(4.0 * math.pi)
    r4_db = 40.0 * math.log10(r_m)
    kt0_db = 10.0 * math.log10(K_BOLTZMANN * max(float(lb.t_sys_k), 50.0))
    atm_db = (float(lb.atm_loss_db_per_km) + float(rain_atten_db_per_km)) * (r_m / 1000.0)
    return float(
        pt_dbw
        + float(lb.g_tx_dbi)
        + float(lb.g_rx_dbi)
        + lam_db
        + float(rcs_dbsm)
        + t_int_db
        - four_pi3_db
        - r4_db
        - kt0_db
        - float(lb.nf_db)
        - float(lb.loss_sys_db)
        - atm_db
    )


def compute_max_range_km(
    rcs_dbsm: float,
    snr_req_db: float,
    cfg: "MonostaticRadarConfig",
    lb: LinkBudgetConfig,
    window_name: str = "taylor",
    rain_atten_db_per_km: float = 0.0,
) -> float:
    """Solve the radar range equation (including atmospheric loss) for max detection range (km)."""
    lo, hi = 0.2, 600.0
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if compute_target_snr_db(mid * 1000.0, rcs_dbsm, cfg, lb, window_name, rain_atten_db_per_km) >= snr_req_db:
            lo = mid
        else:
            hi = mid
    return round(lo, 1)


@dataclass
class MonostaticRadarConfig:
    """Monostatic pulsed Ku-band 2x2-tile radar waveform, RF & clutter phase config."""

    fc_hz: float = 16.5e9
    prf_hz: float = 30_000.0  # 20-40 kHz supported (30 kHz -> R_ua = 5.0 km)
    tau_tx_us: float = 10.0  # Transmit pulse width -> 1.50 km blind range
    lfm_bw_hz: float = 10_000_000.0  # LFM chirp bandwidth (10 MHz -> 15.0 m range resolution)
    fs_hz: float = 67_500_000.0  # Fast-time ADC sample rate (67.5 MHz -> 2.22 m sample spacing)
    tau_guard_rx_us: float = 0.5  # T/R recovery guard after TX end
    tau_pre_tx_us: float = 0.5  # Pre-TX blanking margin before next pulse
    n_range: int = 256  # 256 for ZUBoard PL MM2S, 1536/2048 for high-res offline sim
    m_pulses: int = 64  # 64 for ZUBoard PL MM2S, 1024 for high-res offline sim
    # 2x2-tile phased array elevation pattern parameters
    el_beamwidth_deg: float = 4.6
    el_sidelobe_floor_db: float = -36.0
    # Phase 1: Parametric RF front-end impairments (Doerry SAND2018-3614 Figs. 10 & 12 + Sec. 2.10)
    lo_pn_10khz_dbc_hz: float = -92.0  # RF-referred master LO phase noise @ 10 kHz offset (dBc/Hz)
    lo_pn_corner_hz: float = 1_500.0  # 1/f^3 -> 1/f^2 corner frequency (close-in DC skirt)
    lo_pn_white_floor_offset_db: float = -3.0  # Broadband phase-noise floor relative to 10 kHz
    lo_pn_model: str = "doerry_fig10"  # "doerry_fig10" (Eq. 73+51), "doerry_fig12" (Eq. 84), or "legacy"
    lo_stalo_filter_bw_hz: float = 20_000.0  # STALO clock filter H_c(f) 3-dB half-BW (Hz); <=0 disables
    lo_stalo_filter_order: int = 2  # Butterworth order N: |H_c(f)|^2 = 1 / (1 + (|f|/f_bw)^(2N))
    lo_pn_range_filter: str = "rect"  # Matched-filter range IPR W_R(f): "rect" (Eq. 48) or "sinc"
    lo_pn_max_fold_zones: int = 64  # Safety cap on |n| PRF-folding zones for very low duty cycles
    # Doerry Fig. 12 (Eq. 84) derivative / non-common STALO phase-noise paths (RF-referred @ 10 kHz)
    # Leave None (or <= -200 dBc/Hz) to disable individual paths (Fig. 12 reduces exactly to Fig. 10).
    lo_pn_phi1_10khz_dbc_hz: float | None = None  # Common derivative source phi_1(t) (e.g., shared IF/COHO)
    lo_pn_m1t: float = 1.0  # TX-chain multiplier M_1T on phi_1(t)
    lo_pn_m1l: float = 1.0  # LO-chain multiplier M_1L on phi_1(t)
    lo_pn_tx_unique_10khz_dbc_hz: float | None = None  # Unique TX-path source M_2T*phi_2T(t) (no RC cancel)
    lo_pn_lo_unique_10khz_dbc_hz: float | None = None  # Unique LO-path source M_2L*phi_2L(t) (no RC cancel)
    # Doerry Section 2.10 (Eqs. 85-89, Figs. 13-14) vibration-induced oscillator phase noise
    lo_vib_g_rms: float = 0.0  # Per-axis random vibration RMS (g); 0.0 disables vibration PSD
    lo_g_sens_ppb_per_g: float = 0.91  # Oscillator g-sensitivity (ppb/g; Doerry Fig. 14 = 0.91 ppb/g)
    lo_vib_profile_hz: tuple[float, float, float, float] = (20.0, 150.0, 600.0, 2000.0)  # Fig. 13 breakpoints
    lo_vib_isolator_fn_hz: float | None = None  # Eq. 88 shock-mount natural freq f_n (Hz); None = rigid (Eq. 86)
    lo_vib_isolator_q: float = 2.0  # Shock-mount resonance quality factor Q
    # Symmetric center-stripe modulation (T/R PSU / HPA switching ripple, PRF-aliased)
    # Fixed 62.8 kHz switching ripple aliases to +/- 2.8 kHz (~ +/- 25.4 m/s) at PRF=30 kHz,
    # and shifts naturally as PRF varies across 20-40 kHz.
    mod_spur_enable: bool = True
    mod_freq_hz: float = 62_800.0
    mod_spur_dbc: float = -44.0  # Relative to clutter carrier (appears when CNR > ~48 dB)
    mod_2nd_harmonic_dbc: float = -55.0  # Weak 2nd harmonic symmetric pair
    # Bottom & top monostatic roll-off zone parameters
    rolloff_frac_bottom: float = 0.085  # Bottom TX-recovery / eclipsing roll-off zone
    rolloff_frac_top: float = 0.075  # Top next-PRI eclipsing / DDC roll-off zone
    rolloff_depth_db: float = 15.0  # Edge attenuation depth in roll-off bands
    enable_post_adc_rolloff: bool = True  # Digital post-ADC RX blanking / DDC roll-off mask (survives ADC clip)
    # ADC scaling for Q1.15 quantization (sets linear headroom before real clipping)
    adc_noise_rms_lsb: float = 200.0  # Noise floor per I/Q channel before FFT (matches ZUBoard PL)
    # Clutter calibration constants (maps site sigma0 + radar equation to realistic CNR)
    clutter_ref_cnr_db: float = 98.5  # Peak mainlobe reference at R=2 km, sigma0=0 dB
    discrete_ref_cnr_db: float = 48.0  # Peak mainlobe reference at R=2 km, RCS=0 dBsm
    link_budget_delta_db: float = 0.0  # Exact link-budget CNR shift (Pt, Gt, Gr, NF, L, T0, lam, M_eff)
    atm_delta_db_per_km: float = 0.0  # Two-way atmospheric loss delta relative to 0.016 dB/km reference
    # Phase 2: Intrinsic Clutter Motion (Billingsley foliage / sea wave spread) + Mast Sway
    enable_icm_sway: bool = False
    wind_mps: float = 6.5  # Moderate breeze driving Billingsley foliage / sea-wave spread
    mast_sway_mps: float = 0.28  # Coherent tripod/rooftop wind-sway velocity amplitude
    # Phase 3: Heavy-tailed K-distribution compound-Gaussian spatial texture
    enable_k_dist: bool = False
    k_dist_shape_nu: float | None = None  # None -> site-calibrated default (0.9 sea, 1.6 urban, 3.2 airfield)
    static_texture_seed: int | None = None  # If set on land/urban sites, keeps building texture fixed across CPIs
    # Phase 4: Non-stationary & range-folded confusers
    enable_confusers: bool = False
    enable_second_trip: bool = True
    enable_road_traffic: bool = True
    enable_weather_cell: bool = True
    rain_mode: str = "light"  # "off", "light" (moderate diffuse cell), "heavy_squall" (+50-60 dB beach rain spike)
    enable_wind_turbine: bool = True
    # Front-end Mitigation (for live ZUBoard MM2S recovery A/B testing)
    enable_stc_agc: bool = False  # Automatic IF/RF attenuation keeping fast-time peak <= 42% Q1.15 FS
    auto_stc_clip_guard: bool = False  # Auto-STC: engages only when fast-time peak would exceed 85% Q1.15 FS
    enable_pre_fft_mti: bool = False  # 3-pulse binomial MTI canceller before Q1.15 packing / Doppler FFT
    enable_pm_spur_notch: bool = False  # Branch A conjugate-phase clutter-locked PM-spur notch (post-ADC)
    agc_target_peak_frac: float = 0.42  # Headroom fraction of 32767 so 18-bit R2SDF never wraps

    @property
    def wavelength_m(self) -> float:
        return C_MPS / self.fc_hz

    @property
    def pri_s(self) -> float:
        return 1.0 / self.prf_hz

    @property
    def r_ua_m(self) -> float:
        return C_MPS / (2.0 * self.prf_hz)

    @property
    def v_ua_mps(self) -> float:
        return self.wavelength_m * self.prf_hz / 4.0

    @property
    def pri_us(self) -> float:
        return self.pri_s * 1e6

    @property
    def tx_window_us(self) -> float:
        return float(self.tau_tx_us)

    @property
    def rx_window_us(self) -> float:
        return max(0.5, self.pri_us - self.tau_tx_us - self.tau_guard_rx_us - self.tau_pre_tx_us)

    @property
    def duty_cycle_pct(self) -> float:
        return 100.0 * (self.tau_tx_us * 1e-6) * self.prf_hz

    @property
    def range_res_m(self) -> float:
        return C_MPS / (2.0 * max(self.lfm_bw_hz, 1.0))

    @property
    def sample_spacing_m(self) -> float:
        return C_MPS / (2.0 * max(self.fs_hz, 1.0))

    @property
    def tbp(self) -> float:
        return self.lfm_bw_hz * (self.tau_tx_us * 1e-6)

    @property
    def fast_time_samples_rx(self) -> int:
        return max(1, int(round(self.rx_window_us * 1e-6 * self.fs_hz)))

    @property
    def cpi_dwell_ms(self) -> float:
        return 1e3 * self.m_pulses / max(self.prf_hz, 1.0)

    @property
    def r_blind_m(self) -> float:
        return C_MPS * (self.tau_tx_us * 1e-6) / 2.0

    @property
    def r_start_m(self) -> float:
        return C_MPS * ((self.tau_tx_us + self.tau_guard_rx_us) * 1e-6) / 2.0

    @property
    def r_end_m(self) -> float:
        raw_end = C_MPS * (self.pri_s - self.tau_pre_tx_us * 1e-6) / 2.0
        return max(self.r_start_m + 150.0, raw_end)

    @property
    def range_axis_m(self) -> np.ndarray:
        return np.linspace(self.r_start_m, self.r_end_m, self.n_range, dtype=np.float64)

    @property
    def range_bin_m(self) -> float:
        return (self.r_end_m - self.r_start_m) / max(1, self.n_range - 1)

    @property
    def doppler_hz_axis(self) -> np.ndarray:
        return np.fft.fftshift(np.fft.fftfreq(self.m_pulses, d=self.pri_s))

    @property
    def velocity_mps_axis(self) -> np.ndarray:
        """Ascending radial velocity axis [inbound < 0 .. outbound > 0] matching physical fd = -2*v_r/lambda."""
        return (-self.doppler_hz_axis * (self.wavelength_m / 2.0))[::-1]


@dataclass(frozen=True)
class MovingTarget:
    """Point moving target injected into the monostatic receive window."""

    name: str
    range_m: float
    vel_mps: float
    snr_db: float  # Post-FFT integrated SNR in thermal noise (before roll-off)


@dataclass
class ClutterSimResult:
    """Outputs of a single monostatic CPI clutter simulation."""

    site_key: str
    el_deg: float
    cfg: MonostaticRadarConfig
    range_axis_m: np.ndarray  # (N_range,) strictly after TX blind window
    vel_axis_mps: np.ndarray  # (M_pulses,) ascending [-v_ua, +v_ua)
    doppler_axis_hz: np.ndarray  # (M_pulses,) aligned with vel_axis_mps
    rdm_power_db_rel_noise: np.ndarray  # (N_range, M_pulses) float64, noise floor = 0 dB
    cnr_profile_db: np.ndarray  # (N_range,) pre-phase-noise clutter CNR per range bin
    rolloff_envelope_db: np.ndarray  # (N_range,) bottom/top eclipsing & DDC roll-off (dB)
    iq_fast_slow_c64: np.ndarray  # (N_range, M_pulses) fast-time Q1.15-scaled complex I/Q
    iq_i_pulse_major: np.ndarray  # (M_pulses, N_range) int16 Q1.15 I for run_rdm_pipeline_fixed
    iq_q_pulse_major: np.ndarray  # (M_pulses, N_range) int16 Q1.15 Q for run_rdm_pipeline_fixed
    iq_packed_u32_pulse_major: np.ndarray  # (M_pulses * N_range,) uint32 {Q[15:0], I[15:0]} for MM2S
    diagnostics: dict[str, Any] = field(default_factory=dict)


def two_way_elevation_gain_db(delta_el_deg: np.ndarray, cfg: MonostaticRadarConfig) -> np.ndarray:
    """Realistic 2x2-tile phased-array two-way elevation power gain (dB)."""
    d_abs = np.abs(np.asarray(delta_el_deg, dtype=np.float64))
    l_over_lam = 0.886 / np.sin(np.deg2rad(cfg.el_beamwidth_deg))
    u = l_over_lam * np.sin(np.deg2rad(np.clip(d_abs, 0.0, 85.0)))
    af_sinc = np.sinc(u)
    elem = np.cos(np.deg2rad(np.clip(d_abs, 0.0, 89.0))) ** 1.2
    sl_env = 10.0 ** (-1.15 - 0.055 * np.minimum(d_abs, 22.0))
    one_way_pow = np.maximum((af_sinc * elem) ** 2, sl_env ** 2)
    two_way_db = 20.0 * np.log10(np.maximum(one_way_pow, 1e-8))
    return np.maximum(two_way_db, 2.0 * cfg.el_sidelobe_floor_db)


def monostatic_rolloff_envelope(cfg: MonostaticRadarConfig) -> np.ndarray:
    """Linear voltage envelope [0..1] for bottom & top monostatic roll-off zones."""
    n = cfg.n_range
    env = np.ones(n, dtype=np.float64)
    if cfg.rolloff_depth_db <= 0.0:
        return env
    min_lin = 10.0 ** (-cfg.rolloff_depth_db / 20.0)

    n_bot = int(round(max(0.0, cfg.rolloff_frac_bottom) * n))
    n_top = int(round(max(0.0, cfg.rolloff_frac_top) * n))
    if n_bot >= 2:
        n_bot = min(n_bot, n // 2)
        t_bot = np.linspace(0.0, 1.0, n_bot, dtype=np.float64)
        env[:n_bot] = min_lin + (1.0 - min_lin) * (0.5 * (1.0 - np.cos(np.pi * t_bot)))
    if n_top >= 2:
        n_top = min(n_top, n // 2)
        t_top = np.linspace(0.0, 1.0, n_top, dtype=np.float64)
        env[n - n_top :] = min_lin + (1.0 - min_lin) * (0.5 * (1.0 + np.cos(np.pi * t_top)))
    return env


def _site_area_cnr_at_ranges(
    prof: SiteDemProfile,
    ranges_m: np.ndarray,
    el_deg: float,
    cfg: MonostaticRadarConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute area clutter CNR (linear) and mean radial velocity at arbitrary ranges_m."""
    spec = prof.spec
    terr_el_deg = np.interp(ranges_m, prof.ranges_m, prof.terrain_el_deg)
    graz_deg = np.interp(ranges_m, prof.ranges_m, prof.grazing_angle_deg)
    los_frac = np.interp(ranges_m, prof.ranges_m, prof.los_vis_frac)

    psi_rad = np.deg2rad(np.clip(graz_deg, 0.03, 45.0))
    psi_ref_rad = np.deg2rad(10.0)
    if spec.surface_type == "ocean":
        sigma0_db = spec.sigma0_ref_db + 12.0 * np.log10(psi_rad / psi_ref_rad)
    elif spec.surface_type == "urban":
        sigma0_db = spec.sigma0_ref_db + 4.5 * np.log10(psi_rad / psi_ref_rad)
    else:
        sigma0_db = spec.sigma0_ref_db + 8.5 * np.log10(psi_rad / psi_ref_rad)

    shadow_atten_db = 10.0 * np.log10(np.clip(los_frac, 0.015, 1.0))
    g2_terr_db = two_way_elevation_gain_db(el_deg - terr_el_deg, cfg)
    range_loss_db = -30.0 * np.log10(ranges_m / 2000.0)

    tex_raw = rng.normal(0.0, 2.8, size=ranges_m.size)
    tex_db = np.convolve(tex_raw, np.array([0.25, 0.5, 0.25]), mode="same")

    urban_facade_boost_db = 0.0
    if spec.surface_type == "urban":
        bldg_el_deg = terr_el_deg + np.rad2deg(np.arctan2(18.0, ranges_m))
        g2_bldg_db = two_way_elevation_gain_db(el_deg - bldg_el_deg, cfg)
        g2_eff_db = np.maximum(g2_terr_db, g2_bldg_db - 2.0)
        urban_facade_boost_db = 4.0
    else:
        g2_eff_db = g2_terr_db

    area_cnr_db = (
        cfg.clutter_ref_cnr_db
        + cfg.link_budget_delta_db
        - cfg.atm_delta_db_per_km * (ranges_m / 1000.0)
        + sigma0_db
        + urban_facade_boost_db
        + g2_eff_db
        + range_loss_db
        + shadow_atten_db
        + tex_db
    )
    cnr_lin = 10.0 ** (area_cnr_db / 10.0)
    clut_vel_mps = np.zeros(ranges_m.size, dtype=np.float64)
    if spec.surface_type == "ocean":
        # Point Mugu coastal ocean clutter: faint spotty vertical DC line with random glints
        # sprinkled along range and tiny Doppler jitter tightly around 0 Hz (< 10 Hz sigma).
        spot_mask = rng.random(ranges_m.size) < 0.24
        spot_boost_db = np.where(spot_mask, rng.uniform(8.0, 20.0, size=ranges_m.size), -6.0)
        cnr_lin = cnr_lin * (10.0 ** (spot_boost_db / 10.0))
        fd_jitter_hz = rng.normal(0.0, 5.5, size=ranges_m.size)
        clut_vel_mps = -fd_jitter_hz * (cfg.wavelength_m / 2.0)
    return cnr_lin, clut_vel_mps


def compute_site_cnr_profile(
    prof: SiteDemProfile,
    el_deg: float,
    cfg: MonostaticRadarConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Compute per-range-bin clutter CNR (dB) and Doppler (m/s) from real DEM + 2x2 beam."""
    ranges_m = cfg.range_axis_m
    spec = prof.spec
    cnr_lin, clut_vel_mps = _site_area_cnr_at_ranges(prof, ranges_m, el_deg, cfg, rng)

    # Layer discrete high-RCS reflectors (buildings, hangars, ILS, surf/buoys)
    reflector_meta: list[dict[str, Any]] = []
    for ref in spec.discrete_reflectors:
        if ref.range_m < cfg.r_start_m or ref.range_m > cfg.r_end_m:
            continue
        r_idx = int(np.argmin(np.abs(ranges_m - ref.range_m)))
        h_terr = float(np.interp(ref.range_m, prof.ranges_m, prof.terrain_elev_m))
        earth_drop = (ref.range_m ** 2) / (2.0 * 6_371_000.0 * (4.0 / 3.0))
        ref_el_deg = float(np.rad2deg(np.arctan2(h_terr + ref.height_agl_m - prof.radar_abs_alt_m - earth_drop, ref.range_m)))
        g2_ref_db = float(two_way_elevation_gain_db(np.array([el_deg - ref_el_deg]), cfg)[0])
        ref_cnr_db = (
            cfg.discrete_ref_cnr_db
            + cfg.link_budget_delta_db
            - cfg.atm_delta_db_per_km * (ref.range_m / 1000.0)
            + ref.rcs_dbsm
            + g2_ref_db
            - 40.0 * np.log10(ref.range_m / 2000.0)
        )
        ref_lin = 10.0 ** (ref_cnr_db / 10.0)
        for dr, w_bin in ((-1, 0.14), (0, 1.0), (1, 0.14)):
            j = r_idx + dr
            if 0 <= j < cfg.n_range:
                cnr_lin[j] += w_bin * ref_lin
                if dr == 0 and ref.doppler_mps != 0.0:
                    clut_vel_mps[j] = ref.doppler_mps
        reflector_meta.append(
            {
                "label": ref.label,
                "range_km": round(ref.range_m / 1000.0, 3),
                "range_bin": r_idx,
                "rcs_dbsm": ref.rcs_dbsm,
                "ref_el_deg": round(ref_el_deg, 2),
                "cnr_db": round(float(10.0 * np.log10(max(cnr_lin[r_idx], 1e-12))), 2),
            }
        )

    env_lin = monostatic_rolloff_envelope(cfg)
    cnr_lin *= env_lin ** 2
    cnr_db = 10.0 * np.log10(np.maximum(cnr_lin, 1e-12))
    return cnr_db, clut_vel_mps, reflector_meta


def eval_leeson_psd(
    f_hz: np.ndarray,
    pn_10khz_dbc_hz: float,
    corner_hz: float = 1_500.0,
    white_floor_offset_db: float = -3.0,
    f_min_hz: float = 10.0,
    cap_dbc_hz: float = -42.0,
) -> np.ndarray:
    """Two-sided RF-referred Leeson phase-noise PSD S_phi(f) = L(|f|) (rad^2/Hz).

    Follows Doerry SAND2018-3614 p. 13 convention: two-sided phase-noise PSD S_phi(f)
    equals single-sideband L(|f|) (IEEE Std. 1139) for f != 0.
    """
    f_abs = np.abs(np.asarray(f_hz, dtype=np.float64))
    f_eff = np.maximum(f_abs, max(float(f_min_hz), 1.0))
    l_10k_lin = 10.0 ** (float(pn_10khz_dbc_hz) / 10.0)
    white_frac = 10.0 ** (float(white_floor_offset_db) / 10.0)
    slope_frac = max(0.05, 1.0 - white_frac)
    l_f = l_10k_lin * (
        white_frac
        + slope_frac * (10_000.0 / f_eff) ** 2
        + 0.12 * (float(corner_hz) / f_eff) ** 3
    )
    return np.minimum(l_f, 10.0 ** (float(cap_dbc_hz) / 10.0))


def eval_stalo_filter_h2(
    f_hz: np.ndarray,
    bw_hz: float | None,
    order: int = 2,
) -> np.ndarray:
    """Doerry Fig. 10 (Eq. 74) STALO clock-filter power response |H_c(f)|^2."""
    f_abs = np.abs(np.asarray(f_hz, dtype=np.float64))
    if bw_hz is None or bw_hz <= 0.0:
        return np.ones_like(f_abs, dtype=np.float64)
    n_ord = max(1, int(order))
    return 1.0 / (1.0 + (f_abs / float(bw_hz)) ** (2 * n_ord))


def eval_range_matched_filter_w(
    f_hz: np.ndarray,
    tau_tx_s: float,
    filter_type: str = "rect",
) -> np.ndarray:
    """Doerry Eqs. (31), (39), (48) range matched-filter amplitude envelope W_R(f).

    - "rect": ideal brick-wall rect(f / Delta_f_R) with Delta_f_R = 1 / tau_tx_s (Eq. 48).
    - "sinc": rectangular-pulse matched-filter sinc(f * tau_tx_s) with identical 1/tau_tx_s ENBW.
    """
    f_abs = np.abs(np.asarray(f_hz, dtype=np.float64))
    t_tx = max(float(tau_tx_s), 1e-9)
    if str(filter_type).lower() == "sinc":
        return np.sinc(f_abs * t_tx)
    return (f_abs <= (0.5 / t_tx) + 1e-9).astype(np.float64)


def eval_vibration_accel_psd(
    f_hz: np.ndarray,
    vib_g_rms: float,
    breakpoints_hz: tuple[float, float, float, float] = (20.0, 150.0, 600.0, 2000.0),
) -> np.ndarray:
    """Doerry Section 2.10 Fig. 13 one-sided random vibration acceleration PSD G_vib(f) (g^2/Hz).

    Trapezoidal log-log profile (+3 dB/oct from f1..f2, flat plateau f2..f3, -6 dB/oct
    from f3..f4) normalized analytically so integral_{f1}^{f4} G_vib(f) df = vib_g_rms^2.
    """
    f_abs = np.abs(np.asarray(f_hz, dtype=np.float64))
    if vib_g_rms <= 0.0:
        return np.zeros_like(f_abs, dtype=np.float64)
    f1, f2, f3, f4 = (float(x) for x in breakpoints_hz)
    f1 = max(f1, 0.1)
    f2 = max(f2, f1 + 0.1)
    f3 = max(f3, f2)
    f4 = max(f4, f3 + 0.1)

    shape = np.zeros_like(f_abs, dtype=np.float64)
    m_ramp = (f_abs >= f1) & (f_abs < f2)
    m_flat = (f_abs >= f2) & (f_abs <= f3)
    m_roll = (f_abs > f3) & (f_abs <= f4)
    shape[m_ramp] = f_abs[m_ramp] / f2
    shape[m_flat] = 1.0
    shape[m_roll] = (f3 / f_abs[m_roll]) ** 2

    # Exact analytic integral of unscaled shape over [f1, f4]
    area_hz = (
        0.5 * (f2 * f2 - f1 * f1) / f2
        + (f3 - f2)
        + (f3 * f3) * (1.0 / f3 - 1.0 / f4)
    )
    g0 = (float(vib_g_rms) ** 2) / max(area_hz, 1e-12)
    return g0 * shape


def eval_vibration_isolator_h2(
    f_hz: np.ndarray,
    fn_hz: float | None,
    q: float = 2.0,
) -> np.ndarray:
    """Doerry Eq. (88)-(89) 2nd-order mechanical shock-mount transmissibility |H_vib(f)|^2.

    Returns 1.0 (rigid coupling, Eq. 86) when fn_hz is None or <= 0.
    """
    f_abs = np.abs(np.asarray(f_hz, dtype=np.float64))
    if fn_hz is None or fn_hz <= 0.0:
        return np.ones_like(f_abs, dtype=np.float64)
    r = f_abs / float(fn_hz)
    q_eff = max(float(q), 0.25)
    damp_term = (r / q_eff) ** 2
    return (1.0 + damp_term) / ((1.0 - r * r) ** 2 + damp_term)


def eval_vibration_phase_noise_psd(
    f_hz: np.ndarray,
    cfg: MonostaticRadarConfig,
    vib_g_rms: float | None = None,
    isolator_fn_hz: float | None = None,
) -> np.ndarray:
    """Doerry Section 2.10 Eq. (86)/(88) RF-referred two-sided vibration phase-noise PSD (rad^2/Hz).

        S_{phi_RF, vib}(f) = 3 * (g_sens * fc_hz / |f|)^2 * |H_vib(f)|^2 * G_vib(|f|) / 2

    Because M_c * f_c = f_RF, the crystal multiplier M_c scales fractional g-sensitivity
    directly to cfg.fc_hz. The factor of 3 accounts for non-coherent 3-axis vibration.
    """
    f_abs = np.abs(np.asarray(f_hz, dtype=np.float64))
    g_rms = cfg.lo_vib_g_rms if vib_g_rms is None else float(vib_g_rms)
    if g_rms <= 0.0 or cfg.lo_g_sens_ppb_per_g <= 0.0:
        return np.zeros_like(f_abs, dtype=np.float64)
    g_vib = eval_vibration_accel_psd(f_abs, g_rms, cfg.lo_vib_profile_hz)
    fn = cfg.lo_vib_isolator_fn_hz if isolator_fn_hz is None else isolator_fn_hz
    h_vib2 = eval_vibration_isolator_h2(f_abs, fn, cfg.lo_vib_isolator_q)
    g_sens = float(cfg.lo_g_sens_ppb_per_g) * 1e-9  # ppb/g -> g^-1
    f_safe = np.maximum(f_abs, 1e-3)
    s_vib = 3.0 * ((g_sens * cfg.fc_hz / f_safe) ** 2) * h_vib2 * (0.5 * g_vib)
    return np.where(f_abs > 0.0, s_vib, 0.0)


def _num_fold_blocks(cfg: MonostaticRadarConfig) -> int:
    """Compute number of positive PRF zone blocks B (covering f < B * PRF) for folding."""
    tau_tx_s = max(cfg.tau_tx_us * 1e-6, 1e-9)
    duty = cfg.prf_hz * tau_tx_s
    # Doerry Eq. (43): N_max = 1 / d -> |f| <= 1/(2*tau_tx) requires |n| <= ceil(1/(2d) + 0.5)
    n_wr = int(math.ceil(0.5 / max(duty, 1e-5) + 0.5))
    if str(cfg.lo_pn_range_filter).lower() == "sinc":
        if cfg.lo_stalo_filter_bw_hz and cfg.lo_stalo_filter_bw_hz > 0.0:
            n_hc = int(math.ceil(4.5 * cfg.lo_stalo_filter_bw_hz / max(cfg.prf_hz, 1.0)))
            n_zones = max(n_wr, n_hc)
        else:
            n_zones = max(n_wr, 8)
    else:
        n_zones = n_wr
    n_zones = max(1, min(n_zones, max(1, int(cfg.lo_pn_max_fold_zones))))
    # Block b covers q = b*m .. (b+1)*m - 1 -> B = n_zones + 1 covers all |f| <= (n_zones + 0.5)*PRF
    return n_zones + 1


def compute_doerry_folded_video_psd(
    ranges_m: np.ndarray,
    cfg: MonostaticRadarConfig,
    include_breakdown: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Compute exact analytical folded two-sided video phase-noise PSD S_{phi_V,folded}[r, k].

    Implements Doerry SAND2018-3614:
      - "legacy": original k=0 baseband model with 2*sin^2 + pulse_decorr heuristic.
      - "doerry_fig10": Eqs. (48)+(50)+(51)+(73) + optional Sec. 2.10 Eq. (86)/(88) vibration.
      - "doerry_fig12": Eq. (84) multi-source STALO (master phi_c + common derivative phi_1
        + unique TX phi_2T + unique LO phi_2L) + PRF folding + Sec. 2.10 vibration.
    """
    ranges_arr = np.asarray(ranges_m, dtype=np.float64)
    m = cfg.m_pulses
    freqs = np.fft.fftfreq(m, d=cfg.pri_s)
    f_abs = np.abs(freqs)
    f_min = max(cfg.prf_hz / m, 10.0)
    tau_s = 2.0 * ranges_arr[:, None] / C_MPS
    tau_tx_s = max(cfg.tau_tx_us * 1e-6, 1e-9)
    model = str(cfg.lo_pn_model).lower()

    if model == "legacy":
        l_f = eval_leeson_psd(
            f_abs, cfg.lo_pn_10khz_dbc_hz, cfg.lo_pn_corner_hz, cfg.lo_pn_white_floor_offset_db, f_min_hz=f_min
        )
        h_rc_exact = np.abs(2.0 * np.sin(np.pi * f_abs[None, :] * tau_s)) / np.sqrt(2.0)
        pulse_decorr = np.minimum(1.0, (f_abs[None, :] * tau_tx_s) * 2.5)
        h_rc2 = (1.0 - 0.5 * pulse_decorr) * (h_rc_exact ** 2) + (0.5 * pulse_decorr) * 1.0
        h_rc2[:, 0] = 0.0
        psd = l_f[None, :] * h_rc2
        if not include_breakdown:
            return psd
        return psd, {"model": "legacy", "zones": {0: psd.copy()}}

    n_blocks = _num_fold_blocks(cfg)
    n_max = n_blocks
    use_fig12 = model == "doerry_fig12"
    has_phi1 = use_fig12 and (cfg.lo_pn_phi1_10khz_dbc_hz is not None) and (cfg.lo_pn_phi1_10khz_dbc_hz > -200.0)
    has_tx2 = use_fig12 and (cfg.lo_pn_tx_unique_10khz_dbc_hz is not None) and (cfg.lo_pn_tx_unique_10khz_dbc_hz > -200.0)
    has_lo2 = use_fig12 and (cfg.lo_pn_lo_unique_10khz_dbc_hz is not None) and (cfg.lo_pn_lo_unique_10khz_dbc_hz > -200.0)

    psd_tot = np.zeros((ranges_arr.size, m), dtype=np.float64)
    psd_master = np.zeros_like(psd_tot)
    psd_vib = np.zeros_like(psd_tot)
    psd_phi1 = np.zeros_like(psd_tot)
    psd_noncommon = np.zeros_like(psd_tot)
    zones_dict: dict[int, np.ndarray] = {}

    for n in range(-n_max, n_max + 1):
        fn = freqs + n * cfg.prf_hz
        fa = np.abs(fn)
        wr2 = eval_range_matched_filter_w(fa, tau_tx_s, cfg.lo_pn_range_filter) ** 2
        if not np.any(wr2 > 0.0):
            continue
        hc2 = eval_stalo_filter_h2(fa, cfg.lo_stalo_filter_bw_hz, cfg.lo_stalo_filter_order)
        filt2 = wr2 * hc2
        if not np.any(filt2 > 1e-12):
            continue

        sin2_rc = np.sin(np.pi * fa[None, :] * tau_s) ** 2
        rc4 = 4.0 * sin2_rc

        s_c_static = eval_leeson_psd(
            fa, cfg.lo_pn_10khz_dbc_hz, cfg.lo_pn_corner_hz, cfg.lo_pn_white_floor_offset_db, f_min_hz=f_min
        )
        s_c_vib = eval_vibration_phase_noise_psd(fa, cfg)

        c_master = filt2[None, :] * rc4 * s_c_static[None, :]
        c_vib = filt2[None, :] * rc4 * s_c_vib[None, :]
        c_zone = c_master + c_vib

        if has_phi1:
            s_1 = eval_leeson_psd(
                fa, float(cfg.lo_pn_phi1_10khz_dbc_hz), cfg.lo_pn_corner_hz, cfg.lo_pn_white_floor_offset_db, f_min_hz=f_min
            )
            m1_gain = (cfg.lo_pn_m1l - cfg.lo_pn_m1t) ** 2 + 4.0 * cfg.lo_pn_m1l * cfg.lo_pn_m1t * sin2_rc
            c_p1 = filt2[None, :] * m1_gain * s_1[None, :]
            c_zone = c_zone + c_p1
            psd_phi1 += c_p1

        if has_tx2 or has_lo2:
            s_nc = np.zeros_like(fa)
            if has_tx2:
                s_nc += eval_leeson_psd(
                    fa, float(cfg.lo_pn_tx_unique_10khz_dbc_hz), cfg.lo_pn_corner_hz, cfg.lo_pn_white_floor_offset_db, f_min_hz=f_min
                )
            if has_lo2:
                s_nc += eval_leeson_psd(
                    fa, float(cfg.lo_pn_lo_unique_10khz_dbc_hz), cfg.lo_pn_corner_hz, cfg.lo_pn_white_floor_offset_db, f_min_hz=f_min
                )
            c_nc = filt2[None, :] * s_nc[None, :]
            c_zone = c_zone + c_nc
            psd_noncommon += c_nc

        c_zone[:, 0] = 0.0
        psd_master += c_master
        psd_vib += c_vib
        psd_tot += c_zone
        if include_breakdown:
            zones_dict[n] = c_zone

    psd_tot[:, 0] = 0.0
    psd_master[:, 0] = 0.0
    psd_vib[:, 0] = 0.0
    psd_phi1[:, 0] = 0.0
    psd_noncommon[:, 0] = 0.0

    if not include_breakdown:
        return psd_tot
    return psd_tot, {
        "model": model,
        "zones": zones_dict,
        "master_static": psd_master,
        "vibration": psd_vib,
        "phi1_common": psd_phi1,
        "tx_lo_noncommon": psd_noncommon,
    }


def _synthesize_leeson_phase_noise(
    ranges_m: np.ndarray,
    cfg: MonostaticRadarConfig,
    rng: np.random.Generator,
    *,
    vibration_only: bool = False,
) -> np.ndarray:
    """Synthesize slow-time range-correlated LO phase noise phi_lo[r, m] (radians).

    Supports three modes via `cfg.lo_pn_model`:
      - "doerry_fig10" (default): Doerry SAND2018-3614 Fig. 10 (Eq. 73 + Eq. 51) with explicit
        STALO clock filter H_c(f), PRF-zone folding across matched-filter bandwidth Delta_f_R = 1/tau_tx,
        exact monostatic range correlation (1 - exp(-j 2*pi*f*tau) -> 4*sin^2(pi*tau*f)),
        and optional Section 2.10 (Eqs. 86/88) vibration-induced phase noise.
      - "doerry_fig12": Full Doerry Fig. 12 (Eq. 84) multi-source STALO adding independent
        common-derivative phi_1(t) (with M_1L, M_1T), unique TX phi_2T(t), and unique LO phi_2L(t).
      - "legacy": Original k=0 baseband model (2*sin^2 + pulse_decorr heuristic) for A/B audit.

    When `vibration_only=True`, synthesizes only the incremental Section 2.10 vibration
    phase noise (useful when layering platform vibration onto a static-LO CPI).
    """
    ranges_arr = np.asarray(ranges_m, dtype=np.float64)
    m = cfg.m_pulses
    df = cfg.prf_hz / m
    f_min = max(df, 10.0)
    tau_s = 2.0 * ranges_arr[:, None] / C_MPS
    tau_tx_s = max(cfg.tau_tx_us * 1e-6, 1e-9)
    model = str(cfg.lo_pn_model).lower()

    if model == "legacy" and not vibration_only:
        freqs = np.fft.fftfreq(m, d=cfg.pri_s)
        f_abs = np.abs(freqs)
        l_f = eval_leeson_psd(
            f_abs, cfg.lo_pn_10khz_dbc_hz, cfg.lo_pn_corner_hz, cfg.lo_pn_white_floor_offset_db, f_min_hz=f_min
        )
        z_re = rng.standard_normal(m)
        z_im = rng.standard_normal(m)
        spec_base = (z_re + 1j * z_im) / np.sqrt(2.0)
        spec_base[0] = 0.0
        if m % 2 == 0:
            spec_base[m // 2] = rng.standard_normal()
            spec_base[m // 2 + 1 :] = np.conj(spec_base[1 : m // 2][::-1])
        else:
            spec_base[(m + 1) // 2 :] = np.conj(spec_base[1 : (m + 1) // 2][::-1])

        h_rc_exact = np.abs(2.0 * np.sin(np.pi * f_abs[None, :] * tau_s)) / np.sqrt(2.0)
        pulse_decorr = np.minimum(1.0, (f_abs[None, :] * tau_tx_s) * 2.5)
        h_rc = np.sqrt((1.0 - 0.5 * pulse_decorr) * (h_rc_exact ** 2) + (0.5 * pulse_decorr) * 1.0)
        h_rc[:, 0] = 0.0
        amp_spec = m * np.sqrt(l_f[None, :] * df) * h_rc
        return np.fft.ifft(amp_spec * spec_base[None, :], axis=1).real

    if vibration_only and (cfg.lo_vib_g_rms <= 0.0 or cfg.lo_g_sens_ppb_per_g <= 0.0):
        return np.zeros((ranges_arr.size, m), dtype=np.float64)

    use_fig12 = (model == "doerry_fig12") and (not vibration_only)
    has_phi1 = use_fig12 and (cfg.lo_pn_phi1_10khz_dbc_hz is not None) and (cfg.lo_pn_phi1_10khz_dbc_hz > -200.0)
    has_tx2 = use_fig12 and (cfg.lo_pn_tx_unique_10khz_dbc_hz is not None) and (cfg.lo_pn_tx_unique_10khz_dbc_hz > -200.0)
    has_lo2 = use_fig12 and (cfg.lo_pn_lo_unique_10khz_dbc_hz is not None) and (cfg.lo_pn_lo_unique_10khz_dbc_hz > -200.0)

    n_blocks = _num_fold_blocks(cfg)
    k_idx = np.arange(m, dtype=np.int64)
    folded = np.zeros((ranges_arr.size, m), dtype=np.complex128)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)

    # Vectorized exact PRF-zone folding:
    # Block b covers positive unfolded indices q = b*m + k (k = 0..m-1).
    # Non-DC indices k = 1..m-1 fold +q directly into bin k and -q (conjugate) into bin m-k,
    # guaranteeing exact Hermitian symmetry (including Nyquist k=m/2) and Parseval power parity.
    for b in range(n_blocks):
        q_blk = b * m + k_idx
        f_blk = q_blk * df
        w_r = eval_range_matched_filter_w(f_blk, tau_tx_s, cfg.lo_pn_range_filter)
        w_r[0] = 0.0  # q = b*m aliases to DC bin k=0 (constant CPI phase offset)
        if not np.any(w_r != 0.0):
            continue
        h_c = np.sqrt(eval_stalo_filter_h2(f_blk, cfg.lo_stalo_filter_bw_hz, cfg.lo_stalo_filter_order))
        filt = w_r * h_c
        if not np.any(np.abs(filt) > 1e-6):
            continue

        # Complex delay factor exp(-j 2*pi*f*tau) shared by all STALO paths in this block
        delay_ph = np.exp(-1j * 2.0 * np.pi * tau_s * f_blk[None, :])
        sp_blk = np.zeros((ranges_arr.size, m), dtype=np.complex128)

        # 1. Master oscillator phi_c(t) (static Leeson + Sec. 2.10 vibration PSD)
        s_vib = eval_vibration_phase_noise_psd(f_blk, cfg)
        if vibration_only:
            s_c = s_vib
        else:
            s_static = eval_leeson_psd(
                f_blk, cfg.lo_pn_10khz_dbc_hz, cfg.lo_pn_corner_hz, cfg.lo_pn_white_floor_offset_db, f_min_hz=f_min
            )
            s_c = s_static + s_vib

        if np.any(s_c > 0.0):
            z_c = (rng.standard_normal(m) + 1j * rng.standard_normal(m)) * inv_sqrt2
            base_c = m * np.sqrt(s_c * df) * filt * z_c
            # Exact monostatic round-trip transfer function: (1 - exp(-j 2*pi*f*tau)), |.|^2 = 4*sin^2(pi*tau*f)
            sp_blk += (1.0 - delay_ph) * base_c[None, :]

        # 2. Doerry Fig. 12 (Eq. 83-84) common derivative source phi_1(t) with M_1L and M_1T
        if has_phi1:
            s_1 = eval_leeson_psd(
                f_blk, float(cfg.lo_pn_phi1_10khz_dbc_hz), cfg.lo_pn_corner_hz, cfg.lo_pn_white_floor_offset_db, f_min_hz=f_min
            )
            z_1 = (rng.standard_normal(m) + 1j * rng.standard_normal(m)) * inv_sqrt2
            base_1 = m * np.sqrt(s_1 * df) * filt * z_1
            # |M_1L - M_1T * exp(-j 2*pi*f*tau)|^2 = (M_1L - M_1T)^2 + 4*M_1L*M_1T*sin^2(pi*tau*f)
            sp_blk += (float(cfg.lo_pn_m1l) - float(cfg.lo_pn_m1t) * delay_ph) * base_1[None, :]

        # 3. Doerry Fig. 12 unique TX-path source M_2T * phi_2T(t) (delayed by tau, no RC cancel)
        if has_tx2:
            s_2t = eval_leeson_psd(
                f_blk, float(cfg.lo_pn_tx_unique_10khz_dbc_hz), cfg.lo_pn_corner_hz, cfg.lo_pn_white_floor_offset_db, f_min_hz=f_min
            )
            z_2t = (rng.standard_normal(m) + 1j * rng.standard_normal(m)) * inv_sqrt2
            base_2t = m * np.sqrt(s_2t * df) * filt * z_2t
            sp_blk += (-delay_ph) * base_2t[None, :]

        # 4. Doerry Fig. 12 unique LO-path source M_2L * phi_2L(t) (undelayed, no RC cancel)
        if has_lo2:
            s_2l = eval_leeson_psd(
                f_blk, float(cfg.lo_pn_lo_unique_10khz_dbc_hz), cfg.lo_pn_corner_hz, cfg.lo_pn_white_floor_offset_db, f_min_hz=f_min
            )
            z_2l = (rng.standard_normal(m) + 1j * rng.standard_normal(m)) * inv_sqrt2
            base_2l = m * np.sqrt(s_2l * df) * filt * z_2l
            sp_blk += base_2l[None, :]

        # Fold +q into bins 1..m-1 and -q (exact conjugate) into bins m-1..1
        folded[:, 1:] += sp_blk[:, 1:]
        folded[:, 1:] += np.conj(sp_blk[:, m - 1 : 0 : -1])

    folded[:, 0] = 0.0
    return np.fft.ifft(folded, axis=1).real


def _apply_symmetric_modulation(
    clut_rc: np.ndarray,
    cfg: MonostaticRadarConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply periodic PM ripple creating exact symmetric ghost copies around v_r=0."""
    if not cfg.mod_spur_enable:
        return clut_rc
    m = cfg.m_pulses
    t_m = np.arange(m, dtype=np.float64) * cfg.pri_s
    beta1 = 2.0 * (10.0 ** (cfg.mod_spur_dbc / 20.0))
    beta2 = 2.0 * (10.0 ** (cfg.mod_2nd_harmonic_dbc / 20.0))
    phi1 = float(rng.uniform(0.0, 2.0 * np.pi))
    phi2 = float(rng.uniform(0.0, 2.0 * np.pi))
    pm = (
        beta1 * np.sin(2.0 * np.pi * cfg.mod_freq_hz * t_m + phi1)
        + beta2 * np.sin(2.0 * np.pi * (2.0 * cfg.mod_freq_hz) * t_m + phi2)
    )
    return clut_rc * np.exp(1j * pm)[None, :]


def _apply_phase2_icm_and_sway(
    clut_rc: np.ndarray,
    surface_type: str,
    cfg: MonostaticRadarConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Phase 2: Billingsley wind-blown foliage / sea-wave ICM + coherent mast sway."""
    if not cfg.enable_icm_sway:
        return clut_rc
    n_r, m = clut_rc.shape
    freqs = np.fft.fftfreq(m, d=cfg.pri_s)
    v_bins = np.abs(freqs) * (cfg.wavelength_m / 2.0)

    # Site-dependent coherent-to-diffuse ratio r and Doppler spectral shape
    wind = max(0.5, cfg.wind_mps)
    if surface_type == "ocean":
        # Point Mugu faint spotty sea glints: narrow Doppler spread tightly around 0 Hz (<10 Hz sigma)
        r_dc = 2.0
        sigma_f_hz = min(8.5, 4.5 + 0.35 * wind)  # ~6.8 Hz sigma at 6.5 m/s wind (< 10 Hz)
        sigma_v = sigma_f_hz * (cfg.wavelength_m / 2.0)
        psd = np.exp(-0.5 * (v_bins / max(sigma_v, 1e-4)) ** 2)
    elif surface_type == "urban":
        # Rigid buildings (high DC r=10) + wind-blown trees/shrubs (Billingsley exp tails)
        r_dc = 10.0
        beta = max(0.35, 3.8 / (1.0 + 0.14 * wind))  # 1/beta ~ 0.5 m/s -> tails to +/-5 m/s
        psd = np.exp(-beta * v_bins)
    else:
        # Rural grass + perimeter treeline (moderate DC r=4.5 + Billingsley exp tails)
        r_dc = 4.5
        beta = max(0.30, 3.2 / (1.0 + 0.16 * wind))
        psd = np.exp(-beta * v_bins)

    psd[0] = 0.0
    psd_sum = float(np.sum(psd))
    if psd_sum > 0.0:
        psd /= psd_sum
    # Independent complex Gaussian slow-time AC fluctuation per range bin, normalized to unit variance
    z = (rng.standard_normal((n_r, m)) + 1j * rng.standard_normal((n_r, m))) / np.sqrt(2.0)
    ac_mod = np.fft.ifft(z * (m * np.sqrt(psd)[None, :]), axis=1)

    w_dc = np.sqrt(r_dc / (r_dc + 1.0))
    w_ac = np.sqrt(1.0 / (r_dc + 1.0))
    icm_factor = w_dc + w_ac * ac_mod

    # Coherent tripod/mast wind sway: slow-time phase modulation across all range bins.
    # Omit high-frequency 180 Hz buzz on ocean site so Mugu clutter stays tightly <10 Hz around DC.
    if surface_type == "ocean":
        return clut_rc * icm_factor
    t_m = np.arange(m, dtype=np.float64) * cfg.pri_s
    # Effective instantaneous sway velocity during CPI (quasi-static + 180 Hz mechanical buzz)
    v_sway = cfg.mast_sway_mps * np.cos(2.0 * np.pi * 180.0 * t_m + float(rng.uniform(0, 2 * np.pi)))
    fd_sway = -2.0 * v_sway / cfg.wavelength_m
    phi_sway = 2.0 * np.pi * np.cumsum(fd_sway) * cfg.pri_s
    return clut_rc * icm_factor * np.exp(1j * phi_sway)[None, :]


def _synthesize_phase4_confusers(
    prof: SiteDemProfile,
    el_deg: float,
    cfg: MonostaticRadarConfig,
    env_lin: np.ndarray,
    g_coh_d: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Phase 4: 2nd-trip folded DEM clutter, road vehicles, weather cell & wind turbine."""
    n_r = cfg.n_range
    m = cfg.m_pulses
    out = np.zeros((n_r, m), dtype=np.complex128)
    meta: dict[str, Any] = {"enabled": cfg.enable_confusers, "active_confusers": []}
    if not cfg.enable_confusers:
        return out, meta

    ranges_m = cfg.range_axis_m
    t_m = np.arange(m, dtype=np.float64) * cfg.pri_s
    spec = prof.spec

    # 4A. Multi-Trip Range-Folded Clutter (trips 2..N within 4/3-Earth radar horizon folding into [0, R_ua])
    r_hor_m = math.sqrt(2.0 * R_EFF_M * max(prof.radar_abs_alt_m, 2.0))
    n_clutter_amb = max(0, int(math.ceil(r_hor_m / max(cfg.r_ua_m, 100.0))) - 1)
    meta["radar_horizon_km"] = round(r_hor_m / 1e3, 1)
    meta["n_clutter_ambiguities"] = int(n_clutter_amb)
    meta["folded_trips_summed"] = 0
    folded_pow_accum = np.zeros(n_r, dtype=np.float64)
    if cfg.enable_second_trip and n_clutter_amb >= 1:
        max_trip = min(n_clutter_amb + 1, 8)
        prof_max_r = float(prof.ranges_m[-1])
        for trip_k in range(2, max_trip + 1):
            r_true_k = ranges_m + (trip_k - 1) * cfg.r_ua_m
            valid_k = r_true_k <= min(r_hor_m, max(prof_max_r * 3.0, r_hor_m))
            if not np.any(valid_k):
                continue
            r_eval = np.minimum(r_true_k[valid_k], prof_max_r)
            cnrk_lin, vk = _site_area_cnr_at_ranges(prof, r_eval, el_deg, cfg, rng)
            # Apply extra 1/R^3 spreading loss beyond cached DEM radius
            extra_ratio = np.maximum(r_true_k[valid_k] / np.maximum(r_eval, 100.0), 1.0)
            cnrk_lin = cnrk_lin / (extra_ratio ** 3.0)
            folded_pow_accum[valid_k] += cnrk_lin * (env_lin[valid_k] ** 2)
            ampk = np.sqrt(cnrk_lin / g_coh_d) * env_lin[valid_k]
            phk = rng.uniform(0.0, 2.0 * np.pi, size=ampk.size)
            fdk = -2.0 * (vk + rng.normal(0.0, 0.35, size=ampk.size)) / cfg.wavelength_m
            out[valid_k, :] += (ampk * np.exp(1j * phk))[:, None] * np.exp(1j * 2.0 * np.pi * fdk[:, None] * t_m[None, :])
            meta["folded_trips_summed"] += 1
        if np.any(folded_pow_accum > 0.0):
            peak_2nd_db = float(10.0 * np.log10(max(float(np.max(folded_pow_accum)), 1e-12)))
            meta["second_trip_peak_cnr_db"] = round(peak_2nd_db, 2)
            meta["active_confusers"].append(f"{meta['folded_trips_summed']} folded DEM trips ({peak_2nd_db:.1f} dB peak)")

    # 4B. Moving Road Traffic / Coastal Vessel (outside +/- 8 m/s MTI notch!)
    lb_amp_scale = 10.0 ** (cfg.link_budget_delta_db / 20.0)
    if cfg.enable_road_traffic:
        if spec.surface_type == "urban":
            vehicles = [("PCH Highway Truck", 2040.0, +24.5, 22.0), ("Torrance Blvd Vehicle", 3110.0, -19.0, 20.5)]
        elif spec.surface_type == "airfield":
            vehicles = [("US-45 Perimeter Truck", 2860.0, -22.0, 21.0)]
        else:
            vehicles = [("Coastal Fishing Boat", 3140.0, -11.5, 20.0)]
        for v_lbl, v_r, v_vel, v_snr in vehicles:
            if cfg.r_start_m <= v_r <= cfg.r_end_m:
                r_idx = int(np.argmin(np.abs(ranges_m - v_r)))
                a_v = np.sqrt((10.0 ** ((v_snr + cfg.link_budget_delta_db) / 10.0)) / g_coh_d) * env_lin[r_idx]
                fd_v = -2.0 * v_vel / cfg.wavelength_m
                out[r_idx, :] += a_v * np.exp(1j * (2.0 * np.pi * fd_v * t_m + float(rng.uniform(0, 2 * np.pi))))
                meta["active_confusers"].append(f"{v_lbl} ({v_r/1e3:.2f} km, {v_vel:+.1f} m/s)")

    # 4C. Weather / Rain Clutter (OFF, Light Diffuse Rain Cell, or Heavy Coastal Rain Squall +50-60 dB!)
    eff_rain = str(getattr(cfg, "rain_mode", "light")).lower()
    if not cfg.enable_weather_cell:
        eff_rain = "off"
    if eff_rain == "light":
        w_center_m = cfg.r_start_m + 0.62 * (cfg.r_end_m - cfg.r_start_m)
        w_half_m = 0.11 * (cfg.r_end_m - cfg.r_start_m)
        w_mask = np.abs(ranges_m - w_center_m) <= w_half_m
        if np.any(w_mask):
            idx_w = np.where(w_mask)[0]
            r_env = np.exp(-0.5 * ((ranges_m[idx_w] - w_center_m) / max(0.45 * w_half_m, 1.0)) ** 2)
            v_w = -15.5
            sigma_vw = 3.8
            freqs = np.fft.fftfreq(m, d=cfg.pri_s)
            v_grid = -freqs * (cfg.wavelength_m / 2.0)
            w_psd = np.exp(-0.5 * ((v_grid - v_w) / sigma_vw) ** 2)
            w_psd /= max(float(np.sum(w_psd)), 1e-12)
            peak_psd_val = float(np.max(w_psd))
            target_peak_lin = 10.0 ** ((16.5 + cfg.link_budget_delta_db) / 10.0)
            scale_w = np.sqrt(target_peak_lin / max(m * peak_psd_val, 1e-12))
            z_w = (rng.standard_normal((idx_w.size, m)) + 1j * rng.standard_normal((idx_w.size, m))) / np.sqrt(2.0)
            sig_w = np.fft.ifft(z_w * (m * np.sqrt(w_psd)[None, :]), axis=1) * (scale_w * r_env * env_lin[idx_w])[:, None]
            out[idx_w, :] += sig_w
            meta["weather_cell"] = {"mode": "light", "mean_vel_mps": v_w, "sigma_v_mps": sigma_vw}
            meta["active_confusers"].append(f"Light rain cell ({v_w:.1f} m/s)")
    elif eff_rain == "heavy_squall":
        # Heavy Ku-band rain curtain + beach raindrop splash / surf roughening:
        # Spikes coastal beach clutter by +50-60 dB (from ~30 dB dry P95 DC up to ~82-90 dB!)
        # and generates a strong broadband wind-driven rain sheet across the near-to-mid range swath.
        r_norm = np.clip((ranges_m - cfg.r_start_m) / max(cfg.r_end_m - cfg.r_start_m, 1.0), 0.0, 1.0)
        # Near-range beach rain-splash + rain curtain falls off smoothly with range
        r_prof = np.exp(-1.6 * r_norm)
        freqs = np.fft.fftfreq(m, d=cfg.pri_s)
        v_grid = -freqs * (cfg.wavelength_m / 2.0)
        # Coastal beach squall: intense near-DC splash/wet-surf surge + wind-driven rain curtain (-8 m/s)
        is_beach_or_ocean = spec.surface_type == "ocean"
        if is_beach_or_ocean:
            # +55 dB spike near DC (raindrop-roughened surf + wet radome/spray) + broad squall sheet
            dc_spike_db = (90.0 if spec.key == "point_mugu_beach" else 82.0) + cfg.link_budget_delta_db
            p_dc = np.exp(-0.5 * (v_grid / 0.85) ** 2)
            p_dc /= max(float(np.sum(p_dc)), 1e-12)
            sc_dc = np.sqrt((10.0 ** (dc_spike_db / 10.0)) / max(m * float(np.max(p_dc)), 1e-12))
            z_dc = (rng.standard_normal((n_r, m)) + 1j * rng.standard_normal((n_r, m))) / np.sqrt(2.0)
            out += np.fft.ifft(z_dc * (m * np.sqrt(p_dc)[None, :]), axis=1) * (sc_dc * r_prof * env_lin)[:, None]

            p_sq = np.exp(-0.5 * ((v_grid + 9.5) / 5.2) ** 2)
            p_sq /= max(float(np.sum(p_sq)), 1e-12)
            sc_sq = np.sqrt((10.0 ** ((44.0 + cfg.link_budget_delta_db) / 10.0)) / max(m * float(np.max(p_sq)), 1e-12))
            z_sq = (rng.standard_normal((n_r, m)) + 1j * rng.standard_normal((n_r, m))) / np.sqrt(2.0)
            out += np.fft.ifft(z_sq * (m * np.sqrt(p_sq)[None, :]), axis=1) * (sc_sq * r_prof * env_lin)[:, None]
            meta["active_confusers"].append(f"Heavy coastal rain squall (+55 dB beach clutter spike)")
        else:
            p_sq = np.exp(-0.5 * ((v_grid + 14.0) / 4.8) ** 2)
            p_sq /= max(float(np.sum(p_sq)), 1e-12)
            sc_sq = np.sqrt((10.0 ** ((38.0 + cfg.link_budget_delta_db) / 10.0)) / max(m * float(np.max(p_sq)), 1e-12))
            z_sq = (rng.standard_normal((n_r, m)) + 1j * rng.standard_normal((n_r, m))) / np.sqrt(2.0)
            out += np.fft.ifft(z_sq * (m * np.sqrt(p_sq)[None, :]), axis=1) * (sc_sq * r_prof * env_lin)[:, None]
            meta["active_confusers"].append("Heavy inland rain squall (+38 dB volume clutter)")
        meta["weather_cell"] = {"mode": "heavy_squall", "is_coastal": is_beach_or_ocean}

    # 4D. Wind-Turbine / Rotating Blade Flash (wideband +/- 68 m/s blade-tip Doppler flash)
    if cfg.enable_wind_turbine:
        turb_r = 4180.0 if (cfg.r_start_m <= 4180.0 <= cfg.r_end_m) else (cfg.r_start_m + 0.78 * (cfg.r_end_m - cfg.r_start_m))
        if cfg.r_start_m <= turb_r <= cfg.r_end_m:
            r_idx = int(np.argmin(np.abs(ranges_m - turb_r)))
            # Blade-tip Doppler spans +/- 65 m/s (flat wideband blade flash across ~45% of Doppler axis)
            freqs = np.fft.fftfreq(m, d=cfg.pri_s)
            v_grid = np.abs(freqs) * (cfg.wavelength_m / 2.0)
            blade_mask = v_grid <= 68.0
            b_psd = blade_mask.astype(np.float64)
            b_psd /= max(float(np.sum(b_psd)), 1e-12)
            target_blade_lin = 10.0 ** ((19.0 + cfg.link_budget_delta_db) / 10.0)
            scale_b = np.sqrt(target_blade_lin / max(m * float(np.max(b_psd)), 1e-12))
            z_b = (rng.standard_normal(m) + 1j * rng.standard_normal(m)) / np.sqrt(2.0)
            blade_sig = np.fft.ifft(z_b * (m * np.sqrt(b_psd))) * scale_b * env_lin[r_idx]
            out[r_idx, :] += blade_sig
            meta["active_confusers"].append(f"Wind-turbine blade flash ({turb_r/1e3:.2f} km, +/-68 m/s)")
    _ = lb_amp_scale

    return out, meta


def cfar_2d_variants(
    rdm_pow: np.ndarray,
    alpha_ca: float = 12.5,
    alpha_os: float = 16.0,
    alpha_go: float = 12.5,
    g_r: int = 1,
    g_d: int = 1,
    t_r: int = 3,
    t_d: int = 2,
    os_quantile: float = 0.75,
    min_power: float = 32.0,
) -> dict[str, list[dict[str, Any]]]:
    """Compare 2D CA-CFAR vs. OS-CFAR (75th quantile) vs. GO-CFAR (greatest-of 4 quadrants) with 3x3 NMS."""
    nr, nd = rdm_pow.shape
    p = rdm_pow.astype(np.float64)
    hr = g_r + t_r
    hd = g_d + t_d

    # Circular-wrap Doppler (periodic), clamp/reflect Range at edges
    p_pad = np.pad(p, ((hr, hr), (0, 0)), mode="edge")
    p_pad = np.pad(p_pad, ((0, 0), (hd, hd)), mode="wrap")

    # Pre-build reference window mask (excluding CUT & guard cells)
    win_h = 2 * hr + 1
    win_w = 2 * hd + 1
    rr_idx, dd_idx = np.meshgrid(np.arange(win_h) - hr, np.arange(win_w) - hd, indexing="ij")
    guard_mask = (np.abs(rr_idx) <= g_r) & (np.abs(dd_idx) <= g_d)
    ref_mask = ~guard_mask

    # Sliding window view -> (nr, nd, win_h, win_w)
    from numpy.lib.stride_tricks import sliding_window_view

    win = sliding_window_view(p_pad, (win_h, win_w))  # (nr, nd, win_h, win_w)
    refs = win[:, :, ref_mask]  # (nr, nd, n_ref)

    # 1. CA-CFAR (mean of all reference cells)
    est_ca = np.mean(refs, axis=2)
    # 2. OS-CFAR (75th-percentile order statistic -> immune to clutter spikes & nearby targets/spurs)
    k_idx = int(round(os_quantile * (refs.shape[2] - 1)))
    est_os = np.partition(refs, k_idx, axis=2)[:, :, k_idx]
    # 3. GO-CFAR (greatest-of leading/lagging range & left/right Doppler halves -> immune to clutter edges!)
    q_up = np.mean(win[:, :, :t_r, :], axis=(2, 3))
    q_dn = np.mean(win[:, :, win_h - t_r :, :], axis=(2, 3))
    q_lt = np.mean(win[:, :, :, :t_d], axis=(2, 3))
    q_rt = np.mean(win[:, :, :, win_w - t_d :], axis=(2, 3))
    est_go = np.maximum(np.maximum(q_up, q_dn), np.maximum(q_lt, q_rt))

    # 3x3 NMS mask
    p_nms = np.pad(p, ((1, 1), (0, 0)), mode="edge")
    p_nms = np.pad(p_nms, ((0, 0), (1, 1)), mode="wrap")
    win3 = sliding_window_view(p_nms, (3, 3))
    is_local_max = p >= np.max(win3, axis=(2, 3))

    out: dict[str, list[dict[str, Any]]] = {}
    for name, est, alpha in (("ca_cfar", est_ca, alpha_ca), ("os_cfar", est_os, alpha_os), ("go_cfar", est_go, alpha_go)):
        mask = is_local_max & (p >= min_power) & (p > alpha * np.maximum(est, 1.0))
        rs, ds = np.where(mask)
        out[name] = [
            {
                "range_bin": int(r),
                "doppler_bin": int(d),
                "cut_power": int(p[r, d]),
                "noise_est": int(max(1.0, est[r, d])),
            }
            for r, d in zip(rs, ds)
        ]
    return out


def cfar_2d_score_maps(
    rdm_pow: np.ndarray,
    g_r: int = 1,
    g_d: int = 1,
    t_r: int = 3,
    t_d: int = 2,
    os_quantile: float = 0.75,
) -> dict[str, np.ndarray]:
    """Return continuous `(N_r, M)` detection-statistic ratio maps for CA, GO, SO, and OS-CFAR.

    Uses the exact 3-sector split (`s_neg`, `s_mid`, `s_pos`) for GO and SO matching
    `rtl/radar_rf/sv_ca_cfar_2d.sv`, plus full 75th-percentile rank-order OS-CFAR.
    """
    from numpy.lib.stride_tricks import sliding_window_view

    p = np.asarray(rdm_pow, dtype=np.float64)
    hr = g_r + t_r
    hd = g_d + t_d
    p_pad = np.pad(p, ((hr, hr), (0, 0)), mode="edge")
    p_pad = np.pad(p_pad, ((0, 0), (hd, hd)), mode="wrap")

    win_h = 2 * hr + 1
    win_w = 2 * hd + 1
    rr_idx, dd_idx = np.meshgrid(np.arange(win_h) - hr, np.arange(win_w) - hd, indexing="ij")
    guard_mask = (np.abs(rr_idx) <= g_r) & (np.abs(dd_idx) <= g_d)
    ref_mask = ~guard_mask

    win = sliding_window_view(p_pad, (win_h, win_w))
    refs = win[:, :, ref_mask]

    # Exact 3-sector averages matching sv_ca_cfar_2d.sv (each sector = 18 cells for default 9x7)
    s_neg = np.mean(win[:, :, :, :t_d], axis=(2, 3))
    s_pos = np.mean(win[:, :, :, win_w - t_d :], axis=(2, 3))
    mid_cells_mask = ref_mask.copy()
    mid_cells_mask[:, :t_d] = False
    mid_cells_mask[:, win_w - t_d :] = False
    s_mid = np.mean(win[:, :, mid_cells_mask], axis=2)

    est_ca = np.mean(refs, axis=2)
    est_go = np.maximum(np.maximum(s_neg, s_mid), s_pos)
    est_so = np.minimum(np.minimum(s_neg, s_mid), s_pos)
    k_idx = int(round(os_quantile * (refs.shape[2] - 1)))
    est_os = np.partition(refs, k_idx, axis=2)[:, :, k_idx]

    return {
        "ca": p / np.maximum(est_ca, 1.0),
        "go": p / np.maximum(est_go, 1.0),
        "so": p / np.maximum(est_so, 1.0),
        "os": p / np.maximum(est_os, 1.0),
    }


def rdm_to_tbd_q10_64x64(rdm_u32: np.ndarray) -> np.ndarray:
    """Bit-exact match to A53 `publish_tbd_rdm_slice()`: 4x1 range max-pool + fftshift + Q6.10 norm."""
    arr = np.asarray(rdm_u32, dtype=np.float64)
    nr, nd = arr.shape
    if nr != 256 or nd != 64:
        # Pool gracefully to 64x64 if called on non-256x64 shape
        r_blk = max(1, nr // 64)
        d_blk = max(1, nd // 64)
        p64 = arr[: 64 * r_blk, : 64 * d_blk].reshape(64, r_blk, 64, d_blk).max(axis=(1, 3))
    else:
        p64 = arr.reshape(64, 4, 64).max(axis=1)
    p64 = np.roll(p64, 32, axis=1)
    mean_all = float(p64.mean())
    thresh = max(2.0 * mean_all, 4.0)
    bg = p64[p64 <= thresh]
    nf = max(float(bg.mean()) if bg.size > 0 else mean_all, 1.0)
    x = (np.log1p(p64 / nf) - 0.85) / 1.2
    return np.clip(np.round(x * 1024.0), -32768, 32767).astype(np.int16)


class AdaptiveClutterMapCFAR:
    """Slow-time exponential moving average per-(range, doppler) Clutter-Map CFAR.

    Absorbs stationary discrete reflectors, zero-Doppler walls, and fixed spurs into a
    causal per-cell background map M_k[r, d] = (1 - beta) * M_{k-1}[r, d] + beta * P_k[r, d]
    without widening the MTI blind-speed notch around v_r = 0.
    Uses censored updates (cells exceeding `censor_mult * M_{k-1}` do not pollute the map).
    """

    def __init__(
        self,
        shape: tuple[int, int] = (256, 64),
        beta: float = 0.125,
        censor_mult: float = 6.0,
        min_floor: float = 4.0,
    ) -> None:
        self.shape = (int(shape[0]), int(shape[1]))
        self.beta = float(beta)
        self.censor_mult = float(censor_mult)
        self.min_floor = float(min_floor)
        self.bg_map: np.ndarray | None = None
        self.updates: int = 0

    def reset(self) -> None:
        self.bg_map = None
        self.updates = 0

    def step(
        self,
        rdm_pow: np.ndarray,
        threshold: float = 10.0,
        min_power: float = 32.0,
        nms_en: bool = True,
    ) -> tuple[np.ndarray, list[dict[str, int]], np.ndarray]:
        """Score `rdm_pow` causally against M_{k-1}, emit detections, and update M_k."""
        from numpy.lib.stride_tricks import sliding_window_view

        p = np.asarray(rdm_pow, dtype=np.float64)
        if self.bg_map is None or self.bg_map.shape != p.shape:
            # Bootstrap background with first frame (median-clamped floor)
            self.bg_map = np.maximum(p.copy(), self.min_floor)
            self.updates = 1
            return np.ones_like(p), [], self.bg_map.copy()

        # Causal ratio score against previous background M_{k-1}
        bg_prev = np.maximum(self.bg_map, self.min_floor)
        score = p / bg_prev

        # Detect peaks exceeding threshold and min_power
        det_mask = (score > float(threshold)) & (p >= float(min_power))
        if nms_en:
            p_nms = np.pad(p, ((1, 1), (0, 0)), mode="edge")
            p_nms = np.pad(p_nms, ((0, 0), (1, 1)), mode="wrap")
            win3 = sliding_window_view(p_nms, (3, 3))
            det_mask = det_mask & (p >= np.max(win3, axis=(2, 3)))

        rs, ds = np.where(det_mask)
        dets = [
            {
                "range_bin": int(r),
                "doppler_bin": int(d),
                "cut_power": int(p[r, d]),
                "noise_est": int(max(1.0, bg_prev[r, d])),
            }
            for r, d in zip(rs, ds)
        ]

        # Censored EMA update: only non-target cells update M_k so moving/slow targets
        # don't self-mask into the learned clutter map.
        # During the first 4 warmup frames, update uncensored to lock onto clutter fast.
        if self.updates < 4:
            upd_mask = np.ones_like(p, dtype=bool)
        else:
            upd_mask = score <= self.censor_mult
        beta_eff = self.beta if self.updates >= 4 else max(self.beta, 0.35)
        self.bg_map = np.where(
            upd_mask,
            (1.0 - beta_eff) * self.bg_map + beta_eff * p,
            self.bg_map,
        )
        self.updates += 1
        return score, dets, bg_prev.copy()


def simulate_tower_clutter_cpi(
    site_key: str,
    el_deg: float,
    cfg: MonostaticRadarConfig | None = None,
    targets: Sequence[MovingTarget] = (),
    seed: int = 20261203,
    doppler_window: str = "hann",
) -> ClutterSimResult:
    """Simulate one full monostatic CPI with configurable Phases 1-4 clutter & front-end MTI/STC."""
    if cfg is None:
        cfg = MonostaticRadarConfig()
    rng = np.random.default_rng(seed)
    prof = load_site_profile(site_key)

    n_r = cfg.n_range
    m = cfg.m_pulses
    ranges_m = cfg.range_axis_m
    env_lin = monostatic_rolloff_envelope(cfg)
    env_db = 20.0 * np.log10(np.maximum(env_lin, 1e-6))

    # 1. Real-DEM clutter CNR & radial velocity per range bin
    cnr_db, clut_vel_mps, reflector_meta = compute_site_cnr_profile(prof, el_deg, cfg, rng)
    # When digital post-ADC RX blanking / DDC roll-off is active, apply the exact roll-off mask
    # AFTER Q1.15 ADC quantization so heavy ADC clipping never washes out the top/bottom RX edges
    # (and unclipped signals are not double-attenuated).
    env_pre = np.ones(n_r, dtype=np.float64) if cfg.enable_post_adc_rolloff else env_lin
    cnr_db_pre = (cnr_db - env_db) if cfg.enable_post_adc_rolloff else cnr_db

    win_d = make_slow_time_window(m, doppler_window)
    g_coh_d = float((np.sum(win_d) ** 2) / max(float(np.sum(win_d ** 2)), 1e-12))

    # DwellConfig energy & resolution scaling (exact 0.0 dB at default 10 us / 10 MHz!)
    tau_gain_db = 10.0 * np.log10(max(cfg.tau_tx_us, 0.5) / 10.0)
    bw_clutter_db = 10.0 * np.log10(10_000_000.0 / max(cfg.lfm_bw_hz, 1e5))
    cnr_lin = 10.0 ** ((cnr_db_pre + tau_gain_db + bw_clutter_db) / 10.0)
    clut_amp = np.sqrt(cnr_lin / g_coh_d)
    clut_phase0 = rng.uniform(0.0, 2.0 * np.pi, size=n_r)
    clut_c0 = clut_amp * np.exp(1j * clut_phase0)

    # Phase 3: Compound-Gaussian K-distribution heavy-tailed texture
    eff_nu = cfg.k_dist_shape_nu
    if cfg.enable_k_dist and (eff_nu is None or eff_nu <= 0):
        eff_nu = {"ocean": 0.9, "urban": 1.6, "airfield": 3.2}.get(prof.spec.surface_type, 2.0)
    if (cfg.enable_k_dist or cfg.k_dist_shape_nu is not None) and eff_nu is not None and eff_nu > 0:
        if cfg.static_texture_seed is not None and prof.spec.surface_type != "ocean":
            tex_rng = np.random.default_rng(int(cfg.static_texture_seed))
            tex_gamma = tex_rng.gamma(shape=eff_nu, scale=1.0 / eff_nu, size=n_r)
        else:
            tex_gamma = rng.gamma(shape=eff_nu, scale=1.0 / eff_nu, size=n_r)
        clut_c0 *= np.sqrt(tex_gamma)

    # Build slow-time clutter matrix (N_r, M) using physical Doppler convention fd = -2 * v_r / lambda
    t_m = np.arange(m, dtype=np.float64) * cfg.pri_s
    fd_clut = -2.0 * clut_vel_mps / cfg.wavelength_m
    clut_rc = clut_c0[:, None] * np.exp(1j * 2.0 * np.pi * fd_clut[:, None] * t_m[None, :])

    # Phase 2: Billingsley foliage / sea-wave ICM + coherent mast sway
    clut_rc = _apply_phase2_icm_and_sway(clut_rc, prof.spec.surface_type, cfg, rng)

    # Phase 1: Range-correlated LO phase noise (-92 dBc/Hz @ 10 kHz default)
    phi_lo = _synthesize_leeson_phase_noise(ranges_m, cfg, rng)
    clut_rc = clut_rc * np.exp(1j * phi_lo)

    # Phase 1: Symmetric center-stripe modulation (T/R PSU / HPA ripple spurs)
    clut_rc = _apply_symmetric_modulation(clut_rc, cfg, rng)

    # Phase 4: 2nd-trip folded DEM clutter, road vehicles, weather cell, wind turbine
    conf_rc, conf_meta = _synthesize_phase4_confusers(prof, el_deg, cfg, env_pre, g_coh_d, rng)

    # Inject moving targets (physical Doppler fd = -2 * v_r / lambda, LFM range PSF width = c/(2*B))
    # Targets beyond R_ua fold modulo R_ua into the unambiguous RX window [r_start_m, r_end_m]
    tgt_rc = np.zeros((n_r, m), dtype=np.complex128)
    psf_bins = cfg.range_res_m / max(cfg.range_bin_m, 1e-3)
    for tgt in targets:
        r_fold = tgt.range_m % cfg.r_ua_m if tgt.range_m > cfg.r_ua_m else tgt.range_m
        if r_fold < cfg.r_start_m or r_fold > cfg.r_end_m:
            continue
        r_f = (r_fold - cfg.r_start_m) / cfg.range_bin_m
        r0 = int(np.floor(r_f))
        frac = r_f - r0
        a_tgt = np.sqrt((10.0 ** (tgt.snr_db / 10.0)) / g_coh_d)
        fd_tgt = -2.0 * tgt.vel_mps / cfg.wavelength_m
        ph0 = float(rng.uniform(0.0, 2.0 * np.pi))
        tone = a_tgt * np.exp(1j * (2.0 * np.pi * fd_tgt * t_m + ph0))
        if psf_bins <= 1.25:
            for idx, w in ((r0, 1.0 - frac), (r0 + 1, frac)):
                if 0 <= idx < n_r and w > 0.0:
                    tgt_rc[idx, :] += w * env_pre[idx] * tone
        else:
            half_span = min(16, int(math.ceil(1.6 * psf_bins)))
            idxs = np.arange(max(0, r0 - half_span), min(n_r, r0 + half_span + 1))
            sigma_b = max(0.45 * psf_bins, 0.5)
            w_psf = np.exp(-0.5 * ((idxs - r_f) / sigma_b) ** 2)
            w_psf /= max(float(np.linalg.norm(w_psf)), 1e-9)
            tgt_rc[idxs, :] += (w_psf * env_pre[idxs])[:, None] * tone[None, :]

    # Complex thermal AWGN
    noise_rc = (rng.standard_normal((n_r, m)) + 1j * rng.standard_normal((n_r, m))) / np.sqrt(2.0)
    noise_rc *= env_pre[:, None]

    # Total range-compressed complex matrix (N_r, M)
    x_rc = clut_rc + conf_rc + tgt_rc + noise_rc

    # Optional Front-End Pre-FFT 3-Pulse Binomial MTI Canceller (before Q1.15 packing & Doppler FFT!)
    # Circular 3-pulse difference y[m] = (x[m] - 2*x[m-1] + x[m-2]) / sqrt(6) preserves unit white-noise
    # variance while applying >45 dB stationary notch at v_r = 0!
    mti_clutter_cancel_db = 0.0
    if cfg.enable_pre_fft_mti:
        pre_p = float(np.mean(np.abs(clut_rc) ** 2))
        x_rc = (x_rc - 2.0 * np.roll(x_rc, 1, axis=1) + np.roll(x_rc, 2, axis=1)) / np.sqrt(6.0)
        clut_post = (clut_rc - 2.0 * np.roll(clut_rc, 1, axis=1) + np.roll(clut_rc, 2, axis=1)) / np.sqrt(6.0)
        post_p = float(np.mean(np.abs(clut_post) ** 2))
        mti_clutter_cancel_db = round(10.0 * np.log10(max(pre_p, 1e-12) / max(post_p, 1e-12)), 2)

    # Convert to fast-time Q1.15 baseband I/Q for live ZUBoard 1CG AXI-DMA MM2S playback
    x_fast = np.fft.ifft(x_rc, axis=0) * np.sqrt(n_r)
    scale_lsb = cfg.adc_noise_rms_lsb * np.sqrt(2.0)
    x_fast_lsb = x_fast * scale_lsb

    peak_lsb_unclipped = float(max(np.max(np.abs(x_fast_lsb.real)), np.max(np.abs(x_fast_lsb.imag))))
    agc_atten_db = 0.0
    engage_stc = bool(cfg.enable_stc_agc) or (bool(cfg.auto_stc_clip_guard) and peak_lsb_unclipped > 0.85 * 32767.0)
    if engage_stc:
        target_peak = cfg.agc_target_peak_frac * 32767.0
        if peak_lsb_unclipped > target_peak:
            gain = target_peak / peak_lsb_unclipped
            x_fast_lsb = x_fast_lsb * gain
            scale_lsb = scale_lsb * gain
            agc_atten_db = round(-20.0 * np.log10(gain), 2)

    clip_mask = (np.abs(x_fast_lsb.real) > 32767.0) | (np.abs(x_fast_lsb.imag) > 32767.0)
    adc_clip_pct = float(np.mean(clip_mask) * 100.0)

    iq_i = np.clip(np.round(x_fast_lsb.real), -32768, 32767).astype(np.int16)
    iq_q = np.clip(np.round(x_fast_lsb.imag), -32768, 32767).astype(np.int16)
    iq_q15 = (iq_i.astype(np.float64) + 1j * iq_q.astype(np.float64)) / max(scale_lsb, 1e-9)

    # Compute Range-Compressed cube & apply digital post-ADC RX blanking / DDC roll-off mask
    # so top & bottom RX window edges roll off cleanly even when the front-end ADC clips heavily!
    x_rc_q = np.fft.fft(iq_q15, axis=0) / np.sqrt(n_r)
    reproject_fast = False
    if cfg.enable_post_adc_rolloff and cfg.rolloff_depth_db > 0.0:
        x_rc_q = x_rc_q * env_lin[:, None]
        reproject_fast = True

    pm_notch_diag: dict[str, Any] | None = None
    if cfg.enable_pm_spur_notch:
        from model.radar_clutter_mitigation import PmSpurNotchConfig, apply_conjugate_phase_pm_notch

        pm_res = apply_conjugate_phase_pm_notch(x_rc_q, cfg=PmSpurNotchConfig(prf_hz=cfg.prf_hz))
        x_rc_q = pm_res.x_rc_clean
        reproject_fast = True
        pm_notch_diag = {
            "engaged": pm_res.notch_engaged,
            "n_clutter_gates_used": pm_res.n_clutter_gates_used,
            "n_spurs_notched": len(pm_res.detected_spurs),
            "spur_suppression_db": pm_res.spur_suppression_db,
            "detected_spurs": [
                {
                    "freq_hz": s.freq_hz,
                    "beta_rad": s.beta_rad,
                    "balance_db": s.balance_db,
                    "product_phase_deg": s.product_phase_deg,
                    "pm_fraction": s.pm_fraction,
                    "prominence_db": s.prominence_db,
                }
                for s in pm_res.detected_spurs
            ],
        }

    if reproject_fast:
        # Re-project mitigated/masked range-compressed baseband back to fast-time Q1.15 for FPGA PL MM2S
        x_fast_post = np.fft.ifft(x_rc_q, axis=0) * np.sqrt(n_r)
        iq_i = np.clip(np.round(x_fast_post.real * scale_lsb), -32768, 32767).astype(np.int16)
        iq_q = np.clip(np.round(x_fast_post.imag * scale_lsb), -32768, 32767).astype(np.int16)
        iq_q15 = x_fast_post

    iq_i_pm = iq_i.T.reshape(-1).astype(np.uint16).astype(np.uint32)
    iq_q_pm = iq_q.T.reshape(-1).astype(np.uint16).astype(np.uint32)
    packed_u32 = (iq_q_pm << 16) | iq_i_pm

    # Compute Range-Doppler Map (reverse Doppler columns so X-axis is ascending v_r = -fd*lambda/2)
    rdm_c = np.fft.fftshift(np.fft.fft(x_rc_q * win_d[None, :], axis=1), axes=1)[:, ::-1]
    rdm_pow = np.abs(rdm_c) ** 2
    noise_pow_ref = float(np.sum(win_d ** 2))
    rdm_db = 10.0 * np.log10(np.maximum(rdm_pow / noise_pow_ref, 1e-12))

    # Diagnostics
    vel_axis = cfg.velocity_mps_axis
    dop_axis = -vel_axis * (2.0 / cfg.wavelength_m)
    dc_col = int(np.argmin(np.abs(vel_axis)))
    p95_dc_cnr_db = float(np.percentile(rdm_db[:, dc_col], 95))
    mid_mask = (np.arange(n_r) >= int(0.12 * n_r)) & (np.arange(n_r) <= int(0.88 * n_r))
    far_dop_mask = np.abs(dop_axis) >= min(6_000.0, 0.25 * cfg.prf_hz)
    if not np.any(far_dop_mask):
        far_dop_mask = np.ones_like(dop_axis, dtype=bool)
    peak_clut_bin = int(np.argmax(cnr_db))
    peak_cnr_db = float(cnr_db[peak_clut_bin])
    stripe_floor_db = float(np.median(rdm_db[peak_clut_bin, far_dop_mask]))
    clean_bins = np.where(mid_mask & (cnr_db < 45.0))[0]
    clean_floor_db = float(np.median(rdm_db[clean_bins][:, far_dop_mask])) if clean_bins.size > 0 else 0.0
    bins_gt_65db = int(np.sum(cnr_db >= 65.0))
    mod_alias_hz = abs(((cfg.mod_freq_hz + 0.5 * cfg.prf_hz) % cfg.prf_hz) - 0.5 * cfg.prf_hz)
    pos_spur_idx = int(np.argmin(np.abs(dop_axis - mod_alias_hz)))
    neg_spur_idx = int(np.argmin(np.abs(dop_axis + mod_alias_hz)))
    spur_pos_db = float(rdm_db[peak_clut_bin, pos_spur_idx])
    spur_neg_db = float(rdm_db[peak_clut_bin, neg_spur_idx])
    r_hor_km = math.sqrt(2.0 * R_EFF_M * max(prof.radar_abs_alt_m, 2.0)) / 1000.0
    n_clut_amb = max(0, int(math.ceil((r_hor_km * 1000.0) / max(cfg.r_ua_m, 100.0))) - 1)
    n_tgt_amb_180 = max(0, int(math.ceil(180_000.0 / max(cfg.r_ua_m, 100.0))) - 1)
    trip2_pk = conf_meta.get("second_trip_peak_cnr_db")
    first_trip_dom_db = round(peak_cnr_db - float(trip2_pk), 1) if trip2_pk is not None else None

    diagnostics = {
        "site_key": site_key,
        "el_deg": round(el_deg, 2),
        "prf_khz": round(cfg.prf_hz / 1e3, 2),
        "mod_alias_khz": round(mod_alias_hz / 1e3, 3),
        "tau_tx_us": cfg.tau_tx_us,
        "r_blind_km": round(cfg.r_blind_m / 1e3, 3),
        "r_start_km": round(cfg.r_start_m / 1e3, 3),
        "r_end_km": round(cfg.r_end_m / 1e3, 3),
        "p95_dc_cnr_db": round(p95_dc_cnr_db, 1),
        "radar_horizon_km": round(r_hor_km, 1),
        "n_clutter_ambiguities": int(n_clut_amb),
        "n_target_ambiguities_180km": int(n_tgt_amb_180),
        "first_trip_dominance_db": first_trip_dom_db,
        "lo_pn_10khz_dbc_hz": cfg.lo_pn_10khz_dbc_hz,
        "lo_pn_model": cfg.lo_pn_model,
        "lo_stalo_filter_bw_hz": cfg.lo_stalo_filter_bw_hz,
        "lo_vib_g_rms": cfg.lo_vib_g_rms,
        "lo_rms_phase_mrad": round(float(np.std(phi_lo[peak_clut_bin])) * 1e3, 3),
        "peak_cnr_db": round(peak_cnr_db, 2),
        "peak_clutter_range_km": round(float(ranges_m[peak_clut_bin]) / 1e3, 3),
        "bins_above_65db_cnr": bins_gt_65db,
        "peak_bin_haze_floor_db": round(stripe_floor_db, 2),
        "clean_thermal_floor_db": round(clean_floor_db, 2),
        "haze_lift_db": round(stripe_floor_db - clean_floor_db, 2),
        "spur_pos_db": round(spur_pos_db, 2),
        "spur_neg_db": round(spur_neg_db, 2),
        "adc_peak_lsb_unclipped": round(peak_lsb_unclipped, 1),
        "adc_clip_pct": round(adc_clip_pct, 3),
        "agc_atten_db": agc_atten_db,
        "pre_fft_mti_cancel_db": mti_clutter_cancel_db,
        "pm_spur_notch": pm_notch_diag,
        "icm_sway_enabled": cfg.enable_icm_sway,
        "k_dist_nu": eff_nu if cfg.enable_k_dist else None,
        "confusers": conf_meta,
        "reflectors_in_window": reflector_meta,
    }

    return ClutterSimResult(
        site_key=site_key,
        el_deg=el_deg,
        cfg=cfg,
        range_axis_m=ranges_m,
        vel_axis_mps=vel_axis,
        doppler_axis_hz=dop_axis,
        rdm_power_db_rel_noise=rdm_db,
        cnr_profile_db=cnr_db,
        rolloff_envelope_db=env_db,
        iq_fast_slow_c64=iq_q15.astype(np.complex64),
        iq_i_pulse_major=np.ascontiguousarray(iq_i.T),
        iq_q_pulse_major=np.ascontiguousarray(iq_q.T),
        iq_packed_u32_pulse_major=packed_u32,
        diagnostics=diagnostics,
    )


# ---------------------------------------------------------------------------
# Analytical RF / Oscillator / PSU-HPA / STC-ADC Artifact Budget & Inverter
# ---------------------------------------------------------------------------


@dataclass
class RfHardwareBudgetParams:
    """Physical RF, oscillator, PSU/HPA, vibration & STC/ADC hardware knobs.

    Maps 1:1 to `MonostaticRadarConfig` and datasheet parameters so engineers can
    diagnose the three canonical RDM clutter artifacts (horizontal phase-noise
    stripes, widened DC skirt, symmetric modulation copies) plus ADC SFDR /
    clipping splatter, and invert target performance into hardware requirements.
    """

    # Waveform & clutter reflector geometry
    fc_hz: float = 16.5e9
    prf_hz: float = 30_000.0
    tau_tx_us: float = 10.0
    m_pulses: int = 128
    n_range: int = 256
    range_km: float = 2.0
    peak_cnr_db: float = 75.0
    doppler_window: str = "blackman_harris"  # "blackman_harris", "hann", "taylor", "rect"

    # Master STALO / LO phase noise (Doerry SAND2018-3614 Figs. 10 & 12)
    lo_pn_10khz_dbc_hz: float = -92.0
    lo_pn_corner_hz: float = 1_500.0
    lo_pn_white_floor_offset_db: float = -3.0
    lo_stalo_filter_bw_hz: float = 20_000.0
    lo_stalo_filter_order: int = 2
    lo_pn_tx_unique_10khz_dbc_hz: float = -200.0  # <= -190 disables non-common TX/LO branch

    # Platform vibration & mechanical / intrinsic clutter motion (DC skirt)
    lo_vib_g_rms: float = 0.0
    lo_g_sens_ppb_per_g: float = 0.91
    lo_vib_isolator_fn_hz: float = 0.0  # <= 0 means rigid mount (Eq. 86)
    lo_vib_isolator_q: float = 2.0
    wind_mps: float = 0.0
    mast_sway_mps: float = 0.0

    # Symmetric modulation copies (PSU/HPA switching ripple or PLL reference spur)
    mod_freq_hz: float = 62_800.0
    psu_ripple_mv_pp: float = 50.0  # Drain supply ripple before regulator PSRR (mV pp)
    psu_psrr_db: float = 6.0  # Regulator / filter PSRR at mod_freq_hz (dB)
    hpa_phase_push_deg_per_v: float = 57.7  # HPA phase-pushing sensitivity (deg/V) -> -44.0 dBc default
    mod_2nd_harmonic_ratio_db: float = -11.0  # 2nd harmonic relative to fundamental (-55.0 dBc default)
    mod_path: str = "hpa_noncommon"  # "hpa_noncommon" (no RC cancel) or "stalo_common" (4*sin^2 cancel)

    # STC vs. AGC & ADC dynamic range / SFDR / hard clipping
    adc_bits: int = 16
    adc_noise_rms_lsb: float = 200.0  # Pre-STC per-axis thermal noise loading at ADC (Q1.15 LSB RMS)
    adc_sfdr_dbc: float = 78.0  # Linear ADC datasheet SFDR below full scale (dBc)
    stc_mode: str = "manual"  # "off", "manual", "auto_stc", "fixed_agc"
    stc_atten_db: float = 0.0  # Manual STC or Fixed AGC attenuation before ADC (dB)
    lna_gain_db: float = 22.0  # LNA gain ahead of IF STC attenuator (dB)
    lna_nf_db: float = 2.5  # LNA noise figure (dB)
    clutter_wall_bins_eff: float = 12.0  # Equivalent bright clutter bins summing in fast time

    # Detection & requirements targets
    mti_notch_mps: float = 8.0
    cfar_thresh_db: float = 13.0
    req_max_haze_lift_db: float = 1.0
    req_max_spur_above_floor_db: float = 10.0
    req_min_adc_headroom_db: float = 6.0


def _bessel_jn_series(n: int, x: float) -> float:
    """Exact converging power series for Bessel J_n(x), matching client-side JS."""
    half = 0.5 * float(x)
    total = 0.0
    for r in range(16):
        term = ((-1.0) ** r) * (half ** (2 * r + n)) / (math.factorial(r) * math.factorial(r + n))
        total += term
        if abs(term) < 1e-16 * max(1.0, abs(total)):
            break
    return total


def _make_window_exact(m: int, window_name: str) -> np.ndarray:
    """Deterministic closed-form window matching client-side JS bit-for-bit."""
    w = str(window_name).lower().strip()
    n = int(m)
    idx = np.arange(n, dtype=np.float64)
    if w in ("blackman_harris", "blackman-harris", "bh4"):
        ang = 2.0 * np.pi * idx / max(n - 1, 1)
        return 0.35875 - 0.48829 * np.cos(ang) + 0.14128 * np.cos(2.0 * ang) - 0.01168 * np.cos(3.0 * ang)
    if w == "hann":
        ang = 2.0 * np.pi * idx / max(n - 1, 1)
        return 0.5 - 0.5 * np.cos(ang)
    if w == "hamming":
        ang = 2.0 * np.pi * idx / max(n - 1, 1)
        return 0.54 - 0.46 * np.cos(ang)
    if w in ("rect", "rectangular", "boxcar", "none"):
        return np.ones(n, dtype=np.float64)
    # Default: Taylor(nbar=6, sll=35.0) closed-form cosine series matching scipy.signal.windows.taylor
    nbar = 6
    sll = 35.0
    b = 10.0 ** (sll / 20.0)
    a = math.acosh(b) / math.pi
    s2 = (nbar ** 2) / (a * a + (nbar - 0.5) ** 2)
    fm = np.zeros(nbar - 1, dtype=np.float64)
    for k in range(1, nbar):
        num = 1.0
        den = 1.0
        for j in range(1, nbar):
            num *= 1.0 - (k * k) / (s2 * (a * a + (j - 0.5) ** 2))
            if j != k:
                den *= 1.0 - (k * k) / (j * j)
        fm[k - 1] = ((-1.0) ** (k + 1)) * num / (2.0 * den)
    win = np.ones(n, dtype=np.float64)
    for k in range(1, nbar):
        win += 2.0 * fm[k - 1] * np.cos(2.0 * np.pi * k * (idx - 0.5 * (n - 1)) / n)
    return win


def _wrap_prf_signed(freq_hz: float, prf_hz: float) -> float:
    """Wrap continuous frequency into [-PRF/2, +PRF/2)."""
    return ((float(freq_hz) + 0.5 * prf_hz) % prf_hz) - 0.5 * prf_hz


def _build_budget_cfg(p: RfHardwareBudgetParams) -> MonostaticRadarConfig:
    """Construct matching MonostaticRadarConfig from RfHardwareBudgetParams."""
    has_nc = p.lo_pn_tx_unique_10khz_dbc_hz > -190.0
    return MonostaticRadarConfig(
        fc_hz=p.fc_hz,
        prf_hz=p.prf_hz,
        tau_tx_us=p.tau_tx_us,
        n_range=p.n_range,
        m_pulses=p.m_pulses,
        lo_pn_10khz_dbc_hz=p.lo_pn_10khz_dbc_hz,
        lo_pn_corner_hz=p.lo_pn_corner_hz,
        lo_pn_white_floor_offset_db=p.lo_pn_white_floor_offset_db,
        lo_pn_model="doerry_fig12" if has_nc else "doerry_fig10",
        lo_stalo_filter_bw_hz=p.lo_stalo_filter_bw_hz,
        lo_stalo_filter_order=p.lo_stalo_filter_order,
        lo_pn_tx_unique_10khz_dbc_hz=p.lo_pn_tx_unique_10khz_dbc_hz if has_nc else None,
        lo_vib_g_rms=p.lo_vib_g_rms,
        lo_g_sens_ppb_per_g=p.lo_g_sens_ppb_per_g,
        lo_vib_isolator_fn_hz=p.lo_vib_isolator_fn_hz if p.lo_vib_isolator_fn_hz > 0.0 else None,
        lo_vib_isolator_q=p.lo_vib_isolator_q,
        mod_spur_enable=True,
        mod_freq_hz=p.mod_freq_hz,
        adc_noise_rms_lsb=p.adc_noise_rms_lsb,
        wind_mps=p.wind_mps,
        mast_sway_mps=p.mast_sway_mps,
        enable_icm_sway=(p.wind_mps > 0.0 or p.mast_sway_mps > 0.0),
    )


def evaluate_rf_artifact_budget(params: RfHardwareBudgetParams) -> dict[str, Any]:
    """Evaluate exact closed-form 1D Doppler artifact budget & hardware KPIs.

    All spectral curves are returned in **target-referred dB relative to ideal
    unclipped thermal noise (0 dB)** so STC NF penalties, Bussgang ADC clipping
    compression (1/alpha), clipping splatter, phase-noise haze, DC skirt, window
    leakage, symmetric spurs, and ADC SFDR spurs sit on one consistent scale.
    """
    p = params
    cfg = _build_budget_cfg(p)
    m = int(p.m_pulses)
    df = p.prf_hz / m
    lam = C_MPS / p.fc_hz
    tau_s = 2.0 * (p.range_km * 1000.0) / C_MPS
    tau_tx_s = max(p.tau_tx_us * 1e-6, 1e-9)
    f_min = max(df, 10.0)

    # 1. Slow-time window DFT |W[k]|^2 / |W[0]|^2 (unshifted FFT order k = 0..M-1)
    win = _make_window_exact(m, p.doppler_window)
    w_sum = float(np.sum(win))
    w_sum2 = float(np.sum(win ** 2))
    g_coh = (w_sum * w_sum) / max(w_sum2, 1e-12)
    enbw_bins = m / g_coh
    enbw_hz = enbw_bins * df
    w_fft = np.fft.fft(win)
    w_norm2 = (np.abs(w_fft) ** 2) / max(float(np.abs(w_fft[0]) ** 2), 1e-24)

    def _circ_conv_w(spec_unshifted: np.ndarray) -> np.ndarray:
        """Exact circular convolution sum_q spec[q] * |W[(k - q) mod M]|^2 / |W[0]|^2."""
        return np.fft.ifft(np.fft.fft(spec_unshifted) * np.fft.fft(w_norm2)).real

    # 2. Decomposed Doerry SAND2018-3614 folded video phase-noise PSD (rad^2/Hz)
    freqs = np.fft.fftfreq(m, d=1.0 / p.prf_hz)
    n_max = _num_fold_blocks(cfg)
    l_10k_lin = 10.0 ** (p.lo_pn_10khz_dbc_hz / 10.0)
    white_frac = 10.0 ** (p.lo_pn_white_floor_offset_db / 10.0)
    slope_frac = max(0.05, 1.0 - white_frac)
    cap_lin = 10.0 ** (-42.0 / 10.0)
    has_nc = p.lo_pn_tx_unique_10khz_dbc_hz > -190.0

    psd_lo_broad = np.zeros(m, dtype=np.float64)  # Broadband (1/f^2 + white + n!=0 folded)
    psd_lo_flicker = np.zeros(m, dtype=np.float64)  # Close-in n=0 1/f^3 flicker skirt
    psd_lo_nc = np.zeros(m, dtype=np.float64)  # Non-common TX/LO (no 4*sin^2 cancel!)
    psd_vib = np.zeros(m, dtype=np.float64)  # Doerry Sec. 2.10 vibration skirt

    for n in range(-n_max, n_max + 1):
        fn = freqs + n * p.prf_hz
        fa = np.abs(fn)
        wr2 = eval_range_matched_filter_w(fa, tau_tx_s, "rect") ** 2
        if not np.any(wr2 > 0.0):
            continue
        hc2 = eval_stalo_filter_h2(fa, p.lo_stalo_filter_bw_hz, p.lo_stalo_filter_order)
        filt2 = wr2 * hc2
        if not np.any(filt2 > 1e-12):
            continue
        rc4 = 4.0 * (np.sin(np.pi * fa * tau_s) ** 2)
        f_eff = np.maximum(fa, max(f_min, 1.0))

        # Exact split of eval_leeson_psd into broadband (white + 1/f^2) vs 1/f^3 flicker
        s_total_uncap = l_10k_lin * (
            white_frac + slope_frac * (10_000.0 / f_eff) ** 2 + 0.12 * (p.lo_pn_corner_hz / f_eff) ** 3
        )
        s_total = np.minimum(s_total_uncap, cap_lin)
        s_flick_raw = l_10k_lin * 0.12 * (p.lo_pn_corner_hz / f_eff) ** 3
        flick_ratio = np.where(s_total_uncap > 0.0, s_flick_raw / s_total_uncap, 0.0)
        s_flick = s_total * flick_ratio
        s_broad = s_total * (1.0 - flick_ratio)

        if n == 0:
            psd_lo_flicker += filt2 * rc4 * s_flick
            psd_lo_broad += filt2 * rc4 * s_broad
        else:
            # All folded higher-Nyquist zones land as wideband horizontal haze
            psd_lo_broad += filt2 * rc4 * s_total

        s_v = eval_vibration_phase_noise_psd(fa, cfg)
        psd_vib += filt2 * rc4 * s_v

        if has_nc:
            s_nc = eval_leeson_psd(
                fa,
                p.lo_pn_tx_unique_10khz_dbc_hz,
                p.lo_pn_corner_hz,
                p.lo_pn_white_floor_offset_db,
                f_min_hz=f_min,
            )
            psd_lo_nc += filt2 * s_nc

    psd_lo_broad[0] = 0.0
    psd_lo_flicker[0] = 0.0
    psd_lo_nc[0] = 0.0
    psd_vib[0] = 0.0
    psd_pn_total = psd_lo_broad + psd_lo_flicker + psd_lo_nc + psd_vib
    sigma_phi_rad = math.sqrt(max(0.0, float(np.sum(psd_pn_total) * df)))

    # 3. Clutter carrier power & STC / AGC / ADC loading + Friis NF + Bussgang clipping
    cnr_lin = 10.0 ** (p.peak_cnr_db / 10.0)
    a_c = math.sqrt(cnr_lin / g_coh)  # Range-compressed clutter amplitude (noise std = 1)
    # Fast-time complex variance before ADC (1.0 thermal + K_eff/N_r * a_c^2 clutter wall)
    k_eff = max(1.0, float(p.clutter_wall_bins_eff))
    n_r = max(16, int(p.n_range))
    var_c_fast_pre = 1.0 + (k_eff / n_r) * (a_c ** 2)
    scale_lsb_base = float(p.adc_noise_rms_lsb) * math.sqrt(2.0)
    v_fs = float((1 << (max(8, int(p.adc_bits)) - 1)) - 1)
    # Nominal 3-sigma fast-time peak before STC (for Auto-STC & headroom calculation)
    sigma_axis_pre = math.sqrt(0.5 * var_c_fast_pre) * scale_lsb_base
    peak_est_pre = 3.0 * sigma_axis_pre

    stc_mode = str(p.stc_mode).lower().strip()
    if stc_mode == "off":
        atten_db = 0.0
    elif stc_mode == "auto_stc":
        # Keep peak <= 42% full scale (-7.5 dBFS), matching MonostaticRadarConfig.agc_target_peak_frac
        target_pk = 0.42 * v_fs
        atten_db = max(0.0, 20.0 * math.log10(max(peak_est_pre, 1e-9) / target_pk))
    else:
        atten_db = max(0.0, float(p.stc_atten_db))

    g_atten = 10.0 ** (-atten_db / 20.0)
    # Friis noise-figure shift when STC/AGC sits after the LNA (IF STC)
    f_lna = 10.0 ** (p.lna_nf_db / 10.0)
    g_lna = 10.0 ** (p.lna_gain_db / 10.0)
    l_stc = 10.0 ** (atten_db / 10.0)
    f_eff_ratio = 1.0 + (l_stc - 1.0) / max(g_lna * f_lna, 1e-6)
    stc_nf_penalty_db = 10.0 * math.log10(f_eff_ratio)
    # Far-range sensitivity penalty: STC drops to 0 dB at long range, whereas Fixed AGC keeps atten_db everywhere!
    far_range_agc_penalty_db = stc_nf_penalty_db if stc_mode == "fixed_agc" else 0.0

    # Post-STC ADC per-axis signal + thermal RMS
    noise_rms_post = float(p.adc_noise_rms_lsb) * g_atten * math.sqrt(f_eff_ratio)
    sigma_axis_post = math.sqrt(
        (noise_rms_post ** 2) + 0.5 * (k_eff / n_r) * (a_c ** 2) * (scale_lsb_base * g_atten) ** 2
    )
    peak_est_post = 3.0 * sigma_axis_post
    adc_loading_dbfs = 20.0 * math.log10(max(peak_est_post, 1e-9) / v_fs)
    adc_headroom_db = -adc_loading_dbfs

    # Exact Bussgang binary-gate hard-clipping stats (verified <= 0.22 dB vs Monte Carlo!)
    z_clip = (v_fs / max(sigma_axis_post, 1e-9)) / math.sqrt(2.0)
    bussgang_alpha = math.erf(z_clip)
    erfc_z = math.erfc(z_clip)
    adc_clip_pct = (1.0 - (1.0 - erfc_z) ** 2) * 100.0
    alpha_safe = max(bussgang_alpha, 1e-4)

    # Quantization floor relative to post-STC thermal noise per axis (sigma_q^2 = 1/12 LSB^2)
    quant_ratio = (1.0 / 12.0) / max(noise_rms_post ** 2, 1e-12)
    # Target-referred effective thermal + quantization floor (divided by alpha^2 -> 1/alpha compression!)
    thermal_eff_lin = (f_eff_ratio / alpha_safe) * (1.0 + quant_ratio)
    clip_snr_loss_db = -10.0 * math.log10(alpha_safe)
    quant_floor_db = 10.0 * math.log10(max(quant_ratio * f_eff_ratio / alpha_safe, 1e-12))

    # 4. Symmetric modulation copies (PSU/HPA ripple -> Jacobi-Anger J_k(beta))
    v_eff_pk = (0.5 * p.psu_ripple_mv_pp * 1e-3) * (10.0 ** (-p.psu_psrr_db / 20.0))
    beta1_raw = (math.pi / 180.0) * p.hpa_phase_push_deg_per_v * v_eff_pk
    if str(p.mod_path).lower().strip() == "stalo_common":
        rc_mod1 = abs(2.0 * math.sin(math.pi * p.mod_freq_hz * tau_s))
        rc_mod2 = abs(2.0 * math.sin(math.pi * 2.0 * p.mod_freq_hz * tau_s))
    else:
        rc_mod1 = 1.0
        rc_mod2 = 1.0
    beta1 = beta1_raw * rc_mod1
    beta2_raw = beta1_raw * (10.0 ** (p.mod_2nd_harmonic_ratio_db / 20.0))
    beta2 = beta2_raw * rc_mod2

    j0_b1 = _bessel_jn_series(0, beta1)
    j1_b1 = _bessel_jn_series(1, beta1)
    j2_b1 = _bessel_jn_series(2, beta1)
    j1_b2 = _bessel_jn_series(1, beta2)
    spur1_lin = (j1_b1 / max(abs(j0_b1), 1e-12)) ** 2
    # 2nd harmonic combines Bessel J_2(beta1) + direct 2nd-harmonic PSU ripple J_1(beta2)
    spur2_lin = ((abs(j2_b1) + abs(j1_b2)) / max(abs(j0_b1), 1e-12)) ** 2
    spur1_dbc = 10.0 * math.log10(max(spur1_lin, 1e-20))
    spur2_dbc = 10.0 * math.log10(max(spur2_lin, 1e-20))
    carrier_attn = (j0_b1 ** 2) * math.exp(-min(sigma_phi_rad ** 2, 10.0))

    # Aliased spur frequencies & fractional-bin windowed Dirichlet response
    f_alias1 = abs(_wrap_prf_signed(p.mod_freq_hz, p.prf_hz))
    f_alias2 = abs(_wrap_prf_signed(2.0 * p.mod_freq_hz, p.prf_hz))
    f_alias3 = abs(_wrap_prf_signed(3.0 * p.mod_freq_hz, p.prf_hz))
    v_alias1 = 0.5 * lam * f_alias1
    v_alias2 = 0.5 * lam * f_alias2

    def _window_at_freq(f_target_hz: float) -> np.ndarray:
        """Exact |W(f - f_target)|^2 / |W(0)|^2 evaluated at all FFT bins (unshifted)."""
        m_idx = np.arange(m, dtype=np.float64)
        tone = np.exp(1j * 2.0 * np.pi * (f_target_hz / p.prf_hz) * m_idx)
        sp = np.fft.fft(win * tone)
        return (np.abs(sp) ** 2) / max(w_sum * w_sum, 1e-24)

    p_spur1 = cnr_lin * (j0_b1 ** 2) * spur1_lin * (_window_at_freq(f_alias1) + _window_at_freq(-f_alias1))
    p_spur2 = cnr_lin * (j0_b1 ** 2) * spur2_lin * (_window_at_freq(f_alias2) + _window_at_freq(-f_alias2))
    p_mod_spurs = p_spur1 + p_spur2

    # 6. Phase-noise + ICM/sway + deterministic window sidelobe curves (all target-referred!)
    p_lo_haze = cnr_lin * _circ_conv_w((psd_lo_broad + psd_lo_nc) * df)
    p_skirt_pn = cnr_lin * _circ_conv_w((psd_lo_flicker + psd_vib) * df)

    # Optional Billingsley urban ICM + 180 Hz mast sway contribution to DC skirt
    p_icm_sway = np.zeros(m, dtype=np.float64)
    if p.wind_mps > 0.0:
        v_abs_unsh = np.abs(freqs) * (0.5 * lam)
        r_dc = 10.0
        beta_icm = max(0.35, 3.8 / (1.0 + 0.14 * max(0.5, p.wind_mps)))
        icm_psd = np.exp(-beta_icm * v_abs_unsh)
        icm_psd[0] = 0.0
        s_icm = float(np.sum(icm_psd))
        if s_icm > 0.0:
            icm_psd = (icm_psd / s_icm) * (1.0 / (r_dc + 1.0))
        p_icm_sway += cnr_lin * _circ_conv_w(icm_psd)
    if p.mast_sway_mps > 0.0:
        beta_sw = (2.0 * p.mast_sway_mps / lam) / 180.0
        j1_sw = _bessel_jn_series(1, beta_sw)
        j0_sw = max(abs(_bessel_jn_series(0, beta_sw)), 1e-12)
        p_icm_sway += cnr_lin * ((j1_sw / j0_sw) ** 2) * (_window_at_freq(180.0) + _window_at_freq(-180.0))

    p_dc_skirt = p_skirt_pn + p_icm_sway

    # 5. Linear ADC SFDR spurs + Bussgang cross-range hard-clipping splatter (frequency-resolved!)
    # Full-scale post-FFT power reference on one bin (input-referred relative to thermal noise = 1)
    fs_bin_pow_lin = ((v_fs / max(scale_lsb_base * g_atten, 1e-9)) ** 2) * g_coh
    backoff_db = max(0.0, adc_headroom_db)
    hd3_dbc = -p.adc_sfdr_dbc - 2.0 * backoff_db
    # Linear ADC SFDR static spur floor (DNL / interleaving), target-referred (/ alpha^2)
    sfdr_static_pow = (fs_bin_pow_lin * (10.0 ** (-p.adc_sfdr_dbc / 10.0))) / (n_r * (alpha_safe ** 2))
    # 3rd-order IMD/HD3 spur at +/- 3*f_alias from cubic ADC INL + hard-clip odd harmonic when clipping
    hd3_spur_lin = max(10.0 ** (hd3_dbc / 10.0), (1.0 - bussgang_alpha) ** 2 * 0.15) * spur1_lin
    p_adc_hd3 = cnr_lin * hd3_spur_lin * (_window_at_freq(f_alias3) + _window_at_freq(-f_alias3)) / max(alpha_safe, 0.05)

    # Exact frequency-resolved binary-gate cross-range clipping splatter:
    # Fast-time gate (g[n] - alpha) is static in slow time, preserving the Doppler shape of
    # clutter phase noise + spurs + ICM while scattering (1 - alpha)/alpha * (K_eff / N_r) across all range bins!
    clip_splatter_vec = ((1.0 - bussgang_alpha) / alpha_safe) * (k_eff / n_r) * (
        p_lo_haze + p_dc_skirt + p_mod_spurs
    )
    p_adc_clip_sfdr = clip_splatter_vec + sfdr_static_pow + p_adc_hd3
    p_window = cnr_lin * carrier_attn * w_norm2
    p_thermal = np.full(m, thermal_eff_lin, dtype=np.float64)
    p_total = p_thermal + p_window + p_lo_haze + p_dc_skirt + p_mod_spurs + p_adc_clip_sfdr

    # 7. Shift to ascending radial velocity axis v_r = -f_d * lambda / 2 (matching RDM convention!)
    def _to_vel_order(arr: np.ndarray) -> np.ndarray:
        return np.fft.fftshift(arr)[::-1]

    dop_hz_ord = _to_vel_order(freqs)
    vel_mps_ord = -0.5 * lam * dop_hz_ord

    def _to_db(arr: np.ndarray) -> np.ndarray:
        return 10.0 * np.log10(np.maximum(_to_vel_order(arr), 1e-12))

    tot_db = _to_db(p_total)
    th_db = _to_db(p_thermal)
    win_db = _to_db(p_window)
    haze_db = _to_db(p_lo_haze)
    skirt_db = _to_db(p_dc_skirt)
    spur_db = _to_db(p_mod_spurs)
    adc_db = _to_db(p_adc_clip_sfdr)

    # 8. Summary KPIs
    far_mask = np.abs(dop_hz_ord) >= min(6_000.0, 0.25 * p.prf_hz)
    # Exclude bins within 2 bins of +/- f_alias1 and +/- f_alias2 when measuring broadband haze floor
    spur_excl = (np.abs(np.abs(dop_hz_ord) - f_alias1) <= 2.5 * df) | (
        np.abs(np.abs(dop_hz_ord) - f_alias2) <= 2.5 * df
    )
    haze_eval_mask = far_mask & (~spur_excl)
    if not np.any(haze_eval_mask):
        haze_eval_mask = far_mask
    # Pure LO haze lift above ideal 0 dB thermal floor (and total floor lift including clipping/STC)
    lo_haze_median_lin = float(np.median(_to_vel_order(p_lo_haze)[haze_eval_mask]))
    haze_lift_lo_only_db = 10.0 * math.log10(1.0 + lo_haze_median_lin)
    total_floor_db = float(np.median(tot_db[haze_eval_mask]))
    haze_lift_total_db = total_floor_db  # relative to ideal 0 dB thermal floor

    # Peak level of fundamental symmetric spur relative to ideal 0 dB thermal floor & local floor
    spur1_peak_db = 10.0 * math.log10(max(cnr_lin * (j0_b1 ** 2) * spur1_lin, 1e-12))
    spur1_above_floor_db = spur1_peak_db - total_floor_db
    spur1_escapes_mti = bool(v_alias1 > p.mti_notch_mps and spur1_above_floor_db >= p.cfar_thresh_db)

    # DC skirt half-width where (window + close-in PN/vib/ICM) stays > +10 dB above ideal thermal floor
    dc_plus_win_db = 10.0 * np.log10(np.maximum(_to_vel_order(p_window + p_dc_skirt), 1e-12))
    # Contiguous half-width around v_r = 0 (excluding distant window floor if Taylor)
    center_idx = int(np.argmin(np.abs(vel_mps_ord)))
    skirt_half_bins = 0
    for step in range(1, m // 2):
        i_pos = min(m - 1, center_idx + step)
        i_neg = max(0, center_idx - step)
        if max(dc_plus_win_db[i_pos], dc_plus_win_db[i_neg]) > 10.0:
            skirt_half_bins = step
        else:
            break
    dc_skirt_halfwidth_mps = float(skirt_half_bins * (0.5 * lam * df))

    sfdr_spur_peak_db = 10.0 * math.log10(max(float(np.max(_to_vel_order(p_adc_clip_sfdr))), 1e-12))

    # Dominant haze contributor (common folded LO vs non-common TX/LO)
    lo_broad_med = float(np.median(_to_vel_order(cnr_lin * _circ_conv_w(psd_lo_broad * df))[haze_eval_mask]))
    lo_nc_med = float(np.median(_to_vel_order(cnr_lin * _circ_conv_w(psd_lo_nc * df))[haze_eval_mask]))

    return {
        "vel_mps": vel_mps_ord.tolist(),
        "dop_hz": dop_hz_ord.tolist(),
        "total_db": tot_db.tolist(),
        "thermal_db": th_db.tolist(),
        "window_db": win_db.tolist(),
        "lo_haze_db": haze_db.tolist(),
        "dc_skirt_db": skirt_db.tolist(),
        "mod_spurs_db": spur_db.tolist(),
        "adc_clip_sfdr_db": adc_db.tolist(),
        "kpis": {
            "enbw_hz": round(enbw_hz, 1),
            "g_coh_db": round(10.0 * math.log10(g_coh), 2),
            "sigma_phi_mrad": round(sigma_phi_rad * 1e3, 3),
            "haze_lift_lo_only_db": round(haze_lift_lo_only_db, 2),
            "haze_lift_total_db": round(haze_lift_total_db, 2),
            "lo_broad_floor_db": round(10.0 * math.log10(max(lo_broad_med, 1e-12)), 2),
            "lo_noncommon_floor_db": round(10.0 * math.log10(max(lo_nc_med, 1e-12)), 2),
            "dc_skirt_halfwidth_10db_mps": round(dc_skirt_halfwidth_mps, 2),
            "beta1_mrad": round(beta1 * 1e3, 3),
            "spur1_dbc": round(spur1_dbc, 2),
            "spur2_dbc": round(spur2_dbc, 2),
            "spur1_alias_hz": round(f_alias1, 1),
            "spur1_alias_mps": round(v_alias1, 2),
            "spur2_alias_mps": round(v_alias2, 2),
            "spur1_peak_db": round(spur1_peak_db, 2),
            "spur1_above_floor_db": round(spur1_above_floor_db, 2),
            "spur1_escapes_mti": spur1_escapes_mti,
            "stc_atten_applied_db": round(atten_db, 2),
            "stc_nf_penalty_db": round(stc_nf_penalty_db, 2),
            "far_range_agc_penalty_db": round(far_range_agc_penalty_db, 2),
            "adc_loading_dbfs": round(adc_loading_dbfs, 2),
            "adc_headroom_db": round(adc_headroom_db, 2),
            "adc_clip_pct": round(adc_clip_pct, 2),
            "bussgang_alpha": round(bussgang_alpha, 4),
            "clip_snr_loss_db": round(clip_snr_loss_db, 2),
            "quant_floor_db": round(quant_floor_db, 2),
            "sfdr_spur_peak_db": round(sfdr_spur_peak_db, 2),
        },
    }


def invert_rf_hardware_requirements(params: RfHardwareBudgetParams) -> dict[str, Any]:
    """Invert target detection & SCV limits into concrete RF/PSU/STALO/STC/ADC specs."""
    p = params
    ev = evaluate_rf_artifact_budget(p)
    k = ev["kpis"]

    # 1. Required master STALO L(10 kHz) to keep LO-only haze lift <= req_max_haze_lift_db
    # Allowed LO haze power linear = 10^(req/10) - 1
    allow_lo_lin = max(10.0 ** (p.req_max_haze_lift_db / 10.0) - 1.0, 1e-4)
    cur_lo_broad_lin = 10.0 ** (k["lo_broad_floor_db"] / 10.0)
    delta_lo_db = 10.0 * math.log10(allow_lo_lin / max(cur_lo_broad_lin, 1e-12))
    req_lo_10khz_dbc_hz = p.lo_pn_10khz_dbc_hz + delta_lo_db
    lo_margin_db = req_lo_10khz_dbc_hz - p.lo_pn_10khz_dbc_hz  # positive = PASS (quieter than required)

    # 2. Required PSU/HPA spur dBc and max drain ripple V_pp (mV) if spur lands outside MTI notch
    # Keep spur1_peak_db <= req_max_spur_above_floor_db (relative to 0 dB floor)
    req_spur_dbc = p.req_max_spur_above_floor_db - p.peak_cnr_db
    spur_outside_mti = k["spur1_alias_mps"] > p.mti_notch_mps
    # Convert req_spur_dbc -> max beta1 -> max V_pp (mV)
    req_beta1 = 2.0 * (10.0 ** (req_spur_dbc / 20.0))
    rc_mod1 = (
        abs(2.0 * math.sin(math.pi * p.mod_freq_hz * (2.0 * p.range_km * 1000.0 / C_MPS)))
        if str(p.mod_path).lower().strip() == "stalo_common"
        else 1.0
    )
    denom = max((math.pi / 180.0) * p.hpa_phase_push_deg_per_v * 0.5 * 1e-3 * (10.0 ** (-p.psu_psrr_db / 20.0)) * max(rc_mod1, 1e-6), 1e-12)
    req_vpp_mv = req_beta1 / denom
    spur_pass = (not spur_outside_mti) or (k["spur1_dbc"] <= req_spur_dbc)
    spur_margin_db = req_spur_dbc - k["spur1_dbc"]

    # 3. Required Pre-ADC STC attenuation to hold >= req_min_adc_headroom_db below 0 dBFS
    req_stc_atten_db = max(0.0, k["stc_atten_applied_db"] + (p.req_min_adc_headroom_db - k["adc_headroom_db"]))
    stc_margin_db = k["adc_headroom_db"] - p.req_min_adc_headroom_db
    stc_pass = k["adc_headroom_db"] >= p.req_min_adc_headroom_db

    # 4. Required slow-time window sidelobe level (SLL) so deterministic sidelobes stay below thermal floor
    win_sll_map = {"rect": -13.3, "hann": -31.5, "hamming": -42.7, "taylor": -35.0, "blackman_harris": -92.0}
    cur_win_sll_db = win_sll_map.get(str(p.doppler_window).lower().strip(), -35.0)
    req_win_sll_db = -(p.peak_cnr_db + 3.0)
    win_margin_db = req_win_sll_db - cur_win_sll_db  # positive = PASS (more negative SLL than required)
    win_pass = cur_win_sll_db <= req_win_sll_db

    # 5. Required ADC SFDR (dBc) so static SFDR floor stays <= 0 dB thermal floor
    # Evaluate at max(applied STC, required STC) so engaging STC doesn't uncover static ADC spurs!
    v_fs = float((1 << (max(8, int(p.adc_bits)) - 1)) - 1)
    stc_for_sfdr_db = max(k["stc_atten_applied_db"], req_stc_atten_db)
    g_atten = 10.0 ** (-stc_for_sfdr_db / 20.0)
    scale_lsb_base = float(p.adc_noise_rms_lsb) * math.sqrt(2.0)
    g_coh = 10.0 ** (k["g_coh_db"] / 10.0)
    fs_bin_pow_lin = ((v_fs / max(scale_lsb_base * g_atten, 1e-9)) ** 2) * g_coh
    req_adc_sfdr_dbc = 10.0 * math.log10(max(fs_bin_pow_lin / max(p.n_range, 1), 1.0))
    sfdr_margin_db = p.adc_sfdr_dbc - req_adc_sfdr_dbc
    sfdr_pass = sfdr_margin_db >= 0.0

    rows = [
        {
            "parameter": "Master STALO L(10 kHz)",
            "current": f"{p.lo_pn_10khz_dbc_hz:.1f} dBc/Hz",
            "required": f"<= {req_lo_10khz_dbc_hz:.1f} dBc/Hz",
            "margin_db": round(lo_margin_db, 1),
            "passed": bool(lo_margin_db >= 0.0),
            "note": f"For <= +{p.req_max_haze_lift_db:.1f} dB haze @ {p.peak_cnr_db:.0f} dB CNR, R={p.range_km:.1f} km",
        },
        {
            "parameter": "PSU/HPA Spur & Drain Ripple",
            "current": f"{k['spur1_dbc']:.1f} dBc ({p.psu_ripple_mv_pp:.0f} mVpp)",
            "required": (
                f"<= {req_spur_dbc:.1f} dBc (<= {req_vpp_mv:.1f} mVpp)"
                if spur_outside_mti
                else f"Notched (|v|={k['spur1_alias_mps']:.1f} <= {p.mti_notch_mps:.0f} m/s)"
            ),
            "margin_db": round(spur_margin_db, 1),
            "passed": bool(spur_pass),
            "note": f"Aliases to +/-{k['spur1_alias_mps']:.1f} m/s ({p.mod_path})",
        },
        {
            "parameter": "Pre-ADC STC Attenuation",
            "current": f"{k['stc_atten_applied_db']:.1f} dB ({k['adc_headroom_db']:+.1f} dB hdrm)",
            "required": f">= {req_stc_atten_db:.1f} dB (>= +{p.req_min_adc_headroom_db:.0f} dB hdrm)",
            "margin_db": round(stc_margin_db, 1),
            "passed": bool(stc_pass),
            "note": f"Clip {k['adc_clip_pct']:.1f}% | IF NF +{k['stc_nf_penalty_db']:.2f} dB",
        },
        {
            "parameter": "Slow-Time Window SLL",
            "current": f"{cur_win_sll_db:.1f} dB ({p.doppler_window})",
            "required": f"<= {req_win_sll_db:.1f} dB (or pre-FFT MTI)",
            "margin_db": round(win_margin_db, 1),
            "passed": bool(win_pass),
            "note": "Must exceed peak CNR to avoid DC sidelobe skirt",
        },
        {
            "parameter": "ADC Linear SFDR",
            "current": f"{p.adc_sfdr_dbc:.1f} dBc ({p.adc_bits}-bit)",
            "required": f">= {req_adc_sfdr_dbc:.1f} dBc",
            "margin_db": round(sfdr_margin_db, 1),
            "passed": bool(sfdr_pass),
            "note": "Keeps static INL/DNL spurs below thermal noise",
        },
    ]

    return {
        "rows": rows,
        "all_passed": all(r["passed"] for r in rows),
        "req_lo_10khz_dbc_hz": round(req_lo_10khz_dbc_hz, 2),
        "req_spur_dbc": round(req_spur_dbc, 2),
        "req_vpp_mv": round(req_vpp_mv, 2),
        "req_stc_atten_db": round(req_stc_atten_db, 2),
        "req_win_sll_db": round(req_win_sll_db, 2),
        "req_adc_sfdr_dbc": round(req_adc_sfdr_dbc, 2),
    }


def simulate_rf_budget_mc(
    params: RfHardwareBudgetParams,
    n_mc: int = 80,
    seed: int = 20261211,
    include_adc_clip: bool = False,
) -> dict[str, Any]:
    """Full time-domain Monte Carlo CPI verification oracle for `evaluate_rf_artifact_budget`.

    Synthesizes real complex baseband I/Q frames using `_synthesize_leeson_phase_noise`,
    exact `exp(j * beta * sin(2*pi*f_sw*t))` modulation, thermal AWGN, optional Q1.15
    hard-clipping & rounding, and windowed slow-time FFT to cross-check the closed-form
    analytical budget equations independently.
    """
    p = params
    cfg = _build_budget_cfg(p)
    rng = np.random.default_rng(seed)
    m = int(p.m_pulses)
    lam = C_MPS / p.fc_hz
    tau_s = 2.0 * (p.range_km * 1000.0) / C_MPS
    ranges_arr = np.array([p.range_km * 1000.0], dtype=np.float64)

    win = _make_window_exact(m, p.doppler_window)
    g_coh = float((np.sum(win) ** 2) / max(float(np.sum(win ** 2)), 1e-12))
    noise_ref = float(np.sum(win ** 2))
    cnr_lin = 10.0 ** (p.peak_cnr_db / 10.0)
    a_c = math.sqrt(cnr_lin / g_coh)

    v_eff_pk = (0.5 * p.psu_ripple_mv_pp * 1e-3) * (10.0 ** (-p.psu_psrr_db / 20.0))
    beta1_raw = (math.pi / 180.0) * p.hpa_phase_push_deg_per_v * v_eff_pk
    rc_mod1 = abs(2.0 * math.sin(math.pi * p.mod_freq_hz * tau_s)) if p.mod_path == "stalo_common" else 1.0
    rc_mod2 = abs(2.0 * math.sin(math.pi * 2.0 * p.mod_freq_hz * tau_s)) if p.mod_path == "stalo_common" else 1.0
    beta1 = beta1_raw * rc_mod1
    beta2 = beta1_raw * (10.0 ** (p.mod_2nd_harmonic_ratio_db / 20.0)) * rc_mod2
    t_m = np.arange(m, dtype=np.float64) / p.prf_hz

    pow_acc = np.zeros(m, dtype=np.float64)
    clean_clip_acc = 0.0
    for _ in range(n_mc):
        phi_lo = _synthesize_leeson_phase_noise(ranges_arr, cfg, rng)[0]
        ph1 = float(rng.uniform(0.0, 2.0 * math.pi))
        ph2 = float(rng.uniform(0.0, 2.0 * math.pi))
        pm_mod = beta1 * np.sin(2.0 * np.pi * p.mod_freq_hz * t_m + ph1) + beta2 * np.sin(
            2.0 * np.pi * (2.0 * p.mod_freq_hz) * t_m + ph2
        )
        ph0 = float(rng.uniform(0.0, 2.0 * math.pi))
        clut = a_c * np.exp(1j * (ph0 + phi_lo + pm_mod))
        noise = (rng.standard_normal(m) + 1j * rng.standard_normal(m)) / math.sqrt(2.0)

        if not include_adc_clip:
            sig = clut + noise
            spec = np.fft.fftshift(np.fft.fft(sig * win))[::-1]
            pow_acc += (np.abs(spec) ** 2) / noise_ref
        else:
            # Full N_r x M fast-time IFFT -> Q1.15 clip/round -> FFT to verify clipping splatter
            n_r = int(p.n_range)
            k_bins = max(1, int(round(p.clutter_wall_bins_eff)))
            x_rc = (rng.standard_normal((n_r, m)) + 1j * rng.standard_normal((n_r, m))) / math.sqrt(2.0)
            bins = rng.choice(n_r, size=k_bins, replace=False)
            for bi in bins:
                phi_b = _synthesize_leeson_phase_noise(ranges_arr, cfg, rng)[0]
                ph_b0 = float(rng.uniform(0.0, 2.0 * math.pi))
                x_rc[bi, :] += a_c * np.exp(1j * (ph_b0 + phi_b + pm_mod))
            v_fs = float((1 << (max(8, int(p.adc_bits)) - 1)) - 1)
            scale_lsb = float(p.adc_noise_rms_lsb) * math.sqrt(2.0) * (10.0 ** (-p.stc_atten_db / 20.0))
            x_fast_lsb = np.fft.ifft(x_rc, axis=0) * math.sqrt(n_r) * scale_lsb
            iq_i = np.clip(np.round(x_fast_lsb.real), -v_fs - 1.0, v_fs)
            iq_q = np.clip(np.round(x_fast_lsb.imag), -v_fs - 1.0, v_fs)
            x_rc_q = np.fft.fft((iq_i + 1j * iq_q) / max(scale_lsb, 1e-9), axis=0) / math.sqrt(n_r)
            rdm_c = np.fft.fftshift(np.fft.fft(x_rc_q * win[None, :], axis=1), axes=1)[:, ::-1]
            rdm_p = (np.abs(rdm_c) ** 2) / noise_ref
            pow_acc += rdm_p[bins[0], :]
            dop_tmp = np.fft.fftshift(np.fft.fftfreq(m, d=1.0 / p.prf_hz))[::-1]
            far_tmp = np.abs(dop_tmp) >= min(6_000.0, 0.25 * p.prf_hz)
            clean_mask = np.ones(n_r, dtype=bool)
            clean_mask[bins] = False
            clean_clip_acc += float(np.mean(rdm_p[clean_mask, :][:, far_tmp]))

    pow_mean = pow_acc / n_mc
    dop_hz = np.fft.fftshift(np.fft.fftfreq(m, d=1.0 / p.prf_hz))[::-1]
    vel_mps = -0.5 * lam * dop_hz
    return {
        "dop_hz": dop_hz,
        "vel_mps": vel_mps,
        "mean_pow_lin": pow_mean,
        "mean_pow_db": 10.0 * np.log10(np.maximum(pow_mean, 1e-12)),
        "clean_bin_mean_pow_lin": clean_clip_acc / n_mc if include_adc_clip else 1.0,
    }


if __name__ == "__main__":
    tgts = [MovingTarget("In", 2460.0, -58.0, 26.0), MovingTarget("Out", 3680.0, +82.0, 28.0)]
    for label, kw in [
        ("MVP 1 (Torrance 8°)", dict()),
        ("Phases 1-4 Full (Torrance 8°)", dict(enable_icm_sway=True, enable_k_dist=True, enable_confusers=True)),
        ("Phases 1-4 + STC/AGC + 3-Pulse MTI (Torrance 8°)", dict(enable_icm_sway=True, enable_k_dist=True, enable_confusers=True, enable_stc_agc=True, enable_pre_fft_mti=True)),
    ]:
        res = simulate_tower_clutter_cpi("torrance_rooftop", 8.0, cfg=MonostaticRadarConfig(**kw), targets=tgts, seed=20261203)
        d = res.diagnostics
        print(
            f"{label:52s} | clip={d['adc_clip_pct']:4.1f}% | agc={d['agc_atten_db']:4.1f} dB | "
            f"MTI_cancel={d['pre_fft_mti_cancel_db']:5.1f} dB | haze={d['haze_lift_db']:+5.1f} dB"
        )
