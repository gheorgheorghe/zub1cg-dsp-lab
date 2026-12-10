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
      * Parametric Leeson LO phase noise (-92 dBc/Hz @ 10 kHz default) with
        range-correlation -> hazy horizontal stripes for CNR > ~65 dB + DC skirt.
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
    # Phase 1: Parametric RF front-end impairments
    lo_pn_10khz_dbc_hz: float = -92.0  # -92 dBc/Hz @ 10 kHz -> hazy stripe at CNR > ~65 dB
    lo_pn_corner_hz: float = 1_500.0  # 1/f^3 -> 1/f^2 corner frequency (close-in DC skirt)
    lo_pn_white_floor_offset_db: float = -3.0  # Broadband phase-noise floor relative to 10 kHz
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


def _synthesize_leeson_phase_noise(
    ranges_m: np.ndarray,
    cfg: MonostaticRadarConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Synthesize slow-time range-correlated LO phase noise phi_lo[r, m] (radians)."""
    m = cfg.m_pulses
    freqs = np.fft.fftfreq(m, d=cfg.pri_s)
    f_abs = np.abs(freqs)
    f_min = max(cfg.prf_hz / m, 10.0)
    f_eff = np.maximum(f_abs, f_min)

    l_10k_lin = 10.0 ** (cfg.lo_pn_10khz_dbc_hz / 10.0)
    white_frac = 10.0 ** (cfg.lo_pn_white_floor_offset_db / 10.0)
    slope_frac = max(0.05, 1.0 - white_frac)
    l_f = l_10k_lin * (
        white_frac
        + slope_frac * (10_000.0 / f_eff) ** 2
        + 0.12 * (cfg.lo_pn_corner_hz / f_eff) ** 3
    )
    l_f = np.minimum(l_f, 10.0 ** (-42.0 / 10.0))

    df = cfg.prf_hz / m
    z_re = rng.standard_normal(m)
    z_im = rng.standard_normal(m)
    spec_base = (z_re + 1j * z_im) / np.sqrt(2.0)
    spec_base[0] = 0.0
    if m % 2 == 0:
        spec_base[m // 2] = rng.standard_normal()
        spec_base[m // 2 + 1 :] = np.conj(spec_base[1 : m // 2][::-1])
    else:
        spec_base[(m + 1) // 2 :] = np.conj(spec_base[1 : (m + 1) // 2][::-1])

    tau_s = 2.0 * ranges_m[:, None] / C_MPS
    h_rc_exact = np.abs(2.0 * np.sin(np.pi * f_abs[None, :] * tau_s)) / np.sqrt(2.0)
    pulse_decorr = np.minimum(1.0, (f_abs[None, :] * cfg.tau_tx_us * 1e-6) * 2.5)
    h_rc = np.sqrt((1.0 - 0.5 * pulse_decorr) * (h_rc_exact ** 2) + (0.5 * pulse_decorr) * 1.0)
    h_rc[:, 0] = 0.0

    amp_spec = m * np.sqrt(l_f[None, :] * df) * h_rc
    return np.fft.ifft(amp_spec * spec_base[None, :], axis=1).real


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
