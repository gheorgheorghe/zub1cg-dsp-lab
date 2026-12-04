"""Realistic Monostatic Tower & Tripod Ku-Band Radar Clutter Engine (MVP 1).

Synthesizes first-principles L1 baseband I/Q frames for a monostatic pulsed
2x2-tile Ku-band phased-array radar (16.5 GHz, PRF 20-40 kHz, 10 us TX blanking)
anchored to real terrain-radar DEM/LOS profiles (`model/clutter_sites.py`).

Implemented Physics (MVP 1 — Composable for Phases 2-4):
  1. Monostatic TX Blind Zone & Top/Bottom Roll-Off Zones:
       - Range axis starts strictly AFTER the 10 us transmit pulse + T/R guard
         (R_start = c*(tau_tx + tau_guard)/2 = 1.575 km; never Range 0).
       - Partial-pulse eclipsing + DDC edge-gate roll-off at both bottom and top
         of the receive window (~7% transition bands) producing authentic dark
         top/bottom roll-off zones on the RDM.
  2. Real-DEM Terrain + 2x2-Tile Elevation Pattern:
       - Beam-integrated terrain elevation, 4/3-Earth ray-traced LOS visibility,
         local grazing angle psi(r), and site-calibrated discrete reflectors
         (urban buildings, airfield hangars/ILS, coastal surf/buoys).
       - Steerable 2x2-tile phased-array two-way elevation gain G^2(el - el_clut)
         reproducing real field clutter thresholds (~10-15 deg urban Hawthorne,
         ~3 deg flat Columbus AFB & Point Mugu Beach).
  3. Parametric LO Phase Noise (Default -92 dBc/Hz @ 10 kHz) + Range Correlation:
       - Leeson PSD (1/f^3 close-in + 1/f^2 mid-offset + broadband floor) weighted
         by monostatic range-correlation factor 4*sin^2(pi*f*tau(r)).
       - Naturally produces both close-in DC clutter skirts and hazy horizontal
         stripes across all Doppler bins whenever a range gate crosses CNR > ~65 dB.
  4. Symmetric Center-Stripe Modulation Copies (AM/PM Ripple Spurs):
       - Periodic slow-time power-supply/HPA modulation producing symmetric ghost
         copies flanking the v_r=0 clutter stripe when clutter is strong.
  5. Realistic Q1.15 ADC Saturation & ZUBoard 1CG MM2S Export:
       - Generates both high-resolution offline RDMs (e.g., 1536x1024 / 2048x1024)
         and 256x64 packed Q1.15 baseband I/Q words (`{Q[15:0], I[15:0]}`) ready
         for zero-CLB live playback via ZUBoard AXI-DMA MM2S (`CMD_DMA_TX_LOAD` +
         `CMD_DMA_STREAM`).

Extension Hooks (Ready for Phases 2-4):
  - `icm_sigma_mps` (Phase 2: Billingsley/AR(1) wind-blown foliage + mast sway)
  - `k_dist_shape_nu` (Phase 3: Heavy-tailed K-distribution / Weibull texture)
  - `enable_folded_clutter` / `moving_confusers` (Phase 4: 2nd-trip & road/weather)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from model.clutter_sites import DiscreteReflector, SiteDemProfile, load_site_profile

C_MPS = 299_792_458.0


@dataclass
class MonostaticRadarConfig:
    """Monostatic pulsed Ku-band 2x2-tile radar waveform & RF front-end config."""

    fc_hz: float = 16.5e9
    prf_hz: float = 30_000.0  # 20-40 kHz supported (30 kHz -> R_ua = 5.0 km)
    tau_tx_us: float = 10.0  # Transmit pulse width -> 1.50 km blind range
    tau_guard_rx_us: float = 0.5  # T/R recovery guard after TX end
    tau_pre_tx_us: float = 0.5  # Pre-TX blanking margin before next pulse
    n_range: int = 256  # 256 for ZUBoard PL MM2S, 1536/2048 for high-res offline sim
    m_pulses: int = 64  # 64 for ZUBoard PL MM2S, 1024 for high-res offline sim
    # 2x2-tile phased array elevation pattern parameters
    el_beamwidth_deg: float = 4.6
    el_sidelobe_floor_db: float = -36.0
    # Parametric RF front-end impairments
    lo_pn_10khz_dbc_hz: float = -92.0  # -92 dBc/Hz @ 10 kHz -> hazy stripe at CNR > ~65 dB
    lo_pn_corner_hz: float = 1_500.0  # 1/f^3 -> 1/f^2 corner frequency (close-in DC skirt)
    lo_pn_white_floor_offset_db: float = -3.0  # Broadband phase-noise floor relative to 10 kHz
    # Symmetric center-stripe modulation (T/R PSU / HPA switching ripple)
    mod_spur_enable: bool = True
    mod_freq_hz: float = 2_800.0  # Symmetric copies at +/- 2.8 kHz (~ +/- 25.4 m/s)
    mod_spur_dbc: float = -44.0  # Relative to clutter carrier (appears when CNR > ~48 dB)
    mod_2nd_harmonic_dbc: float = -55.0  # Weak 2nd harmonic symmetric pair
    # Bottom & top monostatic roll-off zone parameters
    rolloff_frac_bottom: float = 0.085  # Bottom TX-recovery / eclipsing roll-off zone
    rolloff_frac_top: float = 0.075  # Top next-PRI eclipsing / DDC roll-off zone
    rolloff_depth_db: float = 15.0  # Edge attenuation depth in roll-off bands
    # ADC scaling for Q1.15 quantization (sets linear headroom before real clipping)
    adc_noise_rms_lsb: float = 200.0  # Noise floor per I/Q channel before FFT (matches ZUBoard PL scaling)
    # Clutter calibration constant (maps site sigma0 + radar equation to realistic CNR)
    clutter_ref_cnr_db: float = 98.5  # Peak mainlobe reference at R=2 km, sigma0=0 dB
    discrete_ref_cnr_db: float = 48.0  # Peak mainlobe reference at R=2 km, RCS=0 dBsm
    # Extension hooks for Phases 2-4 (defaults keep MVP 1 pure)
    icm_sigma_mps: float = 0.0  # Phase 2: foliage/sea ICM velocity spread
    k_dist_shape_nu: float | None = None  # Phase 3: K-distribution texture shape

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
    def r_blind_m(self) -> float:
        return C_MPS * (self.tau_tx_us * 1e-6) / 2.0

    @property
    def r_start_m(self) -> float:
        return C_MPS * ((self.tau_tx_us + self.tau_guard_rx_us) * 1e-6) / 2.0

    @property
    def r_end_m(self) -> float:
        return C_MPS * (self.pri_s - self.tau_pre_tx_us * 1e-6) / 2.0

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
        # Standard physical convention (matching radar_sim_model.py & radar_tracker_core.c):
        #   v_r = -f_d * lambda / 2  =>  reversing fftshifted Doppler gives ascending v_r!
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
    vel_axis_mps: np.ndarray  # (M_pulses,) fftshifted [-v_ua, +v_ua)
    doppler_axis_hz: np.ndarray  # (M_pulses,) fftshifted
    rdm_power_db_rel_noise: np.ndarray  # (N_range, M_pulses) float64, noise floor = 0 dB
    cnr_profile_db: np.ndarray  # (N_range,) pre-phase-noise clutter CNR per range bin
    rolloff_envelope_db: np.ndarray  # (N_range,) bottom/top eclipsing & DDC roll-off (dB)
    iq_fast_slow_c64: np.ndarray  # (N_range, M_pulses) fast-time Q1.15-scaled complex I/Q
    iq_i_pulse_major: np.ndarray  # (M_pulses, N_range) int16 Q1.15 I for run_rdm_pipeline_fixed
    iq_q_pulse_major: np.ndarray  # (M_pulses, N_range) int16 Q1.15 Q for run_rdm_pipeline_fixed
    iq_packed_u32_pulse_major: np.ndarray  # (M_pulses * N_range,) uint32 {Q[15:0], I[15:0]} for MM2S
    diagnostics: dict[str, Any] = field(default_factory=dict)


def two_way_elevation_gain_db(delta_el_deg: np.ndarray, cfg: MonostaticRadarConfig) -> np.ndarray:
    """Realistic 2x2-tile phased-array two-way elevation power gain (dB).

    Models a 2x2 tile array (16-element elevation aperture with mild Taylor taper):
      - Mainlobe width ~5.2 deg (-3 dB one-way)
      - First elevation sidelobe ~-13.5 dB one-way (-27 dB two-way) near 8-10 deg
      - Second elevation sidelobe ~-18 dB one-way (-36 dB two-way) near 13-16 deg
      - Smooth sidelobe envelope floor beyond 18 deg
    """
    d_abs = np.abs(np.asarray(delta_el_deg, dtype=np.float64))
    # Normalized array-factor argument u = pi * L/lambda * sin(theta)
    # Choose L/lambda so 3 dB one-way beamwidth matches cfg.el_beamwidth_deg
    # For sinc(x)^2, 3 dB half-width is x = 0.443 -> L/lambda = 0.886 / sin(bw)
    l_over_lam = 0.886 / np.sin(np.deg2rad(cfg.el_beamwidth_deg))
    u = l_over_lam * np.sin(np.deg2rad(np.clip(d_abs, 0.0, 85.0)))
    # One-way array factor with gentle cosine element pattern + small realistic
    # tile-to-tile phase/amplitude error floor (~ -22 dB one-way sidelobe floor)
    af_sinc = np.sinc(u)
    elem = np.cos(np.deg2rad(np.clip(d_abs, 0.0, 89.0))) ** 1.2
    # Sidelobe envelope decays gradually with angle (realistic 2x2 tile quantization)
    sl_env = 10.0 ** (-1.15 - 0.055 * np.minimum(d_abs, 22.0))
    one_way_pow = np.maximum((af_sinc * elem) ** 2, sl_env ** 2)
    two_way_db = 20.0 * np.log10(np.maximum(one_way_pow, 1e-8))
    return np.maximum(two_way_db, 2.0 * cfg.el_sidelobe_floor_db)


def monostatic_rolloff_envelope(cfg: MonostaticRadarConfig) -> np.ndarray:
    """Compute linear voltage envelope [0..1] for bottom & top monostatic roll-off zones.

    Captures TX-blanking recovery / partial-chirp eclipsing at the bottom of the
    receive window and next-PRI eclipsing + DDC edge taper at the top.
    """
    n = cfg.n_range
    env = np.ones(n, dtype=np.float64)
    min_lin = 10.0 ** (-cfg.rolloff_depth_db / 20.0)

    n_bot = max(4, int(round(cfg.rolloff_frac_bottom * n)))
    n_top = max(4, int(round(cfg.rolloff_frac_top * n)))

    t_bot = np.linspace(0.0, 1.0, n_bot, dtype=np.float64)
    env[:n_bot] = min_lin + (1.0 - min_lin) * (0.5 * (1.0 - np.cos(np.pi * t_bot)))

    t_top = np.linspace(0.0, 1.0, n_top, dtype=np.float64)
    env[n - n_top :] = min_lin + (1.0 - min_lin) * (0.5 * (1.0 + np.cos(np.pi * t_top)))
    return env


def compute_site_cnr_profile(
    prof: SiteDemProfile,
    el_deg: float,
    cfg: MonostaticRadarConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Compute per-range-bin clutter CNR (dB) and Doppler (m/s) from real DEM + 2x2 beam.

    Returns:
      cnr_db: (N_range,) clutter-to-thermal-noise ratio (dB) per range bin
      clut_vel_mps: (N_range,) mean radial velocity per range bin (0 for land, small surf drift for sea)
      reflector_meta: list of discrete reflectors falling inside [r_start, r_end] with computed CNR
    """
    ranges_m = cfg.range_axis_m
    spec = prof.spec

    # Interpolate real-DEM arrays onto the monostatic receive window
    terr_el_deg = np.interp(ranges_m, prof.ranges_m, prof.terrain_el_deg)
    graz_deg = np.interp(ranges_m, prof.ranges_m, prof.grazing_angle_deg)
    los_frac = np.interp(ranges_m, prof.ranges_m, prof.los_vis_frac)

    # Ku-band grazing-angle reflectivity sigma0(psi) (Barton/Billingsley land, GIT sea)
    psi_rad = np.deg2rad(np.clip(graz_deg, 0.03, 45.0))
    psi_ref_rad = np.deg2rad(10.0)
    if spec.surface_type == "ocean":
        # Low-grazing sea clutter falls rapidly below ~1 deg (critical grazing angle)
        sigma0_db = spec.sigma0_ref_db + 12.0 * np.log10(psi_rad / psi_ref_rad)
    elif spec.surface_type == "urban":
        # Urban vertical facades keep backscatter strong even at shallow grazing angles
        sigma0_db = spec.sigma0_ref_db + 4.5 * np.log10(psi_rad / psi_ref_rad)
    else:
        # Flat airfield / rural grass + runways
        sigma0_db = spec.sigma0_ref_db + 8.5 * np.log10(psi_rad / psi_ref_rad)

    # Real DEM shadowing: shadowed cells lose ~16-22 dB (diffraction/multipath floor remains)
    shadow_atten_db = 10.0 * np.log10(np.clip(los_frac, 0.015, 1.0))

    # 2x2-tile two-way elevation gain on terrain/canopy surface
    g2_terr_db = two_way_elevation_gain_db(el_deg - terr_el_deg, cfg)

    # Area clutter radar equation: CNR ~ G^2 * sigma0 / R^3 (normalized to R_ref = 2000 m)
    range_loss_db = -30.0 * np.log10(ranges_m / 2000.0)

    # Subtle natural cell-to-cell terrain roughness texture (+/- 2.5 dB correlated across 2-3 bins)
    tex_raw = rng.normal(0.0, 2.8, size=cfg.n_range)
    tex_kernel = np.array([0.25, 0.5, 0.25], dtype=np.float64)
    tex_db = np.convolve(tex_raw, tex_kernel, mode="same")

    # Urban clutter has additional building-height scattering entering upper sidelobes
    urban_facade_boost_db = 0.0
    if spec.surface_type == "urban":
        # Buildings up to ~35 m AGL sit slightly higher in elevation angle than bare earth
        bldg_el_deg = terr_el_deg + np.rad2deg(np.arctan2(18.0, ranges_m))
        g2_bldg_db = two_way_elevation_gain_db(el_deg - bldg_el_deg, cfg)
        g2_eff_db = np.maximum(g2_terr_db, g2_bldg_db - 2.0)
        urban_facade_boost_db = 4.0
    else:
        g2_eff_db = g2_terr_db

    area_cnr_db = (
        cfg.clutter_ref_cnr_db
        + sigma0_db
        + urban_facade_boost_db
        + g2_eff_db
        + range_loss_db
        + shadow_atten_db
        + tex_db
    )
    cnr_lin = 10.0 ** (area_cnr_db / 10.0)
    clut_vel_mps = np.zeros(cfg.n_range, dtype=np.float64)
    if spec.surface_type == "ocean":
        # Subtle Ku-band Bragg/wind wave drift (~ -0.8 m/s inbound surf)
        clut_vel_mps[:] = -0.7

    # Layer discrete high-RCS reflectors (buildings, hangars, ILS, surf/buoys)
    reflector_meta: list[dict[str, Any]] = []
    for ref in spec.discrete_reflectors:
        if ref.range_m < cfg.r_start_m or ref.range_m > cfg.r_end_m:
            continue
        r_idx = int(np.argmin(np.abs(ranges_m - ref.range_m)))
        # Elevation angle to top of discrete structure
        h_terr = float(np.interp(ref.range_m, prof.ranges_m, prof.terrain_elev_m))
        earth_drop = (ref.range_m ** 2) / (2.0 * 6_371_000.0 * (4.0 / 3.0))
        ref_el_deg = float(np.rad2deg(np.arctan2(h_terr + ref.height_agl_m - prof.radar_abs_alt_m - earth_drop, ref.range_m)))
        g2_ref_db = float(two_way_elevation_gain_db(np.array([el_deg - ref_el_deg]), cfg)[0])
        # Point-target 1/R^4 radar equation
        ref_cnr_db = (
            cfg.discrete_ref_cnr_db
            + ref.rcs_dbsm
            + g2_ref_db
            - 40.0 * np.log10(ref.range_m / 2000.0)
        )
        # Spread discrete reflector realistically across ~1.5 range bins (range-bin straddling)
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

    # Apply bottom/top monostatic eclipsing roll-off to clutter CNR
    env_lin = monostatic_rolloff_envelope(cfg)
    cnr_lin *= env_lin ** 2
    cnr_db = 10.0 * np.log10(np.maximum(cnr_lin, 1e-12))
    return cnr_db, clut_vel_mps, reflector_meta


def _synthesize_leeson_phase_noise(
    ranges_m: np.ndarray,
    cfg: MonostaticRadarConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Synthesize slow-time range-correlated LO phase noise phi_lo[r, m] (radians).

    Uses a continuous Leeson PSD anchored to `cfg.lo_pn_10khz_dbc_hz` (default
    -92 dBc/Hz @ 10 kHz), weighted by the monostatic range-correlation transfer
    function 4 * sin^2(pi * f * tau(r)), where tau(r) = 2*r/c.

    At -92 dBc/Hz @ 10 kHz with PRF=30 kHz, M=64 (ENBW ~700 Hz), the broadband
    phase-noise floor sits at ~-65 dBc/bin, so any range bin with CNR > ~65 dB
    throws a visible hazy horizontal stripe across all Doppler bins!
    """
    n_r = ranges_m.size
    m = cfg.m_pulses
    # Slow-time frequency grid (exclude DC bin 0, since DC is carrier phase)
    freqs = np.fft.fftfreq(m, d=cfg.pri_s)  # (M,)
    f_abs = np.abs(freqs)
    f_min = max(cfg.prf_hz / m, 10.0)
    f_eff = np.maximum(f_abs, f_min)

    # Single-sided phase-noise PSD L(f) in rad^2/Hz anchored at 10 kHz
    l_10k_lin = 10.0 ** (cfg.lo_pn_10khz_dbc_hz / 10.0)
    white_frac = 10.0 ** (cfg.lo_pn_white_floor_offset_db / 10.0)
    slope_frac = max(0.05, 1.0 - white_frac)
    l_f = l_10k_lin * (
        white_frac
        + slope_frac * (10_000.0 / f_eff) ** 2
        + 0.12 * (cfg.lo_pn_corner_hz / f_eff) ** 3
    )
    # Clamp close-in PSD so total integrated RMS phase error stays physical (< 0.45 rad)
    l_f = np.minimum(l_f, 10.0 ** (-42.0 / 10.0))
    # Double-sided phase PSD S_phi(f) = 2 * L(f) (rad^2/Hz), zero at DC
    s_phi = 2.0 * l_f
    s_phi[0] = 0.0

    # Common LO realization per CPI (real hardware shares ONE LO across all range gates,
    # filtered by each range gate's differential delay tau(r) = 2*r/c!)
    # Use Hermitian-symmetric complex Gaussian spectrum so phi(m) is strictly real.
    df = cfg.prf_hz / m
    z_re = rng.standard_normal(m)
    z_im = rng.standard_normal(m)
    spec_base = (z_re + 1j * z_im) / np.sqrt(2.0)
    # Enforce Hermitian symmetry for real-valued phase time series
    spec_base[0] = 0.0
    if m % 2 == 0:
        spec_base[m // 2] = rng.standard_normal()
        spec_base[m // 2 + 1 :] = np.conj(spec_base[1 : m // 2][::-1])
    else:
        spec_base[(m + 1) // 2 :] = np.conj(spec_base[1 : (m + 1) // 2][::-1])

    # Range-correlation transfer function normalized to unity mean-square decorrelation
    # at far range (E[4*sin^2(pi*f*tau)] = 2 => normalized by 1/sqrt(2) so L_10k matches
    # the empirical -92 dBc/Hz @ 10 kHz single-sideband floor giving haze at CNR > ~65 dB).
    tau_s = 2.0 * ranges_m[:, None] / C_MPS  # (N_r, 1)
    h_rc_exact = np.abs(2.0 * np.sin(np.pi * f_abs[None, :] * tau_s)) / np.sqrt(2.0)
    pulse_decorr = np.minimum(1.0, (f_abs[None, :] * cfg.tau_tx_us * 1e-6) * 2.5)
    h_rc = np.sqrt((1.0 - 0.5 * pulse_decorr) * (h_rc_exact ** 2) + (0.5 * pulse_decorr) * 1.0)
    h_rc[:, 0] = 0.0

    # Parseval scaling: Var(ifft(X)) = (1/M^2) * sum |X[k]|^2 = sum S_phi(f_k) * df
    # => |X[k]| = M * sqrt(L(f_k) * df) * H_rc(f_k, r)
    amp_spec = m * np.sqrt(l_f[None, :] * df) * h_rc
    phi_lo = np.fft.ifft(amp_spec * spec_base[None, :], axis=1).real
    return phi_lo


def _apply_symmetric_modulation(
    clut_rc: np.ndarray,
    cfg: MonostaticRadarConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply periodic AM/PM ripple creating exact symmetric ghost copies around v_r=0."""
    if not cfg.mod_spur_enable:
        return clut_rc
    m = cfg.m_pulses
    t_m = np.arange(m, dtype=np.float64) * cfg.pri_s
    # Pure symmetric PM (+ optional quadrature AM): each +/- f_mod sideband has power (beta/2)^2
    beta1 = 2.0 * (10.0 ** (cfg.mod_spur_dbc / 20.0))
    beta2 = 2.0 * (10.0 ** (cfg.mod_2nd_harmonic_dbc / 20.0))
    phi1 = float(rng.uniform(0.0, 2.0 * np.pi))
    phi2 = float(rng.uniform(0.0, 2.0 * np.pi))
    pm = (
        beta1 * np.sin(2.0 * np.pi * cfg.mod_freq_hz * t_m + phi1)
        + beta2 * np.sin(2.0 * np.pi * (2.0 * cfg.mod_freq_hz) * t_m + phi2)
    )
    return clut_rc * np.exp(1j * pm)[None, :]


def simulate_tower_clutter_cpi(
    site_key: str,
    el_deg: float,
    cfg: MonostaticRadarConfig | None = None,
    targets: Sequence[MovingTarget] = (),
    seed: int = 20261203,
    doppler_window: str = "hann",
) -> ClutterSimResult:
    """Simulate one full monostatic CPI with real-DEM clutter, LO phase noise & roll-off.

    Returns both the float64 RDM (dB relative to thermal noise floor) and the
    packed Q1.15 fast-time baseband I/Q stream ready for live ZUBoard MM2S DMA.
    """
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

    # Doppler window (used for RDM power normalization & coherent gain)
    if doppler_window == "hann":
        win_d = np.hanning(m)
    elif doppler_window == "hamming":
        win_d = np.hamming(m)
    else:
        win_d = np.ones(m, dtype=np.float64)
    # Coherent gain vs noise power gain for Doppler FFT:
    # For white complex noise of per-pulse variance sigma_n^2:
    #   E[|FFT(win_d * n)|^2] = sigma_n^2 * sum(win_d^2)
    # For a constant-amplitude tone A:
    #   |FFT(win_d * A)|^2 = A^2 * (sum(win_d))^2
    # => Post-Doppler-FFT SNR/CNR = (A^2 / sigma_n^2) * (sum(win_d))^2 / sum(win_d^2)
    g_coh_d = (np.sum(win_d) ** 2) / np.sum(win_d ** 2)

    # Set unit-variance thermal noise in range-compressed domain (sigma_n^2 = 1.0)
    # before applying the bottom/top receive-window roll-off envelope.
    # Clutter amplitude A_c(r) such that post-Doppler-FFT CNR = cnr_db[r]:
    cnr_lin = 10.0 ** (cnr_db / 10.0)
    clut_amp = np.sqrt(cnr_lin / g_coh_d)
    # Random stationary complex backscatter phase per range cell (Rayleigh envelope mod)
    clut_phase0 = rng.uniform(0.0, 2.0 * np.pi, size=n_r)
    clut_c0 = clut_amp * np.exp(1j * clut_phase0)

    # Optional Phase-3 K-distribution texture hook
    if cfg.k_dist_shape_nu is not None and cfg.k_dist_shape_nu > 0:
        tex_gamma = rng.gamma(shape=cfg.k_dist_shape_nu, scale=1.0 / cfg.k_dist_shape_nu, size=n_r)
        clut_c0 *= np.sqrt(tex_gamma)

    # Build slow-time clutter matrix (N_r, M) using physical Doppler convention fd = -2 * v_r / lambda
    t_m = np.arange(m, dtype=np.float64) * cfg.pri_s
    fd_clut = -2.0 * clut_vel_mps / cfg.wavelength_m  # (N_r,)
    clut_rc = clut_c0[:, None] * np.exp(1j * 2.0 * np.pi * fd_clut[:, None] * t_m[None, :])

    # Optional Phase-2 ICM slow-time decorrelation hook (AR(1) velocity spread)
    if cfg.icm_sigma_mps > 0.0:
        f_icm = 2.0 * cfg.icm_sigma_mps / cfg.wavelength_m
        rho = float(np.exp(-2.0 * (np.pi * f_icm * cfg.pri_s) ** 2))
        ar = np.zeros((n_r, m), dtype=np.complex128)
        ar[:, 0] = (rng.standard_normal(n_r) + 1j * rng.standard_normal(n_r)) / np.sqrt(2.0)
        innov_s = np.sqrt(max(1e-12, 1.0 - rho * rho))
        for k in range(1, m):
            w = (rng.standard_normal(n_r) + 1j * rng.standard_normal(n_r)) / np.sqrt(2.0)
            ar[:, k] = rho * ar[:, k - 1] + innov_s * w
        clut_rc *= ar

    # 2. Apply range-correlated LO phase noise (-92 dBc/Hz @ 10 kHz default)
    phi_lo = _synthesize_leeson_phase_noise(ranges_m, cfg, rng)
    clut_rc = clut_rc * np.exp(1j * phi_lo)

    # 3. Apply symmetric center-stripe modulation (T/R PSU / HPA ripple spurs)
    clut_rc = _apply_symmetric_modulation(clut_rc, cfg, rng)

    # 4. Inject moving targets (with exact slow-time Doppler + bottom/top roll-off)
    tgt_rc = np.zeros((n_r, m), dtype=np.complex128)
    for tgt in targets:
        if tgt.range_m < cfg.r_start_m or tgt.range_m > cfg.r_end_m:
            continue
        r_f = (tgt.range_m - cfg.r_start_m) / cfg.range_bin_m
        r0 = int(np.floor(r_f))
        frac = r_f - r0
        a_tgt = np.sqrt((10.0 ** (tgt.snr_db / 10.0)) / g_coh_d)
        fd_tgt = -2.0 * tgt.vel_mps / cfg.wavelength_m  # Physical sign matching radar_tracker_core.c
        ph0 = float(rng.uniform(0.0, 2.0 * np.pi))
        tone = a_tgt * np.exp(1j * (2.0 * np.pi * fd_tgt * t_m + ph0))
        # Sinc-like 2-bin range straddling + eclipsing roll-off
        for idx, w in ((r0, 1.0 - frac), (r0 + 1, frac)):
            if 0 <= idx < n_r and w > 0.0:
                tgt_rc[idx, :] += w * env_lin[idx] * tone

    # 5. Add complex thermal AWGN (attenuated by DDC/gate roll-off at top & bottom edges)
    noise_rc = (rng.standard_normal((n_r, m)) + 1j * rng.standard_normal((n_r, m))) / np.sqrt(2.0)
    noise_rc *= env_lin[:, None]

    # Total range-compressed complex matrix (N_r, M)
    x_rc = clut_rc + tgt_rc + noise_rc

    # 6. Convert to fast-time Q1.15 baseband I/Q for live ZUBoard 1CG AXI-DMA MM2S playback!
    #    Because sv_radar_rdm_cfar_top runs a 256-pt Range FFT along fast-time n=0..255,
    #    taking unitary IFFT(x_rc, axis=0) * sqrt(N_r) produces the exact fast-time waveform
    #    whose Range FFT recovers x_rc with exact Q1.15 ADC quantization & saturation!
    #    Scale so thermal noise RMS per I/Q channel = cfg.adc_noise_rms_lsb (real clipping
    #    naturally triggers at +/-32767 when extreme low-el clutter saturates the ADC!).
    x_fast = np.fft.ifft(x_rc, axis=0) * np.sqrt(n_r)
    scale_lsb = cfg.adc_noise_rms_lsb * np.sqrt(2.0)  # per-channel std = adc_noise_rms_lsb
    x_fast_lsb = x_fast * scale_lsb

    # Measure pre-clipping ADC saturation fraction (authentic low-el saturation diagnostic!)
    peak_lsb_unclipped = float(max(np.max(np.abs(x_fast_lsb.real)), np.max(np.abs(x_fast_lsb.imag))))
    clip_mask = (np.abs(x_fast_lsb.real) > 32767.0) | (np.abs(x_fast_lsb.imag) > 32767.0)
    adc_clip_pct = float(np.mean(clip_mask) * 100.0)

    # Quantize & saturate to Q1.15 int16 (for BOTH ZUBoard MM2S and ADC-impaired RDM)
    iq_i = np.clip(np.round(x_fast_lsb.real), -32768, 32767).astype(np.int16)
    iq_q = np.clip(np.round(x_fast_lsb.imag), -32768, 32767).astype(np.int16)
    iq_q15 = (iq_i.astype(np.float64) + 1j * iq_q.astype(np.float64)) / scale_lsb

    # Pack pulse-major uint32 `{Q[15:0], I[15:0]}` matching ZUBoard AXI-DMA MM2S s_axis_tdata
    # Order: for p in 0..M-1: for n in 0..N_r-1
    iq_i_pm = iq_i.T.reshape(-1).astype(np.uint16).astype(np.uint32)
    iq_q_pm = iq_q.T.reshape(-1).astype(np.uint16).astype(np.uint32)
    packed_u32 = (iq_q_pm << 16) | iq_i_pm

    # 7. Compute Range-Doppler Map (using ADC-quantized baseband I/Q so clipping artifacts
    #    appear identically in offline & ZUBoard RDMs!)
    #    Reverse Doppler columns after fftshift so X-axis aligns with ascending v_r = -fd*lambda/2!
    x_rc_q = np.fft.fft(iq_q15, axis=0) / np.sqrt(n_r)
    rdm_c = np.fft.fftshift(np.fft.fft(x_rc_q * win_d[None, :], axis=1), axes=1)[:, ::-1]
    rdm_pow = np.abs(rdm_c) ** 2
    # Normalize to exact theoretical mid-band thermal noise floor (= sum(win_d^2))
    noise_pow_ref = float(np.sum(win_d ** 2))
    rdm_db = 10.0 * np.log10(np.maximum(rdm_pow / noise_pow_ref, 1e-12))

    # 8. Physics Diagnostics (for skeptical-engineer verification!)
    vel_axis = cfg.velocity_mps_axis
    dop_axis = -vel_axis * (2.0 / cfg.wavelength_m)  # Matches reversed columns of rdm_db
    mid_mask = (np.arange(n_r) >= int(0.12 * n_r)) & (np.arange(n_r) <= int(0.88 * n_r))
    far_dop_mask = np.abs(dop_axis) >= 6_000.0  # Well outside DC & 2.8 kHz spur
    peak_clut_bin = int(np.argmax(cnr_db))
    peak_cnr_db = float(cnr_db[peak_clut_bin])
    # Measure horizontal haze elevation at the strongest clutter bin vs clean mid-band floor
    stripe_floor_db = float(np.median(rdm_db[peak_clut_bin, far_dop_mask]))
    clean_bins = np.where(mid_mask & (cnr_db < 45.0))[0]
    if clean_bins.size > 0:
        clean_floor_db = float(np.median(rdm_db[clean_bins][:, far_dop_mask]))
    else:
        clean_floor_db = 0.0
    bins_gt_65db = int(np.sum(cnr_db >= 65.0))
    # Symmetric modulation copy peak at +/- mod_freq_hz
    pos_spur_idx = int(np.argmin(np.abs(dop_axis - cfg.mod_freq_hz)))
    neg_spur_idx = int(np.argmin(np.abs(dop_axis + cfg.mod_freq_hz)))
    spur_pos_db = float(rdm_db[peak_clut_bin, pos_spur_idx])
    spur_neg_db = float(rdm_db[peak_clut_bin, neg_spur_idx])

    diagnostics = {
        "site_key": site_key,
        "el_deg": round(el_deg, 2),
        "prf_khz": round(cfg.prf_hz / 1e3, 2),
        "tau_tx_us": cfg.tau_tx_us,
        "r_blind_km": round(cfg.r_blind_m / 1e3, 3),
        "r_start_km": round(cfg.r_start_m / 1e3, 3),
        "r_end_km": round(cfg.r_end_m / 1e3, 3),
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
    import json

    for site, els in [
        ("hawthorne_rooftop", (18.0, 12.0, 6.0, 2.0)),
        ("columbus_afb_tripod", (8.0, 4.0, 2.0, 0.5)),
        ("point_mugu_beach", (8.0, 4.0, 2.0, 0.5)),
    ]:
        print(f"\n=== {site} ===")
        for el in els:
            res = simulate_tower_clutter_cpi(site, el_deg=el)
            d = res.diagnostics
            print(
                f"  el={el:4.1f}° | peakCNR={d['peak_cnr_db']:5.1f} dB @ {d['peak_clutter_range_km']:.2f} km | "
                f"bins>65dB={d['bins_above_65db_cnr']:3d} | hazeLift={d['haze_lift_db']:+5.1f} dB | "
                f"spurs=({d['spur_neg_db']:5.1f}, {d['spur_pos_db']:5.1f}) dB | clip={d['adc_clip_pct']:.2f}%"
            )
